"""One loopback live session. Intensively used models stay loaded until the session ends."""
import hashlib
import json
import os
import re
import secrets
import tempfile
import threading
import time
import wave
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as wait_for_result
from contextlib import ExitStack
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path

from . import history
from .asr import Transcription, excessive_word_rate, make_backend
from .compat import default_device, patch_torchaudio
from .config import SAMPLE_RATE
from .recovery import available, journal, recover
from .storage import storage_warning
from .ui_errors import describe_error


def live_choice(options):
    device = options.get("device", ["auto"])[0]
    profile = options.get("profile", ["auto"])[0]
    if device not in ("cpu", "auto") or profile not in ("auto", "quality", "fast"):
        raise ValueError("Проверьте настройки распознавания.")
    return device, "base" if profile == "fast" else "turbo", options.get("dual") == ["1"]


def live_backend(device, model, dual=False):
    if device == "auto":
        device = default_device()
    if device == "cpu" and find_spec("faster_whisper") is not None:
        return LiveCPUWhisper(model, dual)
    return make_backend("whisper", model, device)


class LivePreload:
    """Speculative local warmup or explicit preparation before microphone capture."""

    loading = threading.Lock()

    def __init__(self, server, choice=None):
        self.choice = choice or ("auto", "turbo", False)
        self.explicit = choice is not None
        self.error = ""
        self.backend = make_backend("whisper", "turbo", "cuda")
        self.phase = "checking"
        self.cancelled = threading.Event()
        self.claimed = threading.Event()
        self.worker = threading.Thread(target=self.load, daemon=True)

        def expire():
            with server.busy:
                if server.preload is self:
                    self.release(server)

        self.timer = threading.Timer(120, expire)
        self.timer.daemon = True
        self.worker.start()

    def load(self):
        # A quick settings toggle can cancel a load already inside torch.
        with self.loading:
            if self.explicit:
                try:
                    self.backend = live_backend(*self.choice)
                    if not self.cancelled.is_set():
                        self.phase = "fetching"
                        self.backend.load()
                        self.phase = "ready"
                except Exception as exc:
                    self.error = str(exc) or type(exc).__name__
                    self.phase = "failed"
            else:
                self._load_cached()
                if self.phase != "ready":
                    self.phase = "deferred"
            # A first download can take longer than the idle timeout.
            if not self.cancelled.is_set() and not self.claimed.is_set():
                self.timer.start()

    def matches(self, choice):
        return self.choice == choice or (
            self.choice[:2] == choice[:2] and self.backend.device == "cuda"
        )

    def _load_cached(self):
        try:
            if default_device() != "cuda" or self.cancelled.is_set():
                return
            import torch
            if torch.cuda.mem_get_info()[0] < 6 * 1024**3:
                return  # Keep scarce VRAM available until recording actually starts.
            from .check import whisper_model_cached
            cached, path = whisper_model_cached(self.backend.model_name)
            if not cached or self.cancelled.is_set():
                return
            import whisper
            # Loading by name can trigger a download for a damaged cache. Verify
            # the official digest and use the local path for this live-only model.
            expected = whisper._MODELS[self.backend.model_name].split("/")[-2]
            self.phase = "verifying"
            digest = hashlib.sha256()
            with path.open("rb") as checkpoint:
                while block := checkpoint.read(4 * 1024**2):
                    if self.cancelled.is_set():
                        return
                    digest.update(block)
            if digest.hexdigest() != expected or self.cancelled.is_set():
                return
            self.phase = "loading"
            self.backend.model = whisper.load_model(str(path), device="cuda")
            if not self.claimed.is_set() and not self.cancelled.is_set():
                # Initialize the decoder on synthetic silence, never microphone audio.
                import numpy as np
                self.phase = "warming"
                self.backend.model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32),
                                              language="ru", verbose=None, temperature=0,
                                              sample_len=1)
                self.phase = "ready"
            torch.cuda.empty_cache()
        except Exception:
            # Keep valid weights if only the synthetic pass failed. Otherwise
            # normal recognition retries loading on the first audio.
            return

    def release(self, server, *, wait=True):
        server.preload = None
        self.timer.cancel()
        self.cancelled.set()
        if not wait and self.worker.is_alive():
            threading.Thread(target=self.clear, daemon=True).start()
        else:
            self.clear()

    def clear(self):
        self.worker.join()
        if self.backend.model is not None:
            self.backend.model = None
            import torch
            torch.cuda.empty_cache()


def prepare_backend(backend):
    from .check import whisper_model_cached
    if whisper_model_cached(backend.model_name)[0]:
        backend.load()


def prepare_speaker_imports():
    # Leave downloads until there is actually speech to label.
    patch_torchaudio()
    import_module("pyannote.audio.pipelines.speaker_verification")


class LiveCPUWhisper:
    device = "cpu"

    def __init__(self, model, dual=False):
        import psutil
        self.model_name = model
        self.model = None
        logical = os.cpu_count() or 1
        physical = psutil.cpu_count(logical=False) or 1
        threads = min(12, physical, logical)
        # A single INT8 decoder can use SMT on larger hosts. Leave a quarter
        # of logical CPUs available for capture, calls and other applications.
        if not dual and physical >= 8 and logical >= physical * 2:
            threads = min(12, logical * 3 // 4)
        self.workers = 2 if dual and threads >= 8 else 1
        self.threads = threads // self.workers
        self.load_lock = threading.Lock()

    def load(self):
        with self.load_lock:
            if self.model is not None:
                return
            import ctranslate2
            from faster_whisper import WhisperModel

            precision = ("int8" if "int8" in ctranslate2.get_supported_compute_types("cpu")
                         else "float32")
            self.model = WhisperModel(self.model_name, device="cpu", compute_type=precision,
                                      cpu_threads=self.threads, num_workers=self.workers)

    def transcribe(self, audio, language):
        self.load()
        segments, _ = self.model.transcribe(audio, language=language, beam_size=1,
                                            temperature=0, condition_on_previous_text=False)
        parts = [{"start": seg.start, "end": seg.end, "text": seg.text.strip(), "words": []}
                 for seg in segments]
        text = " ".join(seg["text"] for seg in parts).strip()
        reason = excessive_word_rate({"text": text, "segments": []}, len(audio) / SAMPLE_RATE)
        if reason:
            raise RuntimeError(f"Unreliable Whisper result on CPU: {reason}")
        return Transcription(parts, text, self.device)


def caption(source, millis, text, speaker=None):
    seconds = millis // 1000
    label = "Микрофон" if source == "mic" else "Звук встречи"
    if speaker:
        label += f" · Спикер {speaker}"
    return (f"[{seconds // 3600:02}:{seconds // 60 % 60:02}:{seconds % 60:02}] "
            f"{label}: {text}")


class Voices:
    """Cluster completed speech segments separately for each input."""

    def __init__(self):
        self.centres = {"mic": [], "shared": []}
        self.recent = {"mic": [], "shared": []}
        self.embedder = None

    def identify(self, source, samples):
        import numpy as np
        import torch
        if len(samples) < SAMPLE_RATE or np.max(np.abs(samples)) < .001:
            return None
        if self.embedder is None:
            from .pipeline import Transcriber
            self.embedder = Transcriber(device="cpu")._load_embedder(load_plda=False)
            if self.embedder is None:
                raise RuntimeError("Speaker model unavailable")
        with torch.inference_mode():
            vector = self.embedder(torch.from_numpy(samples).reshape(1, 1, -1))[0]
        length = np.linalg.norm(vector)
        if not np.isfinite(length) or not length:
            return None
        return self.match(source, vector / length, len(samples) / SAMPLE_RATE)

    def match(self, source, vector, duration):
        import numpy as np

        centres = self.centres[source]
        recent = self.recent[source]
        scores = [float(vector @ centre) for centre in centres]
        # Recent samples can rescue a short reply, but must never override a
        # confident match or propagate a tentative identity to the next turn.
        if not scores or max(scores) < .40:
            if duration < 2:
                for index, sample in recent:
                    scores[index] = max(scores[index], float(vector @ sample) - .08)
                if scores and max(scores) >= .40:
                    return int(np.argmax(scores)) + 1
                return None
            index = len(centres)
            centres.append(vector)
        else:
            index = int(np.argmax(scores))
            if scores[index] >= .45:
                updated = centres[index] * .8 + vector * .2
                centres[index] = updated / np.linalg.norm(updated)
        recent.append((index, vector))
        del recent[:-3]
        return index + 1

    def label(self, source, millis, audio, segments):
        lines = []
        for segment in segments:
            start = max(0, segment["start"])
            samples = audio[int(start * SAMPLE_RATE):int(segment["end"] * SAMPLE_RATE)]
            speaker = self.identify(source, samples)
            lines.append(caption(source, millis + round(start * 1000),
                                 segment["text"].strip(), speaker))
        return "\n".join(lines)


class RefinementProgress:
    """Track one source at a time. Never send partial speech in status replies."""

    def __init__(self, source, index, total, seconds):
        self.seconds = seconds
        self.stage_start = time.monotonic()
        self.state = {"track": source, "index": index, "total": total,
                      "stage": "Подготовка дорожки"}

    def update(self, event):
        stage = event.get("stage", self.state["stage"])
        if stage != self.state["stage"] or event.get("reset"):
            self.stage_start = time.monotonic()
            self.state = dict(self.state, stage=stage, fraction=None)
        if event.get("total"):
            fraction = event["done"] / event["total"]
        elif event.get("end") and self.seconds:
            position = 0
            for part in event["end"].split(":"):
                position = position * 60 + float(part)
            fraction = position / self.seconds
        else:
            return
        self.state = dict(self.state, fraction=min(1, max(0, fraction)))

    def snapshot(self):
        elapsed = time.monotonic() - self.stage_start
        state = dict(self.state, elapsed=int(elapsed))
        fraction = state.get("fraction")
        if fraction and .05 <= fraction < 1 and elapsed >= 5:
            state["remaining"] = round(elapsed * (1 - fraction) / fraction)
        return state


def decode_audio(backend, language, auto, raw, preparing=None):
    import numpy as np
    audio = np.frombuffer(raw, dtype="<i2").astype("float32") / 32768
    if np.max(np.abs(audio)) <= .0005:
        return None
    if preparing:
        preparing.result()
    if isinstance(backend, LiveCPUWhisper):
        return backend.transcribe(audio, language)
    if backend.device == "cpu":
        import torch
        torch.set_num_threads(min(4, torch.get_num_threads()))
    return backend.transcribe(audio, language, word_timestamps=False,
                              verbose=None, allow_cpu_retry=auto)


class LiveSession:
    def __init__(self, server, options):
        self.language = options.get("language", ["ru"])[0]
        if not re.fullmatch("[a-z]{2,3}", self.language):
            raise ValueError("Проверьте код языка.")
        self.choice = live_choice(options)
        self.auto = self.choice[0] == "auto"
        self.backend = live_backend(*self.choice)
        self.optimized_cpu = isinstance(self.backend, LiveCPUWhisper)
        self.token = secrets.token_urlsafe(24)
        self.folder = Path(tempfile.mkdtemp(prefix="live-", dir=server.output))
        self.path = self.folder / "transcript.txt"
        self.path.touch()
        self.journal = None
        if options.get("recover") == ["1"]:
            self.journal = ExitStack()
            self.db = self.journal.enter_context(journal(self.folder, create=True))
            profile = options.get("profile", ["auto"])[0]
            with self.db:
                self.db.execute("INSERT INTO settings VALUES (?,?,?)",
                                (self.language, self.choice[0], profile))
        self.timer = None
        self.sequence = 0
        self.buffer = tempfile.TemporaryDirectory(prefix="live-buffer-")
        self.pending = deque()
        workers = self.backend.workers if self.optimized_cpu else 1
        self.decoder = ThreadPoolExecutor(max_workers=workers)
        self.voices = Voices() if options.get("voices") == ["1"] else None
        self.warning = ""
        self.recording = (tempfile.TemporaryDirectory()
                          if options.get("refine") == ["1"] else None)
        self.tracks = {}
        self.offsets = {}
        self.progress = None
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.preparing = None
        self.speakers = None

    def prepare(self, server=None):
        idle = server.preload if server else None
        if (idle and idle.matches(self.choice) and
                idle.backend.device == self.backend.device):
            server.preload = None
            idle.timer.cancel()
            idle.claimed.set()
            self.backend = idle.backend
            self.preparing = self.pool.submit(idle.worker.join)
        elif self.optimized_cpu:
            self.preparing = self.pool.submit(import_module, "faster_whisper")
        else:
            self.preparing = self.pool.submit(prepare_backend, self.backend)
        if self.voices:
            self.speakers = self.pool.submit(prepare_speaker_imports)

    def record(self, source, millis, raw):
        if source not in self.tracks:
            path = Path(self.recording.name) / f"{source}.wav"
            stream = wave.open(str(path), "wb")
            stream.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "PCM"))
            self.tracks[source] = stream
            self.offsets[source] = millis
        self.tracks[source].writeframes(raw)

    def refine(self):
        from .browser import process
        options = {"format": ["lecture"], "language": [self.language],
                   "device": ["auto" if self.auto else "cpu"]}
        rows = []
        for index, (source, stream) in enumerate(self.tracks.items(), 1):
            self.progress = RefinementProgress(source, index, len(self.tracks),
                                               stream.getnframes() / SAMPLE_RATE)
            stream.close()
            path = Path(self.recording.name) / f"{source}.wav"
            _, checkpoint = process(path, self.folder, options, self.progress.update)
            state = json.loads(checkpoint.read_text(encoding="utf-8"))
            numbers = {}
            for segment in state["segments"]:
                identity = segment.get("speaker")
                number = numbers.setdefault(identity, len(numbers) + 1) if identity else None
                millis = self.offsets[source] + round(segment["start"] * 1000)
                rows.append((millis, caption(source, millis, segment["text"].strip(), number)))
        if not rows:
            raise ValueError("Нет речи для уточнения.")
        rows.sort(key=lambda row: row[0])
        report = self.folder / "refined.txt"
        report.write_text("".join(line + "\n" for _, line in rows), encoding="utf-8")
        return report

    def renew(self, server):
        if self.timer:
            self.timer.cancel()

        def expire():
            with server.busy:
                if server.live is self and self.timer is timer:
                    self.close(server)
        timer = threading.Timer(180, expire)
        timer.daemon = True
        self.timer = timer
        timer.start()

    def release_models(self):
        if self.timer:
            self.timer.cancel()
        self.decoder.shutdown(cancel_futures=True)
        self.pool.shutdown(cancel_futures=True)
        self.preparing = self.speakers = None
        self.voices = None
        self.backend.model = None
        if self.backend.device == "cuda":
            import torch
            torch.cuda.empty_cache()

    def close(self, server):
        complete = self.journal is not None and not self.pending
        if self.journal:
            self.journal.close()
            self.journal = None
        self.release_models()
        self.buffer.cleanup()
        server.live = None
        for stream in self.tracks.values():
            stream.close()
        if self.recording:
            self.recording.cleanup()
        if complete:
            (self.folder / ".queue.sqlite").unlink(missing_ok=True)

    def decode(self, raw):
        return decode_audio(self.backend, self.language, self.auto, raw, self.preparing)

    def decode_file(self, path):
        return self.decode(path.read_bytes())

    def accept(self, raw, options, *, preview=False):
        source = options.get("track", [""])[0]
        millis = int(options.get("ms", ["-1"])[0])
        if (source not in ("mic", "shared") or millis < 0 or
                (not preview and int(options.get("seq", ["-1"])[0]) != self.sequence)):
            raise ValueError("Нарушена последовательность фрагментов.")
        if preview:
            if self.pending:
                return {"line": ""}
            result = self.decode(raw)
            line = caption(source, millis, result.text) if result and result.text else ""
            return {"line": line}

        # Queue paths only. A slow decoder must not hold incoming PCM in browser RAM.
        path = Path(self.buffer.name) / f"{self.sequence}.pcm"
        path.write_bytes(raw)
        if self.recording:
            self.record(source, millis, raw)
        if self.journal:
            with self.db:
                self.db.execute("INSERT INTO chunks VALUES (?,?,?,?,NULL)",
                                (self.sequence, source, millis, raw))
        future = self.decoder.submit(self.decode_file, path)
        self.pending.append((source, millis, path, future))
        self.sequence += 1
        return {"queued": self.sequence}

    def collect(self, *, wait=False):
        """Only the request thread updates speakers and text, in capture order."""
        import numpy as np
        rows = []
        while self.pending:
            source, millis, path, future = self.pending[0]
            if not wait and not future.done():
                break
            result = future.result()
            line = ""
            if result and result.text:
                line = caption(source, millis, result.text)
                if self.voices and result.segments:
                    try:
                        if self.speakers:
                            self.speakers.result()
                        audio = np.fromfile(path, dtype="<i2").astype("float32") / 32768
                        line = self.voices.label(source, millis, audio, result.segments)
                    except Exception:
                        self.voices = None
                        self.warning = "Разметка голосов недоступна. Показываем источники."
                with self.path.open("a", encoding="utf-8") as output:
                    print(line, file=output)
            if self.journal:
                with self.db:
                    self.db.execute("UPDATE chunks SET audio=NULL, line=? WHERE seq=?",
                                    (line, int(path.stem)))
            rows.append({"track": source, "line": line})
            self.pending.popleft()
            path.unlink()
        return rows


def recover_session(folder):
    # Never resume microphone capture or infer speaker identities across a crash.
    backend = None

    def decode(language, device, profile, track, ms, raw):
        nonlocal backend
        if backend is None:
            choice = live_choice({"device": [device], "profile": [profile]})
            backend = live_backend(*choice)
        result = decode_audio(backend, language, device == "auto", raw)
        return caption(track, ms, result.text) if result and result.text else ""

    return recover(folder, decode)


def handle_live(handler, action, options):
    server = handler.server
    session = server.live
    if action in ("start", "prepare", "recover") and session:
        handler.send_error(409)
        return
    if action in ("preload", "unload"):
        if action == "preload" and not session and not server.preload:
            server.preload = LivePreload(server)
        elif action == "unload" and server.preload:
            server.preload.release(server, wait=False)
        handler.headers_for("application/json")
        handler.wfile.write(b"{}")
        return
    if action not in ("start", "prepare", "recover", "unfinished") and (
            not session or options.get("session") != [session.token]):
        handler.send_error(404)
        return
    try:
        if action == "unfinished":
            response = {"items": list(available(server.output))}
        elif action == "recover":
            identifier = options.get("id", [""])[0]
            if identifier not in {item["id"] for item in available(server.output)}:
                raise ValueError("Очередь недоступна. Обновите страницу.")
            if server.preload:
                server.preload.release(server)
            report = recover_session(server.output / identifier)
            history.register(report, "Встреча", "recovered")
            link = server.route + secrets.token_urlsafe(20)
            server.files[link] = report
            response = {"txt": link, "text": report.read_text(encoding="utf-8"),
                        "folder": str(report.parent)}
        elif action == "prepare" and not session:
            choice = live_choice(options)
            idle = server.preload
            if idle and idle.matches(choice):
                idle.worker.join()
            if not idle or not idle.matches(choice) or idle.phase != "ready":
                if idle:
                    idle.release(server)
                server.preload = idle = LivePreload(server, choice)
                idle.worker.join()
            if idle.error:
                raise RuntimeError("Не удалось подготовить модель. " + idle.error)
            response = {"ready": True}
        elif action == "start":
            warning = storage_warning(server.output)
            session = LiveSession(server, options)
            session.storage = warning
            session.storage_checked = time.monotonic()
            session.prepare(server)
            if server.preload:
                server.preload.release(server, wait=False)
            server.live = session
            link = server.route + secrets.token_urlsafe(20)
            server.files[link] = session.path
            history.register(session.path, "Встреча", "live")
            response = {"session": session.token, "txt": link, "folder": str(session.folder),
                        "storage": warning,
                        "model": session.backend.model_name, "device": session.backend.device,
                        "engine": "CTranslate2" if session.optimized_cpu else "PyTorch"}
        elif action in ("chunk", "preview"):
            size = int(handler.headers.get("Content-Length", 0))
            if not 0 < size <= SAMPLE_RATE * 32 or size % 2:
                raise ValueError("Некорректный размер фрагмента.")
            raw = handler.rfile.read(size)
            if len(raw) != size:
                raise ValueError("Передача звука прервалась.")
            response = session.accept(raw, options, preview=action == "preview")
        elif action == "results":
            # Return as soon as the oldest submitted fragment finishes, even when
            # background tabs throttle JS timers. Bound the wait for new uploads.
            if session.pending and options.get("follow") == ["1"]:
                wait_for_result([session.pending[0][-1]], timeout=.15)
            response = {"rows": session.collect()}
            if time.monotonic() - session.storage_checked >= 15:
                session.storage_checked = time.monotonic()
                try:
                    session.storage = storage_warning(session.folder)
                except ValueError as exc:
                    session.storage = str(exc)
            response["storage"] = session.storage
            if session.warning:
                response["warning"] = session.warning
        elif action == "stop":
            response = {"stopped": True}
            try:
                session.collect(wait=True)
                if session.recording and session.tracks and options.get("refine") == ["1"]:
                    session.release_models()
                    report = session.refine()
                    history.register(report, "Встреча", "refined")
                    link = server.route + secrets.token_urlsafe(20)
                    server.files[link] = report
                    response.update(txt=link, text=report.read_text(encoding="utf-8"))
            finally:
                session.close(server)
        else:
            handler.send_error(404)
            return
        if server.live:
            session.renew(server)
    except Exception as exc:
        response = describe_error(exc)
    try:
        handler.headers_for("application/json")
        handler.wfile.write(json.dumps(response).encode())
    except ConnectionError:
        pass  # the transcript has already been saved
