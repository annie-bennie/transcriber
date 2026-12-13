"""One loopback live session. Intensively used models stay loaded until the session ends."""
import json
import os
import re
import secrets
import tempfile
import threading
from importlib.util import find_spec
from pathlib import Path

from .asr import Transcription, excessive_word_rate, make_backend
from .compat import default_device
from .config import SAMPLE_RATE


class LiveCPUWhisper:
    device = "cpu"

    def __init__(self, model):
        self.model_name = model
        self.model = None

    def transcribe(self, audio, language):
        if self.model is None:
            import ctranslate2
            import psutil
            from faster_whisper import WhisperModel

            threads = min(12, psutil.cpu_count(logical=False) or 1, os.cpu_count() or 1)
            precision = ("int8" if "int8" in ctranslate2.get_supported_compute_types("cpu")
                         else "float32")
            self.model = WhisperModel(self.model_name, device="cpu", compute_type=precision,
                                      cpu_threads=threads)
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
        self.embedder = None

    def identify(self, source, samples):
        import numpy as np
        import torch
        if len(samples) < SAMPLE_RATE or np.max(np.abs(samples)) < .001:
            return None
        if self.embedder is None:
            from .pipeline import Transcriber
            self.embedder = Transcriber(device="cpu")._load_embedder()
            if self.embedder is None:
                raise RuntimeError("Speaker model unavailable")
        with torch.inference_mode():
            vector = self.embedder(torch.from_numpy(samples).reshape(1, 1, -1))[0]
        length = np.linalg.norm(vector)
        if not np.isfinite(length) or not length:
            return None
        vector = vector / length
        centres = self.centres[source]
        scores = [float(vector @ centre) for centre in centres]
        if not scores or max(scores) < .40:
            if len(samples) < SAMPLE_RATE * 1.5:
                return None
            centres.append(vector)
            return len(centres)
        index = int(np.argmax(scores))
        if scores[index] >= .55:
            updated = centres[index] * .8 + vector * .2
            centres[index] = updated / np.linalg.norm(updated)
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


class LiveSession:
    def __init__(self, server, options):
        self.language = options.get("language", ["ru"])[0]
        if not re.fullmatch("[a-z]{2,3}", self.language):
            raise ValueError("Проверьте код языка.")
        device = options.get("device", ["auto"])[0]
        profile = options.get("profile", ["auto"])[0]
        if device not in ("cpu", "auto") or profile not in ("auto", "quality", "fast"):
            raise ValueError("Проверьте настройки распознавания.")
        self.auto = device == "auto"
        device = default_device() if self.auto else "cpu"
        model = "base" if profile == "fast" else "turbo"
        self.optimized_cpu = device == "cpu" and find_spec("faster_whisper") is not None
        self.backend = (LiveCPUWhisper(model) if self.optimized_cpu
                        else make_backend("whisper", model, device))
        self.token = secrets.token_urlsafe(24)
        self.folder = Path(tempfile.mkdtemp(prefix="live-", dir=server.output))
        self.path = self.folder / "transcript.txt"
        self.path.touch()
        self.timer = None
        self.sequence = 0
        self.voices = Voices() if options.get("voices") == ["1"] else None
        self.warning = ""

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

    def close(self, server):
        self.timer.cancel()
        self.backend.model = None
        if self.backend.device == "cuda":
            import torch
            torch.cuda.empty_cache()
        server.live = None

    def recognise(self, raw, options, *, preview=False):
        import numpy as np
        source = options.get("track", [""])[0]
        millis = int(options.get("ms", ["-1"])[0])
        if (source not in ("mic", "shared") or millis < 0 or
                (not preview and int(options.get("seq", ["-1"])[0]) != self.sequence)):
            raise ValueError("Нарушена последовательность фрагментов.")
        audio = np.frombuffer(raw, dtype="<i2").astype("float32") / 32768
        line = ""
        if np.max(np.abs(audio)) > .0005:
            if self.optimized_cpu:
                result = self.backend.transcribe(audio, self.language)
            else:
                if self.backend.device == "cpu":
                    import torch
                    torch.set_num_threads(min(4, torch.get_num_threads()))
                result = self.backend.transcribe(audio, self.language, word_timestamps=False,
                                                 verbose=None, allow_cpu_retry=self.auto)
            if result.text:
                line = caption(source, millis, result.text)
                if not preview:
                    if self.voices and result.segments:
                        try:
                            line = self.voices.label(source, millis, audio, result.segments)
                        except Exception:
                            self.voices = None
                            self.warning = "Разметка голосов недоступна. Показываем источники."
                    with self.path.open("a", encoding="utf-8") as output:
                        print(line, file=output)
        if not preview:
            self.sequence += 1
        return line


def handle_live(handler, action, options):
    server = handler.server
    session = server.live
    if action == "start" and session:
        handler.send_error(409)
        return
    if action != "start" and (not session or options.get("session") != [session.token]):
        handler.send_error(404)
        return
    try:
        if action == "start":
            session = LiveSession(server, options)
            server.live = session
            link = server.route + secrets.token_urlsafe(20)
            server.files[link] = session.path
            response = {"session": session.token, "txt": link, "folder": str(session.folder),
                        "model": session.backend.model_name, "device": session.backend.device,
                        "engine": "CTranslate2" if session.optimized_cpu else "PyTorch"}
        elif action in ("chunk", "preview"):
            size = int(handler.headers.get("Content-Length", 0))
            if not 0 < size <= SAMPLE_RATE * 32 or size % 2:
                raise ValueError("Некорректный размер фрагмента.")
            raw = handler.rfile.read(size)
            if len(raw) != size:
                raise ValueError("Передача звука прервалась.")
            response = {"line": session.recognise(raw, options, preview=action == "preview")}
            if session.warning:
                response["warning"] = session.warning
        elif action == "stop":
            session.close(server)
            response = {"stopped": True}
        else:
            handler.send_error(404)
            return
        if server.live:
            session.renew(server)
    except Exception as exc:
        messages = [str(exc)]
        cause = exc.__cause__
        while cause:
            messages.append(str(cause))
            cause = cause.__cause__
        response = {"error": "\n".join(messages)}
    try:
        handler.headers_for("application/json")
        handler.wfile.write(json.dumps(response).encode())
    except ConnectionError:
        pass  # the transcript has already been saved
