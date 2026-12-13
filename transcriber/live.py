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
        text = " ".join(seg.text.strip() for seg in segments).strip()
        reason = excessive_word_rate({"text": text, "segments": []}, len(audio) / SAMPLE_RATE)
        if reason:
            raise RuntimeError(f"Unreliable Whisper result on CPU: {reason}")
        return Transcription([], text, self.device)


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
                seconds = millis // 1000
                label = "Микрофон" if source == "mic" else "Звук встречи"
                line = f"[{seconds // 3600:02}:{seconds // 60 % 60:02}:{seconds % 60:02}] "
                line += f"{label}: {result.text}"
                if not preview:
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
