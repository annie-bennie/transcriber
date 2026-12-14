"""Loopback-only browser UI. Each upload runs the ordinary CLI in its own process."""
import hashlib
import json
import os
import re
import secrets
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

from . import exports, history, preferences
from .config import MEDIA_EXTS
from .render import write_output
from .state import load_state, rebuild_derived, write_text_atomic
from .storage import storage_warning
from .ui_errors import describe_error


def youtube_video(link):
    url = urlsplit(link.strip())
    parts = url.path.strip("/").split("/")
    if url.scheme in ("https", "http"):
        if url.hostname == "youtu.be" and len(parts) == 1:
            video = parts[0]
        elif url.hostname in ("www.youtube.com", "youtube.com", "m.youtube.com"):
            video = (parse_qs(url.query).get("v", [""])[0] if parts == ["watch"]
                     else parts[1] if len(parts) == 2 and parts[0] in ("shorts", "live")
                     else "")
        else:
            video = ""
        if re.fullmatch(r"[a-zA-Z0-9_-]{11}", video):
            return "https://www.youtube.com/watch?v=" + video
    raise ValueError("Введите ссылку на отдельное видео YouTube.")


def progress(line):
    if "retrying recognition on cpu" in line:
        return {"stage": "Ненадёжное распознавание на GPU. Повтор на CPU",
                "reset": True}
    count = re.search(r"\]\s+(measuring|diarization: [\w -]+): (\d+)/(\d+) ", line)
    if count:
        stage = ("Анализ речи" if count[1] == "measuring" else
                 "Разделение спикеров · " + count[1].split(": ")[1])
        return {"stage": stage, "done": int(count[2]), "total": int(count[3])}
    phrase = re.match(r"^\[([\d:.]+) --> ([\d:.]+)\]\s*(.*)", line)
    if phrase:
        return {"end": phrase[2], "text": phrase[3]}
    for key in ("device", "recording duration"):
        match = re.search(rf"\]\s+{key}: (\S+)", line)
        if match:
            return {key: match[1]}
    for marker, stage in (
        ("decoding audio", "Декодирование записи"),
        ("loading whisper", "Загрузка Whisper"),
        ("whisper loaded", "Распознавание речи"),
        ("whisper done:", "Разделение спикеров"),
        ("labelling speakers", "Разметка текста"),
        ("refining speakers", "Уточнение спикеров"),
        ("loading the emotion scales", "Загрузка модели анализа речи"),
        ("measuring:", "Анализ речи"),
        ("speaker baselines:", "Сохранение результатов"),
    ):
        if marker in line:
            return {"stage": stage}
    return None


def prepare_resume(folder, source, digest, language, layout):
    """Only reuse a checkpoint for the same bytes and processing options."""
    index = folder.parent / ".unfinished"
    index.mkdir(exist_ok=True)
    if index.resolve().parent != folder.parent.resolve():
        raise ValueError("Проверьте папку незавершённых записей.")
    key = hashlib.sha256(f"{digest}:{language}:{layout}:{source.name}".encode()).hexdigest()
    marker = index / key
    resumed = False
    if marker.is_file() and not marker.is_symlink():
        name = marker.read_text(encoding="utf-8")
        if re.fullmatch(re.escape(source.stem) + r"-[a-z0-9_]+", name):
            previous = folder.parent / name
            path = previous / (source.stem + ".json")
            if (previous.resolve().parent == folder.parent.resolve()
                    and not path.is_symlink() and path.is_file()):
                state = load_state(path)
                if state and state.get("stages", {}).get("transcribe") == "done":
                    text = json.dumps(state, ensure_ascii=False)
                    write_text_atomic(folder / path.name, text)
                    resumed = True
    write_text_atomic(marker, folder.name)
    return marker, resumed


class FileJob:
    def __init__(self):
        self.started = int(time.time() * 1000)
        self.changed = threading.Condition()
        self.events = []
        self.finished = False
        self.token = secrets.token_urlsafe(24)
        self.lock = threading.Lock()
        self.worker = None
        self.cancelled = False

    def publish(self, event):
        with self.changed:
            self.events.append(event)
            self.changed.notify_all()

    def finish(self):
        with self.changed:
            self.finished = True
            self.worker = None
            self.changed.notify_all()

    def follow(self):
        index = 0
        while True:
            with self.changed:
                self.changed.wait_for(lambda: self.finished or index < len(self.events))
                if index == len(self.events):
                    return
                event = self.events[index]
                index += 1
            yield event

    def cancel(self, token):
        import psutil

        with self.lock:
            worker = self.worker
            if token != self.token or not worker or worker.poll() is not None:
                return False
            # ffmpeg and the speaker worker may outlive their parent.
            try:
                children = psutil.Process(worker.pid).children(recursive=True)
            except psutil.NoSuchProcess:
                return False
            self.cancelled = True
            worker.kill()
            for child in reversed(children):
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
            return True


def process(source, folder, options, emit, job=None):
    layout = options["format"][0]
    if source.suffix == ".json":
        state = load_state(source)
        if not state or not (state["segments"] or rebuild_derived(state)):
            raise ValueError("В JSON нет расшифровки.")
        write_output(state, folder, source.stem, text_format=layout)
        shutil.copyfile(source, folder / source.name)
    else:
        python = Path(sys.executable)
        if python.name.lower() == "pythonw.exe":
            python = python.with_name("python.exe")
        args = [str(python), "-u", "-c",
                "from transcriber.cli import run; raise SystemExit(run())",
                str(source), "--output-dir", str(folder), "--debug",
                "--language", options["language"][0], "--format", layout]
        if options["device"][0] == "cpu":
            args.extend(["--device", "cpu"])
        if layout == "lecture":
            args.append("--no-emotion")
        tail = deque(maxlen=8)
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              cwd=Path(__file__).resolve().parent.parent,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                              encoding="utf-8", errors="replace",
                              env={**os.environ, "PYTHONIOENCODING": "utf-8"}) as worker:
            if job is not None:
                with job.lock:
                    job.worker = worker
                emit({"cancel": job.token})
            for line in worker.stdout:
                tail.append(line.strip())
                event = progress(line.strip())
                if event:
                    emit(event)
            code = worker.wait()
            if job is not None and job.cancelled:
                return None
            if code:
                raise RuntimeError("\n".join(tail))
    suffix = "_lecture" if layout == "lecture" else "_speakers"
    report = folder / f"{source.stem}{suffix}.txt"
    if layout == "detailed" and not report.exists():
        report = folder / f"{source.stem}.txt"
    checkpoint = folder / f"{source.stem}.json"
    if not report.exists() or not checkpoint.exists():
        raise RuntimeError("Результат не сохранён. Проверьте журнал в папке результатов.")
    return report, checkpoint


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # the URL contains the session key

    def headers_for(self, mime, filename=None):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        if filename:
            self.send_header("Content-Disposition",
                             f"attachment; filename*=UTF-8''{quote(filename)}")
        self.end_headers()

    def do_GET(self):
        if self.path == self.server.route + "setup":
            from .setup import status
            try:
                payload = status(self.server.output)
            except Exception as exc:
                payload = describe_error(exc)
            self.headers_for("application/json")
            self.wfile.write(json.dumps(payload).encode())
        elif self.path == self.server.route + "history":
            try:
                items = [info for info, _, _ in history.entries(self.server.output)]
            except (OSError, sqlite3.Error, ValueError):
                self.send_error(503)
                return
            self.headers_for("application/json")
            self.wfile.write(json.dumps(items).encode())
        elif self.path.startswith(self.server.route + "export/"):
            identifier, _, extension = self.path.rsplit("/", 1)[-1].partition(".")
            try:
                mime, filename, content = exports.export(self.server.output, identifier,
                                                         extension)
            except (KeyError, StopIteration, OSError, sqlite3.Error, ValueError):
                self.send_error(404)
                return
            self.headers_for(mime, filename)
            self.wfile.write(content)
        elif self.path.startswith(self.server.route + "record/"):
            identifier = self.path.rsplit("/", 1)[-1]
            try:
                info, report, state = next(history.entries(self.server.output, identifier))
                info["text"] = report.read_text(encoding="utf-8")
                info["segments"] = history.segments(state, info["text"])
                info.update(history.corrections(self.server.output, identifier,
                                                info["segments"]))
            except (StopIteration, OSError, sqlite3.Error, ValueError):
                self.send_error(404)
                return
            for key, path in (("txt", report), ("json", state)):
                if path:
                    link = self.server.route + identifier + "-" + key
                    self.server.files[link] = path
                    info[key] = link
            self.headers_for("application/json")
            self.wfile.write(json.dumps(info).encode())
        elif self.path == self.server.route + "current":
            job = self.server.job
            if not job:
                self.send_response(204)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            self.headers_for("application/x-ndjson")
            for event in job.follow():
                if not self.send_event(event):
                    break
        elif self.path in (self.server.route, self.server.route + "live"):
            self.headers_for("text/html; charset=utf-8")
            page = "browser.html" if self.path == self.server.route else "live.html"
            self.wfile.write(Path(__file__).with_name(page).read_bytes())
        elif self.path in (self.server.route + "preferences.js?files",
                           self.server.route + "preferences.js?live"):
            mode = self.path.split("?")[1]
            config = {"mode": mode, "keys": list(preferences.FIELDS[mode]),
                      "values": preferences.defaults(self.server.output, mode)}
            self.headers_for("text/javascript")
            self.wfile.write(f"window.transcriberDefaults={json.dumps(config)};\n".encode())
            self.wfile.write(Path(__file__).with_name("preferences.js").read_bytes())
        elif self.path in (self.server.route + "capture.js", self.server.route + "results.js"):
            self.headers_for("text/javascript")
            script = Path(__file__).with_name(self.path.rsplit("/", 1)[1])
            self.wfile.write(script.read_bytes())
        elif self.path == self.server.route + "live/readiness":
            # Polling must not compete with start or audio uploads for server.busy.
            idle = self.server.preload
            self.headers_for("application/json")
            self.wfile.write(json.dumps({"phase": idle.phase if idle else "idle"}).encode())
        elif self.path.startswith(self.server.route + "live/progress?"):
            session = self.server.live
            options = parse_qs(urlsplit(self.path).query)
            if not session or options.get("session") != [session.token]:
                self.send_error(404)
                return
            state = session.progress.snapshot() if session.progress else {}
            self.headers_for("application/json")
            self.wfile.write(json.dumps(state).encode())
        elif self.path in self.server.files:
            path = self.server.files[self.path]
            self.headers_for("application/octet-stream", path.name)
            with path.open("rb") as stream:
                shutil.copyfileobj(stream, self.wfile)
        else:
            self.send_error(404)

    def emit(self, event):
        if getattr(self, "file_job", None):
            self.file_job.publish(event)
        if not getattr(self, "disconnected", False):
            self.disconnected = not self.send_event(event)

    def send_event(self, event):
        try:
            self.wfile.write((json.dumps(event) + "\n").encode())
            self.wfile.flush()
            return True
        except OSError:
            return False  # keep processing after the tab closes

    def do_POST(self):
        url = urlsplit(self.path)
        if self.headers.get("Origin") != self.server.origin:
            self.send_error(403)
            return
        if url.path.startswith(self.server.route + "prepare/"):
            from .setup import prepare
            group = url.path.rsplit("/", 1)[-1]
            if group not in ("speech", "speakers", "emotion"):
                self.send_error(404)
                return
            if not self.server.busy.acquire(blocking=False):
                self.send_error(409)
                return
            try:
                if self.server.live:
                    self.send_error(409)
                    return
                if self.server.preload:
                    self.server.preload.release(self.server)
                try:
                    prepare(group)
                    payload = {"ready": True}
                except Exception as exc:
                    payload = describe_error(exc)
            finally:
                self.server.busy.release()
            self.headers_for("application/json")
            self.wfile.write(json.dumps(payload).encode())
            return
        if url.path.startswith(self.server.route + "edit/"):
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 8 * 1024**2:
                    raise ValueError
                version = history.save_corrections(
                    self.server.output, url.path.rsplit("/", 1)[-1],
                    json.loads(self.rfile.read(size)))
            except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, StopIteration):
                self.send_error(400)
                return
            if version is None:
                self.send_error(409)
                return
            self.headers_for("application/json")
            self.wfile.write(json.dumps({"version": version}).encode())
            return
        if url.path in (self.server.route + "preferences/files",
                        self.server.route + "preferences/live"):
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 1024:
                    raise ValueError
                preferences.save(self.server.output, url.path.rsplit("/", 1)[1],
                                 json.loads(self.rfile.read(size)))
            except (ValueError, OSError):
                self.send_error(400)
                return
            self.headers_for("text/plain")
            return
        if url.path == self.server.route + "cancel":
            job = self.server.job
            if job and job.cancel(parse_qs(url.query).get("id", [""])[0]):
                self.headers_for("text/plain")
            else:
                self.send_error(409)
            return
        if url.path.startswith(self.server.route + "live/"):
            from .live import handle_live
            if not self.server.busy.acquire(blocking=False):
                self.send_error(409)
                return
            try:
                handle_live(self, url.path.rsplit("/", 1)[-1], parse_qs(url.query))
            finally:
                self.server.busy.release()
            return
        if url.path == self.server.route + "quit":
            if not self.server.busy.acquire(blocking=False):
                self.send_error(409)
                return
            if self.server.live:
                self.server.busy.release()
                self.send_error(409)
                return
            if self.server.preload:
                self.server.preload.release(self.server)
            self.headers_for("text/plain")
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        if url.path != self.server.route:
            self.send_error(403)
            return
        if not self.server.busy.acquire(blocking=False):
            self.send_error(409)
            return
        try:
            if self.server.live:
                self.send_error(409)
                return
            if self.server.preload:
                self.server.preload.release(self.server)
            self.headers_for("application/x-ndjson")
            options = parse_qs(url.query)
            link = youtube_video(options["youtube"][0]) if "youtube" in options else None
            name = Path("YouTube") if link else Path(options["name"][0])
            suffix = name.suffix.lower()
            size = int(self.headers.get("Content-Length", 0))
            if ((not link and (suffix not in MEDIA_EXTS | {".json"} or size <= 0))
                    or options["format"][0] not in ("lecture", "detailed")
                    or not re.fullmatch("[a-z]{2,3}", options["language"][0])):
                raise ValueError("Проверьте формат файла и код языка.")
            warning = storage_warning(self.server.output, size)
            if warning:
                self.emit({"warning": warning})
            stem = re.sub(r"[^\w .-]", "_", name.stem)[:55].strip(" .") or "audio"
            folder = Path(tempfile.mkdtemp(prefix=stem + "-", dir=self.server.output))
            with tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / (stem + suffix)
                if link:
                    from .sources import fetch_one
                    self.emit({"stage": "Загрузка аудио с YouTube", "folder": str(folder)})
                    source = fetch_one({"url": link, "title": "YouTube"}, Path(tmp))
                    if not source:
                        raise ValueError("YouTube не предоставил аудио. Проверьте доступ "
                                         "к видео или выберите скачанный файл.")
                else:
                    digest = self.copy_upload(source, size)
                # Only expose jobs once the input no longer depends on the client.
                self.connection.settimeout(5)
                job = self.file_job = self.server.job = FileJob()
                self.emit({"stage": "Подготовка", "folder": str(folder),
                           "started": job.started, "name": name.name, "warning": warning})
                marker = None
                if suffix == ".json":
                    self.emit({"stage": "Форматирование сохранённого текста"})
                elif not link:
                    marker, resumed = prepare_resume(folder, source, digest,
                                                     options["language"][0],
                                                     options["format"][0])
                    if resumed:
                        self.emit({"resume": True})
                result = process(source, folder, options, self.emit, job)
                if result is None:
                    self.emit({"cancelled": True,
                               "saved": (folder / (source.stem + ".json")).exists()})
                    return
                report, checkpoint = result
                if (marker and marker.exists()
                        and marker.read_text(encoding="utf-8") == folder.name):
                    marker.unlink(missing_ok=True)
            links = {}
            for key, path in (("txt", report), ("json", checkpoint)):
                link = self.server.route + secrets.token_urlsafe(16)
                self.server.files[link] = path
                links[key] = link
            kind = "youtube" if "youtube" in options else "file"
            identifier = history.register(report, source.stem, kind, checkpoint)
            self.emit({"result": report.read_text(encoding="utf-8"),
                       "record": identifier, **links})
        except Exception as exc:
            self.emit(describe_error(exc))
        finally:
            if getattr(self, "file_job", None):
                self.file_job.finish()
            self.server.busy.release()

    def copy_upload(self, source, size):
        digest = hashlib.sha256()
        total = size
        reported = -5
        with source.open("wb") as stream:
            while size:
                block = self.rfile.read(min(size, 1024 * 1024))
                if not block:
                    raise ValueError("Передача файла прервалась.")
                stream.write(block)
                digest.update(block)
                size -= len(block)
                percent = (total - size) * 100 // total
                if percent >= reported + 5 or not size:
                    self.emit({"stage": "Копирование файла", "done": total - size,
                               "total": total})
                    reported = percent
        return digest.hexdigest()


def serve(output_dir=None):
    # Docker forwards a host loopback port to the container's network interface.
    container = bool(os.environ.get("TRANSCRIBER_IMAGE_VARIANT"))
    bind = ("0.0.0.0", 8765) if container else ("127.0.0.1", 0)
    with ThreadingHTTPServer(bind, Handler) as server:
        server.output = Path(output_dir or Path.home() / "Transcripts").resolve()
        server.output.mkdir(parents=True, exist_ok=True)
        server.busy = threading.Lock()
        server.files = {}
        server.job = None
        server.live = None
        server.preload = None
        server.route = "/" + secrets.token_urlsafe(24) + "/"
        server.origin = f"http://127.0.0.1:{server.server_port}"
        address = server.origin + server.route
        print(f"open {address} in your browser. press Ctrl+C to stop.", flush=True)
        if not container:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0
