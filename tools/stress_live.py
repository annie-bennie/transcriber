"""Replay PCM into the live decoder faster than wall time. No transcript is printed."""
import argparse
import gc
import json
import sys
import time
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transcriber.config import SAMPLE_RATE
from transcriber.live import LiveSession


def stream(path, seconds, chunk):
    remaining = seconds * SAMPLE_RATE
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate() != SAMPLE_RATE or wav.getnchannels() != 1
                or wav.getsampwidth() != 2 or not wav.getnframes()):
            raise ValueError("use a non-empty mono 16 kHz PCM16 wav")
        while remaining:
            data = wav.readframes(min(remaining, chunk * SAMPLE_RATE))
            if not data:
                wav.rewind()
                if not wav.readframes(1):
                    raise ValueError("truncated wave file")
                wav.rewind()
                continue
            yield data
            remaining -= len(data) // 2


def run(args, output):
    server = SimpleNamespace(output=output, live=None)
    options = {"device": [args.device], "dual": [str(int(args.dual))],
               "recover": ["1"], "language": [args.language]}
    session = LiveSession(server, options)
    started = time.monotonic()
    session.prepare()
    tracks = ["mic", "shared"] if args.dual else ["mic"]
    frames = replies = phrases = peak = 0
    process = psutil.Process()
    report_at = 600

    def drain():
        nonlocal replies, phrases
        for row in session.collect(wait=True):
            if row["track"] != tracks[replies % len(tracks)]:
                raise RuntimeError("out-of-order response")
            replies += 1
            phrases += bool(row["line"])

    try:
        for raw in stream(args.wav, args.seconds, args.chunk):
            for track in tracks:
                session.accept(raw, {"track": [track], "seq": [str(session.sequence)],
                                     "ms": [str(round(1000 * frames / SAMPLE_RATE))]})
            frames += len(raw) // 2
            peak = max(peak, len(session.pending))
            if len(session.pending) >= 16:
                drain()
            if frames >= report_at * SAMPLE_RATE or frames == args.seconds * SAMPLE_RATE:
                drain()
                gc.collect()
                info = {"seconds_per_track": round(frames / SAMPLE_RATE),
                        "wall_s": round(time.monotonic() - started, 1),
                        "device": session.backend.device, "tracks": len(tracks),
                        "sent": session.sequence, "received": replies, "nonempty": phrases,
                        "peak_queue": peak, "rss_mib": process.memory_info().rss // 2**20}
                if session.backend.device == "cuda":
                    import torch
                    info["cuda_mib"] = torch.cuda.memory_allocated() // 2**20
                print(json.dumps(info), flush=True)
                report_at += 600
        if replies != session.sequence or session.pending:
            raise RuntimeError("missing responses")
        with session.path.open(encoding="utf-8") as text:
            if sum(line.startswith("[") for line in text) != phrases:
                raise RuntimeError("caption count differs from the saved transcript")
    finally:
        session.close(server)
    if Path(session.buffer.name).exists() or (session.folder / ".queue.sqlite").exists():
        raise RuntimeError("queue not cleaned up")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--seconds", type=int, default=7200)
    parser.add_argument("--chunk", type=int, default=8, choices=range(1, 13))
    parser.add_argument("--device", choices=["cpu", "auto"], default="auto")
    parser.add_argument("--language", default="ru")
    parser.add_argument("--dual", action="store_true")
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")
    with TemporaryDirectory() as output:
        run(args, output)


if __name__ == "__main__":
    main()
