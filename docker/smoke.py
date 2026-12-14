"""Offline checks for each published architecture, including the real entrypoint."""
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import torch


def main():
    assert os.getuid() != 0
    assert bool(torch.version.cuda) == (os.environ["TRANSCRIBER_IMAGE_VARIANT"] == "cu128")
    subprocess.run(["transcribe", "--check"], check=True)
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / (Path(tmp).name + ".json")
        source.write_text(json.dumps({
            "source": {"name": "example.wav"}, "stages": {"transcribe": "done"},
            "speakers": ["A"], "segments": [
                {"speaker": "A", "start": 0, "end": 1, "text": "Hello."}
            ],
        }))
        subprocess.run(["transcribe", str(source), "--format", "lecture"], check=True)
        report = Path("/out") / (source.stem + "_lecture.txt")
        assert report.read_text().strip() == "A: Hello."
        report.unlink()
    with subprocess.Popen(["transcribe", "--ui"], stdout=subprocess.PIPE, text=True) as app:
        try:
            address = app.stdout.readline().split()[1]
            assert address.startswith("http://127.0.0.1:8765/")
            for suffix in ("", "live", "capture.js"):
                with urlopen(address + suffix, timeout=10) as response:
                    assert response.status == 200 and response.read()
        finally:
            app.terminate()


if __name__ == "__main__":
    main()
