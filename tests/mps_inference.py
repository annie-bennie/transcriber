"""Probe each production model independently on a synthetic macOS speech sample."""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import soundfile as sf
import torch

from transcriber.asr import WhisperBackend
from transcriber.audio import decode_audio
from transcriber.diarizen import helper
from transcriber.emotion import DimensionalEmotion


def main(stage):
    root = Path(os.environ["RUNNER_TEMP"])
    audio = decode_audio(root / "speech.aiff")
    assert torch.backends.mps.is_available()
    assert len(audio) > 16000 and abs(audio).max() > 0.01
    if stage == "whisper":
        backend = WhisperBackend("turbo", "mps")
        assert next(backend.load().parameters()).device.type == "mps"
        result = backend.transcribe(audio, "en")
        print(result.text)
        assert "garden" in result.text.lower() and any(s["words"] for s in result.segments)
    elif stage == "diarizen":
        wav = root / "speech.wav"
        output = root / "turns.json"
        sf.write(wav, audio, 16000)
        subprocess.run([sys.executable, str(helper()), "--input", str(wav),
                        "--output", str(output), "--device", "mps"], check=True)
        result = json.loads(output.read_text())
        print(result)
        assert result["device"].startswith("mps") and result["turns"]
        assert all(0 <= start < end and speaker for start, end, speaker in result["turns"])
    elif stage == "emotion":
        model = DimensionalEmotion(device="mps")
        assert next(model.model.parameters()).device.type == "mps"
        row, = model.measure([audio], 16000)
        print(row)
        assert row and all(math.isfinite(row[k]) for k in ("arousal", "dominance", "valence"))
    elif stage == "report":
        state = json.loads((root / "report/speech.json").read_text())
        for key in ("transcribe", "diarize", "analyze"):
            assert state["stages"][key] == "done", key
        assert state["diarization"] and "garden" in state["text"].lower()
        assert any(seg.get("words") for seg in state["asr_segments"])
        assert any(unit.get("arousal") is not None for unit in state["emotion_units"])
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    main(sys.argv[1])
