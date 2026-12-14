"""On-demand device and model inventory for the local web interface."""
import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

from . import __version__
from .check import free_gb, whisper_model_cached
from .compat import default_device

WEIGHTS = {
    "BUT-FIT/diarizen-wavlm-large-s80-md-v2":
        {"pytorch_model.bin", "config.toml", "plda.npz", "xvec_transform.npz"},
    "pyannote/wespeaker-voxceleb-resnet34-LM": {"config.yaml", "pytorch_model.bin"},
    "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim":
        {"config.json", "model.safetensors", "preprocessor_config.json"},
}
DIARIZEN, EMBEDDINGS, EMOTION = WEIGHTS


def prepare_speech():
    """Verify the pinned Whisper checksum before replacing the local checkpoint."""
    import whisper
    _, path = whisper_model_cached("turbo")
    url = whisper._MODELS["turbo"]
    expected = url.split("/")[-2]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024**2), b""):
                digest.update(block)
        if digest.hexdigest() == expected:
            return
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / path.name
        with urlopen(url, timeout=60) as response, target.open("wb") as stream:
            for block in iter(lambda: response.read(1024**2), b""):
                stream.write(block)
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError("Файл модели повреждён. Повторите загрузку.")
        os.replace(target, path)


def prepare(group):
    if group == "speech":
        prepare_speech()
        return
    from huggingface_hub import snapshot_download
    sources = {"speakers": [DIARIZEN, EMBEDDINGS], "emotion": [EMOTION]}[group]
    found = inventory()
    for repo in sources:
        if repo not in found:
            snapshot_download(repo, allow_patterns=sorted(WEIGHTS[repo] | {
                "config.json", "vocab.json", "LICENSE", "README.md"}))
    if not set(sources) <= inventory():
        raise ValueError("Загружены не все файлы. Проверьте соединение и повторите загрузку.")


def inventory():
    from huggingface_hub import scan_cache_dir
    from huggingface_hub.errors import CacheNotFound

    try:
        repos = scan_cache_dir().repos
    except CacheNotFound:
        repos = []
    found = set()
    for repo in repos:
        if repo.repo_id in WEIGHTS:
            for revision in repo.revisions:
                files = {f.file_name for f in revision.files if f.size_on_disk}
                if WEIGHTS[repo.repo_id] <= files:
                    found.add(repo.repo_id)
    return found


def status(output):
    import torch
    device = default_device()
    name = torch.cuda.get_device_name() if device == "cuda" else device.upper()
    found = inventory()
    whisper, path = whisper_model_cached("turbo")
    return {"version": __version__, "device": name,
            "temporary": free_gb(tempfile.gettempdir()), "results": free_gb(output),
            "models": {"speech": bool(whisper and path.stat().st_size),
                       "speakers": DIARIZEN in found and EMBEDDINGS in found,
                       "emotion": EMOTION in found}}
