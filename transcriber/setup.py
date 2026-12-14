"""On-demand device and model inventory for the local web interface."""
import tempfile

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
    diarizen, embeddings, emotion = WEIGHTS
    return {"version": __version__, "device": name,
            "temporary": free_gb(tempfile.gettempdir()), "results": free_gb(output),
            "models": {"speech": bool(whisper and path.stat().st_size),
                       "speakers": diarizen in found and embeddings in found,
                       "emotion": emotion in found}}
