"""Bundle the release wheel, local installer and verified native uv binary."""
import hashlib
import io
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

TARGETS = {
    "linux-amd64": ("manylinux_2_17_x86_64",
                    "fa5df02fc619a3cc7a58810d6ffeb80ca1e01404b8ef7239bd1cf2103c02cacf"),
    "linux-arm64": ("manylinux_2_28_aarch64",
                    "091e942f0677f88389265c9028d64108c0641593dd8993166eae71e33fc5b5aa"),
    "macos-arm64": ("macosx_11_0_arm64",
                    "e29bf70f889e801f7dc440b51b859f005311416aa3b5c42ba9dc387c7e877c00"),
}


def build(folder, target):
    wheel, = folder.glob("transcriber-*.whl")
    platform, checksum = TARGETS[target]
    deps = folder / target
    subprocess.run([sys.executable, "-m", "pip", "download", "uv==0.12.12",
                    "--only-binary=:all:", "--no-deps", "--platform", platform,
                    "-d", str(deps)], check=True)
    uv, = deps.glob("uv-*.whl")
    if hashlib.sha256(uv.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Unexpected uv wheel for {target}")
    script = Path(__file__).with_name("install.sh")
    with tarfile.open(folder / f"Transcriber-{target}.tar.gz", "w:gz") as archive:
        def add(name, data, executable=False):
            entry = tarfile.TarInfo(f"Transcriber-{target}/{name}")
            entry.size = len(data)
            entry.mode = 0o755 if executable else 0o644
            archive.addfile(entry, io.BytesIO(data))

        add(wheel.name, wheel.read_bytes())
        add("Install.command" if target.startswith("macos") else "install.sh",
            script.read_text(encoding="utf-8").encode(), True)
        with zipfile.ZipFile(uv) as bundle:
            for name in ("uv", "LICENSE-APACHE", "LICENSE-MIT"):
                member, = [item for item in bundle.namelist() if item.endswith("/" + name)]
                add(name, bundle.read(member), name == "uv")


if __name__ == "__main__":
    build(Path(sys.argv[1]), sys.argv[2])
