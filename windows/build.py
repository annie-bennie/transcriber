"""Build a per-user Windows x64 bootstrapper from a wheel and pinned uv."""
import hashlib
import os
import subprocess
import sys
import zipfile
from pathlib import Path

UV_SHA256 = "4a5acd0c6087970bdf210eeb1203835117f6fb8b84828604205de510f68aa6a7"


def build(folder):
    wheel, = folder.glob("transcriber-*.whl")
    uv = folder / "uv-0.12.12-py3-none-win_amd64.whl"
    if not uv.exists():
        subprocess.run([sys.executable, "-m", "pip", "download", "uv==0.12.12",
                        "--only-binary=:all:", "--no-deps", "-d", str(folder)], check=True)
    if hashlib.sha256(uv.read_bytes()).hexdigest() != UV_SHA256:
        raise ValueError("Unexpected uv wheel. Check the version and platform.")
    with zipfile.ZipFile(uv) as bundle:
        for item in ("uv.exe", "LICENSE-APACHE", "LICENSE-MIT"):
            member, = [name for name in bundle.namelist() if name.endswith("/" + item)]
            (folder / item).write_bytes(bundle.read(member))
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    source = Path(__file__).with_name("Setup.cs").resolve()
    files = [wheel.name, "uv.exe", "LICENSE-APACHE", "LICENSE-MIT"]
    subprocess.run([str(compiler), "/nologo", "/target:winexe", "/platform:x64",
                    "/codepage:65001", "/out:Transcriber-Setup.exe",
                    "/reference:System.Windows.Forms.dll", "/reference:System.Drawing.dll",
                    *[f"/resource:{name},{name}" for name in files], str(source)],
                   cwd=folder, check=True)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
