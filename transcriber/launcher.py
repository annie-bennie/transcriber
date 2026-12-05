"""Create a per-user launcher pointing to this installation."""
import os
import platform
import plistlib
import shlex
import subprocess
import sys
from pathlib import Path


def install():
    python = Path(sys.executable)
    script = Path(__file__).resolve()
    if sys.platform == "win32":
        # Ask Windows for the actual desktop (it can be redirected to OneDrive).
        command = """
$ErrorActionPreference = 'Stop'
$shell = New-Object -ComObject WScript.Shell
$path = Join-Path ($shell.SpecialFolders.Item('Desktop')) 'Transcriber.lnk'
$link = $shell.CreateShortcut($path)
$link.TargetPath = $env:TRANSCRIBER_GUI_PYTHON
$link.Arguments = '"' + $env:TRANSCRIBER_GUI_SCRIPT + '"'
$link.Description = 'Open Transcriber in your browser'
$link.Save()
Write-Output $path
"""
        env = {**os.environ, "TRANSCRIBER_GUI_PYTHON": str(python.with_name("pythonw.exe")),
               "TRANSCRIBER_GUI_SCRIPT": str(script)}
        subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                        command], check=True, env=env)
    elif sys.platform == "darwin":
        bundle = Path.home() / "Applications" / "Transcriber.app" / "Contents"
        binary = bundle / "MacOS" / "transcriber"
        binary.parent.mkdir(parents=True, exist_ok=True)
        # A universal Python can otherwise start under Rosetta from Finder and then
        # fail to import native extensions installed by its arm64 interpreter.
        arch = platform.machine()
        command = ["/usr/bin/arch", "-" + arch, str(python), str(script)]
        binary.write_text("#!/bin/sh\nexec " + shlex.join(command) + "\n")
        binary.chmod(0o755)
        (bundle / "Info.plist").write_bytes(plistlib.dumps({
            "CFBundleExecutable": binary.name, "CFBundleName": "Transcriber",
            "CFBundleIdentifier": "local.transcriber.browser", "CFBundlePackageType": "APPL",
            "LSUIElement": True,
            "LSArchitecturePriority": [arch],
        }))
        print(bundle.parent)
    else:
        data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
        apps = data / "applications"
        apps.mkdir(parents=True, exist_ok=True)
        target = apps / "transcriber-browser.desktop"
        def argument(path):
            value = str(path).replace("%", "%%")
            for char in ('\\', '"', '$', chr(96)):
                value = value.replace(char, '\\' + char)
            return '"' + value.replace('\\', '\\\\') + '"'
        target.write_text("[Desktop Entry]\nType=Application\nName=Transcriber\n"
                          "Terminal=false\n"
                          f"Exec={argument(python)} {argument(script)}\n", encoding="utf-8")
        target.chmod(0o755)
        print(target)
    return 0


if __name__ == "__main__":
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    # Running this file directly puts transcriber/logging.py ahead of stdlib logging.
    sys.path[0] = str(Path(__file__).resolve().parent.parent)
    from transcriber.browser import serve
    serve()
