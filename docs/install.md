# installation

[← back to readme](../README.md)

## the environment

The standard installation uses one Python environment for Whisper, DiariZen and the
emotion models. The Windows and Unix installers, the Docker build and the Python
package all use `requirements.txt`. It includes the fork of `pyannote.audio` required
by DiariZen. Install the matching PyTorch build first as shown below.

For the standard installation and your first recording, follow the
[quick start](../README.md#first-transcript). The installer creates `.venv` and runs
`--check`. To install CPU-only PyTorch, use `.\install.ps1 -Cpu` on Windows or
`sh install.sh --cpu` on Linux. To choose another environment directory, pass
`-Venv <path>` on Windows or `--venv <path>` on Linux.

## windows setup (x64)

for releases that include `Transcriber-Setup.exe`, download that asset from the
project release page and open it. the installer is unsigned. it is not included
in v0.9.1. choose **Установить** to install for the current user. if an nvidia
driver is detected, setup chooses CUDA unless you tick **Только CPU**.

setup includes the application wheel and uv. it downloads python 3.12 and
the runtime dependencies, runs the environment check and adds a desktop shortcut.
the application lives in `%LOCALAPPDATA%\Programs\Transcriber`. the installation
log is `install.log` in that folder. the command line is still available at
`env-<version>\Scripts\transcribe.exe` inside it. the first transcription downloads model
weights separately. no powershell install script is required.

to build from a windows x64 checkout with python and the .NET Framework compiler:

```powershell
python -m pip wheel . --no-deps -w dist
python windows/build.py dist
```

use a clean dist directory. the installer test in GitHub Actions uses a separate
folder and does not change desktop shortcuts.

## desktop archives for linux and apple silicon

for releases that include desktop archives, choose one file and extract it.
these archives are not in v0.9.1. they include uv and the application wheel.
the installer downloads python and dependencies into your user directory.
allow several gigabytes and keep the installer open until the check finishes.

| archive | run from the extracted directory | shortcut |
|---|---|---|
| `Transcriber-linux-amd64.tar.gz` | `sh install.sh` | applications menu |
| `Transcriber-linux-arm64.tar.gz` | `sh install.sh` | applications menu |
| `Transcriber-macos-arm64.tar.gz` | `sh Install.command` | `~/Applications/Transcriber.app` |

linux x86-64 selects CUDA when `nvidia-smi` succeeds. use `sh install.sh --cpu`
to force the cpu build. linux arm64 uses CPU. apple silicon uses the native
PyTorch build with MPS support. if macOS blocks an unsigned download, use the
Homebrew installation in the readme.

the command-line executable is `~/.local/share/transcriber/env-<version>/bin/transcribe`
on linux (under `$XDG_DATA_HOME` if set) or
`~/Library/Application Support/Transcriber/env-<version>/bin/transcribe` on macOS.
you can remove the extracted archive folder after a successful installation.

## updating

finish any recordings and stop the local server. download the new desktop installer
for your platform from the same project release page and run it again. each
version uses its own environment. the installer checks it before updating the
desktop shortcut. previous version directories remain available for rollback.
to restore one, run its `transcribe --install-shortcut` with the full path above.
running setup again for the same version repairs that environment in place.

the homebrew command is `brew upgrade annie-bennie/transcriber/transcriber`.
recreate its launcher with `transcribe --install-shortcut`. for docker, pull the
new tag and run with the same model volume and output mount. for any method,
keep using the same results directory. include hidden files when backing it up
so the history, saved corrections and preferences travel with the transcripts.

## manual installation

Use Python 3.10, 3.11 or 3.12. DiariZen requires NumPy 1.26.4.

On Windows, open PowerShell in the extracted project folder. These commands
also work when PowerShell script execution is disabled. Use `cpu` in place of
`cu128` for a CPU-only installation. Run each command after the previous one succeeds.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\transcribe.bat --check
.\transcribe.bat "lecture.mp4" --language ru
```

On Linux, start by creating and activating the environment:

```bash
git clone https://github.com/annie-bennie/transcriber.git && cd transcriber
python -m venv .venv
source .venv/bin/activate
```

torch first: matched to the hardware, and at 2.8.0 exactly. left to pip it arrives as whatever
build pypi offers, which on windows has no cuda at all.

```bash
# nvidia, rtx 50xx (blackwell) included
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
# no gpu
pip install torch==2.8.0+cpu torchaudio==2.8.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu
```

then everything else, in one step:

```bash
pip install -r requirements.txt
# or, as a package with a `transcribe` command:
pip install -e .
```

diarizen and its fork of pyannote are not on pypi, so they come from an archive of a pinned
commit on github — this needs the network, not git. ffmpeg comes with the rest; one already on
the PATH is used first.

Check the installation from the activated environment. The torch line reports
`device: cuda` or `device: cpu`.

```bash
python transcribe.py --check
```

followed exactly as written on windows 11 with an rtx 5080: about 7 minutes for torch, 3 for
the rest, 7.9 GB on disk, and a two-minute recording transcribed in 43 s.

optional extras:

```bash
pip install -e ".[voice]"   # jitter, shimmer, HNR
pip install -e ".[bench]"   # public-dataset benchmarks, tools/benchmark.py
pip install -e ".[url]"     # a youtube link or playlist as the input
```

## recognition only

For a local recording that only needs text and word timestamps, create and activate
a Python 3.10–3.12 environment in the source checkout and install the CPU build:

```sh
python -m pip install torch==2.8.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-core.txt
python transcribe.py --check --no-diarize --no-emotion
python transcribe.py "lecture.mp4" --language ru --no-diarize --no-emotion
```

## docker instead

docker downloads the image on the first run. use linux containers. there is no need to
install python, ffmpeg or the project itself on the host.

| tag at `ghcr.io/annie-bennie/transcriber` | runs on |
|---|---|
| `0.9.1` (rolling tags `latest`, `cpu`) | amd64 and arm64, including apple silicon, on cpu |
| `0.9.1-cuda` (rolling tag `cuda`) | amd64 with an nvidia gpu |

the 0.9.1 download is about 467 MB on arm64, 659 MB on amd64 or 4.41 GB with cuda,
before model weights. allow more space on disk for the unpacked image.
for the apple gpu use the native homebrew install. the container runs linux.
for the browser, create a writable `transcripts` folder once, then run one of these
commands in powershell, bash or zsh:

```sh
docker run --rm -p 127.0.0.1:8765:8765 -v transcriber-models:/models -v "${PWD}/transcripts:/out" ghcr.io/annie-bennie/transcriber:0.9.1 --ui
docker run --rm --gpus all -p 127.0.0.1:8765:8765 -v transcriber-models:/models -v "${PWD}/transcripts:/out" ghcr.io/annie-bennie/transcriber:0.9.1-cuda --ui
```

open the full link from the terminal, including the access token. keep the port bound to
`127.0.0.1` and the link private. the browser handles microphone and shared audio access.
results stay in `transcripts` after the container stops. on linux the container user
(uid 1000) needs write access to that folder.

for the command line, run this beside `meeting.mp4` with the same results folder:

```sh
docker run --rm -v "${PWD}:/in:ro" -v "${PWD}/transcripts:/out" -v transcriber-models:/models ghcr.io/annie-bennie/transcriber:0.9.1 "meeting.mp4" --language ru
```

the input mount is read-only. the first transcription downloads about 2.5 GB of
weights to the shared `transcriber-models` volume. no hugging face token needed.
once the models you use are cached, add `--network none` after `--rm` for local
files on the command line. the browser needs the port and youtube needs the network.

from a checkout you can also run it through compose, naming the folder with the recordings and the folder for results:

```bash
INPUT_DIR=/path/to/recordings OUTPUT_DIR=/path/to/results \
  docker compose -f docker/compose.yaml run --rm transcriber "meeting.mp4" --language ru
```

`transcriber-gpu` instead of `transcriber` uses the card. in powershell, set the two folders
first with `$env:INPUT_DIR="C:\recordings"` and `$env:OUTPUT_DIR="C:\results"`.

to build your own images from the repository root:

```sh
docker build -f docker/Dockerfile -t transcriber:cpu .
docker build -f docker/Dockerfile -t transcriber:gpu --build-arg TORCH=cu128 .
```

use `transcriber:cpu` or `transcriber:gpu` in place of the registry image in `docker run`.

- **diarizen is the only speaker engine in the image.** one environment means diarizen's own
  fork of pyannote 3.1.1, so the pyannote 4 pipelines are not there, and neither is plda. on an
  hour of dialogue scored against hand-corrected labels, plda changed nothing — 27 of 28 lines
  and 22 of 23 boundaries right with or without it — but that reference is small. it also makes
  the image non-commercial as built: diarizen's weights are CC-BY-NC, see the licence table in
  the readme.
- **the build sees only the code.** `.dockerignore` denies everything else, so recordings lying
  in the project folder never reach the docker daemon.
- **gpu on windows** needs docker desktop with the wsl2 backend; on linux, the nvidia container
  toolkit. check with `docker run --rm --gpus all debian:bookworm-slim nvidia-smi`.
- the gpu image prints *failed to launch triton kernels*: triton needs a compiler the image
  deliberately does not carry, so whisper uses its slower word-timing code. results are the same.

## which interpreter the launchers use

`transcribe.sh` and `transcribe.bat` look for one in this order: `TRANSCRIBE_PYTHON`, a
`.venv` or `venv` inside the project, an activated environment, the system python. if the one
they land on has no dependencies installed they say so and stop, rather than failing ten
frames into an import.

so an environment kept somewhere else is named once:

```bash
export TRANSCRIBE_PYTHON=/path/to/env/bin/python             # macos, linux
setx TRANSCRIBE_PYTHON "C:\path\to\env\Scripts\python.exe"   # windows, permanently
```

`setx` writes to the registry and takes effect in a **new** terminal.

`python transcribe.py` and the installed `transcribe` command ignore all of this — they run
under whatever interpreter invoked them.

## model access

the default environment needs no hugging face account at all: diarizen, the voice embedding
model and the emotion scales are openly downloadable. checked by running the docker image on an
empty model cache with no token set.

a token is needed only for the
[optional pyannote 4 environment](#optional-pyannote-4-with-plda), whose models are gated:

1. accept the conditions on both pages:
   - https://hf.co/pyannote/speaker-diarization-3.1
   - https://hf.co/pyannote/segmentation-3.0
2. optionally also https://hf.co/pyannote/speaker-diarization-community-1 — plda comes from
   there.
3. log in:

```bash
huggingface-cli login
# or
export HF_TOKEN=hf_...
```

if a model does not load, the log says which one and links the page to accept.

## optional: pyannote 4 with plda

the default environment runs diarizen's own fork of pyannote 3.1.1. pyannote 4 adds two
things: plda, which makes speaker refinement more decisive on short turns, and pyannote's own
pipelines (3.1, community-1) as speaker engines. on an hour of dialogue scored against
hand-corrected labels plda changed nothing — 27 of 28 lines and 22 of 23 boundaries right either
way — so most setups do not need it.

pyannote 4 and diarizen's fork install under one package name, so this is a second
environment, and diarizen keeps running from the first one as a subprocess:

```bash
python -m venv .venv-pyannote
# activate it, install torch 2.8.0 exactly as above, then:
pip install -r requirements-pyannote.txt
```

run the pipeline from this environment and point it at the default one, in any of three ways:

```bash
# a flag
python transcribe.py "meeting.mp4" --diarizen-python .venv/bin/python

# an environment variable
export DIARIZEN_PYTHON=/path/to/.venv/bin/python
setx DIARIZEN_PYTHON "C:\path\to\.venv\Scripts\python.exe"    # windows, permanently

# or name the default environment .venv-diarizen/ next to the project
```

the pyannote models are gated — see [model access](#model-access).

## checking it works

```bash
python transcribe.py --check      # the machine: torch, the card, ffmpeg, models, disk
python tests/test_pipeline.py     # the logic: no models, a couple of seconds
./transcribe.sh "some.mp4"
```

`--check` exits with 1 when something essential is missing, so it works as a smoke test in a
script. it names the command to run for each missing piece.

in the log, `pyannote.audio: 3.1.1` and `diarization (diarizen, …)` mean the default
environment is the one running.
