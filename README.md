# transcriber

local transcription of meetings, lectures and interviews — with who spoke, what they said,
and how it sounded.

the recording stays on your machine. the first run downloads the models.

## first transcript

**docker (linux containers)**

from a folder where you want to keep the results, in powershell, bash or zsh:

```sh
mkdir transcripts
docker run --rm -p 127.0.0.1:8765:8765 -v transcriber-models:/models -v "${PWD}/transcripts:/out" ghcr.io/annie-bennie/transcriber:0.9.1 --ui
```

open the full link printed in the terminal. docker picks the cpu image for amd64
or arm64. for nvidia on amd64, add `--gpus all` after `--rm` and use
`0.9.1-cuda`. no python install or source checkout needed.
[docker details and command-line examples](docs/install.md#docker-instead)

**macos (apple silicon, homebrew)**

```sh
brew tap annie-bennie/transcriber https://github.com/annie-bennie/transcriber.git
brew install annie-bennie/transcriber/transcriber
transcribe --check
transcribe "class.mp4" --language ru
```

homebrew installs python and the models' runtime dependencies. the check prints
`device: mps` when the apple gpu is available. weights download on the first run.

**from the source zip**

the [v0.9.1 release](https://github.com/annie-bennie/transcriber/releases/tag/v0.9.1)
includes the source zip and a python wheel. the install scripts below pick the torch
build for your machine. for a standalone `transcribe` command, see
[install from the wheel](#install-from-the-wheel).

you need python 3.10–3.12 or `uv`, which can fetch python for you.
[download v0.9.1](https://github.com/annie-bennie/transcriber/archive/refs/tags/v0.9.1.zip),
unzip it and open a terminal in the folder with the install scripts.
the example uses a russian recording. replace `class.mp4` with your file and
`ru` with its language code.

**windows (powershell)**

```powershell
.\install.ps1
.\transcribe.bat "class.mp4" --language ru
```

if powershell says `running scripts is disabled`, keep the current policy and use
the [manual windows installation](docs/install.md#manual-installation). it calls the
environment's `python.exe` directly and works with the v0.9.1 source zip.

**linux**

```sh
sh install.sh
sh transcribe.sh "class.mp4" --language ru
```

the installer runs once and sets up whisper, diarizen and the emotion models in one
environment. look for `ready to run` at the end. the torch line says `device: cuda`
when a supported nvidia gpu is available, or `device: cpu` otherwise. to check again,
run `.\transcribe.bat --check` or `sh transcribe.sh --check`. to use the cpu even
with a card installed, add `--device cpu` to the transcription command.

when the run finishes, open the `transcripts` folder next to your recording.
`class_speakers.txt` is the transcript (`class.txt` if no speakers were found).
`class.json` is the saved result you can draw other text formats from.

## in a browser

available on Windows, macOS and Linux. once installed, run

```sh
transcribe --ui
```

from a checkout, use `python transcribe.py --ui` with the project's python.
leave the terminal open. if the browser doesn't open, copy the local address
printed there. press Ctrl+C in the terminal when you're done.

the desktop install scripts create a launcher. for a wheel or Homebrew
installation, run `transcribe --install-shortcut` once (from a checkout,
use `python transcribe.py --install-shortcut`). open **Transcriber** on your
Windows desktop, in your user's Applications folder on macOS, or in your
Linux application menu. the shortcut uses this exact installation, so recreate
it if you move the project or environment. use the button at the bottom of the
page to stop the local server. closing the tab alone leaves it running.

the interface is in russian. pick an audio or video file, or paste a YouTube video link. choose the language and text format.
open **Первый запуск и проверка моделей** to see the automatic device, available
space and cached file models. checking the inventory does not download weights.
use **Скачать** next to a missing group to download it before your first file.
**Проверить и восстановить** checks the Whisper checksum and downloads a replacement
if needed. the live CPU engine can require its own separate model download.
the optional **Проверить обновления на GitHub** button checks for a newer
stable release. it contacts GitHub only when pressed, without sending your
recordings or preferences. it opens a release link for you to review.
use **Запомнить** to save defaults separately for files and live meetings in the
results directory. links, filenames, audio device ids and consent to keep audio
for recovery or refinement are never part of these defaults.
device selection is automatic unless you choose CPU. phrases appear as Whisper
processes the file. the page shows the current position in the recording.
stages that don't report a total show elapsed time without a percentage.
speaker labels and formatting come at the end. you can also open a saved JSON to change the text
format without running the models again.

after the file has been copied or the youtube download has finished, you can
reload the page or reopen the same local link to see the latest job. keep the
local server running. cancelling recognition stops the worker and keeps any
json checkpoint already written. live capture needs its tab to stay open.

select multiple files to run them one at a time with the same settings. keep
the tab open for the queue. only the current file has reached the server.
you can cancel that file or stop the queue after it finishes. a failed file
doesn't stop the following ones. find completed results in **Мои записи**.

to resume an interrupted local file after restarting the app, select the same
recording with the same filename, language and text format. the app checks the file contents
and copies the saved checkpoint to a new result folder. the first checkpoint
is written after speech recognition finishes. earlier interruptions restart
recognition. keep the results folder and its `.unfinished` index together.

the recording stays on your computer. allow space for a temporary copy and
the first model downloads. each run gets its own folder under `~/Transcripts`
(change it with `--ui --output-dir PATH`). open the finished text in the
browser or download a copy of the TXT or JSON.

**Мои записи** lists new browser results and live sessions in the current output
directory. search by name and open a transcript without loading any models.
the local `.transcriber.sqlite` index stores metadata and relative filenames.
older recordings and CLI results are not scanned. open an existing JSON in
the file picker to add a copy to the list.
open a result to switch between the original, speaker paragraphs, plain text
and timestamped lines. copy or download the selected view without rerunning recognition.
**Исправить текст и имена** lets you edit phrases and rename a speaker throughout
the recording. saved corrections live in the local index, including any text
you changed. keep the index with your recordings when moving them. the original
TXT and JSON stay unchanged. removing a recording folder manually leaves its
metadata and corrections in the index.
**Экспорт с сохранёнными правками** downloads a Markdown or Word (DOCX) document with one
paragraph per speaker turn, including saved names and corrections.
SRT and WebVTT subtitles are available for results with start and end times for each
segment. live TXT records have start times only.

### live transcription (experimental)

open the live link above the file picker. select a microphone, meeting audio,
or both. for a call in headphones, select both, share the meeting tab and tick
the browser's audio checkbox. for desktop apps, select a screen or window
with audio when the browser offers it. if your OS exposes a loopback or virtual
audio input, click the device list button and select it as the meeting source.
the level meters show which sources are receiving sound.

on cuda with at least 6 GiB free, opening the live page preloads a cached
turbo model. the green indicator means the model is ready. idle weights are
released after two minutes, when you leave the page or when you change models.
opening the page alone never downloads weights or turns on the microphone.

click start to prepare the selected model. the first download can take several
minutes. capture starts after preparation and permission to use the source.
if the browser needs a fresh click to share a tab, click start again when
prompted. check for the recording status before you begin speaking.

the live page shows provisional words in italics while you speak. completed
phrases replace them after a pause. during continuous speech, the app sends
up to 8 seconds of audio at a time on cuda and 12 seconds elsewhere. turn off
previews to reduce the load on slower devices. microphone and meeting audio
get separate labels and timestamps.
the server saves each recognised phrase to TXT. stop capture to finish the
last fragment and download the complete transcript. latency depends on the
model and processing queue. turbo is the default on both GPU and CPU. on
x86-64, CPU capture uses CTranslate2 with INT8 when the processor supports it.
the first CPU run downloads a separate converted copy of the model. select
base for lower latency on a slower machine. with both sources selected and
at least eight available physical cores, CTranslate2 can process two chunks
at a time. completed phrases are saved in the order the chunks arrived.

if recognition falls behind, unprocessed audio waits in a local temporary
folder. allow about 115 MB per hour of queued audio per source. processed
chunks are removed as the transcript is written. keep the tab open after
stopping until the queue drains. this buffer is temporary and does not
recover a session after a crash by default.

for crash recovery, enable **Восстановление очереди после сбоя** before starting.
this keeps an extra local copy of pending audio in the result folder, replacing
each chunk with text as it finishes. after a crash, reopen live transcription
with the same output directory and choose the interrupted recording. recovery
writes `recovered.txt` without starting the microphone. pending chunks get source
labels only. audio that never reached the server and the optional refinement
pass cannot be recovered. the queue is removed on success. otherwise it stays
until you recover it or delete the recording folder.

enable speaker recognition to label voices within each source. short turns
can stay unlabelled and a single speech segment can contain several voices.
for a second pass after stopping, enable refinement before you start. this
temporarily stores audio on disk, processes each source in full and removes
the temporary audio when processing finishes. the live TXT stays alongside
the refined version. speaker numbers can change during refinement. the page
shows each source and stage, with a time estimate when progress is measurable.

after stopping, open the speaker names section to rename labels across the
displayed text. download the edited TXT to keep your changes.

## install from the wheel

with python 3.10–3.12 installed, create an environment in a folder of your choice.
the wheel works without a copy of the source tree.

**windows (powershell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**linux**

```sh
python3 -m venv .venv
. .venv/bin/activate
```

in the active environment, install torch for your hardware. for a supported nvidia
gpu, use the cuda 12.8 build:

```sh
python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

<details>
<summary>cpu-only machines: use this torch command instead</summary>

```sh
python -m pip install torch==2.8.0+cpu torchaudio==2.8.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu
```

</details>

then install the release wheel and run the check. pip fetches the remaining
dependencies. the model weights download on the first transcription.

```sh
python -m pip install "https://github.com/annie-bennie/transcriber/releases/download/v0.9.1/transcriber-0.9.1-py3-none-any.whl"
transcribe --check
transcribe "class.mp4" --language ru
```

with cuda available, the check prints `device: cuda` and the card name.
transcription uses that gpu automatically. if cuda is unavailable at startup,
the default is `device: cpu`.

if you already downloaded the `.whl`, pass its local path to `python -m pip install`
in place of the url. while the environment is active, `transcribe` works from any
folder and takes the same arguments as the launchers below.

## what it produces

### lecture text

for a lecture or an interview you just want to read, add `--format lecture`.
consecutive lines from one speaker become a paragraph. when another person speaks,
a new paragraph starts. the words stay in their original order.

```text
SPEAKER_01: so what happened next

SPEAKER_00: i honestly do not know
```

if you already have the json, you can write `transcripts/class_lecture.txt` straight
from it. this also works after the recording has been moved or deleted.

```powershell
.\transcribe.bat "transcripts/class.json" --format lecture
```

on linux, use `sh transcribe.sh` with the same arguments. for a fresh recording,
you can also skip measuring emotions when all you need is the text and speakers:

```sh
sh transcribe.sh "class.mp4" --language ru --format lecture --no-emotion
```

### detailed transcript

the default txt keeps the time of each line, the speaker and the measurements:

```
[SPEAKER_01 05:12-05:14] (aro +2.3σ | -19dB ↑7dB | pitch 254Hz ↑6st): so what happened next
[SPEAKER_00 05:15-05:17] (-27dB | pitch 138Hz): i honestly do not know

Dialogue
  duration 42:10, speech 36:24, silence 14%
  floor changes 204, of them over someone else's speech 11
  response latency: median +0.35 s, latches without a pause 48
  SPEAKER_00: spoke 19:50 (54% of speech), turns 103, median 3.2 s
      rate 4.2 syl/s, pause within a turn 0.31 s, interrupted 5, backchannelled 9
      scales: arousal 0.61, valence 0.53, dominance 0.62 (over 228 utterances)
```

every mark is a deviation from that speaker's own norm in this recording, each in the unit
the measure has: decibels for loudness, semitones for pitch, σ where there is no unit. the
baselines they are measured against sit at the top of the same file.

the json holds everything the txt shows and a good deal more — word timestamps, per-speaker
baselines, confidence flags, and a block explaining how to read every number. it is the
interface for anything downstream.

## what it does

| stage | tool |
|---|---|
| decoding | [ffmpeg](https://ffmpeg.org/) |
| speech recognition | [whisper](https://github.com/openai/whisper), word-level timestamps |
| speaker separation | [DiariZen](https://github.com/BUTSpeechFIT/DiariZen) in the standard installation; see [speaker benchmarks](docs/diarization.md) for the optional pyannote engine |
| emotion | [audeering MSP-Dim](https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim) — arousal, dominance, valence |
| loudness, pitch, dialogue statistics | arithmetic over the waveform, no models |
| voice quality (optional) | [praat](https://github.com/YannickJadoul/Parselmouth) — jitter, shimmer, HNR |
| input from a url | [yt-dlp](https://github.com/yt-dlp/yt-dlp) — one video or a playlist, audio only |

emotion is three numbers rather than a label. a label answers "what was that"; the numbers
answer "how did this person change", and only the second question survives being asked
across recordings and languages. the reasoning and the measurements are in
[docs/measurements.md](docs/measurements.md).

## documentation

- [docs/install.md](docs/install.md) — installation, model access, Docker and optional environments
- [docs/usage.md](docs/usage.md) — every option, common combinations, resuming after a crash
- [docs/output.md](docs/output.md) — json structure, txt marks, units of analysis
- [docs/measurements.md](docs/measurements.md) — what the numbers mean and how far to trust them
- [docs/diarization.md](docs/diarization.md) — choosing an engine, benchmark results
- [docs/benchmarks.md](docs/benchmarks.md) — reproducing the numbers on your own data
- [docs/development.md](docs/development.md) — source layout, evaluation tools, and checks

## requirements

allow about 2.5 GB for the model weights in addition to the python environment.
subsequent runs reuse the downloaded weights. a supported nvidia gpu speeds up all
three model stages. the same command also runs on cpu.

for a container install, the [docker instructions](docs/install.md#docker-instead)
cover both the cpu and cuda builds and the volume that keeps the models between runs.

## speed

measured on the machine this was built on — ryzen 7 7800X3D, rtx 5080 (16 GB), 63 GB ram,
windows 11, python 3.10, torch 2.8 on cuda 12.8. one hour of audio, full pass from scratch,
4 minutes 44 seconds in total:

| stage | time |
|---|---|
| decoding the audio | 17 s |
| recognition (whisper turbo) | 2 min 11 s |
| speaker separation (diarizen) | 1 min 54 s |
| emotion, loudness, pitch | 18 s |
| voice quality, if enabled | +15 s |

models load only when a stage actually needs them. a finished file is redrawn in four
seconds, and `--rediarize` never touches recognition.

## language

recognition defaults to english; pass `--language ru` or any other whisper language code.
that setting is about the audio only — logs, field names and reports stay in english
whatever the recording is.

## what it is not

emotion recognition from voice is unreliable and is not a diagnosis. the numbers here are a
hint for a person who listens to the recording themselves, not grounds for decisions about
people.

record people only with their consent. in most places that is the law rather than manners.

whisper gets names, terms and numbers wrong, and invents text in silence — the invented
parts are flagged, but a flag is not a guarantee. check anything that matters against the
audio.

## licence

the code is MIT — see `LICENSE`. the models are not, and two of them are non-commercial:

| model | licence | commercial use |
|---|---|---|
| whisper | Apache-2.0 | yes |
| pyannote 3.1, segmentation-3.0 | MIT | yes |
| pyannote community-1, wespeaker | CC-BY-4.0 | yes, with attribution |
| audeering MSP-Dim — the emotion scales | **CC-BY-NC-SA-4.0** | **no** |
| diarizen wavlm-large | **CC-BY-NC-4.0** | **no** |

so the pipeline **as configured by default is non-commercial**, whatever the code licence
says — the restriction comes from the weights, not from here. running it without the
emotion scales (`--no-emotion`) and selecting `--diarize-model pyannote/speaker-diarization-3.1`
in the optional pyannote 4 environment leaves only permissive models; pyannote's weights are gated on hugging face and
need their conditions accepted first.

## acknowledgements

built on [whisper](https://github.com/openai/whisper),
[pyannote.audio](https://github.com/pyannote/pyannote-audio),
[DiariZen](https://github.com/BUTSpeechFIT/DiariZen),
[audeering's dimensional emotion model](https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim)
and [wespeaker](https://github.com/wenet-e2e/wespeaker). thanks to their authors.
