# in a browser

[← back to readme](../README.md)

these instructions describe the current source checkout. for v0.9.1 see the
[release instructions](https://github.com/annie-bennie/transcriber/blob/v0.9.1/README.md#in-a-browser).

## opening the app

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

## first run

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

## queues and interrupted files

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

## history and editing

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

## live transcription (experimental)

open the live link above the file picker. select a microphone, meeting audio,
or both. for a call in headphones, select both, share the meeting tab and tick
the browser's audio checkbox. for desktop apps, select a screen or window
with audio when the browser offers it. if your OS exposes a loopback or virtual
audio input, click the device list button and select it as the meeting source.
the level meters show which sources are receiving sound.
use **Проверить звук** to check each selected input for eight seconds. this
test stays in the browser, saves no audio and stops the input streams when
done. select the meeting window again when starting the real session.

on cuda with at least 6 GiB free, opening the live page preloads a cached
turbo model. the green indicator means the model is ready. idle weights are
released after two minutes, when you leave the page or when you change models.
opening the page alone never downloads weights or turns on the microphone.

click start to prepare the selected model. the first download can take several
minutes. capture starts after preparation and permission to use the source.
if the browser needs a fresh click to share a tab, click start again when
prompted. check for the recording status before you begin speaking.

the live page shows provisional words in italics while you speak. completed
phrases replace them after a pause. the delay shown for a phrase measures
the time from closing its audio chunk to receiving the final reply.
the queue timer shows how long the oldest outstanding chunk has waited, including
processing. both exclude the time spent collecting audio inside a chunk.
**Пауза** finishes the current fragment and disables the audio tracks while
keeping the browser's sharing session open. pending fragments can still add
text. **Продолжить** resumes capture. paused time is excluded from timestamps.
if another microphone is available, choose it during the pause. the app keeps
the current microphone until it obtains access to the replacement. the meeting
audio source stays connected.
during continuous speech, the app sends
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
