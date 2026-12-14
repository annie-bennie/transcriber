# -*- coding: utf-8 -*-
"""Pure-function tests: speaker labelling, the hallucination filter, baselines, dialogue.

no models, no gpu, no audio — only logic over structures. run with:
    python tests/test_pipeline.py

the package is found relative to this file. an absolute path here once meant that after the
project moved the tests kept checking a copy at the old address and passed quietly.
"""
import hashlib
import io
import sys
import threading
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from transcriber.analysis import (
    analyze_dialogue,
    apply_dimension_z,
    apply_speaker_z,
    apply_voice_z,
    build_dimension_stats,
    build_speaker_stats,
    build_voice_stats,
    count_syllables,
    format_delta_db,
    format_delta_semitones,
    format_z,
    merge_speaker_intervals,
    overlap_seconds,
    robust_baseline,
    union_seconds,
)
from transcriber.asr import make_backend, split_long_segments
from transcriber.check import FAIL, OK, WARN, line, ready, render
from transcriber.compat import from_pretrained
from transcriber.config import LOUDNESS_NOTABLE_DB, PITCH_NOTABLE_SEMITONES, SILENCE_FLOOR_DB
from transcriber.diarizen import interpreter
from transcriber.emotion import DEVIATION_GUIDE, EMOTION_DIMENSION_GUIDE, EMOTION_DIMENSIONS
from transcriber.live import (
    LiveCPUWhisper,
    LivePreload,
    LiveSession,
    RefinementProgress,
    Voices,
)
from transcriber.logging import software_versions
from transcriber.network import hub_reachable, prefer_local_models
from transcriber.render import render_lecture, transcript_path
from transcriber.sources import is_url
from transcriber.speakers import (
    build_emotion_units,
    build_segments,
    build_turns,
    flag_suspect_segments,
    refine_speaker_turns,
)

ok = True


def _raises(call, kind):
    try:
        call()
    except kind:
        return True
    except Exception:
        return False
    return False


def check(name, got, want):
    global ok
    good = got == want
    ok = ok and good
    print(f"{'OK  ' if good else 'FAIL'} {name}")
    if not good:
        print(f"       got:      {got}")
        print(f"       expected: {want}")


def words(*triples):
    return [{"text": t, "start": s, "end": e, "prob": 0.9} for t, s, e in triples]


def asr(*segs):
    return [{"id": i, "start": w[0]["start"], "end": w[-1]["end"],
             "text": "".join(x["text"] for x in w).strip(), "words": w}
            for i, w in enumerate(segs)]


# =====================================================================
#  cutting segments by speaker change
# =====================================================================
segs = asr(
    words((" well", 0.00, 0.30), (" it bothers", 0.30, 0.90), (" me", 0.90, 1.10)),
    words((" that", 1.20, 1.40), (" yes", 1.55, 1.75), (" exactly", 1.80, 2.40)),
)
dia = [(0.0, 1.45, "A"), (1.45, 2.50, "B")]
out = build_segments(segs, dia)
check("a segment spanning a speaker change is split in two",
      [(s["speaker"], s["text"]) for s in out],
      [("A", "well it bothers me"), ("A", "that"), ("B", "yes exactly")])
check("segment ids are renumbered", [s["id"] for s in out], [0, 1, 2])
check("the source whisper segment is kept", [s["asr_id"] for s in out], [0, 1, 1])
check("turns glue two consecutive pieces of A",
      [(t["speaker"], t["segments"]) for t in build_turns(out)],
      [("A", [0, 1]), ("B", [2])])

# a backchannel entirely inside someone else's turn must survive
segs = asr(words((" i", 0.0, 0.3), (" think", 0.3, 0.9), (" mhm", 1.0, 1.3),
                 (" that", 1.5, 1.8), (" next", 1.8, 2.4)))
dia = [(0.0, 0.95, "A"), (0.95, 1.35, "B"), (1.35, 2.5, "A")]
out = build_segments(segs, dia)
check("a lone backchannel stays with the other speaker",
      [(s["speaker"], s["text"]) for s in out],
      [("A", "i think"), ("B", "mhm"), ("A", "that next")])

# a word clipped by a neighbouring turn should not split a phrase
segs = asr(words((" on", 0.0, 0.5), (" the border", 1.0, 1.6), (" word", 1.7, 2.2)))
dia = [(0.0, 1.45, "A"), (1.45, 3.0, "B")]
out = build_segments(segs, dia)
check("a word on the boundary does not cut a phrase in half",
      [(s["speaker"], s["text"]) for s in out],
      [("A", "on the border"), ("B", "word")])

out = build_segments(segs)
check("without diarization segments are not cut",
      [(s["speaker"], s["text"]) for s in out], [(None, "on the border word")])

plain = [{"id": 0, "start": 0.0, "end": 2.2, "text": "on the border word", "words": []}]
out = build_segments(plain, [(0.0, 1.45, "A"), (1.45, 3.0, "B")])
check("fallback to whole-segment assignment when there are no words",
      [(s["speaker"], s["text"], s["word_count"]) for s in out],
      [("A", "on the border word", 0)])

segments = [
    {"id": 0, "speaker": "A", "start": 0.0, "end": 2.0},
    {"id": 1, "speaker": "A", "start": 2.5, "end": 4.0},
    {"id": 2, "speaker": "A", "start": 12.0, "end": 13.0},
]
check("a long pause starts a new turn",
      [(t["speaker"], t["segments"]) for t in build_turns(segments)],
      [("A", [0, 1]), ("A", [2])])

segs = asr(words((" first", 0.0, 0.6)), words((" third", 3.0, 3.6)))
segs.insert(1, {"id": 9, "start": 1.0, "end": 2.0, "text": "second without words",
                "words": []})
out = build_segments(segs, [(0.0, 4.0, "A")])
check("a segment without word marks is kept and gets a speaker",
      [(s["speaker"], s["text"], s["word_count"]) for s in out],
      [("A", "first", 1), ("A", "second without words", 0), ("A", "third", 1)])

segs = asr(words((" word", 0.0, 0.6)))
segs.append({"id": 9, "start": 120.0, "end": 120.0, "text": "", "words": []})
check("an empty zero-length segment is dropped",
      [s["text"] for s in build_segments(segs)], ["word"])


# =====================================================================
#  hallucination filter
# =====================================================================
def seg(id_, text, start=0.0, end=1.0, asr_id=None):
    return {"id": id_, "asr_id": id_ if asr_id is None else asr_id,
            "start": start, "end": end, "text": text}


def metrics(id_, no_speech=0.0, logprob=-0.3, compression=1.5):
    return {"id": id_, "no_speech_prob": no_speech, "avg_logprob": logprob,
            "compression_ratio": compression}


def reasons_for(segments, asr_meta, turns=None, starts=None):
    flag_suspect_segments(segments, asr_meta, turns, starts)
    return [s.get("suspect") for s in segments]


check("a caption template is flagged",
      reasons_for([seg(0, "Subtitles by DimaTorzok")], [metrics(0)]),
      [["caption artefact"]])
check("ordinary speech is not flagged",
      reasons_for([seg(0, "well it bothers me that i cannot do this")], [metrics(0)]),
      [None])
check("self-repeating text is flagged",
      reasons_for([seg(0, "yes yes yes yes yes")], [metrics(0, compression=3.1)]),
      [["text repeats itself"]])
check("high silence probability alone is not evidence",
      reasons_for([seg(0, "quiet but real speech")], [metrics(0, no_speech=0.9)]),
      [None])
check("silence together with low likelihood is evidence",
      reasons_for([seg(0, "something")], [metrics(0, no_speech=0.9, logprob=-1.4)]),
      [["whisper unsure there is speech here"]])

dia_turns, dia_starts = [(0.0, 5.0, "A", False)], [0.0]


def seg_p(id_, text, start, end, prob):
    d = seg(id_, text, start, end)
    d["word_prob"] = prob
    return d


check("outside diarized speech but confident — not evidence",
      reasons_for([seg_p(0, "cannot put it aside", 8.0, 8.9, 0.97)], [metrics(0)],
                  dia_turns, dia_starts),
      [None])
check("near-zero confidence inside speech — not evidence",
      reasons_for([seg_p(0, "so", 1.0, 1.3, 0.001)], [metrics(0)], dia_turns, dia_starts),
      [None])
check("near-zero confidence AND outside speech — evidence",
      reasons_for([seg_p(0, "Thanks.", 8.0, 8.4, 0.02)], [metrics(0)],
                  dia_turns, dia_starts),
      [["near-zero confidence outside diarized speech"]])
check("mixed scripts inside a word are flagged",
      reasons_for([seg(0, "HampиEM化.")], [metrics(0)]),
      [["mixed scripts in a word"]])
check("a latin loanword is not evidence",
      reasons_for([seg(0, "bought an iPhone and installed Windows")], [metrics(0)]),
      [None])

six = [seg(i, "To be continued.") for i in range(6)]
check("six identical lines in a row is a decoder loop",
      reasons_for(six, [metrics(i) for i in range(6)]),
      [["stuck on one phrase"]] * 6)
four = [seg(i, "Yes.") for i in range(4)]
check("four identical lines is live agreement, not evidence",
      reasons_for(four, [metrics(i) for i in range(4)]), [None] * 4)

one = [seg(0, "Subtitles by DimaTorzok")]
flag_suspect_segments(one, [metrics(0)])
flag_suspect_segments(one, [metrics(0)])
check("re-flagging does not duplicate reasons", one[0]["suspect"], ["caption artefact"])


# =====================================================================
#  utterances
# =====================================================================
def sg(id_, start, end, speaker="A"):
    return {"id": id_, "start": start, "end": end, "speaker": speaker, "text": "x"}


short = [sg(i, i * 0.8, i * 0.8 + 0.7) for i in range(10)]
units = build_emotion_units(short, build_turns(short))
check("short segments are merged into utterances",
      [(len(u["segments"]), round(u["end"] - u["start"], 1)) for u in units],
      [(7, 5.5), (3, 2.3)])
check("every segment knows its utterance", [s["unit"] for s in short], [0] * 7 + [1] * 3)

mixed = [sg(0, 0.0, 0.5, "A"), sg(1, 0.6, 1.1, "A"), sg(2, 1.2, 1.7, "B"),
         sg(3, 1.8, 2.3, "A")]
check("an utterance never crosses a speaker change",
      [(u["speaker"], u["segments"])
       for u in build_emotion_units(mixed, build_turns(mixed))],
      [("A", [0, 1]), ("B", [2]), ("A", [3])])

long_turn = [sg(i, i * 3.0, i * 3.0 + 2.9) for i in range(8)]
units = build_emotion_units(long_turn, build_turns(long_turn))
check("no utterance exceeds the ceiling",
      all(u["end"] - u["start"] <= 10.0 for u in units), True)
check("a long turn is broken into several utterances", len(units) > 1, True)


# =====================================================================
#  speaker refinement
# =====================================================================
VOICE_A = np.array([1.0, 0.0, 0.0])
VOICE_B = np.array([0.0, 1.0, 0.0])


def make_embed(table, default=None):
    def embed(start, end):
        v = table.get(round(start, 2), default)
        return None if v is None else np.asarray(v, dtype=float)
    return embed


long_turns = [[0.0, 8.0, "A"], [10.0, 18.0, "B"], [20.0, 28.0, "A"], [30.0, 38.0, "B"]]
turns_in = long_turns + [[40.0, 40.9, "A"]]
table = {0.0: VOICE_A, 20.0: VOICE_A, 10.0: VOICE_B, 30.0: VOICE_B, 40.0: VOICE_B}
out, report = refine_speaker_turns(turns_in, make_embed(table))
check("a short turn is reassigned against the references",
      [t[2] for t in out], ["A", "B", "A", "B", "B"])
check("the report counts reassignments", (report["changed"], report["abstained"]), (1, 0))

middle = (VOICE_A + VOICE_B) / np.linalg.norm(VOICE_A + VOICE_B)
table_mid = dict(table)
table_mid[40.0] = middle
out, report = refine_speaker_turns(turns_in, make_embed(table_mid))
check("with no margin the diarizer's label is kept",
      [t[2] for t in out], ["A", "B", "A", "B", "A"])
check("such a case counts as no margin", report["abstained"], 1)
check("a turn with no margin is marked uncertain",
      [t[3] for t in out], [False, False, False, False, True])

near = np.array([1.0, 0.05, 0.0])
near = near / np.linalg.norm(near)
table_same = {0.0: VOICE_A, 20.0: VOICE_A, 10.0: near, 30.0: near, 40.0: VOICE_B}
out, report = refine_speaker_turns(turns_in, make_embed(table_same))
check("indistinguishable references mean no refinement",
      [t[2] for t in out], [t[2] for t in turns_in])
check("the reason for refusing is named", bool(report["skipped"]), True)

solo = [[0.0, 8.0, "A"], [10.0, 18.0, "A"], [40.0, 40.9, "A"]]
out, report = refine_speaker_turns(solo, make_embed({0.0: VOICE_A, 10.0: VOICE_A,
                                                     40.0: VOICE_B}))
check("with one speaker refinement is skipped",
      (report["skipped"] is not None, [t[2] for t in out]), (True, ["A", "A", "A"]))

asr_one = [{"id": 0, "start": 40.0, "end": 40.9, "text": "Super.",
            "words": [{"text": " Super.", "start": 40.0, "end": 40.9, "prob": 0.9}]}]
out, _ = refine_speaker_turns(turns_in, make_embed(table_mid))
check("a segment inside an uncertain turn is marked",
      build_segments(asr_one, out)[0].get("speaker_uncertain"), True)
check("a segment inside a confident turn is not",
      build_segments(asr_one, [[40.0, 41.0, "A", False]])[0].get("speaker_uncertain"), None)


# =====================================================================
#  speaker baselines
# =====================================================================
def acoustic(id_, speaker, start, end, loud, pitch=200.0, spread=30.0):
    return {"id": id_, "speaker": speaker, "start": start, "end": end,
            "text": "x", "loudness_db": loud, "pitch_mean": pitch, "pitch_std": spread}


centre, spread = robust_baseline([10.0, 10.0, 10.0, 10.0, 100.0])
check("the median does not follow an outlier", centre, 10.0)
# more than half the values coincide here, mad degenerates, and the standard deviation
# fallback kicks in. that is deliberate: returning None would leave the speaker without
# deviations at all and the outlier would go unnoticed.
check("with a degenerate mad there is still a spread", spread is not None, True)
check("and the outlier still reads as a large deviation",
      abs((100.0 - centre) / spread) > 2.0, True)

normal = [-30.0, -29.0, -31.0, -30.5, -29.5, -30.0, -28.5]
_, spread_clean = robust_baseline(normal)
_, spread_dirty = robust_baseline(normal + [-5.0])
check("a single outlier barely moves the robust spread",
      abs(spread_dirty - spread_clean) < 0.5, True)

segs = [acoustic(i, "A", i * 2.0, i * 2.0 + 1.0, -30.0) for i in range(6)]
segs.append(acoustic(99, "A", 100.0, 100.1, -5.0))
check("a short segment does not enter the baseline",
      build_speaker_stats(segs)["A"]["segments"], 6)

segs_silent = [acoustic(i, "A", i * 2.0, i * 2.0 + 1.0, -30.0) for i in range(6)]
segs_silent.append(acoustic(99, "A", 100.0, 101.0, SILENCE_FLOOR_DB - 40))
stats = build_speaker_stats(segs_silent)
apply_speaker_z(segs_silent, stats)
check("digital silence does not enter the baseline", stats["A"]["segments"], 6)
check("and gets no deviation either", segs_silent[-1].get("loudness_z"), None)

few = [acoustic(i, "B", i * 2.0, i * 2.0 + 1.0, -30.0) for i in range(3)]
stats = build_speaker_stats(few)
apply_speaker_z(few, stats)
check("too few segments means no baseline",
      (stats["B"]["enough"], few[0].get("loudness_z")), (False, None))

values = [-30.0, -28.0, -26.0, -32.0, -34.0, -30.0]
segs = [acoustic(i, "A", i * 2.0, i * 2.0 + 1.0, v) for i, v in enumerate(values)]
segs.append(acoustic(50, "A", 90.0, 91.0, -18.0))
stats = build_speaker_stats(segs)
apply_speaker_z(segs, stats)
expected = round((-18.0 - stats["A"]["loudness_db"]["median"])
                 / stats["A"]["loudness_db"]["spread"], 2)
check("deviation is measured from that speaker's own median",
      segs[-1]["loudness_z"], expected)

mixed = ([acoustic(i, "A", i * 2.0, i * 2.0 + 1.0, -30.0 + (i % 3)) for i in range(6)]
         + [acoustic(10 + i, "B", 100 + i * 2.0, 101 + i * 2.0, -45.0 + (i % 3))
            for i in range(6)])
probe_a = acoustic(20, "A", 200.0, 201.0, -38.0)
probe_b = acoustic(21, "B", 210.0, 211.0, -38.0)
mixed += [probe_a, probe_b]
stats = build_speaker_stats(mixed)
apply_speaker_z(mixed, stats)
check("the same loudness gives different deviations for different people",
      probe_a["loudness_z"] < 0 < probe_b["loudness_z"], True)

stale = [acoustic(i, "C", i * 2.0, i * 2.0 + 1.0, -30.0) for i in range(3)]
stale[0]["loudness_z"] = 99.0
apply_speaker_z(stale, build_speaker_stats(stale))
check("a stale deviation is erased", stale[0].get("loudness_z"), None)

check("a small deviation stays out of the line", format_z(0.9), "")
check("a notable one goes in", format_z(2.4), "+2.4σ")
check("a negative one keeps its sign", format_z(-3.2), "-3.2σ")
check("a missing one prints nothing", format_z(None), "")


# =====================================================================
#  deviations in the unit each measure has
# =====================================================================

check("a small level change stays out of the line", format_delta_db(4.0), "")
check("six decibels is where it starts", format_delta_db(6.0), "↑6dB")
check("quieter points down", format_delta_db(-8.4), "↓8dB")
check("a missing level prints nothing", format_delta_db(None), "")

check("four semitones is not worth a mark", format_delta_semitones(4.0), "")
check("five semitones is", format_delta_semitones(5.0), "↑5st")
check("lower points down", format_delta_semitones(-12.3), "↓12st")

# the point of semitones: the same interval reads the same for any voice, which hertz
# cannot do. a fifth above 100 Hz and a fifth above 250 Hz are 50 and 125 Hz apart.
low = acoustic(0, "bass", 0.0, 2.0, -30.0)
low["pitch_mean"] = 150.0
high = acoustic(1, "soprano", 0.0, 2.0, -30.0)
high["pitch_mean"] = 375.0
bass = [acoustic(i, "bass", i * 3.0, i * 3.0 + 2.0, -30.0) for i in range(6)]
for seg in bass:
    seg["pitch_mean"] = 100.0
bass.append(low)
soprano = [acoustic(i + 10, "soprano", i * 3.0, i * 3.0 + 2.0, -30.0) for i in range(6)]
for seg in soprano:
    seg["pitch_mean"] = 250.0
soprano.append(high)
both = bass + soprano
apply_speaker_z(both, build_speaker_stats(both))
check("a fifth above a bass and above a soprano give the same number of semitones",
      (round(low["pitch_delta_st"], 1), round(high["pitch_delta_st"], 1)), (7.0, 7.0))
check("in hertz the same interval would not match",
      low["pitch_mean"] - 100.0 == high["pitch_mean"] - 250.0, False)

# every measure the transcript can mark must be described in the guide that ships in the json
described = set(DEVIATION_GUIDE["measures"])
check("the guide covers every marked measure",
      described, {"loudness", "pitch", "pitch_spread", "emotion_scales"})
check("the guide quotes the thresholds actually used",
      (DEVIATION_GUIDE["measures"]["loudness"]["printed_from"],
       DEVIATION_GUIDE["measures"]["pitch"]["printed_from"]),
      (LOUDNESS_NOTABLE_DB, PITCH_NOTABLE_SEMITONES))


# =====================================================================
#  emotion scales
# =====================================================================
check("the scales are named as expected", EMOTION_DIMENSIONS,
      ("arousal", "dominance", "valence"))
check("the reading key names all three scales",
      sorted(EMOTION_DIMENSION_GUIDE["dimensions"]), ["arousal", "dominance", "valence"])
check("the key describes all four quadrants", len(EMOTION_DIMENSION_GUIDE["quadrants"]), 4)


def dim_unit(id_, speaker, arousal=0.5, dominance=0.5, valence=0.5):
    return {"id": id_, "speaker": speaker, "start": id_ * 6.0, "end": id_ * 6.0 + 5.0,
            "segments": [id_], "arousal": arousal, "dominance": dominance,
            "valence": valence}


calm = [dim_unit(i, "A", 0.50 + (i % 3) * 0.01, 0.50, 0.50 + (i % 3) * 0.01)
        for i in range(8)]
calm.append(dim_unit(50, "A", arousal=0.92, valence=0.15))
stats = build_dimension_stats(calm, {})
apply_dimension_z(calm, stats)
check("the scale baseline is built", stats["A"]["dimension_units"], 9)
check("an arousal spike reads as a deviation", calm[-1]["arousal_z"] > 2.0, True)
check("a valence drop reads as a deviation", calm[-1]["valence_z"] < -2.0, True)

mixed = ([dim_unit(i, "A", 0.30 + (i % 3) * 0.02) for i in range(8)]
         + [dim_unit(20 + i, "B", 0.70 + (i % 3) * 0.02) for i in range(8)])
probe_a = dim_unit(40, "A", arousal=0.50)
probe_b = dim_unit(41, "B", arousal=0.50)
mixed += [probe_a, probe_b]
stats = build_dimension_stats(mixed, {})
apply_dimension_z(mixed, stats)
check("the same arousal gives opposite signs for different people",
      probe_a["arousal_z"] > 0 > probe_b["arousal_z"], True)

partial = [dim_unit(i, "C") for i in range(6)]
partial.append({"id": 90, "speaker": "C", "start": 100.0, "end": 105.0, "segments": [90]})
stats = build_dimension_stats(partial, {})
apply_dimension_z(partial, stats)
check("an utterance without measurements is not counted",
      stats["C"]["dimension_units"], 6)
check("and gets no deviations", partial[-1].get("arousal_z"), None)


def voice_unit(id_, speaker, jitter=2.0, shimmer=12.0, hnr=12.0):
    return {"id": id_, "speaker": speaker, "start": id_ * 6.0, "end": id_ * 6.0 + 5.0,
            "segments": [id_], "jitter": jitter, "shimmer": shimmer, "hnr": hnr}


voice = [voice_unit(i, "A", 2.0 + (i % 3) * 0.1, 12.0 + (i % 3) * 0.2,
                    12.0 - (i % 3) * 0.3) for i in range(8)]
voice.append(voice_unit(50, "A", jitter=4.0, shimmer=18.0, hnr=6.0))
stats = build_voice_stats(voice, {})
apply_voice_z(voice, stats)
check("the voice baseline is built over utterances", stats["A"]["voice_units"], 9)
check("an atypical utterance gets notable deviations",
      all(abs(voice[-1][f + "_z"]) > 1.5 for f in ("jitter", "shimmer", "hnr")), True)


# =====================================================================
#  dialogue statistics
# =====================================================================
check("the union does not count overlap twice",
      union_seconds([(0.0, 10.0), (5.0, 12.0), (20.0, 22.0)]), 14.0)
check("adjacent intervals join", union_seconds([(0.0, 5.0), (5.0, 9.0)]), 9.0)
check("intersection of two sets",
      overlap_seconds([(0.0, 10.0)], [(8.0, 15.0), (20.0, 21.0)]), 2.0)
check("disjoint sets give zero", overlap_seconds([(0.0, 5.0)], [(6.0, 9.0)]), 0.0)
check("syllables are counted by vowel groups", count_syllables("hello how are you"), 5)

merged = merge_speaker_intervals([[0.0, 5.0, "A"], [6.0, 10.0, "A"]], max_gap=3.0)
check("a pause inside one's own speech is glued", merged["A"], [[0.0, 10.0]])
merged = merge_speaker_intervals([[0.0, 5.0, "A"], [6.0, 10.0, "A"], [5.2, 5.8, "B"]],
                                 max_gap=3.0)
check("someone else speaking in the pause breaks the turn",
      (merged["A"], merged["B"]), ([[0.0, 5.0], [6.0, 10.0]], [[5.2, 5.8]]))
merged = merge_speaker_intervals([[0.0, 5.0, "A"], [20.0, 25.0, "A"]], max_gap=3.0)
check("a long pause breaks the turn", merged["A"], [[0.0, 5.0], [20.0, 25.0]])


def dialogue_state(diarization, segments=None, duration=100.0):
    segments = segments or []
    turns = build_turns(segments) if segments else []
    return {"source": {"duration_sec": duration}, "diarization": diarization,
            "segments": segments, "turns": turns}


def spoken(id_, speaker, start, end, text="yes yes"):
    return {"id": id_, "speaker": speaker, "start": start, "end": end, "text": text,
            "word_count": len(text.split())}


data = analyze_dialogue(dialogue_state([[0.0, 20.0, "A"], [25.0, 35.0, "B"]], duration=50.0))
check("speech time from the union", data["speech_sec"], 30.0)
check("silence from the recording length", data["silence_share"], round(20.0 / 50.0, 3))
check("speaking shares",
      (data["speakers"]["A"]["talk_share"], data["speakers"]["B"]["talk_share"]),
      (round(20 / 30, 3), round(10 / 30, 3)))
check("one floor change", data["transitions"], 1)
check("response latency", data["response_latency_median"], 5.0)
check("no simultaneous speech", data["simultaneous_sec"], 0.0)

data = analyze_dialogue(dialogue_state([[0.0, 60.0, "A"], [30.0, 30.6, "B"]], duration=70.0))
check("a nested turn is not a floor change", data["transitions"], 0)
check("a short nested turn counts as a backchannel",
      data["speakers"]["B"]["backchannels_made"], 1)
check("simultaneous speech equals the insert length", data["simultaneous_sec"], 0.6)

data = analyze_dialogue(dialogue_state([[0.0, 10.0, "A"], [8.0, 20.0, "B"]], duration=25.0))
check("an interruption is a floor change", data["transitions"], 1)
check("the change happened over someone else's speech",
      data["overlapping_transitions"], 1)
check("a long cut-in is an interruption, not a backchannel",
      (data["speakers"]["B"]["interruptions_made"],
       data["speakers"]["B"]["backchannels_made"]), (1, 0))
check("latency is negative on an interruption", data["response_latency_median"], -2.0)
check("simultaneous speech time", data["simultaneous_sec"], 2.0)

segments = [spoken(0, "A", 0.0, 2.0, "mother washed the frame"),
            spoken(1, "A", 8.0, 10.0, "once more")]
data = analyze_dialogue(dialogue_state([[0.0, 10.0, "A"]], segments, duration=12.0))
check("rate is measured against time spent producing words",
      data["speakers"]["A"]["voiced_sec"], 4.0)
check("syllables per second",
      data["speakers"]["A"]["syllables_per_sec"],
      round(count_syllables("mother washed the frame once more") / 4.0, 2))

segments = [spoken(0, "A", 0.0, 4.0),
            dict(spoken(1, "A", 5.0, 6.0), speaker_uncertain=True)]
data = analyze_dialogue(dialogue_state([[0.0, 6.0, "A"]], segments, duration=10.0))
check("the share of uncertain time is reported", data["uncertain_share"], round(1 / 5, 3))

data = analyze_dialogue({"source": {"duration_sec": 10.0}, "diarization": [],
                         "segments": [spoken(0, None, 0.0, 5.0)], "turns": []})
check("without diarization nothing is invented", data.get("speakers"), {})


# =====================================================================
#  input from a url
# =====================================================================

check("a url is recognised", [is_url(v) for v in
      ("https://youtu.be/x", "http://a.b/c", "ytsearch3:two hosts",
       "C:/video.mp4", "/home/a/v.mp4", "video.mp4")],
      [True, True, True, False, False, False])


# =====================================================================
#  where the txt goes
# =====================================================================

out = Path("out")
lecture = {"segments": [
    {"text": "  First\n sentence.", "speaker": "A"},
    {"text": "Second.  ", "speaker": "A"},
    {"text": "Question?", "speaker": "B", "suspect": True},
    {"text": "Answer.", "speaker": "A"},
    {"text": "   "},
    {"text": "Unlabelled."},
]}
check("lecture groups consecutive speakers and normalizes whitespace",
      render_lecture(lecture),
      "A: First sentence. Second.\n\nB: Question?\n\nA: Answer.\n\nUnlabelled.\n")
check("lecture filters suspect text before grouping paragraphs",
      render_lecture(lecture, True), "A: First sentence. Second. Answer.\n\nUnlabelled.\n")
check("silent lecture is empty", render_lecture({"segments": []}), "")
check("a transcript with speakers is named apart",
      transcript_path({"speakers": ["SPEAKER_00", "SPEAKER_01"]}, out, "meeting").name,
      "meeting_speakers.txt")
check("without speakers the name stays plain",
      transcript_path({"speakers": []}, out, "meeting").name, "meeting.txt")
check("a state that never got that far is plain too",
      transcript_path({}, out, "meeting").name, "meeting.txt")



# =====================================================================
#  the recognition backend contract
# =====================================================================
# an over-long segment becomes an over-long utterance, the emotion model reads only its first
# MAX_EMOTION_DURATION seconds, and the label is then attached to all of it. whisper usually
# stays under the ceiling, but nothing in it guarantees that.

words = [{"text": f" w{i}", "start": float(i), "end": float(i + 1), "prob": 0.9}
         for i in range(28)]
long_seg = {"id": 0, "start": 0.0, "end": 28.0, "text": "x", "no_speech_prob": 0.1,
            "avg_logprob": -0.2, "compression_ratio": 1.5, "words": words}

pieces = split_long_segments([dict(long_seg)])
check("an over-long segment is cut to the measurement ceiling",
      max(p["end"] - p["start"] for p in pieces) <= 10.0, True)
check("no word is lost in the cutting",
      sum(len(p["words"]) for p in pieces), 28)
check("the cut lands on a word boundary",
      all(p["start"] == p["words"][0]["start"] and p["end"] == p["words"][-1]["end"]
          for p in pieces), True)
check("ids are renumbered so the pipeline can index them",
      [p["id"] for p in pieces], list(range(len(pieces))))

short = split_long_segments([dict(long_seg, end=5.0, words=words[:5])])
check("a segment already short enough is untouched", len(short), 1)

no_words = split_long_segments([dict(long_seg, words=[])])
check("a segment with no word timings cannot be cut safely, so it is left alone",
      len(no_words), 1)

check("an unknown backend name is an error, not a silent fallback",
      _raises(lambda: make_backend("gpt-whisper", "turbo", "cpu"), ValueError), True)

# =====================================================================
#  what produced a result
# =====================================================================
# read from package metadata, so this runs where nothing but numpy is installed — which is
# exactly where a missing package must come out as absent rather than as a crash.

versions = software_versions()
check("the record names python and this package",
      ("python" in versions, "transcriber" in versions), (True, True))
check("every heavy dependency has an entry, installed or not",
      all(name in versions for name in ("openai-whisper", "pyannote.audio", "torch")), True)
check("an absent package is recorded as None, never as an error",
      all(v is None or isinstance(v, str) for v in versions.values()), True)

# =====================================================================
#  no network, cached models
# =====================================================================
# without this, a run with no network waits out the hub's retries before every model load:
# five minutes of a six-minute run in a container. nothing here opens a real connection.

env = {}
note = prefer_local_models(env, reachable=lambda: False)
check("an unreachable hub switches the libraries to the local cache",
      (note is not None, env.get("HF_HUB_OFFLINE")), (True, "1"))
env = {}
check("a reachable hub changes nothing",
      (prefer_local_models(env, reachable=lambda: True), env), (None, {}))
probed = []
env = {"HF_HUB_OFFLINE": "0"}
check("an explicit setting is the user's decision: not probed, not changed",
      (prefer_local_models(env, reachable=lambda: probed.append(1) or False), env, probed),
      (None, {"HF_HUB_OFFLINE": "0"}, []))


def _refuse(address, timeout):
    raise ConnectionRefusedError()


class _Accepted:
    def close(self):
        pass


check("a refused connection counts as unreachable", hub_reachable(connect=_refuse), False)
check("an accepted connection counts as reachable",
      hub_reachable(connect=lambda address, timeout: _Accepted()), True)

# =====================================================================
#  the token argument that changed its name
# =====================================================================
# pyannote.audio 4 takes `token`, the 3.1.1 fork inside diarizen `use_auth_token`. the wrong
# one is a TypeError that the loaders report as a model that could not be loaded.


class _Pyannote4:
    @classmethod
    def from_pretrained(cls, checkpoint, token=None, cache_dir=None):
        return {"token": token}


class _Pyannote3:
    @classmethod
    def from_pretrained(cls, checkpoint, hparams_file=None, use_auth_token=None):
        return {"use_auth_token": use_auth_token}


check("pyannote 4 gets the token as `token`",
      from_pretrained(_Pyannote4, "m", "hf_x"), {"token": "hf_x"})
check("pyannote 3.x gets it as `use_auth_token`",
      from_pretrained(_Pyannote3, "m", "hf_x"), {"use_auth_token": "hf_x"})

# =====================================================================
#  is this machine ready
# =====================================================================
# --check has to say what is missing and what to do about it, and it has to be honest about
# whether a run can start at all: a warning is not a refusal.

sample = [line(OK, "python", "3.10.19"),
          line(WARN, "torch", "no card in use", "reinstall from the cu128 index"),
          line(FAIL, "ffmpeg", "cannot be run", "pip install imageio-ffmpeg")]
report = render(sample)
check("every check is one line, with its mark",
      [row.split()[0] for row in report.splitlines() if row and not row.startswith(" ")][:3],
      ["✓", "⚠", "✗"])
check("a hint is printed for what is not ok, and only for that",
      (report.count("→"), "cu128" in report, "imageio-ffmpeg" in report), (2, True, True))
check("a missing essential is reported as blocking", ready(sample), False)
check("warnings alone still allow a run", ready(sample[:2]), True)
check("nothing missing reads as ready", render(sample[:1]).splitlines()[-1], "ready to run.")

# =====================================================================
#  where diarizen is
# =====================================================================
# three layouts have to work without asking: diarizen in this environment (the default install
# and the image), a separate environment named by flag or variable, one next to the project.
# the benchmark once kept its own copy of this and never learned the first case — every
# subprocess
# failed and it reported DER 100% while the pipeline was labelling the same audio correctly.

never = lambda path: False          # noqa: E731 — a stand-in filesystem, not a definition
always = lambda path: True          # noqa: E731

check("an interpreter given by hand wins over everything else",
      str(interpreter("/given/python", environ={"DIARIZEN_PYTHON": "/from/var"},
                      exists=always, importable=lambda name: True)),
      str(Path("/given/python")))
check("then the variable",
      str(interpreter(None, environ={"DIARIZEN_PYTHON": "/from/var"},
                      exists=always, importable=lambda name: True)),
      str(Path("/from/var")))
check("then an environment next to the project",
      interpreter(None, environ={}, root="/project", exists=always,
                  importable=lambda name: True).parts[-3:],
      (".venv-diarizen", "Scripts", "python.exe"))
check("this environment, when diarizen is installed here",
      interpreter(None, environ={}, exists=never, importable=lambda name: True),
      Path(sys.executable))
check("nothing anywhere is None, not a guess",
      interpreter(None, environ={}, exists=never, importable=lambda name: False), None)

print()
from huggingface_hub.errors import CacheNotFound

from transcriber.check import cached_repos

with patch("huggingface_hub.scan_cache_dir", side_effect=CacheNotFound("empty", Path("."))):
    check("first launch has no cached models", cached_repos(), set())
with patch("huggingface_hub.scan_cache_dir", side_effect=PermissionError()):
    check("unreadable cache remains a warning", cached_repos(), None)

import subprocess

from transcriber.browser import FileJob, prepare_resume, progress, youtube_video

with TemporaryDirectory() as root:
    first, second = Path(root) / "clip-first", Path(root) / "clip-second"
    first.mkdir()
    second.mkdir()
    source = Path("clip.mp4")
    marker, found = prepare_resume(first, source, "abc", "ru", "lecture")
    check("new file", found, False)
    (first / "clip.json").write_text('{"stages":{"transcribe":"done"}}')
    for fingerprint, language, layout in [
            ("xyz", "ru", "lecture"), ("abc", "en", "lecture"), ("abc", "ru", "detailed")]:
        check("reject unrelated checkpoint",
              prepare_resume(second, source, fingerprint, language, layout)[1], False)
    check("resume identical input",
          prepare_resume(second, source, "abc", "ru", "lecture")[1], True)
    check("copy without changing previous result", (second / "clip.json").is_file(), True)

with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"]) as child:
    job = FileJob()
    job.worker = child
    try:
        check("stale cancel cannot stop another job", job.cancel("old"), False)
        check("cancel active file worker", job.cancel(job.token), True)
        check("cancelled worker exited", child.wait(timeout=5) != 0, True)
        check("finished job refuses cancellation", job.cancel(job.token), False)
    finally:
        if child.poll() is None:
            child.kill()
from transcriber.storage import storage_warning
from transcriber.ui_errors import describe_error

with patch("transcriber.storage.shutil.disk_usage", return_value=Mock(free=2**30)):
    check("room for an upload", storage_warning(".", 1), "")
    check("low space after upload", "512" in storage_warning(".", 2**30 - 1), True)
    try:
        storage_warning(".", 2**30 + 1)
    except ValueError as error:
        check("too large to stage", "временных" in str(error), True)
    else:
        raise AssertionError("oversized upload accepted")
with patch("transcriber.storage.shutil.disk_usage",
           side_effect=[Mock(free=2**30), Mock(free=1)]):
    check("separate output volume", "результатов" in storage_warning("."), True)

oom = describe_error(RuntimeError("CUDA out of memory"))
check("GPU error offers CPU fallback", "CPU" in oom["error"], True)
check("technical text is separate", oom["diagnostic"], "CUDA out of memory")
check("keep actionable validation messages", describe_error(ValueError("Проверьте файл.")),
      {"error": "Проверьте файл."})
check("full disk hint", "место" in describe_error(OSError(28, "full"))["error"], True)

check("youtube short link is normalised to a single video",
      youtube_video("https://youtu.be/BaW_jenozKc?list=unused"),
      "https://www.youtube.com/watch?v=BaW_jenozKc")
check("browser accepts only YouTube video URLs",
      _raises(lambda: youtube_video("http://localhost/watch?v=BaW_jenozKc"), ValueError), True)

check("live whisper phrase", progress("[00:00.000 --> 00:03.500]  hello"),
      {"end": "00:03.500", "text": "hello"})
check("browser recording duration", progress("[  1.2s]   recording duration: 01:30"),
      {"recording duration": "01:30"})
check("browser ignores other logs", progress("unrelated"), None)

with patch("transcriber.live.time.monotonic", return_value=0) as tick:
    report = RefinementProgress("shared", 2, 2, 120)
    report.update({"stage": "speech"})
    report.update({"end": "00:30.000", "text": "private"})
    tick.return_value = 10
    check("estimate uses the current source duration", report.snapshot()["remaining"], 30)
    check("progress never exposes speech", "text" in report.snapshot(), False)
    report.update({"stage": "speakers"})
    check("stage change clears the estimate", "remaining" in report.snapshot(), False)
    report.update({"done": 2, "total": 4})
    check("speaker progress uses completed chunks", report.snapshot()["fraction"], .5)

voices = Voices()
first = np.array([1., 0., 0.])
second = np.array([0., 0., 1.])
check("brief unknown speech does not create a speaker", voices.match("mic", first, 1), None)
check("first reference", voices.match("mic", first, 4), 1)
check("changed intonation", voices.match("mic", np.array([.4, .9165, 0.]), 3), 1)
check("recent voice resolves short reply", voices.match("mic", np.array([0., 1., 0.]), 1.5), 1)
check("tentative match leaves history intact", len(voices.recent["mic"]), 2)
check("distinct voice", voices.match("mic", second, 4), 2)
check("independent source numbering", voices.match("shared", second, 4), 1)
check("returning voice", voices.match("mic", first, 4), 1)
check("long turn needs a stable match", voices.match("mic", np.array([0., 1., 0.]), 3), 3)

with TemporaryDirectory() as output, patch("transcriber.browser.subprocess.Popen") as popen:
    server = Mock(output=output)
    session = LiveSession(server, {"device": ["cpu"], "refine": ["1"]})
    session.timer = Mock()
    session.record("mic", 500, bytes(16000))
    (session.folder / "mic_lecture.txt").write_text("hello")
    (session.folder / "mic.json").write_text('{"segments":[{"start":0,"text":"hello"}]}')
    popen.return_value.__enter__.return_value.wait.return_value = 0
    check("live refinement uses the file worker without a cancel token",
          "hello" in session.refine().read_text(encoding="utf-8"), True)
    session.close(server)

with TemporaryDirectory() as output:
    server = Mock(output=output, busy=threading.Lock())
    checkpoint = Path(output) / "turbo.pt"
    checkpoint.write_bytes(b"weights")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    whisper = Mock(_MODELS={"turbo": f"/{digest}/turbo.pt"})
    gpu = Mock()
    gpu.cuda.mem_get_info.return_value = (8 * 1024**3, 16 * 1024**3)
    with (
        patch.dict(sys.modules, {"whisper": whisper, "torch": gpu}),
        patch("transcriber.live.default_device", return_value="cuda"),
        patch("transcriber.check.whisper_model_cached", return_value=(True, checkpoint)),
    ):
        server.preload = LivePreload(server)
        session = LiveSession(server, {})
        session.timer = Mock()
        session.prepare(server)
        session.preparing.result(timeout=5)
        check("recording takes ownership of idle model", server.preload, None)
        check("session uses preloaded weights", session.backend.model is
              whisper.load_model.return_value, True)
        session.release_models()
        whisper.load_model.assert_called_once_with(str(checkpoint), device="cuda")

        server.preload = idle = LivePreload(server)
        idle.worker.join()
        check("completed warmup reports ready", idle.phase, "ready")
        idle.timer.function()
        check("idle timeout drops weights", idle.backend.model, None)
        check("idle timeout clears server slot", server.preload, None)
        whisper.load_model.return_value.transcribe.side_effect = RuntimeError("cold")
        server.preload = idle = LivePreload(server)
        idle.worker.join()
        check("failed warmup never reports ready", idle.phase, "deferred")
        idle.release(server)
        whisper.load_model.reset_mock()
        checkpoint.write_bytes(b"partial")
        server.preload = idle = LivePreload(server)
        idle.worker.join()
        check("incomplete weights defer recognition", idle.phase, "deferred")
        idle.release(server)
        whisper.load_model.assert_not_called()

    with patch("transcriber.live.live_backend") as create:
        selected = ("cpu", "base")
        idle = LivePreload(server, selected)
        idle.worker.join()
        create.assert_called_once_with(*selected)
        create.return_value.load.assert_called_once()
        check("explicit preparation waits for selected model", idle.phase, "ready")
        idle.release(server)
        create.return_value.load.side_effect = OSError("no space")
        idle = LivePreload(server, selected)
        idle.worker.join()
        check("download failure is visible before capture", idle.error, "no space")
        idle.release(server)

with TemporaryDirectory() as output:
    session = LiveSession(Mock(output=output), {"device": ["cpu"]})
    session.backend = Mock(device="cuda")
    session.backend.transcribe.return_value.text = "draft"
    track = {"track": ["mic"], "ms": ["0"]}
    samples = np.full(16000, 2000, dtype="<i2").tobytes()
    session.accept(samples, track, preview=True)
    check("preview leaves the transcript empty", session.path.read_bytes(), b"")
    session.backend.transcribe.return_value.text = "final"
    session.accept(samples, dict(track, seq=["0"]))
    line = session.collect(wait=True)[0]["line"]
    check("only the completed phrase is saved", session.path.read_text(encoding="utf-8"),
          line + "\n")
    session.timer = Mock()
    session.backend.device = "cpu"
    session.close(Mock())

with TemporaryDirectory() as output:
    session = LiveSession(Mock(output=output), {"device": ["cpu"]})
    session.timer = Mock()
    gate = threading.Event()
    folder = Path(session.buffer.name)
    session.decoder.submit(gate.wait, 10)
    for i in range(40):
        session.accept(bytes(320), dict(track, seq=[str(i)]))
    check("slow decoder leaves all queued audio on disk", len(list(folder.iterdir())), 40)
    check("collection does not block recording", session.collect(), [])
    gate.set()
    check("backlog drains past the old cutoff", len(session.collect(wait=True)), 40)
    check("processed audio is removed", list(folder.iterdir()), [])
    session.close(Mock())
    check("session cleanup removes the buffer", folder.exists(), False)
    check("default capture has no journal", (session.folder / ".queue.sqlite").exists(), False)

from transcriber import exports, history, preferences, setup

with TemporaryDirectory() as output:
    target = Path(output) / "turbo.pt"
    target.write_bytes(b"partial")
    digest = hashlib.sha256(b"complete").hexdigest()
    with (
        patch.dict(sys.modules, {"whisper": Mock(_MODELS={"turbo": f"/{digest}/turbo.pt"})}),
        patch("transcriber.setup.whisper_model_cached", return_value=(True, target)),
        patch("transcriber.setup.urlopen", return_value=io.BytesIO(b"bad")) as download,
    ):
        try:
            setup.prepare("speech")
        except ValueError:
            pass
        check("failed download preserves existing file", target.read_bytes(), b"partial")
        download.return_value = io.BytesIO(b"complete")
        setup.prepare("speech")
        check("verified model installed", target.read_bytes(), b"complete")
        setup.prepare("speech")
        check("cached model skips the network", download.call_count, 2)

subtitle_rows = [{"speaker": "Анна", "start": 3599.9999, "end": 3602.035,
                  "text": "Привет!"}]
check("subtitle timing rolls over to the next hour",
      exports.srt("", subtitle_rows).decode(),
      "1\n01:00:00,000 --> 01:00:02,035\nАнна: Привет!\n")
check("WebVTT header and time separators", exports.vtt("", subtitle_rows).decode(),
      "WEBVTT\n\n01:00:00.000 --> 01:00:02.035\nАнна: Привет!\n")

with TemporaryDirectory() as output:
    root = Path(output)
    folder = root / "live-123"
    folder.mkdir()
    path = folder / "transcript.txt"
    path.write_text("test")
    check("unregistered files stay private", list(history.entries(root)), [])
    key = history.register(path, "Meeting", "live")
    refined = folder / "refined.txt"
    refined.write_text("refined")
    check("live refinement keeps id", history.register(refined, "Meeting", "refined"), key)
    check("reopen latest version", next(history.entries(root, key))[1], refined)
    check("reject external folder", history.local_path(root, "..", "test.txt", ".txt"), None)
    refined.unlink()
    check("skip deleted files", list(history.entries(root)), [])

with TemporaryDirectory() as output:
    root = Path(output)
    folder = root / "live-123"
    folder.mkdir()
    report = folder / "transcript.txt"
    text = "[00:00:02] Mic: hello\n"
    report.write_text(text, encoding="utf-8")
    key = history.register(report, "Meeting", "live")
    rows = history.segments(None, text)
    edits = history.corrections(root, key, rows)
    edits["changes"] = {"names": {"Mic": "Ann"}, "phrases": {"0": "Hello!"}}
    check("first revision", history.save_corrections(root, key, edits), 1)
    check("stale tab cannot overwrite", history.save_corrections(root, key, edits), None)
    check("saved edits", history.corrections(root, key, rows)["changes"], edits["changes"])
    check("original still intact", report.read_text(encoding="utf-8"), text)
    md = exports.export(root, key, "md")[2].decode()
    check("markdown uses edits", md, "# Meeting\n\n**Ann:** Hello!\n")
    document = exports.export(root, key, "docx")[2]
    with zipfile.ZipFile(io.BytesIO(document)) as archive:
        parts = {name: ET.fromstring(archive.read(name)) for name in archive.namelist()}
        check("Word uses corrections", "".join(parts["word/document.xml"].itertext()),
              "MeetingAnn: Hello!")
    report.write_text(text + text, encoding="utf-8")
    edits["version"] = 1
    check("new source rejects old changes", history.save_corrections(root, key, edits), None)
from transcriber.recovery import available, recover

with TemporaryDirectory() as output:
    root = Path(output)
    options = dict(language="ru", device="cpu", profile="fast", source="both",
                   partials=True, voices=False, recover=True, refine=True, mic="private")
    preferences.save(root, "live", options)
    saved = preferences.defaults(root, "live")
    check("remember live mode", saved["source"], "both")
    check("audio retention and device ids stay private",
          set(saved).intersection({"mic", "refine", "recover"}), set())
    check("file settings remain independent", preferences.defaults(root, "files"), {})
    (root / ".transcriber-live.json").write_text("bad")
    check("invalid preferences fall back", preferences.defaults(root, "live"), {})

with TemporaryDirectory() as output:
    session = LiveSession(Mock(output=output), {"device": ["cpu"], "recover": ["1"]})
    session.decode_file = Mock(return_value=Mock(text="first"))
    session.accept(bytes(320), dict(track, seq=["0"]))
    session.collect(wait=True)
    session.accept(bytes(320), dict(track, seq=["1"]))
    session.accept(bytes(320), dict(track, seq=["2"]))
    check("active sessions cannot be restored", list(available(Path(output))), [])
    session.close(Mock())
    check("interrupted queue remains", list(available(Path(output)))[0]["pending"], 2)
    try:
        recover(session.folder, Mock(side_effect=["second", RuntimeError("interruption")]))
    except RuntimeError:
        pass
    check("recovery checkpoints each chunk", list(available(Path(output)))[0]["pending"], 1)
    restored = recover(session.folder, Mock(return_value="third")).read_text(encoding="utf-8")
    check("saved prefix appears once", restored.count("first"), 1)
    check("tail follows capture order", restored.endswith("second\nthird\n"), True)
    check("successful recovery removes audio queue", list(available(Path(output))), [])

with patch("psutil.cpu_count", return_value=8), patch("os.cpu_count", return_value=16):
    check("single source uses SMT with headroom", LiveCPUWhisper("turbo").threads, 12)
    check("dual source keeps per-worker budget", LiveCPUWhisper("turbo", True).threads, 4)
with patch("psutil.cpu_count", return_value=4), patch("os.cpu_count", return_value=8):
    check("small CPU keeps physical core budget", LiveCPUWhisper("turbo").threads, 4)

with TemporaryDirectory() as output:
    with (
        patch("transcriber.live.find_spec", return_value=True),
        patch("psutil.cpu_count", return_value=8),
        patch("os.cpu_count", return_value=8),
    ):
        dual = LiveSession(Mock(output=output), {"device": ["cpu"], "dual": ["1"]})
    dual.timer = Mock()
    gate = threading.Event()

    def decode_out_of_order(path):
        if path.stem == "0":
            gate.wait(5)
        return Mock(text=path.stem)

    dual.decode_file = decode_out_of_order
    dual.accept(samples, dict(track, seq=["0"]))
    dual.accept(samples, dict(track, track=["shared"], seq=["1"]))
    dual.pending[-1][-1].result(timeout=3)
    check("second source finished first but waits for first", dual.collect(), [])
    gate.set()
    check("parallel results preserve order", [r["track"] for r in dual.collect(wait=True)],
          ["mic", "shared"])
    dual.close(Mock())

with TemporaryDirectory() as output:
    session = LiveSession(Mock(output=output), {"device": ["cpu"], "voices": ["1"]})
    session.optimized_cpu = False
    session.backend = Mock(device="mps", model_name="base")
    session.timer = Mock()
    session.backend.transcribe.return_value.text = "hello"
    with (
        patch("transcriber.check.whisper_model_cached", return_value=(True, None)) as cached,
        patch("transcriber.live.prepare_speaker_imports", side_effect=ImportError),
    ):
        session.prepare()
        session.preparing.result(timeout=5)
        cached.assert_called_once_with("base")
        session.backend.load.assert_called_once()
        session.accept(samples, track, preview=True)
        check("preview independent of speaker preparation", session.warning, "")
        session.accept(samples, dict(track, seq=["0"]))
        line = session.collect(wait=True)[0]["line"]
        check("speaker preparation failure preserves speech", line.endswith("hello"), True)
        check("speaker preparation failure falls back to sources", session.voices, None)
    session.release_models()
    check("stop releases preloaded model", session.backend.model, None)

    session = LiveSession(Mock(output=output), {"device": ["cpu"]})
    session.optimized_cpu = False
    session.backend = Mock(device="cpu")
    session.timer = Mock()
    with patch("transcriber.check.whisper_model_cached", return_value=(False, None)):
        session.prepare()
        session.preparing.result(timeout=5)
        check("no speaker preparation by default", session.speakers, None)
        session.release_models()
        session.backend.load.assert_not_called()

    session = LiveSession(Mock(output=output), {"device": ["cpu"]})
    session.optimized_cpu = False
    session.backend = Mock(device="cpu")
    session.timer = Mock()
    with patch("transcriber.check.whisper_model_cached", return_value=(True, None)):
        session.prepare()
        session.close(Mock())
        check("immediate stop leaves no model", session.backend.model, None)
        check("immediate stop leaves no transcript lines", session.path.read_bytes(), b"")

# The macOS 26 runner decoded a 3.54-second English clip as 109 or 127 words.
audio = np.zeros(56640, dtype=np.float32)
bad = {"text": "garden " * 109, "segments": []}
good = {"text": "The garden is full of flowers.", "segments": []}
backend = make_backend("whisper", "turbo", "mps")
backend.model = Mock()
backend.model.transcribe.side_effect = [bad, good]
result = backend.transcribe(audio, "en", allow_cpu_retry=True)
check("auto mode discards implausible GPU output", (result.text, result.device),
      (good["text"], "cpu"))
check("GPU is available for the next recording", backend.model.to.call_args_list,
      [call("cpu"), call("mps")])
# macOS 26 produced short, garbled transcripts below the 40-word cutoff.
for count in (29, 38):
    dense = {"text": "garden " * count, "segments": []}
    backend.model.transcribe.side_effect = [dense, good]
    result = backend.transcribe(audio, "en", allow_cpu_retry=True)
    check(f"short MPS runaway ({count} words) retries on CPU", result.device, "cpu")
garbled = {"text": "HampиEM化.", "segments": []}
backend.model.transcribe.side_effect = [garbled, good]
check("mixed alphabets within one word trigger an MPS retry",
      backend.transcribe(audio, "en", allow_cpu_retry=True).device, "cpu")
normal = {"text": "Встреча в İstanbul. Welcome.", "segments": []}
backend.model.transcribe.side_effect = [normal]
check("different languages in separate words stay on MPS",
      backend.transcribe(audio, "ru", allow_cpu_retry=True).device, "mps")
backend.model.transcribe.side_effect = [garbled]
check("explicit MPS never silently switches devices",
      backend.transcribe(audio, "en").device, "mps")
backend.model.transcribe.side_effect = [bad]
check("explicit GPU reports implausible output",
      _raises(lambda: backend.transcribe(audio, "en"), RuntimeError), True)
backend.model.transcribe.side_effect = [bad, bad]
check("bad CPU retry also fails before saving",
      _raises(lambda: backend.transcribe(audio, "en", allow_cpu_retry=True), RuntimeError),
      True)
check("measurement progress", progress("[  90s] measuring: 20/50 utterances (40%)"),
      {"stage": "Анализ речи", "done": 20, "total": 50})

print("ALL PASSED" if ok else "FAILURES PRESENT")
raise SystemExit(0 if ok else 1)
