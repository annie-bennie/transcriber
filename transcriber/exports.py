"""Export saved browser results without loading inference models."""
import re
from itertools import groupby

from . import history


def corrected(rows, changes):
    for i, row in enumerate(rows):
        phrase = changes["phrases"].get(str(i), row["text"])
        text = " ".join(phrase.split())
        if text:
            label = row["speaker"]
            yield dict(row, speaker=changes["names"].get(label, label), text=text)


def paragraphs(rows):
    for speaker, group in groupby(rows, key=lambda row: row["speaker"]):
        yield speaker, " ".join(row["text"] for row in group)


def markdown(title, rows):
    def escape(text):
        text = re.sub(r"([\\`*_\[\]<>|~&])", r"\\\1", text)
        return re.sub(r"^(\d+)?([#+.\-)])(?=\s)", r"\1\\\2", text)

    blocks = ["# " + escape(title)]
    for speaker, phrase in paragraphs(rows):
        prefix = f"**{escape(speaker)}:** " if speaker else ""
        blocks.append(prefix + escape(phrase))
    return ("\n\n".join(blocks) + "\n").encode()


FORMATS = {"md": ("text/markdown; charset=utf-8", markdown)}


def export(output, identifier, extension):
    mime, render = FORMATS[extension]
    info, report, state = next(history.entries(output, identifier))
    rows = history.segments(state, report.read_text(encoding="utf-8"))
    if not rows:
        raise ValueError
    edits = history.corrections(output, identifier, rows)
    content = render(info["title"], list(corrected(rows, edits["changes"])))
    return mime, info["title"] + "." + extension, content
