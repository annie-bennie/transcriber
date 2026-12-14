"""Export saved browser results without loading inference models."""
import re
from io import BytesIO
from itertools import groupby
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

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


DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml"


def docx(title, rows):
    """A minimal WordprocessingML document with no external relationships."""
    def run(text, size=23, bold=False):
        clean = re.sub(r"[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]", "", text)
        emphasis = '<w:b/><w:color w:val="075D56"/>' if bold else ""
        return ('<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/>'
                f'{emphasis}<w:sz w:val="{size}"/></w:rPr>'
                f'<w:t xml:space="preserve">{escape(clean)}</w:t></w:r>')

    body = ['<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/'
            '2006/main"><w:body><w:p><w:pPr><w:keepNext/><w:spacing w:after="300"/>'
            '</w:pPr>' + run(title, 40, True) + '</w:p>']
    for speaker, text in paragraphs(rows):
        prefix = run(speaker + ": ", bold=True) if speaker else ""
        body.append('<w:p><w:pPr><w:spacing w:after="180" w:line="306" w:lineRule="auto"/>'
                    '</w:pPr>' + prefix + run(text) + '</w:p>')
    body.append('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
                '<w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134" '
                'w:header="567" w:footer="567" w:gutter="0"/></w:sectPr>'
                '</w:body></w:document>')
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml",
                         '<Types xmlns="http://schemas.openxmlformats.org/package/2006/'
                         'content-types"><Default Extension="rels" ContentType="application/'
                         'vnd.openxmlformats-package.relationships+xml"/>'
                         '<Override PartName="/word/document.xml" '
                         f'ContentType="{DOCX}.document.main+xml"/></Types>')
        archive.writestr("_rels/.rels",
                         '<Relationships xmlns="http://schemas.openxmlformats.org/package/'
                         '2006/relationships"><Relationship Id="rId1" Type="http://schemas.'
                         'openxmlformats.org/officeDocument/2006/relationships/'
                         'officeDocument" '
                         'Target="word/document.xml"/></Relationships>')
        archive.writestr("word/document.xml", "".join(body))
    return buffer.getvalue()


def subtitle_time(ms, separator=","):
    seconds, fraction = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}{separator}{fraction:03}"


def cues(rows):
    if not rows or any(row["end"] is None for row in rows):
        raise ValueError("This recording has no complete subtitle timings")
    for row in sorted(rows, key=lambda row: row["start"]):
        start = round(row["start"] * 1000)
        end = max(start + 1, round(row["end"] * 1000))
        speaker = " ".join(row["speaker"].split())
        text = f'{speaker}: {row["text"]}' if speaker else row["text"]
        yield start, end, escape(text)


def srt(title, rows):
    blocks = [f"{i}\n{subtitle_time(start)} --> {subtitle_time(end)}\n{text}\n"
              for i, (start, end, text) in enumerate(cues(rows), 1)]
    return "\n".join(blocks).encode("utf-8")


def vtt(title, rows):
    blocks = [f"{subtitle_time(start, '.')} --> {subtitle_time(end, '.')}\n{text}\n"
              for start, end, text in cues(rows)]
    return ("WEBVTT\n\n" + "\n".join(blocks)).encode("utf-8")


FORMATS = {"md": ("text/markdown; charset=utf-8", markdown),
           "vtt": ("text/vtt; charset=utf-8", vtt),
           "srt": ("application/x-subrip; charset=utf-8", srt),
           "docx": (DOCX + ".document", docx)}


def export(output, identifier, extension):
    mime, render = FORMATS[extension]
    info, report, state = next(history.entries(output, identifier))
    rows = history.segments(state, report.read_text(encoding="utf-8"))
    if not rows:
        raise ValueError
    edits = history.corrections(output, identifier, rows)
    content = render(info["title"], list(corrected(rows, edits["changes"])))
    return mime, info["title"] + "." + extension, content
