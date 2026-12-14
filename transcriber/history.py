"""Metadata for browser results. Transcripts stay in their original files."""
import hashlib
import json
import math
import re
import secrets
import sqlite3
import time
from contextlib import closing, contextmanager
from pathlib import Path


def segments(state, text):
    """Only return the fields needed for reading and editing, never raw model data."""
    if state:
        try:
            data = json.loads(state.read_text(encoding="utf-8"))
            rows = [{"speaker": str(row.get("speaker") or ""), "text": str(row["text"]),
                     "start": float(row["start"]), "end": float(row["end"])}
                    for row in data["segments"]]
            if all(0 <= r["start"] <= r["end"] and math.isfinite(r["end"]) for r in rows):
                return rows
            return []
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
            return []
    rows = []
    for line in text.splitlines():
        match = re.match(r"^\[(\d+):(\d\d):(\d\d)\] ([^:]+): (.*)$", line)
        if match:
            h, m, s, speaker, phrase = match.groups()
            rows.append({"speaker": speaker, "text": phrase,
                         "start": int(h) * 3600 + int(m) * 60 + int(s), "end": None})
        elif rows:
            rows[-1]["text"] += " " + line
        elif line:
            return []
    return rows


@contextmanager
def catalog(output):
    path = output / ".transcriber.sqlite"
    if path.is_symlink():
        raise ValueError("Недоступен каталог записей.")
    with closing(sqlite3.connect(path, timeout=2)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("""CREATE TABLE IF NOT EXISTS records (
            id TEXT PRIMARY KEY, folder TEXT UNIQUE, title TEXT, created INTEGER,
            report TEXT, checkpoint TEXT, kind TEXT)""")
        db.execute("""CREATE TABLE IF NOT EXISTS corrections (
            id TEXT, fingerprint TEXT, version INTEGER, data TEXT,
            PRIMARY KEY(id, fingerprint))""")
        with db:
            yield db


def register(report, title, kind, checkpoint=None):
    """A missing or locked index must never prevent access to the actual result."""
    folder = report.parent
    try:
        with catalog(folder.parent) as db:
            db.execute("""INSERT INTO records VALUES (?,?,?,?,?,?,?)
                ON CONFLICT(folder) DO UPDATE SET
                    report=excluded.report, kind=excluded.kind""",
                       (secrets.token_hex(16), folder.name, title, int(time.time() * 1000),
                        report.name, checkpoint.name if checkpoint else None, kind))
            return db.execute("SELECT id FROM records WHERE folder=?",
                              (folder.name,)).fetchone()[0]
    except (OSError, sqlite3.Error, ValueError):
        return None


def local_path(output, folder, name, suffix):
    if (not name or not folder or Path(folder).name != folder or Path(name).name != name
            or folder in (".", "..") or ":" in folder or ":" in name):
        return None
    path = output / folder / name
    try:
        if (path.suffix == suffix and path.is_file() and not path.is_symlink()
                and path.resolve().parent.parent == output.resolve()):
            return path
    except (OSError, RuntimeError):
        pass
    return None


def entries(output, identifier=None):
    if not (output / ".transcriber.sqlite").exists():
        return
    with catalog(output) as db:
        rows = db.execute("SELECT * FROM records WHERE ? IS NULL OR id=? "
                          "ORDER BY created DESC", (identifier, identifier)).fetchall()
    for row in rows:
        text = local_path(output, row["folder"], row["report"], ".txt")
        if text:
            state = local_path(output, row["folder"], row["checkpoint"], ".json")
            info = {key: row[key] for key in ("id", "title", "kind", "created")}
            yield info, text, state


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()


def corrections(output, identifier, rows):
    key = fingerprint(rows)
    with catalog(output) as db:
        row = db.execute("SELECT version,data FROM corrections WHERE id=? AND fingerprint=?",
                         (identifier, key)).fetchone()
    return {"fingerprint": key, "version": row["version"] if row else 0,
            "changes": json.loads(row["data"]) if row else {"names": {}, "phrases": {}}}


def save_corrections(output, identifier, payload):
    _, report, state = next(entries(output, identifier))
    rows = segments(state, report.read_text(encoding="utf-8"))
    key = fingerprint(rows)
    if not rows or key != payload["fingerprint"]:
        return None
    names = payload["changes"]["names"]
    phrases = payload["changes"]["phrases"]
    speakers = {row["speaker"] for row in rows}
    if not isinstance(names, dict) or not isinstance(phrases, dict):
        raise ValueError
    for label, name in names.items():
        if (label not in speakers or not isinstance(name, str) or not name.strip()
                or len(name) > 100 or "\n" in name or "\r" in name):
            raise ValueError
    for index, phrase in phrases.items():
        if (not re.fullmatch(r"0|[1-9][0-9]{0,8}", index) or int(index) >= len(rows)
                or not isinstance(phrase, str) or len(phrase) > 50000):
            raise ValueError
    data = json.dumps({"names": names, "phrases": phrases}, ensure_ascii=False)
    with catalog(output) as db:
        db.execute("BEGIN IMMEDIATE")
        current = db.execute("SELECT version FROM corrections WHERE id=? AND fingerprint=?",
                             (identifier, key)).fetchone()
        version = current["version"] if current else 0
        if payload["version"] != version:
            return None
        db.execute("INSERT OR REPLACE INTO corrections VALUES(?,?,?,?)",
                   (identifier, key, version + 1, data))
        return version + 1
