"""Opt-in live journal. Each accepted chunk is either PCM or a committed caption."""
import re
import sqlite3
from contextlib import closing, contextmanager

from .state import write_text_atomic


@contextmanager
def journal(folder, create=False):
    path = folder / ".queue.sqlite"
    if path.is_symlink() or folder.is_symlink() or (not create and not path.is_file()):
        raise ValueError("Очередь записи недоступна.")
    with closing(sqlite3.connect(path, timeout=0, check_same_thread=False)) as db:
        # A session can move between HTTP threads but only the owner may recover it.
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA secure_delete=ON")
        db.execute("PRAGMA locking_mode=EXCLUSIVE")
        db.execute("BEGIN EXCLUSIVE")
        if create:
            db.execute("CREATE TABLE chunks (seq INTEGER PRIMARY KEY, track TEXT, ms INTEGER,"
                       " audio BLOB, line TEXT)")
            db.execute("CREATE TABLE settings (language TEXT, device TEXT, profile TEXT)")
        db.commit()
        yield db


def available(output):
    for folder in output.glob("live-*"):
        if not re.fullmatch(r"live-[a-z0-9_]+", folder.name):
            continue
        path = folder / ".queue.sqlite"
        if not path.is_file():
            continue
        try:
            modified = int(path.stat().st_mtime * 1000)
            with journal(folder) as db:
                sql = "SELECT count(*), count(audio) FROM chunks"
                total, pending = db.execute(sql).fetchone()
            if total:
                yield {"id": folder.name, "pending": pending, "modified": modified}
        except (OSError, sqlite3.Error, ValueError):
            continue  # still recording in another process, or not our journal


def recover(folder, decode):
    """Rebuild from the journal, never append twice after another interruption."""
    with journal(folder) as db:
        language, device, profile = db.execute("SELECT * FROM settings").fetchone()
        if not re.fullmatch("[a-z]{2,3}", language):
            raise ValueError("Проверьте код языка.")
        lines = []
        seq = -1
        while True:
            row = db.execute("SELECT seq, track, ms, audio FROM chunks "
                             "WHERE seq > ? AND audio IS NOT NULL ORDER BY seq LIMIT 1",
                             (seq,)).fetchone()
            if not row:
                break
            seq, track, ms, raw = row
            line = decode(language, device, profile, track, ms, raw)
            with db:
                db.execute("UPDATE chunks SET audio=NULL, line=? WHERE seq=?", (line, seq))
        for line, in db.execute("SELECT line FROM chunks ORDER BY seq"):
            if line:
                lines.append(line + "\n")
        report = folder / "recovered.txt"
        write_text_atomic(report, "".join(lines))
    (folder / ".queue.sqlite").unlink()
    return report
