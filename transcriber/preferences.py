"""Local UI defaults per output directory. Never persist inputs or audio consent."""
import json
import re
import threading

from .state import write_text_atomic

FIELDS = {
    "files": {"lang": ("ru", "en", ""), "code": None, "device": ("auto", "cpu"),
              "layout": ("lecture", "detailed")},
    "live": {"language": None, "device": ("auto", "cpu"), "profile": ("auto", "fast"),
             "source": ("mic", "shared", "both"), "partials": bool, "voices": bool},
}
_lock = threading.Lock()


def validated(mode, values):
    if not isinstance(values, dict):
        raise ValueError
    clean = {}
    for key, rule in FIELDS[mode].items():
        value = values.get(key)
        if rule is bool:
            valid = isinstance(value, bool)
        elif rule is None:
            valid = isinstance(value, str) and re.fullmatch("[a-z]{2,3}", value)
            if key == "code" and values.get("lang") != "":
                value, valid = "", True
        else:
            valid = value in rule
        if not valid:
            raise ValueError
        clean[key] = value
    return clean


def defaults(output, mode):
    path = output / f".transcriber-{mode}.json"
    try:
        return validated(mode, json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return {}


def save(output, mode, values):
    data = validated(mode, values)
    with _lock:
        write_text_atomic(output / f".transcriber-{mode}.json", json.dumps(data))
