"""Short browser messages with the original diagnostic available on demand."""
import errno
import re


def describe_error(exc):
    messages = []
    current = exc
    while current is not None and len(messages) < 6:
        messages.append(str(current) or type(current).__name__)
        current = current.__cause__
    detail = "\n".join(messages)
    text = detail.lower()
    if getattr(exc, "errno", None) == errno.ENOSPC or any(
            s in text for s in ("no space left", "disk full", "winerror 112")):
        message = "Закончилось место на диске. Освободите место и повторите попытку."
    elif "cuda" in text and "out of memory" in text:
        message = "Не хватает видеопамяти. Закройте другие программы или выберите CPU."
    elif isinstance(exc, PermissionError) or "permission denied" in text:
        message = "Нет доступа к файлу или папке. Проверьте права на чтение и запись."
    elif any(s in text for s in ("connection refused", "connection reset", "timed out",
                                 "offline mode", "network is unreachable")):
        message = "Не удалось подключиться для загрузки. Проверьте интернет и повторите попытку."
    elif isinstance(exc, ValueError) and re.match("[А-ЯЁ]", str(exc)):
        return {"error": str(exc)}
    else:
        message = "Не удалось завершить обработку. Откройте подробности, чтобы узнать причину."
    return {"error": message, "diagnostic": detail}
