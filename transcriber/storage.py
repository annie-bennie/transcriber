"""Check the upload and result locations independently, including Docker mounts."""
import shutil
import tempfile


def storage_warning(output, upload_bytes=0):
    warnings = []
    for path, required, label in (
        (tempfile.gettempdir(), upload_bytes, "временных файлов"),
        (output, 0, "результатов"),
    ):
        try:
            free = shutil.disk_usage(path).free
        except OSError:
            warnings.append(f"Не удалось проверить место для {label}.")
            continue
        if free <= required:
            raise ValueError(f"Недостаточно места для {label}. "
                             f"Освободите место на диске {path}.")
        # Model downloads and the duration of a call are unknown. Warn, don't
        # reject a short recording based on an estimated storage budget.
        if free - required < 512 * 1024**2:
            warnings.append(f"Для {label} остаётся меньше 512 МБ. Проверьте место на диске.")
    return " ".join(warnings)
