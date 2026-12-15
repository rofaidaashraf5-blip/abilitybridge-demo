"""Locate the model weights, downloading them once on first use.

The weights are not stored in this repository. They are pulled from the
AbilityBridge-AI source repository the first time a model is needed and kept
in a cache directory, so a restart does not download them again.
"""
from __future__ import annotations

import os
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_REPO = "https://raw.githubusercontent.com/rofaidaashraf5-blip/AbilityBridge-AI/main"
SOURCES = {
    "arabic_sign_best.pt": f"{SOURCE_REPO}/models/arabic_sign_yolo/arabic_sign_best.pt",
    "yolo11n.pt": f"{SOURCE_REPO}/yolo11n.pt",
}
MIN_BYTES = 1_000_000


class WeightsError(RuntimeError):
    """Raised when a weight file is missing and cannot be downloaded."""


def cache_dir() -> Path:
    override = os.environ.get("ABILITYBRIDGE_CACHE")
    base = Path(override) if override else Path.home() / ".cache" / "abilitybridge"
    return base


def _usable(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size >= MIN_BYTES
    except OSError:
        return False


def model_path(filename: str, timeout: int = 120) -> str:
    """Return an absolute path to ``filename``, downloading it if needed."""
    if filename not in SOURCES:
        raise WeightsError(f"Unknown weight file: {filename}")

    for candidate in (ROOT / "models" / filename, cache_dir() / filename):
        if _usable(candidate):
            return str(candidate)

    target = cache_dir() / filename
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise WeightsError(
            "تعذّر إنشاء مجلد التحميل للموديل. "
            f"Could not create the model cache folder: {error}"
        ) from error

    partial = target.with_suffix(target.suffix + ".part")
    try:
        request = urllib.request.Request(SOURCES[filename], headers={"User-Agent": "abilitybridge-demo"})
        with urllib.request.urlopen(request, timeout=timeout) as response, open(partial, "wb") as handle:
            while True:
                chunk = response.read(1024 * 256)
                if not chunk:
                    break
                handle.write(chunk)
        if not _usable(partial):
            raise WeightsError(
                "ملف الموديل الذي تم تحميله غير مكتمل. "
                f"The downloaded weight file looks incomplete: {SOURCES[filename]}"
            )
        partial.replace(target)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as error:
        partial.unlink(missing_ok=True)
        raise WeightsError(
            "تعذّر تحميل ملف الموديل من الإنترنت، فلم يعمل هذا التبويب. "
            "تأكّدي من الاتصال بالإنترنت ثم أعيدي المحاولة. "
            f"Could not download {filename} from {SOURCES[filename]}: {error}"
        ) from error

    return str(target)
