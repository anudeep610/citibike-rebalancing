"""Extract CSV files from Citi Bike zip archives (some contain nested zips)."""
from __future__ import annotations

import zipfile
from pathlib import Path


def _skip(name: str) -> bool:
    """True for macOS metadata entries that must be ignored."""
    parts = Path(name).parts
    return "__MACOSX" in parts or Path(name).name.startswith("._")


def extract_csvs(zip_path: str | Path, tmp_dir: str | Path) -> list[Path]:
    """Extract every CSV in a zip (recursing into inner zips) and return their paths.

    Args:
        zip_path: archive to read.
        tmp_dir: folder to extract into (created if missing). Inner zips are
            extracted into sub-folders and deleted afterwards.
    """
    zip_path, tmp_dir = Path(zip_path), Path(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    csvs: list[Path] = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir() or _skip(info.filename):
                continue
            target = Path(zf.extract(info, tmp_dir))
            if target.suffix.lower() == ".zip":
                csvs += extract_csvs(target, tmp_dir / (target.stem + "_inner"))
                target.unlink()
            elif target.suffix.lower() == ".csv":
                csvs.append(target)
    return csvs
