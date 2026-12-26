"""Commit a complete JSON snapshot without clobbering adjacent files."""

import json
import tempfile
from pathlib import Path


def write_json(path: Path, data) -> None:
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    f = tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8")
    tmp = Path(f.name)
    try:
        with f:
            f.write(payload)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
