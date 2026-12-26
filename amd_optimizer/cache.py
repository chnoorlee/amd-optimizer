"""Store inert, versioned configuration names. Never execute data from the cache."""

import hashlib
import json
from pathlib import Path

from .storage import write_json


def location(directory, model, inputs, device, protocol):
    if directory is None:
        return None
    key = dict(
        schema=2,
        model=type(model).__name__,
        device=device,
        protocol=protocol,
        tensors=[
            [list(t.shape), list(t.stride()), str(t.dtype)] for t in (*inputs, *model.parameters())
        ],
        eps=getattr(getattr(model, "norm", None), "eps", None),
    )
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    return Path(directory) / f"{digest}.json"


def read(path):
    if path is None:
        return {}
    try:
        hints = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    if not isinstance(hints, dict) or not all(isinstance(v, str) for v in hints.values()):
        return {}
    return hints


def save(path, **configs):
    if path is None:
        return
    data = {k: v for k, v in configs.items() if v is not None}
    write_json(path, data)
