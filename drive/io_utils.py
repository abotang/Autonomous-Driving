"""File protocol shared by the command line and local control panel."""
import csv
import json
import os
import tempfile
from pathlib import Path

from .task import FIELDS


def save_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     suffix=".tmp", delete=False) as f:
        f.write(text)
    os.replace(f.name, path)


def save_json(path, obj):
    save_text(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def append_rows(path, rows):
    if not rows:
        return
    with path.open("a", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        if f.tell() == 0:
            wr.writeheader()
        wr.writerows(rows)


def csv_rows(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if all(r.get(k) is not None for k in FIELDS)]


def replace_rows(path, rows):
    import io
    f = io.StringIO(newline="")
    out = csv.DictWriter(f,fieldnames=FIELDS)
    out.writeheader()
    out.writerows(rows)
    save_text(path,f.getvalue())
