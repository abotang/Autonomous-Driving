"""Standalone trajectory viewer using measured positions, not UI-generated decisions."""
import json
from pathlib import Path
from .io_utils import save_text


def render(run, record):
    page=Path(run)/"replay.html"
    raw=json.dumps(record,ensure_ascii=True,allow_nan=False).replace("<","\\u003c")
    html=Path(__file__).with_name("replay.html").read_text(encoding="utf-8")
    save_text(page,html.replace("/*TRACE*/null",raw))
    return page
