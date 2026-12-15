"""Punto d'ingresso per Vercel: espone la stessa app Flask di webapp/app.py.

In locale si continua a usare `python webapp/app.py` (o gunicorn, come su Render).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "webapp"))

from app import app  # noqa: E402

__all__ = ["app"]
