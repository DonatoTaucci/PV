"""Punto d'ingresso per Vercel: espone la stessa app Flask di webapp/app.py.

In locale si continua a usare `python webapp/app.py` (o gunicorn, come su Render).

Il runtime Python di Vercel non ha libgomp, la libreria OpenMP che serve a LightGBM.
In vendor/ c'è una copia presa dal wheel di scikit-learn (compilata per glibc 2.17)
con il soname rinominato in libgomp.so.1: caricandola prima di importare l'app,
LightGBM la trova già in memoria.
"""
import ctypes
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
_LIBGOMP = ROOT / "vendor" / "libgomp.so.1"
if _LIBGOMP.exists():
    try:
        ctypes.CDLL(str(_LIBGOMP), mode=ctypes.RTLD_GLOBAL)
    except OSError:
        pass

sys.path.insert(0, str(ROOT / "webapp"))

from app import app  # noqa: E402

__all__ = ["app"]
