"""Ruta del código y aislamiento: ninguna prueba puede tocar el candado real de la evaluación."""
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "codigo"))


@pytest.fixture(autouse=True)
def _candado_aislado(tmp_path, monkeypatch):
    import config as cfg
    (tmp_path / "candado").mkdir()
    monkeypatch.setattr(cfg, "CANDADO_PRUEBA", tmp_path / "candado" / "prueba_ejecutada.lock")
