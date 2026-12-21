"""Tests de `evaluations.data_collect.default_data_dir` (dossier des données par défaut)."""

from pathlib import Path

import pytest

from evaluations.data_collect import default_data_dir

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_uses_data_dir_environment_variable(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    assert default_data_dir() == tmp_path


def test_falls_back_to_repository_data_folder(monkeypatch):
    monkeypatch.delenv("DATA_DIR", raising=False)
    assert default_data_dir() == REPO_ROOT / "data"


def test_returns_a_path(monkeypatch):
    monkeypatch.setenv("DATA_DIR", "/data")
    assert isinstance(default_data_dir(), Path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
