"""Tests de `workspace.save_upload` (dépôt d'un jeu de données)."""

import io

import pytest

import workspace


def test_invalid_zip_raises_and_leaves_no_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace, "UPLOAD_DIR", tmp_path)

    with pytest.raises(ValueError, match="illisible"):
        workspace.save_upload(io.BytesIO(b"pas une archive"), "faux.zip")

    assert list(tmp_path.iterdir()) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
