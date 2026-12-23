"""Tests de `workspace.save_upload` (dépôt d'un jeu de données)."""

import io

import pytest

import workspace


def test_invalid_zip_raises_and_leaves_no_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace, "UPLOAD_DIR", tmp_path)

    with pytest.raises(ValueError, match="illisible"):
        workspace.save_upload(io.BytesIO(b"pas une archive"), "faux.zip")

    assert list(tmp_path.iterdir()) == []


def test_delete_dataset_removes_folder_and_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(workspace, "_cache", {("dataset", "0a1b2c3d"): None, ("dataset", "default"): None})
    (tmp_path / "0a1b2c3d").mkdir()

    workspace.delete_dataset("0a1b2c3d")

    assert list(tmp_path.iterdir()) == []
    assert list(workspace._cache) == [("dataset", "default")]


def test_delete_dataset_refuses_default_and_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace, "UPLOAD_DIR", tmp_path)

    with pytest.raises(PermissionError):
        workspace.delete_dataset(workspace.DEFAULT_ID)
    for dataset_id in ("ffffffff", ".."):
        with pytest.raises(workspace.UnknownDataset):
            workspace.delete_dataset(dataset_id)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
