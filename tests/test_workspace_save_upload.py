"""Tests de `workspace.save_upload` (dépôt d'un jeu de données)."""

import io
import shutil

import pytest

import workspace
from builders import acquisition_row, feature, write_dataset


def test_invalid_zip_raises_and_leaves_no_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace, "UPLOAD_DIR", tmp_path)

    with pytest.raises(ValueError, match="illisible"):
        workspace.save_upload(io.BytesIO(b"pas une archive"), "faux.zip")

    assert list(tmp_path.iterdir()) == []


def test_dataset_with_missing_geometry_raises_and_leaves_no_folder(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    monkeypatch.setattr(workspace, "UPLOAD_DIR", uploads)
    broken = feature("vehicle-launcher")
    broken["geometry"] = None
    root = write_dataset(tmp_path / "jeu", [acquisition_row("a1")], {"ground_truth": {"a1": [broken]}})
    archive = shutil.make_archive(str(tmp_path / "jeu"), "zip", root)

    with open(archive, "rb") as f, pytest.raises(ValueError, match="géométrie absente"):
        workspace.save_upload(f, "jeu.zip")

    assert list(uploads.iterdir()) == []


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
