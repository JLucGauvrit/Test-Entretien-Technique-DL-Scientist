"""Tests de `evaluations.data_collect.extract_zip` (archive .zip déposée par un utilisateur)."""

import zipfile

import pytest

from builders import acquisition_row, write_dataset
from evaluations.data_collect import extract_zip, load_dataset


def make_zip(path, files: dict[str, str]):
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return path


def zip_folder(folder, zip_path, prefix=""):
    with zipfile.ZipFile(zip_path, "w") as archive:
        for file in folder.rglob("*"):
            if file.is_file():
                archive.write(file, prefix + file.relative_to(folder).as_posix())
    return zip_path


def test_returns_folder_containing_acquisitions_csv(tmp_path):
    archive = make_zip(tmp_path / "data.zip", {"acquisitions.csv": "x"})

    root = extract_zip(archive, tmp_path / "out")

    assert root == (tmp_path / "out").resolve()
    assert (root / "acquisitions.csv").is_file()


def test_finds_dataset_inside_a_subfolder(tmp_path):
    archive = make_zip(tmp_path / "data.zip", {"mon_jeu/acquisitions.csv": "x"})

    root = extract_zip(archive, tmp_path / "out")

    assert root == (tmp_path / "out" / "mon_jeu").resolve()


def test_macosx_folder_is_ignored(tmp_path):
    archive = make_zip(tmp_path / "data.zip", {
        "data/acquisitions.csv": "x",
        "__MACOSX/data/acquisitions.csv": "métadonnées macOS",
    })

    root = extract_zip(archive, tmp_path / "out")

    assert root.name == "data"


def test_no_acquisitions_csv_raises(tmp_path):
    archive = make_zip(tmp_path / "data.zip", {"readme.txt": "x"})

    with pytest.raises(ValueError, match="exactement un acquisitions.csv"):
        extract_zip(archive, tmp_path / "out")


def test_two_acquisitions_csv_raise(tmp_path):
    archive = make_zip(tmp_path / "data.zip", {"a/acquisitions.csv": "x", "b/acquisitions.csv": "x"})

    with pytest.raises(ValueError, match="exactement un acquisitions.csv"):
        extract_zip(archive, tmp_path / "out")


def test_zip_slip_is_refused_and_nothing_is_written(tmp_path):
    archive = make_zip(tmp_path / "data.zip", {"acquisitions.csv": "x", "../evil.txt": "pwned"})

    with pytest.raises(ValueError, match="Chemin interdit"):
        extract_zip(archive, tmp_path / "out")

    assert not (tmp_path / "evil.txt").exists()
    assert not (tmp_path / "out" / "acquisitions.csv").exists()


def test_extracted_dataset_can_be_loaded(tmp_path):
    source = write_dataset(tmp_path / "src", [acquisition_row("a1")])
    archive = zip_folder(source, tmp_path / "data.zip", prefix="jeu/")

    dataset = load_dataset(extract_zip(archive, tmp_path / "out"))

    assert list(dataset.acquisitions["acquisition_id"]) == ["a1"]


def test_file_that_is_not_a_zip_raises_value_error(tmp_path):
    fake = tmp_path / "data.zip"
    fake.write_bytes(b"pas une archive")

    with pytest.raises(ValueError, match="illisible"):
        extract_zip(fake, tmp_path / "out")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
