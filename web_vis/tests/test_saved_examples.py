from __future__ import annotations

from pathlib import Path

import web_vis.main as main


def test_list_preloaded_saved_example_paths_prefers_numbered_examples(tmp_path: Path) -> None:
    saved_dir = tmp_path / "saved_examples"
    legacy_path = tmp_path / "saved_example.npz"
    saved_dir.mkdir()
    legacy_path.write_bytes(b"legacy")
    first_path = saved_dir / "example_01.npz"
    third_path = saved_dir / "example_03.npz"
    first_path.write_bytes(b"first")
    third_path.write_bytes(b"third")

    assert main.list_preloaded_saved_example_paths(
        directory=saved_dir,
        legacy_path=legacy_path,
    ) == [first_path, third_path]


def test_list_preloaded_saved_example_paths_falls_back_to_legacy(tmp_path: Path) -> None:
    legacy_path = tmp_path / "saved_example.npz"
    legacy_path.write_bytes(b"legacy")

    assert main.list_preloaded_saved_example_paths(
        directory=tmp_path / "missing_saved_examples",
        legacy_path=legacy_path,
    ) == [legacy_path]


def test_complete_saved_example_batch_requires_full_batch(tmp_path: Path) -> None:
    saved_dir = tmp_path / "saved_examples"
    saved_dir.mkdir()
    (saved_dir / "example_01.npz").write_bytes(b"first")

    assert main.complete_saved_example_batch_paths(directory=saved_dir) == []

    for index in range(main.SAVED_EXAMPLE_BATCH_SIZE):
        main.saved_example_path(index, directory=saved_dir).write_bytes(str(index).encode("ascii"))

    assert len(main.complete_saved_example_batch_paths(directory=saved_dir)) == main.SAVED_EXAMPLE_BATCH_SIZE
