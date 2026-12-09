import numpy as np
import pytest

from multipose2 import io
from multipose2.signal_levels import align_levels, discover_levels, index_images

REGEX = r"(DRG_\d+)_.*_(\d+_\d+)"
EXT = (".png", ".tif")
TILES = ["DRG_1_3500_0", "DRG_2_0_500"]


def _img(path):
    io.imsave(str(path), np.zeros((8, 8), np.uint8))


def _levels(tmp_path, names_by_level):
    root = tmp_path / "levels"
    for level, names in names_by_level.items():
        d = root / level
        d.mkdir(parents=True)
        for n in names:
            _img(d / n)
    return root


def test_discover_levels_sorted_and_skips_unnumbered(tmp_path):
    root = _levels(tmp_path, {"100pct": [], "5pct": [], "40pct": [], "notes": []})
    levels, skipped = discover_levels(root)
    assert list(levels) == [5.0, 40.0, 100.0]
    assert skipped == ["notes"]


def test_discover_levels_rejects_duplicate_level(tmp_path):
    root = _levels(tmp_path, {"SNR_40": [], "40pct": []})
    with pytest.raises(ValueError, match="two folders give level 40"):
        discover_levels(root)


def test_discover_levels_subdir(tmp_path):
    root = _levels(tmp_path, {"10": []})
    with pytest.raises(FileNotFoundError):
        discover_levels(root, subdir="Test")
    (root / "10" / "Test").mkdir()
    levels, _ = discover_levels(root, subdir="Test")
    assert levels[10.0] == root / "10" / "Test"


def test_align_matches_by_tile_and_ignores_masks_and_extras(tmp_path):
    root = _levels(tmp_path, {
        "50": ["DRG_1_Trans50_3500_0.png", "DRG_2_Trans50_0_500.png",
               "DRG_3_Trans50_0_0.png", "DRG_1_Trans50_3500_0_masks.png"],
    })
    levels, _ = discover_levels(root)
    aligned, extras = align_levels(TILES, levels, REGEX, EXT, "_masks.png")
    assert list(aligned[50.0]) == TILES
    assert aligned[50.0]["DRG_1_3500_0"].name == "DRG_1_Trans50_3500_0.png"
    assert extras[50.0] == 1


def test_align_fails_loudly_on_level_suffix_after_coordinates(tmp_path):
    # the greedy regex reads "0_40" as the coordinates of DRG_1_..._3500_0_40
    root = _levels(tmp_path, {
        "40": ["DRG_1_Trans_3500_0_40.png", "DRG_2_Trans_0_500_40.png"],
    })
    levels, _ = discover_levels(root)
    with pytest.raises(ValueError, match="2 of 2 tiles missing"):
        align_levels(TILES, levels, REGEX, EXT)
    # an anchored regex fixes it
    aligned, _ = align_levels(TILES, levels, r"(DRG_\d+)_[A-Za-z]+_(\d+_\d+)", EXT)
    assert aligned[40.0]["DRG_2_0_500"].name == "DRG_2_Trans_0_500_40.png"


def test_align_reports_every_bad_level(tmp_path):
    root = _levels(tmp_path, {
        "10": ["DRG_1_T_3500_0.png"],
        "20": ["DRG_2_T_0_500.png"],
        "30": ["DRG_1_T_3500_0.png", "DRG_2_T_0_500.png"],
    })
    levels, _ = discover_levels(root)
    with pytest.raises(ValueError) as e:
        align_levels(TILES, levels, REGEX, EXT)
    assert "level 10" in str(e.value) and "level 20" in str(e.value)
    assert "level 30" not in str(e.value)


def test_index_rejects_two_files_with_one_id(tmp_path):
    d = tmp_path / "x"
    d.mkdir()
    _img(d / "DRG_1_A_3500_0.png")
    _img(d / "DRG_1_B_3500_0.tif")
    with pytest.raises(ValueError, match="both give sample id"):
        index_images(d, REGEX, EXT)
