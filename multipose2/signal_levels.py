"""Match signal-reduced image folders to a reference set, tile by tile.

A signal-reduction experiment keeps one folder of images per signal level (say
100%, 75%, ..., 1% of the original transcripts) and scores a model on each. The
comparison is only valid if every level holds the same tiles as the reference
(H&E plus masks), so matching here is strict: every reference tile must be
found exactly once at every level, or the call fails and names what is missing.

Tiles are matched by a sample id pulled from each filename with a regex, the
same convention ``io.synthesize_multimodal_training_dir`` uses. A regex that
parses the wrong part of a filename (for example a greedy ``.*`` that takes a
level suffix such as ``_40`` as a coordinate) produces ids that match nothing,
and the error shows example ids from both sides so the mismatch is visible.
"""

import re
from pathlib import Path

from .io import _is_training_image_file, _sample_id_from_path

DEFAULT_LEVEL_REGEX = r"(\d+(?:\.\d+)?)"


def discover_levels(root, level_regex=DEFAULT_LEVEL_REGEX, subdir=""):
    """Signal-level folders under ``root``, keyed by level.

    Args:
        root (str or Path): Folder holding one subfolder per level.
        level_regex (str): Regex whose first group is the level as a number,
            searched in each subfolder's name. Subfolders it does not match are
            skipped and returned in ``skipped``.
        subdir (str): Optional path inside each level folder where the images
            live, such as ``"Test"``.

    Returns:
        tuple: ``(levels, skipped)`` where ``levels`` maps float level to the
        image folder, sorted by level, and ``skipped`` lists unmatched names.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"signal-level root does not exist: {root}")
    levels, skipped = {}, []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        m = re.search(level_regex, d.name)
        if m is None:
            skipped.append(d.name)
            continue
        level = float(m.group(1))
        folder = d / subdir if subdir else d
        if level in levels:
            raise ValueError(
                f"two folders give level {level:g}: {levels[level]} and {folder}")
        if not folder.is_dir():
            raise FileNotFoundError(f"level {level:g}: no folder {folder}")
        levels[level] = folder
    if not levels:
        raise ValueError(
            f"no subfolder of {root} matched level_regex {level_regex!r}; "
            f"found {skipped[:10]}")
    return dict(sorted(levels.items())), skipped


def index_images(directory, sample_id_regex, image_extensions, mask_filter=None):
    """``{sample_id: path}`` for every image in ``directory``.

    Masks and Cellpose outputs are skipped. Two images with the same id is an
    error, since the pairing would then be arbitrary.
    """
    directory = Path(directory)
    index = {}
    for p in sorted(directory.iterdir()):
        if not p.is_file() or not _is_training_image_file(p, mask_filter,
                                                          image_extensions):
            continue
        sid = _sample_id_from_path(p, sample_id_regex)
        if sid in index:
            raise ValueError(
                f"{directory}: {index[sid].name} and {p.name} both give sample "
                f"id {sid!r}; fix sample_id_regex so ids are unique")
        index[sid] = p
    return index


def align_levels(reference_ids, level_dirs, sample_id_regex, image_extensions,
                 mask_filter=None):
    """Find every reference tile at every level, or fail naming what is missing.

    Args:
        reference_ids (iterable of str): Sample ids of the reference set.
        level_dirs (dict): ``{level: folder}``, as from ``discover_levels``.
        sample_id_regex (str): Regex giving the sample id, as in synthesis.
        image_extensions (tuple of str): Image suffixes to consider.
        mask_filter (str, optional): Mask suffix to skip.

    Returns:
        tuple: ``(aligned, extras)``. ``aligned`` maps level to
        ``{sample_id: path}`` in ``reference_ids`` order; ``extras`` maps level
        to the number of files there that are not in the reference (tiles from
        another split, say), which are ignored.
    """
    ref = list(reference_ids)
    if not ref:
        raise ValueError("reference set is empty")
    aligned, extras, problems = {}, {}, []
    for level, folder in level_dirs.items():
        index = index_images(folder, sample_id_regex, image_extensions, mask_filter)
        missing = [s for s in ref if s not in index]
        if missing:
            found = sorted(index)
            problems.append(
                f"level {level:g} ({folder}): {len(missing)} of {len(ref)} tiles "
                f"missing, e.g. {missing[:3]}; ids found there look like "
                f"{found[:3]}")
            continue
        aligned[level] = {s: index[s] for s in ref}
        extras[level] = len(index) - len(ref)
    if problems:
        raise ValueError(
            "signal levels do not cover the reference tiles:\n  "
            + "\n  ".join(problems)
            + f"\nsample_id_regex is {sample_id_regex!r}. If the ids above differ "
            "only in which numbers were taken as coordinates, the regex is "
            "reading a level suffix as a coordinate; anchor it, e.g. "
            r"r'(DRG_\d+)_[A-Za-z]+_(\d+_\d+)'.")
    return aligned, extras
