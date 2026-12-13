# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Pickle-free storage of fitted learned metrics as .npz archives."""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np


def archive_path(path: str | Path) -> Path:
    """The file an archive saved under path is written to.

    np.savez adds .npz to a name that does not end in it, so save("model")
    writes model.npz. Naming the file here, for saving and loading alike,
    lets load("model") find what save("model") wrote.
    """
    name = os.fspath(path)
    return Path(name if name.endswith(".npz") else name + ".npz")


def save_arrays(path: str | Path, arrays: Mapping[str, Any]) -> None:
    """Write arrays to an .npz archive that loads without unpickling.

    The archive is written to archive_path(path): .npz is added to a name
    that does not end in it.

    Checked here rather than left to np.savez(allow_pickle=False), which the
    oldest supported numpy does not have: an object array can only be stored
    by pickling it, and a file that needs unpickling runs code when loaded.

    Raises:
        ValueError: If one of the arrays holds Python objects
    """
    for key, value in arrays.items():
        if np.asarray(value).dtype == object:
            raise ValueError(
                f"Cannot save {key!r}: it holds Python objects, which only a "
                "pickle can store, and saved models are pickle-free. Class "
                "labels must be numbers or strings."
            )
    np.savez(archive_path(path), **arrays)


def load_arrays(path: str | Path) -> dict[str, np.ndarray]:
    """Read every array of an .npz archive into memory and close the file.

    Read eagerly so the archive is closed before anything is decoded: an open
    NpzFile kept alive by an exception's traceback leaves the file locked
    against deletion on Windows.

    Args:
        path: The archive, as given to save(): a name without .npz finds the
            file save() wrote under it

    Raises:
        FileNotFoundError: If there is no such file
        ValueError: If the file is not an .npz archive, or if it holds a
            Python object, which save() never writes and which loading would
            have to unpickle
    """
    import zipfile

    target = archive_path(path)
    if not target.is_file():
        tried = f"{path} or {archive_path(path)}" if Path(path) != archive_path(path) else f"{path}"
        raise FileNotFoundError(f"No saved model found at {tried}.")

    # np.load reads anything that is not an array file as a pickle, so a
    # corrupt or wrong file would otherwise be reported as a pickled one.
    if not zipfile.is_zipfile(target):
        raise ValueError(
            f"{target} is not an .npz archive saved by distmeasures: every "
            "learned metric is saved as one."
        )
    try:
        with np.load(target, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}
    except ValueError as exc:
        if "allow_pickle" not in str(exc):
            raise
        raise ValueError(
            f"{target} stores a Python object, which loading would have to "
            "unpickle, so it was not written by save(): saved models hold "
            "only numbers and strings, and are never unpickled."
        ) from exc


def prefixed(arrays: Mapping[str, np.ndarray], prefix: str) -> dict[str, np.ndarray]:
    """Prefix every key, to nest one model's arrays inside another's archive."""
    return {f"{prefix}__{key}": value for key, value in arrays.items()}


def unprefixed(arrays: Mapping[str, np.ndarray], prefix: str) -> dict[str, np.ndarray]:
    """The arrays nested under a prefix, with the prefix removed."""
    marker = f"{prefix}__"
    return {key[len(marker):]: value for key, value in arrays.items()
            if key.startswith(marker)}
