r"""Disk I/O helpers: `.h5` files."""
# Authors: Zilin Song.


import time
import pathlib

import h5py
import numpy as np


def save(path: str, key: str, array: np.ndarray) -> None:
  r"""Serialize a NumPy array to a compressed `.h5` file. Overwrites the file if it exists.

  Parameters
  ----------
  path : str
    The output file path.
  key : str
    The dataset name.
  array : np.ndarray
    The NumPy array to serialize.
  """
  # directory.
  path: pathlib.Path = pathlib.Path(path)
  if not path.suffix:
    path = path.with_suffix(".h5")
  path.parent.mkdir(parents=True, exist_ok=True)
  # check data.
  if not isinstance(array, np.ndarray):
    raise TypeError("`array` must be NumPy array.")
  # serialization.
  with h5py.File(name=path, mode='w') as h5:
    h5.create_dataset(name=key, data=array, compression="gzip", shuffle=True)
    h5.flush()


def load(path: str, key: str, row: int | None = None) -> np.ndarray:
  r"""Load a full dataset named `key` or a single row of it if `row` is given.

  Parameters
  ----------
  path : str
    The input file path.
  key : str
    The dataset name.
  row : int | None
    The row index to load. `None` loads the full dataset.

  Returns
  -------
  array : np.ndarray
    The loaded dataset or row.
  """
  # directory.
  path = pathlib.Path(path)
  if not path.exists():
    raise FileNotFoundError(f"File not found: `{path}`.")
  # deserialization.
  with h5py.File(path, 'r') as h5:
    if key not in h5:
      raise KeyError(f"Dataset `{key}` not found in `{path}`.")
    array = h5[key][()].copy() if row is None else h5[key][row].copy()
  return array


class H5ArrayLogger:
  r"""Stateful HDF5 writer for NumPy arrays."""

  def __init__(self, path: str):
    r"""Create a stateful HDF5 writer.

    Parameters
    ----------
    path : str
      The output file path. If it already exists, the new log is redirected to a time-tagged sibling
      file and the existing file is left untouched.
    """
    path: pathlib.Path = pathlib.Path(path)
    if not path.suffix:
      path = path.with_suffix(".h5")
    if path.exists(): # prevents accidental override.
      path = path.with_name(f"{path.stem}.{time.time_ns()}{path.suffix}")
    path.parent.mkdir(parents=True, exist_ok=True)
    self._h5 = h5py.File(name=path, mode='w')

  def append(self, key: str, arr: int | float | np.ndarray) -> None:
    r"""Append `arr` as a new row in the resizable dataset named `key`.

    Parameters
    ----------
    key : str
      The dataset name.
    arr : int | float | np.ndarray
      The row to append. Scalars are coerced to NumPy arrays.
    """
    if not isinstance(arr, np.ndarray):
      arr = np.array(arr)
    # create.
    if key not in self._h5:
      self._h5.create_dataset(name=key,
                              shape=(0, *arr.shape),
                              dtype=arr.dtype,
                              chunks=(1, *arr.shape),
                              maxshape=(None, *arr.shape),
                              compression="gzip",
                              shuffle=True, )
    # append.
    dsArray = self._h5[key]
    row = dsArray.shape[0]
    dsArray.resize((row+1, *arr.shape))
    dsArray[row] = arr
    # output.
    self._h5.flush()

  def close(self) -> None:
    r"""Clean up the HDF5 file stream."""
    self._h5.close()

  def __enter__(self) -> "H5ArrayLogger":
    return self

  def __exit__(self, exc_type, exc_val, exc_tb) -> None:
    self.close()