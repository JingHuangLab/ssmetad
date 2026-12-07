r"""Internal utilities shared across the package."""
# Authors: Zilin Song.


import numpy as np


def readonly(arr: np.ndarray) -> np.ndarray:
  r"""Return a read-only view of a NumPy array.

  This is a zero-copy way to prevent accidental mutation of internal
  state when exposing arrays through public getters.

  Parameters
  ----------
  arr : np.ndarray
    The array to wrap.

  Returns
  -------
  view : np.ndarray
    A view of *arr* with `writeable` set to `False`.
  """
  a = arr.view()
  a.flags.writeable = False
  return a
