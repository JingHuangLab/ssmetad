r"""Disk I/O helpers: `.npz` files."""
# Authors: Zilin Song.


import json
import pathlib

import numpy as np


__VSES_NUMPY_ARR__ = "__vses_numpy_arr__"
__VSES_META_JSON__ = "__vses_meta_json__"
__VSES_CONTAINER_TYPE__ = "__vses_container_type__" # container flags: `list` / `tuple` / `set`
__VSES_CONTAINER_META__ = "__vses_container_meta__" # container metadata: encoded items


def isPrimitive(obj: object) -> bool:
  r"""Get if `obj` is a Python primitive: `bool` / `int` / `float` / `str` / `None`."""
  return isinstance(obj, (bool, int, float, str)) or obj is None


def _encode(obj: object, arrays: dict[str, np.ndarray]) -> object:
  r"""Recursively walk a nested object (dicts, lists, tuples, sets) and extracts all `np.ndarray` to
  the `arrays` mapping. Each array is replaced by a placeholder dict `{__vses_numpy_arr__: key}` so
  that the remaining structure can be safely JSON-serialized.

  Supported types and their treatment:

  * `np.ndarray`                            → stored in `arrays`; placeholder returned
  * `dict` (with `str` keys)                → recursively processed; keys preserved
  * `list`, `tuple`, `set`                  → recursively processed
  * `str`, `int`, `float`, `bool`, `None`   → passed through as-is
  * `np.integer`, `np.floating`, `np.bool`  → converted to plain Python scalars

  Any other type raises `TypeError`.

  Parameters
  ----------
  obj : object
    The (possibly nested) object to traverse.
  arrays : dict[str, np.ndarray]
    Mutable mapping that receives extracted arrays. Keys are generated as `arr_0`, `arr_1`, … in the
    order of first encounter.

  Returns
  -------
  object
    A JSON-safe copy of `obj` with all arrays replaced by placeholders.
  """
  # Primitives.
  if isPrimitive(obj=obj):
    return obj
  if isinstance(obj, np.integer):
    return int(obj)
  if isinstance(obj, np.floating):
    return float(obj)
  if isinstance(obj, np.bool):
    return bool(obj)
  # NumPy arrays.
  if isinstance(obj, np.ndarray):
    key = f"arr_{len(arrays)}"
    arrays[key] = obj
    return {__VSES_NUMPY_ARR__: key}
  # Iterables.
  if isinstance(obj, (list, tuple, set)) and type(obj).__name__ in ('list', 'tuple', 'set'):
    return {__VSES_CONTAINER_TYPE__: type(obj).__name__,
            __VSES_CONTAINER_META__: list(_encode(obj=o, arrays=arrays) for o in obj), }
  # Dicts.
  if isinstance(obj, dict):
    for k in obj.keys():
      if not isinstance(k, str):
        raise TypeError(f"Unsupported dict key type for npz serialization: {type(k)}.")
    return {k: _encode(obj=v, arrays=arrays) for k, v in obj.items()}
  raise TypeError(f"Unsupported object type for npz serialization: {type(obj)}.")


def _decode(obj: object, arrays: dict[str, np.ndarray]) -> object:
  r"""Reverse the transformation performed by `_encode`. Recursively walk a nested object (dicts,
  lists, tuples, sets) and substitutes all `{__vses_numpy_arr__: key}` placeholder into the NumPy
  arrays retrieved from `arrays`.

  Supported types and their treatment:

  * `str`, `int`, `float`, `bool`, `None`       → passed through as-is;
  * `list`, `tuple`, `set`                      → rebuild from meta data;
  * `dict` with single key `__vses_numpy_arr__` → looked up in `arrays`;
  * `dict` (general)                            → recursively processed.

  Parameters
  ----------
  obj : bool | int | float | str | None | dict
    The (possibly nested) object containing placeholders to resolve.
  arrays : dict[str, np.ndarray]
    Mapping from placeholder keys to the actual NumPy arrays.

  Returns
  -------
  object
    A copy of `obj` with all placeholders replaced by their NumPy arrays.
  """
  # Primitives.
  if isPrimitive(obj):
    return obj
  # NumPy arrays.
  if obj.get(__VSES_NUMPY_ARR__):
    return arrays[obj[__VSES_NUMPY_ARR__]]
  # Iterables.
  if obj.get(__VSES_CONTAINER_TYPE__):
    cls_container = {"list": list, "tuple": tuple, "set": set}[obj[__VSES_CONTAINER_TYPE__]]
    return cls_container(_decode(obj=o, arrays=arrays) for o in obj[__VSES_CONTAINER_META__])
  # Dicts.
  return {k: _decode(obj=v, arrays=arrays) for (k, v) in obj.items()}


def save(path: str, obj: object) -> None:
  r"""Serialize an object to a compressed `.npz` file.

  The object must implement `toDict()`. Arrays are stored as separate NPZ entries; everything else
  is JSON-serialized into a single `__vses_meta_json__` entry.

  Parameters
  ----------
  path : str
    The output file path.
  obj : object
    The object to serialize. Must have a callable `toDict()` method.
  """
  # directory ops.
  path: pathlib.Path = pathlib.Path(path)
  if not path.suffix:
    path = path.with_suffix(".npz")
  path.parent.mkdir(parents=True, exist_ok=True)
  # check obj.
  if not hasattr(obj, "toDict") or not callable(obj.toDict):
    raise TypeError(f"Object `{type(obj)}` has no callable `toDict()` method implementation.")
  # serialization.
  arrays: dict[str, np.ndarray] = dict()
  data = _encode(obj=obj.toDict(), arrays=arrays)
  pack = {__VSES_META_JSON__: np.array(json.dumps(data), dtype=str), **arrays}
  np.savez_compressed(path, **pack)


def load(path: str) -> dict:
  r"""Deserialize a dict from an `.npz` file.

  Returns the raw dict with all NumPy arrays restored. The caller is responsible for converting the
  dict back to the corresponding instance via `fromDict()`.

  Parameters
  ----------
  path : str
    The input file path.

  Returns
  -------
  dict
    The restored dict.
  """
  # directory.
  path: pathlib.Path = pathlib.Path(path)
  if not path.exists():
    raise FileNotFoundError(f"File not found: `{path}`.")
  # deserialization.
  with np.load(path, allow_pickle=False) as npz:
    if __VSES_META_JSON__ not in npz.files:
      raise ValueError(f"Invalid `.npz` file: missing `{__VSES_META_JSON__}` in `{npz.files}`.")
    data = json.loads(str(npz[__VSES_META_JSON__].item()))
    arrays = {k: npz[k] for k in npz.files if k != __VSES_META_JSON__}
  return _decode(obj=data, arrays=arrays)
