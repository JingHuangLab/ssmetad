r"""Coarse variables (CVs)."""
# Authors: Zilin Song.


from vses.cvs._cvs      import CoarseVariable, __VSES_CV_TYPE__, __VSES_CV_META__
from vses.cvs._distance import Distance
from vses.cvs._dihedral import Dihedral


def fromDict(data: dict[str, object]) -> CoarseVariable:
  r"""Deserialize a coarse variable from a plain dict.

  Parameters
  ----------
  data : dict
    The serialized dict.

  Returns
  -------
  coarseVariable : CoarseVariable
    The deserialized coarse variable.

  Raises
  ------
  ValueError
    If `data` is corrupted.
  TypeError
    If the coarse variable type is unknown.
  """
  if not (__VSES_CV_TYPE__ in data.keys() and __VSES_CV_META__ in data.keys()):
    raise ValueError(f"Corrupted `data` as CoarseVariable(): `{data.keys()}`.")
  cvtype = data[__VSES_CV_TYPE__]
  if cvtype == "Distance": return Distance.fromDict(data=data)
  if cvtype == "Dihedral": return Dihedral.fromDict(data=data)
  raise TypeError(f"Unknown coarse variable type: `{cvtype}`.")


__all__ = ["CoarseVariable", "Distance", "Dihedral", "fromDict"]
