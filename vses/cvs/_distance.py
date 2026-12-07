r"""Distance CV."""
# Authors: Zilin Song.


import numpy as np

import vses.cvs as _cvs


class Distance(_cvs.CoarseVariable):
  r"""Distance CV."""

  def __init_subclass__(cls, **kwargs): raise TypeError(f"`{cls.__name__}` cannot be subclassed.")

  def __init__(self, atom1: int, atom2: int, minValue: float, maxValue: float):
    r"""Create a non-periodic distance CV.

    Parameters
    ----------
    atom1, atom2 : int
      The atomic indices for the two atoms defining the distance.
    minValue : float
      The lower bound of the original CV value, measured in nm.
    maxValue : float
      The upper bound of the original CV value, measured in nm. Must be greater than `minValue`.
    """
    assert len({int(atom1), int(atom2)}) == 2, f"Illegal duplicate indices."
    atomGroups = {"ij": [int(atom1), int(atom2)]}
    super().__init__(atomGroups=atomGroups, minValue=minValue, maxValue=maxValue)

  def getValue(self, positions: np.ndarray, pbcVector: np.ndarray | None) -> float:
    r"""Compute the original distance value from positions.

    Parameters
    ----------
    positions : np.ndarray
      Particle positions with shape `(N, 3)`, measured in nm.
    pbcVector : np.ndarray | None
      Orthorhombic periodic boundary condition vectors with shape `(3,)`, measured in nm. If `None`,
      the system is non-periodic.

    Returns
    -------
    float
      The original distance value, measured in nm.
    """
    atomIndices = self.getAtomGroup(key="ij")
    diff = positions[atomIndices[1]] - positions[atomIndices[0]]  # (3,)
    if pbcVector is not None:
      diff -= pbcVector * np.round(diff / pbcVector)
    return float(np.linalg.norm(diff))

  def toDict(self) -> dict[str, object]:
    r"""Serialize the distance CV to a plain dict."""
    inds = self.getAtomGroup(key="ij")
    return {_cvs.__VSES_CV_TYPE__: "Distance",
            _cvs.__VSES_CV_META__: {"atom1": int(inds[0]),
                                    "atom2": int(inds[1]),
                                    "minValue": float(self.minValue),
                                    "maxValue": float(self.maxValue), }}

  @classmethod
  def fromDict(cls, data: dict[str, object]) -> "Distance":
    r"""Deserialize a distance CV from a plain dict."""
    if data[_cvs.__VSES_CV_TYPE__] == "Distance":
      meta = data[_cvs.__VSES_CV_META__]
      return cls(atom1=meta["atom1"],
                 atom2=meta["atom2"],
                 minValue=meta["minValue"],
                 maxValue=meta["maxValue"], )
    raise ValueError(f"Illegal `data` parsed as Distance: `{data.keys()}`.")
