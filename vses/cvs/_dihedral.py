r"""Dihedral CV."""
# Authors: Zilin Song.


import numpy as np

import vses.cvs as _cvs


class Dihedral(_cvs.CoarseVariable):
  r"""Dihedral CV."""

  def __init_subclass__(cls, **kwargs): raise TypeError(f"`{cls.__name__}` cannot be subclassed.")

  def __init__(self, atom1: int, atom2: int, atom3: int, atom4: int):
    r"""Create a periodic dihedral CV.

    Parameters
    ----------
    atom1, atom2, atom3, atom4 : int
      The atomic indices for the four atoms defining the dihedral.
    """
    assert len({int(atom1), int(atom2), int(atom3), int(atom4)}) == 4, f"Illegal duplicate indices."
    atomGroups = {"ijkl": [int(atom1), int(atom2), int(atom3), int(atom4)]}
    super().__init__(atomGroups=atomGroups, minValue=-np.pi, maxValue=np.pi)

  def getValue(self, positions: np.ndarray, pbcVector: np.ndarray | None) -> float:
    r"""Compute the original dihedral value from positions.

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
      The original dihedral value, measured in radians.
    """
    indices = self.getAtomGroup(key="ijkl")
    p0 = positions[indices[0]]  # (3,)
    p1 = positions[indices[1]]
    p2 = positions[indices[2]]
    p3 = positions[indices[3]]
    va = p1 - p0
    vb = p2 - p1
    vc = p3 - p2
    if pbcVector is not None:
      va -= pbcVector * np.round(va / pbcVector)
      vb -= pbcVector * np.round(vb / pbcVector)
      vc -= pbcVector * np.round(vc / pbcVector)
    n1 = np.cross(-va, vb)
    n2 = np.cross(-vb, vc)
    x = np.dot(n1, n2)
    y = np.dot(np.cross(n1, n2), vb) / np.linalg.norm(vb)
    return float(np.arctan2(y, x))

  def toDict(self) -> dict[str, object]:
    r"""Serialize the dihedral CV to a plain dict."""
    indices = self.getAtomGroup(key="ijkl")
    return {_cvs.__VSES_CV_TYPE__: "Dihedral",
            _cvs.__VSES_CV_META__: {"atom1": int(indices[0]),
                                    "atom2": int(indices[1]),
                                    "atom3": int(indices[2]),
                                    "atom4": int(indices[3]), }, }

  @classmethod
  def fromDict(cls, data: dict[str, object]) -> "Dihedral":
    r"""Deserialize a dihedral CV from a plain dict."""
    if data[_cvs.__VSES_CV_TYPE__] == "Dihedral":
      meta = data[_cvs.__VSES_CV_META__]
      return cls(atom1=meta["atom1"], atom2=meta["atom2"], atom3=meta["atom3"], atom4=meta["atom4"])
    raise ValueError(f"Illegal `data` parsed as Dihedral: `{data.keys()}`.")
