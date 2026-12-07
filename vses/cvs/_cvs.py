r"""Abstract base class for coarse variables (CVs)."""
# Authors: Zilin Song.


import abc

import numpy as np


__VSES_CV_TYPE__ = "__vses_cv_type__"
__VSES_CV_META__ = "__vses_cv_meta__"


class CoarseVariable(abc.ABC):
  r"""Abstract base class for a coarse variable (CV).

  A coarse variable maps an atomic configuration to a scalar value via the minimum image convention.
  Periodic variables (e.g. dihedrals) are defined on :math:`[-\pi, +\pi]`; Non-periodic variables
  (e.g. distances) are linearly toroidalized to the same interval via the rescaling-offset.
  """

  def __init__(self, atomGroups: dict[str, list[int]], minValue: float, maxValue: float):
    r"""Initialize a coarse variable (CV).

    Parameters
    ----------
    atomGroups : dict[str, list[int]]
      The groups of atom indices that define the CV.
    minValue : float
      The lower bound of the original CV value, measured in nm for lengths, radians for angles.
    maxValue : float
      The upper bound of the original CV value, measured in nm for lengths, radians for angles. Must
      be greater than `minValue`.
    """
    assert isinstance(atomGroups, dict), f"Illegal `atomGroups` type: {type(atomGroups)}."
    assert isinstance(minValue, float), f"Illegal `minValue` type: {type(minValue)}."
    assert isinstance(maxValue, float), f"Illegal `maxValue` type: {type(maxValue)}."
    assert float(minValue) < float(maxValue), f"Illegal `minValue >= maxValue`."
    self._atomGroups = {k: list(v) for k, v in atomGroups.items()}
    self._minValue = float(minValue)
    self._maxValue = float(maxValue)
    self._thetaScale = float(2. * np.pi / (self._maxValue - self._minValue))
    self._thetaShift = float(-.5 * (self._minValue + self._maxValue))

  @property
  def minValue(self) -> float:
    r"""The lower bound of the original CV value."""
    return self._minValue

  @property
  def maxValue(self) -> float:
    r"""The upper bound of the original CV value."""
    return self._maxValue

  @property
  def thetaScale(self) -> float:
    r"""The toroidal scaling factor, `2 * π / (maxValue - minValue)`."""
    return self._thetaScale

  @property
  def thetaShift(self) -> float:
    r"""The toroidal shifting factor, `- (minValue + maxValue) / 2`."""
    return self._thetaShift

  @property
  def atomGroups(self) -> dict[str, list[int]]:
    r"""The groups of atom indices."""
    return {k: list(v) for k, v in self._atomGroups.items()}

  def getAtomGroup(self, key: str) -> list[int]:
    r"""Return the group of atom indices named by `key`.

    Parameters
    ----------
    key : str
      The group name, e.g. `"ij"` for distances, `"ijkl"` for dihedrals.

    Returns
    -------
    atomIndices : list[int]
      The group of atom indices.
    """
    return list(self._atomGroups[key])

  @abc.abstractmethod
  def getValue(self, positions: np.ndarray, pbcVector: np.ndarray | None) -> float:
    r"""Compute the original CV value from positions.

    Parameters
    ----------
    positions : np.ndarray
      Particle positions with shape `(N, 3)`, measured in nm.
    pbcVector : np.ndarray | None
      Orthorhombic periodic boundary condition vectors with shape `(3,)`, measured in nm. If `None`,
      the system is non-periodic.

    Returns
    -------
    value : float
      The original CV value.
    """
    raise NotImplementedError("To be implemented by subclasses.")

  def getTheta(self, positions: np.ndarray, pbcVector: np.ndarray | None) -> tuple[float, float]:
    r"""Compute the original and the toroidal CV value from positions.

    Parameters
    ----------
    positions : np.ndarray
      Particle positions with shape `(N, 3)`, measured in nm.
    pbcVector : np.ndarray | None
      Orthorhombic periodic boundary condition vectors with shape `(3,)`, measured in nm. If `None`,
      the system is non-periodic.

    Returns
    -------
    value : float
      The original CV value.
    theta : float
      The toroidal CV value, `theta = scale * (value + shift)`.
    """
    value = self.getValue(positions=positions, pbcVector=pbcVector)
    return value, self.thetaScale * (value + self.thetaShift) # could be out of [-π, +π].

  @abc.abstractmethod
  def toDict(self) -> dict[str, object]:
    r"""Serialize the CV to a plain dict."""
    raise NotImplementedError("To be implemented by subclasses.")

  @classmethod
  @abc.abstractmethod
  def fromDict(cls, data: dict[str, object]) -> "CoarseVariable":
    r"""Deserialize the CV from a plain dict."""
    raise NotImplementedError("To be implemented by subclasses.")
