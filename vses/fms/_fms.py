r"""Abstract base class for feature maps (FMs)."""
# Authors: Zilin Song.


import abc

import numpy as np

import vses.cvs as _cvs


__VSES_FM_TYPE__ = "__vses_fm_type__"
__VSES_FM_META__ = "__vses_fm_meta__"


class FeatureMap(abc.ABC):
  r"""Abstract base class for a feature map (FM) on :math:`\mathbb{T}^D`.

  A feature map is a fixed random basis :math:`\psi: \mathbb{T}^D \to \mathbb{R}^{\hat{N}}` defined
  by wave vectors :math:`\hat{\mathbf{n}}_j` and phase shifts :math:`\hat{b}_j`.
  """

  def __init__(self, coarseVariables: list[_cvs.CoarseVariable], numFeatures: int):
    r"""Initialize the feature map (FM).

    Parameters
    ----------
    coarseVariables : list[vses.cvs.CoarseVariable]
      The coarse variables that define the feature-map domain.
    numFeatures : int
      The number of features :math:`\hat{N}` (must be > 0).
    """
    assert isinstance(numFeatures, int), f"Illegal `numFeatures` type: {type(numFeatures)}."
    assert numFeatures > 0, f"Illegal non-positive: `numFeatures={int(numFeatures)}`."
    assert len(coarseVariables) > 0, f"Illegal empty: `coarseVariables`."
    self._numFeatures = int(numFeatures)
    self._coarseVariables = list(_ for _ in coarseVariables)

  @property
  def numFeatures(self) -> int:
    r"""The number of features :math:`\hat{N}`."""
    return self._numFeatures

  @property
  def numVariables(self) -> int:
    r"""The number of coarse variables :math:`D`."""
    return len(self._coarseVariables)

  def getCoarseVariables(self) -> list[_cvs.CoarseVariable]:
    r"""Return the coarse variables that define the feature-map domain.

    Returns
    -------
    list[vses.cvs.CoarseVariable]
      The coarse variables with length `numVariables`.
    """
    return list(self._coarseVariables)

  def computeValues(self, positions: np.ndarray, pbcVector: np.ndarray | None) -> np.ndarray:
    r"""Compute the original CV values from all coarse variables.

    Parameters
    ----------
    positions : np.ndarray
      Particle positions with shape `(N, 3)`, measured in nm.
    pbcVector : np.ndarray | None
      Orthorhombic periodic boundary condition vectors with shape `(3,)`, measured in nm. If `None`,
      the system is non-periodic.

    Returns
    -------
    np.ndarray
      The original CV values with shape `(numVariables,)`, measured in nm for lengths, radians for
      angles.
    """
    cvs = self.getCoarseVariables()
    return np.array([cv.getValue(positions=positions, pbcVector=pbcVector) for cv in cvs])

  def computeThetas(self, positions: np.ndarray, pbcVector: np.ndarray | None) -> np.ndarray:
    r"""Compute the original and the toroidal CV values from positions.

    Parameters
    ----------
    positions : np.ndarray
      Particle positions with shape `(N, 3)`, measured in nm.
    pbcVector : np.ndarray | None
      Orthorhombic periodic boundary condition vectors with shape `(3,)`, measured in nm. If `None`,
      the system is non-periodic.

    Returns
    -------
    np.ndarray
      The original and the toroidal CV values with shape `(numVariables, 2)`, column 0 the original
      and column 1 the toroidal values, measured in nm for lengths, radians for angles.
    """
    cvs = self.getCoarseVariables()
    return np.array([cv.getTheta(positions=positions, pbcVector=pbcVector) for cv in cvs])

  @abc.abstractmethod
  def getWaveVectors(self) -> np.ndarray:
    r"""Return the wave vectors :math:`\hat{\mathbf{n}}_j`.

    Returns
    -------
    np.ndarray
      The wave vectors with shape `(numFeatures, numVariables)`.
    """
    raise NotImplementedError("To be implemented by subclasses.")

  @abc.abstractmethod
  def getWavePhases(self) -> np.ndarray:
    r"""Return the phase shifts :math:`\hat{b}_j`.

    Returns
    -------
    np.ndarray
      The phase shifts with shape `(numFeatures,)`.
    """
    raise NotImplementedError("To be implemented by subclasses.")

  @abc.abstractmethod
  def mapBatchImpl(self, thetasBatch: np.ndarray) -> np.ndarray:
    r"""Evaluate the feature map at the batched toroidal CV values with the toroidal bound ignored.

    Parameters
    ----------
    thetasBatch : np.ndarray
      The batched toroidal CV values with shape `(B, numVariables)`, in :math:`[-\pi, +\pi]`.

    Returns
    -------
    np.ndarray
      The batched feature vector :math:`\psi(\theta)` with shape `(B, numFeatures)`.
    """
    raise NotImplementedError("To be implemented by subclasses.")

  def mapBatch(self, thetasBatch: np.ndarray) -> np.ndarray:
    r"""Evaluate the feature map at the batched toroidal CV values.

    Return a zero array if any `thetasBatch` value is outside :math:`[-\pi, +\pi]`.

    Parameters
    ----------
    thetasBatch : np.ndarray
      The batched toroidal CV values with shape `(B, numVariables)`, in :math:`[-\pi, +\pi]`.

    Returns
    -------
    np.ndarray
      The batched feature vector :math:`\psi(\theta)` with shape `(B, numFeatures)`.
    """
    assert len(thetasBatch.shape) == 2, f"Illegal thetasBatch dims: {len(thetasBatch.shape)}."
    if np.any(np.abs(thetasBatch) > np.pi):
      return np.zeros((thetasBatch.shape[0], self.numFeatures))
    return self.mapBatchImpl(thetasBatch=thetasBatch)

  def map(self, thetas: np.ndarray) -> np.ndarray:
    r"""Evaluate the feature map at the single toroidal CV values.

    Return a zero array if any `thetas` value is outside :math:`[-\pi, +\pi]`.

    Parameters
    ----------
    thetas : np.ndarray
      The single toroidal CV values with shape `(numVariables,)`, in :math:`[-\pi, +\pi]`.

    Returns
    -------
    np.ndarray
      The single feature vector :math:`\psi(\theta)` with shape `(numFeatures,)`.
    """
    return self.mapBatch(thetasBatch=thetas[np.newaxis, :]).flatten()

  @abc.abstractmethod
  def toDict(self) -> dict[str, object]:
    r"""Serialize the feature map to a plain dict."""
    raise NotImplementedError("To be implemented by subclasses.")

  @classmethod
  @abc.abstractmethod
  def fromDict(cls, data: dict[str, object]) -> "FeatureMap":
    r"""Deserialize a feature map from a plain dict."""
    raise NotImplementedError("To be implemented by subclasses.")
