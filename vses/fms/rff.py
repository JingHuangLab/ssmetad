r"""Random Fourier Feature (RFF) map."""
# Authors: Zilin Song.


import numpy         as np
import scipy.special as sp

import vses.utils as _utils
import vses.cvs   as _cvs
import vses.fms   as _fms


__all__ = ["SPMF", "RFF"]


def SPMF(concentration: float, bandwidth: int | None = None) -> tuple[np.ndarray, np.ndarray]:
  r"""Compute the truncated spectral probability mass function (SPMF) for periodic variables.

  The univariate SPMF is :math:`p(n)=I_n(\kappa)e^{-\kappa}` for :math:`n\in\mathbb{Z}`. By default,
  the support is truncated and renormalized on :math:`\{-N_{\max},\dots,N_{\max}\}` where
  :math:`I_{N_{\max}}(\kappa) \times 4 > 10^{-16}`.

  Parameters
  ----------
  concentration : float
    The kernel concentration :math:`\kappa` (must be > 0).
  bandwidth : int | None
    The truncation limit :math:`N_{\max}`. If `None`, determine from the Bessel threshold.

  Returns
  -------
  probs : np.ndarray
    The SPMF probabilities with shape `(2*bandwidth+1,)`.
  bands : np.ndarray
    The truncated support :math:`\{-N_{\max},\dots,N_{\max}\}`.
  """
  concentration = float(concentration)
  assert concentration > 0., f"Illegal non-positive: `concentration={concentration}`."
  if bandwidth is None:
    bandwidth = int(np.sum((sp.iv(np.arange(1000), concentration) * 4.) > 1e-16))
  assert isinstance(bandwidth, int), f"Illegal `bandwidth` type: {type(bandwidth)}."
  assert bandwidth >= 0, f"Illegal negative: `bandwidth={bandwidth}`."
  bands = np.arange(-bandwidth, bandwidth+1)
  probs: np.ndarray = sp.iv(bands, concentration) * np.exp(-concentration)
  probs /= probs.sum()
  return probs, bands


class RFF(_fms.FeatureMap):
  r"""Random Fourier Feature (RFF) map.

  The feature map is

  .. math::

    \hat{\psi}_j(\Theta) = \sqrt{\frac{2}{\hat{N}}}\cos(\hat{\mathbf{n}}_j\cdot\Theta + \hat{b}_j),

  where the wave vectors :math:`\hat{\mathbf{n}}_j` are drawn i.i.d. from the SPMF and the phase
  shifts :math:`\hat{b}_j \sim \mathcal{U}(-\pi, \pi)`.
  """

  def __init_subclass__(cls, **kwargs): raise TypeError(f"`{cls.__name__}` cannot be subclassed.")

  def __init__(self,
               coarseVariables: list[_cvs.CoarseVariable],
               numFeatures: int,
               concentration: float,
               waveVectors: np.ndarray,
               wavePhases:  np.ndarray, ):
    r"""Initialize the Random Fourier Feature (RFF) map from explicit wave vectors and phases.

    Parameters
    ----------
    coarseVariables : list[vses.cvs.CoarseVariable]
      The coarse variables that define the RFF map domain.
    numFeatures : int
      The number of features :math:`\hat{N}`.
    concentration : float
      The kernel concentration :math:`\kappa`.
    waveVectors : np.ndarray
      The wave vectors with shape `(numFeatures, numVariables)`.
    wavePhases : np.ndarray
      The phase shifts with shape `(numFeatures,)`.
    """
    super().__init__(coarseVariables=coarseVariables, numFeatures=numFeatures)
    assert isinstance(concentration, float), f"Illegal `concentration` type: {type(concentration)}."
    assert isinstance(waveVectors, np.ndarray), f"Illegal `waveVectors` type: {type(waveVectors)}."
    assert isinstance(wavePhases, np.ndarray), f"Illegal `wavePhases` type: {type(wavePhases)}."
    assert concentration > 0., f"Illegal non-positive: `concentration={concentration}`."
    assert waveVectors.shape == (self.numFeatures, self.numVariables)
    assert wavePhases.shape == (self.numFeatures,)
    self._concentration = float(concentration)
    self._prefactor = float(np.sqrt(2. / self.numFeatures))
    self._waveVectors = np.copy(waveVectors)
    self._wavePhases = np.copy(wavePhases)

  @property
  def concentration(self) -> float:
    r"""The kernel concentration :math:`\kappa`."""
    return self._concentration

  @property
  def prefactor(self) -> float:
    r"""The RFF map prefactor :math:`\sqrt{2/\hat{N}}`."""
    return self._prefactor

  def getWaveVectors(self) -> np.ndarray:
    r"""Return the wave vectors :math:`\hat{\mathbf{n}}_j`.

    Returns
    -------
    np.ndarray
      The wave vectors with shape `(numFeatures, numVariables)`.
    """
    return _utils.readonly(self._waveVectors)

  def getWavePhases(self) -> np.ndarray:
    r"""Return the phase shifts :math:`\hat{b}_j`.

    Returns
    -------
    np.ndarray
      The phase shifts with shape `(numFeatures,)`.
    """
    return _utils.readonly(self._wavePhases)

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
    waveVectors = self.getWaveVectors().T                          # (numVariables, numFeatures)
    wavePhases = self.getWavePhases()[np.newaxis, :]                          # (1, numFeatures)
    return self.prefactor * np.cos(thetasBatch @ waveVectors + wavePhases)    # (B, numFeatures)

  def toDict(self) -> dict[str, object]:
    r"""Serialize the RFF to a plain dict."""
    cvs = self.getCoarseVariables()
    return {_fms.__VSES_FM_TYPE__: "RFF",
            _fms.__VSES_FM_META__: {"coarseVariables": [cv.toDict() for cv in cvs],
                                    "numFeatures":     int(self.numFeatures),
                                    "concentration": float(self.concentration),
                                    "waveVectors":   self.getWaveVectors(),
                                    "wavePhases":    self.getWavePhases(), }, }

  @classmethod
  def fromDict(cls, data: dict[str, object]) -> "RFF":
    r"""Deserialize an RFF from a plain dict."""
    if data[_fms.__VSES_FM_TYPE__] == "RFF":
      meta = data[_fms.__VSES_FM_META__]
      return cls(coarseVariables=[_cvs.fromDict(cvmeta) for cvmeta in meta["coarseVariables"]],
                 numFeatures=int(meta["numFeatures"]),
                 concentration=float(meta["concentration"]),
                 waveVectors=np.array(meta["waveVectors"]),
                 wavePhases=np.array(meta["wavePhases"]), )
    raise ValueError(f"Illegal `data` parsed as RFF: `{data.keys()}`.")

  @classmethod
  def fromRandom(cls,
                 coarseVariables: list[_cvs.CoarseVariable],
                 numFeatures: int,
                 concentration: float,
                 bandwidth: int | None = None,
                 seed: int | None = None,
                 ) -> "RFF":
    r"""Sample a new RFF from the spectral probability mass function.

    Parameters
    ----------
    coarseVariables : list[vses.cvs.CoarseVariable]
      The coarse variables that define the RFF map domain.
    numFeatures : int
      The number of random Fourier features :math:`\hat{N}`.
    concentration : float
      The kernel concentration :math:`\kappa`.
    bandwidth : int | None, optional
      Explicit truncation limit for the SPMF.
    seed : int | None, optional
      Random seed for reproducible feature sampling.

    Returns
    -------
    rff : RFF
      Randomly initialized RFF map.
    """
    rng = np.random.default_rng(seed=seed)
    probs, bands = SPMF(concentration=float(concentration), bandwidth=bandwidth)
    waveVectors = rng.choice(a=bands, size=(numFeatures, len(coarseVariables)), p=probs)
    wavePhases  = rng.uniform(low=-np.pi, high=np.pi, size=(numFeatures,))
    rff = cls(coarseVariables=coarseVariables,
              numFeatures=numFeatures,
              concentration=concentration,
              waveVectors=waveVectors,
              wavePhases=wavePhases, )
    return rff
