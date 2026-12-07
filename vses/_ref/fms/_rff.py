r"""RFF summation of isotropic von Mises kernels on :math:`\mathbb{T}^D`."""
# Authors: Zilin Song.


import jax
import jax.numpy     as jnp
import numpy         as np
import scipy.special as sp

from vses._ref.fms._fms import VMSum


class RFFSum(VMSum):
  r"""Random Fourier Feature (RFF) summation of isotropic von Mises kernels on :math:`\mathbb{T}^D`.

  The bias potential is approximated by the real-valued cosine feature map

  .. math::

    V(\Theta) = \sum_{j=1}^{\hat{N}} \hat{\omega}_j\,\hat{\psi}_j(\Theta),

  where

  .. math::

    \hat{\psi}_j(\Theta) = \sqrt{\frac{2}{\hat{N}}} \cos(\hat{\mathbf{n}}_j\cdot\Theta + \hat{b}_j),

  the wave vectors :math:`\hat{\mathbf{n}}_j` are drawn i.i.d. from the spectral probability mass
  function (SPMF) :math:`p(\mathbf{n}) = \mathcal{I}_{\mathbf{n}}(\kappa) e^{-\kappa}`, the phase
  shifts :math:`\hat{b}_j \sim \mathcal{U}(-\pi, \pi)`, and the accumulator is

  .. math::

    \hat{\omega}_j = \sum_{m=1}^{M} w_m \hat{\psi}_j(\Theta'_m).

  Queries scale as :math:`\mathcal{O}(\hat{N}D)` and are independent of the number of the deposited
  hills :math:`M`.
  """

  def __init__(self, kappa: float, n_dim: int, n_feat: int, seed: int | None = None):
    r"""Initialize the RFF approximated sum bias potential.

    Parameters
    ----------
    kappa : float
      The kernel concentration (must be > 0).
    n_dim : int
      The number of coarse variables (dimensionality of the torus).
    n_feat : int
      The number of random Fourier features :math:`\hat{N}` (must be > 0).
    seed : int | None, optional
      The random seed for reproducible feature sampling.
    """
    assert float(kappa) > 0., f"The kernel concentration must be positive."
    assert int(n_dim) > 0, f"The number of coarse variables must be positive."
    assert int(n_feat) > 0, f"The number of random Fourier features must be positive."
    self.kappa = float(kappa)
    self.n_dim = int(n_dim)
    self.n_feat = int(n_feat)
    # SPMF and PRNG, Nmax is the number of n in [0, 999] with 4 * I_n(kappa) > 1e-16.
    _Nmax = int(np.sum((sp.iv(np.arange(1000), self.kappa) * 4.) > 1e-16))
    _Nval = np.arange(-_Nmax, _Nmax+1)
    self._spmf = sp.iv(_Nval, self.kappa) * np.exp(-self.kappa)
    self._spmf /= jnp.sum(self._spmf)
    self._prng = np.random.default_rng(seed=seed)
    # constant prefactor.
    self._c = np.sqrt(2. / self.n_feat)
    # draw cosine feature map.
    self._wave_vectors = self._prng.choice(a=_Nval, size=(self.n_feat, self.n_dim), p=self._spmf)
    self._wave_phases  = self._prng.uniform(low=-np.pi, high=np.pi, size=(self.n_feat,))
    # accumulators.
    self.accum_coeffs  = jnp.zeros_like(self._wave_phases)  # (n_feat,)
    self.total_weights = 0.                                 # sum hill height.

  @property
  def spmf(self) -> np.ndarray:
    r"""The spectral probability mass function (SPMF) with shape `(2*Nmax+1,)`."""
    return self._spmf

  @property
  def wave_vectors(self) -> np.ndarray:
    r"""The sampled wave vectors :math:`\hat{\mathbf{n}}_j` with shape `(n_feat, D)`."""
    return self._wave_vectors

  @property
  def wave_phases(self) -> np.ndarray:
    r"""The sampled phase shifts :math:`\hat{b}_j` with shape `(n_feat,)`."""
    return self._wave_phases

  @property
  def error_bound_rf(self) -> float:
    r"""The stochastic random-feature root-mean-square-error bound.

    The RMSE bound :math:`w_{\mathrm{tot}} / \sqrt{\hat{N}}`, where :math:`w_{\mathrm{tot}}` is the
    total deposited weight.
    """
    return float(self.total_weights / jnp.sqrt(self.n_feat))

  def deposit(self, centers: jax.Array, weights: jax.Array) -> None:
    r"""Deposit von Mises hills into the bias potential.

    Parameters
    ----------
    centers : jax.Array
      The JAX array of von Mises hill centers with shape `(M, D)`.
    weights : jax.Array
      The JAX array of von Mises hill weights with shape `(M,)`.
    """
    assert len(centers.shape) == 2, f"Illegal `centers.shape={centers.shape}`."
    assert len(weights.shape) == 1, f"Illegal `weights.shape={weights.shape}`."
    assert centers.shape == (weights.shape[0], self.n_dim), f"Illegal `centers` `weights` mismatch."
    # sum_m w_m * cos(n_j . Theta'_m + b_j)
    phases = centers @ self.wave_vectors.T + self.wave_phases[None, :]                 # (M, n_feat)
    self.accum_coeffs += jnp.sum(weights[:, None] * self._c * jnp.cos(phases), axis=0) # (n_feat,)
    self.total_weights += jnp.sum(weights)

  def query(self, variables: jax.Array) -> jax.Array:
    r"""Evaluate the bias potential energy at query variables.

    Parameters
    ----------
    variables : jax.Array
      The JAX array of query variable values with shape `(P, D)`.

    Returns
    -------
    energies : jax.Array
      The JAX array of energies at the query variables with shape `(P,)`.
    """
    assert len(variables.shape) == 2, f"Illegal `variables.shape={variables.shape}`."
    assert variables.shape[1] == self.n_dim, f"Illegal `variables.shape={variables.shape}`."
    # zero hill deposited.
    if self.total_weights == 0.:
      return jnp.zeros((variables.shape[0],))
    # c * cos(n_j . Theta + b_j)
    phases   = variables @ self.wave_vectors.T + self.wave_phases[None, :]             # (P, n_feat)
    energies = jnp.sum(self.accum_coeffs[None, :] * self._c * jnp.cos(phases), axis=1) # (P,)
    return energies
