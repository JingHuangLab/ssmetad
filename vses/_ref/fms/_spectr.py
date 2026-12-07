r"""Spectral summation of isotropic von Mises kernels on :math:`\mathbb{T}^D`."""
# Authors: Zilin Song.


import jax
import jax.numpy     as jnp
import numpy         as np
import scipy.special as sp

from vses._ref.fms._fms import VMSum


class SpectrSum(VMSum):
  r"""Spectral summation of isotropic von Mises kernels on :math:`\mathbb{T}^D`.

  The bias potential is represented by the truncated Jacobi--Anger series

  .. math::

    V(\Theta) = \sum_{\mathbf{n}\in\mathbb{Z}_N^D}\mathcal{I}_{\mathbf{n}}(\kappa)
                \tilde{\mathcal{W}}_{\mathbf{n}}e^{i\mathbf{n}\cdot\Theta-D\kappa},

  where
  :math:`\mathbb{Z}_N^D=\{-N,\dots,N\}^D` is the hypercubic spectral lattice;
  :math:`\mathcal{I}_{\mathbf{n}}(\kappa) = \prod_{d=1}^D I_{n_d}(\kappa)` the Bessel product; and
  :math:`\tilde{\mathcal{W}}_{\mathbf{n}} = \sum_m w_m e^{-i \mathbf{n} \cdot \Theta'_m}` are the
  spectral coefficients accumulated online.
  """

  def __init__(self, kappa: float, n_dim: int, n_mode: int):
    r"""Initialize the truncated spectral sum bias potential.

    Parameters
    ----------
    kappa : float
      The kernel concentration (must be > 0).
    n_dim : int
      The number of coarse variables (dimensionality of the torus).
    n_mode : int
      The order of truncation :math:`N` (modes from :math:`-N` to :math:`+N`).
      Must satisfy :math:`N\ge\kappa` for the analytical error bound to hold.
    """
    assert float(kappa) > 0., f"The kernel concentration must be positive."
    assert int(n_dim) > 0, f"The number of coarse variables must be positive."
    assert int(n_mode) > 0, f"The order of truncation must be positive."
    assert float(n_mode) >= float(kappa), "The analytical error bound requires n_mode >= kappa."
    assert (2*n_mode+1)**n_dim <= 1.5e6, f"Too many spectral modes: {(2*n_mode+1)**n_dim}."
    self.kappa = float(kappa)
    self.n_dim = int(n_dim)
    self.n_mode = int(n_mode)
    # D-dimensional wave lattice (-N, N)^D.
    _dims = [jnp.arange(-self.n_mode, self.n_mode+1) for _ in range(self.n_dim)]
    _grid = jnp.meshgrid(*_dims, indexing='ij')
    self._wave_lattice = jnp.stack(_grid, axis=-1).reshape(-1, self.n_dim)        # ((2N+1)^D, D)
    # precompute the peak-normalized Bessel products, \mathcal{I}_{\mathbf{n}}(\kappa)e^{-D\kappa}.
    _mbf1 = sp.iv(np.arange(-self.n_mode, self.n_mode+1), self.kappa)             # ( 2N+1   ,)
    self._bessel_prods = jnp.prod(_mbf1[self._wave_lattice+self.n_mode], axis=1)  # ((2N+1)^D,)
    self._bessel_prods*= jnp.exp(-self.kappa * self.n_dim)
    # accumulators.
    self.accum_coeffs = jnp.zeros(self._bessel_prods.shape, dtype=jnp.complex128) # ((2N+1)^D,)
    self.total_weights = 0.                                                       # sum hill height.
    # spectral truncation error bound.
    self._bound_st = 4. * self.n_dim * jnp.exp(-self.kappa) * float(sp.iv(self.n_mode+1,self.kappa))

  @property
  def wave_lattice(self) -> jax.Array:
    r"""The D-dimensional spectral lattice :math:`\mathbb{Z}_N^D` with shape `((2N+1)^D, D)`."""
    return self._wave_lattice

  @property
  def bessel_prods(self) -> jax.Array:
    r"""The peak-normalized Bessel products :math:`\mathcal{I}_{\mathbf{n}}(\kappa)e^{-D\kappa}`
    with shape `((2N+1)^D,)`.
    """
    return self._bessel_prods

  @property
  def error_bound_st(self) -> float:
    r"""The analytical spectral truncation error bound.

    The uniform absolute bound :math:`4 D e^{-\kappa} I_{N+1}(\kappa) w_{\mathrm{tot}}`, where the
    total deposited weight :math:`w_{\mathrm{tot}}`.
    """
    return float(self.total_weights * self._bound_st)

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
    # sum_m w_m * exp(-i * n . Theta'_m)
    phases = -1j * (centers @ self.wave_lattice.T)                            # (M, (2N+1)^D )
    self.accum_coeffs  += jnp.sum(weights[:, None] * jnp.exp(phases), axis=0) # (   (2N+1)^D,)
    self.total_weights += jnp.sum(weights)

  def query(self, variables: jax.Array) -> jax.Array:
    r"""Evaluate the bias potential energy at query variables.

    Parameters
    ----------
    variables : jax.Array
      The JAX array of query variables with shape `(P, D)`.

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
    phases   = 1j * (variables @ self.wave_lattice.T)                             # (P, (2N+1)^D)
    spectrum = (self.bessel_prods * self.accum_coeffs)[None, :] * jnp.exp(phases) # (P, (2N+1)^D)
    energies = jnp.real(jnp.sum(spectrum, axis=1))                                # (P,)
    return energies
