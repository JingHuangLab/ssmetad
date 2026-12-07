r"""Direct summation of isotropic von Mises kernels on :math:`\mathbb{T}^D`."""
# Authors: Zilin Song.


import jax
import jax.numpy as jnp

from vses._ref.fms._fms import VMSum


class DirectSum(VMSum):
  r"""Direct summation of isotropic von Mises kernels on :math:`\mathbb{T}^D`.

  The bias potential is evaluated exactly as

  .. math::

    V(\Theta) = \sum_{m=1}^{M} w_m \prod_{d=1}^{D} e^{\kappa\cos(\theta_d-\theta'_{m,d}) - \kappa}.
  """

  def __init__(self, kappa: float, n_dim: int):
    r"""Initialize the direct sum bias potential.

    Parameters
    ----------
    kappa : float
      The kernel concentration (must be > 0).
    n_dim : int
      The number of coarse variables (dimensionality of the torus).
    """
    assert float(kappa) > 0., f"The kernel concentration must be positive."
    assert int(n_dim) > 0, f"The number of coarse variables must be positive."
    self.kappa = float(kappa)
    self.n_dim = int(n_dim)
    # accumulators.
    self.accum_centers = None
    self.accum_weights = None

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
    # initial deposit.
    if self.accum_centers is None or self.accum_weights is None:
      self.accum_centers = jnp.copy(centers)
      self.accum_weights = jnp.copy(weights)
      return
    self.accum_centers = jnp.concat((self.accum_centers, centers), axis=0)
    self.accum_weights = jnp.concat((self.accum_weights, weights), axis=0)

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
    if self.accum_centers is None or self.accum_weights is None:
      return jnp.zeros((variables.shape[0],))
    diff = variables[:, None, :] - self.accum_centers[None, :, :]                   # (P, M, D)
    diff = jnp.arctan2(jnp.sin(diff), jnp.cos(diff))                                # (P, M, D)
    kernels  = jnp.exp(self.kappa * (jnp.sum(jnp.cos(diff), axis=2) - self.n_dim))  # (P, M)
    energies = self.accum_weights[None, :] * kernels                                # (P, M)
    return jnp.sum(energies, axis=1)                                                # (P,)
