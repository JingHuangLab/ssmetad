r"""Coarse variable (CV) computations from 3-D Cartesian coordinates."""
# Authors: Zilin Song.


import jax
import jax.numpy as jnp


__all__ = ["toroidalize", "distances", "dihedrals"]


def toroidalize(values: jax.Array, bounds: jax.Array) -> jax.Array:
  r"""Map variable values from bounded domains to the toroidal domain.

  Parameters
  ----------
  values : jax.Array
    The variable values with shape (n_variables,).
  bounds : jax.Array
    Lower and upper bounds for each variable with shape (n_variables, 2). The midpoint is mapped to
    0, the lower bound to -π, and the upper bound to +π.

  Returns
  -------
  values : jax.Array
    Variable values in radians with shape (n_variables,).
  """
  assert jnp.all(bounds[:, 0] < bounds[:, 1]), f"`bounds` must be strictly ordered (lower < upper)."
  return 2. * jnp.pi / (bounds[:, 1]-bounds[:, 0]) * (values - jnp.sum(bounds, axis=1)/2.)


def distances(positions: jax.Array, indices: jax.Array, boxdims: jax.Array) -> jax.Array:
  r"""Compute distances under periodic boundary conditions.

  Parameters
  ----------
  positions : jax.Array
    Cartesian coordinates of atoms with shape (n_atoms, 3).
  indices : jax.Array
    Pairs of atom indices defining distances with shape (n_distances, 2).
  boxdims : jax.Array
    Periodic boundary box dimensions with shape (3,).

  Returns
  -------
  distances : jax.Array
    Distances under periodic boundary conditions with shape (n_distances,).
  """
  assert jnp.all(indices[:, 0] != indices[:, 1]), "`indices` must specify two distinct atoms."
  assert boxdims.shape == (3,), "`boxdims` must be a shape (3,) array."
  # unpack coordinates.
  p0 = positions[indices[:, 0], :]
  p1 = positions[indices[:, 1], :]
  # displacements and minimum image convention.
  diff  = p0 - p1                                                             # (n_distances, 3)
  diff -= boxdims[jnp.newaxis, :] * jnp.round(diff / boxdims[jnp.newaxis, :]) # (n_distances, 3)
  return jnp.linalg.norm(diff, axis=1)                                        # (n_distances,)


def dihedrals(positions: jax.Array, indices: jax.Array, boxdims: jax.Array) -> jax.Array:
  r"""Compute dihedrals under periodic boundary conditions.

  Parameters
  ----------
  positions : jax.Array
    Cartesian coordinates of atoms with shape (n_atoms, 3).
  indices : jax.Array
    Quadruples of atom indices defining dihedrals with shape (n_dihedrals, 4).
  boxdims : jax.Array
    Periodic boundary box dimensions with shape (3,).

  Returns
  -------
  dihedrals : jax.Array
    Dihedral angles under periodic boundary conditions with shape (n_dihedrals,).
  """
  assert jnp.all((indices[:, 0] != indices[:, 1]) &
                 (indices[:, 0] != indices[:, 2]) &
                 (indices[:, 0] != indices[:, 3]) &
                 (indices[:, 1] != indices[:, 2]) &
                 (indices[:, 1] != indices[:, 3]) &
                 (indices[:, 2] != indices[:, 3])
                 ), "`indices` must specify four distinct atoms."
  assert boxdims.shape == (3,), "`boxdims` must be a shape (3,) array."
  # unpack coordinates.
  p0 = positions[indices[:, 0], :]
  p1 = positions[indices[:, 1], :]
  p2 = positions[indices[:, 2], :]
  p3 = positions[indices[:, 3], :]
  # displacements (n_dihedrals, 3).
  va = p1 - p0
  vb = p2 - p1
  vc = p3 - p2
  # minimum image convention (n_dihedrals, 3).
  va -= boxdims[jnp.newaxis, :] * jnp.round(va / boxdims[jnp.newaxis, :])
  vb -= boxdims[jnp.newaxis, :] * jnp.round(vb / boxdims[jnp.newaxis, :])
  vc -= boxdims[jnp.newaxis, :] * jnp.round(vc / boxdims[jnp.newaxis, :])
  # p0-p1-p2 and p1-p2-p3 plane normals (n_dihedrals, 3).
  n1 = jnp.cross(-va, vb, axis=-1)
  n2 = jnp.cross(-vb, vc, axis=-1)
  # NOTE (ZS):
  #   |n1| |n2| cos(theta) = n1 . n2
  x = jnp.einsum('ij,ij->i', n1, n2)
  # NOTE (ZS):
  #   |n1| |n2| sin(theta) = |n1 x n2|
  #   we project n1 x n2 on vb to get the scalar (they are parallel).
  vb_rnorm = jax.lax.rsqrt(jnp.einsum('ij,ij->i', vb, vb))
  y = jnp.einsum('ij,ij->i', jnp.cross(n1, n2, axis=-1), vb) * vb_rnorm
  # dihedral by arctan2 ranges between [-π, +π]
  return jnp.arctan2(y, x)
