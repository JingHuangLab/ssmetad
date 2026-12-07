r"""Abstract base class for feature maps."""
# Authors: Zilin Song.


import abc

import numpy as np


class VMSum(abc.ABC):
  r"""Abstract base class for summations of isotropic von Mises kernels on :math:`\mathbb{T}^D`.

  The bias potential is a weighted mixture of peak-normalized von Mises kernels centered at states
  previously deposited,

  .. math::

    V(\Theta) = \sum_{m=1}^{M} w_m \prod_{d=1}^{D} e^{\kappa\cos(\theta_d-\theta'_{m,d}) - \kappa}.

  Subclasses must implement :meth:`deposit` and :meth:`query`.
  """

  @abc.abstractmethod
  def deposit(self, centers: np.ndarray, weights: np.ndarray) -> None:
    r"""Deposit von Mises hills into the bias potential.

    Parameters
    ----------
    centers : np.ndarray
      The NumPy array of von Mises hill centers with shape `(M, D)`.
    weights : np.ndarray
      The NumPy array of von Mises hill weights with shape `(M,)`.
    """
    raise NotImplementedError("To be implemented by subclass.")

  @abc.abstractmethod
  def query(self, variables: np.ndarray) -> np.ndarray:
    r"""Evaluate the bias potential energy at query variables.

    Parameters
    ----------
    variables : np.ndarray
      The NumPy array of query variables with shape `(P, D)`.

    Returns
    -------
    energies : np.ndarray
      The NumPy array of energies at the query variables with shape `(P,)`.
    """
    raise NotImplementedError("To be implemented by subclass.")
