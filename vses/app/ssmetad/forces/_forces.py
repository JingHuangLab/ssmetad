r"""Sparse Spectral Metadynamics (SSMetaD) forces."""
# Authors: Zilin Song.


import numpy       as np
import openmm      as mm
import openmm.unit as mmunit

import vses.fms as _fms
import vses.app.ssmetad.forces as _forces


def makeBiasForce(features: _fms.FeatureMap, featuresPerBond: int) -> mm.CustomCentroidBondForce:
  r"""Router: make the SSMetaD bias force for a supported feature map.

  By default, the bias force does not use PBC as with most OpenMM bonded forces.

  Parameters
  ----------
  features : vses.fms.FeatureMap
    The feature map.
  featuresPerBond : int
    The number of features in each bond.

  Returns
  -------
  force : openmm.CustomCentroidBondForce
    The bias force.

  Raises
  ------
  TypeError
    If the feature map type is not supported.
  """
  if isinstance(features, _fms.rff.RFF):
    return _forces.makeBiasForceForRFF(rff=features, rffsPerBond=featuresPerBond)
  raise TypeError(f"Unsupported feature map: `{type(features)}`.")


def findBiasForce(features: _fms.FeatureMap, system: mm.System) -> mm.CustomCentroidBondForce:
  r"""Router: find the SSMetaD bias force attached to `system` for a supported feature map.

  Parameters
  ----------
  features : vses.fms.FeatureMap
    The feature map.
  system : openmm.System
    The System to search.

  Returns
  -------
  force : openmm.CustomCentroidBondForce
    The located bias force.

  Raises
  ------
  TypeError
    If the feature map type is not supported.
  RuntimeError
    If no matching bias force is found in `system`.
  """
  if isinstance(features, _fms.rff.RFF):
    return _forces.findBiasForceForRFF(rff=features, system=system)
  raise TypeError(f"Unsupported feature map: `{type(features)}`.")


def findPBCVector(force: mm.CustomCentroidBondForce, state: mm.State) -> np.ndarray | None:
  r"""Get the orthorhombic PBC vector from the instantaneous `state`.

  Parameters
  ----------
  force : openmm.CustomCentroidBondForce
    The SSMetaD bias force.
  state : openmm.State
    The instantaneous OpenMM `State` carrying the periodic box vectors.

  Returns
  -------
  pbcVector : np.ndarray | None
    The PBC vector with shape `(3,)`, measured in nm; `None` if `force` does not use PBC.

  Raises
  ------
  RuntimeError
    If the PBC box is not orthorhombic.
  """
  if not force.usesPeriodicBoundaryConditions():
    return None
  pbc = np.array(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(mmunit.nanometers))# (3, 3)
  if np.any(pbc != np.diag(np.diag(pbc))):
    raise RuntimeError("Only orthorhombic PBC is supported.")
  return np.diag(pbc) # (3,)
