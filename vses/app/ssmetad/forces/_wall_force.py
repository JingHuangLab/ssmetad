r"""Sparse Spectral Metadynamics (SSMetaD) restraint wall forces."""
# Authors: Zilin Song.


import openmm as mm

import vses.cvs as _cvs


def makeWallForceForDistance(cvs: list[_cvs.Distance],
                             ks: list[float],
                             bs: list[float],
                             ) -> mm.CustomBondForce:
  r"""Make a `CustomBondForce` that keeps distances inside their bounds.

  This force does not use PBC as with most OpenMM bonded forces.

  Parameters
  ----------
  cvs : list[vses.cvs.Distance]
    The distance CVs to restrain.
  ks : list[float]
    The harmonic force constants, measured in kJ/(mol·nm²).
  bs : list[float]
    The distance offsets to the bounded support (minValue+offset, maxValue-offset), measured in nm.

  Returns
  -------
  force : openmm.CustomBondForce
    A bond force with one bond per CV and a flat-bottom restraining potential.
  """
  assert len(cvs) == len(ks) == len(bs), f"Illegal `cvs`, `ks`, and `bs` length mismatch."
  energyExpr = "0.5 * k * (max(0, minr-r)^2 + max(0, r-maxr)^2)"
  force = mm.CustomBondForce(energyExpr)
  force.addPerBondParameter("k")
  force.addPerBondParameter("minr")
  force.addPerBondParameter("maxr")
  for _, (cv, k, b) in enumerate(zip(cvs, ks, bs)):
    assert isinstance(cv, _cvs.Distance), f"Illegal `cv` type: {type(cv)}."
    assert float(k) >= 0., f"Illegal `k<0.`: {float(k)}."
    minr = cv.minValue + float(b)
    maxr = cv.maxValue - float(b)
    assert minr < maxr, f"Illegal `minr >= maxr` using: `b={float(b)}`."
    indices = cv.getAtomGroup(key="ij")
    force.addBond(indices[0], indices[1], [float(k), minr, maxr])
  return force
