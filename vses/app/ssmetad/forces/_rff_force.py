r"""Sparse Spectral Metadynamics (SSMetaD) RFF bias forces."""
# Authors: Zilin Song.


import numpy  as np
import openmm as mm

import vses.cvs as _cvs
import vses.fms as _fms


__VSES_SSMETAD_BIAS_FORCE_RFF__ = "__vses_ssmetad_bias_force_rff__"


def a2g(atoms: tuple[int, ...], groups: list[tuple[int, ...]]) -> tuple[int, list[tuple[int, ...]]]:
  r"""Return the 0-based index of `atomGroup` in `groups`, appending `atomGroup` if absent.

  Parameters
  ----------
  atoms : tuple[int, ...]
    The atom indices of the group (centroid point) to locate or append.
  groups : list[tuple[int, ...]]
    The groups of atom indices. Each entry defines one centroid point (one or more atoms).

  Returns
  -------
  index : int
    The 0-based index of `atomGroup` in `groups`.
  groups : list[tuple[int, ...]]
    The updated groups of atom indices.
  """
  g = tuple(int(a) for a in atoms)
  if g not in groups:
    groups.append(g)
  return groups.index(g), groups


def cv2expr(cv: _cvs.CoarseVariable, groups: list[tuple[int]]) -> tuple[str, list[tuple[int]]]:
  r"""Return the CV string in the energy expression for the OpenMM `CustomCentroidBondForce` and the
  updated groups of atom indices.

  Each CV atom group maps to a deduplicated indexed group via `group2index`: CVs that share indexed
  groups (e.g. backbone dihedrals sharing backbone atoms) reuse the same group.

  Parameters
  ----------
  cv : vses.cvs.CoarseVariable
    The coarse variable.
  groups : list[tuple[int]]
    The groups of atom indices.

  Returns
  -------
  expression : str
    The CV string in the OpenMM energy expression, e.g. `dihedral(g1,g2,g3,g4)`.
  groups : list[tuple[int]]
    The updated groups of atom indices.
  """
  if isinstance(cv, _cvs.Distance):
    ij = cv.getAtomGroup(key="ij")
    i, groups = a2g(atoms=(ij[0], ), groups=groups)
    j, groups = a2g(atoms=(ij[1], ), groups=groups)
    return f"distance(g{i+1},g{j+1})", groups
  if isinstance(cv, _cvs.Dihedral):
    ijkl = cv.getAtomGroup(key="ijkl")
    i, groups = a2g(atoms=(ijkl[0], ), groups=groups)
    j, groups = a2g(atoms=(ijkl[1], ), groups=groups)
    k, groups = a2g(atoms=(ijkl[2], ), groups=groups)
    l, groups = a2g(atoms=(ijkl[3], ), groups=groups)
    return f"dihedral(g{i+1},g{j+1},g{k+1},g{l+1})", groups
  raise TypeError(f"Unknown coarse variable implementation: {type(cv)}.")


def rff2expr(rff: _fms.rff.RFF, rffsPerBond: int) -> tuple[str, list[tuple[int]]]:
  r"""Build the OpenMM `CustomCentroidBondForce` energy expression for an RFF bias force.

  Parameters
  ----------
  rff : vses.fms.rff.RFF
    The random Fourier feature map.
  rffsPerBond : int
    The number of random Fourier features packed into each bond.

  Returns
  -------
  expression : str
    The energy expression string for an OpenMM `CustomCentroidBondForce` object. Each bond evaluates
    `prefactor * (m0*omega(j0)*cos(p0 + n0cv0*expr0 + ...) + m1*omega(j1)*cos(p1 + ...) + ...)` with
    one term per feature slot: `m{k}` is the slot mask, `j{k}` the index into the `omega` tabulated
    function, `p{k}` the phase shift, `n{k}cv{d}` the wave vector component of CV `d`, and `expr{d}`
    the (thetaScale-weighted) CV string from `cv2expr`. The CV strings are shared among the packed
    features, so each is evaluated once per bond. OpenMM sums the per-bond energies over all bonds.
  groups : list[tuple[int]]
    The groups of atom indices, deduplicated across CVs.
  """
  exprs, groups = list(), list()
  for cv in rff.getCoarseVariables():
    expr, groups = cv2expr(cv=cv, groups=groups)
    expr = f"{expr}" if np.abs(cv.thetaScale - 1.0) <= 1e-8 else f"{cv.thetaScale:.12f}*{expr}"
    exprs.append(expr)
  frags = list()
  for k in range(rffsPerBond):
    frag = [f"n{k}cv{d}*{expr}" for (d, expr) in enumerate(exprs)]
    frags.append(f"m{k}*omega(j{k})*cos(p{k} + {' + '.join(frag)})")
  return f"{rff.prefactor:.12f}*({' + '.join(frags)})", groups


def makeBiasForceForRFF(rff: _fms.rff.RFF, rffsPerBond: int) -> mm.CustomCentroidBondForce:
  r"""Make an OpenMM `CustomCentroidBondForce` for the RFF bias force.

  Each bond packs `rffsPerBond` RFF wave vectors; the `j{k}` parameters index the tabulated function
  that stores the adaptive bias weights; and `m{k}` masks the padding slots of the last bond to zero
  such that the omega table always holds exactly `rff.numFeatures` entries. By default, the RFF bias
  force does not use PBC as with most OpenMM bonded forces.

  Parameters
  ----------
  rff : vses.fms.rff.RFF
    The random Fourier feature map.
  rffsPerBond : int
    The number of random Fourier features in each bond.

  Returns
  -------
  force : openmm.CustomCentroidBondForce
    The RFF bias force with `ceil(rff.numFeatures/rffsPerBond)` bonds.

  Notes
  -----
  The CV subexpressions are shared among the features of a bond so the bias cost per time step drops
  by roughly `rffsPerBond`. The `rffsPerBond` should be sufficiently large on the CUDA/GPU platform
  in order to saturate the GPU. The `rffsPerBond` should be small on Reference/CPU platforms as the
  OpenMM Context creation and the `updateParametersInContext()` scales poorly with `rffsPerBond`.
  """
  assert isinstance(rff, _fms.rff.RFF), f"Illegal `rff` type: {type(rff)}."
  assert isinstance(rffsPerBond, int), f"Illegal `rffsPerBond` type: {type(rffsPerBond)}."
  assert rffsPerBond > 0, f"Illegal non-positive: `rffsPerBond={rffsPerBond}`."
  waveVectors = rff.getWaveVectors()
  wavePhases  = rff.getWavePhases()
  coarseVars  = rff.getCoarseVariables()
  # make openmm.CustomCentroidBondForce
  exprEnergy, atomGroups = rff2expr(rff=rff, rffsPerBond=rffsPerBond)
  force = mm.CustomCentroidBondForce(len(atomGroups), exprEnergy)
  omega = mm.Discrete1DFunction(list(0. for _ in range(rff.numFeatures)))
  force.addTabulatedFunction("omega", omega)  # omega table.
  for k in range(rffsPerBond):
    force.addPerBondParameter(f"m{k}")        # feature mask: 1. if valid, 0. if padding.
    force.addPerBondParameter(f"j{k}")        # omega index.
    force.addPerBondParameter(f"p{k}")        # phase shift = beta_j + \sum(n_d * scale_d * shift_d)
    for d in range(rff.numVariables):         # wave vector.
      force.addPerBondParameter(f"n{k}cv{d}")
  # add groups.
  for g in atomGroups:
    force.addGroup(g)
  # add bonds.
  waveShifts = np.array([cv.thetaScale * cv.thetaShift for cv in coarseVars]) # (numVariables,)
  for b in range((rff.numFeatures + (rffsPerBond-1)) // rffsPerBond):
    params = list()
    for k in range(rffsPerBond):
      f = b * rffsPerBond + k  # feature number.
      if f < rff.numFeatures:
        phase = float(wavePhases[f] + np.sum(waveVectors[f, :] * waveShifts))
        params.extend((1., float(f), phase))
        params.extend(float(waveVectors[f, v]) for v in range(len(coarseVars)))
      else: # padding slot: masked out, contributes exactly zero.
        params.extend((0., 0., 0.))
        params.extend(0. for _ in range(len(coarseVars)))
    force.addBond([_ for _ in range(len(atomGroups))], params)
  force.setName(__VSES_SSMETAD_BIAS_FORCE_RFF__)
  return force


def findBiasForceForRFF(rff: _fms.rff.RFF, system: mm.System) -> mm.CustomCentroidBondForce:
  r"""Find the OpenMM `CustomCentroidBondForce` for the RFF bias force.

  The number of features per bond is inferred from the per-bond parameter count of each candidate
  force (`numPerBondParameters = rffsPerBond * (3 + numVariables)`). The force is then identified by
  matching force type, force name, bond counts, bond parameter counts, tabulated function counts, no
  global parameters, no energy parameter derivatives, per-bond parameter names, group counts, groups
  per bond, group particle indices, and energy expressions against the values expected from `rff`.

  Parameters
  ----------
  rff : vses.fms.rff.RFF
    The random Fourier feature map.
  system : openmm.System
    The System to search for the RFF bias force.

  Returns
  -------
  force : openmm.CustomCentroidBondForce
    The located RFF bias force.

  Raises
  ------
  AssertionError
    If `rff` is not a `vses.fms.rff.RFF` instance.
  RuntimeError
    If no matching RFF bias force is found in `system`.
  """
  assert isinstance(rff, _fms.rff.RFF), f"Illegal `rff` type: {type(rff)}."
  paramsPerRFF = 3 + rff.numVariables # per feature slot: m{k}, j{k}, p{k}, n{k}cv0..n{k}cv{D-1}.
  # find force and table.
  for force in system.getForces():
    if not isinstance(force, mm.CustomCentroidBondForce):                                 continue
    if not force.getName() == __VSES_SSMETAD_BIAS_FORCE_RFF__:                            continue
    if not force.getNumEnergyParameterDerivatives() == 0:                                 continue
    if not force.getNumGlobalParameters() == 0:                                           continue
    if not force.getNumTabulatedFunctions() == 1:                                         continue
    if not isinstance(force.getTabulatedFunction(0), mm.Discrete1DFunction):              continue
    if not force.getTabulatedFunctionName(0) == "omega":                                  continue
    # infer the per-bond feature count from the per-bond parameter count.
    numParams = force.getNumPerBondParameters()
    if not numParams % paramsPerRFF == 0:                                                 continue
    if not numParams // paramsPerRFF >= 1:                                                continue
    rffsPerBond = numParams // paramsPerRFF
    # expected quantities.
    eExprEnergy, eAtomGroups = rff2expr(rff=rff, rffsPerBond=rffsPerBond)
    eNumBonds  = (rff.numFeatures + rffsPerBond - 1) // rffsPerBond
    eNumGroups = len(eAtomGroups)
    eParamNames = list()
    for k in range(rffsPerBond):
      eParamNames.extend([f"m{k}", f"j{k}", f"p{k}"])
      eParamNames.extend([f"n{k}cv{d}" for d in range(rff.numVariables)])
    # match against the expectations.
    if not force.getNumBonds() == eNumBonds:                                              continue
    if not force.getEnergyFunction() == eExprEnergy:                                      continue
    if not force.getNumGroups() == eNumGroups:                                            continue
    if not force.getNumGroupsPerBond() == eNumGroups:                                     continue
    if not [force.getPerBondParameterName(_) for _ in range(numParams)] == eParamNames:   continue
    if not force.getBondParameters(0)[0] == tuple(_ for _ in range(eNumGroups)):          continue
    if not [force.getGroupParameters(_)[0] for _ in range(eNumGroups)] == eAtomGroups:    continue
    return force
  raise RuntimeError("No matching SSMetaD bias force found in `system`.")
