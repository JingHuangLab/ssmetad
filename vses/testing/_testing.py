r"""Unit-test utilities: toy molecular systems and OpenMM contexts."""
# Authors: Zilin Song.


import os

import numpy       as np
import openmm      as mm
import openmm.app  as mmapp
import openmm.unit as mmunit

import vses.cvs as _cvs


def randomCoarseVariables(rng: np.random.Generator, numAtoms: int) -> list[_cvs.CoarseVariable]:
  r"""Convenience function for unit tests: create a shuffled list of all kinds of CVs.

  Parameters
  ----------
  rng : np.random.Generator
    The random number generator.
  numAtoms : int
    The number of atoms from which the CV atom indices are drawn.

  Returns
  -------
  coarseVariables : list[vses.cvs.CoarseVariable]
    The shuffled list of randomly created coarse variables.
  """
  # CV makers.
  def _random_distance(_r: np.random.Generator, _n: int) -> _cvs.Distance:
    _as = _r.choice(_n, size=2, replace=False)
    _lb = float(_r.uniform(.5, 5.))
    _ub = float(_r.uniform(.5, 5.)) + _lb
    return _cvs.Distance(atom1=_as[0], atom2=_as[1], minValue=_lb, maxValue=_ub)
  def _random_dihedral(_r: np.random.Generator, _n: int) -> _cvs.Dihedral:
    _as = _r.choice(_n, size=4, replace=False)
    return _cvs.Dihedral(atom1=_as[0], atom2=_as[1], atom3=_as[2], atom4=_as[3])
  # make CVs.
  cvs = list()
  cvs.extend([_random_distance(_r=rng, _n=numAtoms) for _ in range(rng.integers(5, 11))])
  cvs.extend([_random_dihedral(_r=rng, _n=numAtoms) for _ in range(rng.integers(5, 11))])
  rng.shuffle(cvs)
  return cvs


def loadPeptide() -> tuple[mmapp.Topology, mmunit.Quantity]:
  r"""Load the dummy 20-mer peptide PDB and return `(topology, positions)`.

  Returns
  -------
  topology : openmm.app.Topology
    The topology of the 20-residue peptide.
  positions : openmm.unit.Quantity
    Particle positions with shape `(N, 3)`, measured in nm.
  """
  pdb = mmapp.PDBFile(os.path.join(os.path.dirname(__file__), "_pdbs", "p20.pdb"))
  return pdb.getTopology(), pdb.getPositions(asNumpy=True)


def loadParticles(numParticles: int, seed: int | None) -> tuple[mmapp.Topology, mmunit.Quantity]:
  r"""Create a topology with `numParticles` dummy particles and random positions.

  Parameters
  ----------
  numParticles : int
    The number of dummy particles to create.
  seed : int | None
    Random seed for the particle positions. `None` yields a non-deterministic seed.

  Returns
  -------
  topology : openmm.app.Topology
    A topology containing one chain, `numParticles` residues, and one particle per residue.
  positions : openmm.unit.Quantity
    Particle positions with shape `(numParticles, 3)`, measured in nm.
  """
  rng = np.random.default_rng(seed=seed)
  positions = rng.standard_normal((numParticles, 3), dtype=np.float64) * 5. * mmunit.nanometers
  topology = mmapp.Topology()
  chain = topology.addChain()
  for i in range(numParticles):
    residue = topology.addResidue("DUM", chain, id=str(i + 1))
    topology.addAtom(f"P{i}", None, residue)
  return topology, positions


def makeOpenMMSystem(numAtoms: int, force: mm.Force | None) -> mm.System:
  r"""Create an OpenMM `System` with `numAtoms` particles and an optional force.

  Parameters
  ----------
  numAtoms : int
    The number of particles in the system, each with a mass of 1.0 amu.
  force : openmm.Force | None
    The force to add to the system. `None` yields a non-interacting system.

  Returns
  -------
  system : openmm.System
    The OpenMM `System`.
  """
  system = mm.System()
  for _ in range(numAtoms):
    system.addParticle(1.0 * mmunit.amu)
  if force is not None:
    system.addForce(force)
  return system


def makeOpenMMContext(positions: mmunit.Quantity | np.ndarray, force: mm.Force) -> mm.Context:
  r"""Create an OpenMM context from particle positions and one interacting force.

  The system contains one particle per row of `positions` with a mass of 1.0 amu. The `force` is
  added to the system, a Langevin middle integrator (300 K, 1/ps friction, 2 fs timestep) is
  created, and the context is initialized on the Reference platform.

  Parameters
  ----------
  positions : openmm.unit.Quantity | np.ndarray
    Particle positions with shape `(N, 3)`, measured in nm.
  force : openmm.Force
    The force to add to the system.

  Returns
  -------
  context : openmm.Context
    A context with `positions` already set.
  """
  if mmunit.is_quantity(positions):
    positions = np.array(positions.value_in_unit(mmunit.nanometers))
  if positions.ndim != 2 or positions.shape[1] != 3:
    raise ValueError(f"Invalid positions shape: {positions.shape}; expected (n_atoms, 3).")
  system = makeOpenMMSystem(numAtoms=positions.shape[0], force=force)
  integrator = mm.LangevinMiddleIntegrator(300.0 * mmunit.kelvin,
                                             1.0 / mmunit.picosecond,
                                           0.002 * mmunit.picosecond, )
  platform = mm.Platform.getPlatformByName("Reference")   # "CUDA"
  context = mm.Context(system, integrator, platform)      # {"Precision": "double", })
  context.setPositions(positions * mmunit.nanometers)
  return context


def makeOpenMMContextPBC(positions: mmunit.Quantity | np.ndarray, force: mm.Force) -> mm.Context:
  r"""Create an OpenMM context from particle positions and one interacting force with PBC.

  The system contains one particle per row of `positions` with a mass of 1.0 amu. The orthorhombic
  periodic box dimension along each axis is set to the coordinate span of `positions` plus 1 nm.
  The `force` is added to the system, a Langevin middle integrator (300 K, 1/ps friction, 2 fs
  timestep) is created, and the context is initialized on the Reference platform. Note that `force`
  only sees the periodic box if its periodic boundary conditions are explicitly enabled (e.g., via
  `force.setUsesPeriodicBoundaryConditions(True)`).

  Parameters
  ----------
  positions : openmm.unit.Quantity | np.ndarray
    Particle positions with shape `(N, 3)`, measured in nm.
  force : openmm.Force
    The force to add to the system.

  Returns
  -------
  context : openmm.Context
    A context with `positions` already set.
  """
  if mmunit.is_quantity(positions):
    positions = np.array(positions.value_in_unit(mmunit.nanometers))
  if positions.ndim != 2 or positions.shape[1] != 3:
    raise ValueError(f"Invalid positions shape: {positions.shape}; expected (n_atoms, 3).")
  system = makeOpenMMSystem(numAtoms=positions.shape[0], force=force)
  # determine pbc.
  _pos = np.copy(positions)
  _vec_a = mm.Vec3(            x=float(np.abs(_pos[:, 0].max()-_pos[:, 0].min()))+1., y=0., z=0.)
  _vec_b = mm.Vec3(      x=0., y=float(np.abs(_pos[:, 1].max()-_pos[:, 1].min()))+1., z=0.      )
  _vec_c = mm.Vec3(x=0., y=0., z=float(np.abs(_pos[:, 2].max()-_pos[:, 2].min()))+1.            )
  system.setDefaultPeriodicBoxVectors(a=_vec_a, b=_vec_b, c=_vec_c)
  integrator = mm.LangevinMiddleIntegrator(300.0 * mmunit.kelvin,
                                             1.0 / mmunit.picosecond,
                                           0.002 * mmunit.picosecond, )
  platform = mm.Platform.getPlatformByName("Reference")   # "CUDA"
  context = mm.Context(system, integrator, platform)      # {"Precision": "double", })
  context.setPositions(positions * mmunit.nanometers)
  return context
