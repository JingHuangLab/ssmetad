r"""Atom selection helpers."""
# Authors: Zilin Song.


import openmm.app as mmapp


def resolveAtomIndices(topology: mmapp.Topology, *atoms: tuple[int, str]) -> list[int]:
  r"""Resolve multiple (residueIndex, atomName) pairs to global atom indices in one pass.

  Parameters
  ----------
  topology : openmm.app.Topology
    The molecular topology.
  *atoms : tuple[int, str]
    `(residue_index, atom_name)` pairs.

  Returns
  -------
  indices : list[int]
    The global atom indices corresponding to `atoms`.
  """
  lookup = {(a.residue.index, a.name): a.index for a in topology.atoms()}
  indices = []
  for resIdx, atomName in atoms:
    key = (resIdx, atomName)
    if key not in lookup:
      raise ValueError(f"Residue `{resIdx}` Atom `{atomName}` not found in topology.")
    indices.append(lookup[key])
  return indices
