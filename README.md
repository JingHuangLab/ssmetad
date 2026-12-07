# Sparse Spectral Metadynamics for Free Energy in High Dimensions

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)

## About This Repository

This repository provides a **code snapshot accompanying the SSM manuscript**. It preserves the snapshot of the implementation used for the work reported in the paper and is provided for reference and reproducibility.

<!-- This is **not intended as a long-term development or maintenance repository for SSM**. The snapshot may not reflect subsequent changes to the method or its implementation, and compatibility with newer dependency versions is not guaranteed. -->

## Code Author

**[Zilin Song](https://github.com/ZL-Song)** (song.zilin@outlook.com)

## Reproducing the Environment

The following instructions are provided to reproduce the environment used for this snapshot, rather than to install a general-purpose software package.

### Prerequisites

- A working `conda` installation (Miniconda or Anaconda);
- As of 2026.12.07, SSM requires patches to the `OpenMM` source code. The patched source code is not included in this snapshot to avoid confusion with the official `OpenMM` releases. Please contact the author for details.

### Setup

Clone this repository and set up the environment:

```bash
conda create -n vses python=3.12
conda activate vses
conda install h5py pip
# conda install -c conda-forge openmm=8.6.1 # requires patch (see above).
pip install jax
pip install -e . --no-build-isolation
```

### Examples

Coming soon :>

### Reference

Coming soon :>

<!-- ```tex
@article{ssmetad2026,
  title  = {Sparse Spectral Metadynamics for Free Energies in High Dimensions},
  author = {Song, Zilin and Huang, Jing},
  year   = {2026},
}
``` -->