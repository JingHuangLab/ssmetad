r"""Reference implementations for coarse variables and von Mises kernel mixture summations."""
# Authors: Zilin Song.


import jax
jax.config.update("jax_platforms", "cpu")
jax.config.update("jax_enable_x64", True) # jax uses fp64 by global default.


from vses._ref import cvs
from vses._ref import fms


__all__ = ["cvs", "fms"]
