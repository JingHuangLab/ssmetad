r"""Reference feature maps."""
# Authors: Zilin Song.


from vses._ref.fms._fms    import     VMSum
from vses._ref.fms._direct import DirectSum
from vses._ref.fms._spectr import SpectrSum
from vses._ref.fms._rff    import    RFFSum


__all__ = ["VMSum", "DirectSum", "SpectrSum", "RFFSum"]
