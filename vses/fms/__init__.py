r"""Feature maps (FMs)."""
# Authors: Zilin Song.


from vses.fms._fms import FeatureMap, __VSES_FM_TYPE__, __VSES_FM_META__
from vses.fms      import rff


def fromDict(data: dict[str, object]) -> FeatureMap:
  r"""Deserialize a feature map from a plain dict.

  Parameters
  ----------
  data : dict
    The serialized dict.

  Returns
  -------
  featureMap : FeatureMap
    The deserialized feature map.

  Raises
  ------
  ValueError
    If `data` is corrupted.
  TypeError
    If the feature map type is unknown.
  """
  if not (__VSES_FM_TYPE__ in data.keys() and __VSES_FM_META__ in data.keys()):
    raise ValueError(f"Corrupted `data` as FeatureMap(): `{data.keys()}`.")
  fmtype = data[__VSES_FM_TYPE__]
  if fmtype == "RFF": return rff.RFF.fromDict(data=data)
  raise TypeError(f"Unknown feature map type: `{fmtype}`.")


__all__ = ["FeatureMap", "rff", "fromDict"]
