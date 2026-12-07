r"""Sparse Spectral Metadynamics (SSMetaD)."""
# Authors: Zilin Song.


import os

import numpy       as np
import openmm      as mm
import openmm.app  as mmapp
import openmm.unit as mmunit

import vses.utils as _utils
import vses.fms   as _fms
import vses.app.ssmetad.forces as _forces


__VSES_SSMETAD_VERS__ = "__vses_ssmetad_vers__"
__VSES_SSMETAD_META__ = "__vses_ssmetad_meta__"


def wellTempered(H0: mmunit.Quantity, Vb: mmunit.Quantity, DT: mmunit.Quantity) -> mmunit.Quantity:
  r"""Compute the well-tempered spectral weight of a kernel deposit.

  :math:`w_m = h_0 \exp\left(-V(\Theta) / (k_B \Delta T)\right)`

  Parameters
  ----------
  H0 : openmm.unit.Quantity
    The initial height :math:`h_0` of the kernels.
  Vb : openmm.unit.Quantity
    The bias energy :math:`V(\Theta)` at the current toroidal CV values.
  DT : openmm.unit.Quantity
    The well-tempered temperature parameter :math:`\Delta T`.

  Returns
  -------
  weight : openmm.unit.Quantity
    The spectral weight :math:`w_m` of the deposit.
  """
  Vb = Vb if Vb>(0.*mmunit.kilojoules_per_mole) else 0.*mmunit.kilojoules_per_mole
  return H0 * float(np.exp(-Vb / (mmunit.MOLAR_GAS_CONSTANT_R * DT)))


class _SSMetaDRunner_Ver0:
  r"""Sparse Spectral Metadynamics (SSMetaD) runner implementation - version 0.
  
  Kernel deposition is a silent no-op if any toroidal CV value lies outside :math:`[-\pi, +\pi]` at
  a deposition step, e.g. when a non-periodic CV leaves `[minValue, maxValue]`, because the feature
  map evaluates to a zero vector there.
  """

  def __init__(self,
               features: _fms.FeatureMap,
               frequency: int,
               temperature: float | mmunit.Quantity = 300. * mmunit.kelvin,
               biasHeight: float | mmunit.Quantity = 1. * mmunit.kilojoules_per_mole,
               biasFactor: float = 5., 
               biasLogAtDeposit: int | None = None,
               trajLogFrequency: int | None = None,
               saveDirectory: str = "ssmetad", ):
    r"""Create a Sparse Spectral Metadynamics (SSMetaD) runner.

    Parameters
    ----------
    features : vses.fms.FeatureMap
      The random feature map used to parameterize the bias.
    frequency : int
      The interval in time steps at which the bias kernels are added to the bias potential.
    temperature : float | openmm.unit.Quantity
      The temperature at which the simulation is being run, default `300.*mmunit.kelvin`.
    biasHeight : float | openmm.unit.Quantity
      The initial height of the kernels, default `1.*mmunit.kilojoules_per_mole`.
    biasFactor : float
      Used in scaling the height of the kernels added to the bias. The coarse variables are sampled
      as if the effective temperature of the simulation were temperature*biasFactor.
    biasLogAtDeposit : int | None
      The multiplier of `frequency` at which the bias state is logged: the log is written every
      `biasLogAtDeposit * frequency` time steps, to `ssmetad_bias.h5` under `saveDirectory`. `None`
      (default) disables the bias-state log.
    trajLogFrequency : int | None
      The interval in time steps at which the CV trajectory is logged to `ssmetad_traj.h5` under
      `saveDirectory`. `None` (default) disables the trajectory log.
    saveDirectory : str
      The directory (folder name) to which the SSMetaD data is saved, default `"ssmetad"`.
    """
    # sanity.
    assert isinstance(features, _fms.FeatureMap), f"Illegal `features` type: {type(features)}."
    assert isinstance(frequency, int), f"Illegal `frequency` type: {type(frequency)}."
    assert frequency > 0, f"Illegal non-positive: `frequency={frequency}`."
    if not mmunit.is_quantity(temperature):
      temperature = float(temperature) * mmunit.kelvin
    if not mmunit.is_quantity(biasHeight):
      biasHeight = float(biasHeight) * mmunit.kilojoules_per_mole
    assert isinstance(biasFactor, float), f"Illegal `biasFactor` type: {type(biasFactor)}."
    if biasFactor <= 1.:
      raise ValueError("`biasFactor` must be > 1.")
    # ssm state.
    self._ssfeats = features
    self._ssomega = np.zeros((self._ssfeats.numFeatures,), dtype=np.float64)
    self._ssforce: mm.CustomCentroidBondForce = None
    # ssm params.
    self._frequency = int(frequency)
    self._temperature: mmunit.Quantity = temperature
    self._biasDeltaT:  mmunit.Quantity = temperature * (float(biasFactor)-1.) # ∆T in kelvin.
    self._biasHeight:  mmunit.Quantity = biasHeight
    self._biasFactor:  float = float(biasFactor)
    # i/o state.
    biasLogFrequency = None if biasLogAtDeposit is None else int(biasLogAtDeposit)
    if biasLogFrequency is not None:
      assert biasLogFrequency > 0, f"Illegal non-positive: `biasLogAtDeposit={biasLogAtDeposit}`."
      biasLogFrequency *= int(frequency)
    self._logger = _SSMetaDLogger(biasLogFreq=biasLogFrequency,
                                  trajLogFreq=trajLogFrequency,
                                  saveDirectory=saveDirectory, )

  @property
  def features(self) -> _fms.FeatureMap:
    r"""The feature map."""
    return self._ssfeats

  @property
  def temperature(self) -> mmunit.Quantity:
    r"""The temperature at which the simulation is being run."""
    return self._temperature

  @property
  def biasDeltaT(self) -> mmunit.Quantity:
    r"""The well-tempered temperature parameter :math:`\Delta T`."""
    return self._biasDeltaT

  @property
  def biasHeight(self) -> mmunit.Quantity:
    r"""The initial height of the kernels to add."""
    return self._biasHeight

  @property
  def biasFactor(self) -> float:
    r"""Used in scaling the height of the kernels added to the bias."""
    return self._biasFactor

  @property
  def logger(self) -> "_SSMetaDLogger":
    r"""The SSMetaD logger."""
    return self._logger

  def toDict(self) -> dict[str, object]:
    r"""Serialize the SSMetaD instance (not the SSMetaD bias state) to a plain dict."""
    biasLogAtDeposit = None
    if self.logger.biasFreq is not None:
      biasLogAtDeposit = int(self.logger.biasFreq // self._frequency)
    data = {__VSES_SSMETAD_VERS__: 0,
            __VSES_SSMETAD_META__: {
              "features": self.features.toDict(),
              "frequency": self._frequency,
              "temperature_K": float(self.temperature.value_in_unit(mmunit.kelvin)),
              "biasHeight_kJpmol": float(self.biasHeight.value_in_unit(mmunit.kilojoules_per_mole)),
              "biasFactor": float(self.biasFactor),
              "biasLogAtDeposit": biasLogAtDeposit,
              "trajLogFrequency": self.logger.trajFreq,
              "saveDirectory": self.logger.saveDir, }, }
    return data

  @classmethod
  def fromDict(cls, data: dict[str, object]) -> "_SSMetaDRunner_Ver0":
    r"""Deserialize the SSMetaD instance (not the SSMetaD bias state) from a plain dict."""
    if data[__VSES_SSMETAD_VERS__] == 0:
      meta = data[__VSES_SSMETAD_META__]
      biasLogAtDeposit = meta["biasLogAtDeposit"]
      trajLogFrequency = meta["trajLogFrequency"]
      return cls(features=_fms.fromDict(data=meta["features"]),
                 frequency=meta["frequency"],
                 temperature=float(meta["temperature_K"]) * mmunit.kelvin,
                 biasHeight=float(meta["biasHeight_kJpmol"]) * mmunit.kilojoules_per_mole,
                 biasFactor=float(meta["biasFactor"]),
                 biasLogAtDeposit=None if biasLogAtDeposit is None else int(biasLogAtDeposit),
                 trajLogFrequency=None if trajLogFrequency is None else int(trajLogFrequency),
                 saveDirectory=str(meta["saveDirectory"]), )
    raise RuntimeError(f"Incompatible version number: `{data[__VSES_SSMETAD_VERS__]}`.")

  def initBias(self, system: mm.System, usePBC: bool, featuresPerBond: int = 16) -> mm.System:
    r"""Initialize the SSMetaD bias state and add the SSMetaD bias force to the OpenMM `System`.

    Parameters
    ----------
    system : openmm.System
      The OpenMM `System` to which the bias force will be added.
    usePBC : bool
      Whether the simulated system uses periodic boundary conditions.
    featuresPerBond : int
      The number of features in each bond. The CV subexpressions are shared among the features of a
      bond. Use large (>=16) `featuresPerBond` to saturate computation on the CUDA/GPU platform; use
      small (<8) `featuresPerBond` to avoid slow context creation on Reference/CPU platforms.

    Returns
    -------
    system : openmm.System
      The OpenMM `System` with the bias force added.

    Raises
    ------
    RuntimeError
      If a bias force has already been initialized.
    RuntimeError
      If no free OpenMM force group is available.
    RuntimeError
      If the PBC box is non-orthorhombic.
    """
    # sanity check.
    if self._ssforce is not None:
      raise RuntimeError("The SSMetaD bias force has already been initialized.")
    freeForceGroups = set(range(32)) - set(_force.getForceGroup() for _force in system.getForces())
    if len(freeForceGroups) == 0:
      raise RuntimeError("The maximum number (32) of the force groups is already used in `system`.")
    if usePBC:
      _pbc = system.getDefaultPeriodicBoxVectors()
      _pbc = np.array([_d.value_in_unit(mmunit.nanometers) for _d in _pbc])
      if not np.all(_pbc==np.diag(np.diag(_pbc))):
        raise RuntimeError("Only orthorhombic PBC is supported.")
    # make force.
    self._ssforce = _forces.makeBiasForce(features=self.features, featuresPerBond=featuresPerBond)
    self._ssforce.setUsesPeriodicBoundaryConditions(bool(usePBC))
    self._ssforce.setForceGroup(max(freeForceGroups))
    self._ssforce.getTabulatedFunction(0).setFunctionParameters(tuple(self._ssomega))
    system.addForce(self._ssforce)
    return system

  def syncBias(self, system: mm.System) -> "_SSMetaDRunner_Ver0":
    r"""Synchronize the SSMetaD bias state with the OpenMM System.

    Parameters
    ----------
    system : openmm.System
      The System with the bias force added.

    Returns
    -------
    ssmetad : _SSMetaDRunner_Ver0
      The SSMetaD object with the SSMetaD bias state synchronized.

    Raises
    ------
    RuntimeError
      If a bias force has already been initialized.
    RuntimeError
      If no matching bias force is found in `system`.
    """
    if self._ssforce is not None:
      raise RuntimeError("The SSMetaD bias force has already been initialized.")
    self._ssforce = _forces.findBiasForce(features=self.features, system=system)
    self._ssomega = np.array(self._ssforce.getTabulatedFunction(0).getFunctionParameters())
    return self

  def _deposit(self, omegas: np.ndarray, context: mm.Context) -> None:
    r"""Deposit the spectral weights.

    Parameters
    ----------
    omegas : np.ndarray
      The spectral weights to be deposited with shape `(numFeatures,)`.
    context : openmm.Context
      The OpenMM context whose force parameters will be updated.
    """
    self._ssomega += np.copy(omegas)
    self._ssforce.getTabulatedFunction(0).setFunctionParameters(tuple(self._ssomega))
    self._ssforce.updateParametersInContext(context)

  def _query(self, thetasBatch: np.ndarray, _safe: bool = True) -> np.ndarray:
    r"""Query the bias energy at the batched toroidal CV values.

    Parameters
    ----------
    thetasBatch : np.ndarray
      The batched toroidal CV values with shape `(B, numVariables)`.
    _safe : bool
      If `True` (default), use `FeatureMap.mapBatch()`, which maps out-of-bounds CV values to a zero
      vector; otherwise, use `FeatureMap.mapBatchImpl()`, which ignores the toroidal bounds.

    Returns
    -------
    biasEnergies : np.ndarray
      The bias energy with shape `(B, 1)`, measured in kJ/mol.
    """
    # (B, numFeatures).
    mapped = (self.features.mapBatch    (thetasBatch=thetasBatch) if _safe else
              self.features.mapBatchImpl(thetasBatch=thetasBatch))
    # (B, numFeatures) . (numFeatures, 1) -> (B, 1)
    return mapped @ np.copy(self._ssomega[np.newaxis, :]).T

  def step(self, simulation: mmapp.Simulation, steps: int) -> None:
    r"""Advance the OpenMM `simulation` by integrating `steps` of time steps.

    At the end of each call, a final checkpoint `ssmetad_final.h5` is written under `saveDir`, which
    includes `final_spec_weight_total`: the total deposited spectral weight :math:`w_{\mathrm{tot}}`
    summed over the deposit steps of the call, which permits a coarse estimation of the upper bound 
    of the random feature error (a largely safe over-estimate).

    Parameters
    ----------
    simulation : openmm.app.Simulation
      The OpenMM `Simulation` to advance.
    steps : int
      The number of time steps to integrate.

    Raises
    ------
    RuntimeError
      If the bias force has not been initialized.
    RuntimeError
      If the PBC box is non-orthorhombic.
    """
    if self._ssforce is None:
      raise RuntimeError("The SSMetaD bias force is not initialized.")
    forceGroup = self._ssforce.getForceGroup()
    stepsToGo = int(steps)
    specWeightTotal = 0.    # w_tot tracer - for random feature error analysis.
    while stepsToGo > 0:
      # run
      stepsNow = simulation.currentStep
      stepsNext = min(stepsToGo, self._frequency - stepsNow % self._frequency,
                      self.logger.stepsToLogBias(currentStep=stepsNow),
                      self.logger.stepsToLogTraj(currentStep=stepsNow), )
      simulation.step(stepsNext)
      stepsToGo -= stepsNext
      # callbacks.
      stepsNow = simulation.currentStep
      if not (   (stepsNow % self._frequency == 0)
              or self.logger.needToLogBias(currentStep=stepsNow)
              or self.logger.needToLogTraj(currentStep=stepsNow)):
        continue
      stateNow = simulation.context.getState(positions=True, energy=True, groups={forceGroup})
      _pbcvector = _forces.findPBCVector(force=self._ssforce, state=stateNow)           # (3,)
      _positions = stateNow.getPositions(asNumpy=True).value_in_unit(mmunit.nanometers) # (N, 3)
      _biasEnergy = stateNow.getPotentialEnergy()
      _cv_thetas = self.features.computeThetas(positions=_positions, pbcVector=_pbcvector)
      _cv_values, _cv_thetas = np.copy(_cv_thetas[:, 0]), np.copy(_cv_thetas[:, 1])
      if self.logger.needToLogTraj(currentStep=stepsNow): # log - bias
        self.logger.logTraj(mdStep = stepsNow,
                            cvValues = _cv_values,
                            cvThetas = _cv_thetas,
                            mmBias = _biasEnergy.value_in_unit(mmunit.kilojoules_per_mole), )
      if self.logger.needToLogBias(currentStep=stepsNow): # log - traj
        self.logger.logBias(mdStep = stepsNow,
                            ssOmega =  np.copy(self._ssomega),
                            mmOmega = self._ssforce.getTabulatedFunction(0).getFunctionParameters(),
                            mmBias = _biasEnergy.value_in_unit(mmunit.kilojoules_per_mole), )
      if stepsNow % self._frequency == 0:                 # well-tempered deposit.
        _specWeightNow = wellTempered(H0=self.biasHeight, Vb=_biasEnergy, DT=self.biasDeltaT)
        _specWeightNow = float(_specWeightNow.value_in_unit(mmunit.kilojoules_per_mole))
        _omegas = _specWeightNow * self.features.map(thetas=_cv_thetas) # zeros if thetas OOB.
        self._deposit(omegas=_omegas, context=simulation.context)
        if np.any(_omegas): # out-of-bounds deposits are silent no-ops and do not count.
          specWeightTotal += _specWeightNow
    # log - final.
    mmOmega = self._ssforce.getTabulatedFunction(0).getFunctionParameters()
    self.logger.logLast(mdStep=int(simulation.currentStep),
                        ssOmega=np.copy(self._ssomega),
                        mmOmega=np.array(mmOmega),
                        temperature=float(self.temperature.value_in_unit(mmunit.kelvin)),
                        biasDeltaT=float(self.biasDeltaT.value_in_unit(mmunit.kelvin)),
                        biasFactor=self.biasFactor,
                        specWeightTotal=float(specWeightTotal))


class _SSMetaDLogger:
  r"""Sparse Spectral Metadynamics (SSMetaD) logger implementation."""

  def __init__(self, biasLogFreq: int | None, trajLogFreq: int | None, saveDirectory: str):
    r"""Create a Sparse Spectral Metadynamics (SSMetaD) logger.

    Parameters
    ----------
    biasLogFreq : int | None
      The interval in time steps at which the CV bias state is logged to `ssmetad_bias.h5` under
      `saveDirectory`. `None` (default) disables the CV bias state log.
    trajLogFreq : int | None
      The interval in time steps at which the CV trajectory is logged to `ssmetad_traj.h5` under
      `saveDirectory`. `None` (default) disables the CV trajectory log.
    saveDirectory : str
      The directory (folder name) to which the SSMetaD data is saved, default `"ssmetad"`.
    """
    if biasLogFreq is not None:
      assert int(biasLogFreq) > 0, f"Illegal non-positive `biasLogFreq={biasLogFreq}`."
    if trajLogFreq is not None:
      assert int(trajLogFreq) > 0, f"Illegal non-positive `trajLogFreq={trajLogFreq}`."
    assert isinstance(saveDirectory, str), f"Illegal `saveDir` type: {type(saveDirectory)}."
    # i/o state.
    self._trajFreq = None if trajLogFreq is None else int(trajLogFreq)
    self._biasFreq = None if biasLogFreq is None else int(biasLogFreq)
    self._saveDir = str(saveDirectory)
    self._trajLog: _utils.io.h5.H5ArrayLogger = None
    self._biasLog: _utils.io.h5.H5ArrayLogger = None
    self._lastLog: _utils.io.h5.H5ArrayLogger = None

  @property
  def trajFreq(self) -> int:
    r"""The interval in time steps at which the CV trajectory is logged. `None` if disabled."""
    return self._trajFreq

  @property
  def biasFreq(self) -> int:
    r"""The interval in time steps at which the CV bias state is logged. `None` if disabled."""
    return self._biasFreq

  @property
  def saveDir(self) -> str:
    r"""The directory (folder name) to which the SSMetaD data is saved."""
    return self._saveDir

  def stepsToLogTraj(self, currentStep: int) -> int:
    r"""The number of time steps from `currentStep` to the next CV trajectory log. `np.inf` if
    disabled."""
    return np.inf if self.trajFreq is None else self.trajFreq - currentStep % self.trajFreq

  def needToLogTraj(self, currentStep: int) -> bool:
    r"""Whether the CV trajectory is logged at `currentStep`."""
    return self.trajFreq is not None and currentStep % self.trajFreq == 0

  def logTraj(self, mdStep: int, cvValues: np.ndarray, cvThetas: np.ndarray, mmBias: float) -> None:
    r"""Append the CV trajectory at `mdStep` to `ssmetad_traj.h5` under `saveDir`.

    Parameters
    ----------
    mdStep : int
      The MD step at which the CV trajectory is logged.
    cvValues : np.ndarray
      The CV values with shape `(numVariables,)`.
    cvThetas : np.ndarray
      The toroidal CV values with shape `(numVariables,)`.
    mmBias : float
      The bias energy reported by the OpenMM bias force, in kJ/mol.
    """
    if self._trajLog is None:
      self._trajLog = _utils.io.h5.H5ArrayLogger(path=os.path.join(self.saveDir, "ssmetad_traj.h5"))
    self._trajLog.append(key="traj_md_step", arr=mdStep)
    self._trajLog.append(key="traj_cv_values", arr=cvValues)
    self._trajLog.append(key="traj_cv_thetas", arr=cvThetas)
    self._trajLog.append(key="traj_vbias_energy_kJpmol", arr=mmBias)

  def stepsToLogBias(self, currentStep: int) -> int:
    r"""The number of time steps from `currentStep` to the next CV bias state log. `np.inf` if
    disabled."""
    return np.inf if self.biasFreq is None else self.biasFreq - currentStep % self.biasFreq

  def needToLogBias(self, currentStep: int) -> bool:
    r"""Whether the CV bias state is logged at `currentStep`."""
    return self.biasFreq is not None and currentStep % self.biasFreq == 0

  def logBias(self, mdStep: int, ssOmega: np.ndarray, mmOmega: np.ndarray, mmBias: float) -> None:
    r"""Append the CV bias state at `mdStep` to `ssmetad_bias.h5` under `saveDir`.

    The bias state is logged *before* the kernel deposit (if any) at `mdStep` is applied.

    Parameters
    ----------
    mdStep : int
      The MD step at which the bias state is logged.
    ssOmega : np.ndarray
      The SSMetaD spectral weights with shape `(numFeatures,)`.
    mmOmega : np.ndarray
      The spectral weights held by the OpenMM bias force with shape `(numFeatures,)`.
    mmBias : float
      The bias energy reported by the OpenMM bias force, in kJ/mol.
    """
    if self._biasLog is None:
      self._biasLog = _utils.io.h5.H5ArrayLogger(path=os.path.join(self.saveDir, "ssmetad_bias.h5"))
    self._biasLog.append(key="bias_md_step", arr=mdStep)
    self._biasLog.append(key="bias_ss_omega", arr=ssOmega)
    self._biasLog.append(key="bias_mm_omega", arr=mmOmega)
    self._biasLog.append(key="bias_vbias_energy_kJpmol", arr=mmBias)

  def logLast(self,
              mdStep: int,
              ssOmega: np.ndarray,
              mmOmega: np.ndarray,
              temperature: float,
              biasDeltaT: float,
              biasFactor: float,
              specWeightTotal: float, ) -> None:
    r"""Write the final SSMetaD checkpoint `ssmetad_final.h5` under `saveDir`.

    Parameters
    ----------
    mdStep : int
      The MD step at which the checkpoint is written.
    ssOmega : np.ndarray
      The SSMetaD spectral weights with shape `(numFeatures,)`.
    mmOmega : np.ndarray
      The spectral weights held by the OpenMM bias force with shape `(numFeatures,)`.
    temperature : float
      The temperature at which the simulation is being run, in K.
    biasDeltaT : float
      The well-tempered temperature parameter :math:`\Delta T`, in K.
    biasFactor : float
      The bias factor :math:`\gamma`.
    specWeightTotal : float
      The total spectral weight :math:`w_{\mathrm{tot}}` deposited during the `step()` call, in
      kJ/mol.
    """
    with _utils.io.h5.H5ArrayLogger(path=os.path.join(self.saveDir, "ssmetad_final.h5")) as lastLog:
      lastLog.append(key="final_md_step", arr=mdStep)
      lastLog.append(key="final_ss_omega", arr=ssOmega)
      lastLog.append(key="final_mm_omega", arr=mmOmega)
      lastLog.append(key="final_temperature_K", arr=temperature)
      lastLog.append(key="final_bias_deltaT_K", arr=biasDeltaT)
      lastLog.append(key="final_bias_factor", arr=biasFactor)
      lastLog.append(key="final_spec_weight_total", arr=specWeightTotal)

  def close(self):
    r"""Close the CV trajectory and bias state logs (if opened)."""
    if self._trajLog is not None: self._trajLog.close()
    if self._biasLog is not None: self._biasLog.close()


SSMetaDRunner = _SSMetaDRunner_Ver0
r"""Sparse Spectral Metadynamics (SSMetaD) runner."""

SSMetaDLogger = _SSMetaDLogger
r"""Sparse Spectral Metadynamics (SSMetaD) logger."""
