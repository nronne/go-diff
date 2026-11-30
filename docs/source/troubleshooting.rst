Pitfalls and troubleshooting
============================

Most issues arise from mismatched configuration between the AGeDi diffusion
model and the GO-Diff wrapper, or from numerical instabilities during early
iterations.

Sampling pitfalls
-----------------

- **All sampled structures are filtered out**

  GO-Diff can use filters defined through ``valid_structure_filters``
  such as ``MinEnergyFilter`` to discard unphysical structures before
  contaminating the search. 

  *Fix*: Change ``valid_structure_filters`` to fit the system you are
  investigating.

- **High-energy structures pollute the dataset**

  ``all_data`` is not just an archive: it sets the annealing temperature
  through ``std(E)``, it is what the ESS is measured on, and — when
  ``dataset_config`` requests ``regressor_data`` — it is what the force-field
  regressor trains on.  A handful of blown-up structures skew all three.  Note
  that ``buffer_filters`` gate only *buffer* membership, so they do not help
  here.

  *Fix*: ``GODiff`` discards anything more than ``energy_window`` eV above the
  best energy found so far, 50 eV by default, before it can reach
  ``all_data``.  "Best so far" means the best energy that was *kept*: the
  window is applied after ``after_potential_filters``, so a spuriously deep
  false minimum that ``MinEnergyFilter`` rejects does not become the reference
  point either.  That ordering matters — a false minimum allowed to set the
  reference would drop the threshold thousands of eV below anything physical
  and discard every real structure from then on.  Narrow the window for a tightly-bound system, widen it if the
  guard is trimming structures you want to keep, or pass ``energy_window=None``
  to switch it off.  Watch ``iteration/n_discarded_energy_window`` in
  TensorBoard: a persistently high count means the model is spending calculator
  calls on structures the run then throws away.

- **ESS target never reached**

  If ``SampleController`` keeps sampling until ``max_N`` is hit without
  reaching ``target_ess``, the Boltzmann weight distribution is very uneven.
  This typically happens when the temperature is too low for the energy spread
  of the current ensemble.

  *Fix*: increase ``target_ess`` or raise ``k`` in ``TemperatureSchedule``
  to start from a higher initial temperature.

- **No valid structures with negative energy**

  The buffer update requires structures with negative energy.  This can fail
  on the very first iteration if the untrained diffusion model generates
  unphysical geometries.

  *Fix*: verify that the template and confinement are set correctly.  Running
  the calculator on a reasonable reference structure beforehand helps confirm
  that the energy scale is as expected.

Temperature and annealing pitfalls
------------------------------------

- **Temperature drops to zero immediately**

  If ``std(E)`` in the first iteration is zero (all structures have identical
  energy), ``T₀ = 0``.  Division by temperature will then produce NaN or
  infinite weights.

  *Fix*: ensure enough structural diversity in the first batch by increasing
  ``initial_N`` in ``SampleController``.

- **Cooling too aggressive**

  Setting ``fast`` close to 0 can collapse the temperature to near-zero in a
  single step, causing the sampler to get stuck.

  *Fix*: values in the range 0.3–0.7 for ``fast`` and 0.8–0.95 for ``slow``
  work well for typical surface-adatom problems.

Training pitfalls
-----------------

- **MomentumConsensusStop triggers immediately**

  If ``min_steps`` is smaller than the Adam warm-up phase, the momentum
  estimate is unreliable and the callback may stop training after only a few
  steps.

  *Fix*: set ``min_steps`` to at least 50–100 steps.  A larger ``patience``
  value also helps.

- **Training produces NaN and the run never recovers**

  Once the loss goes ``nan`` nothing in the default stack notices.
  ``MomentumConsensusStop`` compares against a ``nan`` agreement, and *every*
  comparison against ``nan`` is ``False``, so its stopping condition cannot
  fire.  ``ReduceLROnPlateau`` sees a ``val_loss`` that never improves and
  merely decays the learning rate.  The run trains on garbage until its
  wall-clock limit expires.

  *Fix*: ``GODiff`` installs a ``NaNGuard`` callback by default.  It trips on
  the first non-finite loss, gradient or parameter, stops the stage, and makes
  :meth:`~go_diff.GODiff.run` restore the model from ``last_good_state.pt`` in
  the log directory and retry the same iteration — re-annealing from where the
  failed iteration started.  Evaluated structures are kept across a rollback;
  only the model and the schedules are rewound.  After ``max_nan_retries``
  consecutive failures (3 by default) the run restores the last good model and
  stops cleanly.  ``iteration/nan_rollbacks`` in TensorBoard marks the affected
  iterations.  Pass ``nan_guard=False`` to disable.

  A recurring NaN usually means the learning rate is too high or the buffer
  contains a structure with an extreme energy; lowering ``lr`` in
  ``create_diffusion`` and narrowing ``energy_window`` both help.

- **AdaptiveRefinementStop requires batch size ≥ 4**

  The split-batch gradient agreement cannot be computed when the mini-batch
  contains fewer than 4 graphs.  The callback silently skips these batches.

  *Fix*: use a ``batch_size`` of at least 8, or switch to
  ``MomentumConsensusStop``.

- **AGeDi not installed or wrong branch**

  GO-Diff requires the ``boltzmann-diffusion`` branch of AGeDi.  Using the
  main branch will result in import errors or missing ``create_diffusion``
  arguments.

  *Fix*: follow the installation instructions and verify the correct branch is
  checked out.

TensorBoard / logging pitfalls
--------------------------------

- **No TensorBoard logs appear**

  The ``GODiffLogger`` is only attached if a ``TensorBoardLogger`` is present
  in the Lightning trainer.  ``GODiff.get_trainer()`` sets this up
  automatically; if you build the trainer manually, ensure a
  ``TensorBoardLogger`` is included.

- **Figures not visible in TensorBoard**

  The four analysis figures require ``matplotlib`` and ``seaborn``.  Both are
  listed as project dependencies, but if you are using a minimal virtual
  environment they may need to be installed separately.

GPU / CUDA pitfalls
--------------------

- **CUDA out of memory**

  Large ``batch_size`` combined with a deep PaiNN model can exhaust GPU
  memory.  Reduce ``batch_size`` or the number of message-passing layers in
  the AGeDi model.

- **device mismatch**

  The ``device`` argument to :class:`~go_diff.GODiff` must match the device
  used by the calculator.  Mixing CPU and CUDA tensors will raise runtime
  errors.
