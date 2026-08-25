"""Core GO-Diff optimisation loop."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Protocol, runtime_checkable
from copy import deepcopy
from dataclasses import replace

import numpy as np
import torch
from numpy.typing import ArrayLike

from ase import Atoms
from ase.constraints import FixAtoms
from ase.calculators.singlepoint import SinglePointCalculator as SPC
from ase.io import write, Trajectory

# AGeDi
from agedi import create_dataset, create_trainer, train, sample

# GO-Diff
from .filter import (
    Filter,
    MinEnergyFilter,
    MaxEnergyFilter,
    MinDistFilter,
    FiniteFilter,
    EnergyWindowFilter,
)
from go_diff.controllers import (
    TemperatureSchedule,
    SampleController,
    BufferController,
    MomentumConsensusStop,
    FlopsAndTimingCallback,
    NoveltySchedule,
    NoveltySelector,
    NoveltyWeighting,
    NaNGuard,
    model_is_finite,
)
from go_diff.utils import boltzmann_weights, effective_sample_size
from .logger import GODiffLogger


# ---------------------------------------------------------------------------
# Protocol definitions
# ---------------------------------------------------------------------------

@runtime_checkable
class Calculator(Protocol):
    """Minimal interface expected of an ASE-compatible energy/force calculator."""

    def get_potential_energy(self) -> float: ...
    def get_forces(self) -> np.ndarray: ...


@runtime_checkable
class DiffusionModel(Protocol):
    """Minimal interface expected of an AGeDi diffusion model."""

    def to(self, device: str) -> "DiffusionModel": ...


@runtime_checkable
class TrainingController(Protocol):
    """Minimal interface expected of a Lightning training-stop callback."""

    def set_logger(self, logger: object) -> None: ...


class GODiff:
    """Gradient-Optimised Diffusion model for atomic structure search.

    Implements an iterative training procedure with adaptive temperature
    annealing.  At each iteration:

    1. **Sample** candidate structures from the current diffusion model.
    2. **Evaluate** their energies and forces with the provided calculator.
    3. **Build a replay buffer** using Boltzmann-weighted prioritised sampling.
    4. **Retrain** the diffusion model on the buffer until the training
       controller signals convergence.
    5. **Update the temperature** schedule for the next iteration.

    Parameters
    ----------
    calculator : Calculator
        ASE-compatible calculator used to evaluate potential energies and
        forces (must implement :class:`Calculator`).
    diffusion : DiffusionModel
        Diffusion model created with :func:`agedi.create_diffusion` (must
        implement :class:`DiffusionModel`).
    temperature_schedule : TemperatureSchedule
        Controls the annealing temperature.  Defaults to
        ``TemperatureSchedule()``.
    sample_controller : SampleController
        Decides when enough structures have been collected per iteration.
        Defaults to ``SampleController()``.
    buffer_controller : BufferController
        Controls the replay buffer size.  Defaults to ``BufferController()``.
    training_controller : TrainingController
        Decides when to stop training each iteration (must implement
        :class:`TrainingController`).  Defaults to
        ``MomentumConsensusStop()``.
    sample_config : dict
        Keyword arguments forwarded to :func:`agedi.sample`.  Common keys:
        ``template``, ``atomic_numbers``, ``ForceFieldGuidanceConfig``.
    dataset_config : dict
        Keyword arguments forwarded to :func:`agedi.create_dataset`.  Common
        keys: ``mask``, ``confinement``, ``regressor_data``.
    batch_size : int
        Currently inert (see ``max_steps_per_loop``).  Default: 32.
    max_steps_per_loop : int
        Currently inert: kept for backwards-compatible construction, but
        training length per iteration is controlled entirely by
        ``training_controller`` (e.g. :class:`~go_diff.controllers.
        MomentumConsensusStop`) together with the trainer's ``max_time``.
        The epoch cap this and ``batch_size`` used to compute was applied to
        ``trainer.fit_loop.max_epochs`` by a line that had been commented
        out, so both arguments had no effect; the dead computation was
        removed rather than the arguments, to avoid breaking existing
        callers. Default: 500.
    seed_structures : list of ase.Atoms or None, optional
        Structures to seed the initial buffer and dataset.  If provided, these are evaluated
        with the calculator and added to ``all_data`` and no sampling is performed on the
        first iteration.  Defaults to ``None`` (empty initial dataset).
    after_sample_filters : list of Filter, optional
        Sequence of callables ``(atoms: Atoms) -> bool`` applied right after
        sampling and **before** energy/force evaluation.  Only structures
        passing every filter are forwarded to the calculator.  Defaults to
        ``[MinDistFilter(1.0)]``, which replicates the former hard-coded
        ``check_min_dist`` call.  Pass ``[]`` to disable pre-evaluation
        filtering.
    after_potential_filters : list of Filter or None, optional
        Sequence of callables ``(atoms: Atoms) -> bool`` applied right after
        energy/force evaluation to discard physically unreasonable structures.
        Discarded structures are never added to ``all_data`` or the buffer.
        Defaults to ``None`` (no filtering).  Pass
        ``[MinEnergyFilter(-500.0)]`` to replicate the former
        ``GODiff(min_E=-500.0)`` behaviour.

        These run alongside the built-in intake guards described under
        ``energy_window``, never instead of them: adding filters here cannot
        switch the guards off.
    energy_window : float or None, optional
        Width, in eV, of the acceptance window around the best energy found so
        far.  A structure whose energy exceeds ``best + energy_window`` is
        discarded outright: it never reaches ``all_data``, the buffer,
        ``all_data.traj``, or the regressor.

        This matters because ``all_data`` is not merely an archive.  It sets
        the annealing temperature through ``std(E)``, it is what the ESS is
        measured on, and — when ``dataset_config`` requests
        ``regressor_data`` — it is what the force-field regressor trains on,
        which in turn is what :attr:`novelty_selector` picks candidates by.  A
        handful of blown-up structures skew all four.  The default
        ``buffer_filters`` gate only *buffer* membership, so without this
        window the junk still does all of that damage.

        The threshold is adaptive rather than absolute: it tightens by itself
        as the search finds better minima, so it needs no advance knowledge of
        the system's energy scale.  "Best so far" means the best energy that
        was *kept* — the minimum over :attr:`all_data` — not the best ever
        evaluated.  The difference matters when *after_potential_filters*
        contains something like ``MinEnergyFilter(-500.0)``: a calculator's
        spuriously deep false minimum is rejected by that filter and, because
        it was rejected, never moves the window either.  Were it allowed to,
        the threshold would drop thousands of eV below anything physical and
        every real structure would be discarded from then on.

        Implemented as an :class:`~go_diff.filter.EnergyWindowFilter` stored
        on :attr:`energy_window_filter` and applied after
        *after_potential_filters*, together with a
        :class:`~go_diff.filter.FiniteFilter` applied before them that drops
        ``nan``/``inf`` energies and forces.  ``None`` disables both guards.
        Default: 50.0.
    novelty_selector : NoveltySelector or None, optional
        Enables oversample-then-select.  Instead of evaluating every structure
        the diffusion model produces, each iteration generates a large
        candidate pool (1000 by default) and hands the calculator only the
        candidates that are low in predicted energy and dissimilar both to the
        replay buffer and to each other, until the ESS target is met.  The
        ESS target itself is untouched — this changes *which* structures are
        evaluated, not how many.

        Requires an AGeDi build with :mod:`agedi.diffusion.novelty`; predicted
        energies additionally require a model trained with a force-field
        regressor, and selection falls back to novelty alone without one.

        Skipped on iteration 0, where the score model is untrained and its
        features carry no information about structural similarity — the same
        reason novelty *guidance* is suppressed there.  ``None`` (the default)
        keeps the plain sample-and-evaluate loop.
    novelty_archive : NoveltyArchive or None, optional
        A persistent, deduplicated ``novelty_reference`` set, used instead of
        the live buffer when ``novelty_guidance`` is configured. The buffer
        is rebuilt by weighted reservoir sampling every iteration and can
        lose track of a region it already explored once that region's
        structures age out — the archive instead keeps every sufficiently
        distinct structure ever accepted (in the current score model's
        feature space) and never forgets one. Grown by one iteration's worth
        of new finds each time :meth:`sample_stage` runs. ``None`` (the
        default) falls back to the buffer, the original behaviour.
    buffer_filters : list of Filter, optional
        Sequence of callables ``(atoms: Atoms) -> bool`` applied when
        rebuilding the buffer from ``all_data``.  A structure from
        ``all_data`` is included in the buffer candidate pool only when
        **all** filters return ``True``.  Defaults to
        ``[MaxEnergyFilter(0.0)]``, which restricts the buffer to structures
        with negative energy — reproducing the historical silent ``e < 0.0``
        filter.  Use an empty list (``[]``) to disable buffer-level filtering.
    buffer_weighting : NoveltyWeighting or None, optional
        Density-of-states correction to the weights the replay buffer is
        drawn with (see :meth:`draw_weights`).  Plain Boltzmann-weighted
        prioritised sampling gives a basin a buffer share set by how often
        it happened to be *sampled*, not by how much Boltzmann mass it
        holds; a basin found only a handful of times gets ~0 slots, stops
        being trained on, and is never proposed again.  This corrects for
        that by dividing each structure's Boltzmann weight by a Gaussian
        kernel density estimate of its neighbourhood in the score model's
        feature space, so degenerate or under-sampled basins keep a share of
        the buffer proportional to their true Boltzmann mass instead of
        their sample count.  ``None`` (the default) keeps plain Boltzmann
        weighting, unchanged.  Features are recomputed from
        :meth:`featurise` every call, since they are only meaningful for the
        current score model generation; when features are unavailable
        (older AGeDi builds without :mod:`agedi.diffusion.novelty`), this
        falls back to plain Boltzmann weights with a one-time warning.
    novelty_in_loss : bool
        Whether :meth:`get_properties` (and therefore the training loss) uses
        :attr:`buffer_weighting`'s corrected weights instead of plain
        Boltzmann weights.  Correcting only the buffer draw is not enough to
        preserve a mode on its own: the weighted loss still multiplies
        under-sampled buffer members by ``exp(-dE/T)`` and effectively zeroes
        their gradient.  Both the buffer draw and the loss need the
        correction for a degenerate basin to survive the anneal.  Has no
        effect when :attr:`buffer_weighting` is ``None``.  Default: ``False``.
    nan_guard : bool
        Install a :class:`~go_diff.controllers.NaNGuard` training callback and
        act on it.  Without it, a run whose loss goes ``nan`` never stops:
        :class:`~go_diff.controllers.MomentumConsensusStop` compares against a
        ``nan`` agreement, and every such comparison is ``False``, so its
        stopping condition cannot fire.  The run then trains on garbage until
        its wall-clock limit expires.  With the guard on, :meth:`run` restores
        the model from the last known-good state and retries the iteration.
        Default: ``True``.
    max_nan_retries : int
        How many consecutive times :meth:`run` will roll back and retry an
        iteration whose training went non-finite.  Once exhausted, the run
        restores the last good model, saves it, and stops cleanly rather than
        burning the remaining wall-clock budget.  Default: 3.
    device : str
        Device passed to the trainer / sampler.  Default: ``"cuda"``.
    """

    def __init__(
        self,
        calculator: Calculator,
        diffusion: DiffusionModel,
        temperature_schedule: TemperatureSchedule | None = None,
        sample_controller: SampleController | None = None,
        buffer_controller: BufferController | None = None,
        training_controller: TrainingController | None = None,
        novelty_schedule: "NoveltySchedule | None" = None,
        novelty_selector: "NoveltySelector | None" = None,
        novelty_archive: "NoveltyArchive | None" = None,
        buffer_weighting: "NoveltyWeighting | None" = None,
        novelty_in_loss: bool = False,
        sample_config: dict | None = None,
        dataset_config: dict | None = None,
        trainer_config: dict | None = None,
        batch_size: int = 32,
        sample_batch_size: int = 16,
        max_steps_per_loop: int = 500,
        seed_structures: list | None = None,
        after_sample_filters: list[Filter] | None = None,
        after_potential_filters: list[Filter] | None = None,
        valid_structure_filters: list[Filter] | None = None,
        buffer_filters: list[Filter] | None = None,
        energy_window: float | None = 50.0,
        nan_guard: bool = True,
        max_nan_retries: int = 3,
        device: str = "cuda",
    ) -> None:
        self.calculator = calculator
        self.diffusion = diffusion
        self.temperature_schedule = temperature_schedule or TemperatureSchedule()
        self.sample_controller = sample_controller or SampleController()
        self.training_controller = training_controller or MomentumConsensusStop()
        self.buffer_controller = buffer_controller or BufferController()
        # Optional: ramps novelty guidance up as the temperature anneals.
        # None keeps whatever fixed guidance sample_config specifies.
        self.novelty_schedule = novelty_schedule
        # Optional: oversample a candidate pool and evaluate only the best,
        # most dissimilar members of it.  None keeps the plain loop.
        self.novelty_selector = novelty_selector
        # Optional: a persistent, deduplicated novelty_reference set that
        # never forgets a structural family, unlike the buffer (which is
        # rebuilt by reservoir sampling every iteration).  None falls back
        # to the buffer, the original default.
        self.novelty_archive = novelty_archive
        # Optional: density-of-states correction to the buffer's draw
        # weights, and optionally to the training weights too.
        self.buffer_weighting = buffer_weighting
        self.novelty_in_loss = novelty_in_loss
        # Set once draw_weights has warned about missing features, so the
        # run does not spam the log on every subsequent call.
        self._weighting_fallback_warned = False

        self.sample_config: dict = sample_config or {}
        self.dataset_config: dict = dataset_config or {}
        self.trainer_config: dict = trainer_config or {}

        self.batch_size: int = batch_size
        self.sample_batch_size: int = sample_batch_size
        self.max_steps_per_loop: int = max_steps_per_loop
        self.seed_structures: list[Atoms] | None = seed_structures
        self.after_sample_filters: list[Filter] = (
            after_sample_filters if after_sample_filters is not None else [MinDistFilter(1.0)]
        )
        
        self.after_potential_filters: list[Filter] | None = after_potential_filters
        if valid_structure_filters is not None:
            import warnings
            warnings.warn(
                "Passing valid_structure_filters to the GODiff constructor is deprecated and will be removed in a future release. "
                "Please apply these filters manually in the sample_stage method instead.",
                DeprecationWarning,
            )
            self.after_potential_filters = valid_structure_filters
            

            
        self.buffer_filters: list[Filter] = (
            buffer_filters if buffer_filters is not None else [MaxEnergyFilter(0.0)]
        )

        # Intake guards.  Kept as their own passes rather than as entries in
        # after_potential_filters: that list is combined with all(), which
        # short-circuits, so a guard living inside it could be skipped, and
        # adding filters of your own could silently switch the guards off.
        # See _apply_after_potential_filters for the order they run in and
        # why the energy window runs last.
        self.energy_window_filter: EnergyWindowFilter | None = (
            EnergyWindowFilter(energy_window) if energy_window is not None else None
        )
        self._finite_filter: FiniteFilter | None = (
            FiniteFilter() if energy_window is not None else None
        )
        # Number of structures the guards dropped, reset per iteration by
        # sample_stage and accumulated across every collection round in it.
        self._n_guard_discarded: int = 0

        self.nan_guard_enabled: bool = nan_guard
        self.max_nan_retries: int = int(max_nan_retries)
        self._nan_guard: NaNGuard | None = None

        self.device: str = device

        self._godiff_logger: GODiffLogger | None = None
        self._flops_timing_cb: FlopsAndTimingCallback | None = None
        self.trainer: object | None = None

        # Last known-good model weights plus the run bookkeeping that goes
        # with them; see _save_safe_state / _restore_safe_state.
        self._safe_state_path: Path | None = None
        self._safe_state: dict | None = None

        self.buffer: list[Atoms] = []
        self.all_data: list[Atoms] = []

    # ------------------------------------------------------------------
    # Trainer setup
    # ------------------------------------------------------------------

    def _get_trainer(self, max_time_hours: float = 64) -> None:
        """Create and store a PyTorch Lightning trainer.

        Parameters
        ----------
        max_time_hours : float
            Maximum wall-clock training time in hours passed to
            :func:`agedi.create_trainer`.  Default: 64.
        """
        self._flops_timing_cb = FlopsAndTimingCallback()

        callbacks = [
            self.training_controller,
            self._flops_timing_cb,
        ]

        if self.nan_guard_enabled:
            self._nan_guard = NaNGuard()
            callbacks.append(self._nan_guard)

        self.trainer = create_trainer(
            max_time={"hours": max_time_hours},
            extra_callbacks=callbacks,
            **self.trainer_config,
        )

    # ------------------------------------------------------------------
    # Sampling & evaluation
    # ------------------------------------------------------------------

    def sample(
        self,
        exclude_keys: set[str] | None = None,
        n_samples: int | None = None,
        batch_size: int | None = None,
    ) -> list[Atoms]:
        """Sample structures from the current diffusion model.

        Uses :attr:`sample_config` as keyword arguments forwarded to
        :func:`agedi.sample`.  When a ``"template"`` is present the template
        atoms are frozen via :class:`ase.constraints.FixAtoms`.

        Parameters
        ----------
        exclude_keys : set of str or None
            Keys to temporarily omit from :attr:`sample_config` for this call.
            Useful for suppressing optional guidance on the first iteration.
        n_samples : int or None
            Number of structures to generate, overriding the ``"n_samples"``
            key of :attr:`sample_config` (which itself defaults to
            :attr:`sample_batch_size`).
        batch_size : int or None
            Structures per diffusion forward pass, overriding any
            ``"batch_size"`` in :attr:`sample_config`.  Bounded by GPU memory
            and independent of *n_samples*, over which :func:`agedi.sample`
            loops internally.

        Returns
        -------
        list of ase.Atoms
            Sampled structures.
        """
        config = dict(self.sample_config)
        if exclude_keys:
            for key in exclude_keys:
                config.pop(key, None)
        if batch_size is not None:
            config["batch_size"] = batch_size
        requested = config.pop("n_samples", self.sample_batch_size)
        n_samples = requested if n_samples is None else n_samples

        # Novelty guidance repels samples from what has already been found.
        # Default the reference set to novelty_archive when one is
        # configured (a persistent, deduplicated set that never forgets a
        # structural family), else the current buffer -- and re-supply it on
        # every call: AGeDi featurises it with the *current* score model, and
        # those features are meaningless across retrainings.
        if config.get("novelty_guidance") is not None:
            default_reference = (
                self.novelty_archive.get_reference()
                if self.novelty_archive is not None
                else self.buffer
            )
            config.setdefault("novelty_reference", default_reference)

            # Ramp the repulsion up as the run anneals.  dataclasses.replace
            # returns a copy, so the caller's sample_config is never mutated
            # and the schedule stays the single source of truth for guidance.
            if self.novelty_schedule is not None:
                guidance = self.novelty_schedule.get_guidance(
                    self.temperature_schedule
                )
                config["novelty_guidance"] = replace(
                    config["novelty_guidance"], guidance=guidance
                )

                # Stagnation-triggered schedules (NoveltyGuidanceSchedule)
                # drive target_displacement under auto-calibration instead
                # of a literal guidance float -- see its docstring for why.
                # Duck-typed rather than an isinstance check, so a
                # NoveltySchedule (no such method) is completely unaffected.
                get_target_displacement = getattr(
                    self.novelty_schedule, "get_target_displacement", None
                )
                if get_target_displacement is not None:
                    best_so_far = (
                        float(min(a.get_potential_energy() for a in self.all_data))
                        if self.all_data
                        else None
                    )
                    target_displacement = get_target_displacement(best_so_far)
                    if target_displacement is None:
                        config["novelty_guidance"] = replace(
                            config["novelty_guidance"], guidance=0.0
                        )
                    else:
                        config["novelty_guidance"] = replace(
                            config["novelty_guidance"],
                            guidance=None,
                            target_displacement=target_displacement,
                        )

        print("sample config:", config)
        atoms_list = sample(self.diffusion, n_samples=n_samples, **config)

        template = config.get("template")
        if template is not None:
            template_len = len(template)
            for atoms in atoms_list:
                atoms.set_constraint(
                    FixAtoms(
                        mask=[atom.index < template_len for atom in atoms]
                    )
                )

        return atoms_list

    def evaluate(
        self,
        atoms_list: list[Atoms],
        iteration: int | None = None,
    ) -> list[Atoms]:
        """Evaluate energies and forces for a list of structures in-place.

        Each structure's calculator is replaced with a
        :class:`~ase.calculators.singlepoint.SinglePointCalculator` that
        stores the computed energy and forces so they can be retrieved later
        without re-running the (potentially expensive) calculator.

        Parameters
        ----------
        atoms_list : list of ase.Atoms
            Structures to evaluate.
        iteration : int or None
            If provided, stored as the calculator name for bookkeeping.

        Returns
        -------
        list of ase.Atoms
            The same structures with updated calculators.
        """
        for atoms in atoms_list:
            atoms.calc = self.calculator
            e = atoms.get_potential_energy()
            f = atoms.get_forces(apply_constraint=False)
            atoms.calc = SPC(atoms, energy=e, forces=f)
            if iteration is not None:
                atoms.calc.name = f"Iteration{iteration}"

        return atoms_list

    # ------------------------------------------------------------------
    # Candidate featurisation & energy prediction
    # ------------------------------------------------------------------

    def _feature_cutoff(self) -> float:
        """Neighbour-list cutoff (Å) to featurise candidates with.

        Prefers the selector's explicit setting, then the cutoff the sampler
        was configured with, so features are built on the same graphs the
        structures were generated on.

        Returns
        -------
        float
        """
        if self.novelty_selector is not None and self.novelty_selector.cutoff is not None:
            return float(self.novelty_selector.cutoff)
        return float(self.sample_config.get("cutoff", 6.0))

    def featurise(self, structures: list[Atoms]) -> np.ndarray | None:
        """Compute one feature vector per structure with the score model.

        Delegates to AGeDi's
        :meth:`~agedi.diffusion.novelty.FeatureArchive.from_structures`, so
        selection and novelty guidance share one feature space.

        .. warning::

           Features live in the score model's activation space and are only
           comparable within one model generation.  Recompute them after every
           retraining rather than caching across iterations.

        Parameters
        ----------
        structures : list of ase.Atoms

        Returns
        -------
        np.ndarray or None
            Unit-norm features of shape ``(len(structures), n_features)``, or
            ``None`` when *structures* is empty.
        """
        if not structures:
            return None

        # Imported lazily: novelty lives in newer AGeDi builds only, and
        # GO-Diff must stay importable without it.
        from agedi.diffusion.novelty import FeatureArchive

        selector = self.novelty_selector or NoveltySelector()
        archive = FeatureArchive.from_structures(
            self.diffusion.score_model,
            structures,
            cutoff=self._feature_cutoff(),
            batch_size=selector.feature_batch_size,
            pool=selector.pool,
            fully_connected=getattr(self.diffusion, "fully_connected", False),
        )
        return archive.features.detach().cpu().numpy()

    def predict_energies(self, structures: list[Atoms]) -> np.ndarray | None:
        """Predict energies for *structures* with the diffusion regressor.

        Parameters
        ----------
        structures : list of ase.Atoms

        Returns
        -------
        np.ndarray or None
            Predicted energies of shape ``(len(structures),)``, or ``None``
            when the model carries no regressor or the selector has predicted
            energies switched off.  A ``None`` here is not an error: selection
            simply falls back to novelty alone.
        """
        if not structures:
            return None
        selector = self.novelty_selector
        if selector is not None and not selector.use_predicted_energy:
            return None
        if getattr(self.diffusion, "regressor_model", None) is None:
            return None

        from agedi import predict

        batch_size = selector.feature_batch_size if selector is not None else 64
        predicted = predict(
            self.diffusion,
            structures,
            batch_size=batch_size,
            cutoff=self._feature_cutoff(),
        )
        # predict() returns fresh Atoms objects in input order; only the
        # energies are wanted, and they map back positionally.
        return np.array(
            [atoms.get_potential_energy() for atoms in predicted], dtype=float
        )

    # ------------------------------------------------------------------
    # Boltzmann weighting helpers
    # ------------------------------------------------------------------

    def compute_weights(self, data: list[Atoms]) -> np.ndarray:
        """Compute Boltzmann importance weights for a set of structures.

        Weights are normalised so that their sum equals ``len(data)``.
        Uses the current temperature from :attr:`temperature_schedule`.

        Parameters
        ----------
        data : list of ase.Atoms
            Structures with energies already attached.

        Returns
        -------
        np.ndarray of float, shape ``(len(data),)``
            Boltzmann importance weights, summing to ``len(data)``.
        """
        temperature = self.temperature_schedule.get_temperature()
        energies = np.array([atoms.get_potential_energy() for atoms in data])
        return boltzmann_weights(energies, temperature)

    def compute_ess(self, data: list[Atoms]) -> float:
        """Compute the Effective Sample Size (ESS) for a set of structures.

        Parameters
        ----------
        data : list of ase.Atoms
            Structures with energies attached.

        Returns
        -------
        float
            The ESS (between 1 and len(data)).
        """
        temperature = self.temperature_schedule.get_temperature()
        energies = np.array([atoms.get_potential_energy() for atoms in data])
        return effective_sample_size(energies, temperature)

    def draw_weights(self, data: list[Atoms]) -> np.ndarray:
        """Compute the weights *data* should be drawn/trained on.

        Plain :meth:`compute_weights` when :attr:`buffer_weighting` is
        ``None``.  Otherwise, features are recomputed from :meth:`featurise`
        — never cached, since they live in the current score model's
        activation space and are meaningless across retrainings — and
        :attr:`buffer_weighting` applies its density-of-states correction
        over *this* pool.

        Falls back to plain Boltzmann weights, with a one-time warning, when
        features are unavailable: either *data* is empty, or the running
        AGeDi build lacks :mod:`agedi.diffusion.novelty` (an
        :class:`ImportError` from :meth:`featurise`).  This keeps GO-Diff
        importable and runnable without that module, as it is today.

        Unlike :meth:`compute_weights`, this method's output must **not** be
        used to measure agreement with the Boltzmann target — it is what the
        buffer and, optionally, the loss are actually drawn on, and
        :meth:`compute_weights`/:meth:`compute_ess` stay the plain Boltzmann
        measurement of that.

        Parameters
        ----------
        data : list of ase.Atoms
            Structures with energies already attached.

        Returns
        -------
        np.ndarray of float, shape ``(len(data),)``
            Importance weights, summing to ``len(data)``.
        """
        if self.buffer_weighting is None:
            return self.compute_weights(data)

        try:
            features = self.featurise(data)
        except ImportError:
            features = None

        if features is None:
            if not self._weighting_fallback_warned:
                import warnings
                warnings.warn(
                    "buffer_weighting requires structure features, which are "
                    "unavailable (empty data, or an AGeDi build without "
                    "agedi.diffusion.novelty); falling back to plain "
                    "Boltzmann weights.",
                    stacklevel=2,
                )
                self._weighting_fallback_warned = True
            return self.compute_weights(data)

        temperature = self.temperature_schedule.get_temperature()
        energies = np.array([atoms.get_potential_energy() for atoms in data])
        return self.buffer_weighting.weights(features, energies, temperature)

    def get_properties(
        self,
        atoms_list: list[Atoms],
    ) -> list[dict]:
        """Compute training weights, energies, and forces for each structure.

        Weights are plain Boltzmann weights, unless :attr:`novelty_in_loss`
        is set and :attr:`buffer_weighting` is configured, in which case they
        carry its density-of-states correction (see :meth:`draw_weights`).

        Parameters
        ----------
        atoms_list : list of ase.Atoms
            Structures with energies and forces already computed.

        Returns
        -------
        list of dict
            Each dict contains ``'weight'`` (float), ``'energy'`` (float),
            and ``'forces'`` (np.ndarray).
        """
        energies = np.array(
            [atoms.get_potential_energy() for atoms in atoms_list]
        )
        forces = [
            atoms.get_forces(apply_constraint=False) for atoms in atoms_list
        ]
        # novelty_in_loss carries buffer_weighting's density-of-states
        # correction into the training weights; otherwise plain Boltzmann.
        weights = (
            self.draw_weights(atoms_list)
            if self.novelty_in_loss
            else self.compute_weights(atoms_list)
        )

        return [
            {"weight": float(w), "energy": float(e), "forces": f}
            for w, e, f in zip(weights, energies, forces)
        ]

    # ------------------------------------------------------------------
    # Trajectory I/O
    # ------------------------------------------------------------------

    def save_trajectory(
        self,
        atoms_list: list[Atoms],
        path: str | Path | None = None,
        writer: object | None = None,
    ) -> None:
        """Save structures (sorted by energy) to a trajectory file.

        At least one of *path* or *writer* must be provided.

        Parameters
        ----------
        atoms_list : list of ase.Atoms
            Structures to save.
        path : str or Path or None
            If provided, write the trajectory to this file path using
            :func:`ase.io.write`.
        writer : ase.io.Trajectory or None
            If provided, append each structure to this open trajectory writer.
        """
        if path is None and writer is None:
            raise ValueError("Either path or writer must be provided.")


        energies = [atoms.get_potential_energy() for atoms in atoms_list]
        traj = [deepcopy(atoms) for atoms in atoms_list]
        argsort = np.argsort(energies)
        traj = [traj[i] for i in argsort]

        if writer is not None:
            for atoms in traj:
                writer.write(atoms)

        if path is not None:
            write(str(path), traj)

    # ------------------------------------------------------------------
    # Buffer management
    # ------------------------------------------------------------------

    def _apply_after_sample_filters(self, data: list[Atoms]) -> list[Atoms]:
        """Apply :attr:`after_sample_filters` to *data* and return survivors.

        Called right after sampling and before energy/force evaluation.
        When :attr:`after_sample_filters` is empty, all structures are returned
        unchanged.  Otherwise a structure is kept only when **every** filter
        returns ``True``.

        Parameters
        ----------
        data : list of ase.Atoms

        Returns
        -------
        list of ase.Atoms
        """
        if not self.after_sample_filters:
            return data
        return [
            atoms for atoms in data
            if all(f(atoms) for f in self.after_sample_filters)
        ]

    def _apply_after_potential_filters(self, data: list[Atoms]) -> list[Atoms]:
        """Filter *data* right after evaluation, before it can reach ``all_data``.

        Three passes, in this order:

        1. :class:`~go_diff.filter.FiniteFilter` drops ``nan``/``inf`` energies
           and forces.  One of those would otherwise turn the whole batch's
           Boltzmann weights, its ESS, and the temperature update into ``nan``.
        2. :attr:`after_potential_filters`, the user's own filters, combined
           with ``all()`` as before.
        3. :class:`~go_diff.filter.EnergyWindowFilter` rejects whatever sits
           more than ``energy_window`` eV above the best energy found so far.

        The window runs **last**, and its running minimum is folded from the
        survivors of passes 1 and 2 only.  This ordering is the whole point:
        a filter like ``MinEnergyFilter(-500.0)`` exists to reject a
        calculator's spuriously deep false minima, and if such a structure
        were allowed to set the window's reference point it would drag the
        threshold thousands of eV below anything physical and reject every
        real structure from then on.  Measuring against the best *kept* energy
        keeps the invariant that the window's ``best`` equals ``min(E)`` over
        :attr:`all_data`.

        Because the window is a separate pass rather than an entry in
        :attr:`after_potential_filters`, ``all()``'s short-circuiting cannot
        skip it, and adding filters of your own can never switch it off — only
        ``energy_window=None`` does that.

        Increments :attr:`_n_guard_discarded` by the number of structures the
        two built-in guards rejected; structures rejected by the user's own
        filters are not counted.

        Parameters
        ----------
        data : list of ase.Atoms

        Returns
        -------
        list of ase.Atoms
        """
        if not data:
            return data

        n_before = len(data)

        if self._finite_filter is not None:
            data = [atoms for atoms in data if self._finite_filter(atoms)]
        n_non_finite = n_before - len(data)

        if self.after_potential_filters:
            data = [
                atoms for atoms in data
                if all(f(atoms) for f in self.after_potential_filters)
            ]

        n_outside_window = 0
        window = self.energy_window_filter
        if window is not None and data:
            # Fold the whole surviving batch in before rejecting any of it, so
            # a new record low found inside this batch also tightens the
            # window applied to its siblings and the outcome does not depend
            # on the order the batch happens to arrive in.
            window.update([atoms.get_potential_energy() for atoms in data])
            n_kept_before_window = len(data)
            data = [atoms for atoms in data if window(atoms)]
            n_outside_window = n_kept_before_window - len(data)

        self._n_guard_discarded += n_non_finite + n_outside_window
        return data

    def update_buffer(self) -> None:
        """Rebuild :attr:`buffer` via prioritised sampling.

        :attr:`buffer_filters` are applied to :attr:`all_data` to obtain the
        candidate pool; structures rejected by any filter are excluded.  When
        fewer candidates than the current buffer size are available, all
        candidates are used.  Otherwise a stochastic prioritised subset is
        selected via reservoir-style key-based sorting, drawn on
        :meth:`draw_weights` — plain Boltzmann weights, or
        :attr:`buffer_weighting`'s density-of-states correction when one is
        configured.
        """
        # Apply buffer-level filters to the full accumulated dataset
        if self.buffer_filters:
            valid_data = [
                atoms for atoms in self.all_data
                if all(f(atoms) for f in self.buffer_filters)
            ]
        else:
            valid_data = self.all_data

        if not valid_data:
            print(
                "No valid structures at "
                f"T={self.temperature_schedule.temperature}"
            )
            self.buffer = []
            return

        if len(valid_data) <= self.buffer_controller.get_buffer_size():
            print(
                f"Not enough data, using all {len(valid_data)} valid structures."
            )
            self.buffer = valid_data
            return

        if self.temperature_schedule.temperature is None:
            # No calibrated temperature yet -- e.g. a rollback restored the
            # state saved before iteration 0 ever completed a training
            # stage (_save_safe_state(iteration=0) captures temperature=None
            # by construction). There is nothing to weight the pool by in
            # that case, so fall back to a uniform random subset rather than
            # crashing on draw_weights -> get_temperature().
            buffer_size = self.buffer_controller.get_buffer_size()
            print(
                "No temperature set yet; drawing a uniform random subset of "
                f"{buffer_size} from {len(valid_data)} valid structures."
            )
            indices = np.random.choice(
                len(valid_data), size=buffer_size, replace=False
            )
            self.buffer = [valid_data[i] for i in indices]
            return

        weights = self.draw_weights(valid_data)
        # Stochastic prioritised sampling: reservoir key trick
        keys = np.random.uniform(size=len(valid_data)) ** (1.0 / weights)
        sorter = np.argsort(keys)[::-1]
        self.buffer = [valid_data[i] for i in sorter[: self.buffer_controller.get_buffer_size()]]

    # ------------------------------------------------------------------
    # Candidate collection
    # ------------------------------------------------------------------

    def _collect_direct(
        self,
        iteration: int,
        current_temperature: float | None,
        exclude_keys: set[str] | None,
    ) -> tuple[list[Atoms], dict[str, float]]:
        """Sample and evaluate in lockstep until the ESS target is met.

        Every structure the diffusion model produces is handed to the
        calculator.  This is the original GO-Diff loop, used whenever no
        :class:`~go_diff.controllers.NoveltySelector` is configured.

        Parameters
        ----------
        iteration : int
            Current outer-loop iteration index.
        current_temperature : float or None
            Temperature to evaluate the ESS at; ``None`` on the first
            iteration.
        exclude_keys : set of str or None
            Keys to omit from :attr:`sample_config`.

        Returns
        -------
        tuple of (list of ase.Atoms, dict)
            The accepted structures and a dict of wall-clock timings.
        """
        iteration_data: list[Atoms] = []
        sampling_wall_s = 0.0
        evaluation_wall_s = 0.0

        while self.sample_controller.continue_sampling(
            [a.get_potential_energy() for a in iteration_data],
            current_temperature,
        ):
            t0 = time.perf_counter()
            new_samples = self.sample(exclude_keys=exclude_keys)
            sampling_wall_s += time.perf_counter() - t0
            new_samples = self._apply_after_sample_filters(new_samples)

            t0 = time.perf_counter()
            new_samples = self.evaluate(new_samples, iteration=iteration)
            evaluation_wall_s += time.perf_counter() - t0

            new_samples = self._apply_after_potential_filters(new_samples)
            iteration_data.extend(new_samples)

        return iteration_data, dict(
            sampling_wall_s=sampling_wall_s,
            evaluation_wall_s=evaluation_wall_s,
            selection_wall_s=0.0,
            n_candidates=float(len(iteration_data)),
        )

    def _collect_by_selection(
        self,
        iteration: int,
        current_temperature: float | None,
        exclude_keys: set[str] | None,
    ) -> tuple[list[Atoms], dict[str, float]]:
        """Oversample a candidate pool, then evaluate only the best picks.

        The pool is generated and featurised once, which is what makes this
        affordable: the calculator sees only what the ESS target requires,
        while the selector chooses those few from a thousand.  Selection
        rounds continue until :attr:`sample_controller` is satisfied, with
        every pick joining the reference set so later rounds stay away from
        structures this iteration has already spent a calculator call on.

        Parameters
        ----------
        iteration : int
            Current outer-loop iteration index.
        current_temperature : float or None
            Temperature to evaluate the ESS at.
        exclude_keys : set of str or None
            Keys to omit from :attr:`sample_config`.

        Returns
        -------
        tuple of (list of ase.Atoms, dict)
            The accepted structures and a dict of wall-clock timings.
        """
        selector = self.novelty_selector
        iteration_data: list[Atoms] = []
        sampling_wall_s = 0.0
        evaluation_wall_s = 0.0
        selection_wall_s = 0.0
        n_candidates = 0

        pool: list[Atoms] = []
        pool_features: np.ndarray | None = None
        pool_energies: np.ndarray | None = None
        refills = 0

        # The buffer holds what the run has already found; picks are appended
        # as they are made so a batch never doubles up on one basin.
        t0 = time.perf_counter()
        reference_features = self.featurise(self.buffer)
        selection_wall_s += time.perf_counter() - t0

        while self.sample_controller.continue_sampling(
            [a.get_potential_energy() for a in iteration_data],
            current_temperature,
        ):
            if not pool:
                if refills > selector.max_refills:
                    print(
                        f"Candidate pool exhausted after {refills} refills; "
                        f"stopping with {len(iteration_data)} structures."
                    )
                    break
                refills += 1

                t0 = time.perf_counter()
                candidates = self.sample(
                    exclude_keys=exclude_keys,
                    n_samples=selector.n_candidates,
                    batch_size=selector.candidate_batch_size,
                )
                sampling_wall_s += time.perf_counter() - t0

                candidates = self._apply_after_sample_filters(candidates)
                n_candidates += len(candidates)
                if not candidates:
                    print(
                        f"All {selector.n_candidates} candidates were rejected "
                        "by the after-sample filters."
                    )
                    continue

                t0 = time.perf_counter()
                pool = candidates
                pool_features = self.featurise(pool)
                pool_energies = self.predict_energies(pool)
                selection_wall_s += time.perf_counter() - t0

            # Never select more than max_N would let us keep.
            room = self.sample_controller.max_N - len(iteration_data)
            k = max(1, min(self.sample_batch_size, room))

            t0 = time.perf_counter()
            picked = selector.select(
                pool_features,
                k,
                reference_features=reference_features,
                candidate_energies=pool_energies,
            )
            selection_wall_s += time.perf_counter() - t0

            new_samples = [pool[i] for i in picked]
            picked_features = pool_features[picked]
            reference_features = (
                picked_features
                if reference_features is None
                else np.concatenate([reference_features, picked_features])
            )

            # Drop the picks from the pool: they are about to be evaluated,
            # and a structure is only worth one calculator call.
            keep = np.setdiff1d(np.arange(len(pool)), picked)
            pool = [pool[i] for i in keep]
            pool_features = pool_features[keep]
            if pool_energies is not None:
                pool_energies = pool_energies[keep]

            t0 = time.perf_counter()
            new_samples = self.evaluate(new_samples, iteration=iteration)
            evaluation_wall_s += time.perf_counter() - t0

            new_samples = self._apply_after_potential_filters(new_samples)
            iteration_data.extend(new_samples)

        return iteration_data, dict(
            sampling_wall_s=sampling_wall_s,
            evaluation_wall_s=evaluation_wall_s,
            selection_wall_s=selection_wall_s,
            n_candidates=float(n_candidates),
        )

    # ------------------------------------------------------------------
    # Stage methods
    # ------------------------------------------------------------------

    def sample_stage(
        self,
        iteration: int,
        data_writer: object,
        logdir: Path,
        exclude_sample_keys: set[str] | None = None,
    ) -> dict:
        """Run one sampling-and-evaluation stage.

        Collects structures until :attr:`sample_controller` is satisfied —
        either by evaluating everything the model samples, or, when a
        :class:`~go_diff.controllers.NoveltySelector` is configured, by
        evaluating only the best picks from a large candidate pool — then
        filters unphysical structures, updates the temperature, and rebuilds
        the replay buffer.

        Parameters
        ----------
        iteration : int
            Current outer-loop iteration index (used for logging and file
            naming).
        data_writer : ase.io.Trajectory
            Open trajectory writer for all accumulated structures.
        logdir : pathlib.Path
            Directory for per-iteration trajectory files.
        exclude_sample_keys : set of str or None
            Keys to omit from :attr:`sample_config` for this stage (passed
            through to :meth:`sample`).

        Returns
        -------
        dict
            Keys: ``temperature``, ``new_energies``, ``new_forces``,
            ``all_energies``, ``all_forces``, ``buffer_energies``,
            ``buffer_forces``, ``ess``, ``sampling_wall_s``,
            ``evaluation_wall_s``, ``selection_wall_s``, ``n_candidates``,
            ``n_discarded_energy_window``.
        """
        current_temperature = self.temperature_schedule.temperature
        self._n_guard_discarded = 0

        if iteration == 0 and self.seed_structures is not None:
            t0 = time.perf_counter()
            new_samples = self.evaluate(self.seed_structures, iteration=iteration)
            evaluation_wall_s = time.perf_counter() - t0

            iteration_data = self._apply_after_potential_filters(new_samples)
            timings = dict(
                sampling_wall_s=0.0,
                evaluation_wall_s=evaluation_wall_s,
                selection_wall_s=0.0,
                n_candidates=float(len(iteration_data)),
            )

        # Selection needs a score model that has been trained at least once:
        # on iteration 0 its features say nothing about structural similarity.
        elif self.novelty_selector is not None and iteration > 0:
            iteration_data, timings = self._collect_by_selection(
                iteration, current_temperature, exclude_sample_keys
            )
        else:
            iteration_data, timings = self._collect_direct(
                iteration, current_temperature, exclude_sample_keys
            )

        if self._n_guard_discarded:
            best = (
                self.energy_window_filter.best
                if self.energy_window_filter is not None
                else float("nan")
            )
            print(
                f"Energy guard discarded {self._n_guard_discarded} structure(s) "
                f"this iteration (kept: E <= {best:.3f} + "
                f"{self.energy_window_filter.window:.1f} eV)."
            )

        # Save this iteration's structures
        name = f"{current_temperature:.3f}" if current_temperature is not None else "initial"
        self.save_trajectory(
            iteration_data,
            path=str(logdir / f"iteration_data_T{name}.traj"),
            writer=data_writer,
        )

        # Compute ESS *before* updating the temperature
        ess: float | None = None
        if current_temperature is not None and len(iteration_data) > 0:
            ess = self.compute_ess(iteration_data)

        # Update temperature based on this iteration's energies. best_so_far
        # covers all_data (pre-extend) plus this iteration's new structures,
        # so a reheat-enabled schedule sees whether *this* iteration improved
        # on everything found before it.
        if iteration_data:
            new_energies = [a.get_potential_energy() for a in iteration_data]
            prior_energies = [a.get_potential_energy() for a in self.all_data]
            all_energies_so_far = prior_energies + new_energies
            best_so_far = (
                float(min(all_energies_so_far)) if all_energies_so_far else None
            )
            self.temperature_schedule.next(new_energies, best_so_far=best_so_far)

        # Accumulate global dataset
        self.all_data.extend(iteration_data)

        # Grow the persistent novelty archive with this iteration's finds,
        # if one is configured -- one iteration behind the buffer/all_data,
        # same as everything else that updates here.
        if self.novelty_archive is not None and iteration_data:
            self.novelty_archive.update(iteration_data, self.featurise)

        # Adapt buffer size and rebuild buffer
        if self.all_data:
            # Only call update_adaptive_buffer_size after temperature is set
            if self.temperature_schedule.temperature is not None:
                self.buffer_controller.update_buffer_size(
                    [a.get_potential_energy() for a in self.all_data],
                    self.temperature_schedule.temperature
                )
        self.update_buffer()

        # Save buffer
        if self.buffer:
            t_str = f"{self.temperature_schedule.temperature:.2f}"
            self.save_trajectory(
                self.buffer,
                path=str(logdir / f"buffer_T{t_str}.traj"),
            )

        # Extract arrays for the stage_info dict
        new_energies = (
            np.array([a.get_potential_energy() for a in iteration_data])
            if iteration_data else np.array([])
        )
        new_forces = (
            [a.get_forces(apply_constraint=False) for a in iteration_data]
            if iteration_data else []
        )
        all_energies = (
            np.array([a.get_potential_energy() for a in self.all_data])
            if self.all_data else np.array([])
        )
        all_forces = (
            [a.get_forces(apply_constraint=False) for a in self.all_data]
            if self.all_data else []
        )
        buffer_energies = (
            np.array([a.get_potential_energy() for a in self.buffer])
            if self.buffer else np.array([])
        )
        buffer_forces = (
            [a.get_forces(apply_constraint=False) for a in self.buffer]
            if self.buffer else []
        )

        stage_info = dict(
            temperature=self.temperature_schedule.temperature,
            new_energies=new_energies,
            new_forces=new_forces,
            all_energies=all_energies,
            all_forces=all_forces,
            buffer_energies=buffer_energies,
            buffer_forces=buffer_forces,
            ess=ess,
            n_discarded_energy_window=self._n_guard_discarded,
            **timings,
        )
        return stage_info

    def train_diffusion_stage(self) -> None:
        """Train the diffusion model on the current replay buffer.

        Training length is controlled entirely by the ``training_controller``
        callback (e.g. :class:`~go_diff.controllers.MomentumConsensusStop`)
        together with the trainer's own ``max_time``; there is no separate
        epoch cap here. ``batch_size``/``max_steps_per_loop`` used to compute
        one, but the line that applied it to
        ``trainer.fit_loop.max_epochs`` was dead code (commented out), so the
        computation had no effect and has been removed. If a hard epoch cap
        is wanted again, add it back explicitly via ``trainer_config``.
        """
        temperature = self.temperature_schedule.get_temperature()
        print(f"\n=== Training Diffusion Model at T={temperature:.4f} ===")

        buffer_props = self.get_properties(self.buffer)

        dataset_config = dict(self.dataset_config)
        # Inject live all_data reference for regressor training if requested.
        if "regressor_data" in dataset_config:
            dataset_config["regressor_data"] = self.all_data

        dataset = create_dataset(
            self.buffer, properties=buffer_props, **dataset_config
        )
        train(self.diffusion, dataset, self.trainer)

        # Save checkpoint — but never write a poisoned model over the
        # temperature-named checkpoint.  run() is about to roll this stage
        # back, and the checkpoint on disk should still be the last usable one.
        if self.training_went_nonfinite():
            print(
                "Skipping the checkpoint for this stage: training produced "
                "non-finite values."
            )
        else:
            ckpt_path = str(
                Path(self.trainer.log_dir) / f"diffusion_model_T{temperature:.2f}.ckpt"
            )
            self.trainer.save_checkpoint(ckpt_path)
            print(f"Saved diffusion model checkpoint to {ckpt_path}")

        #ensure diffusion model stays on the correct device after training
        self.diffusion.to(self.device)

    # ------------------------------------------------------------------
    # NaN detection & rollback
    # ------------------------------------------------------------------

    def training_went_nonfinite(self) -> bool:
        """Whether the last training stage produced ``nan`` or ``inf``.

        Combines the two detectors: the :class:`~go_diff.controllers.NaNGuard`
        callback, which trips on a non-finite loss or gradient during
        training, and a direct sweep of the model's parameters, which catches
        a model that went bad through a path the callback's hooks do not see.

        Returns
        -------
        bool
            ``False`` when the guard is disabled via ``nan_guard=False``.
        """
        if not self.nan_guard_enabled:
            return False
        if self._nan_guard is not None and self._nan_guard.triggered:
            return True
        return not model_is_finite(self.diffusion)

    def _nonfinite_reason(self) -> str:
        """Human-readable description of why the last stage was rejected."""
        if self._nan_guard is not None and self._nan_guard.reason:
            return self._nan_guard.reason
        return "model parameters are non-finite after training"

    def _save_safe_state(self, iteration: int) -> None:
        """Record the current model and run bookkeeping as the rollback point.

        Only the model weights are persisted.  Lightning re-runs
        ``configure_optimizers`` on every ``trainer.fit`` call, so Adam's
        moments and the LR scheduler are already rebuilt from scratch at each
        GO-Diff iteration and cannot carry ``nan`` across one — the weights
        are the only thing that survives to be restored.

        A plain ``torch.save`` of the state dict is used rather than
        ``trainer.save_checkpoint`` because it also works *before* the first
        ``fit``, which is what gives iteration 0 something to fall back to.

        Parameters
        ----------
        iteration : int
            Outer-loop index this state belongs to; recorded for logging.
        """
        if self._safe_state_path is not None:
            torch.save(self.diffusion.state_dict(), self._safe_state_path)

        self._safe_state = dict(
            temperature=self.temperature_schedule.temperature,
            temperature_history=list(self.temperature_schedule.history),
            buffer_size=self.buffer_controller.get_buffer_size(),
            iteration=iteration,
            n_data=len(self.all_data),
        )

    def _restore_safe_state(self) -> None:
        """Roll the model and schedules back to the last :meth:`_save_safe_state`.

        :attr:`all_data` is deliberately **not** rolled back.  Those are
        completed calculator calls — the most expensive thing the run owns —
        and the intake guards already keep non-finite energies out of them.
        What is restored is the model, plus the temperature and buffer size,
        so the retried iteration re-anneals from where the failed one started
        instead of inheriting its annealing step.

        The random state is deliberately left alone: a retry that replayed the
        same sampling would simply reproduce the same failure.
        """
        if self._safe_state is None:
            print("No safe state recorded yet; nothing to restore.")
            return

        if self._safe_state_path is not None and self._safe_state_path.exists():
            state_dict = torch.load(
                self._safe_state_path, map_location=self.device
            )
            self.diffusion.load_state_dict(state_dict)
            self.diffusion.to(self.device)

        # Defensive: Lightning normally rebuilds the optimiser each fit, but if
        # a build ever reuses it, its Adam moments would still hold the nan.
        for optimizer in (getattr(self.trainer, "optimizers", None) or []):
            optimizer.state.clear()

        if self._nan_guard is not None:
            self._nan_guard.reset()

        self.temperature_schedule.temperature = self._safe_state["temperature"]
        self.temperature_schedule.history = list(
            self._safe_state["temperature_history"]
        )
        self.buffer_controller.set_buffer_size(self._safe_state["buffer_size"])
        self.update_buffer()

        print(
            "Restored the model and schedules from the state saved at "
            f"iteration {self._safe_state['iteration']} "
            f"(T={self._safe_state['temperature']}, "
            f"buffer size {self._safe_state['buffer_size']}); "
            f"{len(self.all_data)} evaluated structures kept."
        )

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(
        self,
        max_time_hours: float = 64,
        max_iterations: int = 100,
    ) -> str:
        """Run the complete GO-Diff training procedure.

        Iterates over sampling and training stages, annealing the temperature
        after each iteration, until *max_iterations* is reached or the
        wall-clock limit is hit.

        When :attr:`nan_guard_enabled` is set and a training stage produces
        ``nan`` or ``inf``, that stage is discarded: the model and the
        temperature/buffer schedules are restored from the last known-good
        state and the same iteration is retried, up to
        :attr:`max_nan_retries` consecutive times.  Evaluated structures are
        kept across a rollback.  Once the retries are exhausted the run
        restores the last good model and stops, rather than spending the rest
        of its wall-clock budget training on garbage.

        Parameters
        ----------
        max_time_hours : float
            Maximum total wall-clock time (hours) for the trainer.  Default: 64.
        max_iterations : int
            Maximum number of outer-loop iterations.  Default: 100.

        Returns
        -------
        str
            Path to the final saved model checkpoint.
        """
        self._get_trainer(max_time_hours)

        logdir = Path(self.trainer.log_dir)
        logdir.mkdir(parents=True, exist_ok=True)

        self._godiff_logger = GODiffLogger(self.trainer.logger.experiment)
        self.training_controller.set_logger(self._godiff_logger)
        self._flops_timing_cb.set_logger(self._godiff_logger)

        data_writer = Trajectory(str(logdir / "all_data.traj"), mode="w")

        # Rollback anchor.  Saved before the loop so that a NaN in the very
        # first training stage still has somewhere to fall back to.
        self._safe_state_path = logdir / "last_good_state.pt"
        self._save_safe_state(iteration=0)

        # Disable force-field guidance on the first iteration (cold start)
        # by passing a temporary config without ForceFieldGuidanceConfig.
        ffg_config = self.sample_config.get("ForceFieldGuidanceConfig")
        novelty_config = self.sample_config.get("novelty_guidance")

        i = 0
        nan_retries = 0
        while i < max_iterations:
            print(f"\n{'='*50}\nSTAGE {i}\n{'='*50}")

            t_iter_start = time.perf_counter()
            # Suppress optional guidance on the first (cold-start) iteration.
            exclude = set()
            if i == 0 and ffg_config is not None:
                exclude.add("ForceFieldGuidanceConfig")
            # On iteration 0 the buffer is empty, so there is nothing to repel
            # from and the score model is untrained — its features carry no
            # information about structural similarity.
            if i == 0 and novelty_config is not None:
                exclude.add("novelty_guidance")
            stage_info = self.sample_stage(
                i, data_writer, logdir, exclude_sample_keys=exclude or None
            )

            temperature = self.temperature_schedule.temperature
            print(
                f"Current temperature: {temperature}, "
                f"Buffer size: {len(self.buffer)}, "
                f"Total data size: {len(self.all_data)}"
            )

            if len(self.buffer) == 0:
                print(f"Warning: Empty buffer at T={temperature}, skipping training.")
                if self._godiff_logger is not None:
                    self._godiff_logger.log_iteration(
                        i,
                        **stage_info,
                        iteration_wall_s=time.perf_counter() - t_iter_start,
                    )
                i += 1
                continue


            t_train_start = time.perf_counter()
            self._flops_timing_cb.reset()
            self.train_diffusion_stage()
            training_wall_s = time.perf_counter() - t_train_start
            iteration_wall_s = time.perf_counter() - t_iter_start

            if self.training_went_nonfinite():
                reason = self._nonfinite_reason()
                nan_retries += 1
                give_up = nan_retries > self.max_nan_retries

                print(
                    f"\nTraining went non-finite at iteration {i}: {reason}."
                )
                if give_up:
                    print(
                        f"That is {nan_retries} consecutive failures "
                        f"(max_nan_retries={self.max_nan_retries}). Restoring "
                        "the last good model and stopping the run."
                    )
                else:
                    print(
                        "Rolling back to the last good state and retrying "
                        f"this iteration ({nan_retries}/{self.max_nan_retries})."
                    )

                if self._godiff_logger is not None:
                    self._godiff_logger.log_iteration(
                        i,
                        **stage_info,
                        training_wall_s=training_wall_s,
                        iteration_wall_s=iteration_wall_s,
                        nan_rollbacks=nan_retries,
                    )

                self._restore_safe_state()

                if give_up:
                    break
                # Retry the *same* iteration index: the restore undid this
                # iteration's annealing step, so the retry re-samples from the
                # healthy model at the temperature it started from.
                continue

            nan_retries = 0
            self._save_safe_state(iteration=i)

            if self._godiff_logger is not None:
                self._godiff_logger.log_iteration(
                    i,
                    **stage_info,
                    training_wall_s=training_wall_s,
                    iteration_wall_s=iteration_wall_s,
                    nan_rollbacks=0,
                )

            i += 1

        print("\nTraining completed.")

        final_ckpt = str(logdir / "final_model.ckpt")
        self.trainer.save_checkpoint(final_ckpt)
        print(f"Final model saved to: {final_ckpt}")

        return final_ckpt
