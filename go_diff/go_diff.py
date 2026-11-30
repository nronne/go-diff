"""Core GO-Diff optimisation loop."""

from __future__ import annotations

import sys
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
from ase.optimize import BFGS, FIRE, LBFGS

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
    BufferWeightingSchedule,
    BufferEvictionSchedule,
    ForcefieldGuidanceSchedule,
    NaNGuard,
    model_is_finite,
)
from go_diff.reporter import Reporter
from go_diff.run_report import RunReport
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


# agedi.inpaint() has no template/formula/n_atoms/atomic_numbers/positions/
# cell/pbc/novelty_guidance/novelty_reference parameters -- forwarding
# sample_config to it blindly would raise TypeError.  Only these keys mean
# the same thing to both agedi.sample() and agedi.inpaint().
_INPAINT_FORWARDABLE_SAMPLE_KEYS = frozenset(
    {"confinement", "ff_guidance", "cutoff", "eps", "property", "sampler", "sampler_kwargs"}
)


def _is_nonfinite_sampling_error(exc: BaseException) -> bool:
    """Whether *exc* is AGeDi's own non-finite-sampling ``RuntimeError``.

    AGeDi has no dedicated exception class for a diverging reverse
    trajectory -- it raises a bare ``RuntimeError`` from two call sites:
    ``novelty_guidance_step`` ("Non-finite gradient from the novelty
    guidance potential...") and the sampler base's post-step position check
    ("Non-finite atom positions detected after ..."). Both messages start
    with "Non-finite", which is what this checks, rather than matching
    either message verbatim, so it catches both without being tied to
    AGeDi's exact wording. Every *other* bare ``RuntimeError`` raised
    elsewhere in AGeDi (a missing compiled kernel, a conservative_forces
    misconfiguration, ...) does not start with "Non-finite", so this stays
    specific to the diverging-trajectory failure class it exists to recover
    from -- run() re-raises anything that does not match.
    """
    return isinstance(exc, RuntimeError) and str(exc).startswith("Non-finite")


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
        ``template``, ``atomic_numbers``, ``ff_guidance``.
    dataset_config : dict
        Keyword arguments forwarded to :func:`agedi.create_dataset`.  Common
        keys: ``mask``, ``confinement``, ``regressor_data``.
    relax_config : dict or None
        Keyword arguments forwarded to :func:`agedi.relax` (requires AGeDi
        >= 1.5.0 and a ``diffusion`` trained with ``force_field=True``).
        ``None`` (the default) leaves relaxation off; any dict -- including
        an empty one -- turns it on and is forwarded as-is, with ``fmax``
        (default ``0.05``) and ``steps`` (default ``200``) filled in only if
        absent.  ``batch_size`` mirrors whatever batch size the triggering
        :meth:`sample` call used unless set explicitly here.  ``confinement``
        similarly mirrors ``sample_config["confinement"]`` unless set
        explicitly here, so the force field clamps z-positions back into the
        same box the diffusion model was confined to -- otherwise a relaxed
        structure can drift outside that box and fail
        :func:`agedi.create_dataset`'s confinement check on the next
        training round.  Relaxation runs inside :meth:`sample`, immediately
        after the template ``FixAtoms`` constraint is applied and before the
        structures are returned, so its wall time is folded into the
        caller's sampling timing rather than tracked separately.
    inpaint_config : dict or None
        Enable sourcing some of each :meth:`sample` call's structures from
        :func:`agedi.inpaint` (requires AGeDi >= 1.5.0) instead of de-novo
        diffusion, by regenerating a small region of a replay-buffer
        structure rather than generating from pure noise.  ``None`` (the
        default) leaves inpainting off; any dict -- including an empty one
        -- turns it on.  go-diff resolves its own keys with ``setdefault``
        and forwards everything else in the dict straight to
        :func:`agedi.inpaint`:

        * ``portion`` (default ``0.5``) -- fraction of each sampling call's
          structures produced by inpainting rather than de-novo sampling.
          Parents are drawn uniformly at random, with replacement, from
          :attr:`buffer`.  Forced to ``0`` whenever the buffer is empty (e.g.
          iteration 0), so those calls fall back to pure de-novo sampling
          with no special-casing needed elsewhere; if the buffer is
          non-empty but none of its structures have enough free (non-fixed)
          atoms to inpaint, the whole inpainting share is likewise made up
          with de-novo samples instead.
        * ``fraction`` (default ``0.20``) -- share of a parent's non-fixed
          atoms regenerated; forwarded to :func:`agedi.inpaint` as-is.
        * ``contiguous`` (default ``True``) -- regenerate one
          spatially-connected cluster rather than scattered atoms; forwarded
          as-is.
        * ``t_start`` (default ``(0.4, 0.8)``) -- how far back into the noise
          the regenerated region starts, in AGeDi's ``(0, 1]``, where ``1.0``
          is a full de-novo regeneration of that region.  A ``(low, high)``
          tuple is resolved to one ``rng.uniform(low, high)`` draw per call,
          so the amount of rearrangement varies naturally across an
          iteration; a plain float pins it and is forwarded unchanged.
        * ``scale_steps`` (default ``True``) -- when no explicit ``steps`` is
          given, pass ``steps = round(base_steps * t_start)`` (``base_steps``
          being ``sample_config["steps"]`` or AGeDi's own default of 500) so
          the inpainted trajectory keeps the same step size as a de-novo one
          while integrating over a shorter interval, costing proportionally
          less.  Has no effect when ``steps`` is set explicitly.

        A configured ``sample_config["template"]`` is honoured automatically:
        its atoms are excluded from the region :func:`agedi.inpaint` can
        select (they carry ``FixAtoms`` on every buffer structure) and are
        additionally passed as ``freeze=`` for bit-exact preservation, since
        :func:`agedi.inpaint` does not itself honour ``FixAtoms``. Only
        ``confinement``, ``ff_guidance``, ``cutoff``, ``eps``, ``property``,
        ``sampler`` and ``sampler_kwargs`` are picked out of
        :attr:`sample_config` for forwarding -- :func:`agedi.inpaint` has no
        ``template``/``formula``/``novelty_guidance``/``novelty_reference``
        parameters and would raise ``TypeError`` if these were forwarded
        blindly.  ``batch_size`` mirrors the triggering :meth:`sample` call,
        as with :attr:`relax_config`.
    relax_first_iteration : bool
        Whether :attr:`relax_config`'s force-field relaxation also applies
        to iteration 0's samples.  Iteration 0 goes to the calculator before
        the model has trained on this system, so its regressor is either
        transferred from another run or untrained.  ``False`` skips the
        relaxation for that iteration only; requires ``relax_config``.
        Default: ``True``.
    calculator_relax : dict or None
        Relax every structure on the target :attr:`calculator` (a local
        minimisation, like a GA or basin-hopping baseline does) before it
        enters ``all_data``, instead of evaluating it as a single point.
        Not to be confused with :attr:`relax_config`, which relaxes on the
        diffusion model's learned force field; normally paired with
        ``relax_config=None``.  Keys: ``optimizer`` (``"BFGS"``,
        ``"LBFGS"`` or ``"FIRE"``; default ``"BFGS"``), ``fmax`` (eV/Å,
        default ``0.05``) and ``steps`` (default ``200``); unknown keys
        raise.  One relaxation costs many calculator calls, so
        ``len(all_data)`` no longer counts them: every structure carries
        ``info["n_calc_calls"]`` (its own relaxation) and
        ``info["n_calc_calls_cumulative"]`` (the running total, including
        structures discarded afterwards).  Relaxations ending in non-finite
        energy/forces are dropped.  Pair with
        :class:`~go_diff.filter.ConfinementFilter` for a confined system,
        since relaxation can move atoms out of the box.  ``None`` (the
        default) keeps single-point evaluation.
    weighted_loss : bool
        Whether the diffusion (score) loss weights each buffer structure by
        its Boltzmann (or, with ``novelty_in_loss``, density-corrected)
        weight.  The buffer itself is already drawn by Boltzmann-weighted
        sampling, so the default applies that factor twice; ``False`` gives
        every buffer structure weight 1.0, so the score model learns the
        buffer's own distribution.  The buffer draw, temperature schedule
        and ESS are unchanged.  Default: ``True``.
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
        candidates that are low in predicted energy and dissimilar both to
        what the run has already found — :attr:`novelty_archive` when one is
        configured, else the live :attr:`buffer` — and to each other, until
        the ESS target is met.  The ESS target itself is untouched — this
        changes *which* structures are evaluated, not how many.

        Requires an AGeDi build with :mod:`agedi.diffusion.novelty`; predicted
        energies additionally require a model trained with a force-field
        regressor, and selection falls back to novelty alone without one.

        Skipped on iteration 0, where the score model is untrained and its
        features carry no information about structural similarity — the same
        reason novelty *guidance* is suppressed there.  ``None`` (the default)
        keeps the plain sample-and-evaluate loop.
    novelty_archive : NoveltyArchive or None, optional
        A persistent, deduplicated reference set. When configured, it is the
        default reference for *both* ``novelty_guidance`` and
        :attr:`novelty_selector` — see :meth:`_novelty_reference_structures`
        — used instead of the live buffer. The buffer is rebuilt by
        weighted reservoir sampling every iteration and can lose track of a
        region it already explored once that region's structures age out —
        the archive instead keeps every sufficiently distinct structure ever
        accepted (in the current score model's feature space) and never
        forgets one. Grown by one iteration's worth of new finds each time
        :meth:`sample_stage` runs. ``None`` (the default) falls back to the
        buffer, the original behaviour.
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
    buffer_weighting_schedule : BufferWeightingSchedule or None, optional
        Escalate :attr:`buffer_weighting`'s ``alpha`` while the search is
        stuck, relax it back to baseline the moment it isn't -- see
        :class:`~go_diff.controllers.weighting.BufferWeightingSchedule` for
        the full mechanism.  ``None`` (the default) leaves ``alpha`` fixed
        at whatever :attr:`buffer_weighting` was configured with.  Requires
        :attr:`buffer_weighting` to be set; raises ``ValueError`` otherwise.
    buffer_eviction_schedule : BufferEvictionSchedule or None, optional
        Hard-exclude the most crowded ("already discovered") fraction of
        :meth:`update_buffer`'s candidate pool while the search is stuck,
        relaxing back to no eviction the moment it isn't -- see
        :class:`~go_diff.controllers.weighting.BufferEvictionSchedule` for
        the full mechanism.  Complementary to, and independent of,
        :attr:`buffer_weighting_schedule`: that one softly protects rare
        structures already in the buffer, this one removes the
        over-represented ones from eligibility outright.  ``None`` (the
        default) disables eviction.  Does not require :attr:`buffer_weighting`
        to be set -- it resolves its own feature-space bandwidth.
    forcefield_guidance_schedule : ForcefieldGuidanceSchedule or None, optional
        Escalate force-field guidance's ``guidance`` scale while the search
        is stuck, relaxing back to ``0.0`` the moment it isn't -- see
        :class:`~go_diff.controllers.ForcefieldGuidanceSchedule` for the
        full mechanism.  Requires ``sample_config["ff_guidance"]`` to be a
        :class:`~agedi.diffusion.ForcefieldGuidanceConfig`; its ``guidance``
        is overwritten every call, so set any other field (``zeta``,
        ``max_step_size``, ``max_extra_steps``) there instead.  ``None``
        (the default) leaves ``ff_guidance.guidance`` fixed at whatever
        :attr:`sample_config` specifies.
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

    _RELAX_OPTIMIZERS = {"BFGS": BFGS, "LBFGS": LBFGS, "FIRE": FIRE}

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
        buffer_weighting_schedule: "BufferWeightingSchedule | None" = None,
        buffer_eviction_schedule: "BufferEvictionSchedule | None" = None,
        forcefield_guidance_schedule: "ForcefieldGuidanceSchedule | None" = None,
        novelty_in_loss: bool = False,
        sample_config: dict | None = None,
        dataset_config: dict | None = None,
        trainer_config: dict | None = None,
        relax_config: dict | None = None,
        inpaint_config: dict | None = None,
        relax_first_iteration: bool = True,
        calculator_relax: dict | None = None,
        weighted_loss: bool = True,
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
        checkpoint_every: int | None = 3,
        device: str = "cuda",
        reporter: Reporter | None = None,
    ) -> None:
        self.reporter = reporter or Reporter()
        self.calculator = calculator
        self.diffusion = diffusion
        self.temperature_schedule = temperature_schedule or TemperatureSchedule()
        self.sample_controller = sample_controller or SampleController()
        self.training_controller = training_controller or MomentumConsensusStop()
        self.buffer_controller = buffer_controller or BufferController()

        # Every controller that can print gets the same reporter, so the
        # whole run's console output shares one prefix style and one flush
        # discipline instead of each controller falling back to its own
        # module-level default.
        for controller in (
            self.temperature_schedule,
            self.sample_controller,
            self.training_controller,
            novelty_schedule,
            novelty_selector,
            buffer_weighting_schedule,
            buffer_eviction_schedule,
            forcefield_guidance_schedule,
        ):
            set_reporter = getattr(controller, "set_reporter", None)
            if set_reporter is not None:
                set_reporter(self.reporter)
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
        # Optional: escalate buffer_weighting.alpha while the search is
        # stuck, relax it back to baseline the moment it isn't. Requires
        # buffer_weighting -- there is nothing for it to drive otherwise.
        if buffer_weighting_schedule is not None and buffer_weighting is None:
            raise ValueError(
                "buffer_weighting_schedule requires buffer_weighting to be "
                "configured; there is no NoveltyWeighting.alpha for it to "
                "escalate."
            )
        self.buffer_weighting_schedule = buffer_weighting_schedule
        # Optional: hard-exclude the most crowded fraction of update_buffer's
        # candidate pool while stuck. Independent of buffer_weighting -- it
        # resolves its own bandwidth, so it does not require that to be set.
        self.buffer_eviction_schedule = buffer_eviction_schedule
        # Optional: escalate ff_guidance's guidance scale while stuck, relax
        # back to 0.0 the moment it isn't. A no-op whenever sample_config
        # has no "ff_guidance" -- see sample()'s guidance block.
        self.forcefield_guidance_schedule = forcefield_guidance_schedule
        self.novelty_in_loss = novelty_in_loss
        # Set once draw_weights has warned about missing features, so the
        # run does not spam the log on every subsequent call.
        self._weighting_fallback_warned = False
        # Set once update_buffer has warned about missing features for
        # eviction, mirroring _weighting_fallback_warned above.
        self._eviction_fallback_warned = False

        self.sample_config: dict = sample_config or {}
        self.dataset_config: dict = dataset_config or {}
        self.trainer_config: dict = trainer_config or {}
        # None (default) keeps relaxation off; any dict -- {} included --
        # turns it on.  Kept as a separate flag rather than checking
        # `bool(self.relax_config)` so an explicitly empty dict still enables
        # relaxation with go-diff's own fmax/steps defaults.
        self.relax_enabled: bool = relax_config is not None
        self.relax_config: dict = dict(relax_config) if relax_config is not None else {}
        # Same on/off convention as relax_config: None disables inpainting,
        # any dict (including {}) enables it with go-diff's own defaults.
        self.inpaint_enabled: bool = inpaint_config is not None
        self.inpaint_config: dict = (
            dict(inpaint_config) if inpaint_config is not None else {}
        )
        # Number of structures inpaint() supplied this iteration, reset per
        # iteration by sample_stage and accumulated across every collection
        # round in it -- mirrors _n_guard_discarded's bookkeeping pattern.
        self._n_inpainted: int = 0

        if not relax_first_iteration and not self.relax_enabled:
            raise ValueError(
                "relax_first_iteration=False requires relax_config: there is "
                "no relaxation to skip otherwise."
            )
        self.relax_first_iteration: bool = relax_first_iteration

        # Relaxation on the target calculator, see the class docstring.
        self.calculator_relax: dict | None = None
        if calculator_relax is not None:
            options = dict(calculator_relax)
            optimizer = options.pop("optimizer", "BFGS")
            if optimizer not in self._RELAX_OPTIMIZERS:
                raise ValueError(
                    f"unknown optimizer {optimizer!r}; expected one of "
                    f"{sorted(self._RELAX_OPTIMIZERS)}"
                )
            fmax = float(options.pop("fmax", 0.05))
            steps = int(options.pop("steps", 200))
            if options:
                raise TypeError(f"unknown calculator_relax keys: {sorted(options)}")
            self.calculator_relax = dict(optimizer=optimizer, fmax=fmax, steps=steps)
        # Running total of calculator calls made by calculator relaxation.
        self.n_calc_calls: int = 0

        self.weighted_loss: bool = weighted_loss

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

        # Write iter_{i:04d}/model.ckpt only when i % checkpoint_every == 0
        # (iteration 0 is therefore always kept), so a run can be resumed or
        # transferred from any kept temperature, spread evenly across the
        # anneal, without keeping (and paying to write) a checkpoint every
        # single iteration. 0 or None disables the per-iteration checkpoint
        # entirely -- last_good_state.pt, AGeDi's own checkpoints/, and
        # final_model.ckpt still cover the "most recent model" case.
        self.checkpoint_every: int | None = (
            int(checkpoint_every) if checkpoint_every else None
        )

        self.device: str = device

        self._godiff_logger: GODiffLogger | None = None
        self._run_report: RunReport | None = None
        self._flops_timing_cb: FlopsAndTimingCallback | None = None
        self.trainer: object | None = None

        # Last known-good model weights plus the run bookkeeping that goes
        # with them; see _save_safe_state / _restore_safe_state.
        self._safe_state_path: Path | None = None
        self._safe_state: dict | None = None

        self.buffer: list[Atoms] = []
        self.all_data: list[Atoms] = []

        # Resolved novelty guidance / target_displacement from the most
        # recent sample() call; see sample()'s body for how they are set.
        self._last_novelty_guidance: float | None = None
        self._last_target_displacement: float | None = None
        # buffer_weighting.alpha actually used for the most recent
        # iteration; see sample_stage()'s body for how it is set.
        self._last_buffer_weighting_alpha: float | None = None
        # buffer_eviction_schedule.eviction_quantile resolved for the most
        # recent iteration; see sample_stage()'s body for how it is set.
        self._last_eviction_quantile: float | None = None
        # forcefield_guidance_schedule.guidance resolved for the most
        # recent sample() call; see sample()'s body for how it is set.
        self._last_ff_guidance: float | None = None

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
            self._nan_guard.set_reporter(self.reporter)
            callbacks.append(self._nan_guard)

        trainer_config = dict(self.trainer_config)
        # AGeDi defaults progress_bar=False, so a multi-minute fit emits
        # nothing at all until it ends. Default it on -- a caller-supplied
        # value always wins -- so training progress is actually visible.
        trainer_config.setdefault("progress_bar", True)

        self.trainer = create_trainer(
            max_time={"hours": max_time_hours},
            extra_callbacks=callbacks,
            **trainer_config,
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
        :func:`agedi.sample`.  When :attr:`inpaint_config` is set, a portion
        of the requested structures is instead produced by
        :func:`agedi.inpaint` from replay-buffer parents (see :meth:`_inpaint`);
        the two sources are concatenated before anything below runs.  When a
        ``"template"`` is present the template atoms are frozen via
        :class:`ase.constraints.FixAtoms` across the whole combined batch.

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
            loops internally.  When :attr:`relax_config` or
            :attr:`inpaint_config` is set, this same batch size is mirrored
            to :func:`agedi.relax` / :func:`agedi.inpaint` unless overridden
            there.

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
        # Resolved guidance/target_displacement for this call, surfaced to
        # sample_stage's stage_info so the per-iteration summary and logger
        # see the actual repulsion strength instead of it being computed and
        # discarded.  None whenever novelty guidance is not in use.
        self._last_novelty_guidance = None
        self._last_target_displacement = None

        if config.get("novelty_guidance") is not None:
            config.setdefault(
                "novelty_reference", self._novelty_reference_structures()
            )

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
                self._last_novelty_guidance = guidance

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
                        self._last_novelty_guidance = 0.0
                    else:
                        config["novelty_guidance"] = replace(
                            config["novelty_guidance"],
                            guidance=None,
                            target_displacement=target_displacement,
                        )
                        self._last_novelty_guidance = None
                        self._last_target_displacement = target_displacement

        # Force-field guidance: escalate guidance while stuck, same
        # stagnation signal as buffer_eviction_schedule/buffer_weighting_
        # schedule. Resolved guidance surfaced to sample_stage's stage_info
        # the same way novelty guidance is above.  None whenever ff_guidance
        # is not in use or no schedule is configured (fixed guidance from
        # sample_config, unchanged).
        self._last_ff_guidance = None
        if config.get("ff_guidance") is not None and self.forcefield_guidance_schedule is not None:
            best_so_far = (
                float(min(a.get_potential_energy() for a in self.all_data))
                if self.all_data
                else None
            )
            guidance = self.forcefield_guidance_schedule.get_guidance(best_so_far)
            config["ff_guidance"] = replace(config["ff_guidance"], guidance=guidance)
            self._last_ff_guidance = guidance

        # AGeDi defaults progress_bar=False, so a 500-step diffusion sample
        # emits nothing while it runs.  Default it on, but only for a live
        # terminal: a tqdm bar under SLURM (stdout redirected to a file)
        # writes one line per \r-update instead of animating in place.
        if sys.stdout.isatty():
            config.setdefault("progress_bar", True)

        sampling_batch_size = config.get("batch_size", self.sample_batch_size)

        # Inpainting supplies some of this call's structures from the replay
        # buffer instead of de-novo diffusion.  Forced to 0 whenever the
        # buffer is empty (iteration 0, or any iteration that ended up with
        # none), so those calls transparently fall back to pure de-novo
        # sampling with no special-casing at the call sites.
        n_inpaint = 0
        if self.inpaint_enabled and self.buffer:
            portion = self.inpaint_config.get("portion", 0.5)
            n_inpaint = round(n_samples * portion)
        n_denovo = n_samples - n_inpaint

        temperature = self.temperature_schedule.temperature
        temp_str = f"{temperature:.4f}" if temperature is not None else "initial"
        split_str = f" ({n_denovo} de-novo, {n_inpaint} inpainted)" if n_inpaint else ""
        self.reporter.event(
            "sampling",
            f"n={n_samples} batch={sampling_batch_size} T={temp_str}{split_str}",
        )

        atoms_list: list[Atoms] = []
        if n_denovo > 0:
            atoms_list.extend(sample(self.diffusion, n_samples=n_denovo, **config))
        if n_inpaint > 0:
            inpainted = self._inpaint(n_inpaint, batch_size=sampling_batch_size)
            atoms_list.extend(inpainted)
            # No eligible buffer parent (or any other shortfall) means
            # inpaint() returned fewer than asked for -- top up with de-novo
            # samples rather than silently under-filling the batch.
            shortfall = n_inpaint - len(inpainted)
            if shortfall > 0:
                atoms_list.extend(sample(self.diffusion, n_samples=shortfall, **config))

        template = config.get("template")
        if template is not None:
            template_len = len(template)
            for atoms in atoms_list:
                atoms.set_constraint(
                    FixAtoms(
                        mask=[atom.index < template_len for atom in atoms]
                    )
                )

        if self.relax_enabled:
            # sampling_batch_size reflects the batch size agedi.sample was
            # actually called with (the *batch_size* argument if given, else
            # whatever sample_config specified); mirror that into relax()
            # rather than sample_batch_size, which is a structure *count*,
            # not a batch size.
            atoms_list = self._relax(atoms_list, batch_size=sampling_batch_size)

        return atoms_list

    def _inpaint(self, n: int, batch_size: int) -> list[Atoms]:
        """Source *n* structures from :func:`agedi.inpaint` (requires AGeDi
        >= 1.5.0) instead of de-novo diffusion.

        Parents are drawn from :attr:`buffer` -- already a Boltzmann-weighted
        reservoir draw, so weighting the pick again would square that bias
        -- via a balanced, shuffled round-robin: every eligible buffer
        structure is used ``n // len(eligible)`` or ``n // len(eligible) +
        1`` times (never more, never fewer), rather than plain
        sampling-with-replacement, whose clumpiness becomes severe once
        *n* is a large multiple of the buffer size (as it usually is --
        candidate pools run in the hundreds while the buffer is a few
        dozen): some parents would by chance get inpainted many more times
        than others, and some might not get used at all, which is not
        actually more random, just unevenly weighted by luck.  Buffer
        structures with fewer than two non-``FixAtoms`` atoms are excluded
        up front,
        since :func:`agedi.inpaint`'s ``select_atoms`` raises ``ValueError``
        when the resolved region is empty or covers every atom.  When *no*
        buffer structure qualifies, inpainting is skipped for this call and
        an empty list is returned -- the caller's de-novo share then covers
        the shortfall, so a run is never starved of structures by this.

        Called from :meth:`sample`, before the template ``FixAtoms``
        constraint is (re-)applied to the combined batch: ``agedi.inpaint``
        returns plain ``Atoms`` via ``AtomsGraph.to_atoms()``, which does not
        carry ASE constraints over, so the constraint is only restored by
        that later step, not by this one.  A configured template is instead
        protected here via ``freeze=``, since ``agedi.inpaint`` does not
        itself honour ``FixAtoms`` -- unselected atoms are only *reconverged*
        to the input positions (~1e-3 Å), not held bit-exact, unless frozen
        explicitly.

        Parameters
        ----------
        n : int
            Number of inpainted structures to produce.
        batch_size : int
            Fallback batch size, mirroring whatever batch size the
            triggering :meth:`sample` call used.  Overridden by an explicit
            ``"batch_size"`` in :attr:`inpaint_config`.

        Returns
        -------
        list of ase.Atoms
            The inpainted structures, each carrying an
            ``arrays["inpaint_mask"]`` record of which atoms were
            regenerated (written by AGeDi's ``AtomsGraph.to_atoms()``).
        """
        if n <= 0:
            return []

        try:
            from agedi import inpaint
        except ImportError as exc:
            raise ImportError(
                "inpaint_config was set, but sourcing samples from inpainting "
                "requires AGeDi >= 1.5.0 (its `agedi.inpaint` API)."
            ) from exc

        def _n_free(atoms: Atoms) -> int:
            fixed: set[int] = set()
            for constraint in atoms.constraints:
                if isinstance(constraint, FixAtoms):
                    fixed.update(int(i) for i in constraint.index)
            return len(atoms) - len(fixed)

        eligible = [a for a in self.buffer if _n_free(a) >= 2]
        if not eligible:
            self.reporter.warn(
                "inpaint",
                "no buffer structure has enough free atoms to inpaint; "
                "skipping (de-novo sampling covers the shortfall)",
            )
            return []

        # Balanced round-robin: repeat the eligible list as many whole
        # times as fit into n (each a fresh permutation), then top up the
        # remainder with a random subset drawn *without* replacement, so
        # no parent gets a second "remainder" pick before every other
        # parent has had its first. Order is shuffled once more at the end
        # so repeats of the same parent are not clustered together in the
        # returned list.
        n_eligible = len(eligible)
        n_full_rounds, remainder = divmod(n, n_eligible)
        blocks = [np.random.permutation(n_eligible) for _ in range(n_full_rounds)]
        if remainder:
            blocks.append(np.random.choice(n_eligible, size=remainder, replace=False))
        indices = np.concatenate(blocks)
        np.random.shuffle(indices)
        parents = [eligible[i] for i in indices]

        fraction = self.inpaint_config.get("fraction", 0.20)
        contiguous = self.inpaint_config.get("contiguous", True)
        t_start_cfg = self.inpaint_config.get("t_start", (0.4, 0.8))
        if isinstance(t_start_cfg, (tuple, list)):
            t_start = float(np.random.uniform(t_start_cfg[0], t_start_cfg[1]))
        else:
            t_start = float(t_start_cfg)

        # Same step size as a de-novo sample by default (scale_steps=True),
        # so the shorter (0, t_start] interval costs proportionally less;
        # scale_steps=False instead keeps the full step count.
        scale_steps = self.inpaint_config.get("scale_steps", True)
        base_steps = self.sample_config.get("steps", 500)
        default_steps = max(1, round(base_steps * t_start)) if scale_steps else base_steps

        kwargs = {
            key: self.sample_config[key]
            for key in _INPAINT_FORWARDABLE_SAMPLE_KEYS
            if key in self.sample_config
        }
        go_diff_only_keys = {"portion", "fraction", "contiguous", "t_start", "scale_steps"}
        kwargs.update(
            (key, value)
            for key, value in self.inpaint_config.items()
            if key not in go_diff_only_keys
        )
        kwargs["fraction"] = fraction
        kwargs["contiguous"] = contiguous
        kwargs["t_start"] = t_start
        kwargs.setdefault("steps", default_steps)
        kwargs.setdefault("batch_size", batch_size)

        template = self.sample_config.get("template")
        if template is not None:
            kwargs.setdefault("freeze", list(range(len(template))))

        self.reporter.event(
            "inpaint",
            f"{n} from {len(eligible)} buffer parent(s), fraction={fraction} "
            f"contiguous={contiguous} t_start={t_start:.3f} steps={kwargs['steps']}",
        )

        results = inpaint(self.diffusion, parents, n_samples=1, **kwargs)
        # A list input returns nested [[a1], [a2], ...], one sub-list of
        # n_samples per parent; flatten since n_samples=1 was requested.
        flat = [group[0] for group in results]
        self._n_inpainted += len(flat)
        return flat

    def _relax(
        self,
        atoms_list: list[Atoms],
        batch_size: int,
    ) -> list[Atoms]:
        """Relax freshly sampled structures with the diffusion model's own
        force-field regressor, via :func:`agedi.relax` (requires AGeDi
        >= 1.5.0).

        Called from :meth:`sample` immediately after the template
        ``FixAtoms`` constraint is applied, so ``agedi.relax`` -- which
        honours ``FixAtoms`` by masking those atoms out of the optimisation
        and the convergence check -- never moves template atoms. Only
        called when :attr:`relax_enabled` is set (i.e. ``relax_config`` was
        not ``None`` at construction).

        Defaults ``confinement`` from :attr:`sample_config` (overridable via
        an explicit ``"confinement"`` in :attr:`relax_config`), so the
        force-field relaxation clamps z-positions back into the same box the
        diffusion model was confined to -- without this, a relaxed structure
        can end up outside that box and fail
        :func:`~agedi.api.create_dataset`'s confinement check the next time
        it's used for training.

        Parameters
        ----------
        atoms_list : list of ase.Atoms
            Freshly sampled structures, already carrying any template
            ``FixAtoms`` constraint.
        batch_size : int
            Fallback batch size, mirroring whatever batch size the
            triggering :meth:`sample` call used.  Overridden by an explicit
            ``"batch_size"`` in :attr:`relax_config`.

        Returns
        -------
        list of ase.Atoms
            The relaxed structures.  Each carries a
            :class:`~ase.calculators.singlepoint.SinglePointCalculator`
            holding the regressor's *predicted* energy and forces -- these
            are provisional and get overwritten by :meth:`evaluate`, which
            replaces them with the real calculator's values.
        """
        if not atoms_list:
            return atoms_list

        try:
            from agedi import relax
        except ImportError as exc:
            raise ImportError(
                "relax_config was set, but relaxing samples requires "
                "AGeDi >= 1.5.0 (its `agedi.relax` API)."
            ) from exc

        kwargs = dict(self.relax_config)
        kwargs.setdefault("fmax", 0.05)
        kwargs.setdefault("steps", 200)
        kwargs.setdefault("batch_size", batch_size)
        if "confinement" in self.sample_config:
            kwargs.setdefault("confinement", self.sample_config["confinement"])

        self.reporter.event(
            "relax",
            f"{len(atoms_list)} structure(s), fmax={kwargs['fmax']} "
            f"steps={kwargs['steps']} batch={kwargs['batch_size']}",
        )
        return relax(self.diffusion, atoms_list, **kwargs)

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
            The same structures with updated calculators -- or, with
            :attr:`calculator_relax` set, the relaxed structures that ended
            with finite energy and forces (see :meth:`_evaluate_relaxed`).
        """
        if self.calculator_relax is not None:
            return self._evaluate_relaxed(atoms_list, iteration)

        for atoms in atoms_list:
            atoms.calc = self.calculator
            e = atoms.get_potential_energy()
            f = atoms.get_forces(apply_constraint=False)
            atoms.calc = SPC(atoms, energy=e, forces=f)
            if iteration is not None:
                atoms.calc.name = f"Iteration{iteration}"

        return atoms_list

    def _evaluate_relaxed(
        self,
        atoms_list: list[Atoms],
        iteration: int | None = None,
    ) -> list[Atoms]:
        """Relax each structure on :attr:`calculator`, then store it as a single point.

        A template's ``FixAtoms`` constraint (applied by :meth:`sample`) is
        respected by the optimizer, so the slab stays put. A relaxation that
        ends with non-finite energy/forces, or whose optimizer breaks down on
        them, is dropped -- it still counts towards :attr:`n_calc_calls`.
        """
        optimizer_cls = self._RELAX_OPTIMIZERS[self.calculator_relax["optimizer"]]
        fmax = self.calculator_relax["fmax"]
        steps = self.calculator_relax["steps"]

        kept: list[Atoms] = []
        n_dropped = 0
        n_unconverged = 0
        calls_before = self.n_calc_calls

        for atoms in atoms_list:
            atoms.calc = self.calculator
            opt = None
            try:
                e_unrelaxed = atoms.get_potential_energy()
                opt = optimizer_cls(atoms, logfile=None)
                converged = bool(opt.run(fmax=fmax, steps=steps))
                e = atoms.get_potential_energy()
                f = atoms.get_forces(apply_constraint=False)
            except np.linalg.LinAlgError:
                # BFGS's Hessian update on NaN/inf forces.
                e, f, converged = np.nan, None, False
            finally:
                # Initial call plus one per optimizer step.
                n_calls = 1 + (opt.nsteps if opt is not None else 0)
                self.n_calc_calls += n_calls

            if f is None or not (np.isfinite(e) and np.isfinite(f).all()):
                n_dropped += 1
                continue

            n_unconverged += not converged
            atoms.calc = SPC(atoms, energy=e, forces=f)
            if iteration is not None:
                atoms.calc.name = f"Iteration{iteration}"
            atoms.info.update(
                E_unrelaxed=float(e_unrelaxed),
                relax_converged=converged,
                n_calc_calls=n_calls,
                n_calc_calls_cumulative=self.n_calc_calls,
            )
            kept.append(atoms)

        self.reporter.event(
            "relax",
            f"{len(atoms_list)} relaxed on calculator, {self.n_calc_calls - calls_before} calls "
            f"({self.n_calc_calls} total), {n_unconverged} unconverged, {n_dropped} dropped non-finite",
        )
        return kept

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

    def featurise_per_atom(self, structures: list[Atoms]) -> list[np.ndarray] | None:
        """Compute one feature vector per **atom**, not per structure.

        Delegates to AGeDi's
        :func:`~agedi.diffusion.novelty.atom_features_from_structures`,
        which mirrors :meth:`featurise`'s own graph construction (same
        cutoff/fully_connected handling) so the two stay in the same
        feature space for the same structures, just before vs. after
        pooling. Used by :attr:`novelty_selector` when its
        ``symmetry_weight`` is set -- see
        :meth:`~go_diff.controllers.NoveltySelector.disorder`.

        .. warning::

           Same caveat as :meth:`featurise`: only comparable within one
           score model generation, recompute after every retraining.

        Parameters
        ----------
        structures : list of ase.Atoms

        Returns
        -------
        list of np.ndarray or None
            One array per structure, each of shape ``(n_atoms_i,
            n_features)``, in the same order as *structures*. ``None`` when
            *structures* is empty.
        """
        if not structures:
            return None

        # Imported lazily, matching featurise() -- novelty lives in newer
        # AGeDi builds only, and GO-Diff must stay importable without it.
        from agedi.diffusion.novelty import atom_features_from_structures

        selector = self.novelty_selector or NoveltySelector()
        results = atom_features_from_structures(
            self.diffusion.score_model,
            structures,
            cutoff=self._feature_cutoff(),
            batch_size=selector.feature_batch_size,
            fully_connected=getattr(self.diffusion, "fully_connected", False),
        )
        return [t.detach().cpu().numpy() for t in results]

    def _novelty_reference_structures(self) -> list[Atoms]:
        """Return the structures novelty guidance and selection repel from.

        :attr:`novelty_archive`, when configured, is the default: a
        persistent, deduplicated set that never forgets a structural family,
        unlike :attr:`buffer`, which is rebuilt by weighted reservoir
        sampling every iteration and can lose track of a region once its
        structures age out.  Falls back to :attr:`buffer` when no archive is
        configured.
        """
        return (
            self.novelty_archive.get_reference()
            if self.novelty_archive is not None
            else self.buffer
        )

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
            and ``'forces'`` (np.ndarray).  With :attr:`weighted_loss` off,
            every weight is 1.0.
        """
        if not self.weighted_loss:
            return [
                {
                    "weight": 1.0,
                    "energy": float(atoms.get_potential_energy()),
                    "forces": atoms.get_forces(apply_constraint=False),
                }
                for atoms in atoms_list
            ]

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
        candidate pool; structures rejected by any filter are excluded. When
        :attr:`buffer_eviction_schedule` is configured and escalated (the
        search has been stagnant), the most crowded fraction of that pool is
        then also excluded, unless doing so would drop it below the buffer's
        own target size. When fewer candidates than the current buffer size
        are available, all candidates are used. Otherwise a stochastic
        prioritised subset is selected via reservoir-style key-based
        sorting, drawn on :meth:`draw_weights` — plain Boltzmann weights, or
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

        # Hard-exclude the most crowded ("already discovered") fraction
        # while stagnant, before anything below ever sees the evicted
        # structures -- but only when the survivors still comfortably cover
        # the buffer's own target size, so eviction can never starve the
        # buffer below what it would otherwise use in full (the "not enough
        # data" branch just below). all_data itself is untouched either way.
        if (
            self.buffer_eviction_schedule is not None
            and self.buffer_eviction_schedule.eviction_quantile > 0.0
            and len(valid_data) > self.buffer_controller.get_buffer_size()
        ):
            try:
                evicted = self.buffer_eviction_schedule.filter(valid_data, self.featurise)
            except ImportError:
                evicted = valid_data
                if not self._eviction_fallback_warned:
                    import warnings
                    warnings.warn(
                        "buffer_eviction_schedule requires structure features, "
                        "which are unavailable (an AGeDi build without "
                        "agedi.diffusion.novelty); eviction disabled for this "
                        "run.",
                        stacklevel=2,
                    )
                    self._eviction_fallback_warned = True
            if len(evicted) >= self.buffer_controller.get_buffer_size():
                n_evicted = len(valid_data) - len(evicted)
                self.reporter.event(
                    "eviction",
                    f"excluded {n_evicted} of {len(valid_data)} candidates "
                    f"(quantile={self.buffer_eviction_schedule.eviction_quantile:.2f})",
                )
                valid_data = evicted
            # else: evicting would drop below the buffer's own target size --
            # skip eviction this iteration rather than starve the buffer.

        if not valid_data:
            self.reporter.warn(
                "buffer",
                f"no valid structures at T={self.temperature_schedule.temperature}",
            )
            self.buffer = []
            return

        if len(valid_data) <= self.buffer_controller.get_buffer_size():
            self.reporter.event(
                "buffer", f"not enough data, using all {len(valid_data)} valid structures"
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
            self.reporter.event(
                "buffer",
                "no temperature set yet, drawing a uniform random subset of "
                f"{buffer_size} from {len(valid_data)} valid structures",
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

        # novelty_archive, when configured, holds what the run has already
        # found; falls back to the buffer otherwise (see
        # _novelty_reference_structures).  Picks made this round are appended
        # as they are made so a batch never doubles up on one basin.
        t0 = time.perf_counter()
        reference_features = self.featurise(self._novelty_reference_structures())
        selection_wall_s += time.perf_counter() - t0

        while self.sample_controller.continue_sampling(
            [a.get_potential_energy() for a in iteration_data],
            current_temperature,
        ):
            if not pool:
                if refills > selector.max_refills:
                    self.reporter.warn(
                        "select",
                        f"candidate pool exhausted after {refills} refills, "
                        f"stopping with {len(iteration_data)} structures",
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
                    self.reporter.warn(
                        "select",
                        f"all {selector.n_candidates} candidates were rejected "
                        "by the after-sample filters",
                    )
                    continue

                t0 = time.perf_counter()
                pool = candidates
                pool_features = self.featurise(pool)
                pool_energies = self.predict_energies(pool)
                # Only computed when symmetry_weight is actually in use --
                # a second backbone pass select() would otherwise not need.
                pool_atom_features = (
                    self.featurise_per_atom(pool)
                    if selector.symmetry_weight > 0.0
                    else None
                )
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
                candidate_atom_features=pool_atom_features,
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
            if pool_atom_features is not None:
                pool_atom_features = [pool_atom_features[i] for i in keep]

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
            refills=refills,
            selection_penalty=selector.last_penalty,
            selection_sigma=selector.last_sigma,
            selection_residual_crowding=selector.last_residual_crowding,
            selection_disorder_mean=selector.last_disorder_mean,
        )

    # ------------------------------------------------------------------
    # Stage methods
    # ------------------------------------------------------------------

    def _iteration_dir(self, logdir: Path, iteration: int) -> Path:
        """Return (creating if needed) ``logdir / f"iter_{iteration:04d}"``.

        The single per-iteration home for that iteration's trajectories,
        checkpoint (on the ``checkpoint_every`` stride), and ``summary.txt``
        -- replacing the old flat, temperature-named files that collided
        once the anneal cooled two iterations to the same rounded string.
        """
        path = logdir / f"iter_{iteration:04d}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def sample_stage(
        self,
        iteration: int,
        data_writer: object,
        logdir: Path,
        exclude_sample_keys: set[str] | None = None,
    ) -> dict:
        """Run one sampling-and-evaluation stage (see :meth:`_sample_stage`).

        With :attr:`relax_first_iteration` off, the force-field relaxation is
        disabled for the duration of iteration 0's stage and nothing else.
        """
        if iteration != 0 or self.relax_first_iteration or not self.relax_enabled:
            return self._sample_stage(iteration, data_writer, logdir, exclude_sample_keys)
        self.reporter.event("relax", "iteration 0: force-field relaxation skipped (relax_first_iteration=False)")
        self.relax_enabled = False
        try:
            return self._sample_stage(iteration, data_writer, logdir, exclude_sample_keys)
        finally:
            self.relax_enabled = True

    def _sample_stage(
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
            Run directory; this iteration's own files go in
            ``logdir / f"iter_{iteration:04d}"`` (see :meth:`_iteration_dir`).
        exclude_sample_keys : set of str or None
            Keys to omit from :attr:`sample_config` for this stage (passed
            through to :meth:`sample`).

        Returns
        -------
        dict
            Every key :meth:`~go_diff.logger.GODiffLogger.log_iteration`
            accepts that this stage can populate: ``temperature``,
            ``new_energies``, ``new_forces``, ``all_energies``,
            ``all_forces``, ``buffer_energies``, ``buffer_forces``, ``ess``,
            ``ess_ratio``, ``heat_capacity``, ``sampling_wall_s``,
            ``evaluation_wall_s``, ``selection_wall_s``, ``n_candidates``,
            ``n_discarded_energy_window``, ``n_inpainted``,
            ``stagnant_iterations``, ``buffer_target_size``, ``archive_size``,
            ``novelty_guidance``, ``target_displacement``,
            ``buffer_weighting_alpha``, ``eviction_quantile``,
            ``cumulative_flops``, plus (only on the selection path)
            ``refills``, ``selection_penalty``, ``selection_sigma``,
            ``selection_residual_crowding``, ``selection_disorder_mean``.
        """
        iter_dir = self._iteration_dir(logdir, iteration)
        current_temperature = self.temperature_schedule.temperature
        self._n_guard_discarded = 0
        self._n_inpainted = 0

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
            self.reporter.event(
                "guard",
                f"discarded {self._n_guard_discarded} structure(s) "
                f"(kept: E <= {best:.3f} + {self.energy_window_filter.window:.1f} eV)",
            )

        # Save this iteration's structures
        self.save_trajectory(
            iteration_data,
            path=str(iter_dir / "samples.traj"),
            writer=data_writer,
        )

        # Compute ESS *before* updating the temperature
        ess: float | None = None
        if current_temperature is not None and len(iteration_data) > 0:
            ess = self.compute_ess(iteration_data)
        ess_ratio = ess / len(iteration_data) if ess is not None and iteration_data else None

        # Update temperature based on this iteration's energies. best_so_far
        # covers all_data (pre-extend) plus this iteration's new structures,
        # so a reheat-enabled schedule sees whether *this* iteration improved
        # on everything found before it.
        if iteration_data:
            new_energies_for_T = [a.get_potential_energy() for a in iteration_data]
            prior_energies = [a.get_potential_energy() for a in self.all_data]
            all_energies_so_far = prior_energies + new_energies_for_T
            best_so_far = (
                float(min(all_energies_so_far)) if all_energies_so_far else None
            )
            self.temperature_schedule.next(new_energies_for_T, best_so_far=best_so_far)

            # Escalate buffer_weighting.alpha while stuck, same best_so_far
            # as the temperature reheat above.  Set before update_buffer()
            # and train_diffusion_stage() so both the buffer draw and
            # (when novelty_in_loss=True) the training loss see this
            # iteration's resolved alpha, not the previous one's.
            if self.buffer_weighting_schedule is not None:
                self.buffer_weighting.alpha = self.buffer_weighting_schedule.get_alpha(
                    best_so_far
                )
            # Record whatever alpha is in effect this iteration -- static if
            # there's no schedule, escalated above if there is -- so the
            # logged metric reflects buffer_weighting being configured at
            # all, not just the (optional) schedule driving it.
            if self.buffer_weighting is not None:
                self._last_buffer_weighting_alpha = self.buffer_weighting.alpha

            # Escalate buffer_eviction_schedule's eviction_quantile the same
            # way, same best_so_far -- read back later by update_buffer().
            if self.buffer_eviction_schedule is not None:
                self._last_eviction_quantile = (
                    self.buffer_eviction_schedule.get_eviction_quantile(best_so_far)
                )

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
            self.save_trajectory(self.buffer, path=str(iter_dir / "buffer.traj"))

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
            ess_ratio=ess_ratio,
            heat_capacity=self.temperature_schedule.last_heat_capacity,
            n_discarded_energy_window=self._n_guard_discarded,
            n_inpainted=self._n_inpainted,
            stagnant_iterations=self.temperature_schedule.stagnant_iterations,
            buffer_target_size=self.buffer_controller.last_target_size,
            archive_size=(
                len(self.novelty_archive) if self.novelty_archive is not None else None
            ),
            novelty_guidance=self._last_novelty_guidance,
            target_displacement=self._last_target_displacement,
            buffer_weighting_alpha=self._last_buffer_weighting_alpha,
            eviction_quantile=self._last_eviction_quantile,
            forcefield_guidance=self._last_ff_guidance,
            cumulative_flops=(
                self._flops_timing_cb.cumulative_flops
                if self._flops_timing_cb is not None
                else None
            ),
            **timings,
        )
        return stage_info

    def train_diffusion_stage(self, iteration: int, logdir: Path) -> None:
        """Train the diffusion model on the current replay buffer.

        Training length is controlled entirely by the ``training_controller``
        callback (e.g. :class:`~go_diff.controllers.MomentumConsensusStop`)
        together with the trainer's own ``max_time``; there is no separate
        epoch cap here. ``batch_size``/``max_steps_per_loop`` used to compute
        one, but the line that applied it to
        ``trainer.fit_loop.max_epochs`` was dead code (commented out), so the
        computation had no effect and has been removed. If a hard epoch cap
        is wanted again, add it back explicitly via ``trainer_config``.

        Parameters
        ----------
        iteration : int
            Current outer-loop iteration index.  Determines both the
            checkpoint's directory and, via :attr:`checkpoint_every`,
            whether a checkpoint is written at all this iteration.
        logdir : pathlib.Path
            Run directory; the checkpoint (when written) goes to
            ``logdir / f"iter_{iteration:04d}" / "model.ckpt"``.
        """
        temperature = self.temperature_schedule.get_temperature()
        self.reporter.rule(f"training at T={temperature:.4f}")

        buffer_props = self.get_properties(self.buffer)

        dataset_config = dict(self.dataset_config)
        # Inject live all_data reference for regressor training if requested.
        if "regressor_data" in dataset_config:
            dataset_config["regressor_data"] = self.all_data

        dataset = create_dataset(
            self.buffer, properties=buffer_props, **dataset_config
        )
        train(self.diffusion, dataset, self.trainer)

        # Save checkpoint — but never write a poisoned model over a good one.
        # run() is about to roll this stage back, and the checkpoint on disk
        # should still be the last usable one.
        if self.training_went_nonfinite():
            self.reporter.warn(
                "train", "skipping checkpoint: training produced non-finite values"
            )
        elif self.checkpoint_every and iteration % self.checkpoint_every == 0:
            ckpt_path = str(self._iteration_dir(logdir, iteration) / "model.ckpt")
            self.trainer.save_checkpoint(ckpt_path)
            self.reporter.event("train", f"saved checkpoint to {ckpt_path}")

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
            self.reporter.warn("rollback", "no safe state recorded yet, nothing to restore")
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

        self.reporter.event(
            "rollback",
            "restored the model and schedules from iteration "
            f"{self._safe_state['iteration']} "
            f"(T={self._safe_state['temperature']}, "
            f"buffer size {self._safe_state['buffer_size']}), "
            f"{len(self.all_data)} evaluated structures kept",
        )

    # ------------------------------------------------------------------
    # Run description & per-iteration summary
    # ------------------------------------------------------------------

    def describe_config(self) -> dict:
        """Return a plain-dict snapshot of this run's configuration.

        Written once to ``config.yaml`` at the start of :meth:`run`, so a
        run directory is self-describing without hunting for the script
        that launched it.  Values ``yaml.safe_dump`` cannot serialise (an
        AGeDi guidance config, a template ``Atoms`` object living inside
        :attr:`sample_config`) are rendered with ``repr`` by
        :meth:`~go_diff.run_report.RunReport.write_config`, not here.
        """
        return dict(
            sample_config=dict(self.sample_config),
            dataset_config=dict(self.dataset_config),
            trainer_config=dict(self.trainer_config),
            relax_config=dict(self.relax_config) if self.relax_enabled else None,
            inpaint_config=dict(self.inpaint_config) if self.inpaint_enabled else None,
            relax_first_iteration=self.relax_first_iteration,
            calculator_relax=dict(self.calculator_relax) if self.calculator_relax is not None else None,
            weighted_loss=self.weighted_loss,
            sample_batch_size=self.sample_batch_size,
            checkpoint_every=self.checkpoint_every,
            energy_window=(
                self.energy_window_filter.window
                if self.energy_window_filter is not None
                else None
            ),
            nan_guard_enabled=self.nan_guard_enabled,
            max_nan_retries=self.max_nan_retries,
            device=self.device,
            temperature_schedule=dict(
                k=self.temperature_schedule.k,
                fast=self.temperature_schedule.fast,
                slow=self.temperature_schedule.slow,
                T_min=self.temperature_schedule.T_min,
                reheat_patience=self.temperature_schedule.reheat_patience,
                reheat_factor=self.temperature_schedule.reheat_factor,
            ),
            sample_controller=dict(
                initial_N=self.sample_controller.initial_N,
                max_N=self.sample_controller.max_N,
                target_ess=self.sample_controller.target_ess,
            ),
            buffer_controller=dict(
                min_buffer_size=self.buffer_controller.min_buffer_size,
                max_buffer_size=self.buffer_controller.max_buffer_size,
                adaptation_rate=self.buffer_controller.adaptation_rate,
            ),
        )

    def _iteration_summary_rows(
        self,
        temperature_before: float | None,
        stage_info: dict,
        training_wall_s: float | None,
        iteration_wall_s: float | None,
    ) -> list[tuple[str, str]]:
        """Build the ``(label, value)`` rows for the end-of-iteration panel.

        Shared by the healthy path and the empty-buffer skip in :meth:`run`,
        so both render through :meth:`~go_diff.reporter.Reporter.
        iteration_panel` -- one formatter, and the returned text is what
        gets written to that iteration's ``summary.txt`` unchanged.
        """
        new_energies = stage_info["new_energies"]
        all_energies = stage_info["all_energies"]
        t_after = stage_info["temperature"]
        t_before_s = "—" if temperature_before is None else f"{temperature_before:.4f}"
        t_after_s = "—" if t_after is None else f"{t_after:.4f}"

        rows: list[tuple[str, str]] = []

        c = stage_info.get("heat_capacity")
        ess = stage_info.get("ess")
        ess_s = "" if ess is None else f"   ESS {ess:.1f}/{self.sample_controller.target_ess}"
        c_s = "" if c is None else f"   C {c:.2f}"
        rows.append(("T", f"{t_before_s} -> {t_after_s}{c_s}{ess_s}"))

        if len(new_energies) > 0:
            rows.append((
                "new",
                f"{len(new_energies)}   best {float(np.min(new_energies)):.3f} eV   "
                f"mean {float(np.mean(new_energies)):.3f} eV",
            ))
        else:
            rows.append(("new", "0"))

        if len(all_energies) > 0:
            stagnant = stage_info.get("stagnant_iterations")
            stagnant_s = "" if not stagnant else f"   no improvement x{stagnant}"
            rows.append(("best", f"{float(np.min(all_energies)):.3f} eV{stagnant_s}"))

        rows.append((
            "buffer",
            f"{len(self.buffer)}/{self.buffer_controller.max_buffer_size}      "
            f"all_data {len(self.all_data)}",
        ))

        time_parts = []
        if stage_info.get("sampling_wall_s") is not None:
            time_parts.append(f"sample {stage_info['sampling_wall_s']:.0f}s")
        if stage_info.get("evaluation_wall_s") is not None:
            time_parts.append(f"eval {stage_info['evaluation_wall_s']:.0f}s")
        if stage_info.get("selection_wall_s"):
            time_parts.append(f"select {stage_info['selection_wall_s']:.0f}s")
        if training_wall_s is not None:
            time_parts.append(f"train {training_wall_s:.0f}s")
        if time_parts:
            rows.append(("time", "  ".join(time_parts)))

        return rows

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

        self._run_report = RunReport(logdir)
        self._run_report.write_config(self.describe_config())

        data_writer = Trajectory(str(logdir / "all_data.traj"), mode="w")

        # Rollback anchor.  Saved before the loop so that a NaN in the very
        # first training stage still has somewhere to fall back to.
        self._safe_state_path = logdir / "last_good_state.pt"
        self._save_safe_state(iteration=0)

        # Disable force-field guidance on the first iteration (cold start)
        # by passing a temporary config without "ff_guidance".
        ffg_config = self.sample_config.get("ff_guidance")
        novelty_config = self.sample_config.get("novelty_guidance")

        # Keys folded into every metrics.jsonl row via RunReport's `extra`;
        # excludes what record_iteration already takes as named parameters
        # (temperature and the raw per-structure arrays aren't JSON-friendly
        # or would just duplicate a named field).
        _stage_info_passthrough_exclude = {
            "temperature", "new_energies", "new_forces",
            "all_energies", "all_forces", "buffer_energies", "buffer_forces",
            "ess",
        }

        i = 0
        nan_retries = 0
        while i < max_iterations:
            self.reporter.set_iteration(i)
            self.reporter.rule(f"iteration {i}")

            t_iter_start = time.perf_counter()
            temperature_before = self.temperature_schedule.temperature

            # Suppress optional guidance on the first (cold-start) iteration.
            exclude = set()
            if i == 0 and ffg_config is not None:
                exclude.add("ff_guidance")
            # On iteration 0 the buffer is empty, so there is nothing to repel
            # from and the score model is untrained — its features carry no
            # information about structural similarity.
            if i == 0 and novelty_config is not None:
                exclude.add("novelty_guidance")

            try:
                stage_info = self.sample_stage(
                    i, data_writer, logdir, exclude_sample_keys=exclude or None
                )
            except RuntimeError as exc:
                # A diverging reverse trajectory (novelty_guidance_step or
                # the sampler's own position check going non-finite) raises
                # here uncaught -- previously this killed the whole run,
                # discarding everything found so far. sample_stage() has not
                # yet touched self.all_data/buffer/novelty_archive at this
                # point (those only update after collection succeeds), so
                # there is nothing to unwind beyond the model itself; treat
                # it the same as a training-time NaN, reusing the same
                # rollback/retry/give-up machinery and counter.
                if not _is_nonfinite_sampling_error(exc):
                    raise
                nan_retries += 1
                give_up = nan_retries > self.max_nan_retries
                self.reporter.warn("sample", f"non-finite sampling trajectory: {exc}")
                if give_up:
                    self.reporter.warn(
                        "sample",
                        f"{nan_retries} consecutive failures "
                        f"(max_nan_retries={self.max_nan_retries}), restoring "
                        "the last good model and stopping the run",
                    )
                    self._restore_safe_state()
                    break
                self.reporter.warn(
                    "sample",
                    "rolling back to the last good state and retrying this "
                    f"iteration ({nan_retries}/{self.max_nan_retries})",
                )
                self._restore_safe_state()
                continue

            best_atoms = (
                min(self.all_data, key=lambda a: a.get_potential_energy())
                if self.all_data else None
            )
            best_energy = (
                float(best_atoms.get_potential_energy()) if best_atoms is not None else None
            )
            new_energies = stage_info["new_energies"]
            new_best_energy = float(np.min(new_energies)) if len(new_energies) > 0 else None

            if len(self.buffer) == 0:
                self.reporter.warn(
                    "buffer",
                    f"empty at T={self.temperature_schedule.temperature}, "
                    "skipping training",
                )
                iteration_wall_s = time.perf_counter() - t_iter_start

                if self._godiff_logger is not None:
                    self._godiff_logger.log_iteration(
                        i,
                        **stage_info,
                        iteration_wall_s=iteration_wall_s,
                    )

                rows = self._iteration_summary_rows(
                    temperature_before, stage_info, None, iteration_wall_s
                )
                summary_text = self.reporter.iteration_panel(
                    f"Iteration {i} (training skipped)", rows
                )
                iter_dir = self._iteration_dir(logdir, i)
                (iter_dir / "summary.txt").write_text(summary_text + "\n")

                extra = {
                    k: v for k, v in stage_info.items()
                    if k not in _stage_info_passthrough_exclude
                }
                extra["training_wall_s"] = None
                self._run_report.record_iteration(
                    i,
                    temperature=stage_info["temperature"],
                    n_new=len(new_energies),
                    best_energy=best_energy,
                    new_best_energy=new_best_energy,
                    buffer_size=len(self.buffer),
                    all_data_size=len(self.all_data),
                    ess=stage_info.get("ess"),
                    iteration_wall_s=iteration_wall_s,
                    checkpoint=False,
                    best_atoms=best_atoms,
                    extra=extra,
                )

                i += 1
                continue

            t_train_start = time.perf_counter()
            self._flops_timing_cb.reset()
            self.train_diffusion_stage(i, logdir)
            training_wall_s = time.perf_counter() - t_train_start
            iteration_wall_s = time.perf_counter() - t_iter_start

            if self.training_went_nonfinite():
                reason = self._nonfinite_reason()
                nan_retries += 1
                give_up = nan_retries > self.max_nan_retries

                self.reporter.warn("train", f"non-finite training: {reason}")
                if give_up:
                    self.reporter.warn(
                        "train",
                        f"{nan_retries} consecutive failures "
                        f"(max_nan_retries={self.max_nan_retries}), restoring "
                        "the last good model and stopping the run",
                    )
                else:
                    self.reporter.warn(
                        "train",
                        "rolling back to the last good state and retrying "
                        f"this iteration ({nan_retries}/{self.max_nan_retries})",
                    )

                if self._godiff_logger is not None:
                    self._godiff_logger.log_iteration(
                        i,
                        **stage_info,
                        training_wall_s=training_wall_s,
                        iteration_wall_s=iteration_wall_s,
                        nan_rollbacks=nan_retries,
                        nan_reason=reason,
                        nan_global_step=(
                            self._nan_guard.global_step_at_trip
                            if self._nan_guard is not None else None
                        ),
                    )

                self._restore_safe_state()

                if give_up:
                    break
                # Retry the *same* iteration index: the restore undid this
                # iteration's annealing step, so the retry re-samples from the
                # healthy model at the temperature it started from.  Not
                # recorded to progress.md/metrics.jsonl -- this iteration's
                # training was discarded, so it has no final outcome yet.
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

            checkpoint_written = bool(
                self.checkpoint_every and i % self.checkpoint_every == 0
            )
            rows = self._iteration_summary_rows(
                temperature_before, stage_info, training_wall_s, iteration_wall_s
            )
            summary_text = self.reporter.iteration_panel(f"Iteration {i}", rows)
            iter_dir = self._iteration_dir(logdir, i)
            (iter_dir / "summary.txt").write_text(summary_text + "\n")

            extra = {
                k: v for k, v in stage_info.items()
                if k not in _stage_info_passthrough_exclude
            }
            extra["training_wall_s"] = training_wall_s
            self._run_report.record_iteration(
                i,
                temperature=stage_info["temperature"],
                n_new=len(new_energies),
                best_energy=best_energy,
                new_best_energy=new_best_energy,
                buffer_size=len(self.buffer),
                all_data_size=len(self.all_data),
                ess=stage_info.get("ess"),
                iteration_wall_s=iteration_wall_s,
                checkpoint=checkpoint_written,
                best_atoms=best_atoms,
                extra=extra,
            )

            i += 1

        self.reporter.set_iteration(None)
        self.reporter.rule("training completed")

        final_ckpt = str(logdir / "final_model.ckpt")
        self.trainer.save_checkpoint(final_ckpt)
        self.reporter.event("setup", f"final model saved to {final_ckpt}")

        self._run_report.close()

        return final_ckpt
