"""Annealing schedule for feature-space novelty guidance."""

from __future__ import annotations

from go_diff.reporter import default_reporter

from .temperature import TemperatureSchedule


class NoveltySchedule:
    """Ramp novelty guidance up as the annealing temperature falls.

    Early in a GO-Diff run the temperature is high, the Boltzmann weights are
    nearly uniform and sampling is already broad, so repulsion buys little and
    only distorts a model that has barely learned the landscape.  As the run
    cools, weighting concentrates on the minima already found and the model
    starts re-proposing them — that is when novelty guidance earns its cost.
    So guidance starts at zero and grows as the temperature drops.

    Progress is measured as ``1 - T/T0`` rather than from the temperature
    itself.  ``T0 = k * std(E)`` of the first batch of energies, so absolute
    temperature is system-dependent (tens of eV for one calculator, fractions
    of an eV for another) and no fixed threshold would transfer between runs.
    The ratio is scale-free: it is ``0`` on the first iteration where the
    temperature is defined, and approaches ``1`` as the run anneals.

    .. math::

        \\text{guidance} = g_{\\max} \\cdot (1 - T/T_0)^{\\text{power}}

    Note that :class:`~go_diff.controllers.TemperatureSchedule` cools
    geometrically — by ``fast`` (0.5 by default) or ``slow`` — so ``1 - T/T0``
    rises steeply at first: with ``fast`` cooling it reaches 0.5 after a single
    step.  Use ``power > 1`` to hold guidance low for longer and concentrate
    the ramp in the late, cold iterations.

    Parameters
    ----------
    max_guidance : float
        Guidance value approached as ``T -> 0``.  Default: ``1.0``.
    power : float
        Exponent shaping the ramp.  ``1.0`` is linear in ``1 - T/T0``; larger
        values delay the rise; values below 1 bring it forward.

        Defaults to ``2.0`` rather than the neutral ``1.0`` because geometric
        cooling makes the linear ramp anything but gradual.  With the default
        ``fast=0.5`` factor, ``1 - T/T0`` is already ``0.5`` after one
        iteration and ``0.875`` after three, so a linear ramp is effectively a
        step.  Squaring gives ``0.25`` / ``0.77`` over the same span; use
        ``4.0`` for a slower rise still.
    min_guidance : float
        Floor applied to the result, in case a small amount of repulsion is
        wanted from the start.  Default: ``0.0``.

    Examples
    --------
    ::

        from go_diff.controllers import NoveltySchedule

        # Reach 1.0 at full anneal, held back early (the default shaping).
        NoveltySchedule(max_guidance=1.0)

        # Gentler still, for runs that cool quickly.
        NoveltySchedule(max_guidance=1.0, power=4.0)
    """

    def __init__(
        self,
        max_guidance: float = 1.0,
        power: float = 2.0,
        min_guidance: float = 0.0,
    ) -> None:
        if max_guidance < 0.0:
            raise ValueError(f"max_guidance must be >= 0, got {max_guidance}")
        if power <= 0.0:
            raise ValueError(f"power must be > 0, got {power}")
        if not 0.0 <= min_guidance <= max_guidance:
            raise ValueError(
                f"min_guidance must be in [0, max_guidance], got {min_guidance} "
                f"with max_guidance={max_guidance}"
            )
        self.max_guidance = max_guidance
        self.power = power
        self.min_guidance = min_guidance

    def progress(self, temperature_schedule: TemperatureSchedule) -> float:
        """Return annealing progress in ``[0, 1]``.

        Parameters
        ----------
        temperature_schedule : TemperatureSchedule
            The run's temperature schedule.  Its ``history[0]`` supplies the
            reference temperature ``T0``.

        Returns
        -------
        float
            ``0.0`` before the schedule has been initialised, otherwise
            ``1 - T/T0`` clamped to ``[0, 1]``.
        """
        temperature = temperature_schedule.temperature
        history = temperature_schedule.history
        if temperature is None or not history:
            return 0.0

        t0 = history[0]
        if t0 <= 0.0:
            return 0.0

        return float(min(max(1.0 - temperature / t0, 0.0), 1.0))

    def get_guidance(self, temperature_schedule: TemperatureSchedule) -> float:
        """Return the novelty guidance scale for the current temperature.

        Parameters
        ----------
        temperature_schedule : TemperatureSchedule
            The run's temperature schedule.

        Returns
        -------
        float
            Guidance in ``[min_guidance, max_guidance]``.
        """
        ramp = self.progress(temperature_schedule) ** self.power
        guidance = self.max_guidance * ramp
        return float(max(guidance, self.min_guidance))


class NoveltyGuidanceSchedule:
    """Escalate novelty guidance while the search is stuck; relax it the
    moment it isn't.

    :class:`NoveltySchedule` ramps guidance purely as a function of annealing
    progress (``1 - T/T0``) — it has no notion of whether the search is
    actually making progress. That is the wrong trigger for guidance
    specifically, because guidance repels new samples from whatever is
    currently in the buffer: while the search keeps improving, the buffer is
    a moving target worth exploring *away* from a stale local mode, but the
    instant it starts finding something new, continued repulsion pushes
    fresh samples away from the very basin worth refining. Progress-based
    ramping cannot tell those two situations apart; stagnation can.

    This schedule tracks ``best_so_far`` the same way
    :class:`TemperatureSchedule`'s reheat does. While the run keeps
    improving, guidance is off. After ``patience`` consecutive calls with no
    improvement, it turns on and escalates by ``step`` every further
    ``patience`` calls, capped at ``max_target_displacement``. The instant a
    new best is found, it drops back to off and the counter resets.

    It drives :attr:`~agedi.diffusion.NoveltyGuidanceConfig.target_displacement`
    under auto-calibration (``guidance=None``), not a literal ``guidance``
    float: the raw gradient magnitude that a float would have to match is a
    property of the current model generation's activations and is
    meaningless again after the very next retraining (the same reasoning
    that motivates auto-calibration in the first place — see
    ``NoveltyGuidanceConfig``'s own docstring). ``target_displacement`` is in
    Ångström, so ``step`` and ``max_target_displacement`` stay meaningful
    across an entire run.

    Parameters
    ----------
    patience : int
        Consecutive stagnant iterations (no improvement in ``best_so_far``)
        before turning guidance on, and again between each further
        escalation while still stuck. Default: ``6``, matching
        :class:`TemperatureSchedule`'s ``reheat_patience`` default.
    step : float
        Amount ``target_displacement`` grows by at each escalation, in
        Ångström. Default: ``0.2`` — "a few tenths of an Ångström changes
        which minimum a structure falls into" per
        ``NoveltyGuidanceConfig``'s own docstring, so this is the smallest
        step worth taking.
    max_target_displacement : float
        Cap on ``target_displacement``. Default: ``1.5``.

    Examples
    --------
    ::

        from go_diff.controllers import NoveltyGuidanceSchedule

        GODiff(..., novelty_schedule=NoveltyGuidanceSchedule(patience=6, step=0.2))
    """

    def __init__(
        self,
        patience: int = 6,
        step: float = 0.2,
        max_target_displacement: float = 1.5,
    ) -> None:
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        if step <= 0.0:
            raise ValueError(f"step must be > 0, got {step}")
        if max_target_displacement <= 0.0:
            raise ValueError(
                f"max_target_displacement must be > 0, got {max_target_displacement}"
            )
        self.patience = patience
        self.step = step
        self.max_target_displacement = max_target_displacement

        self.target_displacement: float | None = None
        self._best_so_far: float | None = None
        self._stagnant_iterations: int = 0
        self._reporter = default_reporter()

    def set_reporter(self, reporter) -> None:
        """Attach a :class:`~go_diff.reporter.Reporter` for console output."""
        self._reporter = reporter

    @property
    def stagnant_iterations(self) -> int:
        """Consecutive calls with no improvement in ``best_so_far``."""
        return self._stagnant_iterations

    def get_guidance(self, temperature_schedule: TemperatureSchedule) -> None:
        """Always ``None``: this schedule never drives a literal guidance
        float, only :meth:`get_target_displacement`. Present so it satisfies
        the same interface :class:`NoveltySchedule` does.
        """
        return None

    def get_target_displacement(self, best_so_far: float | None) -> float | None:
        """Return the ``target_displacement`` to use for the next sampling
        call, updating the stagnation counter first.

        Parameters
        ----------
        best_so_far : float or None
            The lowest energy found across the whole run through the
            iteration just completed. ``None`` (no data yet) leaves guidance
            off without affecting the stagnation counter.

        Returns
        -------
        float or None
            ``None`` means "guidance off" (the caller should set
            ``guidance=0.0`` rather than pass ``target_displacement`` — the
            latter must be positive whenever ``guidance=None``). A positive
            float is the calibration target for the next call, in Ångström.
        """
        if best_so_far is None:
            return self.target_displacement

        if self._best_so_far is None or best_so_far < self._best_so_far - 1e-9:
            self._best_so_far = best_so_far
            self._stagnant_iterations = 0
            self.target_displacement = None
        else:
            self._stagnant_iterations += 1
            if self._stagnant_iterations >= self.patience:
                new_value = min(
                    (self.target_displacement or 0.0) + self.step,
                    self.max_target_displacement,
                )
                self._reporter.event(
                    "novelty",
                    f"stagnant {self._stagnant_iterations} iterations "
                    f"(patience={self.patience}): "
                    f"target_displacement {self.target_displacement} -> {new_value}",
                )
                self.target_displacement = new_value
                self._stagnant_iterations = 0

        return self.target_displacement
