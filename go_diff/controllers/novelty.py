"""Annealing schedule for feature-space novelty guidance."""

from __future__ import annotations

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
