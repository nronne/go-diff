"""Stagnation-escalated schedule for force-field guided sampling."""

from __future__ import annotations

from go_diff.reporter import default_reporter


class ForcefieldGuidanceSchedule:
    """Escalate force-field guidance while the search is stuck; relax it
    back to off the moment it isn't.

    Force-field guidance (:class:`~agedi.diffusion.ForcefieldGuidanceConfig`)
    nudges the reverse-diffusion trajectory toward lower *predicted* energy
    using the regressor's own gradient -- the one mechanism in this pipeline
    that can push generation toward a region the score model would not
    otherwise have proposed, rather than just reweighting or reselecting
    among what it already produces. That is also exactly why it is risky to
    leave on all the time: the regressor is only calibrated near its
    training data (the buffer), so its gradient far from that is the part of
    the model most likely to be wrong, and guidance trusts that gradient
    every step of every trajectory it is applied to.

    This schedule makes guidance a rescue mechanism rather than a constant
    risk: it starts at ``0.0`` and only turns on after the search has gone
    ``patience`` iterations without a new best, escalating by ``step`` every
    further ``patience`` stagnant iterations, capped at ``max_guidance``. The
    instant a new best is found, it drops back to ``0.0`` and the counter
    resets -- guidance is never active while things are already working.
    Same stagnation-tracking pattern as
    :class:`~go_diff.controllers.weighting.BufferEvictionSchedule` and
    :class:`~go_diff.controllers.NoveltyGuidanceSchedule`.

    This schedule only drives the ``guidance`` scale.  The per-step
    displacement cap (``max_step_size`` on
    :class:`~agedi.diffusion.ForcefieldGuidanceConfig`) is a separate,
    complementary safety knob -- set it directly on the
    :class:`~agedi.diffusion.ForcefieldGuidanceConfig` passed in
    ``sample_config``; this schedule leaves it untouched.

    Parameters
    ----------
    patience : int
        Consecutive stagnant iterations (no improvement in ``best_so_far``)
        before turning guidance on, and again between each further
        escalation while still stuck. Default: ``6``, matching
        :class:`~go_diff.controllers.NoveltyGuidanceSchedule` /
        :class:`~go_diff.controllers.weighting.BufferEvictionSchedule`.
    step : float
        Amount ``guidance`` grows by at each escalation. Default: ``0.05`` --
        a conservative first step, since guidance was never validated above
        ``0.5`` in this project (and crashed there, on an earlier, less
        stable recipe) and has otherwise been off throughout.
    max_guidance : float
        Cap on ``guidance``. Default: ``0.3``.

    Examples
    --------
    ::

        from go_diff.controllers import ForcefieldGuidanceSchedule

        GODiff(
            ...,
            forcefield_guidance_schedule=ForcefieldGuidanceSchedule(
                patience=6, step=0.05, max_guidance=0.3
            ),
        )
    """

    def __init__(
        self,
        patience: int = 6,
        step: float = 0.05,
        max_guidance: float = 0.3,
    ) -> None:
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        if step <= 0.0:
            raise ValueError(f"step must be > 0, got {step}")
        if max_guidance <= 0.0:
            raise ValueError(f"max_guidance must be > 0, got {max_guidance}")

        self.patience = patience
        self.step = step
        self.max_guidance = max_guidance

        self.guidance: float = 0.0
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

    def get_guidance(self, best_so_far: float | None) -> float:
        """Update the stagnation counter and return the guidance scale to
        use for this iteration's sampling call.

        Parameters
        ----------
        best_so_far : float or None
            The lowest energy found across the whole run through the
            iteration just completed. ``None`` (no data yet) leaves
            ``guidance`` unchanged without affecting the stagnation counter.

        Returns
        -------
        float
            ``guidance`` to use, in ``[0, max_guidance]``.
        """
        if best_so_far is None:
            return self.guidance

        if self._best_so_far is None or best_so_far < self._best_so_far - 1e-9:
            self._best_so_far = best_so_far
            self._stagnant_iterations = 0
            self.guidance = 0.0
        else:
            self._stagnant_iterations += 1
            if self._stagnant_iterations >= self.patience:
                new_value = min(self.guidance + self.step, self.max_guidance)
                self._reporter.event(
                    "forcefield",
                    f"stagnant {self._stagnant_iterations} iterations "
                    f"(patience={self.patience}): guidance "
                    f"{self.guidance:.3f} -> {new_value:.3f}",
                )
                self.guidance = new_value
                self._stagnant_iterations = 0

        return self.guidance
