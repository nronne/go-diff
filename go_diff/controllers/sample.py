"""Sampling controller for GO-Diff: decides when enough structures have been
collected based on the Effective Sample Size (ESS)."""

from __future__ import annotations

from go_diff.reporter import default_reporter
from go_diff.utils import boltzmann_weights, effective_sample_size


class SampleController:
    """Controls how many structures to sample per GO-Diff iteration.

    Sampling continues until either the ESS reaches *target_ess* or the total
    number of structures reaches *max_N*.  On the very first iteration
    (temperature = ``None``) sampling continues until *initial_N* structures
    are collected.

    Parameters
    ----------
    initial_N : int
        Minimum (and default) number of structures to sample when no
        temperature is available (first iteration).  Default: 32.
    max_N : int
        Hard upper limit on the number of structures per iteration.
        Default: 64.
    target_ess : float
        Target Effective Sample Size.  Sampling stops once the ESS computed
        from the current structures exceeds this value.  Default: 16.
    """

    def __init__(
        self,
        initial_N: int = 32,
        max_N: int = 64,
        target_ess: float = 16,
    ) -> None:
        self.initial_N = initial_N
        self.max_N = max_N
        self.target_ess = target_ess

        # ESS from the most recent continue_sampling() call, for callers
        # that want the final per-round value without recomputing it.
        self.last_ess: float | None = None
        self._reporter = default_reporter()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_reporter(self, reporter) -> None:
        """Attach a :class:`~go_diff.reporter.Reporter` for console output."""
        self._reporter = reporter

    def compute_weights(self, energies, temperature):
        """Compute Boltzmann importance weights.

        Delegates to :func:`go_diff.utils.boltzmann_weights`.
        """
        return boltzmann_weights(energies, temperature)

    def compute_ess(self, energies, temperature) -> float:
        """Compute the Effective Sample Size (ESS).

        Delegates to :func:`go_diff.utils.effective_sample_size`.
        """
        return effective_sample_size(energies, temperature)

    def continue_sampling(
        self,
        energies: list[float],
        temperature: float | None = None,
    ) -> bool:
        """Decide whether to sample more structures.

        Parameters
        ----------
        energies : list of float
            Energies of structures collected so far in the current iteration.
        temperature : float or None
            Current annealing temperature.  ``None`` indicates the first
            iteration (no Boltzmann weighting yet).

        Returns
        -------
        bool
            ``True`` if more structures should be sampled.
        """
        if len(energies) == 0:
            return True

        if len(energies) >= self.max_N:
            return False

        if temperature is None:
            keep_going = len(energies) < self.initial_N
            return keep_going

        current_ess = self.compute_ess(energies, temperature)
        self.last_ess = current_ess

        if current_ess < self.target_ess:
            self._reporter.event(
                "sampling",
                f"ESS {current_ess:.3f} below target {self.target_ess}, continuing",
            )
            return True

        self._reporter.event("sampling", f"ESS {current_ess:.3f} meets target, stopping")
        return False
