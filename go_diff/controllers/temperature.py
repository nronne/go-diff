"""Temperature scheduling for GO-Diff annealing."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from go_diff.reporter import default_reporter


class TemperatureSchedule:
    """Adaptive temperature schedule for Boltzmann-weighted diffusion training.

    The temperature is initialised from the standard deviation of the first
    batch of energies and is then adapted each iteration based on the
    dimensionless heat capacity C(T) = Var(E) / T².

    * When C > 1 the energy landscape is still "rough" – apply a *slow*
      (conservative) cooling factor.
    * When C ≤ 1 the distribution is narrow – apply a *fast* (aggressive)
      cooling factor to anneal more quickly.

    Two mechanisms exist to stop the ladder collapsing onto a local mode
    before the buffer's diversity has caught up, both off by default so
    existing configurations are unaffected:

    * **``T_min``** floors the temperature: cooling never takes it below this
      value, no matter how narrow the sampled batch looks. Useful when the
      quantity driving C — the variance of a *selected* or otherwise
      already-narrowed batch — systematically underestimates the roughness
      of the true landscape, which drives cooling far faster than the search
      actually warrants.
    * **Reheating** raises the temperature back up (by ``reheat_factor``,
      capped at the initial temperature) after ``reheat_patience``
      consecutive calls to :py:meth:`next` with no improvement in the
      best-energy-so-far passed in via ``best_so_far``. This is the standard
      simulated-annealing response to getting stuck: widen the Boltzmann
      window again so the buffer and the generator can explore away from the
      mode they collapsed onto, rather than spending the rest of the budget
      refining a wrong answer.

    Parameters
    ----------
    k : float
        Scale factor applied to the initial temperature estimate
        (``T₀ = k · std(E)``).  Default: 1.0.
    fast : float
        Multiplicative cooling factor used when C ≤ 1 (< 1 means cooling).
        Default: 0.5.
    slow : float
        Multiplicative cooling factor used when C > 1 (< 1 means cooling).
        Default: 0.95.
    T_min : float
        Floor on the temperature. Cooling (``fast``/``slow``) never takes
        :attr:`temperature` below this value. ``0.0`` (default) disables the
        floor, matching the original unbounded-cooling behaviour.
    reheat_patience : int or None
        Number of consecutive stagnant :py:meth:`next` calls (no improvement
        in ``best_so_far``) that trigger a reheat. ``None`` (default)
        disables reheating entirely — ``best_so_far`` is then optional and
        ignored even if supplied.
    reheat_factor : float
        Multiplicative factor applied to the temperature on a reheat.
        Should be ``> 1``. The result is capped at the schedule's initial
        temperature (``T`` after the first call to :py:meth:`next`), so a
        reheat can never push the ladder above where it started. Default:
        2.0.
    """

    def __init__(
        self,
        k: float = 1.0,
        fast: float = 0.5,
        slow: float = 0.95,
        T_min: float = 0.0,
        reheat_patience: int | None = None,
        reheat_factor: float = 2.0,
    ) -> None:
        self.k = k
        self.fast = fast
        self.slow = slow
        self.T_min = float(T_min)
        self.reheat_patience = reheat_patience
        self.reheat_factor = float(reheat_factor)

        self.temperature: float | None = None
        self.history: list[float] = []

        self._initial_temperature: float | None = None
        self._best_so_far: float | None = None
        self._stagnant_iterations: int = 0

        # Heat capacity from the most recent next() call, for callers (the
        # per-iteration summary, the logger) that want it without
        # recomputing it themselves. None until next() has updated once.
        self.last_heat_capacity: float | None = None

        self._reporter = default_reporter()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_reporter(self, reporter) -> None:
        """Attach a :class:`~go_diff.reporter.Reporter` for console output."""
        self._reporter = reporter

    @property
    def stagnant_iterations(self) -> int:
        """Consecutive :py:meth:`next` calls with no improvement in ``best_so_far``."""
        return self._stagnant_iterations

    def get_temperature(self) -> float:
        """Return the current temperature.

        Raises
        ------
        ValueError
            If :py:meth:`next` has not been called yet.
        """
        if self.temperature is None:
            raise ValueError(
                "Temperature schedule not initialised – call next() first."
            )
        return float(self.temperature)

    def next(self, energies: ArrayLike, best_so_far: float | None = None) -> float:
        """Update the temperature given the current batch of energies.

        On the first call the temperature is initialised as
        ``T = k · std(energies)``.  On subsequent calls it is multiplied by
        *slow* or *fast* depending on the heat capacity, then floored at
        ``T_min`` and, if the search has stagnated for ``reheat_patience``
        calls, reheated.

        Parameters
        ----------
        energies : array-like of float
            Scalar potential energies (eV) of the sampled structures.
        best_so_far : float or None, optional
            The lowest energy found across the whole run through this
            iteration (i.e. including *energies*). Only consulted when
            ``reheat_patience`` is set; a run that never supplies it simply
            never reheats. Passing it on the very first call seeds the
            stagnation tracker without affecting the initial temperature.

        Returns
        -------
        float
            The new temperature after the update.
        """
        energies = np.asarray(energies, dtype=float)
        if self.temperature is None:
            self.temperature = float(max(np.std(energies) * self.k, 1e-6))
            self._initial_temperature = self.temperature
        else:
            C = self._compute_heat_capacity(energies)
            self.last_heat_capacity = C
            self._reporter.event(
                "temp",
                f"T={self.temperature:.4f}  var={float(np.var(energies)):.4f}  "
                f"std={float(np.std(energies)):.4f}  C={float(C):.4f}",
            )
            if C > 1:
                self.temperature *= self.slow
            else:
                self.temperature *= self.fast

            if self.T_min > 0.0 and self.temperature < self.T_min:
                self.temperature = self.T_min

            self._maybe_reheat(best_so_far)

        self._update_stagnation(best_so_far)
        self.history.append(float(self.temperature))
        return float(self.temperature)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_heat_capacity(self, energies: np.ndarray) -> float:
        """Dimensionless heat capacity C(T) = Var(E) / T².

        Parameters
        ----------
        energies : np.ndarray
            Array of scalar energies.

        Returns
        -------
        float
            The estimated heat capacity.
        """
        variance = float(np.var(energies))
        return variance / (self.temperature ** 2 + 1e-8)

    def _update_stagnation(self, best_so_far: float | None) -> None:
        """Track consecutive non-improving calls, for :py:meth:`_maybe_reheat`."""
        if best_so_far is None:
            return
        if self._best_so_far is None or best_so_far < self._best_so_far - 1e-9:
            self._best_so_far = best_so_far
            self._stagnant_iterations = 0
        else:
            self._stagnant_iterations += 1

    def _maybe_reheat(self, best_so_far: float | None) -> None:
        """Reheat the temperature if the search has stagnated too long.

        Uses the stagnation count *before* this call's ``best_so_far`` is
        folded in by :py:meth:`_update_stagnation` (called right after), so
        an iteration that finally improves never triggers a same-step
        reheat.
        """
        if self.reheat_patience is None or best_so_far is None:
            return
        if self._stagnant_iterations >= self.reheat_patience:
            new_temperature = min(
                self.temperature * self.reheat_factor, self._initial_temperature
            )
            self._reporter.event(
                "temp",
                f"reheating after {self._stagnant_iterations} stagnant iterations "
                f"(patience={self.reheat_patience}): "
                f"T {self.temperature:.4f} -> {new_temperature:.4f}",
            )
            self.temperature = new_temperature
            self._stagnant_iterations = 0
