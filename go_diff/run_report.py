"""Run-level artefacts that answer "how is the search going?" without needing
TensorBoard: a markdown progress table, a machine-readable metrics log, a
resolved-configuration snapshot, and a running trajectory of the best
structure found so far.

Complements :class:`~go_diff.logger.GODiffLogger` (which owns the TensorBoard
scalars and figures) rather than duplicating it -- these are the artefacts
meant to be read directly, by a person tailing a file or a script loading
JSON lines, without spinning up TensorBoard.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from ase import Atoms
from ase.io import Trajectory


class RunReport:
    """Owns ``progress.md``, ``metrics.jsonl``, ``config.yaml`` and ``best.traj``.

    Parameters
    ----------
    logdir : str or pathlib.Path
        Run directory these files are written into (the same directory
        :class:`~go_diff.GODiff` derives from ``trainer.log_dir``).
    layout_version : str
        Recorded in the ``progress.md`` header, so a run directory names the
        file-layout version it was written with.  Bump this if the layout
        changes again.  Default: ``"2"`` (per-iteration directories; version
        "1" was the flat, temperature-named layout).
    """

    def __init__(self, logdir: str | Path, layout_version: str = "2") -> None:
        self.logdir = Path(logdir)
        self.layout_version = layout_version

        self._progress_path = self.logdir / "progress.md"
        self._metrics_path = self.logdir / "metrics.jsonl"
        self._config_path = self.logdir / "config.yaml"
        self._best_traj_path = self.logdir / "best.traj"

        self._rows: list[dict[str, Any]] = []
        self._best_energy: float | None = None
        self._best_iteration: int | None = None
        self._stagnant_iterations: int = 0

        # Append mode + a flush after every write, so a SIGTERM-killed run
        # keeps every iteration completed before the kill -- the same
        # durability guarantee the Reporter gives the console output.
        self._metrics_file = open(self._metrics_path, "a")
        # Append mode: a running trajectory, one frame added per iteration.
        self._best_traj = Trajectory(str(self._best_traj_path), mode="a")

    # ------------------------------------------------------------------
    # Config snapshot
    # ------------------------------------------------------------------

    def write_config(self, config: dict[str, Any]) -> None:
        """Write *config* to ``config.yaml``, once, at run start.

        Values ``yaml.safe_dump`` cannot serialise (an AGeDi guidance config,
        a template ``Atoms`` object) are rendered with ``repr`` instead of
        failing the whole snapshot -- a run directory that is otherwise
        self-describing should not lose that just because one field is
        exotic.
        """

        def _safe(value: Any) -> Any:
            if isinstance(value, dict):
                return {k: _safe(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [_safe(v) for v in value]
            if value is None or isinstance(value, (bool, int, float, str)):
                return value
            return repr(value)

        with open(self._config_path, "w") as f:
            yaml.safe_dump(_safe(config), f, sort_keys=False)

    # ------------------------------------------------------------------
    # Per-iteration record
    # ------------------------------------------------------------------

    def record_iteration(
        self,
        iteration: int,
        *,
        temperature: float | None,
        n_new: int,
        best_energy: float | None,
        new_best_energy: float | None,
        buffer_size: int,
        all_data_size: int,
        ess: float | None,
        iteration_wall_s: float | None,
        checkpoint: bool,
        best_atoms: Atoms | None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Record one iteration's outcome to all four run-level artefacts.

        Parameters
        ----------
        iteration : int
            Outer-loop iteration index.
        temperature : float or None
            Annealing temperature *after* this iteration's update.
        n_new : int
            Number of structures newly evaluated this iteration.
        best_energy : float or None
            Best energy across the whole run through this iteration.
        new_best_energy : float or None
            Best energy among just this iteration's new structures.
        buffer_size : int
            Replay buffer size after this iteration.
        all_data_size : int
            Total accumulated structures after this iteration.
        ess : float or None
            Effective Sample Size for this iteration's new structures.
        iteration_wall_s : float or None
            Wall-clock time for the whole iteration.
        checkpoint : bool
            Whether this iteration wrote a ``model.ckpt`` (the
            ``checkpoint_every`` stride), so a kept checkpoint's temperature
            is findable from ``metrics.jsonl`` alone.
        best_atoms : ase.Atoms or None
            The current global-best structure, appended to ``best.traj``.
            ``None`` when there is no data yet (e.g. an empty first
            iteration).
        extra : dict or None
            Additional scalar fields folded into the ``metrics.jsonl`` row
            verbatim (heat capacity, stagnation counters, and the like) --
            kept separate from the required fields above so this method's
            signature does not have to grow with every new metric.
        """
        if best_energy is not None and (
            self._best_energy is None or best_energy < self._best_energy - 1e-9
        ):
            self._best_energy = best_energy
            self._best_iteration = iteration
            self._stagnant_iterations = 0
        elif best_energy is not None:
            self._stagnant_iterations += 1

        row: dict[str, Any] = dict(
            iter=iteration,
            T=temperature,
            n_new=n_new,
            best_E=best_energy,
            new_best_E=new_best_energy,
            buffer=buffer_size,
            all_data=all_data_size,
            ess=ess,
            wall_s=iteration_wall_s,
            checkpoint=checkpoint,
        )
        if extra:
            row.update(extra)
        self._rows.append(row)

        # metrics.jsonl: append one line, flush immediately.
        self._metrics_file.write(json.dumps(row) + "\n")
        self._metrics_file.flush()

        # best.traj: one frame per iteration, the global best so far.
        if best_atoms is not None:
            self._best_traj.write(best_atoms)

        self._write_progress()

    def _write_progress(self) -> None:
        """Rewrite progress.md in full.

        The file stays small (one row per iteration), so rewriting it every
        call is cheap and keeps the trailing "best so far" summary current --
        an append-only file could not do that without a second pass.
        """
        lines = [
            f"# GO-Diff run: {self.logdir.name} (layout v{self.layout_version})",
            "",
            "| it | T | new | best E | Δbest | buf | ESS | wall |",
            "|----|---|-----|--------|-------|-----|-----|------|",
        ]
        prev_best: float | None = None
        for row in self._rows:
            best_e = row["best_E"]
            delta = "" if prev_best is None or best_e is None else f"{best_e - prev_best:+.3f}"
            prev_best = best_e if best_e is not None else prev_best
            t = "—" if row["T"] is None else f"{row['T']:.3f}"
            best_e_s = "—" if best_e is None else f"{best_e:.3f}"
            ess_s = "—" if row["ess"] is None else f"{row['ess']:.1f}"
            wall_s = "—" if row["wall_s"] is None else f"{row['wall_s']:.0f}s"
            lines.append(
                f"| {row['iter']} | {t} | {row['n_new']} | {best_e_s} | {delta} | "
                f"{row['buffer']} | {ess_s} | {wall_s} |"
            )

        lines.append("")
        if self._best_energy is not None:
            lines.append(
                f"best so far: {self._best_energy:.3f} eV at iteration "
                f"{self._best_iteration} (stagnant {self._stagnant_iterations})"
            )

        with open(self._progress_path, "w") as f:
            f.write("\n".join(lines) + "\n")

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Flush and close the open file handles."""
        self._metrics_file.close()
        self._best_traj.close()
