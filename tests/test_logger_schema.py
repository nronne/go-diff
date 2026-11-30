"""Pins the keyword contract between sample_stage()'s returned stage_info
dict and GODiffLogger.log_iteration()'s signature.

Before this test, nothing checked that the two agreed: run()'s three call
sites do ``log_iteration(i, **stage_info, ...)``, so a stage_info key that
log_iteration does not accept raises a TypeError only the first time that
code path actually runs -- and every test that exercises run() replaces
GODiffLogger with a MagicMock (see tests/test_nan_guard.py), which accepts
any keyword and would never catch the drift.
"""

from __future__ import annotations

import inspect

from go_diff.logger import GODiffLogger


def _log_iteration_keyword_names() -> set[str]:
    sig = inspect.signature(GODiffLogger.log_iteration)
    return {
        name
        for name, param in sig.parameters.items()
        if name not in ("self", "step")
    }


# The stage_info keys sample_stage() can populate, kept here (rather than
# imported from a running GODiff instance) so this test needs no AGeDi/torch
# stubbing at all -- it is a pure static check of the two signatures.
_STAGE_INFO_KEYS = {
    "temperature",
    "new_energies",
    "new_forces",
    "all_energies",
    "all_forces",
    "buffer_energies",
    "buffer_forces",
    "ess",
    "ess_ratio",
    "heat_capacity",
    "n_discarded_energy_window",
    "n_inpainted",
    "stagnant_iterations",
    "buffer_target_size",
    "archive_size",
    "novelty_guidance",
    "target_displacement",
    "cumulative_flops",
    "sampling_wall_s",
    "evaluation_wall_s",
    "selection_wall_s",
    "n_candidates",
    "refills",
    "selection_penalty",
    "selection_sigma",
    "selection_residual_crowding",
}

# Additional keywords run() supplies itself alongside **stage_info at its
# three log_iteration call sites.
_RUN_SUPPLIED_KEYS = {
    "iteration_wall_s",
    "training_wall_s",
    "nan_rollbacks",
    "nan_reason",
    "nan_global_step",
}


def test_every_stage_info_key_is_accepted_by_log_iteration():
    accepted = _log_iteration_keyword_names()
    unknown = _STAGE_INFO_KEYS - accepted
    assert not unknown, (
        f"log_iteration() does not accept stage_info key(s) {unknown}; "
        "run()'s **stage_info call would raise TypeError."
    )


def test_every_run_supplied_key_is_accepted_by_log_iteration():
    accepted = _log_iteration_keyword_names()
    unknown = _RUN_SUPPLIED_KEYS - accepted
    assert not unknown, (
        f"log_iteration() does not accept run()-supplied key(s) {unknown}."
    )


def test_log_iteration_has_no_required_keywords_beyond_the_raw_arrays():
    """Every keyword besides the raw per-structure arrays must default to
    None, so a stage_info dict missing an optional key (e.g. the
    selection-only fields on the direct-collection path) never raises
    TypeError for a missing argument."""
    sig = inspect.signature(GODiffLogger.log_iteration)
    required_arrays = {
        "temperature", "new_energies", "new_forces",
        "all_energies", "all_forces", "buffer_energies", "buffer_forces",
    }
    excluded = {"self", "step"} | required_arrays
    missing_default = [
        name
        for name, param in sig.parameters.items()
        if name not in excluded and param.default is inspect.Parameter.empty
    ]
    assert not missing_default, (
        f"log_iteration() keyword(s) {missing_default} have no default, "
        "so a stage_info dict omitting them would raise TypeError."
    )
