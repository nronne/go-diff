"""Lightning callbacks that control training duration in GO-Diff."""

from __future__ import annotations

import math
import time
from typing import Any

import torch
from lightning.pytorch.callbacks import Callback
from torch.nn.functional import cosine_similarity
from torch_geometric.data import Batch

from go_diff.reporter import default_reporter


class MomentumConsensusStop(Callback):
    """Stop training when gradient momentum and current gradient diverge.

    After an initial warm-up phase (*min_steps*) the callback computes the
    cosine similarity between the current gradient and the first-moment
    estimate stored by the Adam/AdamW optimiser.  Training is halted when
    agreement has been below ``drop_factor × peak_agreement`` for *patience*
    consecutive steps.

    Parameters
    ----------
    min_steps : int
        Minimum number of training steps before the stopping criterion is
        evaluated.  Default: 50.
    patience : int
        Number of consecutive steps below the drop threshold before training
        is stopped.  Default: 100.
    drop_factor : float
        Fraction of the peak agreement that the current agreement must fall
        below (for *patience* steps) to trigger early stopping.  Default: 0.5.
    """

    def __init__(
        self,
        min_steps: int = 50,
        patience: int = 100,
        drop_factor: float = 0.5,
    ) -> None:
        super().__init__()
        self.min_steps = min_steps
        self.patience = patience
        self.drop_factor = drop_factor

        self.max_agreement: float = -1.0
        self.patience_counter: int = 0
        self.current_step: int = 0

        # Optional GODiffLogger for TensorBoard logging
        self._godiff_logger = None
        self._reporter = default_reporter()

    def set_logger(self, logger: Any) -> None:
        """Attach a GODiffLogger so agreement metrics are written to TensorBoard.

        Parameters
        ----------
        logger : GODiffLogger
            Logger instance to receive per-step metrics.
        """
        self._godiff_logger = logger

    def set_reporter(self, reporter: Any) -> None:
        """Attach a :class:`~go_diff.reporter.Reporter` for console output.

        Falls back to the process-wide default reporter when never called, so
        the callback stays usable outside a :class:`~go_diff.GODiff` run.
        """
        self._reporter = reporter

    def on_after_backward(self, trainer: Any, pl_module: Any) -> None:
        """Evaluate momentum–gradient agreement after each backward pass.

        Gradients are available in ``pl_module.parameters()`` at this point.
        Computes the cosine similarity between the current gradient vector and
        the Adam first-moment (momentum) vector and triggers early stopping
        when the agreement has been low for *patience* steps.
        """
        self.current_step += 1
        if self.current_step < self.min_steps:
            return

        # 1. Pull the optimizer (to access momentum states)
        # In manual optimization, you might have multiple; we'll take the first.
        opt = trainer.optimizers[0]
        
        grads = []
        momentums = []
        
        for p in pl_module.parameters():
            if p.grad is not None:
                # 'exp_avg' is the first moment (moving average) in Adam/AdamW
                state = opt.state[p]
                if 'exp_avg' in state:
                    grads.append(p.grad.detach().view(-1))
                    momentums.append(state['exp_avg'].detach().view(-1))

        if not grads or not momentums:
            return

        # 2. Vectorized Consensus Calculation
        g = torch.cat(grads)
        m = torch.cat(momentums)
        
        # Cosine similarity measures if the new gradient aligns with the trend
        agreement = torch.nn.functional.cosine_similarity(g, m, dim=0).item()

        # 3. Peak-to-Drop Logic
        if agreement > self.max_agreement:
            self.max_agreement = agreement
            self.patience_counter = 0
        else:
            self.patience_counter += 1

        # 4. Stopping logic
        if (self.patience_counter >= self.patience and 
            agreement < (self.drop_factor * self.max_agreement)):
            
            self._reporter.event(
                "train",
                f"consensus reached, peak agreement {self.max_agreement:.3f} "
                f"| current {agreement:.3f}",
            )
            trainer.should_stop = True

        if self._godiff_logger is not None:
            self._godiff_logger.log_training_step(
                trainer.global_step,
                agreement_current=agreement,
                agreement_max=self.max_agreement,
                patience_counter=self.patience_counter,
            )
            
        
    def on_train_start(self, trainer: Any, pl_module: Any) -> None:
        """Reset internal state at the start of each GO-Diff training stage."""
        self.max_agreement = -1.0
        self.patience_counter = 0
        self.current_step = 0


class AdaptiveRefinementStop(Callback):
    """Stop training when the gradient-agreement EMA has significantly dropped.

    Computes gradient agreement by splitting each mini-batch into two halves,
    running independent backward passes, and measuring the cosine similarity of
    the resulting gradient vectors.  Training stops when the exponential moving
    average (EMA) of the agreement has peaked and then fallen to less than half
    its peak value for *patience* consecutive check-points.

    Parameters
    ----------
    min_steps : int
        Global training step at which checking begins.  Default: 100.
    patience : int
        Number of consecutive low-agreement check-points before stopping.
        Default: 50.
    smooth_factor : float
        EMA smoothing coefficient (between 0 and 1).  Higher values give a
        smoother but more lagging estimate.  Default: 0.75.
    check_interval : int
        Interval in training steps between agreement evaluations.  Default: 1.
    """

    def __init__(
        self,
        min_steps: int = 100,
        patience: int = 50,
        smooth_factor: float = 0.75,
        check_interval: int = 1,
    ) -> None:
        super().__init__()
        self._min_steps = min_steps
        self.min_steps = min_steps
        self.patience = patience
        self.smooth_factor = smooth_factor
        self.check_interval = check_interval

        self.ema_agreement: float = 0.0
        self.max_agreement: float = -1.0
        self.patience_counter: int = 0

        # Optional GODiffLogger for TensorBoard logging
        self._godiff_logger = None
        self._reporter = default_reporter()

    def set_logger(self, logger: Any) -> None:
        """Attach a GODiffLogger so agreement metrics are written to TensorBoard.

        Parameters
        ----------
        logger : GODiffLogger
            Logger instance to receive per-step metrics.
        """
        self._godiff_logger = logger

    def set_reporter(self, reporter: Any) -> None:
        """Attach a :class:`~go_diff.reporter.Reporter` for console output."""
        self._reporter = reporter

    def on_train_batch_start(
        self,
        trainer: Any,
        pl_module: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """Evaluate gradient agreement and optionally stop training."""
        if trainer.global_step < self.min_steps or trainer.global_step % self.check_interval != 0:
            return

        if len(batch) < 4:
            return

        # 1. Calculate current agreement (using the split logic from before)
        current_agreement = self._calculate_split_agreement(trainer, pl_module, batch, batch_idx)
        
        # 2. Apply Exponential Moving Average (EMA) to smooth the noise
        self.ema_agreement = (self.smooth_factor * self.ema_agreement) + \
                             ((1 - self.smooth_factor) * current_agreement)

        # 3. Track the peak agreement reached in this iteration
        if self.ema_agreement > self.max_agreement:
            self.max_agreement = self.ema_agreement
            self.patience_counter = 0
        else:
            self.patience_counter += 1

        # 4. Log gradient-agreement metrics to TensorBoard
        if self._godiff_logger is not None:
            self._godiff_logger.log_training_step(
                trainer.global_step,
                agreement_current=current_agreement,
                agreement_ema=self.ema_agreement,
                agreement_max=self.max_agreement,
                patience_counter=self.patience_counter,
            )

        # 5. Logic: If agreement has significantly dropped from its peak, stop.
        # This means the model has finished learning the "consensus" and is now over-fitting.
        if self.patience_counter >= self.patience and self.ema_agreement < (0.5 * self.max_agreement):
            self._reporter.event(
                "train",
                f"agreement peaked at {self.max_agreement:.4f}, "
                f"dropped to {self.ema_agreement:.4f}, stopping",
            )
            trainer.should_stop = True
            
    def _calculate_split_agreement(
        self,
        trainer: Any,
        pl_module: Any,
        batch: Any,
        batch_idx: int,
    ) -> float:
        """Compute gradient cosine similarity by splitting the batch in two.

        Parameters
        ----------
        trainer : lightning.Trainer
        pl_module : lightning.LightningModule
        batch : list
            Current mini-batch (list of graph data objects).
        batch_idx : int

        Returns
        -------
        float
            Cosine similarity between the two half-batch gradients.
        """
        # 1. Split the batch into two independent halves
        half = len(batch) // 2

        opt = trainer.optimizers[0]
        # 2. Calculate Gradient A (First Half)
        pl_module.zero_grad()
        loss_a = pl_module.loss(Batch.from_data_list(batch[:half]), batch_idx)
        trainer.strategy.backward(loss_a["loss"], optimizer=opt)
        grad_a = self._get_flat_grad(pl_module)

        # 3. Calculate Gradient B (Second Half)
        pl_module.zero_grad()
        loss_b = pl_module.loss(Batch.from_data_list(batch[half:]), batch_idx)
        trainer.strategy.backward(loss_b["loss"], optimizer=opt)
        grad_b = self._get_flat_grad(pl_module)

        # 4. Compute Agreement (Cosine Similarity)
        grad_a /= torch.norm(grad_a)
        grad_b /= torch.norm(grad_b)
        agreement = cosine_similarity(grad_a.unsqueeze(0), grad_b.unsqueeze(0)).item()
        pl_module.zero_grad()
        
        return agreement



    def _get_flat_grad(self, pl_module: Any) -> torch.Tensor:
        """Flatten all model gradients into a single 1-D tensor."""
        grads = []
        for param in pl_module.parameters():
            if param.grad is not None:
                grads.append(param.grad.view(-1))
        return torch.cat(grads) if grads else torch.tensor([])


    def on_train_start(self, trainer: Any, pl_module: Any) -> None:
        """Reset internal state at the start of each GO-Diff training stage.

        *min_steps* is offset by the current global step so the warm-up
        period is restarted relative to the current Lightning global step.
        """
        self.ema_agreement = 0.0
        self.max_agreement = -1.0
        self.patience_counter = 0
        self.min_steps = trainer.global_step + self._min_steps

    def reset(self, trainer: Any) -> None:
        """Reset internal state; *min_steps* is offset by the current global step.

        .. deprecated::
            Call :meth:`on_train_start` or rely on the Lightning callback
            mechanism instead.  This method is kept for backwards compatibility
            but will be removed in a future release.
        """
        self.on_train_start(trainer, None)

class FlopsAndTimingCallback(Callback):
    """Lightning callback that tracks per-training-step wall-time and estimates
    FLOPs via ``torch.profiler`` for the first ``profile_steps`` steps of each
    GO-Diff iteration.

    For each iteration, ``torch.profiler`` actively captures FLOPs for the first
    ``profile_steps`` training steps.  After that window the running-mean
    FLOPs/step estimate is reused for all remaining steps, keeping the profiling
    overhead negligible.  Calling :py:meth:`reset` at the start of a new
    iteration restarts the profiling window so the estimate stays up-to-date as
    the model evolves.

    Parameters
    ----------
    profile_steps : int
        Number of steps to actively profile with ``torch.profiler`` per
        iteration (default: 5).
    """

    def __init__(self, profile_steps: int = 5):
        super().__init__()
        self.profile_steps = profile_steps
        self._step_start: float = 0.0
        self._profiling_steps_done: int = 0
        self._flops_estimates: list = []
        self._flops_per_step: float = 0.0
        self._cumulative_flops: float = 0.0
        self._profiler = None
        self._profiler_available: bool = True
        self._godiff_logger = None

    def set_logger(self, logger) -> None:
        """Attach a GODiffLogger for TensorBoard logging."""
        self._godiff_logger = logger

    @property
    def cumulative_flops(self) -> float:
        """Total estimated FLOPs across every training step so far.

        Deliberately **not** reset by :meth:`reset` -- that only restarts the
        per-iteration profiling window, so this keeps accumulating for the
        life of the run and is meaningful to surface in a per-iteration
        summary.
        """
        return self._cumulative_flops

    def reset(self) -> None:
        """Reset per-iteration profiling counters.

        Called at the start of each new GO-Diff iteration so the FLOPs
        estimate is refreshed for the new model state.
        """
        self._profiling_steps_done = 0
        self._flops_estimates = []

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self._step_start = time.perf_counter()
        # Profile only the first `profile_steps` steps per iteration.
        # This callback is placed *after* AdaptiveRefinementStop in the
        # callbacks list so the gradient-agreement extra backward passes are
        # not included in the FLOPs estimate.
        if self._profiler_available and self._profiling_steps_done < self.profile_steps:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if torch.cuda.is_available():
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            try:
                self._profiler = torch.profiler.profile(
                    activities=activities,
                    with_flops=True,
                    record_shapes=True,
                )
                self._profiler.__enter__()
            except Exception:
                self._profiler_available = False
                self._profiler = None

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step_wall_s = time.perf_counter() - self._step_start
        step_flops = None

        if self._profiler is not None:
            try:
                self._profiler.__exit__(None, None, None)
                raw_flops = float(
                    sum(e.flops for e in self._profiler.key_averages() if e.flops > 0)
                )
                self._flops_estimates.append(raw_flops)
                self._profiling_steps_done += 1
                self._flops_per_step = (
                    sum(self._flops_estimates) / len(self._flops_estimates)
                )
                step_flops = raw_flops
            except Exception:
                self._profiler_available = False
            finally:
                self._profiler = None
        elif self._flops_per_step > 0:
            step_flops = self._flops_per_step

        if step_flops is not None:
            self._cumulative_flops += step_flops

        if self._godiff_logger is not None:
            self._godiff_logger.log_training_step(
                trainer.global_step,
                step_wall_s=step_wall_s,
                step_flops=step_flops,
                cumulative_flops=self._cumulative_flops if step_flops is not None else None,
            )


# ---------------------------------------------------------------------------
# Non-finite (NaN / inf) training guard
# ---------------------------------------------------------------------------

def _is_finite_scalar(value: Any) -> bool:
    """Return ``True`` when *value* converts to a finite float.

    Values that cannot be converted at all (``None``, an object with no
    ``__float__``) are reported as finite: this guard exists to catch numbers
    that have gone bad, not to complain about things it cannot measure.
    """
    if value is None:
        return True
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return True


def _extract_loss(outputs: Any) -> Any:
    """Pull the loss out of a Lightning ``training_step`` return value.

    AGeDi's :meth:`agedi.diffusion.Agedi.training_step` returns a bare tensor,
    but Lightning also permits a dict with a ``"loss"`` key.  Both are handled.
    """
    if isinstance(outputs, dict):
        return outputs.get("loss")
    return outputs


def model_is_finite(module: Any) -> bool:
    """Return ``True`` when every parameter and buffer of *module* is finite.

    A backstop for :class:`NaNGuard`: it catches a model that was already
    poisoned before the guard was watching, or by a code path the guard's
    hooks do not cover.

    Modules that cannot be introspected (no ``parameters()``, or a mock in a
    test) are reported as finite — an unmeasurable model is not evidence of a
    broken one, and :class:`NaNGuard` remains the primary detector.
    """
    tensors = []
    for attr in ("parameters", "buffers"):
        getter = getattr(module, attr, None)
        if getter is None:
            continue
        try:
            tensors.extend(list(getter()))
        except TypeError:
            return True

    for tensor in tensors:
        try:
            if not bool(torch.isfinite(tensor).all()):
                return False
        except (TypeError, AttributeError):
            continue
    return True


class NaNGuard(Callback):
    """Stop training the moment the loss, gradients or parameters go non-finite.

    Once a diffusion run produces ``nan`` nothing in the default stack notices.
    :class:`MomentumConsensusStop` computes a cosine similarity that is itself
    ``nan``, and *both* of its comparisons — ``agreement > max_agreement`` and
    ``agreement < drop_factor * max_agreement`` — are ``False`` for ``nan``, so
    its stopping condition can never fire.  ``ReduceLROnPlateau`` sees a
    ``val_loss`` that never improves and merely decays the learning rate.  The
    run then trains on garbage until its wall-clock limit expires.

    This callback trips on the first non-finite value it sees, sets
    ``trainer.should_stop`` and records why.  :class:`~go_diff.GODiff` reads
    :attr:`triggered` after each training stage and, when it is set, restores
    the model from the last known-good state and retries the iteration.

    Note that ``trainer.should_stop`` is only honoured at the next batch
    boundary, so the offending optimiser step still lands and the model is
    very likely already poisoned.  That is fine — the model is restored from
    the safe state regardless.  Tripping early is what saves the remaining
    wall-clock budget.

    Parameters
    ----------
    check_gradients : bool
        Also sweep the gradients before every optimiser step.  This catches a
        blow-up one step earlier than the loss does, at the cost of one pass
        over the gradients per step.  Default: ``True``.
    check_parameters_on_end : bool
        Sweep the model parameters once when training ends, catching a model
        that went non-finite without any of the per-step hooks seeing it.
        Default: ``True``.

    Attributes
    ----------
    triggered : bool
        Whether the guard has tripped during the current training stage.
    reason : str or None
        Human-readable description of what went non-finite.
    global_step_at_trip : int or None
        ``trainer.global_step`` at the moment the guard tripped.
    """

    def __init__(
        self,
        check_gradients: bool = True,
        check_parameters_on_end: bool = True,
    ) -> None:
        super().__init__()
        self.check_gradients = check_gradients
        self.check_parameters_on_end = check_parameters_on_end

        self.triggered: bool = False
        self.reason: str | None = None
        self.global_step_at_trip: int | None = None
        self._reporter = default_reporter()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_reporter(self, reporter: Any) -> None:
        """Attach a :class:`~go_diff.reporter.Reporter` for console output."""
        self._reporter = reporter

    def reset(self) -> None:
        """Clear the tripped state so the next training stage starts clean."""
        self.triggered = False
        self.reason = None
        self.global_step_at_trip = None

    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------

    def on_train_start(self, trainer: Any, pl_module: Any) -> None:
        """Reset internal state at the start of each GO-Diff training stage."""
        self.reset()

    def on_train_batch_end(
        self,
        trainer: Any,
        pl_module: Any,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """Trip when the training loss for this batch is not finite."""
        loss = _extract_loss(outputs)
        if not _is_finite_scalar(loss):
            self._trip(trainer, f"training loss is {float(loss)}")

    def on_before_optimizer_step(
        self,
        trainer: Any,
        pl_module: Any,
        optimizer: Any,
    ) -> None:
        """Trip when any gradient is not finite, before it reaches the weights."""
        if not self.check_gradients or self.triggered:
            return

        for name, param in self._named_parameters(pl_module):
            grad = getattr(param, "grad", None)
            if grad is None:
                continue
            try:
                finite = bool(torch.isfinite(grad).all())
            except (TypeError, AttributeError):
                continue
            if not finite:
                self._trip(trainer, f"non-finite gradient on parameter {name!r}")
                return

    def on_train_end(self, trainer: Any, pl_module: Any) -> None:
        """Trip when the trained model carries non-finite parameters."""
        if not self.check_parameters_on_end or self.triggered:
            return
        if not model_is_finite(pl_module):
            self._trip(trainer, "model parameters are non-finite after training")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _named_parameters(pl_module: Any):
        """Yield ``(name, parameter)`` pairs, tolerating modules without them."""
        getter = getattr(pl_module, "named_parameters", None)
        if getter is None:
            return []
        try:
            return list(getter())
        except TypeError:
            return []

    def _trip(self, trainer: Any, reason: str) -> None:
        """Record *reason* and ask the trainer to stop."""
        self.triggered = True
        self.reason = reason
        self.global_step_at_trip = getattr(trainer, "global_step", None)
        self._reporter.warn(
            "nan-guard",
            f"{reason} at step {self.global_step_at_trip}, "
            "stopping this training stage",
        )
        trainer.should_stop = True

