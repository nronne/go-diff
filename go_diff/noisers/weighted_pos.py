from typing import Dict, Optional

import torch
from agedi.diffusion.noisers import CellPositions, ConfinedCellPositions, Positions
from agedi.data import AtomsGraph


def zero_com_project(
    x: torch.Tensor,
    batch_idx: Optional[torch.Tensor],
    mobile: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Subtract the per-graph mean of *x* over the mobile atoms.

    Parameters
    ----------
    x : torch.Tensor, shape (n_atoms, 3)
        Per-atom vectors to project.
    batch_idx : torch.Tensor, shape (n_atoms,), optional
        Graph-membership index (``batch.batch``).  ``None`` treats all atoms as
        one graph.
    mobile : torch.Tensor, shape (n_atoms,), optional
        Boolean mask of atoms that are free to move.  When given, the mean is
        taken over mobile atoms only and frozen atoms are left untouched, so
        template atoms are not perturbed.  ``None`` treats every atom as mobile.

    Returns
    -------
    torch.Tensor
        *x* with the per-graph mean removed from its mobile rows.
    """
    if batch_idx is None:
        batch_idx = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)

    n_graphs = int(batch_idx.max().item()) + 1 if x.shape[0] > 0 else 0
    if n_graphs == 0:
        return x

    if mobile is None:
        weight = torch.ones(x.shape[0], 1, dtype=x.dtype, device=x.device)
    else:
        weight = mobile.to(x.dtype).view(-1, 1)

    index = batch_idx.view(-1, 1).expand(-1, x.shape[1])

    total = torch.zeros(n_graphs, x.shape[1], dtype=x.dtype, device=x.device)
    total.scatter_add_(0, index, x * weight)

    count = torch.zeros(n_graphs, 1, dtype=x.dtype, device=x.device)
    count.scatter_add_(0, batch_idx.view(-1, 1), weight)

    mean = total / count.clamp(min=1.0)
    return x - mean[batch_idx] * weight


class _WeightedLossMixin:
    """Mixin that replaces the standard position-score loss with a
    Boltzmann-weighted variant.

    Expects the batch to carry a ``weight`` attribute (one scalar weight per
    structure) that is broadcast to the per-atom level before computing the
    mean squared error between the predicted and target score.

    Two opt-in corrections, both off by default so existing models train
    exactly as before:

    ``zero_com_score``
        Project the network's position output onto the zero-COM subspace
        (over the mobile atoms), in both the training loss and every reverse
        step.  The training target is always zero-COM, so the network never
        learns to correct a COM drift, and the reverse step only projects the
        noise increment, not the score-driven part of the mean -- any COM
        component the head emits survives and, under VP, is amplified over
        the trajectory.  This is the translational-invariance projection from
        EDM (Hoogeboom et al., NeurIPS 2022, arXiv:2203.17003).  Matters for
        free clusters and molecules; a slab template already pins the frame.

    ``honor_prediction_type``
        Use the epsilon-form loss ``||score - noise||^2`` when
        ``prediction_type="epsilon"``.  Without it the loss is always the
        score form ``||noise + score*var||^2``, while the sampler converts
        the head output as epsilon -- flipping the sign and mis-scaling the
        magnitude.

    With either correction on, ``loss_weighting="min_snr"`` is honoured too;
    with both off it is ignored, as it always was.

    Parameters
    ----------
    zero_com_score : bool, optional
        Default ``False``.
    honor_prediction_type : bool, optional
        Default ``False``.
    *args, **kwargs
        Forwarded to the AGeDi positions noiser.
    """

    def __init__(
        self,
        *args,
        zero_com_score: bool = False,
        honor_prediction_type: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.zero_com_score = zero_com_score
        self.honor_prediction_type = honor_prediction_type

    def get_hparams(self) -> Dict:
        """Return hyperparameters, including the two correction switches."""
        return {
            **super().get_hparams(),
            "zero_com_score": self.zero_com_score,
            "honor_prediction_type": self.honor_prediction_type,
        }

    def _project(self, batch: AtomsGraph, x: torch.Tensor) -> torch.Tensor:
        """Zero-COM project *x* using the batch's graph index and mobile mask."""
        mask = getattr(batch, "mask", None)
        mobile = None if mask is None else ~mask.view(-1)
        return zero_com_project(x, getattr(batch, "batch", None), mobile)

    def _denoise(self, batch: AtomsGraph, delta_t: float, last: bool) -> AtomsGraph:
        """Optionally project the stored score, then run the standard reverse step.

        Projection is applied to the raw head output, which is correct for both
        parameterizations: for ``"score"`` it removes the COM component of the
        score, for ``"epsilon"`` it is the EDM projection of the predicted
        noise.  Either way the COM of the update is left to the (already
        zero-COM) noise increment.
        """
        if self.zero_com_score:
            key = self.key + "_score"
            batch[key] = self._project(batch, batch[key])
        return super()._denoise(batch, delta_t, last)

    def _loss(self, batch: AtomsGraph) -> torch.Tensor:
        """Compute the Boltzmann-weighted denoising score-matching loss.

        Parameters
        ----------
        batch : AtomsGraph
            The atomistic structure (or batch hereof) to be noised.

        Returns
        -------
        torch.Tensor
            Scalar loss value.
        """
        if self.zero_com_score or self.honor_prediction_type:
            return self._corrected_loss(batch)

        t = batch.time
        r_score = batch[self.key + "_score"]
        r_noise = batch[self.key + "_noise"]

        weights = batch.weight
        weights = weights.repeat_interleave(batch.n_atoms.view(-1), dim=0)

        var = self.sde.var(t)

        r_score = batch.apply_mask(r_score)

        return torch.mean(
            weights * torch.sum((r_noise + r_score * var) ** 2, dim=-1)
        )

    def _corrected_loss(self, batch: AtomsGraph) -> torch.Tensor:
        """Weighted loss with the enabled corrections applied.

        Mirrors :meth:`agedi.diffusion.noisers.PositionsNoiser._loss`
        (including ``loss_weighting``) but weights each structure's
        contribution by ``batch.weight``.
        """
        t = batch.time
        r_score = batch[self.key + "_score"]
        r_noise = batch[self.key + "_noise"]

        # view(-1) first so the result is (n_atoms,) whether ``weight`` is stored
        # as (n_graphs,) or (n_graphs, 1); it must broadcast against a
        # (n_atoms,) residual.
        weights = batch.weight.view(-1).repeat_interleave(batch.n_atoms.view(-1), dim=0)
        var = self.sde.var(t)

        r_score = batch.apply_mask(r_score)
        if self.zero_com_score:
            r_score = self._project(batch, r_score)

        if self.loss_weighting == "min_snr":
            snr = 1.0 / var - 1.0
            lt = torch.minimum(snr, torch.tensor(5.0, device=snr.device)).view(-1)
        else:
            lt = 1.0

        if self.honor_prediction_type and self.prediction_type == "epsilon":
            # Head predicts eps = (x_t - mu(t)*x_0)/sqrt(var(t)); plain MSE keeps
            # the gradient magnitude uniform across noise levels.
            residual = (r_score - r_noise) ** 2
        else:
            residual = (r_noise + r_score * var) ** 2

        return torch.mean(lt * weights * torch.sum(residual, dim=-1))


class WeightedConfinedCellPositions(_WeightedLossMixin, ConfinedCellPositions):
    """Boltzmann-weighted variant of :class:`agedi.diffusion.noisers.ConfinedCellPositions`.

    Assumes that the batch has a ``weight`` attribute.
    """
    pass


class WeightedCellPositions(_WeightedLossMixin, CellPositions):
    """Boltzmann-weighted variant of :class:`agedi.diffusion.noisers.CellPositions`.

    Unconfined, unlike :class:`WeightedConfinedCellPositions` -- for a fully
    periodic system with no z-confinement (e.g. a bulk crystal).

    Assumes that the batch has a ``weight`` attribute.
    """
    pass


class WeightedPositions(_WeightedLossMixin, Positions):
    """Boltzmann-weighted variant of :class:`agedi.diffusion.noisers.Positions`.

    Assumes that the batch has a ``weight`` attribute.  For free clusters and
    molecules pass ``zero_com_score=True``, and ``honor_prediction_type=True``
    with an epsilon-parameterized model.
    """
    pass
