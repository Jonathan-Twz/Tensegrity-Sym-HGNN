from torchmetrics import Metric
import torch
import numpy as np
import sklearn.metrics
import torch.nn.functional as F
from typing import Optional, List, Tuple

class CrossEntropyLossMetric(Metric):
    """Cross entropy loss averaged over batches with an optional
    additional L1 penalty on the difference between logits and a one-hot
    encoding of the targets.

    Added penalty term: gamma * |logits - one_hot(target)| (summed over
    elements in the batch). Set ``gamma=0`` (default) to recover the
    original behaviour.
    """

    def __init__(self, gamma: float = 0.0):
        """Parameters
        ----------
        gamma : float, default 0.0
            Strength of the logits-to-target one-hot L1 penalty term.
            ``0`` disables the penalty.
        """
        super().__init__()
        self.add_state("summed_loss", default=torch.tensor(0, dtype=torch.float64), dist_reduce_fx="sum")
        self.add_state("total_num", default=torch.tensor(0, dtype=torch.float64), dist_reduce_fx="sum")
        self.loss_fn = torch.nn.CrossEntropyLoss(reduction='sum')
        self.gamma = float(gamma)

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        if preds.size(0) != target.size(0):
            raise ValueError("Both tensors must have the same number of batches.")
        # Cross entropy part
        loss = self.loss_fn(preds, target)
        # Optional logits vs one-hot target L1 penalty
        if self.gamma != 0.0:
            num_classes = preds.size(1)
            # create one-hot on same device / dtype float
            one_hot = torch.nn.functional.one_hot(target, num_classes=num_classes).to(preds.dtype)
            penalty = torch.abs(preds - one_hot).sum() * self.gamma
            loss = loss + penalty
        self.summed_loss += loss
        self.total_num += preds.shape[0]

    def compute(self) -> torch.Tensor:
        return self.summed_loss.float() / self.total_num
    
class BinaryF1Score(Metric):
    """
    Computes the Binary F1 Score.
    """

    def __init__(self):
        super().__init__()
        self.add_state("tp_total", default=torch.tensor(0, dtype=torch.int), dist_reduce_fx="sum")
        self.add_state("fn_total", default=torch.tensor(0, dtype=torch.int), dist_reduce_fx="sum")
        self.add_state("fp_total", default=torch.tensor(0, dtype=torch.int), dist_reduce_fx="sum")
        self.add_state("tn_total", default=torch.tensor(0, dtype=torch.int), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        if preds.size(0) != target.size(0):
            raise ValueError("Both tensors must have the same number of batches.")

        # Update TP, FN, FP, TN
        tn, fp, fn, tp = np.ravel(sklearn.metrics.confusion_matrix(
                                  target.cpu(), preds.cpu(), labels=[0, 1], normalize=None), "C")
        self.tp_total += tp
        self.fn_total += fn
        self.fp_total += fp
        self.tn_total += tn

    def compute(self) -> torch.Tensor:
        precision = self.tp_total / (self.tp_total + self.fp_total) 
        recall = self.tp_total / (self.tp_total + self.fn_total)
        return torch.nan_to_num(2 * (precision * recall) / (precision + recall))

class BCEWithLogitsLossMetric(Metric):
    """Binary cross entropy with logits averaged over batches with an
    optional additional L1 penalty on the raw logits difference to the
    binary targets.

    Added penalty term: gamma * |logits - target| (summed over elements
    in the batch). Set ``gamma=0`` (default) to recover the original
    behaviour.
    """

    def __init__(self, pos_weight=None, gamma: float = 0.0):
        """Parameters
        ----------
        pos_weight : torch.Tensor, optional
            Per-class weight for positive examples (standard PyTorch
            BCEWithLogitsLoss argument).
        gamma : float, default 0.0
            Strength of the logits-to-target L1 penalty term. ``0``
            disables the penalty.
        """
        super().__init__()
        self.add_state("summed_loss", default=torch.tensor(0, dtype=torch.float64), dist_reduce_fx="sum")
        self.add_state("total_num", default=torch.tensor(0, dtype=torch.float64), dist_reduce_fx="sum")
        self.loss_fn = torch.nn.BCEWithLogitsLoss(reduction='sum', pos_weight=pos_weight)
        self.gamma = float(gamma)

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        """Update metric with a new batch.

        Parameters
        ----------
        preds : torch.Tensor
            Raw logits of shape (batch_size, num_classes) or broadcastable to target.
        target : torch.Tensor
            Binary targets (0/1) with same shape as preds (except possible flattening).
        """
        if preds.size(0) != target.size(0):
            raise ValueError("Both tensors must have the same number of batches.")
        target_float = target.float()
        loss = self.loss_fn(preds, target_float)
        if self.gamma != 0.0:
            penalty = torch.abs(preds - target_float).sum() * self.gamma
            loss = loss + penalty
        self.summed_loss += loss
        self.total_num += preds.shape[0]

    def compute(self) -> torch.Tensor:
        return self.summed_loss.float() / self.total_num


class CombinedMultiLabelLossMetric(Metric):
    """
    Combined loss for multi-label (6x1) logits:
      total = w_bce * L_bce + w_afl * L_afl + w_tversky * L_tversky
              + w_reg * L_struct + gamma_l1 * L1(logits, target)

    - L_bce: weighted BCE on sigmoid probs, supports pos_weight (tensor) + neg_weight (scalar)
    - L_afl: Asymmetric Focal Loss, gamma_neg > gamma_pos can suppress False Positives (FP)
    - L_tversky: Tversky(alpha, beta), alpha > beta emphasizes reducing FP
    - L_struct: Structural priors (mutual exclusion/cardinality/at least one)
    - L1: Element-wise L1 penalty of |logits - target|
    """

    def __init__(
        self,
        num_classes: int = 6,
        # BCE weights
        pos_weight: Optional[torch.Tensor] = None,   # shape [C] or broadcastable
        neg_weight: float = 1.0,
        # focal
        focal_gamma_pos: float = 0.0,
        focal_gamma_neg: float = 2.0,
        # tversky
        tversky_alpha: float = 0.7,
        tversky_beta: float = 0.3,
        # structural priors
        mutex_pairs: Optional[List[Tuple[int, int]]] = None,  # e.g. [(0,1)]
        cardinality_k: Optional[int] = None,                  # Expect approx k items to be 1 per sample (nullable)
        at_least_one: bool = False,                           # At least one item is 1
        # top-level weights
        w_bce: float = 0.6,
        w_afl: float = 0.2,
        w_tversky: float = 0.2,
        w_reg: float = 0.05,
        # extra penalty like your example
        gamma_l1: float = 0.0,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.num_classes = int(num_classes)

        # states for reduction over batches
        self.add_state("summed_loss", default=torch.tensor(0, dtype=torch.float64), dist_reduce_fx="sum")
        self.add_state("total_num",   default=torch.tensor(0, dtype=torch.float64), dist_reduce_fx="sum")

        # store configs
        self.pos_weight = pos_weight
        self.neg_weight = float(neg_weight)

        self.focal_gamma_pos = float(focal_gamma_pos)
        self.focal_gamma_neg = float(focal_gamma_neg)

        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta  = float(tversky_beta)

        self.mutex_pairs   = mutex_pairs or []
        self.cardinality_k = cardinality_k
        self.at_least_one  = bool(at_least_one)

        self.w_bce     = float(w_bce)
        self.w_afl     = float(w_afl)
        self.w_tversky = float(w_tversky)
        self.w_reg     = float(w_reg)

        self.gamma_l1  = float(gamma_l1)
        self.eps       = float(eps)

    # ---------------- helpers ----------------
    def _bce_weighted_sum(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Weighted BCE on probabilities with per-element weights:
          weight = pos_weight[c] if y==1 else neg_weight
        reduction='sum'
        """
        probs = torch.sigmoid(logits)
        if self.pos_weight is not None:
            pw = self.pos_weight.to(probs.device, probs.dtype).view(1, -1)
            w_pos = pw.expand_as(probs)
        else:
            w_pos = torch.ones_like(probs)

        w_neg = torch.full_like(probs, self.neg_weight)
        weight = torch.where(target.bool(), w_pos, w_neg)
        return F.binary_cross_entropy(probs, target.float(), weight=weight, reduction='sum')

    def _asymmetric_focal_sum(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Asymmetric Focal Loss (sum over all elements).
        """
        p = torch.sigmoid(logits).clamp(min=self.eps, max=1 - self.eps)
        y = target.float()
        pos_term = y * torch.pow(1 - p, self.focal_gamma_pos) * torch.log(p)
        neg_term = (1 - y) * torch.pow(p, self.focal_gamma_neg) * torch.log(1 - p)
        return -(pos_term + neg_term).sum()

    def _tversky_sum(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Per-sample Tversky, then sum over batch.
        """
        p = torch.sigmoid(logits)
        y = target.float()
        tp = (p * y).sum(dim=1)                      # [B]
        fp = (p * (1 - y)).sum(dim=1)                # [B]
        fn = ((1 - p) * y).sum(dim=1)                # [B]
        t = (tp + self.eps) / (tp + self.tversky_alpha * fp + self.tversky_beta * fn + self.eps)  # [B]
        return (1 - t).sum()                          # sum over batch

    def _structural_reg_sum(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Structural priors regularization using probabilities. Sum over batch.
        """
        p = torch.sigmoid(logits)
        reg = torch.tensor(0.0, device=p.device, dtype=p.dtype)

        if self.cardinality_k is not None:
            s = p.sum(dim=1)                          # [B]
            reg = reg + ((s - float(self.cardinality_k)) ** 2).sum()

        for i, j in self.mutex_pairs:
            reg = reg + (p[:, i] * p[:, j]).sum()

        if self.at_least_one:
            s = p.sum(dim=1)                          # [B]
            reg = reg + F.relu(1.0 - s).sum()

        return reg

    # ---------------- metric core ----------------
    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        """
        preds: logits, shape [B, C]
        target: {0,1}, same shape
        """
        if preds.size(0) != target.size(0):
            raise ValueError("Both tensors must have the same number of batches.")
        if preds.size(-1) != self.num_classes:
            raise ValueError(f"Expected num_classes={self.num_classes}, got {preds.size(-1)}.")

        L_bce = self._bce_weighted_sum(preds, target)
        L_afl = self._asymmetric_focal_sum(preds, target)
        L_tvy = self._tversky_sum(preds, target)
        L_reg = self._structural_reg_sum(preds)

        L_l1  = torch.abs(preds - target.float()).sum()

        total = (
            self.w_bce * L_bce
            + self.w_afl * L_afl
            + self.w_tversky * L_tvy
            + self.w_reg * L_reg
            + self.gamma_l1 * L_l1
        )

        self.summed_loss += total
        self.total_num += preds.shape[0]  # Average by "batch count"

    def compute(self) -> torch.Tensor:
        return self.summed_loss.float() / self.total_num