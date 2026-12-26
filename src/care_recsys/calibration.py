"""One CARE stream per user. Input columns are aligned across experts."""

import math
from dataclasses import asdict, dataclass

import torch
from torch import Tensor

UTILITIES = ("recall", "mrr", "ndcg")
DETECTORS = ("both", "ldd", "concept", "history", "fixed")


@dataclass(frozen=True)
class Options:
    alpha: float = 0.1
    initial: float = 0.5
    rho: float = 0.05
    eta: float = 0.01
    beta: float = 0.7
    gamma: float = 1.1
    eps: float = 1e-6
    utility: str = "recall"
    detector: str = "both"

    def __post_init__(self):
        for key, value in asdict(self).items():
            if key not in ("utility", "detector") and not math.isfinite(value):
                raise ValueError(f"{key} must be finite")
        if not 0 < self.alpha < 1 or not 0 <= self.initial <= 1:
            raise ValueError("alpha in (0,1) and initial in [0,1] required")
        if (
            min(self.rho, self.beta) <= 0
            or min(self.gamma, self.eta) < 0
            or not 0 < self.eps < 0.5
        ):
            raise ValueError("invalid step size, detector parameter or epsilon")
        if self.utility not in UTILITIES or self.detector not in DETECTORS:
            raise ValueError("unknown utility or detector")


def divergences(loss: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    """Eqs. 10–12. Rows are timestamps, last row is current. Returns two [T,L] tensors."""
    loss = loss.double()
    gaps = loss.unsqueeze(2) - loss.unsqueeze(1)  # [T, expert, peer]
    denominator = (gaps + eps).abs().clamp_min(torch.finfo(loss.dtype).eps)
    discrepancy = (gaps[-1].abs() / denominator + eps).log().abs()
    diagonal = torch.eye(loss.shape[1], device=loss.device, dtype=torch.bool)
    ldd = discrepancy.masked_fill(diagonal, 0).amax(-1)
    best = loss.amin(1, keepdim=True)
    concept = ((loss + loss[-1] + eps) / (best + best[-1] + eps)).log()
    return ldd, concept


def posterior(loss: Tensor, starts: Tensor, options: Options) -> Tensor:
    """Eq. 13. Normalize over legal starts for each expert, including the current step."""
    ldd, concept = divergences(loss, options.eps)
    distance = {"both": ldd + concept, "concept": concept, "ldd": ldd}[options.detector]
    t = torch.arange(len(loss), device=loss.device)[:, None]
    logits = -options.beta * distance + options.gamma * (len(loss) - t).double().log()
    return logits.masked_fill(t < starts, -torch.inf).softmax(dim=0)


def utilities(order: list[int], target: int) -> dict[str, float]:
    """Single relevant item, zero utility on an empty set or miss."""
    if target not in order:
        return dict.fromkeys(UTILITIES, 0.0)
    rank = order.index(target) + 1
    return {"recall": 1.0, "mrr": 1 / rank, "ndcg": 1 / math.log2(1 + rank)}


@dataclass(frozen=True)
class Recommendation:
    indices: list[int]
    support: list[float]
    scores: list[float]
    cutoff: float
    sizes: list[int]


class CARE:
    """CPU float64 controller with one outstanding prediction per stream."""

    def __init__(self, experts: int, options: Options = Options(), seed: int = 0):
        if experts < 2:
            raise ValueError("CARE requires at least two experts")
        self.options = options
        self.experts = experts
        self.generator = torch.Generator().manual_seed(seed)
        self.thresholds = torch.full((experts,), float(options.initial), dtype=torch.float64)
        self.sizes = torch.zeros_like(self.thresholds)
        self.starts = torch.zeros(experts, dtype=torch.long)
        self.losses = torch.empty((0, experts), dtype=torch.float64)
        self.risks = torch.empty_like(self.losses)
        self.pending: tuple[Tensor, Tensor] | None = None

    @property
    def weights(self) -> Tensor:
        # Eq. 9. Fixed mode freezes both parts of the controller.
        return (-self.options.eta * self.sizes).softmax(0)

    def predict(self, scores: Tensor, *, draw: float | None = None) -> Recommendation:
        """Open a round with scores [experts, items]. Optional uniform draw for replay."""
        if self.pending is not None:
            raise RuntimeError("observe or discard the previous prediction first")
        if scores.ndim != 2 or scores.shape[0] != self.experts or scores.shape[1] < 1:
            raise ValueError("expected [experts, items] with at least one item")
        scores = scores.detach().to(device="cpu", dtype=torch.float64, copy=True)
        if not ((scores >= 0) & (scores <= 1)).all():
            raise ValueError("scores must be finite probabilities")
        if draw is None:
            draw = torch.rand((), generator=self.generator, dtype=torch.float64).item()
        if not 0 <= draw < 1:
            raise ValueError("draw must be in [0,1)")
        chosen = scores >= self.thresholds[:, None]
        weights = self.weights
        support = weights @ chosen.double()
        # Make unanimous votes exact even when the weights sum to 1 - one ulp.
        support[chosen.all(dim=0)] = 1.0
        fused = weights @ scores
        cutoff = (1 + draw) / 2
        order = fused.argsort(descending=True, stable=True)
        order = order[support[order] > cutoff]
        self.pending = scores, chosen
        return Recommendation(
            order.tolist(),
            support[order].tolist(),
            fused[order].tolist(),
            cutoff,
            chosen.sum(dim=1).tolist(),
        )

    def discard(self):
        """Close a round without feedback, e.g. during frozen evaluation."""
        if self.pending is None:
            raise RuntimeError("predict first")
        self.pending = None

    def observe(self, target: int) -> None:
        """Consume the realized item column. Update the next round only."""
        if self.pending is None:
            raise RuntimeError("predict before observe")
        scores, chosen = self.pending
        if type(target) is not int or not 0 <= target < scores.shape[1]:
            raise ValueError("target must be an in-range integer column")
        opt = self.options
        if opt.detector == "fixed":
            self.discard()
            return
        # Predictive loss for change detection is distinct from the realized set risk.
        loss = -scores[:, target].clamp_min(opt.eps).log()
        relevant = scores[:, target, None]
        earlier = torch.arange(scores.shape[1]) < target
        ahead = (scores > relevant) | ((scores == relevant) & earlier)
        ranks = 1 + (ahead & chosen).sum(1).double()
        hit = chosen[:, target].double()
        gains = {"recall": hit, "mrr": hit / ranks, "ndcg": hit / torch.log2(1 + ranks)}
        risk = 1 - gains[opt.utility]
        self.losses = torch.cat([self.losses, loss[None]])
        self.risks = torch.cat([self.risks, risk[None]])
        if opt.detector != "history":
            self.starts = posterior(self.losses, self.starts, opt).argmax(0)
        active = torch.arange(len(self.risks))[:, None] >= self.starts
        average = (self.risks * active).sum(0) / active.sum(0)
        self.thresholds = self.thresholds - opt.rho * (average - opt.alpha)
        self.sizes += chosen.sum(dim=1)
        self.discard()

    def state_dict(self) -> dict:
        if self.pending is not None:
            raise RuntimeError("finish the round before saving")
        return {
            "options": asdict(self.options),
            "experts": self.experts,
            "rng": self.generator.get_state(),
            **{
                key: getattr(self, key).clone()
                for key in ("thresholds", "sizes", "starts", "losses", "risks")
            },
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "CARE":
        controller = cls(state["experts"], Options(**state["options"]))
        controller.generator.set_state(state["rng"])
        for key in ("thresholds", "sizes", "starts", "losses", "risks"):
            setattr(controller, key, state[key].clone())
        return controller
