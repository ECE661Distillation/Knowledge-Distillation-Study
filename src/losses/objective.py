"""Explicit CE/KD/DKD combinations and sample-weighted diagnostic components."""
import math
import torch
from torch.nn import functional as F
from .kd import kd_loss
from .dkd import dkd_components


def validate_loss_config(config):
    if not isinstance(config, dict):
        raise ValueError("loss config must be a mapping")
    name = config["name"]
    if name not in ("ce", "kd", "dkd", "tckd", "nckd"):
        raise ValueError("loss.name must be ce, kd, dkd, tckd or nckd")
    allowed = {"name", "ce_weight"}
    if name != "ce":
        allowed.update(("temperature", "warmup_epochs"))
        allowed.update(("kd_weight",) if name == "kd" else ("tckd_weight", "nckd_weight"))
    if set(config) - allowed:
        raise ValueError(f"Unused or unknown loss fields: {sorted(set(config) - allowed)}")

    def positive(key, default=None):
        value = config.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not (
            math.isfinite(value) and value > 0
        ):
            raise ValueError(f"loss.{key} must be explicitly positive and finite")

    positive("ce_weight", 1.0 if name == "ce" else None)
    if name == "ce":
        return
    positive("temperature")
    warmup = config.get("warmup_epochs")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("loss.warmup_epochs must be explicitly a nonnegative integer")
    if name == "kd":
        positive("kd_weight")
    else:
        for key, inactive in (("tckd_weight", name == "nckd"), ("nckd_weight", name == "tckd")):
            if inactive:
                if isinstance(config.get(key), bool) or config.get(key) != 0:
                    raise ValueError(f"loss.{key} must be explicitly zero for {name}")
            else:
                positive(key)


class StudentObjective:
    """CE stays present for every method. Warmup scales distillation only.

    Component tensors are detached and accumulated on device, avoiding separate
    per-component host synchronizations in each batch. report() returns raw terms.
    """
    def __init__(self, config):
        validate_loss_config(config)
        self.config = dict(config)
        self.name = config["name"]
        self.begin_epoch(1)

    def begin_epoch(self, epoch):
        if epoch < 1:
            raise ValueError("Epoch numbering starts at one")
        warmup = self.config.get("warmup_epochs", 0)
        self.warmup_factor = min(epoch / warmup, 1.0) if warmup else 1.0
        self._totals, self._examples = {}, 0

    def _record(self, terms, examples):
        for name, value in terms.items():
            contribution = value.detach() * examples
            self._totals[name] = self._totals.get(name, 0) + contribution
        self._examples += examples

    def supervised(self, logits, targets):
        ce = F.cross_entropy(logits, targets)
        total = self.config.get("ce_weight", 1.0) * ce
        self._record({"ce": ce, "total": total}, targets.numel())
        return total

    def distill(self, student, teacher, targets):
        ce = F.cross_entropy(student, targets)
        terms = {"ce": ce}
        if self.name == "kd":
            terms["kd"] = kd_loss(student, teacher, self.config["temperature"])
            distilled = self.config["kd_weight"] * terms["kd"]
        elif self.name in ("dkd", "tckd", "nckd"):
            terms.update(dkd_components(student, teacher, targets, self.config["temperature"]))
            distilled = (self.config["tckd_weight"] * terms["tckd"]
                         + self.config["nckd_weight"] * terms["nckd"])
        else:
            raise ValueError("Use supervised() for CE")
        total = self.config["ce_weight"] * ce + self.warmup_factor * distilled
        self._record({**terms, "total": total}, targets.numel())
        return total

    def report(self):
        if not self._examples:
            raise ValueError("No objective samples recorded")
        return {name: value.item() / self._examples for name, value in self._totals.items()}
