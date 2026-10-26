"""Distillation terms only: the caller adds explicitly weighted supervised CE."""
from .kd import kd_loss
from .dkd import dkd_components, dkd_loss
from .objective import StudentObjective
