"""Gauss-Newton solvers and the optimizers that fit MTPs with them.

``lm``, ``varpro`` and ``problem`` do not depend on the rest of motep.
"""

from motep.optimizers.gauss_newton.lm import GaussNewtonLM, LMOptions
from motep.optimizers.gauss_newton.motep_optimizers import (
    LMOptimizer,
    MotepLMOptions,
    MotepReducedLMOptions,
    SchurLMOptimizer,
    VarProOptimizer,
)
from motep.optimizers.gauss_newton.varpro import (
    ReducedLM,
    ReducedLMOptions,
    SchurLM,
    VarPro,
)

__all__ = [
    "GaussNewtonLM",
    "LMOptimizer",
    "LMOptions",
    "MotepLMOptions",
    "MotepReducedLMOptions",
    "ReducedLM",
    "ReducedLMOptions",
    "SchurLM",
    "SchurLMOptimizer",
    "VarPro",
    "VarProOptimizer",
]
