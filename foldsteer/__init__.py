"""foldsteer - model-agnostic inference-time chemical steering for
AF3-style structure prediction.

Quickstart::

    from foldsteer import default_config, SteeringEngine
    from foldsteer.adapters.rdkit_source import context_from_mols

    ctx = context_from_mols(mols, idx_maps, n_atoms=coords.shape[-2])
    engine = SteeringEngine(default_config(), ctx)

    # inside the sampler, after the denoiser predicts x0:
    x0 = x0 + engine.guide(x0, t=1.0 - step / num_steps)
"""

from .context import ChemicalContext
from .engine import SteeringConfig, SteeringEngine, Term, default_config, default_terms
from .potentials import CLASS_REGISTRY, Potential
from .schedules import (
    Constant,
    ExponentialInterpolation,
    PiecewiseStepFunction,
    Schedule,
    as_schedule,
)

__all__ = [
    "ChemicalContext", "SteeringConfig", "SteeringEngine", "Term",
    "default_config", "default_terms", "CLASS_REGISTRY", "Potential",
    "Schedule", "Constant", "ExponentialInterpolation",
    "PiecewiseStepFunction", "as_schedule",
]
__version__ = "0.1.0"
