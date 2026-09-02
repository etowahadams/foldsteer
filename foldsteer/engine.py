"""The steering engine: two hooks that wrap any AF3-style diffusion sampler.

Both Boltz-1x and Protenix-v2 apply the same two mechanisms. This module
separates them from their host samplers so a third model can adopt them without
inheriting either codebase.

Mechanism 1 - physical guidance (gradient descent on x0)
    After the denoiser predicts x0 but before the sampler takes its Euler step,
    run a few steps of gradient descent on the chemical energy. The correction
    is applied to the *denoised prediction*, not the noisy state, which is what
    keeps it compatible with the sampler's own update rule.

Mechanism 2 - Feynman-Kac steering (resampling a particle population)
    Sample ``num_particles`` trajectories at once. Periodically score them by
    chemical energy and resample with replacement, favoring the low-energy
    ones. Guidance fixes a structure locally; FK steering abandons a bad basin
    and reallocates compute to a promising one. Cost is linear in particle
    count, so this is the expensive half.

The two compose: when both are on, the resampling weights include a term
correcting for the fact that guidance has already biased the transition kernel
away from the model's own distribution.

Sampler independence
--------------------
The engine never sees the denoiser, the trunk embeddings, or the noise
schedule. :meth:`guide` transforms a coordinate tensor; :meth:`resample_indices`
returns integer indices. A host integration is a few lines at two call sites.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import torch

from .context import ChemicalContext
from .potentials import CLASS_REGISTRY, Potential
from .schedules import ScheduleLike, as_schedule

logger = logging.getLogger(__name__)


@dataclass
class Term:
    """One potential plus its weights and evaluation cadence."""

    name: str
    potential: Potential
    guidance_weight: Any
    resampling_weight: Any
    guidance_interval: int = 1

    def guidance_weight_at(self, t: float) -> float:
        return float(as_schedule(self.guidance_weight)(t))

    def resampling_weight_at(self, t: float) -> float:
        return float(as_schedule(self.resampling_weight)(t))


@dataclass
class SteeringConfig:
    """Top-level steering configuration."""

    enabled: bool = True
    # -- guidance --
    guidance: bool = True
    num_gd_steps: int = 20
    # -- Feynman-Kac --
    fk_steering: bool = True
    num_particles: int = 3
    fk_lambda: float = 4.0
    fk_resampling_interval: int = 3
    terms: tuple[Term, ...] = field(default_factory=tuple)

    def active(self) -> bool:
        return self.enabled and bool(self.terms) and (self.guidance or
                                                      self.fk_steering)


class SteeringEngine:
    """Applies chemical steering to a diffusion sampler.

    Parameters
    ----------
    config:
        A :class:`SteeringConfig`.
    context:
        The :class:`ChemicalContext` for the target being sampled.
    """

    def __init__(self, config: SteeringConfig, context: ChemicalContext):
        self.config = config
        self.ctx = context
        self._energy_traj: list[torch.Tensor] = []
        self._last_scaled_update: Optional[torch.Tensor] = None

    # -- energies ----------------------------------------------------------
    def energy(self, coords: torch.Tensor, t: float,
               per_term: bool = False):
        """Total resampling-weighted energy of ``coords`` at time ``t``."""
        total = torch.zeros(coords.shape[:-2], device=coords.device,
                            dtype=coords.dtype)
        breakdown: dict[str, torch.Tensor] = {}
        for term in self.config.terms:
            w = term.resampling_weight_at(t)
            if w <= 0.0:
                continue
            e = term.potential.energy(coords, self.ctx,
                                      term.potential.parameters_at(t))
            total = total + w * e
            if per_term:
                breakdown[term.name] = e.detach()
        return (total, breakdown) if per_term else total

    def guide(self, x0: torch.Tensor, t: float) -> torch.Tensor:
        """Gradient-descent correction to a denoised prediction.

        Returns the *update* (add it to ``x0``), not the corrected coordinates,
        so the caller can also use it to compute the FK likelihood correction.

        Terms fire on their own interval: cheap local restraints every step,
        the O(N^2) steric term less often.
        """
        if not (self.config.enabled and self.config.guidance):
            return torch.zeros_like(x0)

        update = torch.zeros_like(x0)
        for step in range(self.config.num_gd_steps):
            grad = torch.zeros_like(x0)
            any_active = False
            for term in self.config.terms:
                w = term.guidance_weight_at(t)
                if w <= 0.0 or step % max(1, term.guidance_interval):
                    continue
                any_active = True
                _, g = term.potential.energy_and_gradient(
                    x0 + update, self.ctx, term.potential.parameters_at(t)
                )
                grad = grad + w * g
            if not any_active:
                break
            update = update - grad
        return update

    # -- Feynman-Kac -------------------------------------------------------
    def should_resample(self, step_idx: int, num_steps: int,
                        noise_var: float) -> bool:
        """Whether this step is a resampling checkpoint."""
        if not (self.config.enabled and self.config.fk_steering):
            return False
        if step_idx == num_steps - 1:
            return True
        return (step_idx % self.config.fk_resampling_interval == 0
                and noise_var > 0)

    def resample_indices(
        self,
        x0: torch.Tensor,
        t: float,
        step_idx: int,
        num_steps: int,
        noise: Optional[torch.Tensor] = None,
        scaled_guidance_update: Optional[torch.Tensor] = None,
        noise_var: float = 0.0,
    ) -> torch.Tensor:
        """Indices selecting the surviving particles.

        ``x0`` is ``[B * P, N, 3]`` with particles varying fastest. Returns a
        flat index tensor the caller applies to every per-particle state
        tensor it carries.

        The potential ``log G`` is the energy *decrease* since the previous
        checkpoint, not the raw energy: rewarding improvement rather than
        absolute score keeps the population from collapsing onto whichever
        particle happened to start in an easy basin.
        """
        p = self.config.num_particles
        energy = self.energy(x0, t)
        self._energy_traj.append(energy)

        if len(self._energy_traj) == 1:
            log_g = -energy
        else:
            log_g = self._energy_traj[-2] - self._energy_traj[-1]

        # Correct for guidance having already shifted the transition kernel.
        if scaled_guidance_update is not None and noise is not None and noise_var > 0:
            ll_diff = (noise**2 - (noise + scaled_guidance_update) ** 2).sum(
                dim=(-1, -2)
            ) / (2 * noise_var)
        else:
            ll_diff = torch.zeros_like(energy)

        weights = torch.softmax(
            (ll_diff + self.config.fk_lambda * log_g).reshape(-1, p), dim=1
        )
        # On the final step collapse each group to its single best particle.
        n_draw = p if step_idx < num_steps - 1 else 1
        picks = torch.multinomial(weights, n_draw, replacement=True)
        offsets = p * torch.arange(weights.shape[0], device=weights.device)
        idx = (picks + offsets.unsqueeze(-1)).flatten()

        self._energy_traj = [e[idx] for e in self._energy_traj]
        return idx

    def reset(self) -> None:
        """Clear per-trajectory state between targets."""
        self._energy_traj = []
        self._last_scaled_update = None

    def report(self, coords: torch.Tensor, t: float = 0.0) -> dict[str, float]:
        """Per-term energies, for diagnostics after sampling."""
        _, breakdown = self.energy(coords, t, per_term=True)
        return {k: float(v.mean()) for k, v in breakdown.items()}


# --------------------------------------------------------------------------
# Default configuration
# --------------------------------------------------------------------------
def default_terms(
    weight_overrides: Optional[Mapping[str, Any]] = None,
    interval_overrides: Optional[Mapping[str, int]] = None,
) -> tuple[Term, ...]:
    """Boltz-1x default weights.

    Values are taken from the released Boltz ``get_potentials``. They are the
    only published settings validated against PoseBusters at scale, so they are
    the right starting point; retuning should be driven by a benchmark rather
    than intuition.

    Both arguments exist so a run can change exactly one thing and say so in
    its config, rather than editing the literals below:

    ``weight_overrides``
        ``{term_name: guidance_weight}``. Resampling weights are left alone.
    ``interval_overrides``
        ``{term_name: guidance_interval}``. Widening the interval on an
        expensive term buys inner iterations for a cheap one at no net cost.

    Names are checked against the spec table, so a typo raises instead of
    silently leaving the default in place -- an arm that quietly ran the
    baseline config would be worse than one that failed.
    """
    from .schedules import ExponentialInterpolation, PiecewiseStepFunction

    specs = [
        ("BoundsMatrixPotential", dict(
            guidance_weight=0.01, resampling_weight=0.1, guidance_interval=1,
            params=dict(bond_buffer=0.125, angle_buffer=0.125,
                        clash_buffer=0.10))),
        ("VDWOverlapPotential", dict(
            guidance_weight=PiecewiseStepFunction((0.4,), (0.125, 0.0)),
            resampling_weight=PiecewiseStepFunction((0.6,), (0.01, 0.0)),
            guidance_interval=5, params=dict(buffer=0.225))),
        ("ChiralAtomPotential", dict(
            guidance_weight=0.1, resampling_weight=1.0, guidance_interval=1,
            params=dict(buffer=0.5236))),
        ("StereoBondPotential", dict(
            guidance_weight=0.05, resampling_weight=1.0, guidance_interval=1,
            params=dict(buffer=0.5236))),
        ("PlanarBondPotential", dict(
            guidance_weight=0.05, resampling_weight=1.0, guidance_interval=1,
            params=dict(buffer=0.2618))),
        ("Sp2CenterPotential", dict(
            guidance_weight=0.05, resampling_weight=1.0, guidance_interval=1,
            params=dict(buffer=0.2618))),
        ("ConjugatedTorsionPotential", dict(
            guidance_weight=0.05, resampling_weight=1.0, guidance_interval=1,
            params=dict(buffer=0.3491))),
        ("Sp3CenterPotential", dict(
            guidance_weight=0.05, resampling_weight=1.0, guidance_interval=1,
            params=dict(buffer=0.3491))),
        ("ConnectionsPotential", dict(
            guidance_weight=0.15, resampling_weight=1.0, guidance_interval=1,
            params=dict(buffer=2.0))),
    ]

    known = {name for name, _ in specs}
    for label, table in (("weight_overrides", weight_overrides),
                         ("interval_overrides", interval_overrides)):
        for name in table or {}:
            if name not in known:
                raise KeyError(
                    f"{label}: {name!r} is not an active term "
                    f"(active: {sorted(known)})"
                )

    terms = []
    for name, spec in specs:
        cls = CLASS_REGISTRY[name]
        terms.append(Term(
            name=name,
            potential=cls(spec["params"]),
            guidance_weight=(weight_overrides or {}).get(
                name, spec["guidance_weight"]),
            resampling_weight=spec["resampling_weight"],
            guidance_interval=(interval_overrides or {}).get(
                name, spec["guidance_interval"]),
        ))
    return tuple(terms)


def default_config(
    weight_overrides: Optional[Mapping[str, Any]] = None,
    interval_overrides: Optional[Mapping[str, int]] = None,
    **overrides: Any,
) -> SteeringConfig:
    """A ready-to-use configuration with Boltz-1x defaults.

    Keyword arguments other than the two term-table ones set
    :class:`SteeringConfig` fields directly.
    """
    cfg = SteeringConfig(terms=default_terms(
        weight_overrides=weight_overrides,
        interval_overrides=interval_overrides,
    ))
    for k, v in overrides.items():
        if not hasattr(cfg, k):
            raise AttributeError(f"unknown SteeringConfig field: {k!r}")
        setattr(cfg, k, v)
    return cfg
