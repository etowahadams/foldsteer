"""Flat-bottom chemical potentials with analytic gradients.

Design notes
------------
Every potential is a *flat-bottom restraint*: zero energy inside a permitted
interval, linear penalty outside it. Two consequences matter in practice.

1. The gradient is bounded (magnitude ``k``), so a violated constraint cannot
   blow up the coordinate update the way a harmonic term can. This is what
   makes a fixed step size safe across targets of very different size.
2. Structures that are already valid contribute exactly zero energy *and* zero
   gradient, so guidance is inert on good predictions. Steering should not
   perturb a structure the model already got right.

Gradients are analytic rather than autograd. The energies are piecewise-linear
in geometric functions with closed-form derivatives, and the guidance loop
evaluates them 20+ times per diffusion step; taping that through autograd costs
memory proportional to the graph and buys nothing.

The chain rule is applied manually: each ``compute_variable`` returns the
geometric value ``v`` and ``dv/dx`` for the participating atoms only, then
:meth:`Potential.gradient` scatters ``dE/dv * dv/dx`` back to atom space.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, Mapping, Optional

import torch

from .context import ChemicalContext
from .schedules import Schedule, ScheduleLike, as_schedule

CLASS_REGISTRY: dict[str, type["Potential"]] = {}


def register(cls: type["Potential"]) -> type["Potential"]:
    """Register a potential class under its own name."""
    CLASS_REGISTRY[cls.__name__] = cls
    return cls


class Potential(ABC):
    """A single chemical restraint term.

    Subclasses supply:
      * :meth:`build` - turn a :class:`ChemicalContext` into index tensors and
        bounds for the current parameters
      * :meth:`compute_variable` - the geometric quantity and its derivative
    """

    def __init__(self, parameters: Optional[Mapping[str, ScheduleLike]] = None):
        raw = dict(parameters or {})
        self._schedules: dict[str, Schedule] = {}
        self._static: dict[str, Any] = {}
        for k, v in raw.items():
            if isinstance(v, bool) or not isinstance(v, (int, float, Mapping)):
                self._static[k] = v
                continue
            try:
                self._schedules[k] = as_schedule(v)
            except (TypeError, ValueError, KeyError):
                self._static[k] = v

    def parameters_at(self, t: float) -> dict[str, Any]:
        """Materialize all parameters at normalized time ``t``."""
        out = dict(self._static)
        for k, sched in self._schedules.items():
            out[k] = sched(t)
        return out

    @abstractmethod
    def build(
        self, ctx: ChemicalContext, params: Mapping[str, Any]
    ) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Return ``(index, k, lower, upper)`` or ``None`` if inactive.

        ``index`` is ``[A, K]`` where ``A`` is the arity of the geometric
        variable (2 for distances, 4 for dihedrals). ``lower``/``upper`` are
        ``[K]`` bounds; infinities mark a one-sided restraint.
        """

    @abstractmethod
    def compute_variable(
        self, coords: torch.Tensor, index: torch.Tensor, need_grad: bool
    ):
        """Geometric value ``[*B, K]`` and, if requested, ``dv/dx``.

        The derivative has shape ``[*B, A, K, 3]``, matching ``index`` row for
        row, so it can be scattered without further bookkeeping.
        """

    # -- flat-bottom energy ------------------------------------------------
    @staticmethod
    def flat_bottom(
        value: torch.Tensor,
        k: torch.Tensor,
        lower: torch.Tensor,
        upper: torch.Tensor,
        need_grad: bool,
    ):
        """Linear penalty outside ``[lower, upper]``, zero inside."""
        lower = lower.expand_as(value)
        upper = upper.expand_as(value)
        below = value < lower
        above = value > upper

        energy = torch.zeros_like(value)
        energy = torch.where(below, k * (lower - value), energy)
        energy = torch.where(above, k * (value - upper), energy)
        if not need_grad:
            return energy, None

        d_energy = torch.zeros_like(value)
        d_energy = torch.where(below, -k.expand_as(value), d_energy)
        d_energy = torch.where(above, k.expand_as(value), d_energy)
        return energy, d_energy

    # -- public API --------------------------------------------------------
    def energy(
        self, coords: torch.Tensor, ctx: ChemicalContext, params: Mapping[str, Any]
    ) -> torch.Tensor:
        built = self.build(ctx, params)
        if built is None or built[0].shape[1] == 0:
            return torch.zeros(coords.shape[:-2], device=coords.device,
                               dtype=coords.dtype)
        index, k, lower, upper = built
        value = self.compute_variable(coords, index, need_grad=False)
        e, _ = self.flat_bottom(value, k, lower, upper, need_grad=False)
        return e.sum(dim=-1)

    def energy_and_gradient(
        self, coords: torch.Tensor, ctx: ChemicalContext, params: Mapping[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        built = self.build(ctx, params)
        if built is None or built[0].shape[1] == 0:
            zero = torch.zeros(coords.shape[:-2], device=coords.device,
                               dtype=coords.dtype)
            return zero, torch.zeros_like(coords)
        index, k, lower, upper = built

        value, dv_dx = self.compute_variable(coords, index, need_grad=True)
        e, de_dv = self.flat_bottom(value, k, lower, upper, need_grad=True)

        # dE/dx = dE/dv * dv/dx, scattered from constraint space to atom space.
        # de_dv is [*B, K]; insert the arity axis at -2 and the xyz axis at -1
        # so it broadcasts against dv_dx's [*B, A, K, 3] without aliasing the
        # batch dimension onto the arity dimension.
        contrib = de_dv.unsqueeze(-2).unsqueeze(-1) * dv_dx  # [*B, A, K, 3]
        grad = torch.zeros_like(coords)
        arity = index.shape[0]
        for a in range(arity):
            grad.index_add_(-2, index[a], contrib[..., a, :, :])
        return e.sum(dim=-1), grad


# --------------------------------------------------------------------------
# Geometric variables
# --------------------------------------------------------------------------
class DistanceVariable(Potential):
    """Interatomic distance ``|x_i - x_j|``."""

    def compute_variable(self, coords, index, need_grad):
        r_ij = coords.index_select(-2, index[0]) - coords.index_select(-2, index[1])
        norm = torch.linalg.norm(r_ij, dim=-1)
        if not need_grad:
            return norm
        unit = r_ij / norm.clamp_min(1e-8).unsqueeze(-1)
        return norm, torch.stack((unit, -unit), dim=-3)


class DihedralVariable(Potential):
    """Signed dihedral angle over atoms ``(i, j, k, l)``, in radians."""

    def compute_variable(self, coords, index, need_grad):
        r_ij = coords.index_select(-2, index[0]) - coords.index_select(-2, index[1])
        r_kj = coords.index_select(-2, index[2]) - coords.index_select(-2, index[1])
        r_kl = coords.index_select(-2, index[2]) - coords.index_select(-2, index[3])

        n_ijk = torch.cross(r_ij, r_kj, dim=-1)
        n_jkl = torch.cross(r_kj, r_kl, dim=-1)
        kj_norm = torch.linalg.norm(r_kj, dim=-1).clamp_min(1e-8)
        n1 = torch.linalg.norm(n_ijk, dim=-1).clamp_min(1e-8)
        n2 = torch.linalg.norm(n_jkl, dim=-1).clamp_min(1e-8)

        cos_phi = (n_ijk * n_jkl).sum(-1) / (n1 * n2)
        sign = torch.sign((r_kj * torch.cross(n_ijk, n_jkl, dim=-1)).sum(-1))
        phi = sign * torch.arccos(cos_phi.clamp(-1 + 1e-7, 1 - 1e-7))
        if not need_grad:
            return phi

        grad_i = n_ijk * (kj_norm / n1**2).unsqueeze(-1)
        grad_l = -n_jkl * (kj_norm / n2**2).unsqueeze(-1)
        a = ((r_ij * r_kj).sum(-1) / kj_norm**2).unsqueeze(-1)
        b = ((r_kl * r_kj).sum(-1) / kj_norm**2).unsqueeze(-1)
        grad_j = (a - 1) * grad_i - b * grad_l
        grad_k = (b - 1) * grad_l - a * grad_i
        return phi, torch.stack((grad_i, grad_j, grad_k, grad_l), dim=-3)


class AbsDihedralVariable(DihedralVariable):
    """Unsigned dihedral - used where only planarity, not sense, matters."""

    def compute_variable(self, coords, index, need_grad):
        if not need_grad:
            return torch.abs(super().compute_variable(coords, index, False))
        phi, grad = super().compute_variable(coords, index, True)
        # phi is [*B, K]; grad is [*B, A, K, 3]. Insert the arity axis at -2.
        grad = torch.where((phi < 0).unsqueeze(-2).unsqueeze(-1), -grad, grad)
        return torch.abs(phi), grad


# --------------------------------------------------------------------------
# Concrete potentials
# --------------------------------------------------------------------------
@register
class BoundsMatrixPotential(DistanceVariable):
    """RDKit distance-geometry bounds on bond lengths and 1-3 angles.

    This is the workhorse for local ligand geometry and the term that most
    directly drives the PoseBusters bond-length and bond-angle checks. Buffers
    loosen the bounds multiplicatively so the restraint tolerates the spread of
    a real conformer ensemble instead of pinning one idealized geometry.
    """

    def build(self, ctx, params):
        idx = ctx.pair_index
        if idx.shape[1] == 0:
            return None
        lower = ctx.pair_lower.clone()
        upper = ctx.pair_upper.clone()
        bond, angle = ctx.pair_is_bond, ctx.pair_is_angle

        bond_buf = float(params.get("bond_buffer", 0.125))
        angle_buf = float(params.get("angle_buffer", 0.125))
        clash_buf = float(params.get("clash_buffer", 0.10))

        only_bond = bond & ~angle
        only_angle = ~bond & angle
        both = bond & angle
        neither = ~bond & ~angle

        for mask, buf in (
            (only_bond, bond_buf),
            (only_angle, angle_buf),
            (both, min(bond_buf, angle_buf)),
        ):
            lower = torch.where(mask, lower * (1.0 - buf), lower)
            upper = torch.where(mask, upper * (1.0 + buf), upper)

        # Non-bonded intramolecular pairs: keep only the lower (clash) bound.
        lower = torch.where(neither, lower * (1.0 - clash_buf), lower)
        upper = torch.where(neither, torch.full_like(upper, float("inf")), upper)

        return idx, torch.ones_like(lower), lower, upper


@register
class VDWOverlapPotential(DistanceVariable):
    """Steric clash between atoms of different, non-covalently-linked chains.

    Pairs are enumerated on the fly rather than stored: the candidate set is
    O(N^2) in atoms and would dominate context memory for a large complex.
    Single-atom chains (ions) are excluded, matching Boltz - a coordinated
    metal legitimately sits inside the nominal VDW envelope.
    """

    def build(self, ctx, params):
        chain = ctx.atom_chain_id
        pad = ctx.atom_pad_mask
        n = chain.shape[0]
        if n < 2:
            return None

        sizes = torch.bincount(chain[pad], minlength=int(chain.max()) + 1)
        multi_atom = (sizes > 1)[chain]

        pair = torch.triu_indices(n, n, offset=1, device=chain.device)
        keep = pad[pair].all(dim=0) & multi_atom[pair[0]] & multi_atom[pair[1]]

        n_chains = int(chain.max()) + 1
        linked = torch.eye(n_chains, dtype=torch.bool, device=chain.device)
        cci = ctx.connected_chain_index
        if cci.shape[1]:
            linked[cci[0], cci[1]] = True
            linked[cci[1], cci[0]] = True
        keep &= ~linked[chain[pair[0]], chain[pair[1]]]

        pair = pair[:, keep]
        if pair.shape[1] == 0:
            return None

        buffer = float(params.get("buffer", 0.225))
        lower = ctx.vdw_radii[pair].sum(dim=0) * (1.0 - buffer)
        upper = torch.full_like(lower, float("inf"))
        return pair, torch.ones_like(lower), lower, upper


@register
class ChiralAtomPotential(DihedralVariable):
    """Tetrahedral chirality at assigned sp3 centers.

    The improper dihedral over the three highest-CIP-ranked substituents and
    the center is positive for R and negative for S. A flat-bottom restraint
    with a dead zone around zero pushes an inverted center back across without
    penalizing normal pyramidal flexing.

    Chirality is the one property here that diffusion cannot fix by local
    relaxation post hoc - inverting a center requires passing through a planar
    transition - which is why it has to be enforced during sampling.
    """

    def build(self, ctx, params):
        idx = ctx.chiral_index
        if idx.shape[1] == 0:
            return None
        is_r = ctx.chiral_is_r
        buf = float(params.get("buffer", 0.5236))  # 30 degrees
        inf = float("inf")
        lower = torch.where(is_r, torch.full_like(is_r, buf, dtype=torch.float32),
                            torch.full_like(is_r, -inf, dtype=torch.float32))
        upper = torch.where(is_r, torch.full_like(is_r, inf, dtype=torch.float32),
                            torch.full_like(is_r, -buf, dtype=torch.float32))
        return idx, torch.ones_like(lower), lower, upper


@register
class StereoBondPotential(AbsDihedralVariable):
    """E/Z geometry across double bonds.

    Uses the unsigned dihedral: E is restrained near pi, Z near 0, and which
    face the substituent sits on is irrelevant.
    """

    def build(self, ctx, params):
        idx = ctx.stereo_index
        if idx.shape[1] == 0:
            return None
        is_e = ctx.stereo_is_e
        buf = float(params.get("buffer", 0.5236))
        inf = float("inf")
        pi = torch.pi
        lower = torch.where(is_e, torch.full_like(is_e, pi - buf, dtype=torch.float32),
                            torch.full_like(is_e, -inf, dtype=torch.float32))
        upper = torch.where(is_e, torch.full_like(is_e, inf, dtype=torch.float32),
                            torch.full_like(is_e, buf, dtype=torch.float32))
        return idx, torch.ones_like(lower), lower, upper


@register
class PlanarBondPotential(AbsDihedralVariable):
    """Planarity around sp2 double-bond centers.

    ``planar_index`` is ``[6, L]``: substituents and the two bonded centers.
    Two improper dihedrals per group are restrained toward zero. Protenix-v2
    reports sp2-center planarity as one of the two checks where steered models
    separate most from unsteered ones, alongside sp3 non-planarity.
    """

    _IMPROPERS = ((1, 2, 3, 0), (4, 5, 0, 3))

    def build(self, ctx, params):
        groups = ctx.planar_index
        if groups.shape[1] == 0:
            return None
        cols = [groups[list(spec), :] for spec in self._IMPROPERS]
        idx = torch.cat(cols, dim=1)
        buf = float(params.get("buffer", 0.2618))  # 15 degrees
        upper = torch.full((idx.shape[1],), buf, device=idx.device,
                           dtype=torch.float32)
        lower = torch.full_like(upper, -float("inf"))
        return idx, torch.ones_like(upper), lower, upper


class SinDihedralVariable(DihedralVariable):
    """``|sin(phi)|`` - a planarity measure that is zero at both 0 and pi.

    An improper dihedral cannot express amide planarity: after hydrogens are
    stripped a secondary amide nitrogen has only two heavy neighbors, so there
    is no third substituent to build an improper from. The constraint is
    genuinely a *torsion* about the C-N bond.

    But a flat-bottom interval on the torsion itself cannot express "planar"
    either, because planar means near 0 (cis) *or* near pi (trans) - two
    disjoint intervals. Taking ``|sin(phi)|`` collapses both into a single
    restraint near zero, which keeps the term flat-bottom and leaves the choice
    between cis and trans to the model.
    """

    def compute_variable(self, coords, index, need_grad):
        if not need_grad:
            phi = super().compute_variable(coords, index, False)
            return torch.abs(torch.sin(phi))
        phi, dphi_dx = super().compute_variable(coords, index, True)
        sin_phi = torch.sin(phi)
        # d|sin(phi)|/dx = sign(sin phi) * cos(phi) * dphi/dx
        chain = torch.sign(sin_phi) * torch.cos(phi)
        return torch.abs(sin_phi), chain.unsqueeze(-2).unsqueeze(-1) * dphi_dx


@register
class ConjugatedTorsionPotential(SinDihedralVariable):
    """Planarity of amide and other conjugated single bonds.

    Restrains ``|sin(phi)|`` below ``sin(buffer)``, so the bond may adopt
    either the cis or the trans planar arrangement but not twist between them.

    Protenix-v2 names the twisted amide as its lead example of a prediction
    that passes the original PoseBusters validity filter while remaining
    chemically implausible, which is what motivated adding amide flatness to
    their revised criterion. This is the term that covers it.
    """

    def build(self, ctx, params):
        idx = ctx.torsion_index
        if idx.shape[1] == 0:
            return None
        buf = float(params.get("buffer", 0.3491))  # 20 degrees
        upper = torch.full((idx.shape[1],), abs(math.sin(buf)),
                           device=idx.device, dtype=torch.float32)
        lower = torch.full_like(upper, -float("inf"))
        return idx, torch.ones_like(upper), lower, upper


@register
class Sp2CenterPotential(AbsDihedralVariable):
    """Flatness at three-coordinate sp2 centers.

    The improper dihedral ``(n1, n2, n3, center)`` is zero when the center lies
    in the plane of its three substituents. This catches distortion that the
    double-bond term misses once hydrogens are stripped: an aromatic carbon in
    a heavy-atom-only representation usually has only two ring neighbors plus
    one substituent, so no six-atom double-bond group can be formed, yet the
    center still must be planar.

    Protenix-v2 identifies planarity at sp2 centers as one of the two checks
    with the largest spread between steered and unsteered models, and reports
    distorted aromatic rings that pass standard PoseBusters validity.
    """

    def build(self, ctx, params):
        idx = ctx.sp2_index
        if idx.shape[1] == 0:
            return None
        buf = float(params.get("buffer", 0.2618))  # 15 degrees
        upper = torch.full((idx.shape[1],), buf, device=idx.device,
                           dtype=torch.float32)
        lower = torch.full_like(upper, -float("inf"))
        return idx, torch.ones_like(upper), lower, upper


@register
class Sp3CenterPotential(AbsDihedralVariable):
    """Non-flatness at three-coordinate sp3 centers.

    The mirror image of :class:`Sp2CenterPotential`: an sp3 nitrogen or carbon
    flattened into its substituent plane is chemically wrong, and because the
    improper passes through zero it is exactly the geometry an unconstrained
    denoiser drifts toward. This restrains the improper *away* from zero,
    the sp3 non-planarity check Protenix-v2 adds to revised validity.
    """

    def build(self, ctx, params):
        idx = ctx.sp3_index
        if idx.shape[1] == 0:
            return None
        buf = float(params.get("buffer", 0.3491))  # 20 degrees
        lower = torch.full((idx.shape[1],), buf, device=idx.device,
                           dtype=torch.float32)
        upper = torch.full_like(lower, float("inf"))
        return idx, torch.ones_like(lower), lower, upper


@register
class ConnectionsPotential(DistanceVariable):
    """Keep covalently linked chains within bonding distance.

    Without this, a ligand covalently attached to a protein can drift away
    entirely: nothing in the pairwise bounds spans the chain break.
    """

    def build(self, ctx, params):
        idx = ctx.connected_atom_index
        if idx.shape[1] == 0:
            return None
        buf = float(params.get("buffer", 2.0))
        upper = torch.full((idx.shape[1],), buf, device=idx.device,
                           dtype=torch.float32)
        lower = torch.full_like(upper, -float("inf"))
        return idx, torch.ones_like(upper), lower, upper
