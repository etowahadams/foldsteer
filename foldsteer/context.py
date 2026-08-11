"""Engine-agnostic constraint container.

This is the contract that decouples steering from any particular folding model.
A :class:`ChemicalContext` holds *only* atom-indexed constraint tensors, in the
atom ordering of the host model's coordinate tensor. It knows nothing about
MSAs, trunk embeddings, tokens, or checkpoints.

Every host integration reduces to one adapter function that builds this object
once, before sampling starts.

Index tensor conventions (all ``long``, all indexing into ``[0, n_atoms)``):

======================  ===========  =====================================
field                   shape        meaning
======================  ===========  =====================================
``pair_index``          ``[2, P]``   atom pairs with distance bounds
``pair_lower/upper``    ``[P]``      bounds in Angstrom (inf allowed)
``pair_is_bond``        ``[P]``      pair is 1-2 bonded
``pair_is_angle``       ``[P]``      pair is 1-3 (angle-defined)
``chiral_index``        ``[4, C]``   (n1, n2, n3, center) by CIP rank
``chiral_is_r``         ``[C]``      True if the center is R
``stereo_index``        ``[4, S]``   (a, b, c, d) across a stereo bond
``stereo_is_e``         ``[S]``      True if E
``planar_index``        ``[6, L]``   double-bond planarity groups
``vdw_radii``           ``[N]``      per-atom van der Waals radius
``atom_chain_id``       ``[N]``      chain/asym id per atom
``atom_pad_mask``       ``[N]``      True for real (non-padding) atoms
``connected_chain_index`` ``[2, K]`` covalently linked chain pairs
``symmetric_chain_index`` ``[2, M]`` chain pairs that must not superpose
======================  ===========  =====================================

Empty constraint sets are represented as zero-width tensors, never ``None``,
so potentials can be written without null checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Optional

import torch


def _empty(n_rows: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.zeros((n_rows, 0), dtype=dtype, device=device)


@dataclass
class ChemicalContext:
    """Atom-indexed chemistry for one prediction target."""

    n_atoms: int
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))

    # --- pairwise distance bounds (RDKit bounds matrix) ---
    pair_index: Optional[torch.Tensor] = None
    pair_lower: Optional[torch.Tensor] = None
    pair_upper: Optional[torch.Tensor] = None
    pair_is_bond: Optional[torch.Tensor] = None
    pair_is_angle: Optional[torch.Tensor] = None

    # --- stereochemistry ---
    chiral_index: Optional[torch.Tensor] = None
    chiral_is_r: Optional[torch.Tensor] = None
    stereo_index: Optional[torch.Tensor] = None
    stereo_is_e: Optional[torch.Tensor] = None
    planar_index: Optional[torch.Tensor] = None
    # [4, K] improper dihedrals (n1, n2, n3, center) at three-coordinate sp2
    # centers; restrained toward zero. Also used with inverted bounds for sp3
    # centers, which must NOT be planar.
    sp2_index: Optional[torch.Tensor] = None
    sp3_index: Optional[torch.Tensor] = None
    # [4, K] torsions about conjugated single bonds (amides), restrained flat
    torsion_index: Optional[torch.Tensor] = None

    # --- sterics / topology ---
    vdw_radii: Optional[torch.Tensor] = None
    atom_chain_id: Optional[torch.Tensor] = None
    atom_pad_mask: Optional[torch.Tensor] = None
    connected_chain_index: Optional[torch.Tensor] = None
    symmetric_chain_index: Optional[torch.Tensor] = None
    connected_atom_index: Optional[torch.Tensor] = None

    def __post_init__(self) -> None:
        dev = self.device
        n = self.n_atoms

        if self.pair_index is None:
            self.pair_index = _empty(2, torch.long, dev)
        for name in ("pair_lower", "pair_upper"):
            if getattr(self, name) is None:
                setattr(self, name, torch.zeros(0, dtype=torch.float32, device=dev))
        for name in ("pair_is_bond", "pair_is_angle"):
            if getattr(self, name) is None:
                setattr(self, name, torch.zeros(0, dtype=torch.bool, device=dev))

        if self.chiral_index is None:
            self.chiral_index = _empty(4, torch.long, dev)
        if self.chiral_is_r is None:
            self.chiral_is_r = torch.zeros(0, dtype=torch.bool, device=dev)
        if self.stereo_index is None:
            self.stereo_index = _empty(4, torch.long, dev)
        if self.stereo_is_e is None:
            self.stereo_is_e = torch.zeros(0, dtype=torch.bool, device=dev)
        if self.planar_index is None:
            self.planar_index = _empty(6, torch.long, dev)
        if self.sp2_index is None:
            self.sp2_index = _empty(4, torch.long, dev)
        if self.sp3_index is None:
            self.sp3_index = _empty(4, torch.long, dev)
        if self.torsion_index is None:
            self.torsion_index = _empty(4, torch.long, dev)

        if self.vdw_radii is None:
            self.vdw_radii = torch.full((n,), 1.7, dtype=torch.float32, device=dev)
        if self.atom_chain_id is None:
            self.atom_chain_id = torch.zeros(n, dtype=torch.long, device=dev)
        if self.atom_pad_mask is None:
            self.atom_pad_mask = torch.ones(n, dtype=torch.bool, device=dev)
        if self.connected_chain_index is None:
            self.connected_chain_index = _empty(2, torch.long, dev)
        if self.symmetric_chain_index is None:
            self.symmetric_chain_index = _empty(2, torch.long, dev)
        if self.connected_atom_index is None:
            self.connected_atom_index = _empty(2, torch.long, dev)

        self.validate()

    def validate(self) -> None:
        """Fail fast on malformed adapters.

        Catches the two mistakes that otherwise surface as silent garbage:
        out-of-range atom indices (usually an adapter that forgot to remap
        RDKit-local to global atom order) and mismatched parallel arrays.
        """
        n = self.n_atoms
        pairs = {
            "pair": (self.pair_index, 2, [self.pair_lower, self.pair_upper,
                                          self.pair_is_bond, self.pair_is_angle]),
            "chiral": (self.chiral_index, 4, [self.chiral_is_r]),
            "stereo": (self.stereo_index, 4, [self.stereo_is_e]),
            "planar": (self.planar_index, 6, []),
            "sp2": (self.sp2_index, 4, []),
            "sp3": (self.sp3_index, 4, []),
            "torsion": (self.torsion_index, 4, []),
        }
        for name, (idx, n_rows, companions) in pairs.items():
            if idx.dim() != 2 or idx.shape[0] != n_rows:
                raise ValueError(
                    f"{name}_index must have shape [{n_rows}, K], got "
                    f"{tuple(idx.shape)}"
                )
            if idx.numel() and (int(idx.max()) >= n or int(idx.min()) < 0):
                raise ValueError(
                    f"{name}_index references atom out of range [0, {n}): "
                    f"min={int(idx.min())} max={int(idx.max())}. "
                    "The adapter is probably emitting molecule-local indices."
                )
            for c in companions:
                if c.shape[0] != idx.shape[1]:
                    raise ValueError(
                        f"{name} companion array length {c.shape[0]} != "
                        f"{name}_index width {idx.shape[1]}"
                    )
        for name in ("vdw_radii", "atom_chain_id", "atom_pad_mask"):
            t = getattr(self, name)
            if t.shape[0] != n:
                raise ValueError(
                    f"{name} must have length n_atoms={n}, got {t.shape[0]}"
                )

    def to(self, device: torch.device | str) -> "ChemicalContext":
        """Move every tensor field to ``device`` (returns a new context)."""
        device = torch.device(device)
        kwargs = {}
        for f in fields(self):
            if f.name in ("n_atoms", "device"):
                continue
            v = getattr(self, f.name)
            kwargs[f.name] = v.to(device) if isinstance(v, torch.Tensor) else v
        return ChemicalContext(n_atoms=self.n_atoms, device=device, **kwargs)

    def summary(self) -> dict[str, int]:
        """Constraint counts, for logging and adapter smoke tests."""
        return {
            "n_atoms": self.n_atoms,
            "n_distance_pairs": int(self.pair_index.shape[1]),
            "n_chiral_centers": int(self.chiral_index.shape[1]),
            "n_stereo_bonds": int(self.stereo_index.shape[1]),
            "n_planar_groups": int(self.planar_index.shape[1]),
            "n_sp2_centers": int(self.sp2_index.shape[1]),
            "n_sp3_centers": int(self.sp3_index.shape[1]),
            "n_conjugated_torsions": int(self.torsion_index.shape[1]),
            "n_chains": int(self.atom_chain_id.max()) + 1 if self.n_atoms else 0,
        }
