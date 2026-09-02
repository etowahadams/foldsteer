"""Extract chemical constraints from RDKit molecules.

This is the shared front half of every adapter: whatever the host model calls
its ligands, they reduce to RDKit ``Mol`` objects, and the constraints below
come from the molecular graph alone - no coordinates and no model state.

Because it depends only on RDKit, this module is testable in isolation, which
is what makes the whole package verifiable without a GPU or model weights.
"""

from __future__ import annotations

import logging
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import HybridizationType
from rdkit.Chem.rdchem import BondStereo, Mol
from rdkit.Chem.rdDistGeom import GetMoleculeBoundsMatrix

from ..context import ChemicalContext

logger = logging.getLogger(__name__)

# Periodic-table VDW radii, Angstrom. RDKit ships these; fall back for
# elements it does not know.
_DEFAULT_VDW = 1.7


def vdw_radius(symbol: str) -> float:
    try:
        pt = Chem.GetPeriodicTable()
        return float(pt.GetRvdw(symbol.capitalize()))
    except Exception:
        return _DEFAULT_VDW


def bounds_constraints(
    mol: Mol, idx_map: Mapping[int, int]
) -> tuple[list[tuple[int, int]], list[float], list[float], list[bool], list[bool]]:
    """Pairwise distance bounds from RDKit distance geometry.

    ``idx_map`` maps molecule-local atom index to global atom index in the
    host model's coordinate tensor. Atoms absent from the map (typically
    hydrogens, which AF3-family models do not predict) are skipped.

    Returns bond/angle flags alongside the bounds so the potential can apply
    different buffers to 1-2, 1-3, and longer-range pairs.
    """
    if mol.GetNumAtoms() <= 1:
        return [], [], [], [], []

    mol.UpdatePropertyCache(strict=False)
    Chem.GetSymmSSSR(mol)

    bounds = GetMoleculeBoundsMatrix(
        mol,
        set15bounds=True,
        scaleVDW=True,
        doTriangleSmoothing=True,
        useMacrocycle14config=False,
    )
    bonded = {
        tuple(sorted(b))
        for b in mol.GetSubstructMatches(Chem.MolFromSmarts("*~*"))
    }
    angled = {
        tuple(sorted((a[0], a[2])))
        for a in mol.GetSubstructMatches(Chem.MolFromSmarts("*~*~*"))
    }

    idx, lower, upper, is_bond, is_angle = [], [], [], [], []
    for i, j in zip(*np.triu_indices(mol.GetNumAtoms(), k=1)):
        i, j = int(i), int(j)
        if i not in idx_map or j not in idx_map:
            continue
        key = (i, j)
        idx.append((idx_map[i], idx_map[j]))
        # RDKit convention: upper triangle holds upper bounds, lower the lower.
        upper.append(float(bounds[i, j]))
        lower.append(float(bounds[j, i]))
        is_bond.append(key in bonded)
        is_angle.append(key in angled)
    return idx, lower, upper, is_bond, is_angle


def chiral_constraints(
    mol: Mol, idx_map: Mapping[int, int]
) -> tuple[list[tuple[int, int, int, int]], list[bool]]:
    """Improper-dihedral quadruples for every specified tetrahedral center.

    Substituents are ordered by CIP rank, so the sign of the improper dihedral
    over ``(n1, n2, n3, center)`` fixes the configuration. Only sp3 centers with
    at most four neighbors are emitted; anything else has no well-defined
    tetrahedral improper.

    Two deliberate choices about *which* centers count and *how* the target is
    derived, both aimed at the same failure:

    ``Chem.FindMolChiralCenters(mol, includeUnassigned=False)`` returns only
    **uppercase R/S** — true CIP stereocenters. Stereochemistry on a saturated
    ring where the molecule is achiral overall (a 1,4-disubstituted cyclohexane,
    cis versus trans) is reported by RDKit as lowercase ``r``/``s``, and that
    call returns *nothing* for it. Such centers were therefore never restrained,
    silently: on ``rnp_post_2025`` that is 24 of 3186 specified centers, but it
    is **total** for the four molecules it hits. ``FindPotentialStereo`` covers
    both, and cis/trans on a saturated ring is exactly the kind of thing a
    medicinal chemist means by "the model must respect my stereo".

    The target is then taken from the **reference conformer's own geometry**
    rather than from a CIP letter. That is what makes the wider enumeration
    usable — ``r``/``s`` carries no R/S label to compare against — and it drops
    the dependence on CIP labelling altogether, which is what allowed the gap in
    the first place. On true R/S centers the two agree exactly, verified in
    ``tests/test_chirality_convention.py``.
    """
    idx: list[tuple[int, int, int, int]] = []
    is_r: list[bool] = []
    if not all(a.HasProp("_CIPRank") for a in mol.GetAtoms()):
        return idx, is_r
    if not mol.GetNumConformers():
        # No geometry to read the target from. Stereo is perceived from the
        # reference conformer in the first place, so this means the caller has
        # nothing to restrain toward.
        logger.warning("foldsteer: mol has no conformer; no chiral constraints")
        return idx, is_r

    conformer = mol.GetConformer()
    for entry in Chem.FindPotentialStereo(mol):
        if str(entry.type) != "Atom_Tetrahedral":
            continue
        if str(entry.specified) != "Specified":
            continue  # unspecified: nothing was asked for, nothing to enforce
        center_idx = int(entry.centeredOn)
        center = mol.GetAtomWithIdx(center_idx)
        if center.GetHybridization() != HybridizationType.SP3:
            continue
        neighbors = sorted(
            ((n.GetIdx(), int(n.GetProp("_CIPRank"))) for n in center.GetNeighbors()),
            key=lambda kv: kv[1],
            reverse=True,
        )
        if len(neighbors) > 4:
            continue
        ranked = tuple(n for n, _ in neighbors)
        if len(ranked) < 3:
            continue
        quad = (*ranked[:3], center_idx)
        if all(a in idx_map for a in quad):
            idx.append(tuple(idx_map[a] for a in quad))  # type: ignore[arg-type]
            is_r.append(_reference_improper_sign(conformer, *quad) > 0.0)
    return idx, is_r


def _reference_improper_sign(conformer, i: int, j: int, k: int, l: int) -> float:
    """Sign of the improper dihedral ``(i, j, k, l)`` in a conformer.

    Matches :class:`foldsteer.potentials.DihedralVariable` exactly — same
    cross-product convention — so the restraint's dead zone lands on the side
    the reference conformer is already on.
    """
    pos = conformer.GetPositions()
    r_ij, r_kj, r_kl = pos[i] - pos[j], pos[k] - pos[j], pos[k] - pos[l]
    n_ijk, n_jkl = np.cross(r_ij, r_kj), np.cross(r_kj, r_kl)
    return float(np.sign(np.dot(r_kj, np.cross(n_ijk, n_jkl))))


def stereo_constraints(
    mol: Mol, idx_map: Mapping[int, int]
) -> tuple[list[tuple[int, int, int, int]], list[bool]]:
    """Dihedral quadruples across E/Z double bonds."""
    idx: list[tuple[int, int, int, int]] = []
    is_e: list[bool] = []
    if not all(a.HasProp("_CIPRank") for a in mol.GetAtoms()):
        return idx, is_e

    for bond in mol.GetBonds():
        stereo = bond.GetStereo()
        if stereo not in {BondStereo.STEREOE, BondStereo.STEREOZ}:
            continue
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()

        def ranked_neighbors(atom_idx: int, exclude: int) -> list[int]:
            ns = [
                (n.GetIdx(), int(n.GetProp("_CIPRank")))
                for n in mol.GetAtomWithIdx(atom_idx).GetNeighbors()
                if n.GetIdx() != exclude
            ]
            ns.sort(key=lambda kv: kv[1], reverse=True)
            return [n for n, _ in ns]

        s_ns = ranked_neighbors(start, end)
        e_ns = ranked_neighbors(end, start)
        if not s_ns or not e_ns:
            continue
        quad = (s_ns[0], start, end, e_ns[0])
        if all(a in idx_map for a in quad):
            idx.append(tuple(idx_map[a] for a in quad))  # type: ignore[arg-type]
            is_e.append(stereo == BondStereo.STEREOE)
    return idx, is_e


def planar_constraints(
    mol: Mol, idx_map: Mapping[int, int]
) -> list[tuple[int, int, int, int, int, int]]:
    """Six-atom groups defining planarity at sp2 centers.

    Layout is ``(c0, s0a, s0b, c1, s1a, s1b)``: each sp2 center followed by its
    two other substituents. The potential builds two improper dihedrals from
    this. Groups where either center lacks two substituents (terminal ``=CH2``)
    are skipped - planarity is then unconstrained.

    Covers three bond classes, all of which are planar for the same reason
    (a pi system that resists twisting):

    * formal double bonds (``C=C``, ``C=N``)
    * aromatic bonds - RDKit types these ``AROMATIC``, *not* ``DOUBLE``, so
      matching on bond order alone silently misses every ring
    * amide C-N bonds, where conjugation gives partial double-bond character
      despite a single-bond order

    Protenix-v2 singles out sp2 planarity and amide flatness as checks that
    standard PoseBusters validity misses, and reports twisted amides in
    predictions that pass the original filter. Restricting this function to
    ``BondType.DOUBLE`` would reproduce that blind spot.
    """
    amide_bonds: set[tuple[int, int]] = set()
    amide = Chem.MolFromSmarts("[NX3][CX3](=[OX1])")
    for match in mol.GetSubstructMatches(amide):
        n_idx, c_idx = match[0], match[1]
        amide_bonds.add(tuple(sorted((n_idx, c_idx))))

    groups = []
    for bond in mol.GetBonds():
        a0, a1 = bond.GetBeginAtom(), bond.GetEndAtom()
        key = tuple(sorted((a0.GetIdx(), a1.GetIdx())))
        is_planar_bond = (
            bond.GetBondType() == Chem.BondType.DOUBLE
            or bond.GetIsAromatic()
            or key in amide_bonds
        )
        if not is_planar_bond:
            continue
        if HybridizationType.SP2 not in (a0.GetHybridization(),
                                         a1.GetHybridization()):
            continue
        s0 = [n.GetIdx() for n in a0.GetNeighbors() if n.GetIdx() != a1.GetIdx()]
        s1 = [n.GetIdx() for n in a1.GetNeighbors() if n.GetIdx() != a0.GetIdx()]
        if len(s0) < 2 or len(s1) < 2:
            continue
        group = (a0.GetIdx(), s0[0], s0[1], a1.GetIdx(), s1[0], s1[1])
        if all(a in idx_map for a in group):
            groups.append(tuple(idx_map[a] for a in group))
    return groups  # type: ignore[return-value]


def center_geometry_constraints(
    mol: Mol, idx_map: Mapping[int, int]
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    """Improper-dihedral quadruples for sp2 (planar) and sp3 (pyramidal) centers.

    Returns ``(sp2, sp3)``. Each entry is ``(n1, n2, n3, center)`` over exactly
    three heavy-atom neighbors.

    Only three-coordinate centers qualify: with two heavy neighbors there is no
    improper to define, and with four the geometry is already pinned by the
    chirality term (if assigned) or the bounds matrix.

    This runs on the heavy-atom graph because AF3-family models do not predict
    hydrogens. That is also why it is needed - after stripping H, an aromatic
    CH has only two ring neighbors and drops out of double-bond-based
    planarity entirely.
    """
    sp2: list[tuple[int, int, int, int]] = []
    sp3: list[tuple[int, int, int, int]] = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        neighbors = [n.GetIdx() for n in atom.GetNeighbors()
                     if n.GetAtomicNum() != 1]
        if len(neighbors) != 3:
            continue
        quad = (neighbors[0], neighbors[1], neighbors[2], atom.GetIdx())
        if not all(a in idx_map for a in quad):
            continue
        mapped = tuple(idx_map[a] for a in quad)
        hyb = atom.GetHybridization()
        if hyb == HybridizationType.SP2:
            sp2.append(mapped)  # type: ignore[arg-type]
        elif hyb == HybridizationType.SP3:
            # An sp3 nitrogen that is conjugated (amide N, aniline N) is
            # effectively planar despite its formal hybridization; excluding
            # aromatic-adjacent and amide nitrogens avoids fighting the sp2
            # term over the same atom.
            if atom.GetSymbol() == "N" and any(
                n.GetIsAromatic() or n.GetHybridization() == HybridizationType.SP2
                for n in atom.GetNeighbors()
            ):
                continue
            sp3.append(mapped)  # type: ignore[arg-type]
    return sp2, sp3


def conjugated_torsion_constraints(
    mol: Mol, idx_map: Mapping[int, int]
) -> list[tuple[int, int, int, int]]:
    """Torsion quadruples about amide C-N bonds.

    Emits ``(x, c, n, y)`` where ``x`` is a heavy neighbour of the carbonyl
    carbon (preferring the carbonyl oxygen, which is always present) and ``y``
    a heavy neighbour of the nitrogen. The potential restrains ``|sin|`` of
    this torsion, so both the cis and trans planar forms are allowed.

    Tertiary amides yield two quadruples (one per N-substituent); secondary
    amides yield one. Formamide-like fragments where N has no heavy substituent
    are skipped.
    """
    quads: list[tuple[int, int, int, int]] = []
    patt = Chem.MolFromSmarts("[NX3][CX3]=[OX1]")
    for n_idx, c_idx, o_idx in mol.GetSubstructMatches(patt):
        n_subs = [
            nb.GetIdx() for nb in mol.GetAtomWithIdx(n_idx).GetNeighbors()
            if nb.GetIdx() != c_idx and nb.GetAtomicNum() != 1
        ]
        for y in n_subs:
            quad = (o_idx, c_idx, n_idx, y)
            if all(a in idx_map for a in quad):
                quads.append(tuple(idx_map[a] for a in quad))  # type: ignore
    return quads


def context_from_mols(
    mols: Sequence[Mol],
    idx_maps: Sequence[Mapping[int, int]],
    n_atoms: int,
    *,
    atom_chain_id: Optional[Sequence[int]] = None,
    atom_elements: Optional[Sequence[str]] = None,
    connected_chain_index: Optional[Sequence[tuple[int, int]]] = None,
    symmetric_chain_index: Optional[Sequence[tuple[int, int]]] = None,
    atom_pad_mask: Optional[Sequence[bool]] = None,
    device: torch.device | str = "cpu",
) -> ChemicalContext:
    """Build a :class:`ChemicalContext` from per-ligand RDKit molecules.

    Parameters
    ----------
    mols, idx_maps:
        Parallel sequences. ``idx_maps[i]`` maps local atom indices of
        ``mols[i]`` to global indices in the model's coordinate tensor.
    n_atoms:
        Total atom count of the coordinate tensor, including protein atoms
        that carry no ligand constraints.
    """
    device = torch.device(device)
    if len(mols) != len(idx_maps):
        raise ValueError(
            f"mols and idx_maps must be parallel: {len(mols)} vs {len(idx_maps)}"
        )

    pair_idx: list[tuple[int, int]] = []
    lower: list[float] = []
    upper: list[float] = []
    is_bond: list[bool] = []
    is_angle: list[bool] = []
    chiral: list[tuple[int, int, int, int]] = []
    chiral_r: list[bool] = []
    stereo: list[tuple[int, int, int, int]] = []
    stereo_e: list[bool] = []
    planar: list[tuple[int, ...]] = []
    sp2: list[tuple[int, int, int, int]] = []
    sp3: list[tuple[int, int, int, int]] = []
    torsions: list[tuple[int, int, int, int]] = []

    for mol, imap in zip(mols, idx_maps):
        try:
            pi, lo, up, ib, ia = bounds_constraints(mol, imap)
            pair_idx += pi
            lower += lo
            upper += up
            is_bond += ib
            is_angle += ia

            ci, cr = chiral_constraints(mol, imap)
            chiral += ci
            chiral_r += cr

            si, se = stereo_constraints(mol, imap)
            stereo += si
            stereo_e += se

            planar += planar_constraints(mol, imap)

            g2, g3 = center_geometry_constraints(mol, imap)
            sp2 += g2
            sp3 += g3

            torsions += conjugated_torsion_constraints(mol, imap)
        except Exception as exc:  # a malformed ligand must not abort folding
            logger.warning(
                "foldsteer: skipping constraints for one molecule (%s: %s)",
                type(exc).__name__, exc,
            )

    def _idx(rows: list, arity: int) -> torch.Tensor:
        if not rows:
            return torch.zeros((arity, 0), dtype=torch.long, device=device)
        return torch.tensor(rows, dtype=torch.long, device=device).T.contiguous()

    def _f(vals: list) -> torch.Tensor:
        return torch.tensor(vals, dtype=torch.float32, device=device)

    def _b(vals: list) -> torch.Tensor:
        return torch.tensor(vals, dtype=torch.bool, device=device)

    radii = (
        torch.tensor([vdw_radius(e) for e in atom_elements],
                     dtype=torch.float32, device=device)
        if atom_elements is not None else None
    )
    chains = (
        torch.tensor(list(atom_chain_id), dtype=torch.long, device=device)
        if atom_chain_id is not None else None
    )
    pad = (
        torch.tensor(list(atom_pad_mask), dtype=torch.bool, device=device)
        if atom_pad_mask is not None else None
    )

    def _chain_pairs(pairs) -> Optional[torch.Tensor]:
        if not pairs:
            return None
        return torch.tensor(list(pairs), dtype=torch.long,
                            device=device).T.contiguous()

    return ChemicalContext(
        n_atoms=n_atoms,
        device=device,
        pair_index=_idx(pair_idx, 2),
        pair_lower=_f(lower),
        pair_upper=_f(upper),
        pair_is_bond=_b(is_bond),
        pair_is_angle=_b(is_angle),
        chiral_index=_idx(chiral, 4),
        chiral_is_r=_b(chiral_r),
        stereo_index=_idx(stereo, 4),
        stereo_is_e=_b(stereo_e),
        planar_index=_idx(planar, 6),
        sp2_index=_idx(sp2, 4),
        sp3_index=_idx(sp3, 4),
        torsion_index=_idx(torsions, 4),
        vdw_radii=radii,
        atom_chain_id=chains,
        atom_pad_mask=pad,
        connected_chain_index=_chain_pairs(connected_chain_index),
        symmetric_chain_index=_chain_pairs(symmetric_chain_index),
    )
