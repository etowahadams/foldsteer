"""Regression tests for the OpenFold3 chemistry extraction.

Each test here pins down one way the extraction failed *silently* when the
adapter was first run against real OF3 inference output: no exception, no
warning, just an empty constraint set and steering that did nothing.

The adapter only reads ``element``, ``chain_id``, ``molecule_type_id`` and
``bonds.as_array()`` off the AtomArray, so a duck-typed stub stands in for
biotite. That keeps the suite runnable with no folding model, no biotite and
no GPU, which is the property the rest of the tests have.
"""
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from rdkit import Chem

from foldsteer.adapters.openfold3 import (
    _ligand_mask,
    _mols_from_atom_array,
    context_from_of3_batch,
)

PROTEIN, LIGAND = 0, 3  # MoleculeType


class FakeBonds:
    def __init__(self, rows):
        self._rows = np.asarray(rows, dtype=int).reshape(-1, 3)

    def as_array(self):
        return self._rows


class FakeAtomArray:
    """The subset of biotite's AtomArray interface the adapter touches."""

    def __init__(self, elements, chain_id, molecule_type_id, bonds):
        self.element = np.asarray(elements, dtype="U2")
        self.chain_id = np.asarray(chain_id, dtype="U4")
        self.molecule_type_id = np.asarray(molecule_type_id)
        self.bonds = FakeBonds(bonds)
        # Present, and deliberately meaningless: at inference this holds the
        # coordinates the model is about to predict, not a reference pose.
        self.coord = np.zeros((len(self.element), 3))

    def __len__(self):
        return len(self.element)


def benzene_array(n_protein=4):
    """n_protein protein atoms in chain A, then a benzene ring in chain L.

    Bond orders alternate 5/6 -- biotite's AROMATIC_SINGLE / AROMATIC_DOUBLE,
    which is how OF3 stores an aromatic ring.
    """
    elements = ["C"] * n_protein + ["C"] * 6
    chain_id = ["A"] * n_protein + ["L"] * 6
    mtype = [PROTEIN] * n_protein + [LIGAND] * 6
    bonds = [
        (n_protein + i, n_protein + (i + 1) % 6, 5 if i % 2 == 0 else 6)
        for i in range(6)
    ]
    return FakeAtomArray(elements, chain_id, mtype, bonds)


def alanine_array():
    """N-C(alpha)(-C)(-O) in chain L: one tetrahedral, potentially chiral centre."""
    elements = ["N", "C", "C", "O"]
    bonds = [(0, 1, 1), (1, 2, 1), (1, 3, 1)]
    return FakeAtomArray(elements, ["L"] * 4, [LIGAND] * 4, bonds)


# --- defect 1: MoleculeType is an IntEnum, so a string test matches nothing --
def test_ligand_mask_accepts_integer_molecule_type():
    aa = benzene_array()
    mask = _ligand_mask(aa)
    assert mask.sum() == 6
    assert mask[4:].all() and not mask[:4].any()


def test_ligand_mask_still_accepts_strings():
    aa = benzene_array()
    aa.molecule_type_id = np.array(["protein"] * 4 + ["ligand"] * 6)
    assert _ligand_mask(aa).sum() == 6


def test_ligand_mask_falls_back_to_hetero():
    aa = benzene_array()
    del aa.molecule_type_id
    aa.hetero = np.array([False] * 4 + [True] * 6)
    assert _ligand_mask(aa).sum() == 6


# --- defect 2: orders 5/6 are AROMATIC_SINGLE/DOUBLE, not both AROMATIC ------
def test_aromatic_ring_survives_sanitization():
    mols, idx_maps = _mols_from_atom_array(benzene_array())
    assert len(mols) == 1, "aromatic ligand was dropped (kekulization failure?)"
    assert Chem.MolToSmiles(mols[0]) == "c1ccccc1"
    # Local -> global indices must point past the protein atoms.
    assert idx_maps[0] == {i: i + 4 for i in range(6)}


# --- defect 3: stereo must come from ref_pos, not atom_array.coord -----------
def _tetrahedral_ref_pos(sign=1.0, n_atoms=4):
    """A ref_pos whose chain-L block is a genuine tetrahedral centre."""
    pos = np.zeros((n_atoms, 3))
    pos[0] = (1.5, 0.0, 0.0)
    pos[1] = (0.0, 0.0, 0.0)
    pos[2] = (-0.5, 1.4, 0.0)
    pos[3] = (-0.5, -0.7, sign * 1.2)
    return pos


def test_stereo_is_perceived_from_ref_pos():
    aa = alanine_array()
    mols, _ = _mols_from_atom_array(aa, ref_pos=_tetrahedral_ref_pos())
    assert len(mols) == 1
    assert mols[0].GetNumConformers() == 1
    tags = [a.GetChiralTag() for a in mols[0].GetAtoms()]
    assert any(t != Chem.ChiralType.CHI_UNSPECIFIED for t in tags), (
        "no chiral tag assigned from the reference conformer"
    )


def test_opposite_ref_pos_gives_opposite_chirality():
    aa = alanine_array()
    tags = []
    for sign in (1.0, -1.0):
        mols, _ = _mols_from_atom_array(
            aa, ref_pos=_tetrahedral_ref_pos(sign=sign)
        )
        tags.append(mols[0].GetAtomWithIdx(1).GetChiralTag())
    assert tags[0] != tags[1]


def test_degenerate_ref_pos_does_not_raise():
    """All-zero coordinates are what atom_array.coord holds at inference."""
    aa = alanine_array()
    mols, _ = _mols_from_atom_array(aa, ref_pos=np.zeros((4, 3)))
    assert len(mols) == 1                     # ligand kept ...
    assert mols[0].GetNumConformers() == 0    # ... but no stereo invented


def test_ref_pos_accepts_batched_tensor():
    aa = alanine_array()
    ref = torch.tensor(_tetrahedral_ref_pos())[None, None]  # [1, 1, N, 3]
    mols, _ = _mols_from_atom_array(aa, ref_pos=ref)
    assert mols[0].GetNumConformers() == 1


# --- context_from_of3_batch -------------------------------------------------
def _batch(aa, atom_mask, ref_pos=None):
    b = {"atom_array": [aa], "atom_mask": atom_mask}
    if ref_pos is not None:
        b["ref_pos"] = ref_pos
    return b


def test_context_from_batch_with_extra_leading_axis():
    """atom_mask can be [B, 1, N]; the pad mask must still be length N."""
    aa = benzene_array()
    n = len(aa) + 3  # padded coordinate tensor is longer than the AtomArray
    mask = torch.ones(1, 1, n)
    ctx = context_from_of3_batch(_batch(aa, mask))
    assert ctx is not None
    assert ctx.n_atoms == n
    assert ctx.atom_pad_mask.shape == (n,)
    assert bool(ctx.atom_pad_mask[:len(aa)].all())
    assert not bool(ctx.atom_pad_mask[len(aa):].any())


def test_context_respects_atom_mask():
    aa = benzene_array()
    n = len(aa)
    mask = torch.ones(1, n)
    mask[0, -1] = 0
    ctx = context_from_of3_batch(_batch(aa, mask))
    assert not bool(ctx.atom_pad_mask[-1])


def test_ligand_free_batch_returns_none():
    """No ligand -> run unsteered, rather than pay an O(N^2) steric term."""
    aa = FakeAtomArray(["C"] * 4, ["A"] * 4, [PROTEIN] * 4, [(0, 1, 1)])
    assert context_from_of3_batch(_batch(aa, torch.ones(1, 4))) is None


def test_missing_atom_array_returns_none():
    assert context_from_of3_batch({"atom_mask": torch.ones(1, 4)}) is None


def test_lone_ion_is_skipped():
    """A single-atom ligand chain has no internal geometry to restrain."""
    aa = FakeAtomArray(["C", "C", "Zn"], ["A", "A", "Z"],
                       [PROTEIN, PROTEIN, LIGAND], [(0, 1, 1)])
    assert context_from_of3_batch(_batch(aa, torch.ones(1, 3))) is None


def test_stats_count_ligand_chains():
    from foldsteer.adapters.openfold3 import STATS, reset_stats

    reset_stats()
    aa = benzene_array()
    context_from_of3_batch(_batch(aa, torch.ones(1, len(aa))))
    assert STATS["targets"] == 1 and STATS["ligand_chains"] == 1
    reset_stats()
    assert STATS["targets"] == 0 and STATS["contexts"] == []
