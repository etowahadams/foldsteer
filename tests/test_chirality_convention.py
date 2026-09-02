"""Pin the sign convention and coverage of the tetrahedral restraint.

``tests/test_gradients.py`` only asserts that a mirrored molecule scores worse
than the original. That catches a globally inverted convention but not a
*case-dependent* one -- and there are two cases that are easy to get wrong
independently, because they reach ``chiral_constraints`` with different numbers
of neighbours:

* a centre with three heavy substituents and an implicit hydrogen (the common
  drug-like case), where the hydrogen is the lowest-priority substituent and is
  not in the coordinate tensor at all;
* a fully substituted centre with four heavy neighbours, where the extractor
  keeps the three highest CIP ranks and drops the fourth.

If those two disagreed, steering would drive one class of stereocentre to the
correct label and the other to its enantiomer, and the mirror test would still
pass for both.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from foldsteer.adapters.rdkit_source import chiral_constraints, context_from_mols
from foldsteer.potentials import ChiralAtomPotential


def _context(mol):
    """The real :class:`ChemicalContext`, not a stand-in.

    Building it through ``context_from_mols`` keeps the dtypes and index layout
    the potentials actually see -- ``chiral_is_r`` is a bool mask, and a float
    stand-in would fail inside ``torch.where`` rather than testing anything.
    """
    n = mol.GetNumAtoms()
    return context_from_mols(
        [mol], [{i: i for i in range(n)}], n_atoms=n,
        atom_elements=[a.GetSymbol() for a in mol.GetAtoms()],
    )

# (smiles, expected CIP label, heavy-neighbour count at the centre)
CASES = [
    ("C[C@H](N)C(=O)O", "S", 3),      # L-alanine
    ("C[C@@H](N)C(=O)O", "R", 3),     # D-alanine
    ("CC[C@H](C)N", "S", 3),          # (S)-2-butanamine
    ("CC[C@@H](C)N", "R", 3),
    ("F[C@H](Cl)Br", "R", 3),         # no carbon substituents at all
    ("F[C@@H](Cl)Br", "S", 3),
    ("C[C@](F)(Cl)Br", "S", 4),       # fully substituted
    ("C[C@@](F)(Cl)Br", "R", 4),
]


def _prepare(smiles):
    """Embed, strip hydrogens, and re-perceive stereo from the 3D coordinates.

    This mirrors what the OF3 adapter does: it never sees explicit hydrogens,
    and it assigns stereo from the reference conformer rather than trusting
    tags carried over from the SMILES.
    """
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=0xF00D) == 0, smiles
    AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
    mol = Chem.RemoveHs(mol)
    Chem.AssignStereochemistryFrom3D(mol)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return mol


def test_sign_conventions():
    """R -> improper > 0, S -> improper < 0, for both arities."""
    improper = ChiralAtomPotential({})
    seen_arities = set()

    for smiles, expected_label, n_heavy in CASES:
        mol = _prepare(smiles)
        labels = dict(Chem.FindMolChiralCenters(mol, includeUnassigned=False))
        index, is_r = chiral_constraints(mol, {i: i for i in range(mol.GetNumAtoms())})
        assert len(index) == 1, f"{smiles}: expected one restrained centre"

        centre = index[0][3]
        assert labels[centre] == expected_label, (
            f"{smiles}: RDKit says {labels[centre]}, expected {expected_label}"
        )
        assert mol.GetAtomWithIdx(centre).GetDegree() == n_heavy, (
            f"{smiles}: expected {n_heavy} heavy neighbours"
        )
        assert bool(is_r[0]) == (expected_label == "R"), (
            f"{smiles}: chiral_constraints disagrees with the CIP label"
        )
        seen_arities.add(n_heavy)

        coords = torch.tensor(mol.GetConformer().GetPositions(),
                              dtype=torch.float64)
        idx = torch.tensor(index, dtype=torch.long).T

        phi = improper.compute_variable(coords, idx, need_grad=False)
        want_r = expected_label == "R"

        assert (float(phi[0]) > 0) == want_r, (
            f"{smiles} ({expected_label}, {n_heavy} heavy): improper "
            f"{float(phi[0]):+.3f} has the wrong sign"
        )
        # An ideal tetrahedral centre sits well outside the 30 degree dead
        # zone. If this drifts, the buffer needs revisiting.
        assert 0.45 < abs(float(phi[0])) < 0.95, (
            f"{smiles}: |phi| = {abs(float(phi[0])):.3f} is not tetrahedral"
        )

    assert seen_arities == {3, 4}, f"only covered arities {seen_arities}"


def test_correct_geometry_is_inert():
    """The restraint must be exactly zero on a correct centre.

    This is the property that makes steering safe to leave on: a prediction the
    model already got right must get zero energy *and* zero gradient.
    """
    for smiles, _, _ in CASES:
        mol = _prepare(smiles)
        ctx = _context(mol)
        coords = torch.tensor(mol.GetConformer().GetPositions(),
                              dtype=torch.float64).unsqueeze(0)

        pot = ChiralAtomPotential({})
        energy, grad = pot.energy_and_gradient(coords, ctx, dict(buffer=0.5236))
        assert float(energy.max()) == 0.0, f"{smiles}: not inert"
        assert float(grad.abs().max()) == 0.0, f"{smiles}: guidance moved atoms"


def test_relative_ring_stereo_is_restrained():
    """cis/trans on a saturated ring must be restrained, and told apart.

    ``FindMolChiralCenters(includeUnassigned=False)`` returns only uppercase
    R/S. A 1,4-disubstituted cyclohexane is achiral overall, so RDKit describes
    its two centres with lowercase ``r``/``s`` and that call returns nothing --
    which meant these were silently never restrained, on a motif that is
    everywhere in medicinal chemistry. Getting cis where trans was asked for is
    a different compound, and PoseBusters correctly fails it.

    Distinguishing the two is the real assertion here: merely emitting two
    constraints would be useless if both diastereomers got the same target.
    """
    cis = _prepare("OC[C@H]1CC[C@H](CO)CC1")
    trans = _prepare("OC[C@H]1CC[C@@H](CO)CC1")

    targets = {}
    for name, mol in (("cis", cis), ("trans", trans)):
        assert not Chem.FindMolChiralCenters(mol, includeUnassigned=False), (
            f"{name}: expected no uppercase R/S centres, or this test is "
            f"no longer covering the case it was written for"
        )
        index, is_r = chiral_constraints(
            mol, {i: i for i in range(mol.GetNumAtoms())})
        assert len(index) == 2, f"{name}: expected 2 restraints, got {len(index)}"
        targets[name] = list(map(bool, is_r))

    assert targets["cis"] != targets["trans"], (
        f"cis and trans got the same restraint targets ({targets['cis']}); "
        f"the restraint cannot tell the diastereomers apart"
    )


def test_true_rs_centres_are_unchanged_by_the_wider_enumeration():
    """Widening the enumeration must not perturb centres that already worked.

    The target now comes from the reference conformer's geometry rather than
    the CIP letter. On a true R/S centre the two must agree exactly, or every
    previously-correct restraint silently flips to its enantiomer.
    """
    for smiles, expected_label, _ in CASES:
        mol = _prepare(smiles)
        index, is_r = chiral_constraints(
            mol, {i: i for i in range(mol.GetNumAtoms())})
        assert len(index) == 1, smiles
        assert bool(is_r[0]) == (expected_label == "R"), (
            f"{smiles}: conformer-derived target disagrees with the CIP label "
            f"{expected_label}"
        )


if __name__ == "__main__":
    test_sign_conventions()
    test_correct_geometry_is_inert()
    test_relative_ring_stereo_is_restrained()
    test_true_rs_centres_are_unchanged_by_the_wider_enumeration()
    print("ok")
