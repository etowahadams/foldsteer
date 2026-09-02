"""Can one guidance call put an inverted stereocentre back?

This pins the property the whole chirality story turns on, in isolation from
any folding model: take a ligand, mirror it so every stereocentre is inverted,
and ask whether ``SteeringEngine.guide`` restores them in a single call.

Two things make this worth a test rather than a benchmark:

* it is an upper bound on the in-sampler behaviour. Nothing pushes back here,
  whereas in the real loop the denoiser re-predicts its own answer every step.
  A config that cannot repair an inverted centre in isolation certainly cannot
  do it against a denoiser.
* the shipped defaults fail it. At ``num_gd_steps=20`` and a chirality weight
  of 0.1 the descent runs out of iterations partway, and centres are left *at*
  the planar configuration -- neither inverted nor correct, and resolved by
  whichever side the next denoiser call happens to favour. That is a worse
  outcome than not moving them at all, and it is invisible to any metric that
  only looks at the final pose.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from foldsteer.adapters.rdkit_source import context_from_mols
from foldsteer.engine import SteeringEngine, default_config
from foldsteer.potentials import ChiralAtomPotential

RDLogger.DisableLog("rdApp.*")

# Drug-like, and deliberately varied in the way that turned out to matter:
# ring centres (which move as a rigid unit) versus acyclic ones carrying bulky
# flexible substituents (which do not).
SMILES = [
    "CC(C)C[C@H](NC(=O)[C@@H](N)Cc1ccccc1)C(=O)O",   # acyclic, 2 centres
    "C[C@H](O)[C@@H](C)[C@H](N)C(=O)O",              # acyclic, 3 centres
    "O[C@@H]1CC[C@H](N)C[C@@H]1O",                   # ring, 3 centres
    "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O",   # glucose, 5 ring centres
]
SEEDS = (1, 2, 3)


def _case(smiles, seed):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if AllChem.EmbedMolecule(mol, randomSeed=seed) != 0:
        return None
    AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
    mol = Chem.RemoveHs(mol)
    Chem.AssignStereochemistryFrom3D(mol)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    n = mol.GetNumAtoms()
    ctx = context_from_mols(
        [mol], [{i: i for i in range(n)}], n_atoms=n,
        atom_elements=[a.GetSymbol() for a in mol.GetAtoms()],
    )
    if ctx.chiral_index.shape[1] == 0:
        return None
    coords = torch.tensor(mol.GetConformer().GetPositions(), dtype=torch.float32)
    return ctx, coords


def _fraction_correct(coords, ctx):
    """Fraction of centres on the right side and not parked at the barrier.

    The 0.26 rad floor rejects a centre left near planar: it has not been
    repaired, it has been made ambiguous, and the denoiser resolves it by coin
    flip on the next step.
    """
    phi = ChiralAtomPotential({}).compute_variable(
        coords, ctx.chiral_index, need_grad=False)
    want = torch.where(ctx.chiral_is_r.bool(), 1.0, -1.0)
    return float(((torch.sign(phi) == want) & (phi.abs() > 0.26)).float().mean())


def _repair_rate(**config_kwargs):
    fractions = []
    for smiles in SMILES:
        for seed in SEEDS:
            case = _case(smiles, seed)
            if case is None:
                continue
            ctx, coords = case
            engine = SteeringEngine(
                default_config(fk_steering=False, **config_kwargs), ctx)

            mirrored = coords.clone()
            mirrored[:, 0] *= -1.0       # inverts every centre at once
            gen = torch.Generator().manual_seed(seed)
            mirrored = (mirrored + 0.3 * torch.randn(mirrored.shape,
                                                     generator=gen)).unsqueeze(0)

            fixed = mirrored + engine.guide(mirrored, t=0.5)
            fractions.append(_fraction_correct(fixed[0], ctx))
    assert fractions, "no cases ran"
    return sum(fractions) / len(fractions)


def test_shipped_defaults_are_under_converged():
    """Documents the defect, so a future retune cannot silently reintroduce it.

    If this starts passing at a high rate, the defaults changed and the numbers
    quoted in the plan need revisiting -- which is the point of asserting it.
    """
    rate = _repair_rate()
    assert rate < 0.95, (
        f"shipped defaults now repair {rate:.1%} of inverted centres; the "
        f"measured baseline was ~81%. Update the retuned defaults too."
    )


def test_retuned_weight_improves_repair():
    """The one-line fix: chirality 0.1 -> 0.3, bounds 0.01 -> 0.03.

    The bounds weight moves with it deliberately: chirality at 0.3 with bounds
    left at 0.01 still repairs, but it does so by out-muscling the bond and
    angle restraints, so the flip arrives with distorted local geometry.

    This asserts a clear improvement rather than perfection, because it is not
    perfect -- measured 94% here against 87% for the shipped defaults, with the
    residue concentrated on acyclic centres carrying flexible substituents.
    """
    rate = _repair_rate(weight_overrides={"ChiralAtomPotential": 0.3,
                                          "BoundsMatrixPotential": 0.03})
    assert rate > _repair_rate() + 0.05, (
        f"retuned weight repaired {rate:.1%}, no better than shipped"
    )


def test_stronger_guidance_does_not_break_correct_centres():
    """The safety half: guidance must never invert a centre that was right.

    Without this, "repairs 100%" is not a result -- a potential strong enough
    to flip anything would score just as well.
    """
    for kwargs in ({},
                   {"weight_overrides": {"ChiralAtomPotential": 0.3,
                                         "BoundsMatrixPotential": 0.03}},
):
        for smiles in SMILES:
            case = _case(smiles, 1)
            if case is None:
                continue
            ctx, coords = case
            engine = SteeringEngine(
                default_config(fk_steering=False, **kwargs), ctx)
            gen = torch.Generator().manual_seed(7)
            jittered = (coords + 0.3 * torch.randn(coords.shape,
                                                   generator=gen)).unsqueeze(0)
            fixed = jittered + engine.guide(jittered, t=0.5)
            assert _fraction_correct(fixed[0], ctx) == 1.0, (
                f"{smiles} with {kwargs}: guidance broke a correct centre"
            )


if __name__ == "__main__":
    print(f"shipped  {_repair_rate():.1%}")
    print("retuned  %.1f%%" % (100 * _repair_rate(
        weight_overrides={"ChiralAtomPotential": 0.3,
                          "BoundsMatrixPotential": 0.03})))
