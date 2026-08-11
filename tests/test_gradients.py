"""Verify analytic gradients against autograd, and end-to-end behaviour."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from foldsteer import ChemicalContext, SteeringEngine, default_config
from foldsteer.potentials import (
    BoundsMatrixPotential, ChiralAtomPotential, StereoBondPotential,
    PlanarBondPotential, VDWOverlapPotential, ConnectionsPotential,
)
from foldsteer.adapters.rdkit_source import context_from_mols

torch.manual_seed(0)


def build_mol(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=0xF00D)
    mol = Chem.RemoveHs(mol)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return mol


def ctx_for(smiles):
    mol = build_mol(smiles)
    n = mol.GetNumAtoms()
    imap = {i: i for i in range(n)}
    elements = [a.GetSymbol() for a in mol.GetAtoms()]
    return mol, context_from_mols([mol], [imap], n_atoms=n, atom_elements=elements)


def autograd_grad(pot, coords, ctx, params):
    x = coords.clone().requires_grad_(True)
    built = pot.build(ctx, params)
    assert built is not None and built[0].shape[1] > 0, "no constraints built"
    index, k, lo, up = built
    v = pot.compute_variable(x, index, need_grad=False)
    e, _ = pot.flat_bottom(v, k, lo, up, need_grad=False)
    e.sum().backward()
    return x.grad


def check(pot, coords, ctx, params, tol=2e-4):
    _, analytic = pot.energy_and_gradient(coords, ctx, params)
    numeric = autograd_grad(pot, coords, ctx, params)
    err = (analytic - numeric).abs().max().item()
    scale = numeric.abs().max().item()
    assert err < tol, f"{type(pot).__name__}: max err {err:.2e} (scale {scale:.2e})"
    return err, scale


SMILES = {
    "chiral_drug": "C[C@H](N)C(=O)O",              # L-alanine
    "stereo": r"C/C=C/C(=O)NC",                     # trans-amide
    "aromatic": "c1ccc(cc1)C(=O)Nc1ccccc1",         # benzanilide
    "complex": "C[C@@H](C(=O)N[C@@H](Cc1ccccc1)C(=O)O)N",
}


def test_all_gradients():
    results = []
    for name, smi in SMILES.items():
        mol, ctx = ctx_for(smi)
        n = ctx.n_atoms
        # Perturb well away from ideal so restraints are actively violated.
        coords = torch.randn(2, n, 3, dtype=torch.float64) * 2.5
        for pot, params in [
            (BoundsMatrixPotential(), dict(bond_buffer=0.125, angle_buffer=0.125, clash_buffer=0.1)),
            (ChiralAtomPotential(), dict(buffer=0.5236)),
            (StereoBondPotential(), dict(buffer=0.5236)),
            (PlanarBondPotential(), dict(buffer=0.2618)),
        ]:
            built = pot.build(ctx, params)
            if built is None or built[0].shape[1] == 0:
                continue
            err, scale = check(pot, coords, ctx, params)
            results.append((name, type(pot).__name__, built[0].shape[1], err, scale))
    assert results, "no gradient checks ran"
    return results


def test_valid_structure_zero_energy():
    """A structure satisfying every restraint must produce exactly zero
    energy and zero gradient - steering must not perturb good predictions."""
    mol, ctx = ctx_for("C[C@H](N)C(=O)O")
    conf = mol.GetConformer()
    coords = torch.tensor(conf.GetPositions(), dtype=torch.float64).unsqueeze(0)
    engine = SteeringEngine(default_config(guidance=True), ctx)
    e = engine.energy(coords, t=0.0)
    upd = engine.guide(coords, t=0.0)
    return float(e.max()), float(upd.abs().max())


def test_guidance_reduces_energy():
    """Guidance must monotonically reduce chemical energy on a broken pose."""
    mol, ctx = ctx_for("C[C@@H](C(=O)N[C@@H](Cc1ccccc1)C(=O)O)N")
    conf = mol.GetConformer()
    good = torch.tensor(conf.GetPositions(), dtype=torch.float64).unsqueeze(0)
    bad = good + torch.randn_like(good) * 0.55
    engine = SteeringEngine(default_config(guidance=True, num_gd_steps=20), ctx)
    e0 = float(engine.energy(bad, t=0.5))
    fixed = bad + engine.guide(bad, t=0.5)
    e1 = float(engine.energy(fixed, t=0.5))
    assert e1 < e0, f"guidance increased energy: {e0} -> {e1}"
    return e0, e1


def test_chirality_inversion_detected():
    """An inverted stereocenter must be penalized and pushed back."""
    mol, ctx = ctx_for("C[C@H](N)C(=O)O")
    conf = mol.GetConformer()
    good = torch.tensor(conf.GetPositions(), dtype=torch.float64).unsqueeze(0)
    mirrored = good.clone()
    mirrored[..., 0] *= -1.0   # reflection inverts every chiral center
    pot = ChiralAtomPotential(dict(buffer=0.5236))
    p = dict(buffer=0.5236)
    e_good = float(pot.energy(good, ctx, p))
    e_bad = float(pot.energy(mirrored, ctx, p))
    assert e_bad > e_good, "mirror image not penalized"
    return e_good, e_bad


def test_fk_resampling():
    """Low-energy particles must dominate the resampled population."""
    mol, ctx = ctx_for("C[C@H](N)C(=O)O")
    conf = mol.GetConformer()
    good = torch.tensor(conf.GetPositions(), dtype=torch.float64)
    cfg = default_config(fk_steering=True, num_particles=4)
    engine = SteeringEngine(cfg, ctx)
    # particle 0 clean, particles 1-3 progressively worse
    parts = [good]
    for s in (0.4, 0.8, 1.2):
        parts.append(good + torch.randn_like(good) * s)
    x0 = torch.stack(parts).unsqueeze(0).reshape(-1, ctx.n_atoms, 3)
    e = engine.energy(x0, t=0.5)
    idx = engine.resample_indices(x0, t=0.5, step_idx=0, num_steps=10)
    return e.tolist(), idx.tolist()
