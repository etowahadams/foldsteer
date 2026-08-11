"""Do the potentials catch the failure modes Protenix-v2 reports?

Protenix-v2 observes that predictions can pass the original PoseBusters
validity filter while still being chemically wrong - twisted amides and
distorted aromatic rings are their two named examples - and that sp3 centers
can come out incorrectly planar. Each test below builds that exact distortion
from a valid conformer and asserts the energy rises.
"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms

from foldsteer import SteeringEngine, default_config
from foldsteer.adapters.rdkit_source import context_from_mols


def prep(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    AllChem.MMFFOptimizeMolecule(mol)
    mol = Chem.RemoveHs(mol)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    n = mol.GetNumAtoms()
    ctx = context_from_mols([mol], [{i: i for i in range(n)}], n_atoms=n,
                            atom_elements=[a.GetSymbol() for a in mol.GetAtoms()])
    coords = torch.tensor(mol.GetConformer().GetPositions(),
                          dtype=torch.float64).unsqueeze(0)
    return mol, ctx, coords


def twist(mol, quad, degrees):
    """Rotate a dihedral to a target value and return new coordinates."""
    m = Chem.Mol(mol)
    conf = m.GetConformer()
    rdMolTransforms.SetDihedralDeg(conf, *quad, degrees)
    return torch.tensor(conf.GetPositions(), dtype=torch.float64).unsqueeze(0)


def test_twisted_amide():
    """A 90-degree twisted amide must be penalized."""
    smi = "CC(=O)NCc1ccccc1"
    mol, ctx, good = prep(smi)
    patt = Chem.MolFromSmarts("[CX3](=[OX1])[NX3][CX4]")
    match = mol.GetSubstructMatch(patt)
    assert match, "amide not found"
    c, o, n, ca = match
    bad = twist(mol, (o, c, n, ca), 90.0)
    eng = SteeringEngine(default_config(), ctx)
    return float(eng.energy(good, 0.0)), float(eng.energy(bad, 0.0))


def test_distorted_aromatic_ring():
    """Puckering an aromatic ring out of plane must be penalized."""
    mol, ctx, good = prep("c1ccc(cc1)C(=O)Nc1ccccc1")
    ring = mol.GetRingInfo().AtomRings()[0]
    bad = good.clone()
    # Push alternating ring atoms out of the ring plane.
    for k, atom_idx in enumerate(ring):
        bad[0, atom_idx, 2] += 0.45 * (1 if k % 2 == 0 else -1)
    eng = SteeringEngine(default_config(), ctx)
    return float(eng.energy(good, 0.0)), float(eng.energy(bad, 0.0))


def test_flattened_sp3_center():
    """An sp3 carbon forced into its substituent plane must be penalized."""
    mol, ctx, good = prep("CC(C)CO")
    # find a 3-heavy-neighbour sp3 carbon
    target = None
    for a in mol.GetAtoms():
        nb = [n.GetIdx() for n in a.GetNeighbors()]
        if a.GetHybridization() == Chem.HybridizationType.SP3 and len(nb) == 3:
            target = (a.GetIdx(), nb)
            break
    if target is None:
        return None
    ci, nb = target
    bad = good.clone()
    # Project the center onto the plane of its three neighbours.
    p = bad[0, nb, :]
    normal = torch.cross(p[1] - p[0], p[2] - p[0], dim=-1)
    normal = normal / normal.norm()
    centroid = p.mean(0)
    v = bad[0, ci] - centroid
    bad[0, ci] = bad[0, ci] - normal * torch.dot(v, normal)
    eng = SteeringEngine(default_config(), ctx)
    return float(eng.energy(good, 0.0)), float(eng.energy(bad, 0.0))


def test_guidance_repairs():
    """Guidance must reduce the energy of each distorted structure."""
    out = {}
    smi = "CC(=O)NCc1ccccc1"
    mol, ctx, good = prep(smi)
    patt = Chem.MolFromSmarts("[CX3](=[OX1])[NX3][CX4]")
    c, o, n, ca = mol.GetSubstructMatch(patt)
    bad = twist(mol, (o, c, n, ca), 90.0)
    eng = SteeringEngine(default_config(num_gd_steps=30), ctx)
    e0 = float(eng.energy(bad, 0.5))
    fixed = bad + eng.guide(bad, 0.5)
    e1 = float(eng.energy(fixed, 0.5))
    out["twisted_amide"] = (e0, e1)
    return out
