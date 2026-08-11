"""Integration test against a mock OpenFold3 sampler.

Reproduces OF3's SampleDiffusion._sample_rollout contract exactly - same
signature, same [B, S, N, 3] coordinate layout, same noise schedule handling -
with a denoiser that returns a deliberately distorted ligand. If steering is
wired correctly, the returned structure must be less strained than unsteered.
"""
import sys, os, types
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from foldsteer import SteeringEngine, default_config
from foldsteer.adapters.rdkit_source import context_from_mols


# --- mock OF3 pieces -------------------------------------------------------
def centre_random_augmentation(xl, atom_mask):
    """Stand-in for OF3's augmentation: centre + random rotation."""
    xl = xl - xl.mean(dim=-2, keepdim=True)
    q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=xl.dtype, device=xl.device))
    if torch.det(q) < 0:
        q[:, 0] *= -1
    return xl @ q


class MockSampler:
    gamma_0, gamma_min, noise_scale, step_scale = 0.8, 1.0, 1.003, 1.5

    def __init__(self, target, noise_level=0.5):
        self.target = target
        self.noise_level = noise_level
        self.calls = 0

    def diffusion_module(self, batch, xl_noisy, token_mask, atom_mask, t, **kw):
        """A denoiser that recovers the target pose but distorts the ligand."""
        self.calls += 1
        tgt = self.target.to(xl_noisy.device)
        tgt = tgt.expand_as(xl_noisy).clone()
        g = torch.Generator(device="cpu").manual_seed(self.calls)
        jitter = torch.randn(tgt.shape, generator=g, dtype=tgt.dtype)
        return tgt + jitter * self.noise_level


def make_schedule(n=12):
    s = torch.linspace(16.0, 0.02, n + 1, dtype=torch.float64)
    return s


def rollout(sampler, xl, atom_mask, noise_schedule, batch, engine=None,
            num_particles=1):
    """Faithful copy of OF3's _sample_rollout, optionally steered."""
    num_steps = len(noise_schedule) - 1
    for tau, c_tau in enumerate(noise_schedule[1:]):
        xl = centre_random_augmentation(xl=xl, atom_mask=atom_mask)
        gamma = sampler.gamma_0 if c_tau > sampler.gamma_min else 0
        t = noise_schedule[tau] * (gamma + 1)
        var = float(sampler.noise_scale**2 * (t**2 - noise_schedule[tau]**2))
        noise = sampler.noise_scale * torch.sqrt(
            t**2 - noise_schedule[tau]**2) * torch.randn_like(xl)
        xl_noisy = xl + noise
        xl_den = sampler.diffusion_module(batch, xl_noisy, None, atom_mask, t)

        if engine is not None:
            st = 1.0 - tau / max(1, num_steps)
            flat = xl_den.reshape(-1, *xl_den.shape[-2:])
            upd = engine.guide(flat, st)
            xl_den = (flat + upd).reshape_as(xl_den)
            scaled = (upd * -1.0 * sampler.step_scale * (c_tau - t) / t
                      ).reshape_as(xl_den)
            if engine.should_resample(tau, num_steps, var):
                idx = engine.resample_indices(
                    xl_den.reshape(-1, *xl_den.shape[-2:]), st, tau, num_steps,
                    noise=noise.reshape(-1, *noise.shape[-2:]),
                    scaled_guidance_update=scaled.reshape(-1, *scaled.shape[-2:]),
                    noise_var=var)
                def pick(tsr):
                    b = tsr.shape[0]
                    f = tsr.reshape(-1, *tsr.shape[-2:])[idx]
                    return f.reshape(b, -1, *tsr.shape[-2:])
                xl, xl_noisy, xl_den = pick(xl), pick(xl_noisy), pick(xl_den)

        delta = (xl_noisy - xl_den) / t
        xl = xl_noisy + sampler.step_scale * (c_tau - t) * delta
    return xl


def build_case(smiles="C[C@@H](C(=O)N[C@@H](Cc1ccccc1)C(=O)O)N"):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    AllChem.MMFFOptimizeMolecule(mol)
    mol = Chem.RemoveHs(mol)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    n = mol.GetNumAtoms()
    ctx = context_from_mols([mol], [{i: i for i in range(n)}], n_atoms=n,
                            atom_elements=[a.GetSymbol() for a in mol.GetAtoms()])
    target = torch.tensor(mol.GetConformer().GetPositions(),
                          dtype=torch.float64).reshape(1, 1, n, 3)
    return mol, ctx, target


def run(seed=0, particles=3, steered=True):
    torch.manual_seed(seed)
    mol, ctx, target = build_case()
    n = ctx.n_atoms
    sampler = MockSampler(target)
    atom_mask = torch.ones(1, n, dtype=torch.float64)
    batch = {"atom_mask": atom_mask, "token_mask": None}
    sched = make_schedule()

    s = particles if steered else 1
    xl = sched[0] * torch.randn(1, s, n, 3, dtype=torch.float64)

    engine = None
    if steered:
        cfg = default_config(num_particles=particles, fk_steering=True,
                             guidance=True, num_gd_steps=15)
        engine = SteeringEngine(cfg, ctx)
    out = rollout(sampler, xl, atom_mask, sched, batch, engine, particles)

    scorer = SteeringEngine(default_config(), ctx)
    e = scorer.energy(out.reshape(-1, n, 3), t=0.0)
    return float(e.min()), out.shape
