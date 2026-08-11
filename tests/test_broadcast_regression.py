"""Regression: the chain-rule broadcast axis in energy_and_gradient.

The bug this guards: `de_dv.unsqueeze(-3)` instead of `.unsqueeze(-2)`.
It is nasty because it does not always raise - when the batch size happens to
equal the arity (2 for distances, 4 for dihedrals) it broadcasts *silently* and
returns wrong gradients. So this test sweeps batch sizes that both do and do
not collide with the arity, plus the unbatched case where the bad axis is
outside torch's valid unsqueeze range and raises IndexError.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from foldsteer.potentials import (
    BoundsMatrixPotential, ChiralAtomPotential, Sp2CenterPotential,
    ConjugatedTorsionPotential,
)
from tests.test_gradients import ctx_for, autograd_grad

# batch sizes: 1 (degenerate), 2 and 4 (collide with arity - the silent case),
# 3, 5, 7 (no collision), mimicking engine.py's B*P particle flattening.
BATCHES = [1, 2, 3, 4, 5, 7]
SMILES = "CC(=O)N[C@@H](Cc1ccccc1)C(=O)O"


@pytest.mark.parametrize("batch", BATCHES)
def test_batched_gradient_matches_autograd(batch):
    _, ctx = ctx_for(SMILES)
    torch.manual_seed(batch)
    coords = torch.randn(batch, ctx.n_atoms, 3, dtype=torch.float64) * 2.0
    for pot, params in [
        (BoundsMatrixPotential(), dict(bond_buffer=0.125, angle_buffer=0.125,
                                       clash_buffer=0.1)),
        (ChiralAtomPotential(), dict(buffer=0.5236)),
        (Sp2CenterPotential(), dict(buffer=0.2618)),
        (ConjugatedTorsionPotential(), dict(buffer=0.3491)),
    ]:
        built = pot.build(ctx, params)
        if built is None or built[0].shape[1] == 0:
            continue
        _, analytic = pot.energy_and_gradient(coords, ctx, params)
        numeric = autograd_grad(pot, coords, ctx, params)
        assert analytic.shape == coords.shape
        err = (analytic - numeric).abs().max().item()
        assert err < 1e-9, f"{type(pot).__name__} batch={batch}: err {err:.2e}"


def test_unbatched_gradient():
    """Unbatched [N, 3] coords: the bad axis raised IndexError here."""
    _, ctx = ctx_for(SMILES)
    torch.manual_seed(0)
    coords = torch.randn(ctx.n_atoms, 3, dtype=torch.float64) * 2.0
    pot, params = BoundsMatrixPotential(), dict(
        bond_buffer=0.125, angle_buffer=0.125, clash_buffer=0.1)
    _, analytic = pot.energy_and_gradient(coords, ctx, params)
    numeric = autograd_grad(pot, coords, ctx, params)
    assert analytic.shape == coords.shape
    assert (analytic - numeric).abs().max().item() < 1e-9


def test_multi_leading_dim():
    """OF3 hands the sampler [B, S, N, 3]; gradients must survive two dims."""
    _, ctx = ctx_for(SMILES)
    torch.manual_seed(1)
    coords = torch.randn(2, 3, ctx.n_atoms, 3, dtype=torch.float64) * 2.0
    pot, params = ChiralAtomPotential(), dict(buffer=0.5236)
    _, analytic = pot.energy_and_gradient(coords, ctx, params)
    numeric = autograd_grad(pot, coords, ctx, params)
    assert analytic.shape == coords.shape
    assert (analytic - numeric).abs().max().item() < 1e-9
