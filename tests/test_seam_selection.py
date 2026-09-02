"""Which method :func:`patch_sample_diffusion` wraps, and that both fire.

OpenFold3 >= 0.4.5 exposes ``SampleDiffusion._sample_rollout``; OpenBind (and
OF3 <= 0.4.4) still has the denoising loop inlined in ``forward``. The adapter
has to pick the seam that exists, because patching the missing one either
raises ``AttributeError`` or -- worse -- creates an attribute nothing calls, and
the run then looks identical to a steered one from the outside.

The samplers here are real ``nn.Module``s. That matters for the ``forward``
seam: it is only reachable because ``Module._call_impl`` looks up
``self.forward`` (instance ``__dict__`` first) rather than the class method,
and because ``Module.__setattr__`` lets a plain function through.
"""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import torch
from torch import nn

from foldsteer import default_config
from foldsteer.adapters import openfold3 as adapter
from foldsteer.adapters.openfold3 import STATS, patch_sample_diffusion, reset_stats

from test_of3_extraction import benzene_array


@pytest.fixture(autouse=True)
def fake_openfold3(monkeypatch):
    """Stand in for the one OF3 symbol the steered loop imports.

    ``_steered_loop`` does ``from openfold3.core.model.structure.augmentation
    import centre_random_augmentation`` lazily, so the suite still needs no
    folding model installed -- just this module path in ``sys.modules``.
    """
    def centre_random_augmentation(xl, atom_mask):
        return xl - xl.mean(dim=-2, keepdim=True)

    aug = types.ModuleType("openfold3.core.model.structure.augmentation")
    aug.centre_random_augmentation = centre_random_augmentation

    mods = {}
    for name in ("openfold3", "openfold3.core", "openfold3.core.model",
                 "openfold3.core.model.structure"):
        mods[name] = types.ModuleType(name)
    mods["openfold3.core.model.structure.augmentation"] = aug

    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    yield
    reset_stats()


class _Denoiser(nn.Module):
    """Returns the noisy input unchanged, and counts how often it is called."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, batch, xl_noisy, token_mask, atom_mask, t, **kw):
        self.calls += 1
        return xl_noisy


class RolloutSampler(nn.Module):
    """The OpenFold3 >= 0.4.5 shape: loop lifted into ``_sample_rollout``."""

    gamma_0, gamma_min, noise_scale, step_scale = 0.8, 1.0, 1.003, 1.5

    def __init__(self):
        super().__init__()
        self.diffusion_module = _Denoiser()
        self.rollout_calls = 0

    def _sample_rollout(self, *, batch, xl, atom_mask, noise_schedule,
                        start_step=0, **kw):
        self.rollout_calls += 1
        return xl

    def forward(self, *, batch, noise_schedule, no_rollout_samples, **kw):
        atom_mask = batch["atom_mask"]
        xl = noise_schedule[0] * torch.randn(
            (atom_mask.shape[0], no_rollout_samples, atom_mask.shape[-1], 3),
            device=atom_mask.device, dtype=atom_mask.dtype)
        return self._sample_rollout(
            batch=batch, xl=xl, atom_mask=atom_mask,
            noise_schedule=noise_schedule, start_step=0, **kw)


class ForwardSampler(nn.Module):
    """The OpenBind shape: loop still inlined in ``forward``, no rollout method."""

    gamma_0, gamma_min, noise_scale, step_scale = 0.8, 1.0, 1.003, 1.5

    def __init__(self):
        super().__init__()
        self.diffusion_module = _Denoiser()
        self.forward_calls = 0

    def forward(self, *, batch, noise_schedule, no_rollout_samples, **kw):
        self.forward_calls += 1
        atom_mask = batch["atom_mask"]
        return noise_schedule[0] * torch.randn(
            (atom_mask.shape[0], no_rollout_samples, atom_mask.shape[-1], 3),
            device=atom_mask.device, dtype=atom_mask.dtype)


def make_batch(n_protein=4):
    aa = benzene_array(n_protein=n_protein)
    n = len(aa)
    return {
        "atom_array": [aa],
        "atom_mask": torch.ones(1, n, dtype=torch.float64),
        "token_mask": None,
        "ref_pos": None,
    }


def call(sampler, batch, samples=2, steps=4):
    sched = torch.linspace(16.0, 0.02, steps + 1, dtype=torch.float64)
    return sampler(batch=batch, noise_schedule=sched,
                   no_rollout_samples=samples, si_input=None, si_trunk=None,
                   zij_trunk=None, use_conditioning=True)


CONFIG = default_config(num_gd_steps=3, fk_steering=False)


def test_rollout_seam_is_preferred_when_present():
    sampler = RolloutSampler()
    unpatch = patch_sample_diffusion(types.SimpleNamespace(sample_diffusion=sampler),
                                     CONFIG)
    try:
        reset_stats()
        out = call(sampler, make_batch())
    finally:
        unpatch()

    assert sampler.rollout_calls == 0, "the host's own rollout ran; patch missed"
    assert sampler.diffusion_module.calls == 4
    assert STATS["guided_steps"] == 4
    assert out.shape == (1, 2, 10, 3)


def test_forward_seam_is_used_when_rollout_is_absent():
    sampler = ForwardSampler()
    assert not hasattr(sampler, "_sample_rollout")

    unpatch = patch_sample_diffusion(types.SimpleNamespace(sample_diffusion=sampler),
                                     CONFIG)
    try:
        reset_stats()
        out = call(sampler, make_batch())
    finally:
        unpatch()

    assert sampler.forward_calls == 0, "unsteered forward ran; nn.Module.__call__ " \
                                       "did not pick up the instance attribute"
    assert sampler.diffusion_module.calls == 4
    assert STATS["ligand_chains"] == 1
    assert STATS["guided_steps"] == 4
    assert out.shape == (1, 2, 10, 3)


def test_forward_seam_falls_back_when_there_is_nothing_to_steer():
    """A ligand-free batch must reach the host, and draw ``xl`` exactly once."""
    sampler = ForwardSampler()
    unpatch = patch_sample_diffusion(types.SimpleNamespace(sample_diffusion=sampler),
                                     CONFIG)
    batch = make_batch(n_protein=0)
    batch["atom_array"][0].molecule_type_id = np.zeros(6, dtype=int)  # all protein
    try:
        reset_stats()
        out = call(sampler, batch)
    finally:
        unpatch()

    assert sampler.forward_calls == 1
    assert sampler.diffusion_module.calls == 0
    assert STATS["guided_steps"] == 0
    assert out.shape == (1, 2, 6, 3)


def test_unpatch_restores_the_class_method():
    for cls, attr in ((RolloutSampler, "_sample_rollout"),
                      (ForwardSampler, "forward")):
        sampler = cls()
        assert attr not in sampler.__dict__
        unpatch = patch_sample_diffusion(
            types.SimpleNamespace(sample_diffusion=sampler), CONFIG)
        assert attr in sampler.__dict__
        unpatch()
        assert attr not in sampler.__dict__, f"{cls.__name__}.{attr} left shadowed"


def test_rng_draw_matches_the_host_when_steering_is_inert():
    """The forward wrapper must reproduce the host's ``xl`` initialisation.

    With guidance disabled the steered path is arithmetically the host's own
    loop, so seeding both identically has to give the same first draw -- if the
    wrapper drew ``xl`` differently, a steered arm would diverge from its
    baseline for a reason that has nothing to do with steering.
    """
    inert = default_config(num_gd_steps=0, fk_steering=False)
    inert.guidance = False

    torch.manual_seed(0)
    plain = call(ForwardSampler(), make_batch())

    sampler = ForwardSampler()
    unpatch = patch_sample_diffusion(types.SimpleNamespace(sample_diffusion=sampler),
                                     inert)
    try:
        torch.manual_seed(0)
        steered_first_draw = call(sampler, make_batch())
    finally:
        unpatch()

    # config.active() is False with both mechanisms off, so this delegates --
    # the point is that delegation happens *before* any RNG is consumed.
    assert sampler.forward_calls == 1
    torch.testing.assert_close(plain, steered_first_draw)
