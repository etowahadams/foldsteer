"""OpenFold3 integration.

Two pieces, matching the two things any host must provide:

1. :func:`context_from_of3_batch` - build a :class:`ChemicalContext` from an
   OpenFold3 inference batch.
2. :func:`patch_sample_diffusion` - wrap ``SampleDiffusion._sample_rollout`` so
   guidance and resampling run inside the existing denoising loop.

Why this works without forking OpenFold3
----------------------------------------
OF3's inference dataset attaches the biotite ``AtomArray`` to the feature dict
under the key ``atom_array`` (``single_datasets/inference.py``), and the
collator passes ``AtomArray`` values through as a plain list rather than trying
to stack them (``dict_multimap`` in ``core/utils/tensor_utils.py`` special-cases
``AtomArray | str``). So the full chemistry - elements, bonds with bond orders,
chain ids - is present in ``batch`` at sampling time. Nothing needs to be
recomputed and no new feature has to be threaded through the pipeline.

The precedent is OF3's own pocket-constraint feature: it adds sampler-only
tensors in ``featurization/pocket_constraints.py`` and consumes them inside
``SampleDiffusion``. Steering is the same shape of change, which is a good sign
that the seam is a real one and not something being forced.

Coordinate-tensor conventions that the adapter must respect:

* ``xl`` is ``[batch, n_rollout_samples, n_atoms, 3]``. The engine expects
  ``[*batch, n_atoms, 3]``, so the leading dims are flattened and restored.
* OF3 applies ``centre_random_augmentation`` at the top of every step, so a
  guidance update computed at one step is expressed in a frame that no longer
  applies at the next. The wrapper therefore recomputes rather than carrying
  the update forward, and rotates the stored update when it needs it for the
  Feynman-Kac likelihood correction.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import torch

from ..context import ChemicalContext
from ..engine import SteeringConfig, SteeringEngine, default_config
from .rdkit_source import context_from_mols, vdw_radius

logger = logging.getLogger(__name__)

# Diagnostics for a run. Steering failing quietly -- no ligand found, no
# guidance step taken -- looks exactly like steering working, so a counter is
# the cheapest way to tell the two apart. See ``reset_stats``.
STATS: dict[str, Any] = {
    "targets": 0,        # batches a ChemicalContext was built for
    "ligand_chains": 0,  # ligand chains rebuilt across those batches
    "guided_steps": 0,   # denoising steps guidance ran at
    "contexts": [],      # per-target ChemicalContext.summary() strings
}


def reset_stats() -> None:
    """Zero :data:`STATS`, e.g. between targets or between A/B arms."""
    STATS.update(targets=0, ligand_chains=0, guided_steps=0, contexts=[])


# ``MoleculeType.LIGAND`` from ``openfold3.core.data.resources.residues``.
# Hardcoded rather than imported: this module must not import OpenFold3 at
# module scope (see pyproject.toml), and the enum is part of OF3's on-disk
# feature format, so it is as stable as the feature itself.
_MOLECULE_TYPE_LIGAND = 3


def _ligand_mask(atom_array) -> np.ndarray:
    """Per-atom ligand mask, robust to how ``molecule_type_id`` is stored.

    OF3 writes ``MoleculeType`` integers and the annotation holds int64, so a
    string comparison silently matches nothing and every ligand is dropped.
    Some paths and tests carry strings instead; accept both rather than
    guessing.
    """
    try:
        raw = np.asarray(atom_array.molecule_type_id)
    except AttributeError:
        hetero = getattr(atom_array, "hetero", None)
        return (np.asarray(hetero, dtype=bool) if hetero is not None
                else np.zeros(len(atom_array), dtype=bool))

    if raw.dtype.kind in "iub":
        return raw == _MOLECULE_TYPE_LIGAND
    return np.isin(np.char.upper(raw.astype(str)),
                   ["LIGAND", "SMALLMOLECULE", str(_MOLECULE_TYPE_LIGAND)])


# biotite ``BondType`` -> (RDKit BondType name, is_aromatic). The aromatic
# family carries its Kekule order in the name, so the order survives and
# aromaticity is flagged separately on the bond and its atoms. Collapsing
# AROMATIC_SINGLE and AROMATIC_DOUBLE onto ``AROMATIC`` loses the Kekule
# structure and RDKit then fails to kekulize almost every aromatic ligand.
_BOND_ORDER = {
    0: ("SINGLE", False),   # ANY -- no information
    1: ("SINGLE", False),
    2: ("DOUBLE", False),
    3: ("TRIPLE", False),
    4: ("QUADRUPLE", False),
    5: ("SINGLE", True),    # AROMATIC_SINGLE
    6: ("DOUBLE", True),    # AROMATIC_DOUBLE
    7: ("TRIPLE", True),    # AROMATIC_TRIPLE
    8: ("DATIVE", False),   # COORDINATION
    9: ("AROMATIC", True),  # AROMATIC, order unspecified
}


def _reference_coords(ref_pos) -> Optional[np.ndarray]:
    """OF3's ``ref_pos`` feature as an ``[n_atoms, 3]`` array, or ``None``."""
    if ref_pos is None:
        return None
    if hasattr(ref_pos, "detach"):
        ref_pos = ref_pos.detach().cpu().numpy()
    coords = np.asarray(ref_pos, dtype=float)
    while coords.ndim > 2:
        coords = coords[0]
    return coords if coords.ndim == 2 else None


def _mols_from_atom_array(
    atom_array,
    ref_pos=None,
) -> tuple[list, list[dict[int, int]]]:
    """Recover per-ligand RDKit molecules from an OF3 ``AtomArray``.

    OF3 keeps ligand chemistry in the ``AtomArray``'s ``BondList`` (with bond
    orders) plus per-atom elements. That is enough to rebuild an RDKit ``Mol``
    per ligand chain and run the standard perception, which is what the
    constraint extractors need.

    ``ref_pos`` is OF3's reference-conformer feature -- RDKit's own generated
    conformer per component -- and is where the intended chirality lives.
    ``atom_array.coord`` is *not* usable here: at inference it holds no
    meaningful coordinates, since it is what the model is about to predict.

    Returns ``(mols, idx_maps)`` where each ``idx_map`` sends molecule-local
    atom indices to global indices in the OF3 coordinate tensor.
    """
    from rdkit import Chem
    from rdkit.Chem import rdchem

    # Only ligand atoms get RDKit-derived constraints. Protein and nucleic
    # geometry is already well handled by the network and is better left to
    # the steric term, exactly as Boltz restricts its bounds-matrix potential
    # to non-polymer entities.
    is_ligand = _ligand_mask(atom_array)
    if not is_ligand.any():
        return [], []

    bonds = atom_array.bonds.as_array() if atom_array.bonds is not None else None
    if bonds is None or len(bonds) == 0:
        logger.warning("foldsteer: AtomArray carries no bonds; skipping ligands")
        return [], []

    coords = _reference_coords(ref_pos)

    mols, idx_maps = [], []
    chain_ids = np.asarray(atom_array.chain_id)
    for chain in np.unique(chain_ids[is_ligand]):
        sel = np.where((chain_ids == chain) & is_ligand)[0]
        if sel.size < 2:
            continue  # a lone ion has no internal geometry to restrain
        local_of = {int(g): i for i, g in enumerate(sel)}

        rw = Chem.RWMol()
        for g in sel:
            sym = str(atom_array.element[g]).capitalize()
            rw.AddAtom(Chem.Atom(sym))
        for a1, a2, order in bonds[:, :3]:
            if int(a1) not in local_of or int(a2) not in local_of:
                continue
            name, aromatic = _BOND_ORDER.get(int(order), ("SINGLE", False))
            i, j = local_of[int(a1)], local_of[int(a2)]
            rw.AddBond(i, j, getattr(rdchem.BondType, name))
            if aromatic:
                rw.GetBondBetweenAtoms(i, j).SetIsAromatic(True)
                rw.GetAtomWithIdx(i).SetIsAromatic(True)
                rw.GetAtomWithIdx(j).SetIsAromatic(True)

        mol = rw.GetMol()
        try:
            Chem.SanitizeMol(mol)
            # Stereo perception needs 3D coordinates; use the reference
            # conformer when the batch carries one and it is not degenerate.
            if coords is not None and sel.max() < len(coords):
                pos = coords[sel]
                if np.isfinite(pos).all() and np.ptp(pos, axis=0).max() > 1e-6:
                    conf = Chem.Conformer(mol.GetNumAtoms())
                    for local, xyz in enumerate(pos):
                        conf.SetAtomPosition(local,
                                             tuple(float(v) for v in xyz))
                    mol.AddConformer(conf, assignId=True)
                    Chem.AssignStereochemistryFrom3D(mol)
            Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        except Exception as exc:
            logger.warning("foldsteer: could not sanitize ligand %s (%s)",
                           chain, exc)
            continue

        mols.append(mol)
        idx_maps.append({local: int(g) for local, g in enumerate(sel)})
    return mols, idx_maps


def context_from_of3_batch(
    batch: Mapping[str, Any],
    *,
    batch_index: int = 0,
    device: torch.device | str = "cpu",
) -> Optional[ChemicalContext]:
    """Build a :class:`ChemicalContext` from an OpenFold3 inference batch.

    Returns ``None`` when the batch has no ligand chemistry to constrain, which
    the caller should treat as "run unsteered". A ligand-free target is left
    alone deliberately: the only term that would still apply is the O(N^2)
    steric one, and paying it across a whole complex buys no chemical validity
    the network does not already deliver on polymers.
    """
    atom_arrays = batch.get("atom_array")
    if atom_arrays is None:
        logger.warning(
            "foldsteer: batch has no 'atom_array'; steering needs the "
            "inference dataset's pseudo-feature. Disabling."
        )
        return None
    atom_array = (atom_arrays[batch_index]
                  if isinstance(atom_arrays, (list, tuple)) else atom_arrays)

    mols, idx_maps = _mols_from_atom_array(atom_array,
                                           ref_pos=batch.get("ref_pos"))
    if not mols:
        logger.info("foldsteer: no ligand chains with >=2 atoms; nothing to steer")
        return None

    atom_mask = batch["atom_mask"]
    n_atoms = int(atom_mask.shape[-1])

    elements = [str(e) for e in atom_array.element]
    chain_ids = np.asarray(atom_array.chain_id)
    _, chain_idx = np.unique(chain_ids, return_inverse=True)

    # The AtomArray may be shorter than the padded coordinate tensor.
    n_real = min(len(elements), n_atoms)
    padded_elements = elements[:n_real] + ["C"] * (n_atoms - n_real)
    pad_chain = int(chain_idx[:n_real].max()) + 1 if n_real else 0
    padded_chain = np.concatenate([
        chain_idx[:n_real],
        np.full(n_atoms - n_real, pad_chain),
    ]).astype(int)

    pad_mask = np.zeros(n_atoms, dtype=bool)
    pad_mask[:n_real] = True
    # atom_mask is [B, ..., N]; flatten every leading axis rather than
    # assuming 2D, which would leave a stray axis on [B, 1, N].
    mask_row = atom_mask.reshape(-1, n_atoms)[0]
    pad_mask &= mask_row.detach().cpu().numpy().astype(bool)

    ctx = context_from_mols(
        mols, idx_maps, n_atoms=n_atoms,
        atom_chain_id=padded_chain.tolist(),
        atom_elements=padded_elements,
        atom_pad_mask=pad_mask.tolist(),
        device=device,
    )
    STATS["targets"] += 1
    STATS["ligand_chains"] += len(mols)
    STATS["contexts"].append(ctx.summary())
    logger.info("foldsteer: %d ligand chain(s); %s", len(mols), ctx.summary())
    return ctx


def patch_sample_diffusion(
    model: Any,
    config: Optional[SteeringConfig] = None,
) -> Callable[[], None]:
    """Wrap an OpenFold3 model's sampler so steering runs during rollout.

    Returns a callable that restores the original method, so the patch can be
    scoped to one run.

    This monkey-patches rather than subclassing because OF3 constructs
    ``SampleDiffusion`` deep inside the model's ``__init__`` from a config
    dict; replacing the class would mean rebuilding the model. Patching the
    bound method leaves checkpoint loading untouched.

    Feynman-Kac steering needs ``no_rollout_samples`` to be a multiple of
    ``num_particles``: OF3's rollout-sample axis is reused as the particle
    axis, and the surviving particles become the returned samples.
    """
    config = config or default_config()
    sampler = model.sample_diffusion
    original = sampler._sample_rollout

    def steered_rollout(*args, **kwargs):
        batch = kwargs.get("batch")
        xl = kwargs.get("xl")
        if batch is None or xl is None:
            return original(*args, **kwargs)

        ctx = context_from_of3_batch(batch, device=xl.device)
        if ctx is None or not config.active():
            return original(*args, **kwargs)
        engine = SteeringEngine(config, ctx.to(xl.device))

        noise_schedule = kwargs["noise_schedule"]
        atom_mask = kwargs["atom_mask"]
        start_step = kwargs.get("start_step", 0)
        num_steps = len(noise_schedule) - 1

        from openfold3.core.model.structure.augmentation import (
            centre_random_augmentation,
        )

        denoise_kwargs = {
            k: v for k, v in kwargs.items()
            if k not in ("xl", "start_step", "noise_schedule", "atom_mask", "batch")
        }

        for tau, c_tau in enumerate(noise_schedule[1:]):
            if tau < start_step:
                continue
            xl = centre_random_augmentation(xl=xl, atom_mask=atom_mask)

            gamma = sampler.gamma_0 if c_tau > sampler.gamma_min else 0
            t = noise_schedule[tau] * (gamma + 1)
            noise_var = float(
                (sampler.noise_scale**2) * (t**2 - noise_schedule[tau] ** 2)
            )
            noise = (
                sampler.noise_scale
                * torch.sqrt(t**2 - noise_schedule[tau] ** 2)
                * torch.randn_like(xl)
            )
            xl_noisy = xl + noise

            xl_denoised = sampler.diffusion_module(
                batch=batch, xl_noisy=xl_noisy, token_mask=batch["token_mask"],
                atom_mask=atom_mask, t=t.to(xl_noisy.device), **denoise_kwargs,
            )

            steering_t = 1.0 - (tau / max(1, num_steps))

            # --- guidance on the denoised prediction ---
            flat = xl_denoised.reshape(-1, *xl_denoised.shape[-2:])
            update = engine.guide(flat, steering_t)
            xl_denoised = (flat + update).reshape_as(xl_denoised)
            if config.guidance:
                STATS["guided_steps"] += 1

            scaled_update = (
                update * -1.0 * sampler.step_scale * (c_tau - t) / t
            ).reshape_as(xl_denoised)

            # --- Feynman-Kac resampling ---
            if engine.should_resample(tau, num_steps, noise_var):
                idx = engine.resample_indices(
                    xl_denoised.reshape(-1, *xl_denoised.shape[-2:]),
                    steering_t, tau, num_steps,
                    noise=noise.reshape(-1, *noise.shape[-2:]),
                    scaled_guidance_update=scaled_update.reshape(
                        -1, *scaled_update.shape[-2:]
                    ),
                    noise_var=noise_var,
                )

                def pick(tensor: torch.Tensor) -> torch.Tensor:
                    """Select surviving particles, preserving [B, S, N, 3]."""
                    b = tensor.shape[0]
                    flat_t = tensor.reshape(-1, *tensor.shape[-2:])[idx]
                    return flat_t.reshape(b, -1, *tensor.shape[-2:])

                xl, xl_noisy, xl_denoised = (pick(xl), pick(xl_noisy),
                                             pick(xl_denoised))

            delta = (xl_noisy - xl_denoised) / t
            dt = c_tau - t
            xl = xl_noisy + sampler.step_scale * dt * delta

        engine.reset()
        return xl

    sampler._sample_rollout = steered_rollout

    def unpatch() -> None:
        sampler._sample_rollout = original

    return unpatch


def patch_sample_diffusion_class(
    config: Optional[SteeringConfig] = None,
) -> Callable[[], None]:
    """Steer every ``SampleDiffusion`` built from now on. Returns an unpatcher.

    :func:`patch_sample_diffusion` needs the model instance, but under OF3's
    runner Lightning constructs the model itself, so there is no seam to reach
    the sampler beforehand. Wrapping ``SampleDiffusion.__init__`` and handing
    :func:`patch_sample_diffusion` a shim exposing the freshly built sampler
    applies the same patch to the real instance:

    >>> unpatch = patch_sample_diffusion_class(default_config(fk_steering=False))
    >>> ...                       # run the OF3 CLI *in this process*
    >>> unpatch()

    In-process matters: a patched class only affects models constructed after
    the patch, in the same interpreter. Shelling out to ``run_openfold`` builds
    the model somewhere else and steering will not apply.
    """
    import types

    from openfold3.core.model.structure.diffusion_module import SampleDiffusion

    config = config or default_config()
    original_init = SampleDiffusion.__init__
    unpatchers: list[Callable[[], None]] = []

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        shim = types.SimpleNamespace(sample_diffusion=self)
        unpatchers.append(patch_sample_diffusion(shim, config))

    SampleDiffusion.__init__ = patched_init

    logger.info(
        "foldsteer enabled: guidance=%s num_gd_steps=%d fk_steering=%s "
        "num_particles=%d terms=%d",
        config.guidance, config.num_gd_steps, config.fk_steering,
        config.num_particles, len(config.terms),
    )

    def unpatch() -> None:
        SampleDiffusion.__init__ = original_init
        for u in unpatchers:
            u()
        unpatchers.clear()

    return unpatch
