# foldsteer

Inference-time chemical steering for AF3-style biomolecular structure
prediction. Improves the chemical validity of predicted ligand geometry
(stereochemistry, planarity, bond geometry, steric clash) without retraining
and without modifying the host model's weights.

Implements the two mechanisms used by Boltz-1x and Protenix-v2:

* **physical guidance** — gradient descent on a flat-bottom chemical energy,
  applied to the denoiser's `x0` prediction at each diffusion step;
* **Feynman-Kac steering** — sample a particle population and resample it
  toward low-energy trajectories.

The engine is host-agnostic. It consumes a `ChemicalContext` of atom-indexed
constraint tensors and exposes two pure functions (`guide`, `resample_indices`);
it never sees the denoiser, the noise schedule, or the model. Adding a host
means writing one adapter.

## Install

```bash
pip install -e .                 # engine only, no folding model needed
pip install -e '.[openfold3]'    # with the OpenFold3 adapter
```

## Use with OpenFold3

Under OF3's runner Lightning builds the model itself, so patch the class before
inference and invoke the CLI **in the same process**:

```python
from foldsteer import default_config
from foldsteer.adapters.openfold3 import patch_sample_diffusion_class
from openfold3.run_openfold import cli

unpatch = patch_sample_diffusion_class(default_config(fk_steering=False))
cli.main(["predict", "--query-json", ..., "--output-dir", ...],
         standalone_mode=False)
unpatch()
```

If you already hold the model object, patch that instance instead:

```python
from foldsteer.adapters.openfold3 import patch_sample_diffusion

unpatch = patch_sample_diffusion(model, default_config(num_particles=3))
```

Guidance only is the default above: it is the cheaper half and carries most of
the benefit. Feynman-Kac steering reuses OF3's rollout-sample axis as the
particle axis, so `num_diffusion_samples` must be a multiple of `num_particles`
and fewer structures come back than were sampled.

A complete runnable example — query JSON, both arms, and how to confirm
steering actually fired — is in [`examples/`](examples/README.md).

## Use standalone

```python
from foldsteer import SteeringEngine, default_config
from foldsteer.adapters.rdkit_source import context_from_mols

ctx = context_from_mols([mol], [{i: i for i in range(mol.GetNumAtoms())}],
                        n_atoms=coords.shape[-2])
engine = SteeringEngine(default_config(), ctx)
coords = coords + engine.guide(coords, t=0.5)   # t: 1 = noisy, 0 = clean
```

## Validation

![validation](docs_validation.png)

**(a)** Guidance relaxes a distorted ligand. **(b)** Ablation over 6 seeds
against a mock sampler reproducing OpenFold3's rollout contract. **(c)** The
package detects the failure modes Protenix-v2 reports slipping past standard
PoseBusters validity; valid geometry scores exactly zero.

Every analytic gradient is verified against autograd to ~1e-15. See
[DESIGN.md](DESIGN.md) §7 for the full results and caveats.

## Potentials

`BoundsMatrixPotential`, `VDWOverlapPotential`, `ChiralAtomPotential`,
`StereoBondPotential`, `PlanarBondPotential`, `Sp2CenterPotential`,
`Sp3CenterPotential`, `ConjugatedTorsionPotential`, `ConnectionsPotential`.

All flat-bottom: zero energy and zero gradient on valid geometry, so steering
is inert on structures the model already got right.

## Tests

```bash
pytest tests/ -q      # 31 tests, no GPU or model weights required
```

Every analytic gradient is checked against autograd (max error ~1e-15). See
`DESIGN.md` for the full analysis, the OpenFold3 integration points, and
validation results.

## Status

Prototype. The engine, potentials, and RDKit extraction are tested. The
OpenFold3 `AtomArray` reconstruction path has now been exercised against real
OF3 inference input — which turned up three silent failures in it (integer
`MoleculeType` ids, Kekulé order on aromatic bonds, stereo perceived from
`ref_pos` rather than the not-yet-predicted `coord`), all fixed and pinned by
`tests/test_of3_extraction.py`. Steering quality itself has not been benchmarked
at scale from this repo.
