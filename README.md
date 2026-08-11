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

```python
from foldsteer import default_config
from foldsteer.adapters.openfold3 import patch_sample_diffusion

unpatch = patch_sample_diffusion(model, default_config(num_particles=3))
# ... run inference as normal ...
unpatch()
```

Guidance alone (cheaper, most of the benefit):

```python
patch_sample_diffusion(model, default_config(fk_steering=False))
```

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
pytest tests/ -q      # 17 tests, no GPU or model weights required
```

Every analytic gradient is checked against autograd (max error ~1e-15). See
`DESIGN.md` for the full analysis, the OpenFold3 integration points, and
validation results.

## Status

Prototype. The engine, potentials, and RDKit extraction are tested. The
OpenFold3 `AtomArray` reconstruction path is written against the OF3 API but
has only been exercised on synthetic arrays — run it against real inference
output before relying on it.
