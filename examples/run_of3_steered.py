"""Minimal steered OpenFold3 inference run.

    python run_of3_steered.py --steer    -- --query-json query_protein_ligand.json \
        --output-dir /tmp/fs_steer --num-diffusion-samples 1 --num-model-seeds 1

Everything after ``--`` is passed through to ``run_openfold predict`` untouched,
so the steered and unsteered arms take byte-identical OpenFold3 arguments and
nothing but steering can differ between them.

The one thing that is not optional: the OF3 CLI is invoked **in this process**.
``patch_sample_diffusion_class`` patches the ``SampleDiffusion`` class, and
Lightning constructs the model inside the runner -- so the patch applies only to
models built afterwards, in the same interpreter. Shelling out to
``run_openfold`` would silently run unsteered.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys


def _parse_overrides(items, cast, flag):
    """``["Term=value", ...]`` -> ``{"Term": value}``."""
    out = {}
    for item in items:
        name, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"{flag} expects TERM=VALUE, got {item!r}")
        out[name] = cast(value)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    steer = ap.add_mutually_exclusive_group()
    steer.add_argument("--steer", dest="steer", action="store_true",
                       help="apply chemical steering (default)")
    steer.add_argument("--no-steer", dest="steer", action="store_false",
                       help="plain OpenFold3, for the baseline arm")
    ap.set_defaults(steer=True)
    ap.add_argument("--num-gd-steps", type=int, default=20,
                    help="gradient-descent steps per denoising step")
    ap.add_argument("--weight", action="append", default=[], metavar="TERM=W",
                    help="override a term's guidance weight, repeatable "
                         "(e.g. --weight ChiralAtomPotential=0.3)")
    ap.add_argument("--interval", action="append", default=[],
                    metavar="TERM=N",
                    help="override a term's guidance interval, repeatable. "
                         "Widening an expensive term's interval buys inner "
                         "iterations for a cheap one at no net cost.")
    ap.add_argument("--fk", action="store_true",
                    help="also run Feynman-Kac resampling. This reuses OF3's "
                         "rollout-sample axis as the particle axis, so "
                         "--num-diffusion-samples must be a multiple of "
                         "--num-particles and fewer structures come back than "
                         "were sampled.")
    ap.add_argument("--num-particles", type=int, default=3)
    ap.add_argument("--stats-json", default=None,
                    help="write steering diagnostics here")
    ap.add_argument("--stereo-trace", default=None,
                    help="write a per-diffusion-step stereo trace here: the "
                         "fraction of stereocentres on the correct side of the "
                         "barrier before and after guidance, at each noise "
                         "level. Use one target and one seed -- the trace is "
                         "appended across the whole run.")
    args, passthrough = ap.parse_known_args()
    if passthrough and passthrough[0] == "--":
        passthrough = passthrough[1:]

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    # OpenFold3 does this in its console-script wrapper, so driving the CLI
    # in-process has to do it too. OpenBind has no such helper -- its `predict`
    # command calls _configure_torch_backend()/_enable_tf32() itself -- so its
    # absence is expected, not a broken install.
    try:
        from openfold3.entry_points.import_utils import _torch_gpu_setup
    except ImportError:
        pass
    else:
        _torch_gpu_setup()

    unpatch = None
    if args.steer:
        from foldsteer import default_config
        from foldsteer.adapters.openfold3 import patch_sample_diffusion_class

        config = default_config(
            weight_overrides=_parse_overrides(args.weight, float, "--weight"),
            interval_overrides=_parse_overrides(args.interval, int,
                                                "--interval"),
            num_gd_steps=args.num_gd_steps,
            fk_steering=args.fk,
            num_particles=args.num_particles,
        )
        # Print the arm's whole steering config: the ablation only means
        # anything if each run's log says exactly what it ran.
        print("[foldsteer] gd_steps=%d weights=%s"
              % (config.num_gd_steps,
                 {t.name: t.guidance_weight for t in config.terms}),
              flush=True)
        if args.stereo_trace:
            from foldsteer.adapters.openfold3 import TRACE
            TRACE["enabled"] = True
        unpatch = patch_sample_diffusion_class(config)

    from openfold3.run_openfold import cli

    print(f"[foldsteer] steering={'on' if args.steer else 'off'} "
          f"argv={passthrough}", flush=True)
    try:
        cli.main(["predict", *passthrough], standalone_mode=False)
    finally:
        if args.steer:
            # A steered run that never found a ligand looks exactly like a
            # successful one from the outside, so always report the counters.
            from foldsteer.adapters.openfold3 import STATS

            print(f"[foldsteer] targets={STATS['targets']} "
                  f"ligand_chains={STATS['ligand_chains']} "
                  f"guided_steps={STATS['guided_steps']} "
                  f"stereocentres={STATS['stereocentres_restrained']}"
                  f"/{STATS['stereocentres_perceived']} "
                  f"skipped_chains={STATS['skipped_chains']} "
                  f"charge_repaired={STATS['charge_repaired_chains']}",
                  flush=True)
            if STATS["ligand_chains"] == 0:
                print("[foldsteer] WARNING: no ligand chains were steered.",
                      flush=True)
            if STATS["stereocentres_restrained"] < STATS["stereocentres_perceived"]:
                print("[foldsteer] WARNING: %d perceived stereocentre(s) did "
                      "not become constraints."
                      % (STATS["stereocentres_perceived"]
                         - STATS["stereocentres_restrained"]), flush=True)
            if args.stats_json:
                with open(args.stats_json, "w") as fh:
                    json.dump(STATS, fh, indent=2)
            if args.stereo_trace:
                from foldsteer.adapters.openfold3 import TRACE

                with open(args.stereo_trace, "w") as fh:
                    json.dump(TRACE["steps"], fh, indent=2)
                print(f"[foldsteer] stereo trace: {len(TRACE['steps'])} steps "
                      f"-> {args.stereo_trace}", flush=True)
        if unpatch is not None:
            unpatch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
