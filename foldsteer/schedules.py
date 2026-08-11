"""Time-varying scalar schedules.

A schedule maps normalized diffusion time ``t`` in [0, 1] to a float, where
``t = 1`` is the noisiest step and ``t = 0`` the final (cleanest) step.

Both Boltz-1x and Protenix-v2 use the same convention, so schedule literals can
be ported between the two without rescaling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Union


class Schedule:
    """Base class: callable mapping t -> float."""

    def __call__(self, t: float) -> float:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass(frozen=True)
class Constant(Schedule):
    value: float

    def __call__(self, t: float) -> float:
        return float(self.value)


@dataclass(frozen=True)
class ExponentialInterpolation(Schedule):
    """Exponential interpolation from ``start`` (t=0) to ``end`` (t=1).

    ``alpha == 0`` degenerates to linear interpolation. Negative ``alpha``
    front-loads the change near t=0. This matches the Boltz-1x
    ``ExponentialInterpolation`` used for the symmetric-chain buffer.
    """

    start: float
    end: float
    alpha: float = 0.0

    def __call__(self, t: float) -> float:
        if self.alpha == 0.0:
            return float(self.start + (self.end - self.start) * t)
        num = math.exp(self.alpha * t) - 1.0
        den = math.exp(self.alpha) - 1.0
        return float(self.start + (self.end - self.start) * (num / den))


@dataclass(frozen=True)
class PiecewiseStepFunction(Schedule):
    """Piecewise-constant schedule.

    ``values`` has exactly one more entry than ``thresholds``; the value used is
    the one whose bin contains ``t``. Mirrors the Boltz-1x VDW-overlap weight,
    which switches off entirely late in sampling.
    """

    thresholds: tuple[float, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.values) != len(self.thresholds) + 1:
            raise ValueError(
                f"values must have len(thresholds)+1 entries, got "
                f"{len(self.values)} and {len(self.thresholds)}"
            )

    def __call__(self, t: float) -> float:
        idx = 0
        for thr in self.thresholds:
            if t < thr:
                break
            idx += 1
        return float(self.values[idx])


ScheduleLike = Union[Schedule, float, int, Mapping[str, Any]]


def as_schedule(obj: ScheduleLike) -> Schedule:
    """Coerce a config value into a :class:`Schedule`.

    Accepts a ``Schedule``, a bare number (constant), or a mapping with a
    ``type`` key: ``const``, ``exp``, or ``piecewise``.
    """
    if isinstance(obj, Schedule):
        return obj
    if isinstance(obj, bool):
        raise TypeError("bool is not a valid schedule value")
    if isinstance(obj, (int, float)):
        return Constant(float(obj))
    if isinstance(obj, Mapping):
        cfg = dict(obj)
        try:
            kind = str(cfg.pop("type")).lower()
        except KeyError:
            raise KeyError(
                "schedule mapping requires a 'type' key "
                "(one of: const, exp, piecewise)"
            ) from None
        if kind == "const":
            return Constant(float(cfg["value"]))
        if kind in ("exp", "exp_interpolation"):
            return ExponentialInterpolation(
                start=float(cfg["start"]),
                end=float(cfg["end"]),
                alpha=float(cfg.get("alpha", 0.0)),
            )
        if kind == "piecewise":
            return PiecewiseStepFunction(
                thresholds=tuple(float(x) for x in cfg["thresholds"]),
                values=tuple(float(x) for x in cfg["values"]),
            )
        raise ValueError(f"unknown schedule type: {kind!r}")
    raise TypeError(f"cannot interpret {type(obj)!r} as a schedule")
