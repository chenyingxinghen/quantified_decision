"""收益路径 §30：独立于优化器的权重 EMA 与 §29 原分数精确回放。"""
from __future__ import annotations

import math
from collections import OrderedDict
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from torch import nn

from scripts.experiments.return_path_joint_protocol import KEY, PATH_UNIT
from scripts.experiments.return_path_labels import HORIZON

_PREDICTIONS = ("score", *(f"pred_r{h}" for h in range(1, HORIZON + 1)))


def _named_parameters(model: nn.Module) -> dict[str, nn.Parameter]:
    if next(model.buffers(), None) is not None:
        raise ValueError("ParamEMA does not accept model buffers")
    # Include every state_dict key even for shared parameters.
    return dict(model.named_parameters(remove_duplicate=False))


def _tensor_spec(p: torch.Tensor) -> tuple:
    return p.shape, p.dtype, p.device, p.layout


class ParamEMA:
    """Track post-step parameters on the original model's device and dtype.

    Construct after moving the model to its training device. Call update only
    after a real optimizer step; the initialization has zero weight.
    """

    def __init__(self, model: nn.Module, half_life: float = 138):
        if not isinstance(model, nn.Module):
            raise TypeError("ParamEMA requires an nn.Module")
        half_life = float(half_life)
        if not math.isfinite(half_life) or half_life <= 0:
            raise ValueError("half_life must be finite and positive")

        params = _named_parameters(model)
        if not params or any(not p.is_floating_point() or p.layout != torch.strided or p.is_meta
                             for p in params.values()):
            raise ValueError("ParamEMA requires nonempty dense floating-point parameters")
        state = model.state_dict(keep_vars=True)
        if state.keys() != params.keys() or any(state[k] is not p for k, p in params.items()):
            raise ValueError("ParamEMA requires a parameter-only state_dict")

        self._model = model
        self._names = tuple(params)
        self._sources = tuple(params.values())
        self._specs = tuple(map(_tensor_spec, self._sources))
        self._metadata = getattr(state, "_metadata", None)
        self._shadow: tuple[torch.Tensor, ...] = ()
        self._beta = 2.0 ** (-1.0 / half_life)
        self._mass = 0.0
        self._updates = 0

    @property
    def updates(self) -> int:
        return self._updates

    @property
    def beta(self) -> float:
        return self._beta

    @torch.inference_mode(False)
    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        if model is not self._model:
            raise ValueError("ParamEMA.update requires the original model")
        current = _named_parameters(model)
        if tuple(current) != self._names or any(
            p is not original or _tensor_spec(p) != spec
            for p, original, spec in zip(current.values(), self._sources, self._specs, strict=True)
        ):
            raise ValueError("ParamEMA model parameter layout changed")

        # Z_t = 1 + beta * Z_(t-1), with Z_0 = 0. The new observation has mass 1/Z_t.
        mass = 1.0 + self._beta * self._mass
        if self._updates == 0:
            self._shadow = tuple(p.detach().clone() for p in self._sources)
        else:
            torch._foreach_lerp_(self._shadow, self._sources, 1.0 / mass)
        self._mass = mass
        self._updates += 1

    @torch.inference_mode(False)
    def state_dict(self) -> OrderedDict[str, torch.Tensor]:
        """Return an independent CPU snapshot for strict loading into another model."""
        if self._updates == 0:
            raise RuntimeError("ParamEMA has no snapshot before the first update")
        state = OrderedDict((k, t.to(device="cpu", copy=True))
                            for k, t in zip(self._names, self._shadow, strict=True))
        if self._metadata is not None:
            state._metadata = deepcopy(self._metadata)
        return state


def _ordered_keys(frame: pd.DataFrame, fields: tuple[str, ...], label: str) -> np.ndarray:
    if not frame.columns.is_unique or not set(fields).issubset(frame.columns):
        raise ValueError(f"raw replay: {label} has missing or duplicate columns")
    keys = frame[KEY]
    if keys.isna().any().any() or keys.isin((np.inf, -np.inf)).any().any():
        raise ValueError(f"raw replay: {label} has missing or non-finite date/code keys")
    if keys.duplicated().any():
        raise ValueError(f"raw replay: {label} has duplicate date/code keys")
    return keys.to_numpy(dtype=object)


def assert_raw_replay(raw_keys: pd.DataFrame, values: np.ndarray, archived_frame: pd.DataFrame,
                      seed: int) -> dict[str, int | float]:
    """Compare predict() output against one SHA-verified §29 score frame.

    Use the full ordered candidate axis without sorting, joining or filtering.
    The path heads in values are still in training units. Raise on any mismatch.
    """
    rows = len(raw_keys)
    if not rows or len(archived_frame) != rows:
        raise ValueError("raw replay: empty or mismatched row count")
    if not np.array_equal(_ordered_keys(raw_keys, tuple(KEY), "raw keys"),
                          _ordered_keys(archived_frame, (*KEY, "seed", *_PREDICTIONS), "archive")):
        raise ValueError("raw replay: date/code keys or row order differ from the archive")
    if (not isinstance(values, np.ndarray) or values.dtype != np.float32
            or values.shape != (rows, len(_PREDICTIONS))):
        raise ValueError("raw replay: values must be a [N,8] FP32 array")
    if not np.isfinite(values).all():
        raise ValueError("raw replay: non-finite values from predict()")

    seeds = archived_frame["seed"]
    if (isinstance(seed, bool) or not isinstance(seed, (int, np.integer))
            or not pd.api.types.is_integer_dtype(seeds.dtype) or not seeds.eq(seed).fillna(False).all()):
        raise ValueError("raw replay: archived seed differs from requested seed or is missing")

    for i, column in enumerate(_PREDICTIONS):
        archived = archived_frame[column].to_numpy()
        if archived.dtype.kind != "f" or not np.can_cast(np.float32, archived.dtype, casting="safe"):
            raise ValueError(f"raw replay: invalid floating-point dtype for archive column {column}")
        if not np.isfinite(archived).all():
            raise ValueError(f"raw replay: non-finite archive values in {column}")
        replayed = values[:, i]
        if i:
            # §29 stores the product in FP32, not a product rounded from FP64.
            replayed = np.multiply(replayed, PATH_UNIT, dtype=archived.dtype)
        mismatch = replayed != archived
        if mismatch.any():
            j = int(mismatch.argmax())
            raise ValueError(f"raw replay: {column} drift at row {j}: {replayed[j]!r} != {archived[j]!r}")

    return {"rows": rows, "seed": int(seed), "max_abs_score_diff": 0.0, "max_abs_path_diff": 0.0}
