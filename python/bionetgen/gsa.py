"""Global sensitivity analysis (GSA) for BioNetGen models.

Supports Sobol (first-, total-, and optional second-order indices), Morris
elementary effects screening, eFAST/FAST Fourier amplitude sensitivity testing,
and Derivative-based Global Sensitivity Measures (DGSM).

Integrates with ``SALib`` when installed (``backend="auto"`` or ``"salib"``)
and provides a built-in NumPy/SciPy implementation (``backend="native"`` or
automatic fallback) so GSA works without extra optional dependencies.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import importlib
import math
import operator
from typing import Any, Callable, Mapping, Optional, Sequence, Union
from statistics import NormalDist
import warnings

import numpy as np

from bionetgen.model import BioNetGenModel
from bionetgen.scan import (
    _coerce_model,
    _initialize_scan_worker,
    _scan_runtime_identity,
    _serialize_model_for_worker,
    _simulate_serial,
    _simulation_kwargs,
    _validate_parameter,
    _worker_scan_single,
)

_SUPPORTED_METHODS = {"sobol", "morris", "fast", "efast", "dgsm"}
_SUPPORTED_BACKENDS = {"auto", "salib", "native"}
_SUPPORTED_ON_FAILURE = {"raise", "nan"}
_SUPPORTED_SCALES = {"linear", "log"}
_SUPPORTED_SUMMARIES = {"final", "max", "auc"}


def _canonical_method(method: str) -> str:
    if not isinstance(method, str):
        raise ValueError(f"Unsupported GSA method {method!r}")
    key = method.strip().lower()
    if key not in _SUPPORTED_METHODS:
        raise ValueError(
            f"Unsupported GSA method {method!r}; expected one of "
            "'sobol', 'morris', 'fast', 'efast', 'dgsm'"
        )
    return "fast" if key == "efast" else key


def _resolve_backend(backend: str) -> str:
    if (
        not isinstance(backend, str)
        or backend.strip().lower() not in _SUPPORTED_BACKENDS
    ):
        raise ValueError(
            f"Unsupported GSA backend {backend!r}; expected 'auto', 'salib', or 'native'"
        )
    choice = backend.strip().lower()
    if choice == "native":
        return "native"
    try:
        salib_mod = importlib.import_module("SALib")
        if salib_mod is None:
            raise ImportError("SALib is unavailable")
        return "salib"
    except ImportError as exc:
        if choice == "salib":
            raise ImportError(
                "SALib is required when backend='salib'; install it with "
                "`pip install SALib` or `pip install bionetgen[gsa]`"
            ) from exc
        return "native"


def _validate_bounds_and_scales(
    parameters: Mapping[str, tuple[float, float]],
    scale: Union[str, Mapping[str, str]],
) -> tuple[list[str], dict[str, tuple[float, float]], dict[str, str]]:
    if not isinstance(parameters, Mapping) or len(parameters) == 0:
        raise ValueError("At least one parameter with (low, high) bounds is required")

    param_names: list[str] = []
    bounds: dict[str, tuple[float, float]] = {}
    for name, pair in parameters.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Parameter names must be non-empty strings")
        if not isinstance(pair, (tuple, list, np.ndarray)) or len(pair) != 2:
            raise ValueError(
                f"Bounds for parameter {name!r} must be a (low, high) pair"
            )
        low, high = float(pair[0]), float(pair[1])
        if not (math.isfinite(low) and math.isfinite(high)):
            raise ValueError(f"Bounds for parameter {name!r} must be finite")
        if low >= high:
            raise ValueError(
                f"Lower bound must be strictly less than upper bound for {name!r}: ({low}, {high})"
            )
        param_names.append(name)
        bounds[name] = (low, high)

    if isinstance(scale, str):
        scale_key = scale.strip().lower()
        if scale_key not in _SUPPORTED_SCALES:
            raise ValueError(f"Unsupported scale {scale!r}; expected 'linear' or 'log'")
        scales = dict.fromkeys(param_names, scale_key)
    elif isinstance(scale, Mapping):
        unknown_scale_keys = sorted(set(scale.keys()) - set(param_names))
        if unknown_scale_keys:
            raise ValueError(
                f"Unknown parameter(s) in scale mapping: {unknown_scale_keys}"
            )
        scales = {}
        for name in param_names:
            val = str(scale.get(name, "linear")).strip().lower()
            if val not in _SUPPORTED_SCALES:
                raise ValueError(f"Unsupported scale {val!r} for parameter {name!r}")
            scales[name] = val
    else:
        raise ValueError(
            "scale must be 'linear', 'log', or a mapping of parameter -> scale"
        )

    for name in param_names:
        if scales[name] == "log":
            low, high = bounds[name]
            if low <= 0.0 or high <= 0.0:
                raise ValueError(
                    f"Log-scale bounds for parameter {name!r} must be strictly positive"
                )
            if math.log10(low) >= math.log10(high):
                raise ValueError(
                    f"Log-scale bounds for parameter {name!r} are indistinguishable "
                    f"in float64 precision: ({low}, {high})"
                )

    return param_names, bounds, scales


def _validate_n_samples(n_samples: int, name: str = "n_samples") -> int:
    if isinstance(n_samples, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        n = operator.index(n_samples)
    except TypeError as exc:
        raise TypeError(f"{name} must be a positive integer") from exc
    if n <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return n


def _norm_ppf(p: float) -> float:
    return float(NormalDist().inv_cdf(p))


def _make_sobol_sampler(d: int, rng: np.random.Generator):
    try:
        from scipy.stats import qmc
    except ImportError as exc:
        raise ImportError(
            "SciPy is required for native Sobol quasi-Monte Carlo sampling; "
            "install it with `pip install scipy` or `pip install bionetgen[gsa]`"
        ) from exc
    try:
        return qmc.Sobol(d=d, scramble=True, rng=rng)
    except TypeError:
        return qmc.Sobol(d=d, scramble=True, seed=rng)


def _trapezoid_integral(y: np.ndarray, x: np.ndarray) -> float:
    trapz_fn = getattr(np, "trapezoid", None)
    if trapz_fn is None:
        trapz_fn = np.trapz
    return float(trapz_fn(y, x))


def _validate_method_params(
    method: str,
    *,
    num_levels: int,
    M: int,
    delta: float,
) -> tuple[int, int, float]:
    n_levels = _validate_n_samples(num_levels, name="num_levels")
    m_val = _validate_n_samples(M, name="M")
    delta_val = float(delta)
    if method == "morris" and (n_levels < 2 or n_levels % 2 != 0):
        raise ValueError("num_levels for Morris must be an even integer >= 2")
    if method == "dgsm" and (
        not math.isfinite(delta_val) or delta_val <= 0.0 or delta_val >= 0.5
    ):
        raise ValueError("delta for DGSM must be in (0, 0.5)")
    return n_levels, m_val, delta_val


def _validate_conf_level(conf_level: float) -> float:
    val = float(conf_level)
    if not math.isfinite(val) or val <= 0.0 or val >= 1.0:
        raise ValueError("conf_level must be strictly between 0 and 1")
    return val


def _validate_timepoints(
    timepoints: Optional[Sequence[float]], t_start: float
) -> Optional[np.ndarray]:
    if math.isnan(t_start) or t_start == math.inf:
        raise ValueError("t_start must not be NaN or +inf")
    if timepoints is None:
        return None
    arr = np.asarray(timepoints, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("timepoints must be a non-empty 1D sequence of times")
    if not np.all(np.isfinite(arr)):
        raise ValueError("timepoints must be finite")
    if np.any(arr < t_start):
        raise ValueError("timepoints must be >= t_start")
    if arr.size > 1 and np.any(np.diff(arr) <= 0.0):
        raise ValueError("timepoints must be strictly increasing")
    return arr


def _unit_to_physical(
    U: np.ndarray,
    param_names: list[str],
    bounds: dict[str, tuple[float, float]],
    scales: dict[str, str],
) -> np.ndarray:
    X = np.empty_like(U, dtype=float)
    for j, name in enumerate(param_names):
        low, high = bounds[name]
        if scales[name] == "log":
            log_lo, log_hi = math.log10(low), math.log10(high)
            X[:, j] = np.power(10.0, log_lo + U[:, j] * (log_hi - log_lo))
        else:
            X[:, j] = low + U[:, j] * (high - low)
        np.clip(X[:, j], low, high, out=X[:, j])
    return X


def _sampling_bounds_transformed(
    param_names: list[str],
    bounds: dict[str, tuple[float, float]],
    scales: dict[str, str],
) -> list[list[float]]:
    out = []
    for name in param_names:
        low, high = bounds[name]
        if scales[name] == "log":
            out.append([math.log10(low), math.log10(high)])
        else:
            out.append([low, high])
    return out


def _transformed_to_physical(
    X_trans: np.ndarray,
    param_names: list[str],
    scales: dict[str, str],
    bounds: Optional[dict[str, tuple[float, float]]] = None,
) -> np.ndarray:
    X = np.array(X_trans, dtype=float, copy=True)
    for j, name in enumerate(param_names):
        if scales[name] == "log":
            X[:, j] = np.power(10.0, X[:, j])
        if bounds is not None and name in bounds:
            low, high = bounds[name]
            np.clip(X[:, j], low, high, out=X[:, j])
    return X


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class GlobalSensitivityResult:
    """Structured result from a global sensitivity analysis run."""

    method: str
    backend: str
    parameter_names: list[str]
    bounds: dict[str, tuple[float, float]]
    output_names: list[str]
    timepoints: np.ndarray
    indices: dict[str, np.ndarray]
    samples: np.ndarray
    outputs: np.ndarray
    sampling_design: dict[str, Any]
    failures: list[dict[str, Any]]
    seed: Optional[int]
    conf_level: float = 0.95

    # Convenience index properties
    @property
    def S1(self) -> Optional[np.ndarray]:
        return self.indices.get("S1")

    @property
    def S1_conf(self) -> Optional[np.ndarray]:
        return self.indices.get("S1_conf")

    @property
    def ST(self) -> Optional[np.ndarray]:
        return self.indices.get("ST")

    @property
    def ST_conf(self) -> Optional[np.ndarray]:
        return self.indices.get("ST_conf")

    @property
    def S2(self) -> Optional[np.ndarray]:
        return self.indices.get("S2")

    @property
    def S2_conf(self) -> Optional[np.ndarray]:
        return self.indices.get("S2_conf")

    @property
    def mu(self) -> Optional[np.ndarray]:
        return self.indices.get("mu")

    @property
    def mu_star(self) -> Optional[np.ndarray]:
        return self.indices.get("mu_star")

    @property
    def mu_star_conf(self) -> Optional[np.ndarray]:
        return self.indices.get("mu_star_conf")

    @property
    def sigma(self) -> Optional[np.ndarray]:
        return self.indices.get("sigma")

    @property
    def dgsm(self) -> Optional[np.ndarray]:
        return self.indices.get("dgsm")

    @property
    def dgsm_conf(self) -> Optional[np.ndarray]:
        return self.indices.get("dgsm_conf")

    def _default_metric(self) -> str:
        if self.method in ("sobol", "fast"):
            return "ST"
        if self.method == "morris":
            return "mu_star"
        if self.method == "dgsm":
            return "dgsm"
        return next(iter(self.indices))

    def get(
        self,
        output: str,
        metric: Optional[str] = None,
        timepoint_index: int = -1,
    ) -> dict[str, float]:
        if output not in self.output_names:
            raise KeyError(output)
        metric_name = metric or self._default_metric()
        if metric_name not in self.indices:
            raise KeyError(metric_name)
        arr = self.indices[metric_name]
        if arr.ndim != 3:
            raise ValueError(
                f"Metric {metric_name!r} has {arr.ndim} dimensions and cannot be "
                "indexed as per-parameter scalars; access result.indices[metric] directly"
            )
        o_idx = self.output_names.index(output)
        vals = arr[o_idx, timepoint_index]
        return {
            name: float(vals[p_idx]) for p_idx, name in enumerate(self.parameter_names)
        }

    def rank(
        self,
        output: str,
        metric: Optional[str] = None,
        timepoint_index: int = -1,
    ) -> list[tuple[str, float]]:
        mapping = self.get(output, metric=metric, timepoint_index=timepoint_index)
        return sorted(
            mapping.items(),
            key=lambda item: (
                math.isnan(item[1]),
                -abs(item[1]) if not math.isnan(item[1]) else 0.0,
            ),
        )

    def to_dataframe(
        self,
        output: Optional[str] = None,
        timepoint_index: Optional[int] = None,
    ):
        import pandas as pd

        scalar_keys = [k for k, v in self.indices.items() if v.ndim == 3]
        out_indices = (
            [self.output_names.index(output)]
            if output is not None
            else list(range(len(self.output_names)))
        )
        t_indices = (
            [
                (
                    timepoint_index
                    if timepoint_index >= 0
                    else len(self.timepoints) + timepoint_index
                )
            ]
            if timepoint_index is not None
            else list(range(len(self.timepoints)))
        )
        rows = []
        for o_idx in out_indices:
            for t_idx in t_indices:
                for p_idx, p_name in enumerate(self.parameter_names):
                    row: dict[str, Any] = {
                        "output": self.output_names[o_idx],
                        "time": float(self.timepoints[t_idx]),
                        "parameter": p_name,
                    }
                    for key in scalar_keys:
                        row[key] = float(self.indices[key][o_idx, t_idx, p_idx])
                    rows.append(row)
        return pd.DataFrame(rows)

    def summary(self) -> str:
        scalar_keys = [k for k, v in self.indices.items() if v.ndim == 3]
        lines = [
            f"GlobalSensitivityResult(method={self.method!r}, backend={self.backend!r}, "
            f"n_evaluations={len(self.samples)}, failures={len(self.failures)})"
        ]
        for o_idx, out_name in enumerate(self.output_names):
            for t_idx, t_val in enumerate(self.timepoints):
                lines.append(f"  Output={out_name} (t={t_val:g}):")
                header = (
                    "    "
                    + f"{'parameter':<16}"
                    + "".join(f"{k:>12}" for k in scalar_keys)
                )
                lines.append(header)
                for p_idx, p_name in enumerate(self.parameter_names):
                    vals = "".join(
                        f"{self.indices[k][o_idx, t_idx, p_idx]:>12.4g}"
                        for k in scalar_keys
                    )
                    lines.append(f"    {p_name:<16}{vals}")
        return "\n".join(lines)

    def plot(
        self,
        output: Optional[str] = None,
        metric: Optional[str] = None,
        timepoint_index: int = -1,
        show: bool = True,
        **kwargs,
    ):
        import matplotlib.pyplot as plt

        out_name = output or self.output_names[0]
        metric_name = metric or self._default_metric()
        o_idx = self.output_names.index(out_name)
        vals = self.indices[metric_name][o_idx, timepoint_index]
        conf_key = f"{metric_name}_conf"
        errs = (
            self.indices[conf_key][o_idx, timepoint_index]
            if conf_key in self.indices
            else None
        )

        fig, ax = plt.subplots()
        x_pos = np.arange(len(self.parameter_names))
        ax.bar(x_pos, vals, yerr=errs, capsize=4, **kwargs)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(self.parameter_names, rotation=45, ha="right")
        ax.set_ylabel(metric_name)
        ax.set_title(
            f"{self.method.upper()} {metric_name} — {out_name} (t={self.timepoints[timepoint_index]:g})"
        )
        fig.tight_layout()
        if show:
            plt.show()
        return fig, ax


# ---------------------------------------------------------------------------
# Native Sampling & Analysis Algorithms (NumPy / SciPy)
# ---------------------------------------------------------------------------


def _native_sample_sobol(
    D: int,
    N: int,
    calc_second_order: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    sampler = _make_sobol_sampler(2 * D, rng)
    if N > 0 and (N & (N - 1)) == 0:
        m = int(round(math.log2(N)))
        base = sampler.random_base2(m=m)
    else:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=".*power of 2.*", category=UserWarning
            )
            base = sampler.random(n=N)
    A = base[:, :D]
    B = base[:, D:]

    step = 2 * D + 2 if calc_second_order else D + 2
    U = np.empty((N * step, D), dtype=float)
    for j in range(N):
        offset = j * step
        U[offset] = A[j]
        for i in range(D):
            row = A[j].copy()
            row[i] = B[j, i]
            U[offset + 1 + i] = row
        if calc_second_order:
            for i in range(D):
                row = B[j].copy()
                row[i] = A[j, i]
                U[offset + 1 + D + i] = row
        U[offset + step - 1] = B[j]
    return U


def _center_and_scale(arr: np.ndarray) -> Optional[np.ndarray]:
    """Center and normalize a finite array to [-1, 1] without overflow/underflow."""
    scale = float(np.max(np.abs(arr)))
    if scale == 0.0:
        return None
    unit = arr / scale
    centered = unit - float(np.mean(unit))
    max_abs = float(np.max(np.abs(centered)))
    if max_abs == 0.0:
        return None
    return centered / max_abs


def _native_analyze_sobol_1d(
    Y: np.ndarray,
    D: int,
    N: int,
    calc_second_order: bool,
    num_resamples: int,
    conf_level: float,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    step = 2 * D + 2 if calc_second_order else D + 2
    Y_reshaped = Y.reshape(N, step)
    if np.any(~np.isfinite(Y_reshaped)):
        res: dict[str, np.ndarray] = {
            "S1": np.full(D, np.nan),
            "S1_conf": np.full(D, np.nan),
            "ST": np.full(D, np.nan),
            "ST_conf": np.full(D, np.nan),
        }
        if calc_second_order:
            res["S2"] = np.full((D, D), np.nan)
            res["S2_conf"] = np.full((D, D), np.nan)
        return res

    Y_scaled = _center_and_scale(Y_reshaped)
    if Y_scaled is None:
        res = {
            "S1": np.zeros(D),
            "S1_conf": np.zeros(D),
            "ST": np.zeros(D),
            "ST_conf": np.zeros(D),
        }
        if calc_second_order:
            res["S2"] = np.full((D, D), np.nan)
            res["S2_conf"] = np.full((D, D), np.nan)
        return res

    std_scaled = float(np.std(Y_scaled))
    if std_scaled == 0.0:
        res = {
            "S1": np.zeros(D),
            "S1_conf": np.zeros(D),
            "ST": np.zeros(D),
            "ST_conf": np.zeros(D),
        }
        if calc_second_order:
            res["S2"] = np.full((D, D), np.nan)
            res["S2_conf"] = np.full((D, D), np.nan)
        return res

    Yn = Y_scaled / std_scaled
    A = Yn[:, 0]
    B = Yn[:, step - 1]
    AB = Yn[:, 1 : 1 + D]
    BA = Yn[:, 1 + D : 1 + 2 * D] if calc_second_order else None

    def _s1(a_v, b_v, ab_v):
        var = np.var(np.concatenate([a_v, b_v], axis=0), axis=0)
        num = np.mean(b_v * (ab_v - a_v), axis=0)
        return np.where(var > 0.0, num / np.where(var > 0.0, var, 1.0), 0.0)

    def _st(a_v, b_v, ab_v):
        var = np.var(np.concatenate([a_v, b_v], axis=0), axis=0)
        num = 0.5 * np.mean((a_v - ab_v) ** 2, axis=0)
        return np.where(var > 0.0, num / np.where(var > 0.0, var, 1.0), 0.0)

    def _s2(a_v, b_v, ab_i, ab_j, ba_i):
        var = np.var(np.concatenate([a_v, b_v], axis=0), axis=0)
        safe_var = np.where(var > 0.0, var, 1.0)
        v_ij = np.where(
            var > 0.0, np.mean(ba_i * ab_j - a_v * b_v, axis=0) / safe_var, 0.0
        )
        s1_i = np.where(var > 0.0, np.mean(b_v * (ab_i - a_v), axis=0) / safe_var, 0.0)
        s1_j = np.where(var > 0.0, np.mean(b_v * (ab_j - a_v), axis=0) / safe_var, 0.0)
        return v_ij - s1_i - s1_j

    Z = _norm_ppf(0.5 + conf_level / 2.0)
    do_boot = N > 1 and num_resamples > 1
    if do_boot:
        boot_idx = rng.integers(0, N, size=(N, num_resamples))
        A_b = A[boot_idx]
        B_b = B[boot_idx]

    S1 = np.empty(D, dtype=float)
    S1_conf = np.zeros(D, dtype=float)
    ST = np.empty(D, dtype=float)
    ST_conf = np.zeros(D, dtype=float)
    for i in range(D):
        ab_i = AB[:, i]
        S1[i] = float(_s1(A, B, ab_i))
        ST[i] = float(_st(A, B, ab_i))
        if do_boot:
            ab_i_b = ab_i[boot_idx]
            S1_conf[i] = Z * float(np.std(_s1(A_b, B_b, ab_i_b), ddof=1))
            ST_conf[i] = Z * float(np.std(_st(A_b, B_b, ab_i_b), ddof=1))

    result: dict[str, np.ndarray] = {
        "S1": S1,
        "S1_conf": S1_conf,
        "ST": ST,
        "ST_conf": ST_conf,
    }
    if calc_second_order and BA is not None:
        S2 = np.full((D, D), np.nan, dtype=float)
        S2_conf = np.full((D, D), np.nan, dtype=float)
        for i in range(D):
            for j in range(i + 1, D):
                val = float(_s2(A, B, AB[:, i], AB[:, j], BA[:, i]))
                if do_boot:
                    val_b = _s2(
                        A_b,
                        B_b,
                        AB[:, i][boot_idx],
                        AB[:, j][boot_idx],
                        BA[:, i][boot_idx],
                    )
                    conf = Z * float(np.std(val_b, ddof=1))
                else:
                    conf = 0.0
                S2[i, j] = val
                S2[j, i] = val
                S2_conf[i, j] = conf
                S2_conf[j, i] = conf
        result["S2"] = S2
        result["S2_conf"] = S2_conf
    return result


def _native_sample_morris(
    D: int,
    N: int,
    num_levels: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if num_levels < 2 or num_levels % 2 != 0:
        raise ValueError("num_levels for Morris must be an even integer >= 2")
    delta = num_levels / (2.0 * (num_levels - 1))
    grid_choices = np.linspace(0.0, 1.0 - delta, num_levels // 2)

    U = np.empty((N * (D + 1), D), dtype=float)
    step_orders = np.empty((N, D), dtype=int)
    step_signs = np.empty((N, D), dtype=float)

    for r in range(N):
        base = rng.choice(grid_choices, size=D)
        signs = rng.choice([-1.0, 1.0], size=D)
        x_cur = np.where(signs < 0.0, base + delta, base)
        perm = rng.permutation(D)
        step_orders[r] = perm
        step_signs[r] = signs

        offset = r * (D + 1)
        U[offset] = x_cur
        for step_idx, dim in enumerate(perm):
            x_next = x_cur.copy()
            x_next[dim] = x_cur[dim] + signs[dim] * delta
            U[offset + 1 + step_idx] = x_next
            x_cur = x_next

    np.clip(U, 0.0, 1.0, out=U)
    return U, step_orders, step_signs


def _native_analyze_morris_1d(
    Y: np.ndarray,
    D: int,
    N: int,
    num_levels: int,
    step_orders: np.ndarray,
    step_signs: np.ndarray,
    num_resamples: int,
    conf_level: float,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    delta = num_levels / (2.0 * (num_levels - 1))
    Y_traj = Y.reshape(N, D + 1)
    ee = np.full((N, D), np.nan, dtype=float)
    for r in range(N):
        for step_idx, dim in enumerate(step_orders[r]):
            y_prev = Y_traj[r, step_idx]
            y_next = Y_traj[r, step_idx + 1]
            if np.isfinite(y_prev) and np.isfinite(y_next):
                ee[r, dim] = (y_next - y_prev) / (step_signs[r, dim] * delta)

    mu = np.full(D, np.nan, dtype=float)
    mu_star = np.full(D, np.nan, dtype=float)
    sigma = np.full(D, np.nan, dtype=float)

    Z = _norm_ppf(0.5 + conf_level / 2.0)
    mu_star_conf = np.full(D, np.nan, dtype=float)
    for i in range(D):
        col = ee[:, i]
        valid = col[np.isfinite(col)]
        if valid.size > 0:
            mu[i] = float(np.mean(valid))
            abs_valid = np.abs(valid)
            mu_star[i] = float(np.mean(abs_valid))
            sigma[i] = float(np.std(valid, ddof=1)) if valid.size > 1 else 0.0
            if valid.size > 1 and num_resamples > 1:
                boot_idx = rng.integers(0, valid.size, size=(num_resamples, valid.size))
                boot_means = np.mean(abs_valid[boot_idx], axis=1)
                mu_star_conf[i] = Z * float(np.std(boot_means, ddof=1))
            else:
                mu_star_conf[i] = 0.0

    return {
        "mu": mu,
        "mu_star": mu_star,
        "mu_star_conf": mu_star_conf,
        "sigma": sigma,
    }


def _native_sample_fast(
    D: int,
    N: int,
    M: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int, int]:
    M_eff = M
    if N <= 4 * M_eff * M_eff:
        M_eff = max(1, int(math.floor(math.sqrt(max(1, N - 1) / 4.0))))
    omega_i = max(1, (N - 1) // (2 * M_eff))
    max_comp = max(1, omega_i // (2 * M_eff))

    omega_comp = np.empty(max(0, D - 1), dtype=int)
    if D > 1:
        if max_comp >= (D - 1):
            omega_comp = np.floor(np.linspace(1, max_comp, D - 1)).astype(int)
        else:
            omega_comp = (np.arange(D - 1) % max_comp + 1).astype(int)

    s = (2.0 * math.pi / N) * np.arange(N)
    U = np.empty((N * D, D), dtype=float)
    for i in range(D):
        omegas = np.empty(D, dtype=int)
        omegas[i] = omega_i
        if D > 1:
            other_idx = [j for j in range(D) if j != i]
            omegas[other_idx] = omega_comp
        phis = 2.0 * math.pi * rng.random(D)
        if D > 1:
            # When D - 1 > max_comp forces complementary inputs to share a
            # frequency, stratify their phases uniformly across [0, pi) around
            # a shared random offset so shared-frequency columns never collapse
            # into identical or negated copies (exact orthogonality for pairs).
            freq_groups: dict[int, list[int]] = {}
            for j in range(D):
                if j != i:
                    freq_groups.setdefault(int(omegas[j]), []).append(j)
            for idxs in freq_groups.values():
                if len(idxs) > 1:
                    base_phi = 2.0 * math.pi * float(rng.random())
                    step = math.pi / len(idxs)
                    for k, j in enumerate(idxs):
                        phis[j] = (base_phi + k * step) % (2.0 * math.pi)
        block = np.empty((N, D), dtype=float)
        for j in range(D):
            block[:, j] = 0.5 + (1.0 / math.pi) * np.arcsin(
                np.sin(omegas[j] * s + phis[j])
            )
        U[i * N : (i + 1) * N] = block
    np.clip(U, 0.0, 1.0, out=U)
    return U, omega_i, M_eff


def _fast_compute_orders(
    outputs: np.ndarray, N: int, M_eff: int, omega_i: int
) -> tuple[float, float]:
    y_scaled = _center_and_scale(outputs)
    if y_scaled is None:
        return 0.0, 0.0
    f = np.fft.fft(y_scaled)
    half = math.ceil(N / 2)
    sp_arr = np.power(np.abs(f[1:half]) / N, 2)
    V = float(2.0 * np.sum(sp_arr))
    if V <= 0.0:
        return 0.0, 0.0
    harm_idx = np.arange(1, M_eff + 1) * omega_i - 1
    harm_idx = harm_idx[(harm_idx >= 0) & (harm_idx < len(sp_arr))]
    D1 = float(2.0 * np.sum(sp_arr[harm_idx])) if len(harm_idx) > 0 else 0.0
    comp_end = min(len(sp_arr), math.floor(omega_i / 2.0))
    Dt = float(2.0 * np.sum(sp_arr[:comp_end])) if comp_end > 0 else 0.0
    return D1 / V, 1.0 - Dt / V


def _native_analyze_fast_1d(
    Y: np.ndarray,
    D: int,
    N: int,
    omega_i: int,
    M_eff: int,
    num_resamples: int,
    conf_level: float,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    S1 = np.full(D, np.nan, dtype=float)
    ST = np.full(D, np.nan, dtype=float)
    S1_conf = np.full(D, np.nan, dtype=float)
    ST_conf = np.full(D, np.nan, dtype=float)
    Z = _norm_ppf(0.5 + conf_level / 2.0)

    for i in range(D):
        y_block = Y[i * N : (i + 1) * N]
        if np.any(~np.isfinite(y_block)):
            continue
        s1_val, st_val = _fast_compute_orders(y_block, N, M_eff, omega_i)
        S1[i] = s1_val
        ST[i] = st_val

        # Circular half-window bootstrap matching SALib.analyze.fast.bootstrap
        n_sub = math.ceil(N * 0.5)
        omega_sub = max(1, (n_sub - 1) // (2 * M_eff))
        if num_resamples > 1 and n_sub > 2 * M_eff:
            s1_boot = np.empty(num_resamples, dtype=float)
            st_boot = np.empty(num_resamples, dtype=float)
            for b in range(num_resamples):
                begin_id = int(rng.integers(0, N))
                if begin_id + n_sub <= N:
                    y_rs = y_block[begin_id : begin_id + n_sub]
                else:
                    y_rs = np.concatenate(
                        (y_block[begin_id:], y_block[: begin_id + n_sub - N])
                    )
                s1_boot[b], st_boot[b] = _fast_compute_orders(
                    y_rs, n_sub, M_eff, omega_sub
                )
            S1_conf[i] = Z * float(np.std(s1_boot, ddof=1))
            ST_conf[i] = Z * float(np.std(st_boot, ddof=1))
        else:
            S1_conf[i] = 0.0
            ST_conf[i] = 0.0

    return {
        "S1": S1,
        "S1_conf": S1_conf,
        "ST": ST,
        "ST_conf": ST_conf,
    }


def _native_sample_dgsm(
    D: int,
    N: int,
    delta: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if not math.isfinite(delta) or delta <= 0.0 or delta >= 0.5:
        raise ValueError("delta for DGSM must be in (0, 0.5)")
    if N > 0 and (N & (N - 1)) == 0:
        try:
            sampler = _make_sobol_sampler(D, rng)
            base = sampler.random_base2(m=int(round(math.log2(N))))
        except ImportError:
            base = rng.random((N, D))
    else:
        base = rng.random((N, D))

    U = np.empty((N * (D + 1), D), dtype=float)
    steps = np.empty((N, D), dtype=float)
    for j in range(N):
        offset = j * (D + 1)
        U[offset] = base[j]
        for i in range(D):
            row = base[j].copy()
            step = delta if row[i] + delta <= 1.0 else -delta
            row[i] += step
            steps[j, i] = step
            U[offset + 1 + i] = row
    return U, steps


def _native_analyze_dgsm_1d(
    Y: np.ndarray,
    D: int,
    N: int,
    steps: np.ndarray,
    param_names: list[str],
    bounds: dict[str, tuple[float, float]],
    scales: dict[str, str],
    num_resamples: int,
    conf_level: float,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    Y_mat = Y.reshape(N, D + 1)
    y_base = Y_mat[:, 0]
    y_pert = Y_mat[:, 1:]

    if np.any(~np.isfinite(Y_mat)):
        return {
            "vi": np.full(D, np.nan),
            "vi_std": np.full(D, np.nan),
            "dgsm": np.full(D, np.nan),
            "dgsm_conf": np.full(D, np.nan),
        }

    # Physical spans in sampling space (linear or log10)
    spans = np.empty(D, dtype=float)
    for i, name in enumerate(param_names):
        low, high = bounds[name]
        spans[i] = (
            (math.log10(high) - math.log10(low))
            if scales[name] == "log"
            else (high - low)
        )

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        deriv = (y_pert - y_base[:, None]) / (steps * spans[None, :])
        d2 = deriv**2
        vi = np.mean(d2, axis=0)
        vi_std = np.std(d2, axis=0) if N > 1 else np.zeros(D)

    Y_scaled = _center_and_scale(Y_mat)
    if Y_scaled is None or N <= 1:
        return {
            "vi": vi,
            "vi_std": vi_std,
            "dgsm": np.zeros(D),
            "dgsm_conf": np.zeros(D),
        }

    y_base_s = Y_scaled[:, 0]
    y_pert_s = Y_scaled[:, 1:]
    var_y_s = float(np.var(y_base_s))
    if var_y_s <= 0.0:
        return {
            "vi": vi,
            "vi_std": vi_std,
            "dgsm": np.zeros(D),
            "dgsm_conf": np.zeros(D),
        }

    # Sobol & Kucherenko (2009) Poincare upper bound for Uniform[a, b]: (b - a)^2 / pi^2.
    # In the dimensionless ratio dgsm = vi * (span^2 / pi^2) / var(y_base), both span^2 and
    # the output scale cancel algebraically; evaluating in centered/scaled unit-step space
    # prevents float64 overflow/underflow on extreme output or parameter scales.
    u_d2_s = ((y_pert_s - y_base_s[:, None]) / steps) ** 2
    inv_pi2 = 1.0 / (math.pi**2)
    dgsm = np.mean(u_d2_s, axis=0) * inv_pi2 / var_y_s
    Z = _norm_ppf(0.5 + conf_level / 2.0)
    dgsm_conf = np.zeros(D, dtype=float)
    if N > 1 and num_resamples > 1:
        boot_idx = rng.integers(0, N, size=(num_resamples, N))
        var_boot_s = np.var(y_base_s[boot_idx], axis=1)
        safe_var_boot_s = np.where(var_boot_s > 0.0, var_boot_s, 1.0)
        for i in range(D):
            u_vi_boot = np.mean(u_d2_s[:, i][boot_idx], axis=1)
            ratio = np.where(
                var_boot_s > 0.0, u_vi_boot * inv_pi2 / safe_var_boot_s, 0.0
            )
            dgsm_conf[i] = Z * float(np.std(ratio, ddof=1))

    return {
        "vi": vi,
        "vi_std": vi_std,
        "dgsm": dgsm,
        "dgsm_conf": dgsm_conf,
    }


# ---------------------------------------------------------------------------
# SALib Adapter
# ---------------------------------------------------------------------------


def _salib_sample(
    method: str,
    problem: dict[str, Any],
    n_samples: int,
    *,
    calc_second_order: bool,
    num_levels: int,
    M: int,
    delta: float,
    seed: Optional[int],
) -> np.ndarray:
    if method == "sobol":
        mod = importlib.import_module("SALib.sample.sobol")
        return np.asarray(
            mod.sample(
                problem, n_samples, calc_second_order=calc_second_order, seed=seed
            ),
            dtype=float,
        )
    if method == "morris":
        mod = importlib.import_module("SALib.sample.morris")
        return np.asarray(
            mod.sample(problem, n_samples, num_levels=num_levels, seed=seed),
            dtype=float,
        )
    if method == "fast":
        mod = importlib.import_module("SALib.sample.fast_sampler")
        return np.asarray(
            mod.sample(problem, n_samples, M=M, seed=seed),
            dtype=float,
        )
    if method == "dgsm":
        mod = importlib.import_module("SALib.sample.finite_diff")
        return np.asarray(
            mod.sample(problem, n_samples, delta=delta, seed=seed),
            dtype=float,
        )
    raise ValueError(f"Unsupported method {method!r}")


def _salib_analyze_1d(
    method: str,
    problem: dict[str, Any],
    X_trans: np.ndarray,
    Y: np.ndarray,
    *,
    calc_second_order: bool,
    num_levels: int,
    M: int,
    num_resamples: int,
    conf_level: float,
    seed: Optional[int],
) -> dict[str, np.ndarray]:
    D = problem["num_vars"]
    if np.any(~np.isfinite(Y)):
        if method == "sobol":
            out = {
                "S1": np.full(D, np.nan),
                "S1_conf": np.full(D, np.nan),
                "ST": np.full(D, np.nan),
                "ST_conf": np.full(D, np.nan),
            }
            if calc_second_order:
                out["S2"] = np.full((D, D), np.nan)
                out["S2_conf"] = np.full((D, D), np.nan)
            return out
        if method == "morris":
            return {
                k: np.full(D, np.nan)
                for k in ("mu", "mu_star", "mu_star_conf", "sigma")
            }
        if method == "fast":
            return {k: np.full(D, np.nan) for k in ("S1", "S1_conf", "ST", "ST_conf")}
        if method == "dgsm":
            return {
                k: np.full(D, np.nan) for k in ("vi", "vi_std", "dgsm", "dgsm_conf")
            }

    # SALib computes bootstrap std with ddof=1, which emits RuntimeWarning and NaN
    # when num_resamples <= 1. Pass 2 to SALib and zero out confidence intervals cleanly.
    salib_resamples = num_resamples if num_resamples > 1 else 2

    if method == "sobol":
        mod = importlib.import_module("SALib.analyze.sobol")
        raw = mod.analyze(
            problem,
            Y,
            calc_second_order=calc_second_order,
            conf_level=conf_level,
            num_resamples=salib_resamples,
            seed=seed,
        )
        out = {
            "S1": np.asarray(raw["S1"], dtype=float),
            "S1_conf": (
                np.asarray(raw["S1_conf"], dtype=float)
                if num_resamples > 1
                else np.zeros(D, dtype=float)
            ),
            "ST": np.asarray(raw["ST"], dtype=float),
            "ST_conf": (
                np.asarray(raw["ST_conf"], dtype=float)
                if num_resamples > 1
                else np.zeros(D, dtype=float)
            ),
        }
        if calc_second_order and "S2" in raw:
            s2 = np.asarray(raw["S2"], dtype=float).copy()
            s2_conf = (
                np.asarray(raw["S2_conf"], dtype=float).copy()
                if num_resamples > 1
                else np.zeros((D, D), dtype=float)
            )
            # SALib leaves the lower triangle of S2/S2_conf as NaN; symmetrize to match native.
            for i in range(D):
                if num_resamples <= 1:
                    s2_conf[i, i] = np.nan
                for j in range(i + 1, D):
                    s2[j, i] = s2[i, j]
                    if num_resamples > 1:
                        s2_conf[j, i] = s2_conf[i, j]
            out["S2"] = s2
            out["S2_conf"] = s2_conf
        return out
    if method == "morris":
        mod = importlib.import_module("SALib.analyze.morris")
        raw = mod.analyze(
            problem,
            X_trans,
            Y,
            conf_level=conf_level,
            num_levels=num_levels,
            num_resamples=salib_resamples,
            seed=seed,
        )
        return {
            "mu": np.asarray(raw["mu"], dtype=float),
            "mu_star": np.asarray(raw["mu_star"], dtype=float),
            "mu_star_conf": (
                np.asarray(raw["mu_star_conf"], dtype=float)
                if num_resamples > 1
                else np.zeros(D, dtype=float)
            ),
            "sigma": np.asarray(raw["sigma"], dtype=float),
        }
    if method == "fast":
        mod = importlib.import_module("SALib.analyze.fast")
        raw = mod.analyze(
            problem,
            Y,
            M=M,
            num_resamples=salib_resamples,
            conf_level=conf_level,
            seed=seed,
        )
        return {
            "S1": np.asarray(raw["S1"], dtype=float),
            "S1_conf": (
                np.asarray(raw["S1_conf"], dtype=float)
                if num_resamples > 1
                else np.zeros(D, dtype=float)
            ),
            "ST": np.asarray(raw["ST"], dtype=float),
            "ST_conf": (
                np.asarray(raw["ST_conf"], dtype=float)
                if num_resamples > 1
                else np.zeros(D, dtype=float)
            ),
        }
    if method == "dgsm":
        mod = importlib.import_module("SALib.analyze.dgsm")
        raw = mod.analyze(
            problem,
            X_trans,
            Y,
            num_resamples=salib_resamples,
            conf_level=conf_level,
            seed=seed,
        )
        return {
            "vi": np.asarray(raw["vi"], dtype=float),
            "vi_std": np.asarray(raw["vi_std"], dtype=float),
            "dgsm": np.asarray(raw["dgsm"], dtype=float),
            "dgsm_conf": (
                np.asarray(raw["dgsm_conf"], dtype=float)
                if num_resamples > 1
                else np.zeros(D, dtype=float)
            ),
        }
    raise ValueError(f"Unsupported method {method!r}")


# ---------------------------------------------------------------------------
# Core Engine (Callable + BNGL Model)
# ---------------------------------------------------------------------------


def _run_gsa_analysis(
    *,
    method: str,
    resolved_backend: str,
    param_names: list[str],
    bounds: dict[str, tuple[float, float]],
    scales: dict[str, str],
    output_names: list[str],
    timepoints: np.ndarray,
    n_samples: int,
    calc_second_order: bool,
    num_levels: int,
    M: int,
    delta: float,
    num_resamples: int,
    conf_level: float,
    seed: Optional[int],
    evaluator: Callable[[np.ndarray], tuple[np.ndarray, list[dict[str, Any]]]],
) -> GlobalSensitivityResult:
    D = len(param_names)
    rng = np.random.default_rng(seed)

    design_meta: dict[str, Any] = {
        "method": method,
        "n_samples": n_samples,
        "scale": dict(scales),
        "conf_level": conf_level,
        "num_resamples": num_resamples,
    }

    if resolved_backend == "salib":
        problem = {
            "num_vars": D,
            "names": list(param_names),
            "bounds": _sampling_bounds_transformed(param_names, bounds, scales),
        }
        X_trans = _salib_sample(
            method,
            problem,
            n_samples,
            calc_second_order=calc_second_order,
            num_levels=num_levels,
            M=M,
            delta=delta,
            seed=seed,
        )
        X_phys = _transformed_to_physical(X_trans, param_names, scales, bounds)
        Y, failures = evaluator(X_phys)
        tp_resolved = timepoints[0] if isinstance(timepoints, list) else timepoints
        n_out, n_t = len(output_names), len(tp_resolved)
        design_meta["n_evaluations"] = len(X_phys)
        if method == "sobol":
            design_meta["calc_second_order"] = calc_second_order
        elif method == "morris":
            design_meta["num_levels"] = num_levels
        elif method == "fast":
            design_meta["M"] = M
        elif method == "dgsm":
            design_meta["delta"] = delta

        collected: dict[str, np.ndarray] = {}
        for o_idx in range(n_out):
            for t_idx in range(n_t):
                slice_res = _salib_analyze_1d(
                    method,
                    problem,
                    X_trans,
                    Y[:, o_idx, t_idx],
                    calc_second_order=calc_second_order,
                    num_levels=num_levels,
                    M=M,
                    num_resamples=num_resamples,
                    conf_level=conf_level,
                    seed=seed,
                )
                for key, arr in slice_res.items():
                    if key not in collected:
                        collected[key] = np.empty((n_out, n_t) + arr.shape, dtype=float)
                    collected[key][o_idx, t_idx] = arr

        return GlobalSensitivityResult(
            method=method,
            backend="salib",
            parameter_names=param_names,
            bounds=bounds,
            output_names=list(output_names),
            timepoints=tp_resolved,
            indices=collected,
            samples=X_phys,
            outputs=Y,
            sampling_design=design_meta,
            failures=failures,
            seed=seed,
            conf_level=conf_level,
        )

    # Native NumPy/SciPy backend
    aux: dict[str, Any] = {}
    if method == "sobol":
        U = _native_sample_sobol(D, n_samples, calc_second_order, rng)
        design_meta["calc_second_order"] = calc_second_order
    elif method == "morris":
        U, step_orders, step_signs = _native_sample_morris(
            D, n_samples, num_levels, rng
        )
        aux["step_orders"] = step_orders
        aux["step_signs"] = step_signs
        design_meta["num_levels"] = num_levels
    elif method == "fast":
        U, omega_i, M_eff = _native_sample_fast(D, n_samples, M, rng)
        aux["omega_i"] = omega_i
        aux["M_eff"] = M_eff
        design_meta["M"] = M_eff
    elif method == "dgsm":
        U, steps = _native_sample_dgsm(D, n_samples, delta, rng)
        aux["steps"] = steps
        design_meta["delta"] = delta
    else:  # pragma: no cover
        raise ValueError(f"Unsupported method {method!r}")

    X_phys = _unit_to_physical(U, param_names, bounds, scales)
    design_meta["n_evaluations"] = len(X_phys)
    Y, failures = evaluator(X_phys)

    tp_resolved = timepoints[0] if isinstance(timepoints, list) else timepoints
    n_out, n_t = len(output_names), len(tp_resolved)
    collected = {}
    for o_idx in range(n_out):
        for t_idx in range(n_t):
            y_1d = Y[:, o_idx, t_idx]
            if method == "sobol":
                slice_res = _native_analyze_sobol_1d(
                    y_1d,
                    D,
                    n_samples,
                    calc_second_order,
                    num_resamples,
                    conf_level,
                    rng,
                )
            elif method == "morris":
                slice_res = _native_analyze_morris_1d(
                    y_1d,
                    D,
                    n_samples,
                    num_levels,
                    aux["step_orders"],
                    aux["step_signs"],
                    num_resamples,
                    conf_level,
                    rng,
                )
            elif method == "fast":
                slice_res = _native_analyze_fast_1d(
                    y_1d,
                    D,
                    n_samples,
                    aux["omega_i"],
                    aux["M_eff"],
                    num_resamples,
                    conf_level,
                    rng,
                )
            elif method == "dgsm":
                slice_res = _native_analyze_dgsm_1d(
                    y_1d,
                    D,
                    n_samples,
                    aux["steps"],
                    param_names,
                    bounds,
                    scales,
                    num_resamples,
                    conf_level,
                    rng,
                )
            else:  # pragma: no cover
                raise ValueError(f"Unsupported method {method!r}")
            for key, arr in slice_res.items():
                if key not in collected:
                    collected[key] = np.empty((n_out, n_t) + arr.shape, dtype=float)
                collected[key][o_idx, t_idx] = arr

    return GlobalSensitivityResult(
        method=method,
        backend="native",
        parameter_names=param_names,
        bounds=bounds,
        output_names=list(output_names),
        timepoints=tp_resolved,
        indices=collected,
        samples=X_phys,
        outputs=Y,
        sampling_design=design_meta,
        failures=failures,
        seed=seed,
        conf_level=conf_level,
    )


def global_sensitivity_callable(
    func: Callable[[np.ndarray], np.ndarray],
    parameters: Mapping[str, tuple[float, float]],
    *,
    outputs: Optional[Sequence[str]] = None,
    timepoints: Optional[Sequence[float]] = None,
    method: str = "sobol",
    n_samples: int = 256,
    scale: Union[str, Mapping[str, str]] = "linear",
    calc_second_order: bool = False,
    num_levels: int = 4,
    M: int = 4,
    delta: float = 0.001,
    num_resamples: int = 100,
    conf_level: float = 0.95,
    seed: Optional[int] = 0,
    on_failure: str = "raise",
    backend: str = "auto",
) -> GlobalSensitivityResult:
    """Run global sensitivity analysis on an arbitrary Python callable ``func(X)``.

    ``func`` accepts an ``(n_evals, D)`` array and returns an array of shape
    ``(n_evals,)``, ``(n_evals, n_outputs)``, or ``(n_evals, n_outputs, n_timepoints)``.
    """
    canon_method = _canonical_method(method)
    resolved_backend = _resolve_backend(backend)
    param_names, bounds, scales = _validate_bounds_and_scales(parameters, scale)
    n = _validate_n_samples(n_samples)
    n_resamples = _validate_n_samples(num_resamples, name="num_resamples")
    n_levels, m_val, delta_val = _validate_method_params(
        canon_method, num_levels=num_levels, M=M, delta=delta
    )
    conf = _validate_conf_level(conf_level)
    if on_failure not in _SUPPORTED_ON_FAILURE:
        raise ValueError(
            f"Unsupported on_failure={on_failure!r}; expected 'raise' or 'nan'"
        )

    explicit_outputs = outputs is not None
    out_names = list(outputs) if outputs is not None else ["y"]
    if not out_names:
        raise ValueError("At least one output name is required")
    explicit_tp = (
        _validate_timepoints(timepoints, -math.inf) if timepoints is not None else None
    )
    resolved_tp = (
        explicit_tp if explicit_tp is not None else np.asarray([0.0], dtype=float)
    )

    def _normalize_batch_output(raw: np.ndarray, n_evals: int) -> np.ndarray:
        nonlocal out_names, resolved_tp
        if raw.ndim == 1:
            if raw.shape[0] != n_evals:
                raise ValueError(
                    f"Callable returned {raw.shape[0]} rows, expected {n_evals}"
                )
            Y = raw[:, None, None]
        elif raw.ndim == 2:
            if raw.shape[0] != n_evals:
                raise ValueError(
                    f"Callable returned {raw.shape[0]} rows, expected {n_evals}"
                )
            Y = raw[:, :, None]
        elif raw.ndim == 3:
            if raw.shape[0] != n_evals:
                raise ValueError(
                    f"Callable returned {raw.shape[0]} rows, expected {n_evals}"
                )
            Y = raw
        else:
            raise ValueError(
                f"Expected 1D, 2D, or 3D output from callable, got {raw.ndim}D"
            )

        n_out_actual, n_t_actual = Y.shape[1], Y.shape[2]
        if explicit_outputs:
            if n_out_actual != len(out_names):
                raise ValueError(
                    f"Callable returned {n_out_actual} outputs, but outputs={out_names!r} has length {len(out_names)}"
                )
        elif n_out_actual != len(out_names):
            out_names = [f"y{i}" for i in range(n_out_actual)]

        if explicit_tp is not None:
            if n_t_actual != len(explicit_tp):
                raise ValueError(
                    f"Callable returned {n_t_actual} timepoints, but timepoints has length {len(explicit_tp)}"
                )
            resolved_tp = explicit_tp
        elif n_t_actual != len(resolved_tp):
            resolved_tp = np.arange(n_t_actual, dtype=float)
        return Y

    def _evaluate(X_phys: np.ndarray) -> tuple[np.ndarray, list[dict[str, Any]]]:
        failures: list[dict[str, Any]] = []
        n_evals = len(X_phys)
        try:
            raw = np.asarray(func(X_phys), dtype=float)
            Y = _normalize_batch_output(raw, n_evals)
            return Y, failures
        except Exception:
            if on_failure == "raise":
                raise
            # Fall back to row-by-row evaluation to isolate failing rows
            Y: Optional[np.ndarray] = None
            for idx in range(n_evals):
                try:
                    row_out = np.asarray(func(X_phys[idx : idx + 1]), dtype=float)
                    row_3d = _normalize_batch_output(row_out, 1)
                    if Y is None:
                        Y = np.full(
                            (n_evals, row_3d.shape[1], row_3d.shape[2]),
                            np.nan,
                            dtype=float,
                        )
                    Y[idx] = row_3d[0]
                except Exception as exc:
                    failures.append(
                        {
                            "index": idx,
                            "parameters": {
                                name: float(X_phys[idx, j])
                                for j, name in enumerate(param_names)
                            },
                            "error": str(exc),
                        }
                    )
            if Y is None:
                Y = np.full(
                    (n_evals, len(out_names), len(resolved_tp)), np.nan, dtype=float
                )
            return Y, failures

    out_names_box = list(out_names)
    tp_box = [resolved_tp]

    def _eval_sync(X_phys: np.ndarray):
        Y, failures = _evaluate(X_phys)
        out_names_box[:] = out_names
        tp_box[0] = resolved_tp
        return Y, failures

    return _run_gsa_analysis(
        method=canon_method,
        resolved_backend=resolved_backend,
        param_names=param_names,
        bounds=bounds,
        scales=scales,
        output_names=out_names_box,
        timepoints=tp_box,
        n_samples=n,
        calc_second_order=calc_second_order,
        num_levels=n_levels,
        M=m_val,
        delta=delta_val,
        num_resamples=n_resamples,
        conf_level=conf,
        seed=seed,
        evaluator=_eval_sync,
    )


def _extract_sim_outputs(
    sim_result,
    output_names: list[str],
    timepoints: Optional[np.ndarray],
    summary: Union[str, Callable[[np.ndarray, np.ndarray], float]],
) -> np.ndarray:
    times = np.asarray(sim_result.time, dtype=float)
    if times.size == 0:
        raise RuntimeError("Simulation returned no timepoints")
    if timepoints is not None:
        t_min = float(times[0])
        t_max = float(times[-1])
        req_lo = float(timepoints[0])
        req_hi = float(timepoints[-1])
        tol_lo = 1e-9 * max(1.0, abs(req_lo)) + 1e-12
        tol_hi = 1e-9 * max(1.0, abs(req_hi)) + 1e-12
        if req_lo < t_min - tol_lo or req_hi > t_max + tol_hi:
            raise RuntimeError(
                f"Simulation stopped early at t={t_max:g} (observed span "
                f"[{t_min:g}, {t_max:g}]), before reaching requested GSA "
                f"timepoints [{req_lo:g}, {req_hi:g}]"
            )
        clamped_tp = np.clip(timepoints, t_min, t_max)
        out = np.empty((len(output_names), len(timepoints)), dtype=float)
        for o_idx, name in enumerate(output_names):
            vals = np.asarray(sim_result.observables[name], dtype=float)
            if times.shape == timepoints.shape and np.allclose(
                times, timepoints, rtol=1e-9, atol=1e-12
            ):
                out[o_idx] = vals
            else:
                out[o_idx] = np.interp(
                    clamped_tp, times, vals, left=np.nan, right=np.nan
                )
        return out

    out = np.empty((len(output_names), 1), dtype=float)
    for o_idx, name in enumerate(output_names):
        vals = np.asarray(sim_result.observables[name], dtype=float)
        if callable(summary):
            out[o_idx, 0] = float(summary(times, vals))
        elif summary == "final":
            out[o_idx, 0] = float(vals[-1])
        elif summary == "max":
            out[o_idx, 0] = float(np.max(vals))
        elif summary == "auc":
            out[o_idx, 0] = _trapezoid_integral(vals, times)
        else:  # pragma: no cover
            raise ValueError(f"Unsupported summary {summary!r}")
    return out


def _worker_gsa_single(payload):
    model_spec, updates, sim_kwargs, output_names, timepoints, summary = payload
    try:
        sim_result = _worker_scan_single((model_spec, updates, sim_kwargs))
        vals = _extract_sim_outputs(sim_result, output_names, timepoints, summary)
        return True, vals, None
    except Exception as exc:
        return False, None, str(exc)


def global_sensitivity(
    model_or_path: Union[BioNetGenModel, str, Any],
    parameters: Mapping[str, tuple[float, float]],
    outputs: Optional[Sequence[str]] = None,
    *,
    observables: Optional[Sequence[str]] = None,
    method: str = "sobol",
    timepoints: Optional[Sequence[float]] = None,
    n_samples: int = 256,
    scale: Union[str, Mapping[str, str]] = "linear",
    calc_second_order: bool = False,
    num_levels: int = 4,
    M: int = 4,
    delta: float = 0.001,
    num_resamples: int = 100,
    conf_level: float = 0.95,
    seed: Optional[int] = 0,
    summary: Union[str, Callable[[np.ndarray, np.ndarray], float]] = "final",
    on_failure: str = "raise",
    backend: str = "auto",
    parallel: int = 0,
    sim_method: str = "ode",
    t_end: Optional[float] = None,
    n_steps: int = 100,
    t_start: float = 0.0,
    rtol: float = 1e-8,
    atol: float = 1e-12,
    sim_seed: int = 0,
    pla_config: str = "",
    psa_poplevel: float = 100.0,
    verbose: bool = False,
    max_step: float = 0.0,
    steady_state: bool = False,
    steady_state_tol: Optional[float] = None,
    stop_if: str = "",
    max_sim_steps: int = 0,
    output_step_interval: int = 0,
    sparse: bool = False,
    check_product_scale: float = 0.0,
    sim_backend: Optional[str] = None,
) -> GlobalSensitivityResult:
    """Perform global sensitivity analysis on a BioNetGen model."""
    model = _coerce_model(model_or_path)
    canon_method = _canonical_method(method)
    resolved_backend = _resolve_backend(backend)
    param_names, bounds, scales = _validate_bounds_and_scales(parameters, scale)
    for name in param_names:
        _validate_parameter(model, name)

    n = _validate_n_samples(n_samples)
    n_resamples = _validate_n_samples(num_resamples, name="num_resamples")
    n_levels, m_val, delta_val = _validate_method_params(
        canon_method, num_levels=num_levels, M=M, delta=delta
    )
    conf = _validate_conf_level(conf_level)
    if on_failure not in _SUPPORTED_ON_FAILURE:
        raise ValueError(
            f"Unsupported on_failure={on_failure!r}; expected 'raise' or 'nan'"
        )

    if not callable(summary) and summary not in _SUPPORTED_SUMMARIES:
        raise ValueError(
            f"Unsupported summary {summary!r}; expected 'final', 'max', 'auc', or a callable"
        )

    selected_outputs = outputs if outputs is not None else observables
    model_obs_names = [obs.name for obs in model.observables]
    if selected_outputs is None:
        output_names = list(model_obs_names)
    else:
        output_names = list(selected_outputs)
    if not output_names:
        raise ValueError("At least one output observable is required")
    for obs_name in output_names:
        if obs_name not in model_obs_names:
            raise ValueError(f"Unknown observable/output {obs_name!r}")

    if not math.isfinite(float(t_start)):
        raise ValueError("t_start must be finite")
    if t_end is not None:
        if not math.isfinite(float(t_end)):
            raise ValueError("t_end must be finite")
        if float(t_end) < float(t_start):
            raise ValueError("t_end must be >= t_start")
    tp_arr = _validate_timepoints(timepoints, t_start)
    if tp_arr is not None:
        effective_t_end = (
            float(tp_arr[-1]) if t_end is None else max(float(t_end), float(tp_arr[-1]))
        )
        sample_times_list = [float(t) for t in tp_arr]
        if sample_times_list[0] > t_start:
            sample_times_list = [float(t_start)] + sample_times_list
        effective_n_steps = 0
        result_timepoints = tp_arr
    else:
        effective_t_end = 100.0 if t_end is None else float(t_end)
        sample_times_list = None
        effective_n_steps = n_steps
        result_timepoints = np.asarray([effective_t_end], dtype=float)

    sim_kwargs = _simulation_kwargs(
        method=sim_method,
        t_end=effective_t_end,
        n_steps=effective_n_steps,
        t_start=t_start,
        rtol=rtol,
        atol=atol,
        seed=sim_seed,
        pla_config=pla_config,
        psa_poplevel=psa_poplevel,
        verbose=verbose,
        max_step=max_step,
        steady_state=steady_state,
        steady_state_tol=steady_state_tol,
        stop_if=stop_if,
        sample_times=sample_times_list,
        max_sim_steps=max_sim_steps,
        output_step_interval=output_step_interval,
        sparse=sparse,
        check_product_scale=check_product_scale,
        backend=sim_backend,
    )

    def _evaluate(X_phys: np.ndarray) -> tuple[np.ndarray, list[dict[str, Any]]]:
        n_evals = len(X_phys)
        n_out = len(output_names)
        n_t = len(result_timepoints)
        Y = np.full((n_evals, n_out, n_t), np.nan, dtype=float)
        failures: list[dict[str, Any]] = []

        if parallel and parallel > 1:
            model_spec = _serialize_model_for_worker(model)
            payloads = [
                (
                    model_spec,
                    {name: float(X_phys[idx, j]) for j, name in enumerate(param_names)},
                    sim_kwargs,
                    output_names,
                    tp_arr,
                    summary,
                )
                for idx in range(n_evals)
            ]
            with ProcessPoolExecutor(
                max_workers=parallel,
                initializer=_initialize_scan_worker,
                initargs=(_scan_runtime_identity(),),
            ) as executor:
                results = list(executor.map(_worker_gsa_single, payloads))
            for idx, (ok, vals, err) in enumerate(results):
                if ok:
                    Y[idx] = vals
                else:
                    if on_failure == "raise":
                        raise RuntimeError(f"GSA simulation {idx} failed: {err}")
                    failures.append(
                        {
                            "index": idx,
                            "parameters": {
                                name: float(X_phys[idx, j])
                                for j, name in enumerate(param_names)
                            },
                            "error": err,
                        }
                    )
            return Y, failures

        for idx in range(n_evals):
            updates = {
                name: float(X_phys[idx, j]) for j, name in enumerate(param_names)
            }
            try:
                sim_res = _simulate_serial(model, updates, sim_kwargs)
                Y[idx] = _extract_sim_outputs(sim_res, output_names, tp_arr, summary)
            except Exception as exc:
                if on_failure == "raise":
                    raise
                failures.append(
                    {
                        "index": idx,
                        "parameters": updates,
                        "error": str(exc),
                    }
                )
        return Y, failures

    return _run_gsa_analysis(
        method=canon_method,
        resolved_backend=resolved_backend,
        param_names=param_names,
        bounds=bounds,
        scales=scales,
        output_names=output_names,
        timepoints=result_timepoints,
        n_samples=n,
        calc_second_order=calc_second_order,
        num_levels=n_levels,
        M=m_val,
        delta=delta_val,
        num_resamples=n_resamples,
        conf_level=conf,
        seed=seed,
        evaluator=_evaluate,
    )


__all__ = [
    "GlobalSensitivityResult",
    "global_sensitivity",
    "global_sensitivity_callable",
]
