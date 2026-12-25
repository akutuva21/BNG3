"""Opt-in JAX backend for batched direct-SSA simulation.

This module provides batched Stochastic Simulation Algorithm (SSA) execution
accelerated by JAX. It consumes the flattened reaction network exported by
`cpp.jax_ssa_flatten`, matching the exact CSR structure and stoichiometry
used by the native and accelerator engines.
"""

from __future__ import annotations

import contextlib
import math
import operator
import os
import sys
import time as _time
from typing import Any, Dict

_USER_EXPLICIT_BACKEND = (
    "JAX_PLATFORMS" in os.environ or "JAX_PLATFORM_NAME" in os.environ
)
# On Darwin (macOS), the experimental jax-metal plugin is incompatible with
# recent StableHLO bytecode (error code 22). Default to CPU unless explicitly overridden.
if sys.platform == "darwin" and not _USER_EXPLICIT_BACKEND:
    os.environ["JAX_PLATFORMS"] = "cpu"

try:
    import jax
    import jax.numpy as jnp
    from jax import lax

    _JAX_AVAILABLE = True
except ImportError:
    _JAX_AVAILABLE = False
    jax = None
    jnp = None
    lax = None

import numpy as np
from bionetgen import _bionetgen_cpp as cpp


def _execution_device():
    """Return CPU device on Darwin when JAX defaulted to Metal without user override."""
    if (
        _JAX_AVAILABLE
        and sys.platform == "darwin"
        and not _USER_EXPLICIT_BACKEND
        and jax.default_backend().lower() == "metal"
    ):
        cpu_devices = jax.devices("cpu")
        if cpu_devices:
            return cpu_devices[0]
    return None


def _execution_device_context():
    dev = _execution_device()
    return jax.default_device(dev) if dev is not None else contextlib.nullcontext()


def _check_jax() -> None:
    if not _JAX_AVAILABLE:
        raise NotImplementedError(
            "JAX SSA simulation is unavailable in BNG3. "
            "The 'jax' and 'jaxlib' packages are required. "
            "Install with: pip install 'bionetgen[jax]'"
        )
    with _execution_device_context():
        _ = jnp.zeros(1) + 1.0


def simulate(
    model: Any,
    network: Any = None,
    batch_size: int = 1000,
    t_end: float = 10.0,
    base_seed: int = 42,
    n_steps: int = 10,
    max_steps: int = 0,
) -> Dict[str, Any]:
    """Run batched Gillespie direct SSA simulation using JAX.

    Args:
        model: A BNG3 Model or BioNetGenModel.
        network: Optional GeneratedNetwork; generated automatically if None.
        batch_size: Number of parallel stochastic trajectories to simulate.
        t_end: Final simulation time (must be positive).
        base_seed: Base integer seed for the random number generator.
        n_steps: Number of uniform output time intervals.
        max_steps: Non-negative integer limit on reaction events per trajectory (0 for unlimited).

    Returns:
        Dict matching the BatchSsaMetrics schema:
        - "batch_size": number of trajectories
        - "total_events": total reaction events fired across all trajectories
        - "time": 1D array of output time points
        - "observable_means": dict of {name: 1D mean trajectory}
        - "observable_stds": dict of {name: 1D std dev trajectory}
        - "final_observables": 2D array [batch_size, num_observables]
        - "observable_names": list of observable names
        - "final_species": 2D array [batch_size, num_species]
        - "event_counts": 1D array of event counts per trajectory
        - "simulation_time_ms": simulation wall time in milliseconds
        - "total_wall_time_ms": total elapsed time in milliseconds
        - "trajectories_per_sec_sim": throughput in trajectories/sec
    """
    _check_jax()
    if model is None:
        raise ValueError("model must not be None")

    t_wall_start = _time.perf_counter()

    if getattr(model, "_algebraic_rules", None):
        raise NotImplementedError("JAX SSA does not support SBML algebraic rules")

    native_model = getattr(model, "_model", model)
    if network is None:
        network = cpp.generate_network(native_model)

    use_x64 = bool(jax.config.jax_enable_x64)
    try:
        flat = cpp.jax_ssa_flatten(native_model, network, float64=use_x64)
    except TypeError:
        flat = cpp.jax_ssa_flatten(native_model, network)

    try:
        final_time = float(t_end)
    except (TypeError, ValueError) as exc:
        raise ValueError("t_end must be finite and positive") from exc
    if not math.isfinite(final_time) or final_time <= 0.0:
        raise ValueError("t_end must be finite and positive")

    if isinstance(batch_size, bool):
        raise TypeError("batch_size must be a positive integer")
    try:
        batch_size = operator.index(batch_size)
    except TypeError as exc:
        raise TypeError("batch_size must be a positive integer") from exc
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    if isinstance(n_steps, bool):
        raise TypeError("n_steps must be a positive integer")
    try:
        n_steps = operator.index(n_steps)
    except TypeError as exc:
        raise TypeError("n_steps must be a positive integer") from exc
    if n_steps <= 0:
        raise ValueError("n_steps must be a positive integer")

    if isinstance(max_steps, bool):
        raise TypeError("max_steps must be a non-negative integer")
    try:
        max_steps = operator.index(max_steps)
    except TypeError as exc:
        raise TypeError("max_steps must be a non-negative integer") from exc
    if max_steps < 0:
        raise ValueError("max_steps must be a non-negative integer")

    if isinstance(base_seed, bool):
        raise TypeError("base_seed must be a non-negative integer")
    try:
        base_seed = operator.index(base_seed)
    except TypeError as exc:
        raise TypeError("base_seed must be a non-negative integer") from exc
    if base_seed < 0 or base_seed >= (1 << 64):
        raise ValueError("base_seed must be in [0, 2**64 - 1]")

    event_dtype = jnp.uint64 if use_x64 else jnp.uint32
    np_event_dtype = np.dtype(event_dtype)
    event_max = int(np.iinfo(np_event_dtype).max)
    if max_steps > event_max:
        raise OverflowError(
            f"JAX SSA max_steps ({max_steps}) exceeds {np_event_dtype.name} counter range "
            f"(max {event_max}); reduce max_steps or enable jax_enable_x64"
        )

    S = flat["num_species"]
    R = flat["num_reactions"]
    G = flat["num_observables"]

    delta_V = np.zeros((R, S), dtype=np.int32)
    react_offsets = flat["react_change_offsets"]
    react_species = flat["react_change_species"]
    prod_offsets = flat["prod_change_offsets"]
    prod_species = flat["prod_change_species"]

    for r in range(R):
        for i in range(react_offsets[r], react_offsets[r + 1]):
            delta_V[r, react_species[i]] -= 1
        for i in range(prod_offsets[r], prod_offsets[r + 1]):
            delta_V[r, prod_species[i]] += 1

    with _execution_device_context():
        float_dtype = jnp.asarray(0.0).dtype
        np_float_dtype = np.dtype(float_dtype)
        float_limits = np.finfo(np_float_dtype)
        raw_rates = np.asarray(flat["rate_constants"], dtype=np.float64)
        if np.any(~np.isfinite(raw_rates)) or np.any(raw_rates < 0.0):
            raise ValueError("JAX SSA requires finite non-negative rate constants")
        if np.any(raw_rates > float_limits.max) or np.any(
            (raw_rates > 0.0) & (raw_rates < float_limits.tiny)
        ):
            raise OverflowError(
                f"JAX SSA rate constant lies outside {np_float_dtype.name} "
                "normal range (subnormals may be flushed to zero by XLA); "
                "rescale time/rate units or enable jax_enable_x64"
            )
        # tau = -log(u) / a0. Keep the waiting-time safety margin in
        # propensity units so the check itself never forms a subnormal.
        max_safe_a0 = 1.0 / (1e4 * float(float_limits.tiny))
        if final_time > float_limits.max or final_time < float_limits.tiny:
            raise OverflowError(
                f"JAX SSA t_end lies outside {np_float_dtype.name} normal range; "
                "rescale time units or enable jax_enable_x64"
            )
        obs_W = np.zeros((S, G), dtype=np.float64)
        obs_offsets = flat["obs_offsets"]
        obs_species = flat["obs_species"]
        obs_weights = flat["obs_weights"]
        for g in range(G):
            for i in range(obs_offsets[g], obs_offsets[g + 1]):
                obs_W[obs_species[i], g] = obs_weights[i]

        reactant_offsets = flat["reactant_offsets"]
        reactant_counts = np.diff(reactant_offsets)
        max_reactants = max(1, int(reactant_counts.max(initial=0)))
        padded_reactants = np.zeros((R, max_reactants), dtype=np.int32)
        padded_offsets = np.zeros((R, max_reactants), dtype=np.float64)
        reactant_mask = np.zeros((R, max_reactants), dtype=bool)

        for r in range(R):
            count = reactant_offsets[r + 1] - reactant_offsets[r]
            if count > 0:
                padded_reactants[r, :count] = flat["reactant_species"][
                    reactant_offsets[r] : reactant_offsets[r + 1]
                ]
                padded_offsets[r, :count] = flat["reactant_stoich_offsets"][
                    reactant_offsets[r] : reactant_offsets[r + 1]
                ]
                reactant_mask[r, :count] = True

        pop_dtype = jnp.int64 if use_x64 else jnp.int32
        pop_max = jnp.asarray(np.iinfo(np.dtype(pop_dtype)).max, dtype=pop_dtype)
        raw_initial = np.asarray(flat["initial_species"])
        if np.any(raw_initial < 0):
            raise ValueError(
                "JAX SSA requires non-negative initial species populations"
            )
        if np.any(raw_initial > int(np.iinfo(np.dtype(pop_dtype)).max)):
            raise OverflowError(
                f"JAX SSA initial species population exceeds {np.dtype(pop_dtype).name} range; "
                "reduce population scale or enable jax_enable_x64"
            )

        j_delta_V = jnp.asarray(delta_V, dtype=pop_dtype)
        j_obs_W = jnp.asarray(obs_W, dtype=float_dtype)
        j_rate_constants = jnp.asarray(flat["rate_constants"], dtype=float_dtype)
        j_padded_reactants = jnp.asarray(padded_reactants)
        j_padded_offsets = jnp.asarray(padded_offsets, dtype=float_dtype)
        j_reactant_mask = jnp.asarray(reactant_mask)
        j_initial_species = jnp.asarray(raw_initial, dtype=pop_dtype)
        j_max_steps = jnp.asarray(np_event_dtype.type(max_steps), dtype=event_dtype)
        time_grid = np.linspace(0.0, final_time, n_steps + 1)
        dt_steps = np.diff(time_grid)
        dt_hi_np = dt_steps.astype(np_float_dtype)
        if np.any(~np.isfinite(dt_hi_np)) or np.any(dt_hi_np < float_limits.tiny):
            raise OverflowError(
                f"JAX SSA output step size dt lies outside {np_float_dtype.name} normal range "
                "(subnormals/underflow may collapse step grid); reduce n_steps, "
                "rescale time units, or enable jax_enable_x64"
            )
        dt_lo_np = (dt_steps - dt_hi_np.astype(np.float64)).astype(np_float_dtype)
        j_dt_hi = jnp.asarray(dt_hi_np, dtype=float_dtype)
        j_dt_lo = jnp.asarray(dt_lo_np, dtype=float_dtype)

        def compute_propensities(y):
            if S == 0:
                return j_rate_constants
            pops = y[j_padded_reactants].astype(float_dtype)
            eff = jnp.maximum(
                jnp.asarray(0.0, dtype=float_dtype), pops - j_padded_offsets
            )
            factors = jnp.where(
                j_reactant_mask, eff, jnp.asarray(1.0, dtype=float_dtype)
            )
            return j_rate_constants * jnp.prod(factors, axis=-1)

        def simulate_one(rng_key):
            zero_f = jnp.asarray(0.0, dtype=float_dtype)
            zero_ev = jnp.asarray(0, dtype=event_dtype)
            one_ev = jnp.asarray(1, dtype=event_dtype)
            init_obs = j_initial_species.astype(float_dtype) @ j_obs_W
            if R == 0:
                # Do not trace an empty reaction selection inside lax.cond.
                return (
                    j_initial_species,
                    zero_ev,
                    jnp.broadcast_to(init_obs, (n_steps + 1, G)),
                    jnp.bool_(False),
                    jnp.bool_(False),
                    jnp.bool_(False),
                    jnp.bool_(False),
                )
            obs_history = (
                jnp.zeros((n_steps + 1, G), dtype=float_dtype).at[0].set(init_obs)
            )
            rxn_indices = jnp.arange(R, dtype=jnp.int32)

            # Track elapsed time within the current output interval.
            # using a compensated (TwoSum) double-float pair (t_hi, t_lo) so small waiting
            # times never stagnate (t + tau == t) at large absolute times in float32.
            init_val = (
                zero_f,
                zero_f,
                j_initial_species,
                rng_key,
                zero_ev,
                obs_history,
                jnp.int32(1),
                jnp.bool_(False),
                jnp.bool_(False),
                jnp.bool_(False),
                jnp.bool_(False),
            )

            def cond_fun(val):
                (
                    t_hi,
                    t_lo,
                    y,
                    key,
                    events,
                    obs,
                    next_idx,
                    prop_overflowed,
                    wait_underflowed,
                    pop_overflowed,
                    pop_underflowed,
                ) = val
                not_done = (
                    (next_idx <= n_steps)
                    & (~prop_overflowed)
                    & (~wait_underflowed)
                    & (~pop_overflowed)
                    & (~pop_underflowed)
                )
                if max_steps > 0:
                    not_done = not_done & (events < j_max_steps)
                return not_done

            def body_fun(val):
                (
                    t_hi,
                    t_lo,
                    y,
                    key,
                    events,
                    obs,
                    next_idx,
                    prop_overflowed,
                    wait_underflowed,
                    pop_overflowed,
                    pop_underflowed,
                ) = val
                props = compute_propensities(y)
                cum = jnp.cumsum(props)
                a0 = cum[-1]
                is_overflow = (~jnp.isfinite(a0)) | (~jnp.all(jnp.isfinite(props)))

                unsafe_wait = (~is_overflow) & (a0 > max_safe_a0)
                invalid_scale = is_overflow | unsafe_wait

                key, k1, k2 = jax.random.split(key, 3)
                u1 = jax.random.uniform(
                    k1,
                    shape=(),
                    dtype=float_dtype,
                    minval=jnp.asarray(1e-12, dtype=float_dtype),
                    maxval=jnp.asarray(1.0, dtype=float_dtype),
                )
                u2 = jax.random.uniform(
                    k2,
                    shape=(),
                    dtype=float_dtype,
                    minval=jnp.asarray(0.0, dtype=float_dtype),
                    maxval=jnp.asarray(1.0, dtype=float_dtype),
                )

                # An absorbing state has no next reaction at any finite time.
                valid_a0 = (a0 > zero_f) & (~invalid_scale)
                safe_a0 = jnp.where(valid_a0, a0, jnp.asarray(1.0, dtype=float_dtype))
                tau = jnp.where(
                    valid_a0,
                    -jnp.log(u1) / safe_a0,
                    jnp.asarray(math.inf, dtype=float_dtype),
                )

                # Compensated (TwoSum) addition of tau to local interval clock (t_hi, t_lo).
                finite_tau = valid_a0 & jnp.isfinite(tau)
                safe_tau = jnp.where(finite_tau, tau, zero_f)
                s = t_hi + safe_tau
                sum_finite = finite_tau & jnp.isfinite(s)
                safe_s = jnp.where(sum_finite, s, zero_f)
                safe_hi = jnp.where(sum_finite, t_hi, zero_f)
                safe_b = jnp.where(sum_finite, safe_tau, zero_f)
                v = safe_s - safe_hi
                e = (safe_hi - (safe_s - v)) + (safe_b - v)
                lo2 = t_lo + e
                ev_hi = safe_s + lo2
                ev_finite = sum_finite & jnp.isfinite(ev_hi)
                safe_ev_hi = jnp.where(ev_finite, ev_hi, zero_f)
                v2 = safe_ev_hi - safe_s
                ev_lo = (safe_s - (safe_ev_hi - v2)) + (lo2 - v2)

                interval_idx = jnp.minimum(next_idx - jnp.int32(1), n_steps - 1)
                dt_hi = j_dt_hi[interval_idx]
                dt_lo = j_dt_lo[interval_idx]
                reach_grid = (
                    (~ev_finite)
                    | (dt_hi < safe_ev_hi)
                    | ((dt_hi == safe_ev_hi) & (dt_lo <= ev_lo))
                )

                def step_invalid_scale():
                    return (
                        t_hi,
                        t_lo,
                        y,
                        key,
                        events,
                        obs,
                        next_idx,
                        is_overflow,
                        unsafe_wait,
                        pop_overflowed,
                        pop_underflowed,
                    )

                def step_grid():
                    curr_obs = y.astype(float_dtype) @ j_obs_W
                    new_obs = obs.at[next_idx].set(curr_obs)
                    return (
                        zero_f,
                        zero_f,
                        y,
                        key,
                        events,
                        new_obs,
                        next_idx + 1,
                        prop_overflowed,
                        wait_underflowed,
                        pop_overflowed,
                        pop_underflowed,
                    )

                def step_event():
                    target = u2 * a0
                    gt_mask = cum > target
                    any_gt = jnp.any(gt_mask)
                    pos_mask = props > zero_f
                    last_pos = jnp.max(jnp.where(pos_mask, rxn_indices, jnp.int32(-1)))
                    r_idx = jnp.where(
                        any_gt,
                        jnp.argmax(gt_mask).astype(jnp.int32),
                        last_pos,
                    )
                    can_fire = (last_pos >= 0) & (~invalid_scale)
                    safe_idx = jnp.maximum(r_idx, jnp.int32(0))
                    delta = j_delta_V[safe_idx]
                    will_overflow = can_fire & jnp.any(
                        (delta > 0) & (y > (pop_max - delta))
                    )
                    will_underflow = can_fire & jnp.any((delta < 0) & (y < -delta))
                    invalid_pop = will_overflow | will_underflow
                    apply_event = can_fire & (~invalid_pop)
                    new_y = jnp.where(apply_event, y + delta, y)
                    new_events = jnp.where(apply_event, events + one_ev, events)
                    new_t_hi = jnp.where(invalid_pop, t_hi, safe_ev_hi)
                    new_t_lo = jnp.where(invalid_pop, t_lo, ev_lo)
                    return (
                        new_t_hi,
                        new_t_lo,
                        new_y,
                        key,
                        new_events,
                        obs,
                        next_idx,
                        prop_overflowed,
                        wait_underflowed,
                        pop_overflowed | will_overflow,
                        pop_underflowed | will_underflow,
                    )

                return lax.cond(
                    invalid_scale,
                    step_invalid_scale,
                    lambda: lax.cond(reach_grid, step_grid, step_event),
                )

            (
                final_t_hi,
                final_t_lo,
                final_y,
                final_key,
                final_events,
                final_obs,
                final_idx,
                final_prop_overflow,
                final_wait_underflow,
                final_pop_overflow,
                final_pop_underflow,
            ) = lax.while_loop(cond_fun, body_fun, init_val)

            def fill_remaining(val):
                idx, obs = val
                curr_obs = final_y.astype(float_dtype) @ j_obs_W
                return (idx + 1, obs.at[idx].set(curr_obs))

            def fill_cond(val):
                idx, obs = val
                return idx <= n_steps

            _, completed_obs = lax.while_loop(
                fill_cond, fill_remaining, (final_idx, final_obs)
            )

            return (
                final_y,
                final_events,
                completed_obs,
                final_prop_overflow,
                final_wait_underflow,
                final_pop_overflow,
                final_pop_underflow,
            )

        seed_lo = np.uint32(base_seed & 0xFFFFFFFF)
        seed_hi = np.uint32((base_seed >> 32) & 0xFFFFFFFF)
        master_key = jax.random.PRNGKey(seed_lo)
        if int(seed_hi) != 0:
            master_key = jax.random.fold_in(master_key, seed_hi)
        keys = jax.random.split(master_key, batch_size)

        t_sim_start = _time.perf_counter()
        exec_dev = _execution_device()
        vmapped_sim = (
            jax.jit(jax.vmap(simulate_one), device=exec_dev)
            if exec_dev is not None
            else jax.jit(jax.vmap(simulate_one))
        )
        (
            final_y_batch,
            events_batch,
            obs_batch,
            prop_overflow_batch,
            wait_underflow_batch,
            pop_overflow_batch,
            pop_underflow_batch,
        ) = vmapped_sim(keys)
        final_y_batch.block_until_ready()
        t_sim_end = _time.perf_counter()

        has_pop_overflow = bool(jnp.any(pop_overflow_batch))
        has_pop_underflow = bool(jnp.any(pop_underflow_batch))
        has_wait_underflow = bool(jnp.any(wait_underflow_batch))
        has_prop_overflow = bool(jnp.any(prop_overflow_batch))

    if has_pop_overflow:
        raise OverflowError(
            "JAX SSA species population overflowed integer precision "
            f"({np.dtype(pop_dtype).name}); reduce population scale or enable jax_enable_x64"
        )
    if has_pop_underflow:
        raise ValueError(
            "JAX SSA reaction produced negative species population; "
            "check reaction stoichiometry and rate-law exhaustion guards"
        )
    if has_prop_overflow:
        raise ValueError(
            "JAX SSA propensity overflowed floating-point precision; "
            "reduce rate scale or enable jax_enable_x64"
        )

    if has_wait_underflow:
        raise OverflowError(
            "JAX SSA waiting-time scale (1/total propensity) approaches "
            f"{np_float_dtype.name} subnormal underflow; rescale time/rate units or "
            "enable jax_enable_x64"
        )

    sim_time_sec = max(1e-6, t_sim_end - t_sim_start)
    wall_time_sec = max(1e-6, _time.perf_counter() - t_wall_start)

    np_final_species = np.asarray(final_y_batch)
    np_event_counts = np.asarray(events_batch)
    np_obs_batch = np.asarray(obs_batch)

    mean_obs = np.mean(np_obs_batch, axis=0, dtype=np.float64)
    std_obs = np.std(np_obs_batch, axis=0, dtype=np.float64)
    final_observables = np_obs_batch[:, -1, :]

    obs_names = flat["observable_names"]
    obs_means_dict = {name: mean_obs[:, g] for g, name in enumerate(obs_names)}
    obs_stds_dict = {name: std_obs[:, g] for g, name in enumerate(obs_names)}

    return {
        "batch_size": batch_size,
        "total_events": sum(int(x) for x in np_event_counts),
        "time": time_grid,
        "observable_means": obs_means_dict,
        "observable_stds": obs_stds_dict,
        "final_observables": final_observables,
        "observable_names": obs_names,
        "final_species": np_final_species,
        "event_counts": np_event_counts,
        "trajectories_per_sec_sim": float(batch_size / sim_time_sec),
        "trajectories_per_sec_total": float(batch_size / wall_time_sec),
        "simulation_time_ms": float(sim_time_sec * 1000.0),
        "total_wall_time_ms": float(wall_time_sec * 1000.0),
    }


__all__ = ["simulate", "_check_jax"]
