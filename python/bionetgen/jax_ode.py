"""JAX ODE backend for static mass-action and dynamic time-dependent reaction networks (opt-in)."""

from __future__ import annotations

import ast
import contextlib
from fractions import Fraction
import functools
import math
import operator
import os
import sys
from typing import Any, Callable, Dict, Mapping, NamedTuple, Optional

_USER_EXPLICIT_BACKEND = (
    "JAX_PLATFORMS" in os.environ or "JAX_PLATFORM_NAME" in os.environ
)
# On Darwin (macOS), the experimental jax-metal plugin is incompatible with
# recent StableHLO bytecode (error code 22). Default to CPU unless explicitly overridden.
if sys.platform == "darwin" and not _USER_EXPLICIT_BACKEND:
    os.environ["JAX_PLATFORMS"] = "cpu"

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    from jax import jit, lax

    _JAX_AVAILABLE = True
except ImportError:
    _JAX_AVAILABLE = False
    jax = None
    jnp = None
    jit = None
    lax = None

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
    """Place JAX array creation and compilation on CPU when Darwin defaults to Metal."""
    dev = _execution_device()
    return jax.default_device(dev) if dev is not None else contextlib.nullcontext()


def _check_jax() -> None:
    if not _JAX_AVAILABLE:
        raise ImportError(
            "JAX ODE backend requires 'jax' and 'jaxlib' packages. "
            "Install with: pip install 'bionetgen[jax]'"
        )
    with _execution_device_context():
        _ = jnp.zeros(1) + 1.0


def _species_compartment_from_name(sp_name: str) -> str:
    raw = sp_name.strip()
    if raw.startswith("@") and ":" in raw:
        return raw[1 : raw.index(":")].strip()
    if "@" in raw and "." not in raw:
        at_pos = raw.rfind("@")
        if ")" not in raw[at_pos:]:
            return raw[at_pos + 1 :].strip()
    return ""


def _resolve_seed_species_indices(
    model: Any, native_model: Any, species_names: list[str]
) -> list[tuple[int, int]] | None:
    """Map each seed species index to its index in the generated network."""
    from bionetgen.bngir import _canonical_seed_identity
    from bionetgen.model import BioNetGenModel

    name_to_idx = {name: idx for idx, name in enumerate(species_names)}
    wrapped = (
        model if isinstance(model, BioNetGenModel) else BioNetGenModel(native_model)
    )
    pairs: list[tuple[int, int]] = []
    for seed_idx, seed in enumerate(getattr(native_model, "seed_species", [])):
        pat = str(seed.pattern).strip()
        if pat.startswith("$"):
            pat = pat[1:].strip()
        comp = str(getattr(seed, "compartment", "") or "").strip()
        is_const = bool(getattr(seed, "is_constant", False))
        candidates: list[str] = []
        if is_const:
            if comp:
                candidates.append(f"@{comp}::${pat}")
                candidates.append(f"@{comp}:${pat}")
            candidates.append(f"${pat}")
        else:
            if comp:
                candidates.append(f"@{comp}::{pat}")
                candidates.append(f"@{comp}:{pat}")
            candidates.append(pat)
        found: int | None = None
        for cand in candidates:
            if cand in name_to_idx:
                found = name_to_idx[cand]
                break
        if found is None:
            ident = _canonical_seed_identity(wrapped, seed)
            if ident is not None and ident in name_to_idx:
                found = name_to_idx[ident]
        if found is None:
            return None
        pairs.append((seed_idx, found))
    return pairs


def _is_truthy_f64(val: float) -> bool:
    """Match C++ Expression::isTruthy(v): NaN is falsy."""
    return (val != 0.0) and (not math.isnan(val))


def _is_truthy_jax(val: Any) -> Any:
    """Return JAX boolean truthiness matching C++ Expression::isTruthy (NaN is falsy)."""
    arr = jnp.asarray(val)
    if jnp.issubdtype(arr.dtype, jnp.floating):
        return jnp.where(jnp.isnan(arr), False, arr != 0.0)
    return arr != 0


if _JAX_AVAILABLE:

    @jax.custom_jvp
    def _safe_pow_jax(x: Any, y: Any) -> Any:
        """Compute x**y with NaN-free forward/reverse AD for x <= 0 and constant exponents."""
        return jnp.power(x, y)

    def _safe_pow_jax_jvp(primals, tangents):
        x, y = primals
        dx, dy = tangents
        z = _safe_pow_jax(x, y)
        dtype = z.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        symbolic_zero_cls = jax.custom_derivatives.SymbolicZero
        dx_zero = isinstance(dx, symbolic_zero_cls)
        dy_zero = isinstance(dy, symbolic_zero_cls)
        if dx_zero and dy_zero:
            return z, symbolic_zero_cls(z.aval)
        if not dx_zero:
            # Guard x == 0 only when y == 0 (since d/dx(x^0) = 0, avoiding
            # 0 * 0**(-1) = 0 * inf = NaN). For y >= 1, x**(y - 1) is finite at
            # x == 0 and delegating directly to _safe_pow_jax(safe_x_dx, y - 1)
            # preserves all higher-order derivatives recursively (e.g.
            # d^2/dx^2(x^2)|_0 = 2 * 1 * 0^0 = 2, d^3/dx^3(x^2)|_0 = 0).
            safe_x_dx = jnp.where((x == zero) & (y == zero), one, x)
            dx_coeff = y * _safe_pow_jax(safe_x_dx, y - one)
            dx_term = dx_coeff * dx
        if not dy_zero:
            # For x <= 0, real log(x) is undefined (or -inf at 0 where lim_{x->0+} x^y log(x) = 0
            # for y > 0). Masking x <= 0 prevents NaN * 0.0 poisoning in forward-mode AD (jacfwd)
            # when differentiating w.r.t. x with a constant integer exponent y.
            x_pos = x > zero
            safe_x_log = jnp.where(x_pos, x, one)
            dy_coeff = jnp.where(x_pos, z * jnp.log(safe_x_log), zero)
            dy_term = dy_coeff * dy
        if dx_zero:
            return z, dy_term
        if dy_zero:
            return z, dx_term
        return z, dx_term + dy_term

    _safe_pow_jax.defjvp(_safe_pow_jax_jvp, symbolic_zeros=True)

else:

    def _safe_pow_jax(x: Any, y: Any) -> Any:  # pragma: no cover
        return x**y


def _eval_snapshot_expr_f64(
    node: Any,
    param_vals: Dict[int, float],
    functions_by_id: Dict[int, Any],
    locals_dict: Optional[Dict[str, float]] = None,
) -> float:
    """Evaluate a compiled snapshot expression tree in plain Python float64."""
    if not isinstance(node, dict):
        return float(node)
    kind = node.get("kind")
    if kind == "number":
        return float(node["value"])
    if kind == "time_ref":
        return 0.0
    if kind == "parameter_ref":
        return float(param_vals[int(node["symbol"]["index"])])
    if kind == "local_ref":
        name = node.get("name")
        if locals_dict is not None and name in locals_dict:
            return float(locals_dict[name])
        raise ValueError(f"unbound local_ref {name!r}")
    if kind == "unary":
        val = _eval_snapshot_expr_f64(
            node["arguments"][0], param_vals, functions_by_id, locals_dict
        )
        op = node.get("operator")
        if op in ("-", "negate"):
            return -val
        if op in ("+", "plus"):
            return +val
        if op == "not":
            return 0.0 if _is_truthy_f64(val) else 1.0
        raise ValueError(f"unsupported unary op {op!r}")
    if kind == "binary":
        args = node["arguments"]
        op = node.get("operator")
        lhs = _eval_snapshot_expr_f64(args[0], param_vals, functions_by_id, locals_dict)
        if op == "and":
            if not _is_truthy_f64(lhs):
                return 0.0
            rhs = _eval_snapshot_expr_f64(
                args[1], param_vals, functions_by_id, locals_dict
            )
            return 1.0 if _is_truthy_f64(rhs) else 0.0
        if op == "or":
            if _is_truthy_f64(lhs):
                return 1.0
            rhs = _eval_snapshot_expr_f64(
                args[1], param_vals, functions_by_id, locals_dict
            )
            return 1.0 if _is_truthy_f64(rhs) else 0.0
        rhs = _eval_snapshot_expr_f64(args[1], param_vals, functions_by_id, locals_dict)
        if op in ("+", "add"):
            return lhs + rhs
        if op in ("-", "subtract"):
            return lhs - rhs
        if op in ("*", "multiply"):
            return lhs * rhs
        if op in ("/", "divide"):
            if rhs == 0.0:
                if lhs == 0.0 or math.isnan(lhs):
                    return math.nan
                return math.copysign(math.inf, lhs) * math.copysign(1.0, rhs)
            return lhs / rhs
        if op in ("^", "**", "power"):
            if lhs == 0.0 and rhs < 0.0:
                odd_int = (
                    math.isfinite(rhs)
                    and rhs == math.floor(rhs)
                    and abs(rhs) < 9007199254740992.0
                    and (int(rhs) & 1) == 1
                )
                return math.copysign(math.inf, lhs) if odd_int else math.inf
            try:
                return math.pow(lhs, rhs)
            except ValueError:
                return math.nan
            except OverflowError:
                odd_int = (
                    math.isfinite(rhs)
                    and rhs == math.floor(rhs)
                    and abs(rhs) < 9007199254740992.0
                    and (int(rhs) & 1) == 1
                )
                return -math.inf if (lhs < 0.0 and odd_int) else math.inf
        if op == "less":
            return 1.0 if lhs < rhs else 0.0
        if op == "less_equal":
            return 1.0 if lhs <= rhs else 0.0
        if op == "greater":
            return 1.0 if lhs > rhs else 0.0
        if op == "greater_equal":
            return 1.0 if lhs >= rhs else 0.0
        if op == "equal":
            return 1.0 if lhs == rhs else 0.0
        if op == "not_equal":
            return 1.0 if lhs != rhs else 0.0
        if op == "xor":
            return 1.0 if (_is_truthy_f64(lhs) != _is_truthy_f64(rhs)) else 0.0
        if op == "modulo":
            if not math.isfinite(lhs) or math.isnan(rhs) or rhs == 0.0:
                return math.nan
            return math.fmod(lhs, rhs)
        raise ValueError(f"unsupported binary op {op!r}")
    if kind == "builtin_call":
        builtin = node.get("builtin")
        arg_nodes = node.get("arguments", [])
        if builtin == "if":
            cond = _eval_snapshot_expr_f64(
                arg_nodes[0], param_vals, functions_by_id, locals_dict
            )
            branch = arg_nodes[1] if _is_truthy_f64(cond) else arg_nodes[2]
            return _eval_snapshot_expr_f64(
                branch, param_vals, functions_by_id, locals_dict
            )
        if builtin == "piecewise_undefined":
            raise RuntimeError(
                "SBML piecewise expression is undefined: no branch condition "
                "matched and no otherwise branch was provided"
            )
        args = [
            _eval_snapshot_expr_f64(arg, param_vals, functions_by_id, locals_dict)
            for arg in arg_nodes
        ]
        if builtin == "time":
            return 0.0
        if builtin == "abs":
            return abs(args[0])
        if builtin == "acos":
            try:
                return math.acos(args[0])
            except ValueError:
                return math.nan
        if builtin == "acosh":
            try:
                return math.acosh(args[0])
            except ValueError:
                return math.nan
        if builtin == "asin":
            try:
                return math.asin(args[0])
            except ValueError:
                return math.nan
        if builtin == "asinh":
            return math.asinh(args[0])
        if builtin == "atan":
            return math.atan(args[0])
        if builtin == "atanh":
            x = args[0]
            if x == 1.0:
                return math.inf
            if x == -1.0:
                return -math.inf
            try:
                return math.atanh(x)
            except ValueError:
                return math.nan
        if builtin == "ceil":
            return float(math.ceil(args[0])) if math.isfinite(args[0]) else args[0]
        if builtin == "cos":
            return math.cos(args[0]) if math.isfinite(args[0]) else math.nan
        if builtin == "cosh":
            try:
                return math.cosh(args[0])
            except OverflowError:
                return math.inf
        if builtin == "e":
            return math.e
        if builtin == "exp":
            try:
                return math.exp(args[0])
            except OverflowError:
                return math.inf
        if builtin == "floor":
            return float(math.floor(args[0])) if math.isfinite(args[0]) else args[0]
        if builtin == "ln":
            x = args[0]
            if x == 0.0:
                return -math.inf
            if x < 0.0:
                return math.nan
            return math.log(x)
        if builtin == "log10":
            x = args[0]
            if x == 0.0:
                return -math.inf
            if x < 0.0:
                return math.nan
            return math.log10(x)
        if builtin == "log2":
            x = args[0]
            if x == 0.0:
                return -math.inf
            if x < 0.0:
                return math.nan
            return math.log2(x)
        if builtin == "max":
            return math.nan if any(math.isnan(v) for v in args) else max(args)
        if builtin == "min":
            return math.nan if any(math.isnan(v) for v in args) else min(args)
        if builtin == "pi":
            return math.pi
        if builtin == "quotient":
            a, b = args[0], args[1]
            if not math.isfinite(a) or math.isnan(b) or b == 0.0:
                return math.nan
            if math.isinf(b) or a == 0.0:
                return 0.0
            exact_q = math.trunc(Fraction(a) / Fraction(b))
            try:
                return float(exact_q)
            except OverflowError:
                return math.inf if exact_q > 0 else -math.inf
        if builtin == "rem":
            a, b = args[0], args[1]
            if not (math.isfinite(a) and math.isfinite(b)) or b == 0.0:
                return math.nan
            return math.fmod(a, b)
        if builtin == "rint":
            x = args[0]
            if not math.isfinite(x):
                return x
            fl = float(math.floor(x))
            return (fl + 1.0) if (x - fl) >= 0.5 else fl
        if builtin == "sign":
            if math.isnan(args[0]):
                return math.nan
            return 1.0 if args[0] > 0.0 else (-1.0 if args[0] < 0.0 else 0.0)
        if builtin == "sin":
            return math.sin(args[0]) if math.isfinite(args[0]) else math.nan
        if builtin == "sinh":
            try:
                return math.sinh(args[0])
            except OverflowError:
                return math.copysign(math.inf, args[0])
        if builtin == "sqrt":
            x = args[0]
            return math.nan if x < 0.0 else math.sqrt(x)
        if builtin == "tan":
            return math.tan(args[0]) if math.isfinite(args[0]) else math.nan
        if builtin == "tanh":
            return math.tanh(args[0])
        raise ValueError(f"unsupported snapshot builtin {builtin!r}")
    if kind == "function_ref":
        fn = functions_by_id[int(node["symbol"]["index"])]
        call_args = [
            _eval_snapshot_expr_f64(arg, param_vals, functions_by_id, locals_dict)
            for arg in node.get("arguments", [])
        ]
        fn_param_names = fn.get("arguments", [])
        if call_args and fn_param_names:
            new_locals = dict(locals_dict) if locals_dict else {}
            for p_name, p_val in zip(fn_param_names, call_args):
                new_locals[p_name] = p_val
        else:
            new_locals = locals_dict
        return _eval_snapshot_expr_f64(
            fn["expression"], param_vals, functions_by_id, new_locals
        )
    raise ValueError(f"unsupported snapshot expr kind {kind!r}")


@functools.lru_cache(maxsize=256)
def _probe_seed_unit_conversion(
    options_items: tuple[tuple[str, str], ...],
    unit_defaults_items: tuple[tuple[str, str], ...],
    unit_defs_items: tuple[tuple[str, str], ...],
    decl_unit: str,
    comp_dim: Optional[int],
    comp_unit: str,
) -> tuple[float, bool]:
    """Ask C++'s own unit converter for exact (scale_per_unit_vol_or_item, is_concentration)."""
    lines = ["begin model"]
    for key, val in options_items:
        lines.append(f'  setOption("{key}", "{val}")')
    if unit_defaults_items or unit_defs_items:
        lines.append("  begin units")
        for role, expr in unit_defaults_items:
            lines.append(f"    {role} = {expr}")
        for name, expr in unit_defs_items:
            lines.append(f"    unit {name} = {expr}")
        lines.append("  end units")
    if comp_dim is not None:
        c_unit_sfx = f" [{comp_unit}]" if comp_unit else ""
        lines.extend(
            [
                "  begin compartments",
                f"    __c1 {comp_dim} 1.0{c_unit_sfx}",
                f"    __c2 {comp_dim} 2.0{c_unit_sfx}",
                "  end compartments",
                "  begin molecule types",
                "    __S1()",
                "    __S2()",
                "  end molecule types",
                "  begin seed species",
                f"    __S1()@__c1 1.0 [{decl_unit}]",
                f"    __S2()@__c2 1.0 [{decl_unit}]",
                "  end seed species",
            ]
        )
    else:
        lines.extend(
            [
                "  begin molecule types",
                "    __S1()",
                "  end molecule types",
                "  begin seed species",
                f"    __S1() 1.0 [{decl_unit}]",
                "  end seed species",
            ]
        )
    lines.append("end model")
    probe_model = cpp.parse_string("\n".join(lines))
    probe_net = cpp.generate_network(probe_model)
    probe_flat = cpp.jax_ode_flatten(probe_model, probe_net)
    init = np.asarray(probe_flat["initial_state"], dtype=np.float64)
    v1 = float(init[0])
    if comp_dim is not None and init.shape[0] >= 2:
        v2 = float(init[1])
        is_conc = v1 != 0.0 and abs(v2 - 2.0 * v1) <= 1e-9 * max(1.0, abs(v2))
        return (v1, is_conc)
    return (v1, False)


def _remap_ast_refs(
    node: Any,
    param_idx_map: Dict[int, int],
    obs_idx_map: Optional[Dict[int, int]] = None,
    fn_idx_map: Optional[Dict[int, int]] = None,
) -> Any:
    """Remap parameter_ref, observable_ref, and function_ref indices in an expression AST."""
    if not isinstance(node, dict):
        return node
    out = dict(node)
    kind = out.get("kind")
    idx_map = (
        param_idx_map
        if kind == "parameter_ref"
        else (
            obs_idx_map
            if kind == "observable_ref"
            else (fn_idx_map if kind == "function_ref" else None)
        )
    )
    if idx_map is not None:
        sym = out.get("symbol")
        if isinstance(sym, dict) and "index" in sym:
            old_idx = int(sym["index"])
            if old_idx in idx_map:
                new_sym = dict(sym)
                new_sym["index"] = idx_map[old_idx]
                out["symbol"] = new_sym
    if "arguments" in out and isinstance(out["arguments"], list):
        out["arguments"] = [
            _remap_ast_refs(a, param_idx_map, obs_idx_map, fn_idx_map)
            for a in out["arguments"]
        ]
    return out


def _compile_compartment_volume_asts(
    comp_vol_exprs: Dict[str, str],
    snapshot: Dict[str, Any],
    native_model: Any = None,
) -> Dict[str, Any]:
    """Compile symbolic BNGL compartment volume expressions using BNG3's native parser."""
    if not comp_vol_exprs:
        return {}
    param_defs = snapshot.get("parameters", [])
    existing_names = {p["name"] for p in param_defs if "name" in p}
    prefix = "__bng3_comp_vol_"
    while any(name.startswith(prefix) for name in existing_names):
        prefix = "_" + prefix

    lines = ["begin model", "begin parameters"]
    ordered_params = sorted(
        ((int(p.get("id", i)), p) for i, p in enumerate(param_defs)),
        key=lambda item: item[0],
    )
    name_to_real_pid: Dict[str, int] = {}
    for real_pid, p in ordered_params:
        pname = p["name"]
        name_to_real_pid[pname] = real_pid
        cval = p.get("constant_value", 1.0)
        try:
            fval = float(cval)
            val_str = repr(fval) if math.isfinite(fval) else "1.0"
        except (TypeError, ValueError):
            val_str = "1.0"
        lines.append(f"  {pname} {val_str}")

    cname_to_synth: Dict[str, str] = {}
    for idx, (cname, expr_text) in enumerate(comp_vol_exprs.items()):
        synth = f"{prefix}{idx}"
        cname_to_synth[cname] = synth
        lines.append(f"  {synth} {expr_text}")
    lines.append("end parameters")

    if native_model is not None:
        comps = list(getattr(native_model, "compartments", []))
        if comps:
            lines.append("begin compartments")
            for comp in comps:
                cvol = float(getattr(comp, "volume", 1.0))
                cvol_str = repr(cvol) if math.isfinite(cvol) and cvol > 0.0 else "1.0"
                parent = f" {comp.parent}" if getattr(comp, "parent", "") else ""
                lines.append(f"  {comp.name} {int(comp.dimension)} {cvol_str}{parent}")
            lines.append("end compartments")

        mtypes = list(getattr(native_model, "molecule_types", []))
        if mtypes:
            lines.append("begin molecule types")
            for mt in mtypes:
                comps = []
                for comp in getattr(mt, "components", []):
                    states = list(getattr(comp, "allowed_states", []))
                    comps.append(
                        comp.name + (("~" + "~".join(states)) if states else "")
                    )
                pop = " population" if getattr(mt, "is_population", False) else ""
                lines.append(f"  {mt.name}({','.join(comps)}){pop}")
            lines.append("end molecule types")

        obs_list = list(getattr(native_model, "observables", []))
        if obs_list:
            lines.append("begin observables")
            for obs in obs_list:
                lines.append(f"  {obs.type} {obs.name} {','.join(obs.patterns)}")
            lines.append("end observables")

        fn_list = list(getattr(native_model, "functions", []))
        if fn_list:
            lines.append("begin functions")
            for fn in fn_list:
                args_str = ",".join(getattr(fn, "args", []))
                lines.append(f"  {fn.name}({args_str}) = {fn.expression.to_string()}")
            lines.append("end functions")

    lines.append("end model")

    name_to_real_oid = {
        obs["name"]: int(obs.get("id", i))
        for i, obs in enumerate(snapshot.get("observables", []))
        if "name" in obs
    }
    name_to_real_fid = {
        fn["name"]: int(fn.get("id", i))
        for i, fn in enumerate(snapshot.get("functions", []))
        if "name" in fn
    }

    probe_snap = cpp._compiled_snapshot(cpp.parse_string("\n".join(lines)))
    probe_params = probe_snap.get("parameters", [])
    param_idx_map: Dict[int, int] = {}
    synth_exprs: Dict[str, Any] = {}
    for i, p in enumerate(probe_params):
        pname = p.get("name", "")
        probe_pid = int(p.get("id", i))
        if pname in name_to_real_pid:
            param_idx_map[probe_pid] = name_to_real_pid[pname]
        elif pname.startswith(prefix):
            synth_exprs[pname] = p.get("expression")

    obs_idx_map: Dict[int, int] = {}
    for i, obs in enumerate(probe_snap.get("observables", [])):
        oname = obs.get("name", "")
        if oname in name_to_real_oid:
            obs_idx_map[int(obs.get("id", i))] = name_to_real_oid[oname]

    fn_idx_map: Dict[int, int] = {}
    for i, fn in enumerate(probe_snap.get("functions", [])):
        fname = fn.get("name", "")
        if fname in name_to_real_fid:
            fn_idx_map[int(fn.get("id", i))] = name_to_real_fid[fname]

    result: Dict[str, Any] = {}
    for cname, synth in cname_to_synth.items():
        expr = synth_exprs.get(synth)
        if expr is not None:
            result[cname] = _remap_ast_refs(
                expr, param_idx_map, obs_idx_map, fn_idx_map
            )
    return result


def _parse_local_rate_bindings(rate_law: str) -> Dict[str, float]:
    """Extract local observable counts from a reaction's '|local:k=v;...' suffix."""
    marker = "|local:"
    idx = rate_law.find(marker)
    if idx < 0:
        return {}
    bindings: Dict[str, float] = {}
    for token in rate_law[idx + len(marker) :].split(";"):
        entry = token.strip()
        if not entry or "=" not in entry:
            continue
        key, raw_val = entry.split("=", 1)
        try:
            bindings[key.strip()] = float(raw_val.strip())
        except ValueError:
            continue
    return bindings


def _lookup_snapshot_rule(
    r_name: str,
    rules_by_name: Dict[str, Dict[str, Any]],
) -> tuple[Dict[str, Any], bool]:
    """Resolve (rule_dict, is_reverse) respecting exact rule names before _reverse__."""
    if r_name in rules_by_name:
        return rules_by_name[r_name], False
    if r_name.startswith("_reverse__"):
        base_name = r_name[len("_reverse__") :]
        return rules_by_name.get(base_name, {}), True
    return {}, False


def _extract_ode_data(model: Any) -> Dict[str, Any]:
    """Return the ODE compiler's reaction data for a parsed or loaded model."""
    native_model = getattr(model, "_model", model)
    if not isinstance(native_model, cpp.Model):
        raise TypeError("model must be a BNG3 Model or BioNetGenModel")

    algebraic_rules = list(getattr(model, "_algebraic_rules", None) or [])
    if algebraic_rules:
        raise NotImplementedError("JAX ODE does not support SBML algebraic rules")
    for rule in getattr(native_model, "reaction_rules", []):
        if getattr(rule, "has_delay", False):
            raise NotImplementedError("JAX ODE does not support delayed reactions")

    network = cpp.generate_network(native_model)
    try:
        try:
            data = cpp.jax_ode_flatten(native_model, network, algebraic_rules)
        except TypeError:
            data = cpp.jax_ode_flatten(native_model, network)
    except RuntimeError as exc:
        if "not supported by JAX ODE flattening" in str(exc):
            raise NotImplementedError(str(exc)) from exc
        raise
    snapshot = cpp._compiled_snapshot(native_model)
    source_dir = _resolve_model_source_dir(model, native_model)
    species_names = list(network.species_names)
    data["snapshot"] = snapshot
    data["source_dir"] = source_dir
    data["reaction_rules"] = list(network.reaction_rules)
    data["reaction_rate_laws"] = list(getattr(network, "reaction_rate_laws", []))
    data["reaction_factors"] = list(network.reaction_factors)
    data["species_names"] = species_names
    data["species_compartments"] = [
        _species_compartment_from_name(name) for name in species_names
    ]
    data["seed_species_indices"] = _resolve_seed_species_indices(
        model, native_model, species_names
    )
    compartments = list(getattr(native_model, "compartments", []))
    if compartments:
        from bionetgen.bngir import (
            _build_model_unit_table,
            _compartment_volume_expressions,
            _parse_exact_unit,
        )
        from bionetgen.model import BioNetGenModel

        comp_vol_exprs = _compartment_volume_expressions(native_model)
        preserved = getattr(model, "_compartment_volume_expressions", None)
        if isinstance(preserved, dict):
            for k, v in preserved.items():
                comp_vol_exprs.setdefault(str(k), str(v))
        data["compartment_volume_expressions"] = comp_vol_exprs
        data["compartment_volume_asts"] = _compile_compartment_volume_asts(
            comp_vol_exprs, snapshot, native_model=native_model
        )
        data["compartment_dims"] = {c.name: int(c.dimension) for c in compartments}
        data["compartment_nominal_volumes"] = {
            c.name: float(c.volume) for c in compartments
        }
        opts = getattr(native_model, "options", {}) or {}
        npq_raw = opts.get("NumberPerQuantityUnit")
        data["compartment_npq"] = float(npq_raw) if npq_raw is not None else None

        unit_mode_on = (
            str(opts.get("units", "off")).strip().lower() != "off"
            or bool(getattr(native_model, "unit_defaults", {}))
            or bool(getattr(native_model, "unit_definitions", []))
            or any(
                getattr(p, "unit", "") for p in getattr(native_model, "parameters", [])
            )
            or any(getattr(c, "unit", "") for c in compartments)
            or any(
                getattr(s, "unit", "")
                for s in getattr(native_model, "seed_species", [])
            )
        )
        n_rxns = len(data["reaction_rules"])
        vol_scale_eligible = [True] * n_rxns
        if unit_mode_on:
            wrapped_for_units = (
                model
                if isinstance(model, BioNetGenModel)
                else BioNetGenModel(native_model)
            )
            try:
                unit_table = _build_model_unit_table(wrapped_for_units)
            except Exception:
                unit_table = {}
            rules_by_name = {
                r["name"]: r for r in snapshot.get("rules", []) if "name" in r
            }
            lbl_counts: Dict[str, int] = {}
            for r in snapshot.get("rules", []):
                lbl = str(r.get("label", "")).rstrip(":")
                if lbl:
                    lbl_counts[lbl] = lbl_counts.get(lbl, 0) + 1
            for r in snapshot.get("rules", []):
                lbl = str(r.get("label", "")).rstrip(":")
                if lbl and lbl_counts.get(lbl) == 1 and lbl not in rules_by_name:
                    rules_by_name[lbl] = r
            for rxn_idx, r_name in enumerate(data["reaction_rules"]):
                rule_dict, is_rev = _lookup_snapshot_rule(r_name, rules_by_name)
                dir_key = "reverse" if is_rev else "forward"
                rate_info = (rule_dict.get(dir_key) or {}).get("rate") or {}
                rate_u_str = str(
                    rate_info.get("resolved_unit") or rate_info.get("unit") or ""
                ).strip()
                if rate_u_str and unit_table:
                    try:
                        parsed_u = _parse_exact_unit(rate_u_str, unit_table)
                        if parsed_u.length == 0:
                            vol_scale_eligible[rxn_idx] = False
                    except Exception:
                        pass
        data["compartment_vol_scale_eligible"] = vol_scale_eligible
    else:
        data["compartment_volume_expressions"] = {}
        data["compartment_volume_asts"] = {}
        data["compartment_dims"] = {}
        data["compartment_nominal_volumes"] = {}
        data["compartment_npq"] = None
        data["compartment_vol_scale_eligible"] = []

    _materialize_data_tfuns(data)

    # Compute exact per-seed unit/compartment conversion scales using C++'s own
    # unit converter so zero-valued seeds and mixed-unit duplicate seeds preserve
    # exact unit scaling and compartment-volume dependence under parameter
    # overrides and jax.grad.
    seeds = snapshot.get("seeds", [])
    seed_unit_scales: list[float] = [1.0] * len(seeds)
    seed_volume_comps: list[str] = [""] * len(seeds)
    if seeds and any(s.get("declared_unit") or s.get("unit") for s in seeds):
        raw_opts = getattr(native_model, "options", {}) or {}
        options_items = tuple(
            (str(k), str(raw_opts[k]))
            for k in ("units", "NumberPerQuantityUnit")
            if k in raw_opts
        )
        raw_defaults = getattr(native_model, "unit_defaults", {}) or {}
        unit_defaults_items = tuple(
            sorted((str(k), str(v)) for k, v in raw_defaults.items())
        )
        raw_defs = getattr(native_model, "unit_definitions", []) or []
        unit_defs_items = tuple(
            (str(d["name"]), str(d["expression"]))
            for d in raw_defs
            if isinstance(d, dict) and "name" in d and "expression" in d
        )
        comp_by_name = {c.name: c for c in compartments}
        for si, seed in enumerate(seeds):
            decl_unit = str(seed.get("declared_unit") or seed.get("unit") or "").strip()
            if not decl_unit:
                continue
            comp = str(
                seed.get("compartment")
                or (seed.get("pattern") or {}).get("compartment")
                or ""
            ).strip()
            comp_obj = comp_by_name.get(comp) if comp else None
            comp_dim = int(comp_obj.dimension) if comp_obj is not None else None
            comp_unit = str(comp_obj.unit or "").strip() if comp_obj is not None else ""
            scale, is_conc = _probe_seed_unit_conversion(
                options_items,
                unit_defaults_items,
                unit_defs_items,
                decl_unit,
                comp_dim,
                comp_unit,
            )
            seed_unit_scales[si] = scale
            if is_conc and comp:
                seed_volume_comps[si] = comp
    data["seed_unit_scales"] = seed_unit_scales
    data["seed_volume_compartments"] = seed_volume_comps
    return data


def _as_jax_float(values: Any, name: str, dtype: Any) -> jax.Array:
    """Reject overflow and subnormal inputs before casting native values."""
    values = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"JAX ODE requires finite {name}")
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.floating):
        limits = np.finfo(dtype)
        magnitude = np.abs(values)
        if np.any(magnitude > limits.max) or np.any(
            (magnitude != 0) & (magnitude < limits.tiny)
        ):
            raise ValueError(f"{name} lie outside JAX {dtype} normal dtype range")
    return jnp.asarray(values, dtype=dtype)


def _as_jax_override(
    values: Any, name: str, dtype: Any, expected_shape: tuple[int, ...]
) -> jax.Array:
    """Validate concrete overrides before casting; keep traced values differentiable."""
    leaves = jax.tree_util.tree_leaves(values)
    if any(isinstance(leaf, jax.core.Tracer) for leaf in leaves):
        # Shape is static even under jit/grad. Traced numerical values are not;
        # the caller must keep them in range when optimizing transformed code.
        for leaf in leaves:
            if not isinstance(leaf, jax.core.Tracer):
                _as_jax_float(leaf, name, dtype)
        array = jnp.asarray(values, dtype=dtype)
    else:
        array = _as_jax_float(values, name, dtype)
    if array.shape != expected_shape:
        raise ValueError(
            f"{name} must have shape {expected_shape}; received {array.shape}"
        )
    return array


def _resolve_model_source_dir(model: Any, native_model: Any) -> Optional[str]:
    """Return the directory of the model's source BNGL file, if available."""
    source_path = getattr(model, "source_path", None) or getattr(
        model, "_source_path", None
    )
    if not source_path:
        source_path = getattr(native_model, "source_path", None)
    if not source_path or str(source_path) == "<string>":
        return None
    parent = os.path.dirname(os.path.abspath(str(source_path)))
    return parent or None


def _load_tfun_file(
    tfun_path: str, source_dir: Optional[str] = None
) -> tuple[list[float], list[float]]:
    """Load (x, y) columns from a TFUN table file, resolving relative to source_dir."""
    resolved = tfun_path
    if not os.path.isabs(tfun_path) and source_dir:
        candidate = os.path.join(source_dir, tfun_path)
        if os.path.exists(candidate):
            resolved = candidate
    if not os.path.exists(resolved):
        raise FileNotFoundError(f"JAX ODE could not find TFUN table file '{tfun_path}'")
    xs_raw: list[float] = []
    ys_raw: list[float] = []
    with open(resolved, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                xs_raw.append(float(parts[0]))
                ys_raw.append(float(parts[1]))
            except ValueError:
                continue
    return xs_raw, ys_raw


def _walk_reachable_expr_nodes(
    node: Any,
    functions: Dict[int, Any],
    parameters: Dict[int, Any],
    visitor: Callable[[Dict[str, Any]], None],
    _seen_fns: Optional[set[int]] = None,
    _seen_params: Optional[set[int]] = None,
) -> None:
    """Visit expression nodes reachable from `node`, following function and parameter refs."""
    if not isinstance(node, dict):
        return
    if _seen_fns is None:
        _seen_fns = set()
    if _seen_params is None:
        _seen_params = set()
    visitor(node)
    kind = node.get("kind")
    if kind == "function_ref":
        fn_idx = node.get("symbol", {}).get("index")
        if fn_idx in functions and fn_idx not in _seen_fns:
            _seen_fns.add(fn_idx)
            _walk_reachable_expr_nodes(
                functions[fn_idx].get("expression", {}),
                functions,
                parameters,
                visitor,
                _seen_fns,
                _seen_params,
            )
    elif kind == "parameter_ref":
        param_idx = node.get("symbol", {}).get("index")
        if param_idx in parameters and param_idx not in _seen_params:
            _seen_params.add(param_idx)
            _walk_reachable_expr_nodes(
                parameters[param_idx].get("expression", {}),
                functions,
                parameters,
                visitor,
                _seen_fns,
                _seen_params,
            )
    for arg in node.get("arguments", []):
        _walk_reachable_expr_nodes(
            arg, functions, parameters, visitor, _seen_fns, _seen_params
        )


def _iter_active_rate_roots(
    data: Dict[str, Any],
) -> tuple[list[Any], Dict[int, Any], Dict[int, Any]]:
    snapshot = data.get("snapshot") or {}
    functions = {int(f["id"]): f for f in snapshot.get("functions", []) if "id" in f}
    parameters = {int(p["id"]): p for p in snapshot.get("parameters", []) if "id" in p}
    roots: list[Any] = list((data.get("compartment_volume_asts") or {}).values())
    for rule in snapshot.get("rules", []):
        for direction_key in ("forward", "reverse"):
            direction = rule.get(direction_key)
            if isinstance(direction, dict):
                rate_obj = direction.get("rate")
                rate_expr = (
                    rate_obj.get("expression")
                    if isinstance(rate_obj, dict) and "expression" in rate_obj
                    else rate_obj
                )
                if rate_expr is not None:
                    roots.append(rate_expr)
    return roots, functions, parameters


def _materialize_data_tfuns(data: Dict[str, Any]) -> None:
    """Resolve file-backed TFUN nodes into inline (x, y) arrays once at extract time."""
    source_dir = data.get("source_dir")
    roots, functions, parameters = _iter_active_rate_roots(data)

    def _visit(node: Dict[str, Any]) -> None:
        if (
            node.get("kind") == "table_function"
            and not node.get("x")
            and node.get("file")
        ):
            xs_raw, ys_raw = _load_tfun_file(str(node["file"]), source_dir)
            node["x"] = xs_raw
            node["y"] = ys_raw

    seen_fns: set[int] = set()
    seen_params: set[int] = set()
    for root in roots:
        _walk_reachable_expr_nodes(
            root, functions, parameters, _visit, seen_fns, seen_params
        )


def _collect_time_tfun_step_knots(
    data: Dict[str, Any],
    custom_parameters: Optional[Any] = None,
) -> list[float]:
    """Mark affine-time step tables in the simulation snapshot and return their jump times."""
    roots, functions, parameters = _iter_active_rate_roots(data)
    snapshot = data.get("snapshot") or {}
    param_defs = snapshot.get("parameters", [])
    dynamic_param_ids: set[int] = set()
    try:
        dynamic_param_ids = set(_dynamic_param_order(snapshot, custom_parameters))
    except Exception:
        dynamic_param_ids = set()

    param_vals: Dict[int, float] = {}
    resolved_concrete = False
    if custom_parameters is not None and param_defs:
        try:
            resolved_arr = _resolve_params_jax(
                snapshot, custom_parameters, jnp.asarray(0.0).dtype
            )
            resolved_np = np.asarray(resolved_arr, dtype=np.float64)
            if resolved_np.ndim == 1 and len(resolved_np) == len(param_defs):
                for idx, pdef in enumerate(param_defs):
                    pid = int(pdef.get("id", idx))
                    param_vals[pid] = float(resolved_np[idx])
                resolved_concrete = True
        except Exception:
            resolved_concrete = False
    if not resolved_concrete:
        for idx, pdef in enumerate(param_defs):
            pid = int(pdef.get("id", idx))
            if "value" in pdef:
                try:
                    param_vals[pid] = float(pdef["value"])
                except (TypeError, ValueError):
                    pass

    knots: list[float] = []

    def _extract_affine_time(
        node: Any,
        seen_fns: frozenset[int] = frozenset(),
        seen_params: frozenset[int] = frozenset(),
        bindings: dict[str, tuple[float, float, bool]] | None = None,
    ) -> Optional[tuple[float, float, bool]]:
        if not isinstance(node, dict):
            return None
        kind = node.get("kind")
        if kind == "local_ref":
            return (bindings or {}).get(node.get("name"))
        if kind == "number":
            return (0.0, float(node["value"]), False)
        if kind == "time_ref" or (
            kind == "builtin_call" and node.get("builtin") == "time"
        ):
            return (1.0, 0.0, True)
        if kind == "parameter_ref":
            pid = node.get("symbol", {}).get("index")
            if pid is None or pid in dynamic_param_ids:
                return None
            if pid in param_vals and math.isfinite(param_vals[pid]):
                return (0.0, param_vals[pid], False)
            if pid in parameters and pid not in seen_params:
                return _extract_affine_time(
                    parameters[pid].get("expression", {}),
                    seen_fns,
                    seen_params | {pid},
                )
            return None
        if kind == "function_ref":
            fn_idx = node.get("symbol", {}).get("index")
            if fn_idx not in functions or fn_idx in seen_fns:
                return None
            fn = functions[fn_idx]
            names = fn.get("arguments") or []
            args = node.get("arguments") or []
            if len(names) != len(args):
                return None
            # Evaluate actual arguments in the caller's scope before binding formals.
            local = {}
            for index, name in enumerate(names):
                value = _extract_affine_time(
                    args[index], seen_fns, seen_params, bindings
                )
                if value is None:
                    return None
                local[name] = value
            return _extract_affine_time(
                fn.get("expression", {}), seen_fns | {fn_idx}, seen_params, local
            )
        if kind == "unary":
            args = list(node.get("arguments") or [])
            if len(args) != 1:
                return None
            sub = _extract_affine_time(args[0], seen_fns, seen_params, bindings)
            if sub is None:
                return None
            slope, offset, has_time = sub
            op = node.get("operator")
            if op in ("+", "plus"):
                return (slope, offset, has_time)
            if op in ("-", "negate"):
                return (-slope, -offset, has_time)
            if has_time:
                return None
        elif kind == "binary":
            args = list(node.get("arguments") or [])
            if len(args) != 2:
                return None
            lhs = _extract_affine_time(args[0], seen_fns, seen_params, bindings)
            rhs = _extract_affine_time(args[1], seen_fns, seen_params, bindings)
            if lhs is None or rhs is None:
                return None
            ls, lo, lt = lhs
            rs, ro, rt = rhs
            op = node.get("operator")
            if op in ("+", "add"):
                return (ls + rs, lo + ro, lt or rt)
            if op in ("-", "subtract"):
                return (ls - rs, lo - ro, lt or rt)
            if op in ("*", "multiply"):
                if not lt:
                    return (lo * rs, lo * ro, rt)
                if not rt:
                    return (ls * ro, lo * ro, lt)
                return None
            if op in ("/", "divide"):
                if not rt and ro != 0.0:
                    return (ls / ro, lo / ro, lt)
                return None
            if lt or rt:
                return None
        elif kind == "builtin_call":
            for arg in node.get("arguments") or []:
                sub = _extract_affine_time(arg, seen_fns, seen_params, bindings)
                if sub is None or sub[2]:
                    return None
        else:
            return None

        # Remaining operators have only time-independent operands.
        constants = {
            name: offset
            for name, (_, offset, timed) in (bindings or {}).items()
            if not timed
        }
        try:
            val = _eval_snapshot_expr_f64(node, param_vals, functions, constants)
        except Exception:
            return None
        return (0.0, val, False) if math.isfinite(val) else None

    def _visit(node: Dict[str, Any]) -> None:
        if node.get("kind") != "table_function":
            return
        method = str(node.get("method") or "linear").strip().lower()
        if method != "step":
            return
        args = list(node.get("arguments") or [])
        if not args:
            slope, offset = 1.0, 0.0
        else:
            affine = _extract_affine_time(args[0])
            if affine is None or not affine[2] or affine[0] == 0.0:
                return
            slope, offset, _ = affine
            if not (math.isfinite(slope) and math.isfinite(offset)):
                return
        # The private simulation snapshot is also used by the traced RHS.
        # For an affine clock the table value is constant between knots.
        # State-indexed tables must still use each stage.
        node["_affine_step_clock"] = True
        xs_raw = list(node.get("x") or [])
        ys_raw = list(node.get("y") or [])
        if not xs_raw and node.get("file"):
            xs_raw, ys_raw = _load_tfun_file(str(node["file"]), data.get("source_dir"))
        for i in range(1, min(len(xs_raw), len(ys_raw))):
            x_val = float(xs_raw[i])
            if math.isfinite(x_val) and float(ys_raw[i]) != float(ys_raw[i - 1]):
                t_knot = (x_val - offset) / slope
                if math.isfinite(t_knot):
                    knots.append(t_knot)

    seen_fns: set[int] = set()
    seen_params: set[int] = set()
    for root in roots:
        _walk_reachable_expr_nodes(
            root, functions, parameters, _visit, seen_fns, seen_params
        )
    return sorted(set(knots))


def _expr_contains_time_ref(
    node: Any,
    functions: Dict[int, Any],
    parameters: Dict[int, Any],
    _seen_fns: frozenset[int] = frozenset(),
    _seen_params: frozenset[int] = frozenset(),
) -> bool:
    """Check whether a resolved expression tree references the simulation clock."""
    if not isinstance(node, dict):
        return False
    kind = node.get("kind")
    if kind == "time_ref" or (kind == "builtin_call" and node.get("builtin") == "time"):
        return True
    if kind == "table_function" and not node.get("arguments"):
        return True
    if kind == "function_ref":
        fn_idx = node.get("symbol", {}).get("index")
        if fn_idx in functions and fn_idx not in _seen_fns:
            if _expr_contains_time_ref(
                functions[fn_idx].get("expression", {}),
                functions,
                parameters,
                _seen_fns | {fn_idx},
                _seen_params,
            ):
                return True
    elif kind == "parameter_ref":
        param_idx = node.get("symbol", {}).get("index")
        if param_idx in parameters and param_idx not in _seen_params:
            if _expr_contains_time_ref(
                parameters[param_idx].get("expression", {}),
                functions,
                parameters,
                _seen_fns,
                _seen_params | {param_idx},
            ):
                return True
    for arg in node.get("arguments", []):
        if _expr_contains_time_ref(arg, functions, parameters, _seen_fns, _seen_params):
            return True
    return False


def _model_is_time_dependent(data: Dict[str, Any]) -> bool:
    """Return True if the compiled JAX ODE RHS depends on absolute simulation time."""
    if np.any(np.asarray(data.get("time_dependent_rates", []), dtype=bool)):
        return True
    snapshot = data.get("snapshot") or {}
    functions = {int(f["id"]): f for f in snapshot.get("functions", []) if "id" in f}
    parameters = {int(p["id"]): p for p in snapshot.get("parameters", []) if "id" in p}
    for vol_ast in (data.get("compartment_volume_asts") or {}).values():
        if _expr_contains_time_ref(vol_ast, functions, parameters):
            return True
    for rule in snapshot.get("rules", []):
        for direction_key in ("forward", "reverse"):
            direction = rule.get(direction_key)
            if isinstance(direction, dict):
                rate_obj = direction.get("rate")
                rate_expr = (
                    rate_obj.get("expression")
                    if isinstance(rate_obj, dict) and "expression" in rate_obj
                    else rate_obj
                )
                if rate_expr is not None and _expr_contains_time_ref(
                    rate_expr, functions, parameters
                ):
                    return True
    return False


def _validate_rk4_clock_precision(
    time_points: np.ndarray,
    start_time: float,
    final_time: float,
    n_steps: int,
    dtype: Any,
) -> None:
    """Reject time schedules whose RK4 grid, midpoint, or endpoint times collapse in dtype."""
    np_dtype = np.dtype(dtype)
    if not np.issubdtype(np_dtype, np.floating):
        return
    scalar = np_dtype.type
    t_grid = np.asarray(time_points, dtype=np_dtype)
    dt = scalar((final_time - start_time) / n_steps)
    mid = scalar(dt * scalar(0.5))
    t0 = t_grid[:-1]
    t_mid = np.asarray(t0 + mid, dtype=np_dtype)
    t1 = np.asarray(t0 + dt, dtype=np_dtype)
    grid_collapsed = bool(np.any(t_grid[1:] <= t_grid[:-1]))
    endpoint_collapsed = bool(np.any(t1 <= t0))
    midpoint_collapsed = bool(np.any((t_mid <= t0) | (t_mid >= t1)))
    if grid_collapsed or endpoint_collapsed or midpoint_collapsed:
        reasons = []
        if grid_collapsed:
            reasons.append("grid points")
        if midpoint_collapsed:
            reasons.append("RK4 midpoint stages")
        if endpoint_collapsed:
            reasons.append("RK4 endpoint stages")
        detail = ", ".join(reasons)
        raise ValueError(
            f"JAX {np_dtype} clock precision cannot resolve the requested time "
            f"schedule [{start_time}, {final_time}] with n_steps={n_steps} "
            f"(distinct {detail} collapse to identical values); "
            f"enable jax_enable_x64=True or adjust the time schedule"
        )


def _expr_contains_observable(node: Any, functions: Dict[int, Any]) -> bool:
    """Check whether a resolved expression tree references observables."""
    if not isinstance(node, dict):
        return False
    kind = node.get("kind")
    if kind == "observable_ref":
        return True
    if kind == "function_ref":
        fn_idx = node.get("symbol", {}).get("index")
        if fn_idx in functions:
            return _expr_contains_observable(
                functions[fn_idx].get("expression", {}), functions
            )
    for arg in node.get("arguments", []):
        if _expr_contains_observable(arg, functions):
            return True
    return False


def _expr_param_deps(node: Any, functions: Dict[int, Any]) -> set[int]:
    """Return parameter IDs referenced directly or via model functions."""
    deps: set[int] = set()
    if not isinstance(node, dict):
        return deps
    kind = node.get("kind")
    if kind == "parameter_ref":
        sym = node.get("symbol", {})
        if isinstance(sym, dict) and "index" in sym:
            deps.add(int(sym["index"]))
    elif kind == "function_ref":
        sym = node.get("symbol", {})
        if isinstance(sym, dict) and "index" in sym:
            fn_idx = sym["index"]
            if fn_idx in functions:
                deps |= _expr_param_deps(
                    functions[fn_idx].get("expression", {}), functions
                )
    for arg in node.get("arguments", []):
        deps |= _expr_param_deps(arg, functions)
    return deps


def _is_special_rate_law_expr(node: Any) -> bool:
    if not isinstance(node, dict) or node.get("kind") != "builtin_call":
        return False
    return node.get("builtin") in (
        "michaelis_menten",
        "mm",
        "hill",
        "Hill",
        "sat",
        "saturation",
    )


def _is_implicit_saturating_macro(node: Any, n_reactants: int) -> bool:
    """Match C++ OdeIntegrator::isImplicitSaturatingMacro."""
    if not isinstance(node, dict) or node.get("kind") != "builtin_call":
        return False
    builtin = node.get("builtin")
    nargs = len(node.get("arguments", []))
    if builtin in ("sat", "saturation"):
        return nargs == 1 or (n_reactants > 0 and 2 <= nargs <= n_reactants + 1)
    if builtin in ("michaelis_menten", "mm"):
        return nargs == 2 and n_reactants > 0
    if builtin in ("hill", "Hill"):
        return nargs in (2, 3) and n_reactants > 0
    return False


def _contains_implicit_saturating_macro(
    node: Any,
    n_reactants: int,
    functions: Optional[Dict[int, Any]] = None,
    _visiting: Optional[set[int]] = None,
    local_consumed: Optional[Dict[str, bool]] = None,
) -> bool:
    """Match C++ OdeIntegrator::containsImplicitSaturatingMacro across functions."""
    if not isinstance(node, dict):
        return False
    if _is_implicit_saturating_macro(node, n_reactants):
        return True
    kind = node.get("kind")
    if kind == "local_ref" and local_consumed is not None:
        if local_consumed.get(node.get("name", ""), False):
            return True
    if kind == "function_ref" and functions is not None:
        sym = node.get("symbol", {})
        if isinstance(sym, dict) and "index" in sym:
            fn_idx = sym["index"]
            seen = _visiting if _visiting is not None else set()
            if fn_idx in functions and fn_idx not in seen:
                if _contains_implicit_saturating_macro(
                    functions[fn_idx].get("expression", {}),
                    n_reactants,
                    functions,
                    seen | {fn_idx},
                ):
                    return True
    for arg in node.get("arguments", []):
        if _contains_implicit_saturating_macro(
            arg, n_reactants, functions, _visiting, local_consumed
        ):
            return True
    return False


def _has_special_rate_law_expr(
    node: Any,
    functions: Optional[Dict[int, Any]] = None,
    _visiting: Optional[set[int]] = None,
) -> bool:
    """Return True if expression or any referenced function uses Sat/MM/Hill."""
    if not isinstance(node, dict):
        return False
    if _is_special_rate_law_expr(node):
        return True
    if node.get("kind") == "function_ref" and functions is not None:
        sym = node.get("symbol", {})
        if isinstance(sym, dict) and "index" in sym:
            fn_idx = sym["index"]
            seen = _visiting if _visiting is not None else set()
            if fn_idx in functions and fn_idx not in seen:
                if _has_special_rate_law_expr(
                    functions[fn_idx].get("expression", {}),
                    functions,
                    seen | {fn_idx},
                ):
                    return True
    for arg in node.get("arguments", []):
        if _has_special_rate_law_expr(arg, functions, _visiting):
            return True
    return False


def _safe_div_jax(num: Any, denom: Any, dtype: Any) -> Any:
    """Divide num by denom, returning 0.0 where denom == 0.0 without NaN gradients."""
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    nonzero = denom != zero
    safe_denom = jnp.where(nonzero, denom, one)
    return jnp.where(nonzero, num / safe_denom, zero)


def _safe_mul3_jax(a: Any, b: Any, c: Any) -> Any:
    """Multiply three values in ``(min * max) * mid`` magnitude order without overflow/underflow."""
    t0, t1, t2 = a, b, c
    swap01 = lax.stop_gradient(jnp.abs(t0) > jnp.abs(t1))
    t0, t1 = jnp.where(swap01, t1, t0), jnp.where(swap01, t0, t1)
    swap12 = lax.stop_gradient(jnp.abs(t1) > jnp.abs(t2))
    t1, t2 = jnp.where(swap12, t2, t1), jnp.where(swap12, t1, t2)
    swap01 = lax.stop_gradient(jnp.abs(t0) > jnp.abs(t1))
    t0, t1 = jnp.where(swap01, t1, t0), jnp.where(swap01, t0, t1)
    return (t0 * t2) * t1


def _eval_sat_jax(Vmax: Any, Km: Any, S: Any, dtype: Any) -> Any:
    """Evaluate saturation rate ``Vmax * S / (Km + S)`` without intermediate underflow/overflow."""
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    abs_k = jnp.abs(Km)
    abs_s = jnp.abs(S)
    scale = lax.stop_gradient(jnp.maximum(abs_k, abs_s))
    pos_scale = scale > zero
    safe_scale = jnp.where(pos_scale, scale, one)
    k_hat = Km / safe_scale
    s_hat = S / safe_scale
    denom = k_hat + s_hat
    nonzero = pos_scale & (denom != zero)
    safe_denom = jnp.where(nonzero, denom, one)
    s_dom = lax.stop_gradient(abs_s >= abs_k)
    use_vm_s = lax.stop_gradient((~s_dom) & (scale <= one) & (jnp.abs(Vmax) > one))
    use_vm_div = lax.stop_gradient((~s_dom) & (scale > one) & (jnp.abs(Vmax) >= abs_s))
    res = lax.cond(
        s_dom,
        lambda: Vmax * (s_hat / safe_denom),
        lambda: lax.cond(
            use_vm_s,
            lambda: ((Vmax * S) / safe_scale) / safe_denom,
            lambda: lax.cond(
                use_vm_div,
                lambda: ((Vmax / safe_scale) * S) / safe_denom,
                lambda: (Vmax * s_hat) / safe_denom,
            ),
        ),
    )
    any_nan = jnp.isnan(Vmax) | jnp.isnan(Km) | jnp.isnan(S)
    clamped_zero = (Km >= zero) & (S < zero)
    return jnp.where(
        any_nan,
        jnp.asarray(jnp.nan, dtype=dtype),
        jnp.where(nonzero & (~clamped_zero), res, zero),
    )


def _eval_mm_tight_binding(kcat: Any, Km: Any, St: Any, Et: Any, dtype: Any) -> Any:
    """Evaluate tight-binding Michaelis-Menten rate ``kcat * C`` scale-invariantly."""
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    four = jnp.asarray(4.0, dtype=dtype)
    active = (St >= zero) & (Et >= zero)
    M = lax.stop_gradient(jnp.maximum(jnp.maximum(jnp.abs(Km), St), Et))
    pos_M = active & (M > zero)
    safe_M = jnp.where(pos_M, M, one)
    k_hat = Km / safe_M
    s_hat = St / safe_M
    e_hat = Et / safe_M
    b_hat = s_hat - k_hat - e_hat
    disc = b_hat * b_hat + four * s_hat * k_hat
    pos_disc = disc > zero
    safe_disc = jnp.where(pos_disc, disc, one)
    q_hat = jnp.where(pos_disc, jnp.sqrt(safe_disc), zero)
    sigma = s_hat + e_hat + k_hat + q_hat
    pos_sigma = pos_M & (disc >= zero) & (sigma > zero)
    safe_sigma = jnp.where(pos_sigma, sigma, one)
    lo_is_st = lax.stop_gradient(St <= Et)
    lo = jnp.where(lo_is_st, St, Et)
    hi = jnp.where(lo_is_st, Et, St)
    use_hi_div = lax.stop_gradient((safe_M <= one) | (jnp.abs(kcat) < hi))
    scaled_prod = lax.cond(
        use_hi_div,
        lambda: _safe_mul3_jax(kcat, lo, hi / safe_M),
        lambda: _safe_mul3_jax(kcat / safe_M, lo, hi),
    )
    any_nan = jnp.isnan(kcat) | jnp.isnan(Km) | jnp.isnan(St) | jnp.isnan(Et)
    return jnp.where(
        any_nan,
        jnp.asarray(jnp.nan, dtype=dtype),
        jnp.where(pos_sigma, (two / safe_sigma) * scaled_prod, zero),
    )


class _StageTime(NamedTuple):
    stage: Any
    midpoint: Any


def _eval_expr(
    node: Dict[str, Any],
    time: Any,
    params: Any,
    observables: Any,
    functions: Dict[int, Any],
    obs_id_to_idx: Dict[int, int],
    obs_name_to_idx: Dict[str, int],
    dtype: Any,
    locals_dict: Optional[Dict[str, Any]] = None,
    rxn_reactant_vals: Optional[list[Any]] = None,
    top_level_special: bool = False,
    local_counts: Optional[Dict[str, float]] = None,
    obs_id_to_name: Optional[Dict[int, str]] = None,
) -> Any:
    """Recursively evaluate a resolved expression using JAX primitives."""
    if not isinstance(node, dict):
        raise ValueError(f"Invalid expression node: {node}")
    kind = node.get("kind")
    if kind == "number":
        return jnp.asarray(node["value"], dtype=dtype)
    elif kind == "time_ref":
        return time.stage if isinstance(time, _StageTime) else time
    elif kind == "builtin_call":
        builtin = node.get("builtin")
        arg_nodes = node.get("arguments", [])

        def evaluate_arg(arg: Dict[str, Any]) -> Any:
            return _eval_expr(
                arg,
                time,
                params,
                observables,
                functions,
                obs_id_to_idx,
                obs_name_to_idx,
                dtype,
                locals_dict,
                rxn_reactant_vals=rxn_reactant_vals,
                top_level_special=False,
                local_counts=local_counts,
                obs_id_to_name=obs_id_to_name,
            )

        if builtin == "if":
            # Eager select can backpropagate through an inactive singularity
            # (for example log(0) or 1/0). BNGL conditionals are scalar and
            # lazy; normalize both results to the BNGL numeric dtype.
            predicate = _is_truthy_jax(evaluate_arg(arg_nodes[0]))
            return lax.cond(
                predicate,
                lambda: jnp.asarray(evaluate_arg(arg_nodes[1]), dtype=dtype),
                lambda: jnp.asarray(evaluate_arg(arg_nodes[2]), dtype=dtype),
            )
        args = [evaluate_arg(arg) for arg in arg_nodes]
        if builtin == "time":
            return time.stage if isinstance(time, _StageTime) else time
        elif builtin == "abs":
            return jnp.abs(args[0])
        elif builtin == "acos":
            return jnp.arccos(args[0])
        elif builtin == "acosh":
            return jnp.arccosh(args[0])
        elif builtin == "asin":
            return jnp.arcsin(args[0])
        elif builtin == "asinh":
            return jnp.arcsinh(args[0])
        elif builtin == "atan":
            return jnp.arctan(args[0])
        elif builtin == "atanh":
            return jnp.arctanh(args[0])
        elif builtin == "ceil":
            return jnp.ceil(args[0])
        elif builtin == "cos":
            return jnp.cos(args[0])
        elif builtin == "cosh":
            return jnp.cosh(args[0])
        elif builtin == "e":
            return jnp.asarray(math.e, dtype=dtype)
        elif builtin == "exp":
            return jnp.exp(args[0])
        elif builtin == "floor":
            return jnp.floor(args[0])
        elif builtin == "ln":
            return jnp.log(args[0])
        elif builtin == "log10":
            return jnp.log10(args[0])
        elif builtin == "log2":
            return jnp.log2(args[0])
        elif builtin == "max":
            if not args:
                raise ValueError("Function 'max' expects at least one argument")
            acc = args[0]
            for arg in args[1:]:
                acc = jnp.maximum(acc, arg)
            return acc
        elif builtin == "min":
            if not args:
                raise ValueError("Function 'min' expects at least one argument")
            acc = args[0]
            for arg in args[1:]:
                acc = jnp.minimum(acc, arg)
            return acc
        elif builtin == "pi":
            return jnp.asarray(math.pi, dtype=dtype)
        elif builtin == "piecewise_undefined":
            return jnp.asarray(jnp.nan, dtype=dtype)
        elif builtin == "quotient":
            a, b = args[0], args[1]
            zero = jnp.asarray(0.0, dtype=dtype)
            one = jnp.asarray(1.0, dtype=dtype)
            two = jnp.asarray(2.0, dtype=dtype)
            dividend = jnp.abs(a)
            divisor = jnp.where(b != zero, jnp.abs(b), one)
            q = jnp.trunc(dividend / divisor)
            digits = jnp.finfo(dtype).nmant + 1
            small = q <= jnp.asarray(2**digits, dtype=dtype)
            _, exponent = jnp.frexp(q)
            shift = jnp.where(small | ~jnp.isfinite(q), 0, exponent - digits)
            step = jnp.ldexp(one, shift)
            stride = jnp.ldexp(divisor, shift)
            residue = jnp.fmod(dividend, two * stride)
            odd = jnp.fmod(q / step, two) != zero
            # Below the precision limit the exact quotient's parity detects
            # an integer overshoot. Above it, only an odd rounded result can
            # fall to its even predecessor when truncation lands on a tie.
            offset = residue - stride / two
            correct = jnp.where(
                small,
                odd != (residue >= divisor),
                odd & (offset >= zero) & (offset < divisor),
            )
            magnitude = jnp.where(jnp.isfinite(q) & correct, q - step, q)
            signed = jnp.where(jnp.signbit(a) != jnp.signbit(b), -magnitude, magnitude)
            return jnp.where(
                jnp.isfinite(a) & (b != zero), signed, jnp.asarray(jnp.nan, dtype=dtype)
            )
        elif builtin == "rem":
            a, b = args[0], args[1]
            zero = jnp.asarray(0.0, dtype=dtype)
            one = jnp.asarray(1.0, dtype=dtype)
            valid = jnp.isfinite(a) & jnp.isfinite(b) & (b != zero)
            return jnp.where(
                valid,
                jnp.fmod(a, jnp.where(valid, b, one)),
                jnp.asarray(jnp.nan, dtype=dtype),
            )
        elif builtin == "rint":
            if len(args) != 1:
                raise ValueError(f"Function 'rint' expects 1 argument, got {len(args)}")
            # Match canonical BNG2 / C++ Expression.cpp exact round-half-up semantics
            # without IEEE-754 double-rounding at 0.5 - 2^-p or odd integers in [2^(p-1), 2^p).
            x = args[0]
            fl = jnp.floor(x)
            half = jnp.asarray(0.5, dtype=dtype)
            one = jnp.asarray(1.0, dtype=dtype)
            return jnp.where(
                jnp.isfinite(x), jnp.where((x - fl) >= half, fl + one, fl), x
            )
        elif builtin == "sign":
            return jnp.sign(args[0])
        elif builtin == "sin":
            return jnp.sin(args[0])
        elif builtin == "sinh":
            return jnp.sinh(args[0])
        elif builtin == "sqrt":
            return jnp.sqrt(args[0])
        elif builtin == "tan":
            return jnp.tan(args[0])
        elif builtin == "tanh":
            return jnp.tanh(args[0])
        elif builtin in ("michaelis_menten", "mm"):
            if len(args) == 4:
                kcat, Km, St, Et = args[0], args[1], args[2], args[3]
                return _eval_mm_tight_binding(kcat, Km, St, Et, dtype)
            elif len(args) == 3:
                Vmax, Km, S = args[0], args[1], args[2]
                zero = jnp.asarray(0.0, dtype=dtype)
                any_nan = jnp.isnan(Vmax) | jnp.isnan(Km) | jnp.isnan(S)
                return jnp.where(
                    any_nan,
                    jnp.asarray(jnp.nan, dtype=dtype),
                    jnp.where(
                        Km == zero,
                        jnp.where(S > zero, Vmax, zero),
                        _eval_sat_jax(Vmax, Km, S, dtype),
                    ),
                )
            elif len(args) == 2 and rxn_reactant_vals:
                kcat, Km = args[0], args[1]
                if len(rxn_reactant_vals) >= 2:
                    St = rxn_reactant_vals[0]
                    Et = rxn_reactant_vals[1]
                    for extra_enzyme in rxn_reactant_vals[2:]:
                        Et = Et + extra_enzyme
                    return _eval_mm_tight_binding(kcat, Km, St, Et, dtype)
                S = rxn_reactant_vals[0]
                return _eval_sat_jax(kcat, Km, S, dtype)
            else:
                raise ValueError(
                    "michaelis_menten requires at least 2 arguments with substrate"
                )
        elif builtin in ("hill", "Hill"):

            def _eval_hill(Vmax, Kh, n, S):
                zero = jnp.asarray(0.0, dtype=dtype)
                half = jnp.asarray(0.5, dtype=dtype)
                one = jnp.asarray(1.0, dtype=dtype)
                s_pos = S > zero
                kh_pos = Kh > zero
                kh_nonneg = Kh >= zero
                kh_zero = Kh == zero
                kh_neg = Kh < zero
                safe_S = jnp.where(s_pos, S, one)
                safe_Kh = jnp.where(kh_pos, Kh, one)
                log_ratio = n * (jnp.log(safe_S) - jnp.log(safe_Kh))
                # When Kh <= S and Kh >= 0 and n > 0, use direct ratio 1 / (1 + (Kh/S)^n)
                # so d/dKh stays accurate at Kh = 0 (for n = 1) and very small Kh > 0
                # (where sigmoid(log_ratio) saturates to 1.0 and loses its derivative).
                # When Kh > S (log_ratio < 0), compute in log-space via
                # sign(Vmax) * exp(log(|Vmax|) - softplus(-log_ratio)) so large Vmax
                # multiplied by tiny sigmoid(log_ratio) does not prematurely underflow.
                use_direct_ratio = s_pos & kh_nonneg & (Kh <= S) & (n > zero)
                safe_ratio = jnp.where(use_direct_ratio, Kh / safe_S, zero)
                direct_ratio_val = Vmax / (one + _safe_pow_jax(safe_ratio, n))

                vmax_nonzero = Vmax != zero
                safe_abs_vmax = jnp.where(vmax_nonzero, jnp.abs(Vmax), one)
                log_space_val = jnp.where(
                    vmax_nonzero,
                    jnp.sign(Vmax)
                    * jnp.exp(jnp.log(safe_abs_vmax) - jax.nn.softplus(-log_ratio)),
                    zero,
                )
                use_log_space = kh_pos & (log_ratio < jnp.asarray(-20.0, dtype=dtype))
                # sigmoid(0) == 0.5 exactly, preserving d/dn at n == 0.
                pos_kh_val = jnp.where(
                    use_direct_ratio,
                    direct_ratio_val,
                    jnp.where(
                        use_log_space, log_space_val, Vmax * jax.nn.sigmoid(log_ratio)
                    ),
                )
                zero_kh_val = jnp.where(
                    n > zero,
                    jnp.where(use_direct_ratio, direct_ratio_val, Vmax),
                    jnp.where(n == zero, half * Vmax, zero),
                )
                # Kh < 0: work in log-ratio space for integer exponents to avoid
                # S**n / Kh**n overflow/underflow; non-integer exponents yield NaN.
                two = jnp.asarray(2.0, dtype=dtype)
                abs_kh_neg = jnp.where(kh_neg, -Kh, one)
                neg_log_ratio = n * (jnp.log(safe_S) - jnp.log(abs_kh_neg))
                is_int_n = jnp.isfinite(n) & (jnp.trunc(n) == n)
                abs_n = jnp.abs(n)
                even_threshold = jnp.asarray(
                    2 ** (jnp.finfo(dtype).nmant + 1), dtype=dtype
                )
                is_even_n = (abs_n >= even_threshold) | (jnp.fmod(abs_n, two) == zero)
                neg_even_val = Vmax * jax.nn.sigmoid(neg_log_ratio)
                pos_lr = neg_log_ratio > zero
                neg_lr = neg_log_ratio < zero
                safe_pos_lr = jnp.where(pos_lr, neg_log_ratio, one)
                safe_neg_lr = jnp.where(neg_lr, neg_log_ratio, -one)
                neg_odd_val = jnp.where(
                    pos_lr,
                    -Vmax / jnp.expm1(-safe_pos_lr),
                    jnp.where(
                        neg_lr,
                        Vmax * (jnp.exp(safe_neg_lr) / jnp.expm1(safe_neg_lr)),
                        zero,
                    ),
                )
                neg_kh_val = jnp.where(
                    is_int_n,
                    jnp.where(
                        n == zero,
                        half * Vmax,
                        jnp.where(is_even_n, neg_even_val, neg_odd_val),
                    ),
                    jnp.asarray(jnp.nan, dtype=dtype),
                )
                val = jnp.where(
                    kh_pos, pos_kh_val, jnp.where(kh_zero, zero_kh_val, neg_kh_val)
                )
                # At S == 0 with n == 1 and Kh > 0, Hill(Vmax, Kh, 1, S) = Vmax*S/(Kh+S)
                # has smooth right-hand derivative Vmax/Kh; evaluate via _eval_sat_jax
                # without disturbing d/dn when S > 0.
                at_zero_n1 = (S == zero) & (n == one) & kh_pos
                sat_at_zero = _eval_sat_jax(
                    Vmax,
                    jnp.where(at_zero_n1, Kh, one),
                    jnp.where(at_zero_n1, S, zero),
                    dtype,
                )
                any_nan = jnp.isnan(Vmax) | jnp.isnan(Kh) | jnp.isnan(n) | jnp.isnan(S)
                return jnp.where(
                    any_nan,
                    jnp.asarray(jnp.nan, dtype=dtype),
                    jnp.where(s_pos, val, jnp.where(at_zero_n1, sat_at_zero, zero)),
                )

            if len(args) >= 4:
                return _eval_hill(args[0], args[1], args[2], args[3])
            elif len(args) in (2, 3) and rxn_reactant_vals:
                Vmax = args[0]
                Kh = args[1]
                n = args[2] if len(args) >= 3 else jnp.asarray(1.0, dtype=dtype)
                S = rxn_reactant_vals[0]
                val = _eval_hill(Vmax, Kh, n, S)
                for extra_r in rxn_reactant_vals[1:]:
                    val = val * extra_r
                return val
            else:
                raise ValueError(
                    "Hill function requires 3 arguments (with reactant) or 4 arguments"
                )
        elif builtin in ("sat", "saturation"):
            if len(args) == 1:
                return args[0]
            elif len(args) == 2 and rxn_reactant_vals:
                k_val, Km = args[0], args[1]
                S = rxn_reactant_vals[0]
                val = _eval_sat_jax(k_val, Km, S, dtype)
                for extra_r in rxn_reactant_vals[1:]:
                    val = val * extra_r
                return val
            elif len(args) >= 3:
                if (
                    rxn_reactant_vals is not None
                    and len(rxn_reactant_vals) >= 2
                    and (len(args) - 1) <= len(rxn_reactant_vals)
                ):
                    n_denom = min(len(args) - 1, len(rxn_reactant_vals))
                    S0 = rxn_reactant_vals[0]
                    val = _eval_sat_jax(args[0], args[1], S0, dtype)
                    for ri in range(1, n_denom):
                        Si = rxn_reactant_vals[ri]
                        val = val * _eval_sat_jax(
                            jnp.asarray(1.0, dtype=dtype), args[ri + 1], Si, dtype
                        )
                    for ri in range(n_denom, len(rxn_reactant_vals)):
                        val = val * rxn_reactant_vals[ri]
                    return val
                Vmax, Km, S = args[0], args[1], args[2]
                return _eval_sat_jax(Vmax, Km, S, dtype)
            else:
                raise ValueError(
                    "saturation requires at least 2 arguments (with reactant) or 3 arguments"
                )
        else:
            raise NotImplementedError(
                f"JAX ODE does not support builtin function '{builtin}'"
            )
    elif kind == "parameter_ref":
        idx = node["symbol"]["index"]
        return params[idx]
    elif kind == "observable_ref":
        obs_arg_nodes = node.get("arguments", [])
        obs_name = node.get("name")
        if obs_name is None and obs_id_to_name is not None:
            sym = node.get("symbol")
            if isinstance(sym, dict) and sym.get("index") in obs_id_to_name:
                obs_name = obs_id_to_name[sym["index"]]
        if obs_arg_nodes and local_counts is not None and obs_name is not None:
            arg0 = _eval_expr(
                obs_arg_nodes[0],
                time,
                params,
                observables,
                functions,
                obs_id_to_idx,
                obs_name_to_idx,
                dtype,
                locals_dict,
                rxn_reactant_vals=rxn_reactant_vals,
                local_counts=local_counts,
                obs_id_to_name=obs_id_to_name,
            )
            scope_name = (
                arg0[1]
                if isinstance(arg0, tuple)
                and len(arg0) == 2
                and arg0[0] == "__bng_local_scope__"
                else obs_arg_nodes[0].get("name")
            )
            if isinstance(scope_name, str) and scope_name:
                scoped_key = f"{scope_name}::{obs_name}"
                if scoped_key in local_counts:
                    return jnp.asarray(local_counts[scoped_key], dtype=dtype)
            if obs_name in local_counts:
                return jnp.asarray(local_counts[obs_name], dtype=dtype)
        g_idx = None
        if "symbol" in node and isinstance(node["symbol"], dict):
            sym_idx = node["symbol"].get("index")
            if sym_idx in obs_id_to_idx:
                g_idx = obs_id_to_idx[sym_idx]
        if g_idx is None and obs_name is not None:
            g_idx = obs_name_to_idx.get(obs_name)
        if g_idx is None:
            raise NotImplementedError(
                f"Observable '{node.get('name', node)}' not found in compiled groups"
            )
        return observables[g_idx]
    elif kind == "local_ref":
        name = node.get("name")
        if locals_dict is not None and name in locals_dict:
            return locals_dict[name]
        raise NotImplementedError(f"Local reference '{name}' not found in local scope")
    elif kind == "function_ref":
        idx = node["symbol"]["index"]
        if idx in functions:
            fn = functions[idx]
            call_args = [
                _eval_expr(
                    arg,
                    time,
                    params,
                    observables,
                    functions,
                    obs_id_to_idx,
                    obs_name_to_idx,
                    dtype,
                    locals_dict,
                    rxn_reactant_vals=rxn_reactant_vals,
                    local_counts=local_counts,
                    obs_id_to_name=obs_id_to_name,
                )
                for arg in node.get("arguments", [])
            ]
            fn_param_names = fn.get("arguments", [])
            if call_args and fn_param_names:
                new_locals = dict(locals_dict) if locals_dict else {}
                for p_name, p_val in zip(fn_param_names, call_args):
                    new_locals[p_name] = p_val
            else:
                new_locals = locals_dict
            return _eval_expr(
                fn["expression"],
                time,
                params,
                observables,
                functions,
                obs_id_to_idx,
                obs_name_to_idx,
                dtype,
                new_locals,
                rxn_reactant_vals=rxn_reactant_vals,
                local_counts=local_counts,
                obs_id_to_name=obs_id_to_name,
            )
        raise NotImplementedError(f"Function index {idx} not found in model functions")
    elif kind == "unary":
        op = node.get("operator")
        arg = _eval_expr(
            node["arguments"][0],
            time,
            params,
            observables,
            functions,
            obs_id_to_idx,
            obs_name_to_idx,
            dtype,
            locals_dict,
            rxn_reactant_vals=rxn_reactant_vals,
            local_counts=local_counts,
            obs_id_to_name=obs_id_to_name,
        )
        if op == "plus":
            return +arg
        elif op == "negate":
            return -arg
        elif op == "not":
            return jnp.asarray(~_is_truthy_jax(arg), dtype=dtype)
        else:
            raise NotImplementedError(f"JAX ODE does not support unary operator '{op}'")
    elif kind == "binary":
        op = node.get("operator")
        left = _eval_expr(
            node["arguments"][0],
            time,
            params,
            observables,
            functions,
            obs_id_to_idx,
            obs_name_to_idx,
            dtype,
            locals_dict,
            rxn_reactant_vals=rxn_reactant_vals,
            local_counts=local_counts,
            obs_id_to_name=obs_id_to_name,
        )

        def _eval_right() -> Any:
            return _eval_expr(
                node["arguments"][1],
                time,
                params,
                observables,
                functions,
                obs_id_to_idx,
                obs_name_to_idx,
                dtype,
                locals_dict,
                rxn_reactant_vals=rxn_reactant_vals,
                local_counts=local_counts,
                obs_id_to_name=obs_id_to_name,
            )

        if op == "and":
            return lax.cond(
                _is_truthy_jax(left),
                lambda: jnp.asarray(_is_truthy_jax(_eval_right()), dtype=dtype),
                lambda: jnp.asarray(0.0, dtype=dtype),
            )
        if op == "or":
            return lax.cond(
                _is_truthy_jax(left),
                lambda: jnp.asarray(1.0, dtype=dtype),
                lambda: jnp.asarray(_is_truthy_jax(_eval_right()), dtype=dtype),
            )
        right = _eval_right()
        if op == "add":
            return left + right
        elif op == "subtract":
            return left - right
        elif op == "multiply":
            return left * right
        elif op == "divide":
            return left / right
        elif op == "modulo":
            return jnp.fmod(left, right)
        elif op == "power":
            return _safe_pow_jax(left, right)
        elif op == "less":
            return jnp.asarray(left < right, dtype=dtype)
        elif op == "less_equal":
            return jnp.asarray(left <= right, dtype=dtype)
        elif op == "greater":
            return jnp.asarray(left > right, dtype=dtype)
        elif op == "greater_equal":
            return jnp.asarray(left >= right, dtype=dtype)
        elif op == "equal":
            return jnp.asarray(left == right, dtype=dtype)
        elif op == "not_equal":
            return jnp.asarray(left != right, dtype=dtype)
        elif op == "xor":
            return jnp.asarray(
                _is_truthy_jax(left) ^ _is_truthy_jax(right), dtype=dtype
            )
        else:
            raise NotImplementedError(
                f"JAX ODE does not support binary operator '{op}'"
            )
    elif kind == "table_function":
        xs_raw = list(node.get("x") or [])
        ys_raw = list(node.get("y") or [])
        if not xs_raw and node.get("file"):
            xs_raw, ys_raw = _load_tfun_file(str(node["file"]), None)
        if not xs_raw or len(xs_raw) != len(ys_raw):
            raise ValueError(
                "JAX ODE TFUN table must have non-empty equal-length x and y arrays"
            )
        args = node.get("arguments") or []
        # Nudging an endpoint by one ULP can still round back onto the
        # jump after scaling or translation. Sample the open segment instead.
        if isinstance(time, _StageTime) and node.get("_affine_step_clock"):
            time = time.midpoint
        if args:
            counter = _eval_expr(
                args[0],
                time,
                params,
                observables,
                functions,
                obs_id_to_idx,
                obs_name_to_idx,
                dtype,
                locals_dict,
                rxn_reactant_vals=rxn_reactant_vals,
                local_counts=local_counts,
                obs_id_to_name=obs_id_to_name,
            )
        else:
            counter = jnp.asarray(
                time.stage if isinstance(time, _StageTime) else time, dtype=dtype
            )
        xs = jnp.asarray(xs_raw, dtype=dtype)
        ys = jnp.asarray(ys_raw, dtype=dtype)
        method = str(node.get("method") or "linear").strip().lower()
        if method in ("", "linear"):
            return jnp.interp(counter, xs, ys)
        if method == "step":
            idx = jnp.clip(
                jnp.searchsorted(xs, counter, side="right") - 1, 0, xs.shape[0] - 1
            )
            return ys[idx]
        raise NotImplementedError(
            f"JAX ODE does not support TFUN interpolation method '{method}'"
        )
    else:
        raise NotImplementedError(f"JAX ODE does not support expression kind '{kind}'")


def _eval_compound_implicit_rate(
    node: Dict[str, Any],
    time: Any,
    params: Any,
    observables: Any,
    functions: Dict[int, Any],
    obs_id_to_idx: Dict[int, int],
    obs_name_to_idx: Dict[str, int],
    dtype: Any,
    rxn_reactant_vals: list[Any],
    mass_action_factor: Any,
    locals_dict: Optional[Dict[str, Any]] = None,
    local_consumed: Optional[Dict[str, bool]] = None,
    local_counts: Optional[Dict[str, float]] = None,
    obs_id_to_name: Optional[Dict[int, str]] = None,
) -> tuple[Any, bool]:
    """Evaluate a compound rate expression containing implicit-reactant Sat/MM/Hill.

    Mirrors C++ OdeIntegrator::lowerCompound so non-macro additive/conditional
    terms retain full reactant mass-action scaling while implicit macros supply
    their own reactant scaling.
    """
    n_reactants = len(rxn_reactant_vals)

    def _eval_plain(sub: Dict[str, Any]) -> Any:
        return _eval_expr(
            sub,
            time,
            params,
            observables,
            functions,
            obs_id_to_idx,
            obs_name_to_idx,
            dtype,
            locals_dict=locals_dict,
            rxn_reactant_vals=None,
            top_level_special=False,
            local_counts=local_counts,
            obs_id_to_name=obs_id_to_name,
        )

    if not _contains_implicit_saturating_macro(
        node, n_reactants, functions, local_consumed=local_consumed
    ):
        return _eval_plain(node), False

    if _is_implicit_saturating_macro(node, n_reactants):
        val = _eval_expr(
            node,
            time,
            params,
            observables,
            functions,
            obs_id_to_idx,
            obs_name_to_idx,
            dtype,
            locals_dict=locals_dict,
            rxn_reactant_vals=rxn_reactant_vals,
            top_level_special=True,
            local_counts=local_counts,
            obs_id_to_name=obs_id_to_name,
        )
        return val, True

    kind = node.get("kind")
    if kind == "local_ref":
        name = node.get("name", "")
        if locals_dict is not None and name in locals_dict:
            return locals_dict[name], bool(
                local_consumed is not None and local_consumed.get(name, False)
            )
        raise NotImplementedError(f"Local reference '{name}' not found in local scope")

    if kind == "function_ref":
        idx = node["symbol"]["index"]
        if idx not in functions:
            raise NotImplementedError(
                f"Function index {idx} not found in model functions"
            )
        fn = functions[idx]
        arg_nodes = node.get("arguments", [])
        fn_param_names = fn.get("arguments", [])
        new_locals = dict(locals_dict) if locals_dict else {}
        new_local_consumed = dict(local_consumed) if local_consumed else {}
        for p_name, arg_node in zip(fn_param_names, arg_nodes):
            arg_val, arg_cons = _eval_compound_implicit_rate(
                arg_node,
                time,
                params,
                observables,
                functions,
                obs_id_to_idx,
                obs_name_to_idx,
                dtype,
                rxn_reactant_vals,
                mass_action_factor,
                locals_dict=locals_dict,
                local_consumed=local_consumed,
                local_counts=local_counts,
                obs_id_to_name=obs_id_to_name,
            )
            new_locals[p_name] = arg_val
            new_local_consumed[p_name] = arg_cons
        return _eval_compound_implicit_rate(
            fn["expression"],
            time,
            params,
            observables,
            functions,
            obs_id_to_idx,
            obs_name_to_idx,
            dtype,
            rxn_reactant_vals,
            mass_action_factor,
            locals_dict=new_locals,
            local_consumed=new_local_consumed,
            local_counts=local_counts,
            obs_id_to_name=obs_id_to_name,
        )

    if kind == "unary":
        op = node.get("operator")
        if op in ("plus", "negate"):
            val, consumed = _eval_compound_implicit_rate(
                node["arguments"][0],
                time,
                params,
                observables,
                functions,
                obs_id_to_idx,
                obs_name_to_idx,
                dtype,
                rxn_reactant_vals,
                mass_action_factor,
                locals_dict=locals_dict,
                local_consumed=local_consumed,
                local_counts=local_counts,
                obs_id_to_name=obs_id_to_name,
            )
            return (+val if op == "plus" else -val), consumed

    if kind == "binary":
        op = node.get("operator")
        lhs_node, rhs_node = node["arguments"][0], node["arguments"][1]
        lhs_macro = _contains_implicit_saturating_macro(
            lhs_node, n_reactants, functions, local_consumed=local_consumed
        )
        rhs_macro = _contains_implicit_saturating_macro(
            rhs_node, n_reactants, functions, local_consumed=local_consumed
        )
        if op == "multiply":
            if lhs_macro and not rhs_macro:
                lv, lc = _eval_compound_implicit_rate(
                    lhs_node,
                    time,
                    params,
                    observables,
                    functions,
                    obs_id_to_idx,
                    obs_name_to_idx,
                    dtype,
                    rxn_reactant_vals,
                    mass_action_factor,
                    locals_dict=locals_dict,
                    local_consumed=local_consumed,
                    local_counts=local_counts,
                    obs_id_to_name=obs_id_to_name,
                )
                return lv * _eval_plain(rhs_node), lc
            if rhs_macro and not lhs_macro:
                rv, rc = _eval_compound_implicit_rate(
                    rhs_node,
                    time,
                    params,
                    observables,
                    functions,
                    obs_id_to_idx,
                    obs_name_to_idx,
                    dtype,
                    rxn_reactant_vals,
                    mass_action_factor,
                    locals_dict=locals_dict,
                    local_consumed=local_consumed,
                    local_counts=local_counts,
                    obs_id_to_name=obs_id_to_name,
                )
                return _eval_plain(lhs_node) * rv, rc
            raise ValueError(
                "Unsupported product of multiple implicit-reactant Sat/MM/Hill expressions"
            )
        if op == "divide":
            if lhs_macro and not rhs_macro:
                lv, lc = _eval_compound_implicit_rate(
                    lhs_node,
                    time,
                    params,
                    observables,
                    functions,
                    obs_id_to_idx,
                    obs_name_to_idx,
                    dtype,
                    rxn_reactant_vals,
                    mass_action_factor,
                    locals_dict=locals_dict,
                    local_consumed=local_consumed,
                    local_counts=local_counts,
                    obs_id_to_name=obs_id_to_name,
                )
                return lv / _eval_plain(rhs_node), lc
            raise ValueError(
                "Unsupported implicit-reactant Sat/MM/Hill expression in divisor"
            )
        if op in ("add", "subtract"):
            lv, lc = _eval_compound_implicit_rate(
                lhs_node,
                time,
                params,
                observables,
                functions,
                obs_id_to_idx,
                obs_name_to_idx,
                dtype,
                rxn_reactant_vals,
                mass_action_factor,
                locals_dict=locals_dict,
                local_consumed=local_consumed,
                local_counts=local_counts,
                obs_id_to_name=obs_id_to_name,
            )
            rv, rc = _eval_compound_implicit_rate(
                rhs_node,
                time,
                params,
                observables,
                functions,
                obs_id_to_idx,
                obs_name_to_idx,
                dtype,
                rxn_reactant_vals,
                mass_action_factor,
                locals_dict=locals_dict,
                local_consumed=local_consumed,
                local_counts=local_counts,
                obs_id_to_name=obs_id_to_name,
            )
            if not lc:
                lv = lv * mass_action_factor
            if not rc:
                rv = rv * mass_action_factor
            return (lv + rv if op == "add" else lv - rv), True

    if kind == "builtin_call" and node.get("builtin") == "if":
        arg_nodes = node.get("arguments", [])
        if len(arg_nodes) == 3 and not _contains_implicit_saturating_macro(
            arg_nodes[0], n_reactants, functions, local_consumed=local_consumed
        ):
            predicate = _is_truthy_jax(_eval_plain(arg_nodes[0]))

            def _eval_branch(branch_node: Dict[str, Any]) -> Any:
                bval, bcons = _eval_compound_implicit_rate(
                    branch_node,
                    time,
                    params,
                    observables,
                    functions,
                    obs_id_to_idx,
                    obs_name_to_idx,
                    dtype,
                    rxn_reactant_vals,
                    mass_action_factor,
                    locals_dict=locals_dict,
                    local_consumed=local_consumed,
                    local_counts=local_counts,
                    obs_id_to_name=obs_id_to_name,
                )
                if not bcons:
                    bval = bval * mass_action_factor
                return jnp.asarray(bval, dtype=dtype)

            return (
                lax.cond(
                    predicate,
                    lambda: _eval_branch(arg_nodes[1]),
                    lambda: _eval_branch(arg_nodes[2]),
                ),
                True,
            )

    raise ValueError(
        "Unsupported compound rate expression containing implicit-reactant Sat/MM/Hill"
    )


def _compile_mass_action_rhs(
    data: Dict[str, Any], custom_rate_constants: Optional[Any] = None
) -> Callable:
    """Build a JIT-compiled RHS from native ODE compiler output."""
    initial_state_native = np.asarray(data["initial_state"], dtype=np.float64)
    initial_state = _as_jax_float(
        initial_state_native, "initial species amounts", jnp.asarray(0.0).dtype
    )
    n_species = initial_state.shape[0]
    rate_constants = np.asarray(data["rate_constants"], dtype=np.float64)
    if not np.all(np.isfinite(rate_constants)):
        raise ValueError("JAX ODE requires finite mass-action rate constants")

    reactant_offsets = np.asarray(data["reactant_offsets"], dtype=np.int64)
    reactant_species = np.asarray(data["reactant_species"], dtype=np.int32)
    product_offsets = np.asarray(data["product_offsets"], dtype=np.int64)
    product_species = np.asarray(data["product_species"], dtype=np.int32)
    absolute_flux = np.asarray(data["absolute_flux"], dtype=bool)
    n_reactions = rate_constants.size

    reactant_counts = np.diff(reactant_offsets)
    max_reactants = max(1, int(reactant_counts.max(initial=0)))
    padded_reactants = np.zeros((n_reactions, max_reactants), dtype=np.int32)
    reactant_mask = np.zeros((n_reactions, max_reactants), dtype=bool)
    change_species = []
    change_reactions = []
    change_stoichiometry = []

    for reaction_index in range(n_reactions):
        start, end = reactant_offsets[reaction_index : reaction_index + 2]
        reactants = reactant_species[start:end]
        count = end - start
        if count:
            padded_reactants[reaction_index, :count] = reactants
            reactant_mask[reaction_index, :count] = True

        product_start, product_end = product_offsets[
            reaction_index : reaction_index + 2
        ]
        products = product_species[product_start:product_end]
        net_stoichiometry = {}
        for species_index in reactants:
            net_stoichiometry[species_index] = (
                net_stoichiometry.get(species_index, 0) - 1
            )
        for species_index in products:
            net_stoichiometry[species_index] = (
                net_stoichiometry.get(species_index, 0) + 1
            )
        for species_index, coefficient in net_stoichiometry.items():
            if coefficient:
                change_species.append(species_index)
                change_reactions.append(reaction_index)
                change_stoichiometry.append(coefficient)

    if custom_rate_constants is not None:
        rate_constants_jax = _as_jax_override(
            custom_rate_constants, "rate_constants", initial_state.dtype, (n_reactions,)
        )
    else:
        rate_constants_jax = _as_jax_float(
            rate_constants, "mass-action rate constants", initial_state.dtype
        )
    reactants_jax = jnp.asarray(padded_reactants)
    reactant_mask_jax = jnp.asarray(reactant_mask)
    absolute_flux_jax = jnp.asarray(absolute_flux)
    clamped_mask = jnp.asarray(data["fixed" + "_species"], dtype=bool)
    change_species_jax = jnp.asarray(change_species, dtype=jnp.int32)
    change_reactions_jax = jnp.asarray(change_reactions, dtype=jnp.int32)
    change_stoichiometry_jax = jnp.asarray(
        change_stoichiometry, dtype=initial_state.dtype
    )

    _rhs_jit = (
        functools.partial(jit, device=_execution_device())
        if _execution_device() is not None
        else jit
    )

    @_rhs_jit
    def rhs(time: float, state: jax.Array) -> jax.Array:
        if state.ndim != 1 or state.shape[0] != n_species:
            raise ValueError("state length must match generated network species count")

        if n_species == 0:
            reactant_values = jnp.ones(reactant_mask_jax.shape, dtype=state.dtype)
        else:
            reactant_values = jnp.where(
                reactant_mask_jax,
                state[reactants_jax],
                jnp.ones((), dtype=state.dtype),
            )
        mass_action_factors = jnp.prod(reactant_values, axis=1)
        fluxes = rate_constants_jax * jnp.where(
            absolute_flux_jax,
            jnp.ones_like(mass_action_factors),
            mass_action_factors,
        )
        if n_species == 0 or not change_species:
            return jnp.zeros((n_species,), dtype=state.dtype)
        derivative = (
            jnp.zeros((n_species,), dtype=state.dtype)
            .at[change_species_jax]
            .add(change_stoichiometry_jax * fluxes[change_reactions_jax])
        )
        return jnp.where(clamped_mask, 0.0, derivative)

    return rhs


def _dynamic_param_order(
    snapshot: Dict[str, Any],
    custom_parameters: Optional[Any],
) -> list[int]:
    """Return topologically ordered parameter IDs that must be evaluated at each RHS time."""
    if custom_parameters is not None and not isinstance(custom_parameters, dict):
        if _dynamic_param_order(snapshot, None):
            raise ValueError(
                "Positional 'parameters' overrides cannot be used on models with "
                "time- or observable-dependent parameters; pass a dict override instead"
            )
        return []
    param_defs = snapshot.get("parameters", [])
    if not param_defs:
        return []
    param_by_id = {int(p.get("id", i)): p for i, p in enumerate(param_defs)}
    param_name_to_idx = {
        p["name"]: int(p.get("id", i)) for i, p in enumerate(param_defs)
    }
    functions_by_id = {f["id"]: f for f in snapshot.get("functions", []) if "id" in f}

    overridden_ids: set[int] = set()
    if isinstance(custom_parameters, dict):
        for k in custom_parameters:
            if isinstance(k, int) and not isinstance(k, bool) and k in param_by_id:
                overridden_ids.add(k)
            elif isinstance(k, str) and k in param_name_to_idx:
                overridden_ids.add(param_name_to_idx[k])

    direct_deps: Dict[int, set[int]] = {}
    for pid, pdef in param_by_id.items():
        if pid in overridden_ids:
            direct_deps[pid] = set()
        else:
            direct_deps[pid] = _expr_param_deps(pdef.get("expression"), functions_by_id)

    topo_order: list[int] = []
    visit_state: Dict[int, int] = {}

    def _dfs(pid: int) -> None:
        if visit_state.get(pid, 0) != 0:
            return
        visit_state[pid] = 1
        for dep in direct_deps.get(pid, ()):
            if dep in param_by_id:
                _dfs(dep)
        visit_state[pid] = 2
        topo_order.append(pid)

    for pid in sorted(param_by_id):
        _dfs(pid)

    dynamic_ids: set[int] = set()
    for pid in topo_order:
        if pid in overridden_ids:
            continue
        expr = param_by_id[pid].get("expression")
        if expr is None:
            continue
        if (
            _expr_contains_time_ref(expr, functions_by_id, {})
            or _expr_contains_observable(expr, functions_by_id)
            or any(dep in dynamic_ids for dep in direct_deps.get(pid, ()))
        ):
            dynamic_ids.add(pid)

    return [pid for pid in topo_order if pid in dynamic_ids]


def _resolve_params_jax(
    snapshot: Dict[str, Any],
    custom_parameters: Optional[Any],
    dtype: Any,
    n_groups: int = 0,
    obs_id_to_idx: Optional[Dict[int, int]] = None,
    obs_name_to_idx: Optional[Dict[str, int]] = None,
) -> jax.Array:
    """Resolve model parameters to a differentiable JAX vector respecting dependencies."""
    param_defs = snapshot.get("parameters", [])
    param_name_to_idx = {p["name"]: p.get("id", i) for i, p in enumerate(param_defs)}
    functions_by_id = {f["id"]: f for f in snapshot.get("functions", []) if "id" in f}
    obs_id_map = obs_id_to_idx or {}
    obs_name_map = obs_name_to_idx or {}

    if custom_parameters is None:
        param_list = [p.get("constant_value", 0.0) for p in param_defs]
        return _as_jax_float(param_list, "parameters", dtype)

    n_params = (
        max((int(p.get("id", i)) for i, p in enumerate(param_defs)), default=-1) + 1
    )
    if not isinstance(custom_parameters, dict):
        return _as_jax_override(custom_parameters, "parameters", dtype, (n_params,))
    param_by_id = {int(p.get("id", i)): p for i, p in enumerate(param_defs)}
    overridden_ids: Dict[int, Any] = {}
    for k, v in custom_parameters.items():
        if isinstance(k, int) and not isinstance(k, bool):
            if k not in param_by_id:
                raise ValueError(f"Unknown parameter index: {k}")
            overridden_ids[k] = v
        elif isinstance(k, str) and k in param_name_to_idx:
            overridden_ids[param_name_to_idx[k]] = v
        else:
            raise ValueError(f"Unknown parameter name: {k!r}")
    direct_deps: Dict[int, set[int]] = {}
    for pid, pdef in param_by_id.items():
        if pid in overridden_ids:
            direct_deps[pid] = set()
        else:
            direct_deps[pid] = _expr_param_deps(pdef.get("expression"), functions_by_id)

    topo_order: list[int] = []
    visit_state: Dict[int, int] = {}

    def _dfs_param(pid: int) -> None:
        st = visit_state.get(pid, 0)
        if st != 0:
            return
        visit_state[pid] = 1
        for dep in direct_deps.get(pid, ()):
            if dep in param_by_id:
                _dfs_param(dep)
        visit_state[pid] = 2
        topo_order.append(pid)

    for pid in sorted(param_by_id):
        _dfs_param(pid)

    depends_on_override: set[int] = set(overridden_ids)
    for pid in topo_order:
        if pid in overridden_ids:
            continue
        if any(dep in depends_on_override for dep in direct_deps.get(pid, ())):
            depends_on_override.add(pid)

    evaluated_params: list[Any] = [
        jnp.asarray(0.0, dtype=dtype) for _ in range(n_params)
    ]
    zero_time = jnp.asarray(0.0, dtype=dtype)
    empty_obs = jnp.zeros((n_groups,), dtype=dtype)
    for pid in topo_order:
        if pid in overridden_ids:
            evaluated_params[pid] = _as_jax_override(
                overridden_ids[pid],
                f"parameter {param_by_id[pid]['name']!r}",
                dtype,
                (),
            )
        elif pid in depends_on_override and param_by_id[pid].get("expression"):
            evaluated_params[pid] = jnp.asarray(
                _eval_expr(
                    param_by_id[pid]["expression"],
                    zero_time,
                    evaluated_params,
                    empty_obs,
                    functions_by_id,
                    obs_id_map,
                    obs_name_map,
                    dtype,
                ),
                dtype=dtype,
            )
        else:
            evaluated_params[pid] = jnp.asarray(
                param_by_id[pid].get("constant_value", 0.0),
                dtype=dtype,
            )
    return (
        jnp.stack(evaluated_params)
        if evaluated_params
        else jnp.zeros((0,), dtype=dtype)
    )


def _eval_text_expr_jax(
    expr_text: str, param_vals_by_name: Dict[str, Any], dtype: Any
) -> Any:
    """Evaluate a BNGL numeric/parameter text expression differentiably in JAX."""
    tree = ast.parse(expr_text.replace("^", "**"), mode="eval")

    def _visit(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return jnp.asarray(float(node.value), dtype=dtype)
        if isinstance(node, ast.Name):
            if node.id in param_vals_by_name:
                return param_vals_by_name[node.id]
            if node.id == "pi":
                return jnp.asarray(math.pi, dtype=dtype)
            raise ValueError(
                f"Unknown identifier {node.id!r} in compartment volume expression {expr_text!r}"
            )
        if isinstance(node, ast.UnaryOp):
            operand = _visit(node.operand)
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.USub):
                return -operand
        if isinstance(node, ast.BinOp):
            left = _visit(node.left)
            right = _visit(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow):
                return left**right
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id.lower()
            args = [_visit(arg) for arg in node.args]
            if fname == "exp" and len(args) == 1:
                return jnp.exp(args[0])
            if fname in ("log", "ln") and len(args) == 1:
                return jnp.log(args[0])
            if fname == "log10" and len(args) == 1:
                return jnp.log10(args[0])
            if fname == "sqrt" and len(args) == 1:
                return jnp.sqrt(args[0])
            if fname == "abs" and len(args) == 1:
                return jnp.abs(args[0])
            if fname == "sin" and len(args) == 1:
                return jnp.sin(args[0])
            if fname == "cos" and len(args) == 1:
                return jnp.cos(args[0])
            if fname == "tan" and len(args) == 1:
                return jnp.tan(args[0])
            if fname == "min" and len(args) >= 1:
                acc = args[0]
                for arg in args[1:]:
                    acc = jnp.minimum(acc, arg)
                return acc
            if fname == "max" and len(args) >= 1:
                acc = args[0]
                for arg in args[1:]:
                    acc = jnp.maximum(acc, arg)
                return acc
        raise ValueError(
            f"Unsupported construct in compartment volume expression {expr_text!r}"
        )

    return _visit(tree)


def _raw_geometric_compartment_scale(
    r_indices: Any,
    p_indices: Any,
    species_comps: list[str],
    comp_dims: Dict[str, int],
    comp_sizes: Mapping[str, Any],
    npq_val: Any,
    one: Any,
) -> Any:
    """Pure geometric compartment volume scale (without unit-to-liter conversion factors)."""
    if len(r_indices) > 0:
        r_comps: list[tuple[int, Any]] = []
        for sp_idx in r_indices:
            idx_i = int(sp_idx)
            cname = species_comps[idx_i] if idx_i < len(species_comps) else ""
            if cname and cname in comp_dims:
                size = comp_sizes[cname]
                if npq_val is not None:
                    size = size * npq_val
                r_comps.append((comp_dims[cname], size))
        if len(r_comps) <= 1:
            return one
        anchor = -1
        for j, (dim, _) in enumerate(r_comps):
            if dim == 2:
                anchor = j
                break
        if anchor < 0:
            for j, (dim, _) in enumerate(r_comps):
                if dim == 3:
                    anchor = j
                    break
        if anchor < 0:
            anchor = 0
        scale = one
        for j, (_, size) in enumerate(r_comps):
            if j != anchor:
                scale = scale / size
        return scale
    if len(p_indices) > 0:
        prod_comp: str | None = None
        uniform = True
        for sp_idx in p_indices:
            idx_i = int(sp_idx)
            cname = species_comps[idx_i] if idx_i < len(species_comps) else ""
            if not cname or cname not in comp_sizes:
                uniform = False
                break
            if prod_comp is None:
                prod_comp = cname
            elif prod_comp != cname:
                uniform = False
                break
        if uniform and prod_comp is not None:
            return comp_sizes[prod_comp]
    return one


def _compartment_vols_dynamic_in_time_or_obs(data: Dict[str, Any]) -> bool:
    """Return True if any compartment volume AST references simulation time or observables."""
    comp_vol_asts: Dict[str, Any] = data.get("compartment_volume_asts") or {}
    if not comp_vol_asts:
        return False
    snapshot = data.get("snapshot") or {}
    functions = {int(f["id"]): f for f in snapshot.get("functions", []) if "id" in f}
    parameters = {int(p["id"]): p for p in snapshot.get("parameters", []) if "id" in p}
    for vol_ast in comp_vol_asts.values():
        if _expr_contains_time_ref(
            vol_ast, functions, parameters
        ) or _expr_contains_observable(vol_ast, functions):
            return True
    return False


def _compute_dynamic_volume_scales_jax(
    data: Dict[str, Any],
    params_jax: Any,
    reactant_offsets: np.ndarray,
    reactant_species: np.ndarray,
    product_offsets: np.ndarray,
    product_species: np.ndarray,
    n_reactions: int,
    dtype: Any,
    *,
    time: Any = None,
    obs_values: Any = None,
    obs_id_to_idx: Optional[Dict[int, int]] = None,
    obs_name_to_idx: Optional[Dict[str, int]] = None,
) -> list[Any] | None:
    """Recompute compartment unit-conversion volume scales differentiably from params/time/obs."""
    comp_dims: Dict[str, int] = data.get("compartment_dims") or {}
    if not comp_dims:
        return None
    comp_vol_asts: Dict[str, Any] = data.get("compartment_volume_asts") or {}
    comp_vol_exprs: Dict[str, str] = data.get("compartment_volume_expressions") or {}
    comp_nom_vols: Dict[str, float] = data.get("compartment_nominal_volumes") or {}
    species_comps: list[str] = data.get("species_compartments") or []
    volume_scales = data.get("volume_scales")
    vol_scale_eligible: list[bool] = data.get("compartment_vol_scale_eligible") or []
    npq = data.get("compartment_npq")
    snapshot = data.get("snapshot", {})
    functions_by_id = {f["id"]: f for f in snapshot.get("functions", []) if "id" in f}
    param_defs = snapshot.get("parameters", [])
    param_vals_by_name: Dict[str, Any] = {}
    n_params = len(params_jax) if isinstance(params_jax, list) else params_jax.shape[0]
    for i, p in enumerate(param_defs):
        pid = int(p.get("id", i))
        if pid < n_params:
            param_vals_by_name[p["name"]] = params_jax[pid]

    eval_time = jnp.asarray(0.0, dtype=dtype) if time is None else time
    eval_obs = (
        jnp.zeros((len(data.get("group_names", [])),), dtype=dtype)
        if obs_values is None
        else obs_values
    )
    obs_id_map = obs_id_to_idx or {}
    obs_name_map = obs_name_to_idx or {}

    comp_sizes_jax: Dict[str, Any] = {}
    for cname, nom_vol in comp_nom_vols.items():
        vol_ast = comp_vol_asts.get(cname)
        if vol_ast is not None:
            comp_sizes_jax[cname] = jnp.asarray(
                _eval_expr(
                    vol_ast,
                    eval_time,
                    params_jax,
                    eval_obs,
                    functions_by_id,
                    obs_id_map,
                    obs_name_map,
                    dtype,
                ),
                dtype=dtype,
            )
        elif comp_vol_exprs.get(cname):
            comp_sizes_jax[cname] = _eval_text_expr_jax(
                comp_vol_exprs[cname], param_vals_by_name, dtype
            )
        else:
            comp_sizes_jax[cname] = jnp.asarray(nom_vol, dtype=dtype)

    one = jnp.asarray(1.0, dtype=dtype)
    npq_jax = jnp.asarray(npq, dtype=dtype) if npq is not None else None
    scales: list[Any] = []
    for rxn_idx in range(n_reactions):
        if rxn_idx < len(vol_scale_eligible) and not vol_scale_eligible[rxn_idx]:
            nom_vs = (
                float(volume_scales[rxn_idx])
                if volume_scales is not None and rxn_idx < len(volume_scales)
                else 1.0
            )
            scales.append(jnp.asarray(nom_vs, dtype=dtype))
            continue

        r_start = int(reactant_offsets[rxn_idx])
        r_end = int(reactant_offsets[rxn_idx + 1])
        r_indices = reactant_species[r_start:r_end]
        p_start = int(product_offsets[rxn_idx])
        p_end = int(product_offsets[rxn_idx + 1])
        p_indices = product_species[p_start:p_end]

        raw_curr = _raw_geometric_compartment_scale(
            r_indices,
            p_indices,
            species_comps,
            comp_dims,
            comp_sizes_jax,
            npq_jax,
            one,
        )
        if volume_scales is not None and rxn_idx < len(volume_scales):
            raw_nom = float(
                _raw_geometric_compartment_scale(
                    r_indices,
                    p_indices,
                    species_comps,
                    comp_dims,
                    comp_nom_vols,
                    npq,
                    1.0,
                )
            )
            nom_vs = float(volume_scales[rxn_idx])
            if raw_nom != 0.0:
                scales.append(jnp.asarray(nom_vs / raw_nom, dtype=dtype) * raw_curr)
            else:
                scales.append(jnp.asarray(nom_vs, dtype=dtype))
        else:
            scales.append(raw_curr)
    return scales


def _eval_initial_state_from_params(
    data: Dict[str, Any], custom_parameters: Any, dtype: Any
) -> jax.Array:
    """Evaluate seed initial amounts differentiably from overridden parameters."""
    snapshot = data.get("snapshot", {})
    n_species = int(data["num_species"])
    if n_species == 0:
        return jnp.zeros((0,), dtype=dtype)
    group_names = list(data.get("group_names", []))
    n_groups = len(group_names)
    obs_name_to_idx = {name: i for i, name in enumerate(group_names)}
    obs_id_to_idx = {
        obs["id"]: obs_name_to_idx[obs["name"]]
        for obs in snapshot.get("observables", [])
        if "id" in obs and "name" in obs and obs["name"] in obs_name_to_idx
    }
    params_jax = _resolve_params_jax(
        snapshot,
        custom_parameters,
        dtype,
        n_groups=n_groups,
        obs_id_to_idx=obs_id_to_idx,
        obs_name_to_idx=obs_name_to_idx,
    )
    functions_by_id = {f["id"]: f for f in snapshot.get("functions", []) if "id" in f}
    seeds = snapshot.get("seeds", [])
    seed_pairs = data.get("seed_species_indices") or []
    seed_unit_scales = data.get("seed_unit_scales") or []
    seed_volume_comps = data.get("seed_volume_compartments") or []
    comp_vol_asts: Dict[str, Any] = data.get("compartment_volume_asts") or {}
    comp_vol_exprs: Dict[str, str] = data.get("compartment_volume_expressions") or {}
    comp_nom_vols: Dict[str, float] = data.get("compartment_nominal_volumes") or {}
    param_vals_by_name: Dict[str, Any] = {}
    if comp_vol_exprs and any(seed_volume_comps):
        for i, p in enumerate(snapshot.get("parameters", [])):
            pid = int(p.get("id", i))
            if pid < params_jax.shape[0]:
                param_vals_by_name[p["name"]] = params_jax[pid]
    zero_time = jnp.asarray(0.0, dtype=dtype)
    empty_obs = jnp.zeros((n_groups,), dtype=dtype)
    totals: list[Any] = [jnp.asarray(0.0, dtype=dtype) for _ in range(n_species)]
    for seed_idx, sp_idx in seed_pairs:
        if seed_idx < len(seeds) and sp_idx < n_species:
            amt_expr = seeds[seed_idx].get("amount")
            if amt_expr is not None:
                val = jnp.asarray(
                    _eval_expr(
                        amt_expr,
                        zero_time,
                        params_jax,
                        empty_obs,
                        functions_by_id,
                        obs_id_to_idx,
                        obs_name_to_idx,
                        dtype,
                    ),
                    dtype=dtype,
                )
                unit_scale = (
                    seed_unit_scales[seed_idx]
                    if seed_idx < len(seed_unit_scales)
                    else 1.0
                )
                vcomp = (
                    seed_volume_comps[seed_idx]
                    if seed_idx < len(seed_volume_comps)
                    else ""
                )
                if vcomp:
                    if vcomp in comp_vol_asts:
                        v_curr = jnp.asarray(
                            _eval_expr(
                                comp_vol_asts[vcomp],
                                zero_time,
                                params_jax,
                                empty_obs,
                                functions_by_id,
                                obs_id_to_idx,
                                obs_name_to_idx,
                                dtype,
                            ),
                            dtype=dtype,
                        )
                    elif vcomp in comp_vol_exprs:
                        v_curr = _eval_text_expr_jax(
                            comp_vol_exprs[vcomp], param_vals_by_name, dtype
                        )
                    else:
                        v_curr = jnp.asarray(comp_nom_vols.get(vcomp, 1.0), dtype=dtype)
                    val = val * jnp.asarray(unit_scale, dtype=dtype) * v_curr
                elif unit_scale != 1.0:
                    val = val * jnp.asarray(unit_scale, dtype=dtype)
                totals[sp_idx] = totals[sp_idx] + val
    return jnp.stack(totals)


def _compile_dynamic_rhs(
    data: Dict[str, Any],
    custom_rate_constants: Optional[Any] = None,
    custom_parameters: Optional[Any] = None,
) -> Callable:
    """Build a JIT-compiled RHS for reaction networks with dynamic time- or observable-dependent rates."""
    initial_state_native = np.asarray(data["initial_state"], dtype=np.float64)
    initial_state = _as_jax_float(
        initial_state_native, "initial species amounts", jnp.asarray(0.0).dtype
    )
    n_species = initial_state.shape[0]
    rate_constants = np.asarray(data["rate_constants"], dtype=np.float64)
    reactant_offsets = np.asarray(data["reactant_offsets"], dtype=np.int64)
    reactant_species = np.asarray(data["reactant_species"], dtype=np.int32)
    product_offsets = np.asarray(data["product_offsets"], dtype=np.int64)
    product_species = np.asarray(data["product_species"], dtype=np.int32)
    absolute_flux = np.asarray(data["absolute_flux"], dtype=bool)
    total_rate = np.asarray(data["total_rate"], dtype=bool)
    n_reactions = rate_constants.size

    reactant_counts = np.diff(reactant_offsets)
    max_reactants = max(1, int(reactant_counts.max(initial=0)))
    padded_reactants = np.zeros((n_reactions, max_reactants), dtype=np.int32)
    reactant_mask = np.zeros((n_reactions, max_reactants), dtype=bool)
    change_species = []
    change_reactions = []
    change_stoichiometry = []

    for reaction_index in range(n_reactions):
        start, end = reactant_offsets[reaction_index : reaction_index + 2]
        reactants = reactant_species[start:end]
        count = end - start
        if count:
            padded_reactants[reaction_index, :count] = reactants
            reactant_mask[reaction_index, :count] = True

        product_start, product_end = product_offsets[
            reaction_index : reaction_index + 2
        ]
        products = product_species[product_start:product_end]
        net_stoichiometry = {}
        for species_index in reactants:
            net_stoichiometry[species_index] = (
                net_stoichiometry.get(species_index, 0) - 1
            )
        for species_index in products:
            net_stoichiometry[species_index] = (
                net_stoichiometry.get(species_index, 0) + 1
            )
        for species_index, coefficient in net_stoichiometry.items():
            if coefficient:
                change_species.append(species_index)
                change_reactions.append(reaction_index)
                change_stoichiometry.append(coefficient)

    if custom_rate_constants is not None:
        rate_constants_jax = _as_jax_override(
            custom_rate_constants, "rate_constants", initial_state.dtype, (n_reactions,)
        )
    else:
        rate_constants_jax = _as_jax_float(
            rate_constants, "mass-action rate constants", initial_state.dtype
        )

    snapshot = data.get("snapshot", {})
    functions_by_id = {f["id"]: f for f in snapshot.get("functions", []) if "id" in f}

    group_names = list(data.get("group_names", []))
    group_offsets = np.asarray(data.get("group_offsets", [0]), dtype=np.int64)
    group_species = np.asarray(data.get("group_species", []), dtype=np.int32)
    group_weights = np.asarray(data.get("group_weights", []), dtype=np.float64)
    n_groups = len(group_names)

    obs_matrix = np.zeros((n_groups, n_species), dtype=np.float64)
    for g in range(n_groups):
        start = int(group_offsets[g])
        end = int(group_offsets[g + 1])
        if end > start:
            specs = group_species[start:end]
            wts = group_weights[start:end]
            np.add.at(obs_matrix[g], specs, wts)
    obs_matrix_jax = _as_jax_float(
        obs_matrix, "observable weights", initial_state.dtype
    )

    obs_name_to_idx = {name: i for i, name in enumerate(group_names)}
    obs_id_to_idx = {}
    obs_id_to_name = {}
    for obs in snapshot.get("observables", []):
        if "id" in obs and "name" in obs:
            obs_id_to_name[obs["id"]] = obs["name"]
            if obs["name"] in obs_name_to_idx:
                obs_id_to_idx[obs["id"]] = obs_name_to_idx[obs["name"]]

    params_jax = _resolve_params_jax(
        snapshot,
        custom_parameters,
        initial_state.dtype,
        n_groups=n_groups,
        obs_id_to_idx=obs_id_to_idx,
        obs_name_to_idx=obs_name_to_idx,
    )
    dynamic_param_order = _dynamic_param_order(snapshot, custom_parameters)
    dynamic_param_set = set(dynamic_param_order)
    param_by_id = {
        int(p.get("id", i)): p for i, p in enumerate(snapshot.get("parameters", []))
    }

    rules_by_name = {r["name"]: r for r in snapshot.get("rules", []) if "name" in r}
    label_counts: Dict[str, int] = {}
    for r in snapshot.get("rules", []):
        lbl = str(r.get("label", "")).rstrip(":")
        if lbl:
            label_counts[lbl] = label_counts.get(lbl, 0) + 1
    for r in snapshot.get("rules", []):
        lbl = str(r.get("label", "")).rstrip(":")
        if lbl and label_counts.get(lbl) == 1 and lbl not in rules_by_name:
            rules_by_name[lbl] = r

    reaction_rules = data.get("reaction_rules", [])
    reaction_rate_laws = data.get("reaction_rate_laws", [])
    reaction_factors = data.get("reaction_factors", [1.0] * n_reactions)
    effective_stat_factors = data.get("effective_stat_factors")
    volume_scales = data.get("volume_scales")
    functional = np.asarray(data.get("functional_rates", [0] * n_reactions), dtype=bool)
    time_dependent = np.asarray(
        data.get("time_dependent_rates", [0] * n_reactions), dtype=bool
    )
    is_dynamic = functional | time_dependent

    comp_vols_need_runtime_eval = _compartment_vols_dynamic_in_time_or_obs(data)
    dynamic_vol_scales = (
        _compute_dynamic_volume_scales_jax(
            data,
            params_jax,
            reactant_offsets,
            reactant_species,
            product_offsets,
            product_species,
            n_reactions,
            initial_state.dtype,
        )
        if custom_parameters is not None and not comp_vols_need_runtime_eval
        else None
    )

    reactants_jax = jnp.asarray(padded_reactants)
    reactant_mask_jax = jnp.asarray(reactant_mask)
    absolute_flux_jax = jnp.asarray(absolute_flux)
    clamped_mask = jnp.asarray(data["fixed" + "_species"], dtype=bool)
    change_species_jax = jnp.asarray(change_species, dtype=jnp.int32)
    change_reactions_jax = jnp.asarray(change_reactions, dtype=jnp.int32)
    change_stoichiometry_jax = jnp.asarray(
        change_stoichiometry, dtype=initial_state.dtype
    )

    # Pre-extract expressions, reactant index lists, local scopes/counts,
    # and effective stat*volume factors.
    rxn_exprs = []
    rxn_stat_factors = []
    rxn_base_stat_factors = []
    rxn_is_special_flags = []
    rxn_authored_total_flags = []
    rxn_local_scopes: list[Dict[str, Any]] = []
    rxn_local_counts: list[Dict[str, float]] = []
    rxn_reactant_indices: list[list[int]] = []
    one_scalar = jnp.asarray(1.0, dtype=initial_state.dtype)

    def _base_stat_for_rxn(
        rxn_idx: int, r_factor: float, authored_total_rate: bool, has_special: bool
    ) -> Any:
        if has_special:
            return (
                one_scalar
                if authored_total_rate
                else jnp.asarray(r_factor, dtype=initial_state.dtype)
            )
        if bool(absolute_flux[rxn_idx]) or bool(total_rate[rxn_idx]):
            return one_scalar
        nom_v = (
            float(volume_scales[rxn_idx])
            if volume_scales is not None and rxn_idx < len(volume_scales)
            else 1.0
        )
        if (
            effective_stat_factors is not None
            and rxn_idx < len(effective_stat_factors)
            and nom_v != 0.0
        ):
            return jnp.asarray(
                float(effective_stat_factors[rxn_idx]) / nom_v,
                dtype=initial_state.dtype,
            )
        return jnp.asarray(r_factor, dtype=initial_state.dtype)

    for rxn_idx in range(n_reactions):
        start = int(reactant_offsets[rxn_idx])
        end = int(reactant_offsets[rxn_idx + 1])
        rxn_reactant_indices.append([int(x) for x in reactant_species[start:end]])

        r_name = reaction_rules[rxn_idx] if rxn_idx < len(reaction_rules) else ""
        rule, is_rev = _lookup_snapshot_rule(r_name, rules_by_name)
        dir_dict = rule.get("reverse" if is_rev else "forward", {})
        expr = dir_dict.get("rate", {}).get("expression")
        rxn_exprs.append(expr)

        scope_map: Dict[str, Any] = {}
        for scope_entry in dir_dict.get("local_scopes", []):
            sname = scope_entry.get("name")
            if isinstance(sname, str) and sname:
                scope_map[sname] = ("__bng_local_scope__", sname)
        rxn_local_scopes.append(scope_map)
        raw_rl = (
            reaction_rate_laws[rxn_idx] if rxn_idx < len(reaction_rate_laws) else ""
        )
        rxn_local_counts.append(_parse_local_rate_bindings(raw_rl))

        r_factor = (
            float(reaction_factors[rxn_idx]) if rxn_idx < len(reaction_factors) else 1.0
        )
        authored_total_rate = any(
            isinstance(m, dict) and m.get("kind") == "total_rate"
            for m in rule.get("modifiers", [])
        )
        has_special = _has_special_rate_law_expr(expr, functions_by_id)
        rxn_is_special_flags.append(has_special)
        rxn_authored_total_flags.append(authored_total_rate)

        base_stat = _base_stat_for_rxn(
            rxn_idx, r_factor, authored_total_rate, has_special
        )
        rxn_base_stat_factors.append(base_stat)

        if dynamic_vol_scales is not None:
            dyn_v = dynamic_vol_scales[rxn_idx]
            if bool(absolute_flux[rxn_idx]) or bool(total_rate[rxn_idx]):
                stat_f = (
                    one_scalar
                    if (not has_special or authored_total_rate)
                    else base_stat * dyn_v
                )
            else:
                stat_f = base_stat * dyn_v
        elif has_special:
            v_scale = (
                float(volume_scales[rxn_idx])
                if volume_scales is not None and rxn_idx < len(volume_scales)
                else 1.0
            )
            stat_f = jnp.asarray(
                1.0 if authored_total_rate else (r_factor * v_scale),
                dtype=initial_state.dtype,
            )
        elif effective_stat_factors is not None and rxn_idx < len(
            effective_stat_factors
        ):
            stat_f = jnp.asarray(
                float(effective_stat_factors[rxn_idx]), dtype=initial_state.dtype
            )
        else:
            is_abs = bool(absolute_flux[rxn_idx])
            is_tot = bool(total_rate[rxn_idx])
            v_scale = (
                float(volume_scales[rxn_idx])
                if volume_scales is not None and rxn_idx < len(volume_scales)
                else 1.0
            )
            stat_f = jnp.asarray(
                1.0 if (is_abs or is_tot) else (r_factor * v_scale),
                dtype=initial_state.dtype,
            )
        rxn_stat_factors.append(stat_f)

    stat_factors_jax = (
        jnp.stack(rxn_stat_factors)
        if rxn_stat_factors
        else jnp.zeros((0,), dtype=initial_state.dtype)
    )

    rxn_uses_dynamic_param = [
        bool(
            rxn_exprs[i] is not None
            and dynamic_param_set
            and (_expr_param_deps(rxn_exprs[i], functions_by_id) & dynamic_param_set)
        )
        for i in range(n_reactions)
    ]

    if custom_rate_constants is not None and any(
        bool(is_dynamic[i]) or rxn_uses_dynamic_param[i] for i in range(n_reactions)
    ):
        raise ValueError(
            "Cannot override 'rate_constants' on models with functional, "
            "time-dependent, or dynamic-parameter reactions; use 'parameters' instead"
        )

    rxn_is_top_level_special = [
        bool(
            rxn_exprs[i] is not None
            and bool(absolute_flux[i])
            and _is_special_rate_law_expr(rxn_exprs[i])
        )
        for i in range(n_reactions)
    ]
    rxn_is_compound_implicit = [
        bool(
            rxn_exprs[i] is not None
            and bool(absolute_flux[i])
            and not rxn_is_top_level_special[i]
            and _contains_implicit_saturating_macro(
                rxn_exprs[i], len(rxn_reactant_indices[i]), functions_by_id
            )
        )
        for i in range(n_reactions)
    ]

    _rhs_jit = (
        functools.partial(jit, device=_execution_device())
        if _execution_device() is not None
        else jit
    )

    @_rhs_jit
    def rhs(time: float, state: jax.Array) -> jax.Array:
        if state.ndim != 1 or state.shape[0] != n_species:
            raise ValueError("state length must match generated network species count")

        if n_species == 0:
            reactant_values = jnp.ones(reactant_mask_jax.shape, dtype=state.dtype)
        else:
            reactant_values = jnp.where(
                reactant_mask_jax,
                state[reactants_jax],
                jnp.ones((), dtype=state.dtype),
            )
        mass_action_factors = jnp.prod(reactant_values, axis=1)

        if n_groups > 0:
            obs_values = jnp.dot(obs_matrix_jax, state)
        else:
            obs_values = jnp.zeros((0,), dtype=state.dtype)

        if dynamic_param_order:
            eval_params: Any = [
                params_jax[p_idx] for p_idx in range(params_jax.shape[0])
            ]
            for pid in dynamic_param_order:
                p_expr = param_by_id[pid].get("expression")
                if p_expr is not None:
                    eval_params[pid] = jnp.asarray(
                        _eval_expr(
                            p_expr,
                            time,
                            eval_params,
                            obs_values,
                            functions_by_id,
                            obs_id_to_idx,
                            obs_name_to_idx,
                            state.dtype,
                            obs_id_to_name=obs_id_to_name,
                        ),
                        dtype=state.dtype,
                    )
        else:
            eval_params = params_jax

        runtime_dyn_vols = (
            _compute_dynamic_volume_scales_jax(
                data,
                eval_params,
                reactant_offsets,
                reactant_species,
                product_offsets,
                product_species,
                n_reactions,
                state.dtype,
                time=time,
                obs_values=obs_values,
                obs_id_to_idx=obs_id_to_idx,
                obs_name_to_idx=obs_name_to_idx,
            )
            if comp_vols_need_runtime_eval
            else None
        )

        rate_list = []
        for i in range(n_reactions):
            stat_f_i = stat_factors_jax[i]
            if runtime_dyn_vols is not None:
                dyn_v_i = runtime_dyn_vols[i]
                if bool(absolute_flux[i]) or bool(total_rate[i]):
                    stat_f_i = (
                        one_scalar
                        if (not rxn_is_special_flags[i] or rxn_authored_total_flags[i])
                        else rxn_base_stat_factors[i] * dyn_v_i
                    )
                else:
                    stat_f_i = rxn_base_stat_factors[i] * dyn_v_i
            if (
                is_dynamic[i]
                or rxn_uses_dynamic_param[i]
                or custom_parameters is not None
            ) and rxn_exprs[i] is not None:
                loc_scopes = rxn_local_scopes[i] or None
                loc_counts = rxn_local_counts[i] or None
                if rxn_is_top_level_special[i]:
                    r_vals = [state[sp_i] for sp_i in rxn_reactant_indices[i]]
                    raw_val = _eval_expr(
                        rxn_exprs[i],
                        time,
                        eval_params,
                        obs_values,
                        functions_by_id,
                        obs_id_to_idx,
                        obs_name_to_idx,
                        state.dtype,
                        locals_dict=loc_scopes,
                        rxn_reactant_vals=r_vals,
                        top_level_special=True,
                        local_counts=loc_counts,
                        obs_id_to_name=obs_id_to_name,
                    )
                elif rxn_is_compound_implicit[i]:
                    r_vals = [state[sp_i] for sp_i in rxn_reactant_indices[i]]
                    raw_val, consumed = _eval_compound_implicit_rate(
                        rxn_exprs[i],
                        time,
                        eval_params,
                        obs_values,
                        functions_by_id,
                        obs_id_to_idx,
                        obs_name_to_idx,
                        state.dtype,
                        rxn_reactant_vals=r_vals,
                        mass_action_factor=mass_action_factors[i],
                        locals_dict=loc_scopes,
                        local_counts=loc_counts,
                        obs_id_to_name=obs_id_to_name,
                    )
                    if not consumed:
                        raw_val = raw_val * mass_action_factors[i]
                else:
                    raw_val = _eval_expr(
                        rxn_exprs[i],
                        time,
                        eval_params,
                        obs_values,
                        functions_by_id,
                        obs_id_to_idx,
                        obs_name_to_idx,
                        state.dtype,
                        locals_dict=loc_scopes,
                        rxn_reactant_vals=None,
                        top_level_special=False,
                        local_counts=loc_counts,
                        obs_id_to_name=obs_id_to_name,
                    )
                rate_val = stat_f_i * raw_val
            elif runtime_dyn_vols is not None:
                nom_v_i = (
                    float(volume_scales[i])
                    if volume_scales is not None and i < len(volume_scales)
                    else 1.0
                )
                if (
                    nom_v_i != 0.0
                    and not bool(absolute_flux[i])
                    and not bool(total_rate[i])
                ):
                    rate_val = rate_constants_jax[i] * (
                        runtime_dyn_vols[i] / jnp.asarray(nom_v_i, dtype=state.dtype)
                    )
                else:
                    rate_val = rate_constants_jax[i]
            else:
                rate_val = rate_constants_jax[i]
            rate_list.append(rate_val)

        if rate_list:
            rates = jnp.stack(rate_list)
        else:
            rates = jnp.zeros((0,), dtype=state.dtype)

        fluxes = rates * jnp.where(
            absolute_flux_jax,
            jnp.ones_like(mass_action_factors),
            mass_action_factors,
        )
        if n_species == 0 or not change_species:
            return jnp.zeros((n_species,), dtype=state.dtype)
        derivative = (
            jnp.zeros((n_species,), dtype=state.dtype)
            .at[change_species_jax]
            .add(change_stoichiometry_jax * fluxes[change_reactions_jax])
        )
        return jnp.where(clamped_mask, 0.0, derivative)

    return rhs


def _compile_rhs_from_data(
    data: Dict[str, Any],
    custom_rate_constants: Optional[Any] = None,
    custom_parameters: Optional[Any] = None,
) -> Callable:
    if custom_rate_constants is not None and custom_parameters is not None:
        raise ValueError(
            "Cannot specify both 'rate_constants' and 'parameters' overrides; "
            "use one override mechanism at a time"
        )
    functional = np.asarray(data.get("functional_rates", []), dtype=bool)
    time_dependent = np.asarray(data.get("time_dependent_rates", []), dtype=bool)
    snapshot = data.get("snapshot") or {}
    has_dynamic_params = bool(_dynamic_param_order(snapshot, custom_parameters))
    if (
        np.any(functional)
        or np.any(time_dependent)
        or custom_parameters is not None
        or has_dynamic_params
        or _compartment_vols_dynamic_in_time_or_obs(data)
    ):
        return _compile_dynamic_rhs(
            data,
            custom_rate_constants=custom_rate_constants,
            custom_parameters=custom_parameters,
        )
    return _compile_mass_action_rhs(data, custom_rate_constants=custom_rate_constants)


def compile_rhs(
    model: Any,
    rate_constants: Optional[Any] = None,
    parameters: Optional[Any] = None,
) -> Callable:
    """Compile a JAX RHS from BNG3's native ODE representation.

    Supports static mass-action, dynamic time-dependent, and observable-dependent functional rate laws.
    The configured JAX floating dtype is used (normally float32); coefficients
    and initial amounts outside its normal finite range are rejected when
    concrete. Under JAX transformations, callers must keep traced overrides
    in range; override shapes are always validated. A positional parameters
    array must supply all compiled parameters; use a dict for partial overrides.
    A rate_constants array must supply one coefficient per generated reaction.
    """
    _check_jax()
    with _execution_device_context():
        return _compile_rhs_from_data(
            _extract_ode_data(model),
            custom_rate_constants=rate_constants,
            custom_parameters=parameters,
        )


def simulate_jax_ode(
    model: Any,
    t_end: float,
    n_steps: int = 1000,
    method: str = "rk4",
    t_start: float = 0.0,
    initial_state: Optional[Any] = None,
    rate_constants: Optional[Any] = None,
    parameters: Optional[Any] = None,
    return_jax: bool = False,
) -> Dict[str, Any]:
    """Integrate a mass-action or time-dependent model with a fixed-step JAX RK4 solver.

    The returned ``time`` and ``concentrations`` arrays use the same keys and
    axis order as :func:`bionetgen._bionetgen_cpp.simulate_ode`.
    This fixed-step solver has no adaptive error control. It uses the configured
    JAX floating dtype and rejects concrete inputs outside its normal finite
    range. Callers must keep traced overrides in range.
    """
    _check_jax()
    if method != "rk4":
        raise ValueError("JAX ODE currently supports only method='rk4'")
    try:
        start_time = float(t_start)
    except (TypeError, ValueError) as exc:
        raise ValueError("t_start must be finite and non-negative") from exc
    if not math.isfinite(start_time) or start_time < 0.0:
        raise ValueError("t_start must be finite and non-negative")
    try:
        final_time = float(t_end)
    except (TypeError, ValueError) as exc:
        raise ValueError("t_end must be finite and positive") from exc
    if not math.isfinite(final_time) or final_time <= 0.0:
        raise ValueError("t_end must be finite and positive")
    if final_time <= start_time:
        raise ValueError("t_end must be strictly greater than t_start")
    if isinstance(n_steps, bool):
        raise TypeError("n_steps must be a positive integer")
    try:
        n_steps = operator.index(n_steps)
    except TypeError as exc:
        raise TypeError("n_steps must be a positive integer") from exc
    if n_steps <= 0:
        raise ValueError("n_steps must be a positive integer")

    with _execution_device_context():
        data = _extract_ode_data(model)
        step_knots = [
            k
            for k in _collect_time_tfun_step_knots(data, custom_parameters=parameters)
            if start_time <= k <= final_time
        ]
        rhs = _compile_rhs_from_data(
            data,
            custom_rate_constants=rate_constants,
            custom_parameters=parameters,
        )
        float_dtype = jnp.asarray(0.0).dtype
        if initial_state is not None:
            init_state = _as_jax_override(
                initial_state,
                "initial_state",
                float_dtype,
                np.shape(data["initial_state"]),
            )
        elif parameters is not None and data.get("seed_species_indices") is not None:
            init_state = _eval_initial_state_from_params(data, parameters, float_dtype)
        else:
            init_state = jnp.asarray(data["initial_state"], dtype=float_dtype)
        time_points = np.linspace(start_time, final_time, n_steps + 1)
        if _model_is_time_dependent(data):
            _validate_rk4_clock_precision(
                time_points, start_time, final_time, n_steps, init_state.dtype
            )
        if step_knots:
            knot_tol = 1e-12 * max(1.0, abs(final_time - start_time))
            merged = sorted(
                list(map(float, time_points))
                + [k for k in step_knots if k < final_time]
            )
            grid_times: list[float] = [merged[0]]
            for tv in merged[1:]:
                if tv - grid_times[-1] > knot_tol:
                    grid_times.append(tv)
            if abs(grid_times[-1] - final_time) > knot_tol:
                grid_times.append(final_time)
            else:
                grid_times[-1] = final_time
            grid_arr = np.asarray(grid_times, dtype=np.float64)
            out_indices = np.searchsorted(grid_arr, time_points)
            out_indices = np.clip(out_indices, 0, len(grid_arr) - 1)
            for j, tp in enumerate(time_points):
                idx = int(out_indices[j])
                if idx > 0 and abs(grid_arr[idx - 1] - tp) < abs(grid_arr[idx] - tp):
                    out_indices[j] = idx - 1

            np_dtype = np.dtype(init_state.dtype)
            seg_t_a = grid_arr[:-1].astype(np_dtype)
            seg_t_b = grid_arr[1:].astype(np_dtype)
            seg_dt = (grid_arr[1:] - grid_arr[:-1]).astype(np_dtype)
            # Other rate terms (e.g. a coincident conditional) still need
            # one-sided stage times at a discontinuity.
            seg_t_k1 = seg_t_a.copy()
            seg_t_k4 = seg_t_b.copy()
            for i_seg in range(len(seg_t_b)):
                ta_f64 = float(grid_arr[i_seg])
                if any(abs(ta_f64 - k) <= knot_tol for k in step_knots):
                    seg_t_k1[i_seg] = np.nextafter(seg_t_a[i_seg], seg_t_b[i_seg])
                tb_f64 = float(grid_arr[i_seg + 1])
                if any(abs(tb_f64 - k) <= knot_tol for k in step_knots):
                    seg_t_k4[i_seg] = np.nextafter(seg_t_b[i_seg], seg_t_a[i_seg])
            seg_t_mid = np.clip(
                (grid_arr[:-1] + 0.5 * (grid_arr[1:] - grid_arr[:-1])).astype(np_dtype),
                seg_t_k1,
                seg_t_k4,
            )

            def rk4_knot_step(state, seg):
                t_k1, dt_i, t_mid, t_k4 = seg
                half_dt = dt_i * 0.5
                k1 = rhs(_StageTime(t_k1, t_mid), state)
                k2 = rhs(t_mid, state + half_dt * k1)
                k3 = rhs(t_mid, state + half_dt * k2)
                k4 = rhs(_StageTime(t_k4, t_mid), state + dt_i * k3)
                next_state = state + (dt_i / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                return next_state, next_state

            _, later_states = lax.scan(
                rk4_knot_step,
                init_state,
                (
                    jnp.asarray(seg_t_k1, dtype=init_state.dtype),
                    jnp.asarray(seg_dt, dtype=init_state.dtype),
                    jnp.asarray(seg_t_mid, dtype=init_state.dtype),
                    jnp.asarray(seg_t_k4, dtype=init_state.dtype),
                ),
            )
            full_trajectory = jnp.concatenate(
                (init_state[None, :], later_states), axis=0
            )
            trajectory = full_trajectory[jnp.asarray(out_indices)]
        else:
            scan_times = _as_jax_float(
                time_points[:-1], "time points", init_state.dtype
            )
            step_size = _as_jax_float(
                (final_time - start_time) / n_steps, "time step", init_state.dtype
            )
            mid_dt = step_size * 0.5

            def rk4_step(state, time):
                k1 = rhs(time, state)
                k2 = rhs(time + mid_dt, state + mid_dt * k1)
                k3 = rhs(time + mid_dt, state + mid_dt * k2)
                k4 = rhs(time + step_size, state + step_size * k3)
                next_state = state + (step_size / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                return next_state, next_state

            # JAX lowers a fixed-length scan as one loop instead of unrolling Python iterations.
            # Source: https://docs.jax.dev/en/latest/_autosummary/jax.lax.scan.html
            _, later_states = lax.scan(rk4_step, init_state, scan_times)
            trajectory = jnp.concatenate((init_state[None, :], later_states), axis=0)
        concs = trajectory if return_jax else np.asarray(trajectory)
        return {
            "time": time_points,
            "concentrations": concs,
        }


__all__ = ["compile_rhs", "simulate_jax_ode", "_check_jax"]
