"""Structural identifiability (SI) analysis for BioNetGen models.

Determines theoretical parameter recoverability from ideal noise-free
observations for finite deterministic ODE models with rational/polynomial
rate laws.

Key architectural features:
- Extracts symbolic ODEs directly from BNG3's native IR while preserving
  symbolic compartment/volume factors (e.g. ``volC``, ``sa_PM * eff_width``)
  rather than folding them into numeric literals.
- Explicitly rejects unsupported constructs (non-converged networks,
  non-rational/transcendental/piecewise rates, time-dependent rates, delays,
  algebraic rules).
- Backend-agnostic API with a built-in exact modular jet + algebraic
  Gröbner/polynomial solver (``backend="native"`` / ``"auto"``) and an
  optional ``StructuralIdentifiability.jl`` Julia subprocess adapter
  (``backend="structural_identifiability_jl"``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Mapping, Optional, Sequence, Union

try:
    import sympy as sp
    from sympy.parsing.sympy_parser import (
        convert_xor,
        parse_expr,
        rationalize,
        standard_transformations,
    )
except ImportError:  # pragma: no cover - optional dependency path
    sp = None  # type: ignore[assignment]
    convert_xor = None  # type: ignore[assignment]
    parse_expr = None  # type: ignore[assignment]
    rationalize = None  # type: ignore[assignment]
    standard_transformations = ()  # type: ignore[assignment]


def _require_sympy() -> None:
    if sp is None:
        raise ImportError(
            "SymPy is required for structural identifiability analysis; "
            "install it with `pip install sympy` or `pip install bionetgen[identifiability]`"
        )


from bionetgen.model import BioNetGenModel
from bionetgen.scan import _coerce_model

GLOBALLY_IDENTIFIABLE = "globally_identifiable"
LOCALLY_IDENTIFIABLE = "locally_identifiable"
NON_IDENTIFIABLE = "non_identifiable"

_SUPPORTED_BACKENDS = {"auto", "native", "structural_identifiability_jl"}
_PRIMES = (2147483647, 2147483629)  # Two large primes for exact modular arithmetic

_FORBIDDEN_FUNC_NAMES = {
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "atan2",
    "sinh",
    "cosh",
    "tanh",
    "asinh",
    "acosh",
    "atanh",
    "exp",
    "log",
    "ln",
    "log10",
    "log2",
    "sqrt",
    "abs",
    "min",
    "max",
    "if",
    "rint",
    "floor",
    "ceil",
    "mratio",
    "tfun",
    "arrhenius",
    "erf",
    "erfc",
    "gamma",
}


class UnsupportedModelError(ValueError):
    """Raised when a model uses constructs outside the supported SI scope."""


# ---------------------------------------------------------------------------
# Symbolic ODE System Container
# ---------------------------------------------------------------------------


@dataclass
class SymbolicODESystem:
    """Symbolic rational ODE system extracted from BNG3 native IR."""

    states: list[sp.Symbol]
    state_names: list[str]
    odes: list[sp.Expr]
    outputs: dict[str, sp.Expr]
    parameters: list[sp.Symbol]
    parameter_names: list[str]
    initial_conditions: dict[sp.Symbol, sp.Expr]
    nominal_parameter_values: dict[sp.Symbol, sp.Expr]
    compartment_volumes: dict[str, sp.Expr] = field(default_factory=dict)

    def to_structural_identifiability_jl(
        self,
        *,
        known_initial_conditions: Union[bool, Sequence[str]] = True,
        prob_threshold: float = 0.99,
    ) -> str:
        """Render a Julia script using StructuralIdentifiability.jl."""
        _require_sympy()
        t_name = "t"
        reserved_jl = (
            {s.name for s in self.states}
            | {p.name for p in self.parameters}
            | set(self.outputs.keys())
        )
        if t_name in reserved_jl:
            t_name = "__bng_t"
            suffix = 1
            while t_name in reserved_jl:
                t_name = f"__bng_t_{suffix}"
                suffix += 1
        t = sp.Symbol(t_name)
        state_map = {s: sp.Function(s.name)(t) for s in self.states}

        def _fmt(expr: sp.Expr) -> str:
            sub = expr.subs(state_map)
            return str(sub).replace("**", "^")

        lines = ["using StructuralIdentifiability", "ode = @ODEmodel("]
        for s, rhs in zip(self.states, self.odes):
            lines.append(f"    {s.name}'({t_name}) = {_fmt(rhs)},")
        out_items = list(self.outputs.items())
        for idx, (out_name, out_expr) in enumerate(out_items):
            comma = "," if idx < len(out_items) - 1 else ""
            lines.append(f"    {out_name}({t_name}) = {_fmt(out_expr)}{comma}")
        lines.append(")")
        ode_out_syms: set[sp.Symbol] = set()
        for expr in self.odes:
            ode_out_syms.update(expr.free_symbols)
        for expr in self.outputs.values():
            ode_out_syms.update(expr.free_symbols)
        active_params = [p for p in self.parameters if p in ode_out_syms]
        if not active_params:
            lines.append("res = Dict{Any, Symbol}()")
            return "\n".join(lines)
        funcs_str = ", ".join(p.name for p in active_params)
        if known_initial_conditions is True:
            known_str = ", ".join(s.name for s in self.states)
            lines.append(
                f"res = assess_identifiability(ode, funcs_to_check=[{funcs_str}], "
                f"known_ic=[{known_str}], prob_threshold={prob_threshold})"
            )
        elif (
            isinstance(known_initial_conditions, (list, tuple, set))
            and known_initial_conditions
        ):
            name_to_sym = {
                sname: sym.name for sname, sym in zip(self.state_names, self.states)
            }
            sym_names = {sym.name for sym in self.states}
            resolved_known: list[str] = []
            for raw in known_initial_conditions:
                key = str(raw)
                mapped = name_to_sym.get(key, key if key in sym_names else key)
                if mapped not in resolved_known:
                    resolved_known.append(mapped)
            known_str = ", ".join(resolved_known)
            lines.append(
                f"res = assess_identifiability(ode, funcs_to_check=[{funcs_str}], "
                f"known_ic=[{known_str}], prob_threshold={prob_threshold})"
            )
        else:
            lines.append(
                f"res = assess_identifiability(ode, funcs_to_check=[{funcs_str}], "
                f"prob_threshold={prob_threshold})"
            )
        return "\n".join(lines)


@dataclass
class StructuralIdentifiabilityResult:
    """Structured result from structural identifiability analysis."""

    classifications: dict[str, str]
    identifiable_combinations: list[sp.Expr]
    parameter_names: list[str]
    output_names: list[str]
    backend: str
    symbolic_odes: SymbolicODESystem
    known_initial_conditions: Union[bool, list[str]]
    global_check_status: str = "exact"

    def __getitem__(self, parameter: str) -> str:
        return self.classifications[parameter]

    @property
    def globally_identifiable(self) -> list[str]:
        return [
            p
            for p in self.parameter_names
            if self.classifications.get(p) == GLOBALLY_IDENTIFIABLE
        ]

    @property
    def locally_identifiable(self) -> list[str]:
        return [
            p
            for p in self.parameter_names
            if self.classifications.get(p) == LOCALLY_IDENTIFIABLE
        ]

    @property
    def non_identifiable(self) -> list[str]:
        return [
            p
            for p in self.parameter_names
            if self.classifications.get(p) == NON_IDENTIFIABLE
        ]

    def to_dataframe(self):
        import pandas as pd

        rows = [
            {"parameter": p, "classification": self.classifications[p]}
            for p in self.parameter_names
        ]
        return pd.DataFrame(rows)

    def summary(self) -> str:
        lines = [
            f"StructuralIdentifiabilityResult(backend={self.backend!r}, "
            f"status={self.global_check_status!r})"
        ]
        for p in self.parameter_names:
            lines.append(f"  {p:<20} {self.classifications[p]}")
        if self.identifiable_combinations:
            combos = ", ".join(str(c) for c in self.identifiable_combinations)
            lines.append(f"  Identifiable combinations: {combos}")
        return "\n".join(lines)

    def to_structural_identifiability_jl(self, **kwargs) -> str:
        return self.symbolic_odes.to_structural_identifiability_jl(
            known_initial_conditions=self.known_initial_conditions,
            **kwargs,
        )


# ---------------------------------------------------------------------------
# BNGL Native IR -> Symbolic Rational ODE Extraction
# ---------------------------------------------------------------------------


def _parse_compartments_from_bngl(
    bngl_text: str,
    known_compartments: Optional[set[str]] = None,
) -> dict[str, tuple[int, str]]:
    """Extract {comp_name: (dimension, symbolic_volume_expr_str)} from BNGL text."""
    result: dict[str, tuple[int, str]] = {}
    in_block = False
    for raw_line in bngl_text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith("begin compartments"):
            in_block = True
            continue
        if low.startswith("end compartments"):
            in_block = False
            continue
        if not in_block:
            continue
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s+(\d+)\s+(.+)$", line)
        if not m:
            continue
        name = m.group(1)
        dim = int(m.group(2))
        rest = m.group(3).strip()
        # Strip optional trailing OUTSIDE compartment identifier if present
        parts = rest.rsplit(None, 1)
        if len(parts) == 2:
            candidate_outside = parts[1]
            if (
                known_compartments is not None
                and candidate_outside in known_compartments
            ) or (
                known_compartments is None
                and re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", candidate_outside)
                and not parts[0].rstrip().endswith(("+", "-", "*", "/", "^", "("))
            ):
                rest = parts[0].strip()
        result[name] = (dim, rest)
    return result


def _species_compartment_name(species_name: str) -> Optional[str]:
    s = species_name.strip()
    m_pre = re.match(r"^\$?@([A-Za-z_][A-Za-z0-9_]*)::?", s)
    if m_pre:
        return m_pre.group(1)
    m_suf = re.search(r"@([A-Za-z_][A-Za-z0-9_]*)$", s)
    return m_suf.group(1) if m_suf else None


def _to_exact_rational(val: float) -> sp.Rational:
    # Convert float cleanly via decimal string representation
    if not math.isfinite(val):
        raise UnsupportedModelError(f"Non-finite numeric value: {val}")
    return sp.Rational(str(val))


def _split_top_level_args(arg_str: str) -> list[str]:
    """Split comma-separated arguments while respecting nested parentheses."""
    args: list[str] = []
    depth = 0
    buf: list[str] = []
    for ch in arg_str:
        if ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            args.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail or args:
        args.append(tail)
    return args


def _parse_bngl_expr(
    expr_str: str,
    local_dict: dict[str, Any],
) -> sp.Expr:
    """Parse a BNGL mathematical expression into SymPy, rejecting unsupported ops."""
    cleaned = expr_str.strip()

    # Normalize observable and parameter references written as calls with no arguments.
    def _strip_empty_call(m: re.Match) -> str:
        ident = m.group(1)
        if ident in local_dict and not callable(local_dict[ident]):
            return ident
        return m.group(0)

    cleaned = re.sub(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*\)", _strip_empty_call, cleaned
    )
    # Detect forbidden function calls before SymPy parses them
    for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", cleaned):
        fname = match.group(1).lower()
        if fname in _FORBIDDEN_FUNC_NAMES:
            raise UnsupportedModelError(
                f"Non-rational/unsupported function {match.group(1)!r} in expression {expr_str!r}"
            )
    # Detect standalone 'time' identifier (unless shadowed by a parameter/observable/function)
    if re.search(r"\btime\b", cleaned) and "time" not in local_dict:
        raise UnsupportedModelError(
            f"Time-dependent expression {expr_str!r} is not supported for structural identifiability"
        )
    try:
        expr = parse_expr(
            cleaned,
            local_dict=local_dict,
            transformations=standard_transformations + (convert_xor, rationalize),
            evaluate=True,
        )
    except Exception as exc:
        raise UnsupportedModelError(
            f"Could not parse symbolic expression {expr_str!r}: {exc}"
        ) from exc
    return expr


def _assert_rational_expr(
    expr: sp.Expr,
    allowed_symbols: set[sp.Symbol],
    context: str,
) -> None:
    """Verify expr is a rational function of allowed_symbols (no transcendentals or non-int powers)."""
    for atom in expr.atoms(sp.Function):
        raise UnsupportedModelError(f"Non-rational function {atom!r} in {context}")
    if expr.has(sp.Piecewise):
        raise UnsupportedModelError(f"Piecewise/discontinuous expression in {context}")
    for pow_node in expr.atoms(sp.Pow):
        base, exp = pow_node.as_base_exp()
        if not exp.is_Integer:
            raise UnsupportedModelError(
                f"Non-integer exponent {pow_node!r} in {context}; "
                "only rational/polynomial rate laws are supported"
            )
    unknown_syms = expr.free_symbols - allowed_symbols
    if unknown_syms:
        names = ", ".join(sorted(s.name for s in unknown_syms))
        raise UnsupportedModelError(f"Unresolved symbols ({names}) in {context}")


def _normalize_output_names(
    model: BioNetGenModel,
    outputs: Optional[Sequence[str]],
) -> list[str]:
    model_obs = [obs.name for obs in model.observables]
    if outputs is None:
        selected = list(model_obs)
    else:
        selected = []
        for raw in outputs:
            name = str(raw).strip()
            if name.startswith("observable:"):
                name = name.split(":", 1)[1].strip()
            selected.append(name)
    if not selected:
        raise ValueError("At least one output observable is required")
    for name in selected:
        if name not in model_obs:
            raise ValueError(f"Unknown observable {name!r}")
    return selected


def extract_symbolic_ode_system(
    model_or_path: Union[BioNetGenModel, str, Path],
    outputs: Optional[Sequence[str]] = None,
    parameters: Optional[Sequence[str]] = None,
    *,
    max_iter: Optional[int] = None,
) -> SymbolicODESystem:
    """Extract an exact symbolic rational ODE system from BNG3's native IR.

    Preserves symbolic compartment volume expressions (e.g. ``volC``,
    ``sa_PM * eff_width``) rather than folding them into numeric literals.
    """
    _require_sympy()
    from bionetgen.model import _cpp

    model = _coerce_model(model_or_path)

    # 1. Reject unsupported model-level features
    if getattr(model, "_algebraic_rules", None):
        raise UnsupportedModelError(
            "Algebraic rules (DAE models) are not supported for structural identifiability"
        )
    if getattr(model._model, "num_events", 0) > 0:
        raise UnsupportedModelError(
            "Discrete events are not supported for structural identifiability"
        )
    for rule in model.reaction_rules:
        if getattr(rule, "has_delay", False):
            raise UnsupportedModelError(
                f"Delay reaction rule {rule.label!r} is not supported for structural identifiability"
            )
    # Pre-screen user-defined functions for non-rational/time-dependent ops before network generation
    for fobj in model.functions:
        f_expr = fobj.expression.to_string().strip()
        for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", f_expr):
            if match.group(1).lower() in _FORBIDDEN_FUNC_NAMES:
                raise UnsupportedModelError(
                    f"Non-rational/unsupported function {match.group(1)!r} in function {fobj.name!r}"
                )
        if re.search(r"\btime\b", f_expr):
            raise UnsupportedModelError(
                f"Time-dependent function {fobj.name!r} is not supported for structural identifiability"
            )

    # 2. Validate outputs and target parameters
    output_names = _normalize_output_names(model, outputs)
    model_param_map = {p.name: p for p in model.parameters}
    raw_param_refs: dict[str, set[str]] = {}
    for name, p_obj in model_param_map.items():
        expr_str = p_obj.expression.to_string().strip()
        tokens = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", expr_str))
        raw_param_refs[name] = (tokens & set(model_param_map.keys())) - {name}

    if parameters is None:
        # Exclude derived parameters (whose defining expression references other
        # model parameters) from the default independent target list so they are
        # symbolically expanded in terms of the free parameters they depend on.
        independent_params = [
            p.name for p in model.parameters if not raw_param_refs[p.name]
        ]
        target_param_names = (
            independent_params
            if independent_params
            else [p.name for p in model.parameters]
        )
    else:
        target_param_names = list(parameters)
    if not target_param_names:
        raise ValueError("At least one parameter is required")
    if len(set(target_param_names)) != len(target_param_names):
        seen: set[str] = set()
        dups = [p for p in target_param_names if p in seen or seen.add(p)]
        raise ValueError(f"Duplicate parameter name(s): {dups}")
    for pname in target_param_names:
        if pname not in model_param_map:
            raise ValueError(f"Unknown parameter {pname!r}")
    target_param_set = set(target_param_names)

    # 3. Generate network and verify convergence
    network = model.generate_network(max_iter=max_iter)
    if not network.generation_converged:
        raise UnsupportedModelError(
            "Reaction network generation did not converge; structural identifiability "
            "requires a finite deterministic ODE network"
        )

    flat = _cpp.jax_ode_flatten(
        model._model, network, list(getattr(model, "_algebraic_rules", None) or [])
    )

    # 4. Build parameter symbol map (target params stay symbolic; fixed params resolved)
    all_param_syms = {name: sp.Symbol(name) for name in model_param_map}
    nominal_param_vals: dict[sp.Symbol, sp.Expr] = {}
    for name, p_obj in model_param_map.items():
        if p_obj.value is not None:
            nominal_param_vals[all_param_syms[name]] = _to_exact_rational(
                float(p_obj.value)
            )

    # Build symbolic dependency map for fixed parameters that may depend on target parameters
    param_expr_resolved: dict[str, sp.Expr] = {}
    for name in target_param_names:
        param_expr_resolved[name] = all_param_syms[name]

    # Compute transitive closure of parameters that depend on any target parameter
    depends_on_target: set[str] = set(target_param_set)
    for _ in range(len(model_param_map) + 1):
        added = False
        for name, refs in raw_param_refs.items():
            if name not in depends_on_target and (refs & depends_on_target):
                depends_on_target.add(name)
                added = True
        if not added:
            break

    # Parse non-target parameter expressions iteratively so expressions like
    # `_InitialConc1 = conc_S_0 * volC` retain `volC` symbolically.
    # If a parameter depends on a target parameter via a non-rational expression
    # (e.g. `k1 = exp(a)`), raise UnsupportedModelError rather than folding numerically!
    raw_fixed = [name for name in model_param_map if name not in target_param_set]
    for _ in range(len(raw_fixed) + 1):
        changed = False
        for name in raw_fixed:
            if name in param_expr_resolved:
                continue
            p_obj = model_param_map[name]
            expr_str = p_obj.expression.to_string().strip()
            if name in depends_on_target:
                parsed = _parse_bngl_expr(expr_str, dict(all_param_syms))
                refs = {s.name for s in parsed.free_symbols}
                if refs.issubset(param_expr_resolved.keys()):
                    subbed = parsed.subs(
                        {all_param_syms[r]: param_expr_resolved[r] for r in refs}
                    )
                    _assert_rational_expr(
                        subbed,
                        {all_param_syms[t] for t in target_param_names},
                        f"derived parameter {name!r} ({expr_str})",
                    )
                    param_expr_resolved[name] = sp.simplify(subbed)
                    changed = True
            else:
                try:
                    parsed = _parse_bngl_expr(expr_str, dict(all_param_syms))
                    if not (parsed.free_symbols - set(all_param_syms.values())):
                        refs = {s.name for s in parsed.free_symbols}
                        if refs.issubset(param_expr_resolved.keys()):
                            subbed = parsed.subs(
                                {
                                    all_param_syms[r]: param_expr_resolved[r]
                                    for r in refs
                                }
                            )
                            param_expr_resolved[name] = sp.simplify(subbed)
                            changed = True
                            continue
                except UnsupportedModelError:
                    pass
        if not changed:
            break
    for name in raw_fixed:
        if name not in param_expr_resolved:
            if name in depends_on_target:
                raise UnsupportedModelError(
                    f"Derived parameter {name!r} depends on target parameter(s) through an unsupported or cyclic expression"
                )
            p_obj = model_param_map[name]
            if p_obj.value is None:
                raise UnsupportedModelError(f"Parameter {name!r} has no numeric value")
            param_expr_resolved[name] = _to_exact_rational(float(p_obj.value))

    # 5. Build state symbols & observable projection expressions
    n_species = int(network.num_species)
    species_names = list(network.species_names)
    fixed_flags = network.species_is_constant
    reserved_state_names = (
        set(model_param_map.keys())
        | set(flat["group_names"])
        | {f.name for f in model.functions}
        | {c.name for c in model.compartments}
    )
    state_syms: list[sp.Symbol] = []
    for i in range(n_species):
        cand = f"x_{i}"
        if cand in reserved_state_names:
            cand = f"__state_x_{i}"
            suffix = 1
            while cand in reserved_state_names:
                cand = f"__state_x_{i}_{suffix}"
                suffix += 1
        reserved_state_names.add(cand)
        state_syms.append(sp.Symbol(cand))

    # Observable linear combinations from flat["group_*"]
    group_names = list(flat["group_names"])
    group_offsets = list(flat["group_offsets"])
    group_species = list(flat["group_species"])
    group_weights = list(flat["group_weights"])

    obs_exprs: dict[str, sp.Expr] = {}
    for g_idx, g_name in enumerate(group_names):
        start = int(group_offsets[g_idx])
        end = int(group_offsets[g_idx + 1])
        expr = sp.Integer(0)
        for k in range(start, end):
            s_idx = int(group_species[k])
            w = _to_exact_rational(float(group_weights[k]))
            expr += w * state_syms[s_idx]
        obs_exprs[g_name] = expr

    # 6. Extract symbolic compartment volumes from native IR (with BNGL text fallback)
    comp_vol_expr_strs: dict[str, str] = {}
    if model.compartments:
        try:
            from bionetgen.bngir import _compartment_volume_expressions

            comp_vol_expr_strs.update(_compartment_volume_expressions(model._model))
        except Exception:
            pass
        preserved = getattr(model, "_compartment_volume_expressions", None)
        if isinstance(preserved, dict):
            for k, v in preserved.items():
                comp_vol_expr_strs.setdefault(str(k), str(v))
        if len(comp_vol_expr_strs) < len(model.compartments):
            bngl_text = model.to_bngl()
            known_comp_names = {c.name for c in model.compartments}
            comp_specs = _parse_compartments_from_bngl(
                bngl_text, known_compartments=known_comp_names
            )
            for cname, (_, vol_str) in comp_specs.items():
                comp_vol_expr_strs.setdefault(cname, vol_str)

    comp_dim: dict[str, int] = {}
    comp_vol_sym: dict[str, sp.Expr] = {}
    npq_opt = getattr(model._model, "options", {}).get("NumberPerQuantityUnit")
    npq_factor = (
        _to_exact_rational(float(npq_opt)) if npq_opt is not None else sp.Integer(1)
    )

    for comp in model.compartments:
        comp_dim[comp.name] = int(comp.dimension)
        if comp.name in comp_vol_expr_strs:
            vol_str = comp_vol_expr_strs[comp.name]
            vol_expr = _parse_bngl_expr(vol_str, dict(param_expr_resolved))
            _assert_rational_expr(
                vol_expr,
                {all_param_syms[t] for t in target_param_names},
                f"compartment volume for {comp.name!r} ({vol_str})",
            )
            comp_vol_sym[comp.name] = vol_expr * npq_factor
        else:
            comp_vol_sym[comp.name] = (
                _to_exact_rational(float(comp.volume)) * npq_factor
            )

    species_comp = [_species_compartment_name(sn) for sn in species_names]

    # 7. Parse user-defined functions (inlining observables and parameters)
    base_local: dict[str, Any] = {}
    base_local.update(param_expr_resolved)
    base_local.update(obs_exprs)

    model_functions = {f.name: f for f in model.functions}

    def _expand_functions(text: str, depth: int = 0) -> str:
        if depth > 16:
            raise UnsupportedModelError(
                "Recursive user-defined functions are not supported"
            )
        out = text
        for fname, fobj in model_functions.items():
            # Match 0-arg calls: fname()
            if not fobj.args:
                body = fobj.expression.to_string().strip()
                pat = rf"\b{re.escape(fname)}\s*\(\s*\)"
                if re.search(pat, out):
                    out = re.sub(pat, f"({body})", out)
                    return _expand_functions(out, depth + 1)
                # Bare function name reference
                pat_bare = rf"\b{re.escape(fname)}\b"
                if re.search(pat_bare, out):
                    out = re.sub(pat_bare, f"({body})", out)
                    return _expand_functions(out, depth + 1)
        return out

    # 8. Build symbolic initial conditions (preserving target parameters in seed amounts
    #    and summing duplicate seed entries mapped to the same generated species)
    initial_conditions: dict[sp.Symbol, sp.Expr] = {
        s: sp.Integer(0) for s in state_syms
    }
    flat_init = list(flat["initial_state"])
    seed_list = list(model.seed_species)

    seed_mapping: Optional[list[tuple[int, int]]] = None
    try:
        from bionetgen.jax_ode import _resolve_seed_species_indices

        seed_mapping = _resolve_seed_species_indices(model, model._model, species_names)
    except Exception:
        seed_mapping = None

    if seed_mapping is not None:
        mapped_species: set[int] = set()
        for seed_idx, sp_idx in seed_mapping:
            amt_str = seed_list[seed_idx].amount.to_string().strip()
            amt_tokens = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", amt_str))
            if amt_tokens & depends_on_target:
                parsed_amt = _parse_bngl_expr(amt_str, dict(param_expr_resolved))
                _assert_rational_expr(
                    parsed_amt,
                    {all_param_syms[t] for t in target_param_names},
                    f"initial condition for {species_names[sp_idx]!r} ({amt_str})",
                )
            else:
                try:
                    parsed_amt = _parse_bngl_expr(amt_str, dict(param_expr_resolved))
                except UnsupportedModelError:
                    # Pure constant non-rational seed (does not depend on target parameters)
                    parsed_amt = _to_exact_rational(
                        float(seed_list[seed_idx].amount.evaluate())
                    )
            initial_conditions[state_syms[sp_idx]] += parsed_amt
            mapped_species.add(sp_idx)
        for idx in range(n_species):
            if idx not in mapped_species:
                initial_conditions[state_syms[idx]] = _to_exact_rational(
                    float(flat_init[idx])
                )
    else:
        for idx in range(n_species):
            if idx < len(seed_list):
                amt_str = seed_list[idx].amount.to_string().strip()
                amt_tokens = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", amt_str))
                if amt_tokens & depends_on_target:
                    parsed_amt = _parse_bngl_expr(amt_str, dict(param_expr_resolved))
                    _assert_rational_expr(
                        parsed_amt,
                        {all_param_syms[t] for t in target_param_names},
                        f"initial condition for {species_names[idx]!r} ({amt_str})",
                    )
                    initial_conditions[state_syms[idx]] = parsed_amt
                    continue
                try:
                    parsed_amt = _parse_bngl_expr(amt_str, dict(param_expr_resolved))
                    initial_conditions[state_syms[idx]] = parsed_amt
                    continue
                except UnsupportedModelError:
                    pass
            initial_conditions[state_syms[idx]] = _to_exact_rational(
                float(flat_init[idx])
            )

    # 9. Assemble symbolic ODEs from reactions
    odes: list[sp.Expr] = [sp.Integer(0) for _ in range(n_species)]
    rate_laws = list(network.reaction_rate_laws)
    stat_factors = list(network.reaction_factors)
    participants = list(network.reaction_participants)
    total_rate_flags = [bool(f) for f in flat["total_rate"]]
    abs_flux_flags = [bool(f) for f in flat["absolute_flux"]]
    time_dep_flags = [bool(f) for f in flat["time_dependent_rates"]]
    raw_rxn_flags = getattr(network, "reaction_flags", None)
    non_consuming_flags = [
        (
            bool(raw_rxn_flags[i][0])
            if raw_rxn_flags is not None and i < len(raw_rxn_flags)
            else False
        )
        for i in range(len(participants))
    ]
    authored_total_rate_flags = [
        (
            bool(raw_rxn_flags[i][2])
            if raw_rxn_flags is not None and i < len(raw_rxn_flags)
            else False
        )
        for i in range(len(participants))
    ]

    allowed_syms = set(state_syms) | {all_param_syms[n] for n in target_param_names}

    for rxn_idx, (reactants, products) in enumerate(participants):
        if time_dep_flags[rxn_idx]:
            raise UnsupportedModelError(
                f"Time-dependent rate law {rate_laws[rxn_idx]!r} is not supported"
            )
        rate_str = rate_laws[rxn_idx].strip()
        stat = _to_exact_rational(float(stat_factors[rxn_idx]))

        # Compute symbolic compartment volume scaling factor
        vol_scale: sp.Expr = sp.Integer(1)
        if comp_dim:
            if reactants:
                r_geoms = []
                for s_idx in reactants:
                    cname = species_comp[s_idx] if s_idx < len(species_comp) else None
                    if cname and cname in comp_dim:
                        r_geoms.append((comp_dim[cname], comp_vol_sym[cname]))
                if len(r_geoms) > 1:
                    anchor = next(
                        (i for i, (d, _) in enumerate(r_geoms) if d == 2), None
                    )
                    if anchor is None:
                        anchor = next(
                            (i for i, (d, _) in enumerate(r_geoms) if d == 3), 0
                        )
                    for i, (_, vol_expr) in enumerate(r_geoms):
                        if i != anchor:
                            vol_scale = vol_scale / vol_expr
            elif products:
                p_comps = [
                    species_comp[s_idx] if s_idx < len(species_comp) else None
                    for s_idx in products
                ]
                if (
                    p_comps
                    and all(c and c == p_comps[0] for c in p_comps)
                    and p_comps[0] in comp_vol_sym
                ):
                    vol_scale = comp_vol_sym[p_comps[0]]

        # Handle special BNGL rate laws: Sat(Vmax, Km), MM(kcat, Km), Hill(Vmax, K, n)
        sat_match = re.match(r"^(Sat|MM)\s*\((.+)\)$", rate_str)
        hill_match = re.match(r"^Hill\s*\((.+)\)$", rate_str)
        if sat_match:
            law_kind = sat_match.group(1)
            args = _split_top_level_args(sat_match.group(2))
            if len(args) != 2:
                raise UnsupportedModelError(
                    f"Unsupported {law_kind} rate law: {rate_str!r}"
                )
            if not reactants:
                raise UnsupportedModelError(
                    f"{law_kind} rate law requires at least one reactant"
                )
            if law_kind == "MM" and len(reactants) >= 2:
                raise UnsupportedModelError(
                    f"Multi-reactant MM rate law {rate_str!r} uses a non-rational square-root "
                    "quasi-steady-state expression in BioNetGen and is not supported for "
                    "rational structural identifiability"
                )
            k_expr = _parse_bngl_expr(_expand_functions(args[0]), base_local)
            km_expr = _parse_bngl_expr(_expand_functions(args[1]), base_local)
            s_expr = state_syms[reactants[0]]
            other_prod = sp.Integer(1)
            for s_idx in reactants[1:]:
                other_prod *= state_syms[s_idx]
            prefix = (
                sp.Integer(1)
                if authored_total_rate_flags[rxn_idx]
                else stat * vol_scale
            )
            flux = prefix * k_expr * s_expr * other_prod / (km_expr + s_expr)
        elif hill_match:
            args = _split_top_level_args(hill_match.group(1))
            if len(args) != 3:
                raise UnsupportedModelError(f"Unsupported Hill rate law: {rate_str!r}")
            if not reactants:
                raise UnsupportedModelError(
                    "Hill rate law requires at least one reactant"
                )
            vmax_e = _parse_bngl_expr(_expand_functions(args[0]), base_local)
            kh_e = _parse_bngl_expr(_expand_functions(args[1]), base_local)
            n_e = _parse_bngl_expr(_expand_functions(args[2]), base_local)
            if not n_e.is_Integer or int(n_e) <= 0:
                raise UnsupportedModelError(
                    f"Hill rate law with non-integer exponent {n_e!r} is not rational"
                )
            n_int = int(n_e)
            s_expr = state_syms[reactants[0]]
            other_prod = sp.Integer(1)
            for s_idx in reactants[1:]:
                other_prod *= state_syms[s_idx]
            prefix = (
                sp.Integer(1)
                if authored_total_rate_flags[rxn_idx]
                else stat * vol_scale
            )
            flux = (
                prefix
                * vmax_e
                * (s_expr**n_int)
                * other_prod
                / (kh_e**n_int + s_expr**n_int)
            )
        else:
            expanded_rate = _expand_functions(rate_str)
            rate_sym = _parse_bngl_expr(expanded_rate, base_local)
            if abs_flux_flags[rxn_idx]:
                # Atomizer absolute flux: complete flux, omits stat, vol_scale, and reactant product
                flux = rate_sym
            elif total_rate_flags[rxn_idx]:
                # BNGL TotalRate modifier: omits stat and vol_scale, keeps reactant product
                mass_action_prod = sp.Integer(1)
                for s_idx in reactants:
                    mass_action_prod *= state_syms[s_idx]
                flux = rate_sym * mass_action_prod
            else:
                mass_action_prod = sp.Integer(1)
                for s_idx in reactants:
                    mass_action_prod *= state_syms[s_idx]
                flux = stat * vol_scale * rate_sym * mass_action_prod

        _assert_rational_expr(flux, allowed_syms, f"reaction {rxn_idx} ({rate_str})")

        if not non_consuming_flags[rxn_idx]:
            for s_idx in reactants:
                if not fixed_flags[s_idx]:
                    odes[s_idx] -= flux
        for s_idx in products:
            if not fixed_flags[s_idx]:
                odes[s_idx] += flux

    # Substitute constant species with their initial condition expressions
    const_subs = {
        state_syms[i]: initial_conditions[state_syms[i]]
        for i in range(n_species)
        if fixed_flags[i]
    }
    if const_subs:
        odes = [ode.subs(const_subs) for ode in odes]
        obs_exprs = {k: v.subs(const_subs) for k, v in obs_exprs.items()}

    # Drop constant species from dynamic state vector
    dyn_indices = [i for i in range(n_species) if not fixed_flags[i]]
    dyn_states = [state_syms[i] for i in dyn_indices]
    dyn_names = [species_names[i] for i in dyn_indices]
    dyn_odes = [sp.cancel(odes[i]) for i in dyn_indices]
    dyn_ics = {state_syms[i]: initial_conditions[state_syms[i]] for i in dyn_indices}
    selected_outputs = {name: sp.cancel(obs_exprs[name]) for name in output_names}

    target_syms = [all_param_syms[n] for n in target_param_names]
    dyn_allowed = set(dyn_states) | set(target_syms)
    for idx, ode in enumerate(dyn_odes):
        _assert_rational_expr(ode, dyn_allowed, f"ODE for {dyn_names[idx]}")
    for name, expr in selected_outputs.items():
        _assert_rational_expr(expr, dyn_allowed, f"output {name}")

    return SymbolicODESystem(
        states=dyn_states,
        state_names=dyn_names,
        odes=dyn_odes,
        outputs=selected_outputs,
        parameters=target_syms,
        parameter_names=target_param_names,
        initial_conditions=dyn_ics,
        nominal_parameter_values=nominal_param_vals,
        compartment_volumes=comp_vol_sym,
    )


# ---------------------------------------------------------------------------
# Exact Modular Arithmetic & Truncated Power-Series (Jet) Engine
# ---------------------------------------------------------------------------


def _mod_inv(a: int, p: int) -> int:
    a %= p
    if a == 0:
        raise ZeroDivisionError("Zero denominator modulo p")
    return pow(a, p - 2, p)


def _jet_add(a: list[int], b: list[int], p: int) -> list[int]:
    return [(x + y) % p for x, y in zip(a, b)]


def _jet_sub(a: list[int], b: list[int], p: int) -> list[int]:
    return [(x - y) % p for x, y in zip(a, b)]


def _jet_mul(a: list[int], b: list[int], p: int) -> list[int]:
    n = len(a)
    out = [0] * n
    for i in range(n):
        ai = a[i]
        if ai == 0:
            continue
        for j in range(n - i):
            out[i + j] = (out[i + j] + ai * b[j]) % p
    return out


def _jet_div(a: list[int], b: list[int], p: int) -> list[int]:
    n = len(a)
    inv_b0 = _mod_inv(b[0], p)
    out = [0] * n
    for k in range(n):
        acc = a[k]
        for j in range(1, k + 1):
            acc = (acc - b[j] * out[k - j]) % p
        out[k] = (acc * inv_b0) % p
    return out


def _jet_pow(a: list[int], exp: int, p: int) -> list[int]:
    n = len(a)
    if exp == 0:
        out = [0] * n
        out[0] = 1
        return out
    if exp < 0:
        inv_a = _jet_div([1] + [0] * (n - 1), a, p)
        return _jet_pow(inv_a, -exp, p)
    res = [0] * n
    res[0] = 1
    base = list(a)
    e = exp
    while e > 0:
        if e & 1:
            res = _jet_mul(res, base, p)
        e >>= 1
        if e > 0:
            base = _jet_mul(base, base, p)
    return res


def _eval_expr_mod_scalar(expr: sp.Expr, env: dict[sp.Symbol, int], p: int) -> int:
    if expr.is_Integer:
        return int(expr) % p
    if expr.is_Rational:
        return (int(expr.p) * _mod_inv(int(expr.q), p)) % p
    if expr.is_Float:
        rat = _to_exact_rational(float(expr))
        return (int(rat.p) * _mod_inv(int(rat.q), p)) % p
    if expr.is_Symbol:
        return env[expr] % p
    if expr.is_Add:
        acc = 0
        for arg in expr.args:
            acc = (acc + _eval_expr_mod_scalar(arg, env, p)) % p
        return acc
    if expr.is_Mul:
        acc = 1
        for arg in expr.args:
            acc = (acc * _eval_expr_mod_scalar(arg, env, p)) % p
        return acc
    if expr.is_Pow:
        base, exp = expr.as_base_exp()
        if not exp.is_Integer:
            raise UnsupportedModelError(
                f"Non-integer exponent {expr!r} in modular evaluation"
            )
        b_val = _eval_expr_mod_scalar(base, env, p)
        e_int = int(exp)
        if e_int < 0:
            return pow(_mod_inv(b_val, p), -e_int, p)
        return pow(b_val, e_int, p)
    raise UnsupportedModelError(
        f"Unsupported expression node {expr!r} in modular evaluation"
    )


def _eval_expr_mod_jet(
    expr: sp.Expr,
    jet_env: dict[sp.Symbol, list[int]],
    order: int,
    p: int,
) -> list[int]:
    """Evaluate a rational SymPy expression on truncated power series of length `order`."""
    if expr.is_Integer:
        out = [0] * order
        out[0] = int(expr) % p
        return out
    if expr.is_Rational:
        out = [0] * order
        out[0] = (int(expr.p) * _mod_inv(int(expr.q), p)) % p
        return out
    if expr.is_Float:
        rat = _to_exact_rational(float(expr))
        out = [0] * order
        out[0] = (int(rat.p) * _mod_inv(int(rat.q), p)) % p
        return out
    if expr.is_Symbol:
        return jet_env[expr][:order]
    if expr.is_Add:
        acc = [0] * order
        for arg in expr.args:
            acc = _jet_add(acc, _eval_expr_mod_jet(arg, jet_env, order, p), p)
        return acc
    if expr.is_Mul:
        acc = [0] * order
        acc[0] = 1
        for arg in expr.args:
            acc = _jet_mul(acc, _eval_expr_mod_jet(arg, jet_env, order, p), p)
        return acc
    if expr.is_Pow:
        base, exp = expr.as_base_exp()
        if not exp.is_Integer:
            raise UnsupportedModelError(
                f"Non-integer exponent {expr!r} in jet evaluation"
            )
        b_jet = _eval_expr_mod_jet(base, jet_env, order, p)
        return _jet_pow(b_jet, int(exp), p)
    raise UnsupportedModelError(
        f"Unsupported expression node {expr!r} in jet evaluation"
    )


def _rref_and_nullspace_mod(
    matrix: list[list[int]], n_cols: int, p: int
) -> tuple[int, list[int], list[list[int]]]:
    """Exact RREF and nullspace basis over GF(p).

    Returns (rank, pivot_cols, nullspace_basis_vectors).
    """
    A = [row[:] for row in matrix]
    n_rows = len(A)
    pivot_cols: list[int] = []
    r = 0
    for c in range(n_cols):
        if r >= n_rows:
            break
        piv = None
        for i in range(r, n_rows):
            if A[i][c] % p != 0:
                piv = i
                break
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv_p = _mod_inv(A[r][c], p)
        A[r] = [(v * inv_p) % p for v in A[r]]
        for i in range(n_rows):
            if i != r and A[i][c] != 0:
                factor = A[i][c]
                A[i] = [(A[i][j] - factor * A[r][j]) % p for j in range(n_cols)]
        pivot_cols.append(c)
        r += 1

    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(n_cols) if c not in pivot_set]
    nullspace: list[list[int]] = []
    for fc in free_cols:
        vec = [0] * n_cols
        vec[fc] = 1
        for row_idx, pc in enumerate(pivot_cols):
            vec[pc] = (-A[row_idx][fc]) % p
        nullspace.append(vec)
    return len(pivot_cols), pivot_cols, nullspace


def _compute_modular_identifiability_matrix(
    ode_sys: SymbolicODESystem,
    unknown_ic_indices: list[int],
    prime: int,
    seed_offset: int,
    max_order: int,
) -> tuple[list[list[int]], dict[sp.Symbol, int], int]:
    """Compute exact Observability-Identifiability Jacobian O_K over GF(p) via jet propagation."""
    n = len(ode_sys.states)
    n_params = len(ode_sys.parameters)
    n_unk_ic = len(unknown_ic_indices)
    n_unknowns = n_unk_ic + n_params

    # Deterministic pseudo-random generic point in GF(p)
    state_rng = (1234567 + 99991 * seed_offset) % prime

    def _next_rand() -> int:
        nonlocal state_rng
        state_rng = (1103515245 * state_rng + 12345) % prime
        return state_rng if state_rng != 0 else 7

    # Assign generic non-zero values to parameters and unknown ICs
    point: dict[sp.Symbol, int] = {}
    for sym in ode_sys.parameters:
        point[sym] = _next_rand()

    unk_ic_set = set(unknown_ic_indices)
    ic_vals: list[int] = [0] * n
    # Also compute d(x_i(0))/d(z_u) for known ICs that depend on target parameters
    ic_sens: list[list[int]] = [[0] * n_unknowns for _ in range(n)]
    for i in range(n):
        if i in unk_ic_set:
            ic_vals[i] = _next_rand()
            u_idx = unknown_ic_indices.index(i)
            ic_sens[i][u_idx] = 1
            point[ode_sys.states[i]] = ic_vals[i]
        else:
            ic_expr = ode_sys.initial_conditions[ode_sys.states[i]]
            ic_vals[i] = _eval_expr_mod_scalar(ic_expr, point, prime)
            point[ode_sys.states[i]] = ic_vals[i]
            for j, psym in enumerate(ode_sys.parameters):
                deriv_expr = sp.diff(ic_expr, psym)
                if deriv_expr != 0:
                    ic_sens[i][n_unk_ic + j] = _eval_expr_mod_scalar(
                        deriv_expr, point, prime
                    )

    # Precompute symbolic partial derivatives df_i/dx_j, df_i/dp_j, dh_m/dx_j, dh_m/dp_j
    df_dx = [
        [sp.diff(ode_sys.odes[i], ode_sys.states[j]) for j in range(n)]
        for i in range(n)
    ]
    df_dp = [
        [sp.diff(ode_sys.odes[i], ode_sys.parameters[j]) for j in range(n_params)]
        for i in range(n)
    ]
    out_list = list(ode_sys.outputs.values())
    dh_dx = [[sp.diff(h, ode_sys.states[j]) for j in range(n)] for h in out_list]
    dh_dp = [
        [sp.diff(h, ode_sys.parameters[j]) for j in range(n_params)] for h in out_list
    ]

    # Power-series coefficients for states X[i][0..K] and sensitivities S[u][i][0..K]
    K = max_order
    X = [[0] * (K + 1) for _ in range(n)]
    for i in range(n):
        X[i][0] = ic_vals[i]

    # Step 1: Propagate state Taylor series X(t) up to order K
    for k in range(K):
        jet_env: dict[sp.Symbol, list[int]] = {
            ode_sys.states[i]: X[i][: k + 1] for i in range(n)
        }
        for psym in ode_sys.parameters:
            jet_env[psym] = [point[psym]] + [0] * k
        inv_k1 = _mod_inv(k + 1, prime)
        for i in range(n):
            f_jet = _eval_expr_mod_jet(ode_sys.odes[i], jet_env, k + 1, prime)
            X[i][k + 1] = (f_jet[k] * inv_k1) % prime

    # Step 2: Evaluate Jacobian series Jx[i][j](t) and Jp[i][j](t) once up to order K
    full_env: dict[sp.Symbol, list[int]] = {ode_sys.states[i]: X[i] for i in range(n)}
    for psym in ode_sys.parameters:
        full_env[psym] = [point[psym]] + [0] * K

    Jx = [
        [
            (
                _eval_expr_mod_jet(df_dx[i][j], full_env, K, prime)
                if df_dx[i][j] != 0
                else None
            )
            for j in range(n)
        ]
        for i in range(n)
    ]
    Jp = [
        [
            (
                _eval_expr_mod_jet(df_dp[i][j], full_env, K, prime)
                if df_dp[i][j] != 0
                else None
            )
            for j in range(n_params)
        ]
        for i in range(n)
    ]

    # Step 3: Propagate first-order sensitivity jets S[u][i][0..K] for each unknown u
    S = [[[0] * (K + 1) for _ in range(n)] for _ in range(n_unknowns)]
    for u in range(n_unknowns):
        for i in range(n):
            S[u][i][0] = ic_sens[i][u]
        p_idx = u - n_unk_ic if u >= n_unk_ic else -1
        for k in range(K):
            inv_k1 = _mod_inv(k + 1, prime)
            for i in range(n):
                acc = (
                    Jp[i][p_idx][k] if (p_idx >= 0 and Jp[i][p_idx] is not None) else 0
                )
                for j in range(n):
                    jx_ij = Jx[i][j]
                    if jx_ij is None:
                        continue
                    sj = S[u][j]
                    # Convolution coefficient k of jx_ij * sj
                    conv = 0
                    for m in range(k + 1):
                        if sj[m] != 0 and jx_ij[k - m] != 0:
                            conv = (conv + jx_ij[k - m] * sj[m]) % prime
                    acc = (acc + conv) % prime
                S[u][i][k + 1] = (acc * inv_k1) % prime

    # Step 4: Evaluate output sensitivity rows O_K
    Hx = [
        [
            (
                _eval_expr_mod_jet(dh_dx[m][j], full_env, K + 1, prime)
                if dh_dx[m][j] != 0
                else None
            )
            for j in range(n)
        ]
        for m in range(len(out_list))
    ]
    Hp = [
        [
            (
                _eval_expr_mod_jet(dh_dp[m][j], full_env, K + 1, prime)
                if dh_dp[m][j] != 0
                else None
            )
            for j in range(n_params)
        ]
        for m in range(len(out_list))
    ]

    rows: list[list[int]] = []
    for k in range(K + 1):
        for m in range(len(out_list)):
            row = [0] * n_unknowns
            for u in range(n_unknowns):
                p_idx = u - n_unk_ic if u >= n_unk_ic else -1
                acc = (
                    Hp[m][p_idx][k] if (p_idx >= 0 and Hp[m][p_idx] is not None) else 0
                )
                for j in range(n):
                    hx_mj = Hx[m][j]
                    if hx_mj is None:
                        continue
                    sj = S[u][j]
                    conv = 0
                    for r in range(k + 1):
                        if sj[r] != 0 and hx_mj[k - r] != 0:
                            conv = (conv + hx_mj[k - r] * sj[r]) % prime
                    acc = (acc + conv) % prime
                row[u] = acc
            rows.append(row)

    return rows, point, K


def _collect_model_integer_constants(ode_sys: SymbolicODESystem) -> set[int]:
    """Collect nonzero integer constants appearing in the ODE system."""
    ints: set[int] = set()
    exprs: list[sp.Expr] = list(ode_sys.odes) + list(ode_sys.outputs.values())
    exprs.extend(ode_sys.initial_conditions.values())
    for expr in exprs:
        for atom in expr.atoms(sp.Integer, sp.Rational):
            if isinstance(atom, sp.Integer):
                v = abs(int(atom))
                if v > 1:
                    ints.add(v)
            elif isinstance(atom, sp.Rational):
                p_val = abs(int(atom.p))
                q_val = abs(int(atom.q))
                if p_val > 1:
                    ints.add(p_val)
                if q_val > 1:
                    ints.add(q_val)
    return ints


def _assess_local_identifiability_modular(
    ode_sys: SymbolicODESystem,
    unknown_ic_indices: list[int],
) -> tuple[
    dict[str, bool], list[list[int]], list[list[int]], dict[sp.Symbol, int], int, int
]:
    """Determine exact local identifiability of each target parameter over GF(p).

    Returns:
        (local_flags, O_rows, nullspace, point, prime_used, effective_order)
    """
    n = len(ode_sys.states)
    p = len(ode_sys.parameters)
    n_unk_ic = len(unknown_ic_indices)
    n_unknowns = n_unk_ic + p
    # Sedoglavic bound + extra margin for degenerate known ICs (e.g. x_i(0) = 0).
    base_max_order = max(4, n + p + 2 if n_unk_ic == n else 2 * n + p + 2)
    # Filter out any prime that divides a nonzero integer constant in the model
    # so modular reduction cannot accidentally annihilate a parameter coefficient.
    model_ints = _collect_model_integer_constants(ode_sys)
    candidate_primes = [
        pr for pr in _PRIMES if not any(c % pr == 0 for c in model_ints)
    ]
    next_p = max(_PRIMES) + 2
    while len(candidate_primes) < len(_PRIMES):
        next_p = int(sp.nextprime(next_p))
        if not any(c % next_p == 0 for c in model_ints):
            candidate_primes.append(next_p)

    def _run_primes(max_order: int):
        res = []
        for p_idx, prime in enumerate(candidate_primes):
            for attempt in range(5):
                try:
                    rows, point, K = _compute_modular_identifiability_matrix(
                        ode_sys,
                        unknown_ic_indices,
                        prime,
                        seed_offset=p_idx * 17 + attempt + 1,
                        max_order=max_order,
                    )
                    rank, pivots, nullspace = _rref_and_nullspace_mod(
                        rows, n_unknowns, prime
                    )
                    # Find smallest order k_eff achieving full rank
                    n_out = len(ode_sys.outputs)
                    k_eff = K
                    for k_try in range(K + 1):
                        r_try, _, _ = _rref_and_nullspace_mod(
                            rows[: (k_try + 1) * n_out], n_unknowns, prime
                        )
                        if r_try == rank:
                            k_eff = k_try
                            break
                    local_flags = {}
                    for j, pname in enumerate(ode_sys.parameter_names):
                        col = n_unk_ic + j
                        is_local = all(vec[col] == 0 for vec in nullspace)
                        local_flags[pname] = is_local
                    res.append((local_flags, rows, nullspace, point, prime, k_eff))
                    break
                except ZeroDivisionError:
                    continue
        return res

    max_order = base_max_order
    results_by_prime = _run_primes(max_order)
    if not results_by_prime:
        raise UnsupportedModelError(
            "Model denominators vanish identically at generic parameter values"
        )

    # For known (possibly degenerate, e.g. zero) initial conditions, polynomial
    # cascades can have vanishing order exceeding 2*n + p + 2 (e.g. d^n - 1).
    # Adaptively extend max_order when some unknowns remain unidentifiable.
    if n_unk_ic < n:
        min_null = min(len(r[2]) for r in results_by_prime)
        cap_order = min(40, max(24, 4 * n + 2 * p + 8))
        while min_null > 0 and max_order < cap_order:
            next_order = min(cap_order, max_order * 2)
            ext_results = _run_primes(next_order)
            if not ext_results:
                break
            ext_min_null = min(len(r[2]) for r in ext_results)
            if ext_min_null < min_null:
                results_by_prime = ext_results
                min_null = ext_min_null
                max_order = next_order
            else:
                break

    # Select only primes achieving the maximum Jacobian rank (smallest nullspace
    # dimension). A bad prime can zero out a column and falsely mark a dependent
    # parameter as locally identifiable without changing rank, so merge per-parameter
    # flags by intersection (all) across max-rank primes rather than union (any).
    min_null_dim = min(len(r[2]) for r in results_by_prime)
    max_rank_results = [r for r in results_by_prime if len(r[2]) == min_null_dim]
    merged = {}
    for pname in ode_sys.parameter_names:
        merged[pname] = all(r[0][pname] for r in max_rank_results)
    best = next(
        (r for r in max_rank_results if r[0] == merged),
        max_rank_results[0],
    )
    return merged, best[1], best[2], best[3], best[4], best[5]


# ---------------------------------------------------------------------------
# Global vs Local Identifiability via Exact Symbolic Taylor / Gröbner System
# ---------------------------------------------------------------------------


class _SymbolicBudgetExceeded(Exception):
    """Raised when symbolic Lie-derivative or polynomial algebra exceeds budget."""


def _symbolic_taylor_outputs(
    ode_sys: SymbolicODESystem,
    unknown_ic_indices: list[int],
    order: int,
    *,
    max_ops: int = 1500,
    deadline: Optional[float] = None,
) -> tuple[list[sp.Expr], list[sp.Symbol]]:
    """Compute symbolic Taylor coefficients y_m^(k)(0) / k! up to `order`."""
    import time

    n = len(ode_sys.states)
    unk_ic_set = set(unknown_ic_indices)
    x0_syms: list[sp.Symbol] = []
    # State Taylor coefficients X[i][k]
    X: list[list[sp.Expr]] = [[sp.Integer(0)] * (order + 1) for _ in range(n)]
    reserved_ic_names = {s.name for s in ode_sys.states} | {
        p.name for p in ode_sys.parameters
    }
    for i in range(n):
        if i in unk_ic_set:
            cand = f"_x0_{i}"
            if cand in reserved_ic_names:
                cand = f"__ic_x0_{i}"
                suffix = 1
                while cand in reserved_ic_names:
                    cand = f"__ic_x0_{i}_{suffix}"
                    suffix += 1
            reserved_ic_names.add(cand)
            s0 = sp.Symbol(cand)
            x0_syms.append(s0)
            X[i][0] = s0
        else:
            X[i][0] = ode_sys.initial_conditions[ode_sys.states[i]]

    # Use symbolic Lie derivatives for compact exact expressions:
    # y_m^(k) = L_f^k h_m evaluated at x = X[:][0]
    sub_init = {ode_sys.states[i]: X[i][0] for i in range(n)}
    coeffs: list[sp.Expr] = []
    out_list = list(ode_sys.outputs.values())
    current_lie = list(out_list)
    for k in range(order + 1):
        if deadline is not None and time.monotonic() > deadline:
            raise _SymbolicBudgetExceeded("Lie derivative time budget exceeded")
        for expr in current_lie:
            if int(sp.count_ops(expr)) > max_ops:
                raise _SymbolicBudgetExceeded("Lie derivative expression too large")
            c_expr = sp.cancel(expr.subs(sub_init))
            if int(sp.count_ops(c_expr)) > max_ops:
                raise _SymbolicBudgetExceeded("Taylor coefficient expression too large")
            coeffs.append(c_expr)
        if k < order:
            next_lie = []
            for expr in current_lie:
                if deadline is not None and time.monotonic() > deadline:
                    raise _SymbolicBudgetExceeded("Lie derivative time budget exceeded")
                deriv = sp.Integer(0)
                for i in range(n):
                    d_i = sp.diff(expr, ode_sys.states[i])
                    if d_i != 0:
                        deriv += d_i * ode_sys.odes[i]
                if int(sp.count_ops(deriv)) > max_ops * 2:
                    raise _SymbolicBudgetExceeded("Lie derivative expression too large")
                next_lie.append(sp.cancel(deriv))
            current_lie = next_lie
    return coeffs, x0_syms


def _assess_global_identifiability(
    ode_sys: SymbolicODESystem,
    unknown_ic_indices: list[int],
    local_flags: dict[str, bool],
    nullspace_mod: list[list[int]],
    k_eff: int,
) -> tuple[dict[str, str], list[sp.Expr], str, list[dict[sp.Symbol, sp.Expr]]]:
    """Distinguish globally vs locally identifiable parameters using exact algebra.

    Returns (classifications, symbolic_taylor_coeffs, status, valid_sols).
    """
    import time

    classifications: dict[str, str] = {}
    local_params = [p for p in ode_sys.parameter_names if local_flags[p]]
    for p in ode_sys.parameter_names:
        if not local_flags[p]:
            classifications[p] = NON_IDENTIFIABLE

    deadline = time.monotonic() + 10.0

    def _inconclusive_or_non_id_fallback(
        cur_coeffs: list[sp.Expr],
    ) -> tuple[dict[str, str], list[sp.Expr], str, list[dict[sp.Symbol, sp.Expr]]]:
        n_unknowns = len(unknown_ic_indices) + len(ode_sys.parameters)
        # Only declare "exact" when no parameter is locally identifiable AND the
        # identifiability matrix has zero rank (so no identifiable combinations exist).
        # Otherwise, parameter combinations were not globally verified -> inconclusive.
        if not local_params and len(nullspace_mod) == n_unknowns:
            return classifications, cur_coeffs, "exact", []
        for p in local_params:
            classifications[p] = LOCALLY_IDENTIFIABLE
        return classifications, cur_coeffs, "inconclusive", []

    # Limit symbolic Lie derivative order for tractability
    n_states = len(ode_sys.states)
    max_states = 6 if local_params else 5
    max_k = min(20, max(8, k_eff + 3)) if local_params else 5
    if n_states > max_states or k_eff > max_k:
        return _inconclusive_or_non_id_fallback([])

    param_by_name = {p.name: p for p in ode_sys.parameters}

    # Candidate generic rational point seeds (numerator offset, denominator) so we
    # can avoid singular/branch fibers where the Jacobian at z* is rank-deficient.
    point_seeds = [
        (3, 2),
        (5, 3),
        (7, 2),
        (11, 3),
        (13, 5),
        (17, 7),
    ]

    def _build_z_star(
        syms: list[sp.Symbol], start_prime: int, denom: int
    ) -> dict[sp.Symbol, sp.Rational]:
        pts: dict[sp.Symbol, sp.Rational] = {}
        pv = start_prime
        for sym in syms:
            pts[sym] = sp.Rational(pv, denom)
            pv = int(sp.nextprime(pv))
        return pts

    def _build_fiber_system(
        coeffs: list[sp.Expr],
        all_unk_syms: list[sp.Symbol],
        free_indices: set[int],
        active_syms: list[sp.Symbol],
        z_star: dict[sp.Symbol, sp.Rational],
    ) -> Optional[tuple[list[sp.Expr], list[sp.Expr], dict[sp.Symbol, sp.Rational]]]:
        fixed_trbasis_subs = {
            all_unk_syms[c]: z_star[all_unk_syms[c]] for c in free_indices
        }
        poly_eqs: list[sp.Expr] = []
        denoms: list[sp.Expr] = []
        total_poly_ops = 0
        for c_expr in coeffs:
            if time.monotonic() > deadline:
                return None
            c_sub = sp.cancel(c_expr.subs(fixed_trbasis_subs))
            if not c_sub.free_symbols:
                continue
            num, den = sp.fraction(c_sub)
            den_val = den.subs(z_star)
            if den_val == 0:
                return None
            target_val = sp.cancel(num.subs(z_star) / den_val)
            eq = sp.expand(num - target_val * den)
            if eq != 0:
                total_poly_ops += int(sp.count_ops(eq))
                if total_poly_ops > 1200:
                    return None
                poly_eqs.append(eq)
                if den.free_symbols:
                    denoms.append(den)
        if not poly_eqs:
            return None
        # Verify z* is a regular (non-singular) point of the fiber: the Jacobian
        # of poly_eqs w.r.t. active_syms evaluated at z* must have full column rank.
        try:
            jac_at_z = sp.Matrix(poly_eqs).jacobian(active_syms).subs(z_star)
            if jac_at_z.rank() < len(active_syms):
                return None
        except Exception:
            return None
        return poly_eqs, denoms, fixed_trbasis_subs

    def _certify_fiber_degrees(
        poly_eqs: list[sp.Expr],
        denoms: list[sp.Expr],
        active_syms: list[sp.Symbol],
        z_star: dict[sp.Symbol, sp.Rational],
        target_syms: list[sp.Symbol],
    ) -> Optional[dict[sp.Symbol, int]]:
        """Certify exact square-free elimination degree over QQ for each target_sym.

        Returns {sym: sqf_degree} if the saturated ideal is certified 0-dimensional
        and contains z*, or None if algebra exceeds budget or is not 0-dimensional.
        """
        if time.monotonic() > deadline:
            return None
        # Fast exact univariate case with no denominators
        if len(active_syms) == 1 and not denoms:
            sym = active_syms[0]
            try:
                polys = [sp.Poly(eq, sym, domain="QQ") for eq in poly_eqs]
                g = polys[0]
                for poly in polys[1:]:
                    g = sp.gcd(g, poly)
                if g.degree() < 1:
                    return None
                sqf = sp.Poly(sp.sqf_part(g.as_expr()), sym, domain="QQ")
                if sqf.eval(z_star[sym]) != 0:
                    return None
                return {s: int(sqf.degree()) for s in target_syms if s == sym}
            except Exception:
                return None

        # Multivariate or rational (with denominators): saturate denominators via
        # Rabinowitsch trick and compute reduced lex Gröbner basis over QQ.
        unique_denoms: list[sp.Expr] = []
        seen_d: set[str] = set()
        for d in denoms:
            ds = str(sp.expand(d))
            if ds not in seen_d:
                seen_d.add(ds)
                unique_denoms.append(sp.expand(d))
        sat_vars = [sp.Symbol(f"_bng3_sat_{i}") for i in range(len(unique_denoms))]
        sat_eqs = list(poly_eqs) + [
            sp.expand(w * d - 1) for w, d in zip(sat_vars, unique_denoms)
        ]

        def _check_order(ordered_active: list[sp.Symbol]):
            if time.monotonic() > deadline:
                return None
            order_vars = sat_vars + ordered_active
            try:
                gb = sp.groebner(sat_eqs, *order_vars, order="lex", domain="QQ")
            except Exception:
                return None
            if list(gb) == [sp.Integer(1)] or not gb.is_zero_dimensional:
                return None
            return gb

        gb0 = _check_order(active_syms)
        if gb0 is None:
            return None

        # Fast path: if every active_sym has a linear generator (v - z*[v]) in gb0,
        # the entire fiber is certified to be the singleton {z*}.
        sat_set = set(sat_vars)
        active_polys = [
            p for p in gb0.polys if not (set(p.as_expr().free_symbols) & sat_set)
        ]
        all_linear_unique = True
        for sym in active_syms:
            expected_lin = sp.expand(sym - z_star[sym])
            if not any(
                sp.expand(p.as_expr() - expected_lin) == 0 for p in active_polys
            ):
                all_linear_unique = False
                break
        if all_linear_unique:
            return dict.fromkeys(target_syms, 1)

        # General 0-dimensional case: get elimination polynomial for each target_sym
        degrees: dict[sp.Symbol, int] = {}
        for sym in target_syms:
            if sym not in active_syms:
                degrees[sym] = 1
                continue
            if sym == active_syms[-1]:
                gb_s = gb0
            else:
                reordered = [v for v in active_syms if v != sym] + [sym]
                gb_s = _check_order(reordered)
                if gb_s is None:
                    return None
            # Last polynomial in lex basis depends solely on sym
            elim_expr = gb_s.polys[-1].as_expr()
            if elim_expr.free_symbols - {sym}:
                return None
            try:
                sqf = sp.Poly(sp.sqf_part(elim_expr), sym, domain="QQ")
                if sqf.eval(z_star[sym]) != 0:
                    return None
                degrees[sym] = int(sqf.degree())
            except Exception:
                return None
        return degrees

    # Identify transcendence basis (free columns in nullspace) to fix to z* so system is 0-dimensional
    free_indices: set[int] = set()
    for vec in nullspace_mod:
        for c in range(len(vec)):
            if vec[c] == 1 and all(
                other[c] == 0 for other in nullspace_mod if other is not vec
            ):
                free_indices.add(c)
                break

    # Start with enough Taylor order beyond k_eff so discrete symmetry branches
    # broken at higher derivatives are resolved.
    initial_order = min(max(k_eff + 2, 4), max_k)
    orders_to_try = [initial_order]
    cur_ord = initial_order
    while cur_ord < max_k:
        cur_ord = min(max_k, cur_ord + 2)
        orders_to_try.append(cur_ord)

    last_coeffs: list[sp.Expr] = []
    last_degrees: Optional[dict[sp.Symbol, int]] = None
    last_poly_eqs: list[sp.Expr] = []
    last_denoms: list[sp.Expr] = []
    last_active_syms: list[sp.Symbol] = []
    last_fixed_subs: dict[sp.Symbol, sp.Rational] = {}
    last_z_star: dict[sp.Symbol, sp.Rational] = {}
    target_param_syms = [param_by_name[pname] for pname in local_params]

    for taylor_order in orders_to_try:
        if time.monotonic() > deadline:
            break
        try:
            coeffs, x0_syms = _symbolic_taylor_outputs(
                ode_sys,
                unknown_ic_indices,
                taylor_order,
                max_ops=1500 if local_params else 800,
                deadline=deadline,
            )
        except Exception:
            break
        last_coeffs = coeffs
        all_unk_syms = list(x0_syms) + list(ode_sys.parameters)
        active_syms = [
            s for idx, s in enumerate(all_unk_syms) if idx not in free_indices
        ]
        if not active_syms or len(active_syms) > 10:
            return _inconclusive_or_non_id_fallback(coeffs)

        built = None
        chosen_z_star: dict[sp.Symbol, sp.Rational] = {}
        for start_p, denom in point_seeds:
            cand_z = _build_z_star(all_unk_syms, start_p, denom)
            res_b = _build_fiber_system(
                coeffs, all_unk_syms, free_indices, active_syms, cand_z
            )
            if res_b is not None:
                built = res_b
                chosen_z_star = cand_z
                break
        if built is None:
            continue

        poly_eqs, denoms, fixed_trbasis_subs = built
        degrees = _certify_fiber_degrees(
            poly_eqs, denoms, active_syms, chosen_z_star, target_param_syms
        )
        if degrees is None:
            continue

        last_degrees = degrees
        last_poly_eqs = poly_eqs
        last_denoms = denoms
        last_active_syms = active_syms
        last_fixed_subs = fixed_trbasis_subs
        last_z_star = chosen_z_star

        # If every locally identifiable parameter is already certified degree 1
        # (unique complex root), verify at a second independent regular fiber to
        # guard against accidental non-generic fiber collapse, then stop early.
        if all(degrees.get(s, 0) == 1 for s in target_param_syms):
            # When local_params is empty (only combinations), also need valid_sols
            if local_params:
                second_ok = False
                for start_p, denom in point_seeds:
                    cand_z2 = _build_z_star(all_unk_syms, start_p, denom)
                    if cand_z2 == chosen_z_star:
                        continue
                    res_b2 = _build_fiber_system(
                        coeffs, all_unk_syms, free_indices, active_syms, cand_z2
                    )
                    if res_b2 is None:
                        continue
                    deg2 = _certify_fiber_degrees(
                        res_b2[0], res_b2[1], active_syms, cand_z2, target_param_syms
                    )
                    if deg2 is not None and all(
                        deg2.get(s, 0) == 1 for s in target_param_syms
                    ):
                        second_ok = True
                    break
                if second_ok:
                    break
            else:
                break

    if last_degrees is None:
        return _inconclusive_or_non_id_fallback(last_coeffs)

    # Also attempt sp.solve for valid_sols (used downstream for combination invariance).
    valid_sols: list[dict[sp.Symbol, sp.Expr]] = []
    try:
        sols = sp.solve(last_poly_eqs, last_active_syms, dict=True)
    except Exception:
        sols = None
    if sols:
        active_sym_set = set(last_active_syms)
        for sol in sols:
            if any(
                isinstance(v, sp.Expr) and bool(v.free_symbols & active_sym_set)
                for v in sol.values()
            ):
                return _inconclusive_or_non_id_fallback(last_coeffs)
            if any(sp.simplify(d.subs(sol)) == 0 for d in last_denoms):
                continue
            valid_sols.append({**last_fixed_subs, **sol})
        if valid_sols and last_z_star:
            has_ground_truth = any(
                all(
                    sp.simplify(sol.get(sym, sym) - last_z_star[sym]) == 0
                    for sym in last_active_syms
                    if sym in last_z_star
                )
                for sol in valid_sols
            )
            if not has_ground_truth:
                return _inconclusive_or_non_id_fallback(last_coeffs)

    for pname in local_params:
        psym = param_by_name[pname]
        deg = last_degrees.get(psym, 0)
        if deg == 1:
            classifications[pname] = GLOBALLY_IDENTIFIABLE
        else:
            classifications[pname] = LOCALLY_IDENTIFIABLE

    # If no local parameters exist (only combinations), require valid_sols to be
    # populated before declaring "exact", otherwise return "inconclusive".
    if not local_params and not valid_sols:
        return classifications, last_coeffs, "inconclusive", []

    return classifications, last_coeffs, "exact", valid_sols


# ---------------------------------------------------------------------------
# Identifiable Parameter Combinations Discovery & Exact Verification
# ---------------------------------------------------------------------------


def _verify_combination_identifiable_mod(
    expr: sp.Expr,
    ode_sys: SymbolicODESystem,
    unknown_ic_indices: list[int],
    nullspace_mod: list[list[int]],
    point_mod: dict[sp.Symbol, int],
    prime: int,
) -> bool:
    """Verify over GF(p) that grad_theta(expr) is orthogonal to ker(O_K)."""
    if not expr.free_symbols:
        return False
    n_unk_ic = len(unknown_ic_indices)
    grad = []
    for psym in ode_sys.parameters:
        d = sp.diff(expr, psym)
        try:
            grad.append(_eval_expr_mod_scalar(d, point_mod, prime) if d != 0 else 0)
        except ZeroDivisionError:
            return False
    if all(g == 0 for g in grad):
        return False
    for vec in nullspace_mod:
        dot = sum(grad[j] * vec[n_unk_ic + j] for j in range(len(grad))) % prime
        if dot != 0:
            return False
    return True


def _is_globally_invariant_on_sols(
    expr: sp.Expr,
    valid_sols: Sequence[Mapping[sp.Symbol, sp.Expr]],
) -> bool:
    """Return True iff expr takes the exact same value on every solution in valid_sols."""
    if len(valid_sols) <= 1:
        return True
    ref_val: Optional[sp.Expr] = None
    for sol in valid_sols:
        if not expr.free_symbols.issubset(sol.keys()):
            return False
        val = sp.simplify(expr.subs(sol))
        if ref_val is None:
            ref_val = val
        elif sp.simplify(val - ref_val) != 0:
            return False
    return True


def _extract_identifiable_combinations(
    ode_sys: SymbolicODESystem,
    classifications: dict[str, str],
    unknown_ic_indices: list[int],
    nullspace_mod: list[list[int]],
    point_mod: dict[sp.Symbol, int],
    prime: int,
    taylor_coeffs: list[sp.Expr],
    global_check_status: str = "exact",
    valid_sols: Optional[Sequence[Mapping[sp.Symbol, sp.Expr]]] = None,
) -> list[sp.Expr]:
    """Discover a minimal algebraically independent set of identifiable combinations."""
    param_syms = ode_sys.parameters
    p = len(param_syms)
    n_unk_ic = len(unknown_ic_indices)
    candidates: list[sp.Expr] = []

    # 1. Globally identifiable individual parameters
    for psym in param_syms:
        if classifications[psym.name] == GLOBALLY_IDENTIFIABLE:
            candidates.append(psym)

    # 2. For locally-identifiable parameters, add elementary symmetric functions (sum, prod, squares)
    local_only = [
        psym
        for psym in param_syms
        if classifications[psym.name] == LOCALLY_IDENTIFIABLE
    ]
    for psym in local_only:
        candidates.append(psym**2)
    if len(local_only) >= 2:
        candidates.append(sum(local_only))
        prod_all = sp.Integer(1)
        for s in local_only:
            prod_all *= s
        candidates.append(prod_all)
        for i in range(len(local_only)):
            for j in range(i + 1, len(local_only)):
                candidates.append(local_only[i] + local_only[j])
                candidates.append(local_only[i] * local_only[j])

    # 3. Linear combinations from the parameter nullspace (e.g. k1 + k2, a01 + a12 + a21, p1 + p4)
    # A linear combination c . theta is identifiable iff c . v_theta == 0 for all v in nullspace
    if nullspace_mod:
        # Compute parameter-only projection of nullspace over GF(p)
        ns_param = [[vec[n_unk_ic + j] for j in range(p)] for vec in nullspace_mod]
        _, _, ortho_lin = _rref_and_nullspace_mod(ns_param, p, prime)
        for c_vec in ortho_lin:
            # Convert small modular residues to signed integers
            signed = [v if v <= prime // 2 else v - prime for v in c_vec]
            if all(abs(v) <= 10 for v in signed):
                expr = sum(
                    sp.Integer(v) * param_syms[j]
                    for j, v in enumerate(signed)
                    if v != 0
                )
                if expr != 0:
                    candidates.append(expr)

        # 4. Monomial (scaling-symmetry) combinations via log-nullspace!
        # v_log[j] = v_theta[j] / theta_j* (mod p)
        ns_log = [
            [
                (vec[n_unk_ic + j] * _mod_inv(point_mod[param_syms[j]], prime)) % prime
                for j in range(p)
            ]
            for vec in nullspace_mod
        ]
        _, _, ortho_log = _rref_and_nullspace_mod(ns_log, p, prime)
        for exp_vec in ortho_log:
            signed = [v if v <= prime // 2 else v - prime for v in exp_vec]
            if all(abs(v) <= 4 for v in signed) and any(v != 0 for v in signed):
                # Flip sign if leading nonzero exponent is negative for cleaner display
                first_nz = next(v for v in signed if v != 0)
                if first_nz < 0:
                    signed = [-v for v in signed]
                mon = sp.Integer(1)
                for j, e in enumerate(signed):
                    if e != 0:
                        mon *= param_syms[j] ** e
                candidates.append(mon)

    # 5. Direct parameter-only expressions from ODEs (e.g. characteristic polynomial of linear ODEs,
    #    pure-parameter subexpressions, and Taylor coefficients)
    state_set = set(ode_sys.states)
    # Check if ODE is linear in states -> trace, det, charpoly coefficients of A(theta) are identifiable!
    try:
        if len(ode_sys.states) <= 5:
            A_mat = sp.Matrix(
                [[sp.diff(ode, s) for s in ode_sys.states] for ode in ode_sys.odes]
            )
            if not (A_mat.free_symbols & state_set):
                reserved_lam = {s.name for s in A_mat.free_symbols} | {
                    p.name for p in param_syms
                }
                lam_name = "_lam"
                if lam_name in reserved_lam:
                    lam_name = "__bng_lam"
                    suffix = 1
                    while lam_name in reserved_lam:
                        lam_name = f"__bng_lam_{suffix}"
                        suffix += 1
                lam = sp.Symbol(lam_name)
                cp = sp.Poly(A_mat.charpoly(lam).as_expr(), lam)
                for coeff in cp.all_coeffs()[1:]:
                    c_simp = sp.cancel(coeff)
                    if c_simp.free_symbols:
                        candidates.append(c_simp)
    except Exception:
        pass

    # Pure-parameter Taylor coefficients
    for tc in taylor_coeffs:
        if not (tc.free_symbols - set(param_syms)) and tc.free_symbols:
            candidates.append(sp.cancel(tc))

    # Pairwise simple sums and products of non-identifiable parameters (catches a01*a12, etc.)
    non_id = [
        psym for psym in param_syms if classifications[psym.name] == NON_IDENTIFIABLE
    ]
    if len(non_id) <= 6:
        for i in range(len(non_id)):
            for j in range(i + 1, len(non_id)):
                candidates.append(non_id[i] * non_id[j])
                candidates.append(non_id[i] / non_id[j])
                candidates.append(non_id[i] + non_id[j])
        if len(non_id) >= 3:
            candidates.append(sum(non_id))

    # Filter: keep only candidates verified identifiable over GF(p) and algebraically independent
    verified: list[sp.Expr] = []
    # Sort candidates by expression simplicity (number of ops, then string length)
    seen_strs: set[str] = set()
    unique_cands: list[sp.Expr] = []
    for c in candidates:
        c_s = sp.cancel(c)
        s = str(c_s)
        if (
            s not in seen_strs
            and c_s.free_symbols.issubset(set(param_syms))
            and c_s.free_symbols
        ):
            seen_strs.add(s)
            unique_cands.append(c_s)
    unique_cands.sort(key=lambda e: (sp.count_ops(e), len(e.free_symbols), len(str(e))))

    grad_rows: list[list[int]] = []
    cur_rank = 0
    for cand in unique_cands:
        # When global classification is exact, do not emit bare locally-only identifiable
        # parameters as globally identifiable combinations (prefer symmetric/polynomial combos).
        if (
            global_check_status == "exact"
            and cand.is_Symbol
            and classifications.get(cand.name) == LOCALLY_IDENTIFIABLE
        ):
            continue
        if not _verify_combination_identifiable_mod(
            cand, ode_sys, unknown_ic_indices, nullspace_mod, point_mod, prime
        ):
            continue
        if (
            global_check_status == "exact"
            and valid_sols
            and len(valid_sols) > 1
            and not _is_globally_invariant_on_sols(cand, valid_sols)
        ):
            continue
        # Check algebraic independence from already-accepted combinations via Jacobian rank over GF(p)
        row = []
        ok = True
        for psym in param_syms:
            d = sp.diff(cand, psym)
            try:
                row.append(_eval_expr_mod_scalar(d, point_mod, prime) if d != 0 else 0)
            except ZeroDivisionError:
                ok = False
                break
        if not ok:
            continue
        new_rank, _, _ = _rref_and_nullspace_mod(grad_rows + [row], p, prime)
        if new_rank > cur_rank:
            grad_rows.append(row)
            cur_rank = new_rank
            verified.append(cand)

    return verified


# ---------------------------------------------------------------------------
# Optional StructuralIdentifiability.jl Subprocess Backend
# ---------------------------------------------------------------------------


def _run_structural_identifiability_jl(
    ode_sys: SymbolicODESystem,
    known_initial_conditions: Union[bool, list[str]],
    timeout: Optional[float] = 120.0,
) -> StructuralIdentifiabilityResult:
    # StructuralIdentifiability.jl's `known_ic` assumes generic nonzero,
    # parameter-independent initial conditions; it cannot represent zero or
    # parameter-dependent known ICs such as x(0)=0 or x(0)=k.
    if known_initial_conditions is not False:
        unknown_ic_indices, _ = _resolve_unknown_ic_indices(
            ode_sys, known_initial_conditions
        )
        unk_set = set(unknown_ic_indices)
        param_set = set(ode_sys.parameters)
        for idx, state_sym in enumerate(ode_sys.states):
            if idx in unk_set:
                continue
            ic_expr = ode_sys.initial_conditions.get(state_sym)
            if ic_expr is None:
                continue
            ic_simp = sp.simplify(ic_expr)
            if ic_simp == 0 or bool(ic_simp.free_symbols & param_set):
                raise UnsupportedModelError(
                    f"StructuralIdentifiability.jl does not support non-generic or "
                    f"parameter-dependent known initial condition {state_sym.name}(0) = {ic_expr}; "
                    f"use backend='native' for exact known-IC analysis."
                )
    julia_bin = shutil.which("julia")
    if not julia_bin:
        raise RuntimeError(
            "Julia executable not found on PATH; install Julia and "
            "StructuralIdentifiability.jl to use backend='structural_identifiability_jl'"
        )
    base_script = ode_sys.to_structural_identifiability_jl(
        known_initial_conditions=known_initial_conditions
    )
    wrapper = base_script + "\n" + """
_bng3_pairs = String[]
for (k, v) in res
    s = String(v)
    label = s == "globally" ? "globally_identifiable" : (s == "locally" ? "locally_identifiable" : "non_identifiable")
    k_esc = replace(string(k), "\\\\" => "\\\\\\\\", "\\"" => "\\\\\\"")
    push!(_bng3_pairs, "\\"" * k_esc * "\\": \\"" * label * "\\"")
end
println("{\\"classifications\\": {" * join(_bng3_pairs, ", ") * "}, \\"identifiable_combinations\\": []}")
"""
    with tempfile.NamedTemporaryFile("w", suffix=".jl", delete=False) as f:
        f.write(wrapper)
        script_path = Path(f.name)
    try:
        proc = subprocess.run(
            [julia_bin, str(script_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    finally:
        script_path.unlink(missing_ok=True)

    if proc.returncode != 0:
        raise RuntimeError(
            f"StructuralIdentifiability.jl failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )
    last_line = [line for line in proc.stdout.splitlines() if line.strip()][-1]
    payload = json.loads(last_line)
    classifications = {
        p: payload["classifications"].get(p, NON_IDENTIFIABLE)
        for p in ode_sys.parameter_names
    }
    sym_map = {p.name: p for p in ode_sys.parameters}
    combos = [
        sp.sympify(c, locals=sym_map)
        for c in payload.get("identifiable_combinations", [])
    ]
    return StructuralIdentifiabilityResult(
        classifications=classifications,
        identifiable_combinations=combos,
        parameter_names=list(ode_sys.parameter_names),
        output_names=list(ode_sys.outputs.keys()),
        backend="structural_identifiability_jl",
        symbolic_odes=ode_sys,
        known_initial_conditions=known_initial_conditions,
        global_check_status="exact",
    )


# ---------------------------------------------------------------------------
# Public Entry Points
# ---------------------------------------------------------------------------


def _resolve_unknown_ic_indices(
    ode_sys: SymbolicODESystem,
    known_initial_conditions: Union[bool, Sequence[str]],
) -> tuple[list[int], Union[bool, list[str]]]:
    n = len(ode_sys.states)
    if known_initial_conditions is True:
        return [], True
    if known_initial_conditions is False:
        return list(range(n)), False
    known_set = {str(x) for x in known_initial_conditions}
    valid_names = set(ode_sys.state_names) | {s.name for s in ode_sys.states}
    unknown_requested = sorted(known_set - valid_names)
    if unknown_requested:
        raise ValueError(
            f"Unknown state name(s) in known_initial_conditions: {unknown_requested}"
        )
    unknown = [
        i
        for i in range(n)
        if ode_sys.state_names[i] not in known_set
        and ode_sys.states[i].name not in known_set
    ]
    return unknown, sorted(known_set)


def structural_identifiability_ode(
    states: Sequence[sp.Symbol],
    odes: Sequence[sp.Expr],
    outputs: Mapping[str, sp.Expr],
    parameters: Sequence[sp.Symbol],
    *,
    initial_conditions: Optional[Mapping[sp.Symbol, sp.Expr]] = None,
    known_initial_conditions: Union[bool, Sequence[str]] = False,
    backend: str = "auto",
) -> StructuralIdentifiabilityResult:
    """Run structural identifiability analysis directly on a symbolic rational ODE system."""
    _require_sympy()
    if backend not in _SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unsupported SI backend {backend!r}; expected one of {sorted(_SUPPORTED_BACKENDS)}"
        )
    state_list = list(states)
    ode_list = [sp.cancel(e) for e in odes]
    param_list = list(parameters)
    if not outputs:
        raise ValueError("At least one output expression is required")
    if not param_list:
        raise ValueError("At least one parameter is required")
    if len({p.name for p in param_list}) != len(param_list):
        raise ValueError("Duplicate parameter names are not allowed")
    if len(state_list) != len(ode_list):
        raise ValueError("states and odes must have the same length")

    allowed = set(state_list) | set(param_list)
    for i, ode in enumerate(ode_list):
        _assert_rational_expr(ode, allowed, f"ODE {i}")
    for name, expr in outputs.items():
        _assert_rational_expr(expr, allowed, f"output {name}")

    ics = {s: sp.Integer(0) for s in state_list}
    if initial_conditions:
        state_set = set(state_list)
        param_set = set(param_list)
        for s, val in initial_conditions.items():
            if s not in state_set:
                raise ValueError(f"Unknown state symbol {s!r} in initial_conditions")
            ic_expr = sp.sympify(val)
            _assert_rational_expr(ic_expr, param_set, f"initial condition for {s.name}")
            ics[s] = ic_expr

    ode_sys = SymbolicODESystem(
        states=state_list,
        state_names=[s.name for s in state_list],
        odes=ode_list,
        outputs={k: sp.cancel(v) for k, v in outputs.items()},
        parameters=param_list,
        parameter_names=[p.name for p in param_list],
        initial_conditions=ics,
        nominal_parameter_values={},
    )

    unknown_ic_indices, resolved_known = _resolve_unknown_ic_indices(
        ode_sys, known_initial_conditions
    )

    if backend == "structural_identifiability_jl":
        return _run_structural_identifiability_jl(ode_sys, resolved_known)

    local_flags, _, nullspace_mod, point_mod, prime, k_eff = (
        _assess_local_identifiability_modular(ode_sys, unknown_ic_indices)
    )
    classifications, taylor_coeffs, status, valid_sols = _assess_global_identifiability(
        ode_sys, unknown_ic_indices, local_flags, nullspace_mod, k_eff
    )
    combos = _extract_identifiable_combinations(
        ode_sys,
        classifications,
        unknown_ic_indices,
        nullspace_mod,
        point_mod,
        prime,
        taylor_coeffs,
        global_check_status=status,
        valid_sols=valid_sols,
    )

    return StructuralIdentifiabilityResult(
        classifications=classifications,
        identifiable_combinations=combos,
        parameter_names=list(ode_sys.parameter_names),
        output_names=list(ode_sys.outputs.keys()),
        backend="native",
        symbolic_odes=ode_sys,
        known_initial_conditions=resolved_known,
        global_check_status=status,
    )


def structural_identifiability(
    model_or_path: Union[BioNetGenModel, str, Path],
    outputs: Optional[Sequence[str]] = None,
    parameters: Optional[Sequence[str]] = None,
    *,
    known_initial_conditions: Union[bool, Sequence[str]] = True,
    backend: str = "auto",
    max_iter: Optional[int] = None,
) -> StructuralIdentifiabilityResult:
    """Perform structural identifiability analysis on a BioNetGen model."""
    _require_sympy()
    if backend not in _SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unsupported SI backend {backend!r}; expected one of {sorted(_SUPPORTED_BACKENDS)}"
        )

    ode_sys = extract_symbolic_ode_system(
        model_or_path,
        outputs=outputs,
        parameters=parameters,
        max_iter=max_iter,
    )
    unknown_ic_indices, resolved_known = _resolve_unknown_ic_indices(
        ode_sys, known_initial_conditions
    )

    if backend == "structural_identifiability_jl":
        return _run_structural_identifiability_jl(ode_sys, resolved_known)

    local_flags, _, nullspace_mod, point_mod, prime, k_eff = (
        _assess_local_identifiability_modular(ode_sys, unknown_ic_indices)
    )
    classifications, taylor_coeffs, status, valid_sols = _assess_global_identifiability(
        ode_sys, unknown_ic_indices, local_flags, nullspace_mod, k_eff
    )
    combos = _extract_identifiable_combinations(
        ode_sys,
        classifications,
        unknown_ic_indices,
        nullspace_mod,
        point_mod,
        prime,
        taylor_coeffs,
        global_check_status=status,
        valid_sols=valid_sols,
    )

    return StructuralIdentifiabilityResult(
        classifications=classifications,
        identifiable_combinations=combos,
        parameter_names=list(ode_sys.parameter_names),
        output_names=list(ode_sys.outputs.keys()),
        backend="native",
        symbolic_odes=ode_sys,
        known_initial_conditions=resolved_known,
        global_check_status=status,
    )


__all__ = [
    "GLOBALLY_IDENTIFIABLE",
    "LOCALLY_IDENTIFIABLE",
    "NON_IDENTIFIABLE",
    "StructuralIdentifiabilityResult",
    "SymbolicODESystem",
    "UnsupportedModelError",
    "extract_symbolic_ode_system",
    "structural_identifiability",
    "structural_identifiability_ode",
]
