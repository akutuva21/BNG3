from __future__ import annotations

import ast
import glob
import os
from pathlib import Path
import re
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, cast

try:
    import sympy as sp
    from sympy.logic.boolalg import Boolean as _SympyBoolean
    from sympy.parsing.sympy_parser import parse_expr, standard_transformations
except ImportError:  # pragma: no cover - exercised when optional sympy missing
    sp = None  # type: ignore[assignment]
    _SympyBoolean = None  # type: ignore[assignment]
    parse_expr = None  # type: ignore[assignment]
    standard_transformations = None  # type: ignore[assignment]


def _require_sympy() -> None:
    if sp is None:
        raise ImportError("SymPy is required for ODE export; install sympy")


@dataclass
class SympyOdes:
    t: sp.Symbol
    species: List[sp.Symbol]
    params: List[sp.Symbol]
    odes: List[sp.Expr]
    species_names: List[str]
    param_names: List[str]
    source_path: str


_NAME_ARRAY_PATTERNS = [
    r"(?:const\s+char\s*\*|static\s+const\s+char\s*\*)\s*\w*species\w*\s*\[\s*\]\s*=\s*\{(.*?)\}\s*;",
    r"(?:char\s*\*|static\s+char\s*\*)\s*\w*species\w*\s*\[\s*\]\s*=\s*\{(.*?)\}\s*;",
]
_PARAM_ARRAY_PATTERNS = [
    r"(?:const\s+char\s*\*|static\s+const\s+char\s*\*)\s*\w*param\w*\s*\[\s*\]\s*=\s*\{(.*?)\}\s*;",
    r"(?:char\s*\*|static\s+char\s*\*)\s*\w*param\w*\s*\[\s*\]\s*=\s*\{(.*?)\}\s*;",
]


def _sanitize_filename_component(raw: str, default: str = "model") -> str:
    """Return a single safe filename component without directory traversal."""
    normalized = str(raw or "").strip().replace("\\", "/")
    if "\x00" in normalized:
        normalized = normalized.replace("\x00", "")
    base = Path(normalized).name
    if not base or base in {".", ".."}:
        return default
    return base


def _export_modern_sympy_odes(
    model_or_path,
    out_dir: Optional[str],
    mex_suffix: str,
    keep_files: bool,
) -> SympyOdes:
    """Generate MEX source from the canonical C++ model and parse it."""
    from bionetgen.model import BioNetGenModel, load

    if isinstance(model_or_path, BioNetGenModel):
        model = model_or_path
    else:
        model = load(model_or_path)

    model._require_no_algebraic_rules("SymPy ODE export")

    try:
        from bionetgen import _bionetgen_cpp as cpp
    except ImportError as exc:  # pragma: no cover - guarded by package setup
        raise ImportError("The compiled _bionetgen_cpp extension is required") from exc

    network = model._network if model._network is not None else model.generate_network()
    if model.source_path:
        raw_stem = Path(model.source_path).stem
    else:
        raw_stem = model.name or "model"
    model_stem = _sanitize_filename_component(raw_stem, default="model")
    output_root = (
        Path(out_dir)
        if out_dir is not None
        else Path(tempfile.mkdtemp(prefix="pybng_sympy_"))
    )
    cleanup = out_dir is None and not keep_files
    output_root.mkdir(parents=True, exist_ok=True)
    output_name = model_stem
    if mex_suffix:
        safe_suffix = _sanitize_filename_component(mex_suffix, default="mex")
        output_name += f"_{safe_suffix}"
    resolved_root = output_root.resolve()
    output_path = (output_root / f"{output_name}_mex.c").resolve()
    if not output_path.is_relative_to(resolved_root):
        raise ValueError(
            f"Refusing to write MEX output outside target directory: {output_path}"
        )

    try:
        output_path.write_text(
            cpp.io.write_mex_string(model._model, network), encoding="utf-8"
        )
        return extract_odes_from_mexfile(str(output_path))
    finally:
        if cleanup:
            _safe_rmtree(str(output_root))


def export_sympy_odes(
    model_or_path,
    out_dir: Optional[str] = None,
    mex_suffix: str = "mex",
    keep_files: bool = False,
    timeout: Optional[int] = None,
    suppress: bool = True,
) -> SympyOdes:
    """Generate a mex C file with BNG2.pl and parse ODEs into SymPy.

    Returns a SympyOdes object containing SymPy symbols and expressions.
    """
    _require_sympy()
    from bionetgen.modelapi.model import bngmodel

    if not isinstance(model_or_path, bngmodel):
        return _export_modern_sympy_odes(
            model_or_path,
            out_dir=out_dir,
            mex_suffix=mex_suffix,
            keep_files=keep_files,
        )

    from bionetgen.modelapi.runner import run

    if isinstance(model_or_path, bngmodel):
        model = model_or_path
    else:
        model = bngmodel(model_or_path)

    orig_actions_items = None
    orig_actions_before = None
    if hasattr(model, "actions"):
        orig_actions_items = list(getattr(model.actions, "items", []))
        orig_actions_before = list(getattr(model.actions, "before_model", []))

        model.actions.clear_actions()
        model.actions.before_model.clear()

        model.add_action("generate_network", {"overwrite": 1})
        if mex_suffix:
            safe_suffix = _sanitize_filename_component(mex_suffix, default="mex")
            if any(ch in safe_suffix for ch in ('"', "'", "\n", "\r")):
                raise ValueError(f"Unsafe mex_suffix: {mex_suffix!r}")
            # Action printing doesn't automatically quote strings; BNGL expects
            # suffix to be a quoted string literal.
            model.add_action("writeMexfile", {"suffix": f'"{safe_suffix}"'})
        else:
            model.add_action("writeMexfile", {})

    cleanup = False
    if out_dir is None:
        out_dir = tempfile.mkdtemp(prefix="pybng_sympy_")
        cleanup = not keep_files
    else:
        os.makedirs(out_dir, exist_ok=True)

    try:
        run(model, out=out_dir, timeout=timeout, suppress=suppress)
        mex_path = _find_mex_c_file(out_dir, mex_suffix=mex_suffix)
        return extract_odes_from_mexfile(mex_path)
    finally:
        if orig_actions_items is not None:
            model.actions.items = orig_actions_items
        if orig_actions_before is not None:
            model.actions.before_model = orig_actions_before
        if cleanup:
            _safe_rmtree(out_dir)


def extract_odes_from_mexfile(mex_c_path: str) -> SympyOdes:
    """Parse a writeMexfile C output and return SymPy ODE expressions."""
    _require_sympy()
    with open(mex_c_path, "r") as f:
        text = f.read()

    # Common BioNetGen mex outputs (e.g. *_mex_cvode.c) express ODEs as
    # NV_Ith_S(Dspecies,i)=... inside calc_species_deriv, referencing
    # intermediate vectors (ratelaws/observables/expressions). Handle this
    # format first.
    if "calc_species_deriv" in text and "NV_Ith_S(Dspecies" in text:
        return _extract_odes_from_cvode_mex(text, mex_c_path)
    if "calc_species_deriv" in text and re.search(r"\bdydt\s*\[", text):
        return _extract_odes_from_cpp_mex(text, mex_c_path)

    species_names = _extract_name_array(text, _NAME_ARRAY_PATTERNS)
    param_names = _extract_name_array(text, _PARAM_ARRAY_PATTERNS)

    eq_map = _extract_ode_assignments(text)
    if not eq_map:
        raise ValueError(
            "No ODE assignments found in mex output. "
            "Expected patterns like NV_Ith_S(ydot,i)=... or ydot[i]=..."
        )

    max_idx = max(eq_map.keys())
    species_symbol_names, species_names = _build_symbol_names(
        species_names, max_idx + 1, prefix="s"
    )
    max_param_idx = _max_indexed_param(eq_map.values())
    param_expected = None
    if max_param_idx is not None:
        param_expected = max(max_param_idx + 1, len(param_names))
    param_symbol_names, param_names = _build_symbol_names(
        param_names, param_expected, prefix="p"
    )

    species_symbols = [sp.Symbol(name) for name in species_symbol_names]
    param_symbols = [sp.Symbol(name) for name in param_symbol_names]
    t = sp.Symbol("t")

    local_dict: Dict[str, object] = {s.name: s for s in species_symbols}
    local_dict.update({p.name: p for p in param_symbols})
    local_dict.update(_math_local_dict(t))

    odes: List[sp.Expr] = [sp.Integer(0) for _ in range(max_idx + 1)]
    for idx, expr in eq_map.items():
        cleaned = _normalize_expr(expr)
        cleaned = _replace_indexed_symbols(
            cleaned, species_symbol_names, param_symbol_names
        )
        odes[idx] = _safe_parse_mex_expr(cleaned, local_dict)

    return SympyOdes(
        t=t,
        species=species_symbols,
        params=param_symbols,
        odes=odes,
        species_names=species_names,
        param_names=param_names,
        source_path=mex_c_path,
    )


def _extract_odes_from_cvode_mex(text: str, mex_c_path: str) -> SympyOdes:
    n_species = _extract_define_int(text, "__N_SPECIES__")
    n_params = _extract_define_int(text, "__N_PARAMETERS__")

    expr_map = _extract_nv_assignments(
        _extract_function_body(text, "calc_expressions"), "expressions"
    )
    obs_map = _extract_nv_assignments(
        _extract_function_body(text, "calc_observables"), "observables"
    )
    rate_map = _extract_nv_assignments(
        _extract_function_body(text, "calc_ratelaws"), "ratelaws"
    )
    deriv_map = _extract_nv_assignments(
        _extract_function_body(text, "calc_species_deriv"), "Dspecies"
    )
    if not deriv_map:
        raise ValueError(
            "No ODE assignments found in mex output. "
            "Expected NV_Ith_S(Dspecies,i)=... in calc_species_deriv."
        )

    max_deriv_idx = max(deriv_map.keys())
    if n_species is None:
        n_species = max_deriv_idx + 1
    if n_params is None:
        max_param_idx = _max_bracket_index(text, "parameters")
        n_params = (max_param_idx + 1) if max_param_idx is not None else 0

    # No name arrays are typically included in *_mex_cvode.c outputs.
    species_symbol_names, species_names = _build_symbol_names([], n_species, prefix="s")
    param_symbol_names, param_names = _build_symbol_names([], n_params, prefix="p")

    species_symbols = [sp.Symbol(name) for name in species_symbol_names]
    param_symbols = [sp.Symbol(name) for name in param_symbol_names]
    t = sp.Symbol("t")

    # Intermediate vectors
    n_expr = (max(expr_map.keys()) + 1) if expr_map else 0
    n_obs = (max(obs_map.keys()) + 1) if obs_map else 0
    n_rate = (max(rate_map.keys()) + 1) if rate_map else 0

    expr_syms = [sp.Symbol(f"e{i}") for i in range(n_expr)]
    obs_syms = [sp.Symbol(f"o{i}") for i in range(n_obs)]
    rate_syms = [sp.Symbol(f"r{i}") for i in range(n_rate)]

    local_dict: Dict[str, object] = {s.name: s for s in species_symbols}
    local_dict.update({p.name: p for p in param_symbols})
    local_dict.update({e.name: e for e in expr_syms})
    local_dict.update({o.name: o for o in obs_syms})
    local_dict.update({r.name: r for r in rate_syms})
    local_dict.update(_extract_tfun_arrays(text))
    local_dict.update(_math_local_dict(t))

    def _parse_rhs(rhs: str) -> sp.Expr:
        # BioNetGen's writeMexfile can emit placeholder non-code text for
        # unsupported rate law types (e.g. "Sat"). Surface this as a clear
        # Python error instead of letting SymPy raise a SyntaxError.
        if "not yet supported by writeMexfile" in rhs:
            raise NotImplementedError(rhs)
        cleaned = _normalize_expr(rhs)
        cleaned = _replace_parameters_brackets(cleaned, param_symbol_names)
        cleaned = _replace_nv_ith_s(
            cleaned, species_symbol_names, expr_syms, obs_syms, rate_syms
        )
        return _safe_parse_mex_expr(cleaned, local_dict)

    # Build expressions with intra-expression substitution (expressions can depend on earlier entries)
    expr_exprs: List[sp.Expr] = [sp.Integer(0) for _ in range(n_expr)]
    for idx in sorted(expr_map.keys()):
        val = _parse_rhs(expr_map[idx])
        if idx > 0:
            val = val.subs(
                {expr_syms[j]: expr_exprs[j] for j in range(min(idx, len(expr_exprs)))}
            )
        expr_exprs[idx] = cast(sp.Expr, val)

    obs_exprs: List[sp.Expr] = [sp.Integer(0) for _ in range(n_obs)]
    expr_sub = {expr_syms[i]: expr_exprs[i] for i in range(n_expr)}
    for idx in sorted(obs_map.keys()):
        obs_exprs[idx] = cast(sp.Expr, _parse_rhs(obs_map[idx]).subs(expr_sub))

    rate_exprs: List[sp.Expr] = [sp.Integer(0) for _ in range(n_rate)]
    obs_sub = {obs_syms[i]: obs_exprs[i] for i in range(n_obs)}
    for idx in sorted(rate_map.keys()):
        rate_exprs[idx] = cast(
            sp.Expr,
            _parse_rhs(rate_map[idx]).subs(expr_sub).subs(obs_sub),
        )

    rate_sub = {rate_syms[i]: rate_exprs[i] for i in range(n_rate)}
    odes: List[sp.Expr] = [sp.Integer(0) for _ in range(n_species)]
    for idx in range(n_species):
        if idx in deriv_map:
            odes[idx] = cast(sp.Expr, _parse_rhs(deriv_map[idx]).subs(rate_sub))
        else:
            odes[idx] = sp.Integer(0)

    return SympyOdes(
        t=t,
        species=species_symbols,
        params=param_symbols,
        odes=odes,
        species_names=species_names,
        param_names=param_names,
        source_path=mex_c_path,
    )


def _extract_odes_from_cpp_mex(text: str, mex_c_path: str) -> SympyOdes:
    """Parse the standalone C++ MEX format emitted by BNG3's MexWriter."""
    n_species = _extract_define_int_any(text, "N_SPECIES")
    n_params = _extract_define_int_any(text, "N_PARAMETERS")
    n_expr = _extract_define_int_any(text, "N_EXPRESSIONS")
    n_obs = _extract_define_int_any(text, "N_OBSERVABLES")
    n_rate = _extract_define_int_any(text, "N_RATELAWS")

    expr_map = _extract_array_assignments(
        _extract_function_body(text, "calc_expressions"), "expressions"
    )
    obs_map = _extract_array_assignments(
        _extract_function_body(text, "calc_observables"), "observables"
    )
    rate_map = _extract_array_assignments(
        _extract_function_body(text, "calc_ratelaws"), "ratelaws"
    )
    deriv_map = _extract_array_assignments(
        _extract_function_body(text, "calc_species_deriv"), "dydt"
    )
    if not deriv_map:
        raise ValueError(
            "No ODE assignments found in BNG3 MEX output. "
            "Expected dydt[index] assignments in calc_species_deriv."
        )

    n_species = n_species or (max(deriv_map) + 1)
    n_params = n_params or _max_cpp_reference_index(text, "parameters")
    n_expr = n_expr or (max(expr_map) + 1 if expr_map else n_params)
    n_obs = n_obs or (max(obs_map) + 1 if obs_map else 0)
    n_rate = n_rate or (max(rate_map) + 1 if rate_map else 0)

    species_symbol_names, species_names = _build_symbol_names([], n_species, prefix="s")
    param_symbol_names, param_names = _build_symbol_names([], n_params, prefix="p")
    species_symbols = [sp.Symbol(name) for name in species_symbol_names]
    param_symbols = [sp.Symbol(name) for name in param_symbol_names]
    expr_syms = [sp.Symbol(f"e{i}") for i in range(n_expr)]
    obs_syms = [sp.Symbol(f"o{i}") for i in range(n_obs)]
    rate_syms = [sp.Symbol(f"r{i}") for i in range(n_rate)]
    t = sp.Symbol("t")

    local_dict: Dict[str, object] = {s.name: s for s in species_symbols}
    local_dict.update({p.name: p for p in param_symbols})
    local_dict.update({e.name: e for e in expr_syms})
    local_dict.update({o.name: o for o in obs_syms})
    local_dict.update({r.name: r for r in rate_syms})
    local_dict.update(_extract_tfun_arrays(text))
    local_dict.update(_math_local_dict(t))

    def parse_rhs(rhs: str) -> sp.Expr:
        cleaned = _normalize_expr(rhs)
        cleaned = _replace_cpp_array_symbols(
            cleaned,
            species_symbol_names,
            param_symbol_names,
            expr_syms,
            obs_syms,
            rate_syms,
        )
        return _safe_parse_mex_expr(cleaned, local_dict)

    expr_exprs: List[sp.Expr] = [sp.Integer(0) for _ in range(n_expr)]
    for idx in sorted(expr_map):
        expr_exprs[idx] = cast(
            sp.Expr,
            parse_rhs(expr_map[idx]).subs(
                {expr_syms[j]: expr_exprs[j] for j in range(idx)}
            ),
        )

    expr_sub = {expr_syms[i]: expr_exprs[i] for i in range(n_expr)}
    obs_exprs: List[sp.Expr] = [sp.Integer(0) for _ in range(n_obs)]
    for idx in sorted(obs_map):
        obs_exprs[idx] = cast(sp.Expr, parse_rhs(obs_map[idx]).subs(expr_sub))
    obs_sub = {obs_syms[i]: obs_exprs[i] for i in range(n_obs)}

    rate_exprs: List[sp.Expr] = [sp.Integer(0) for _ in range(n_rate)]
    for idx in sorted(rate_map):
        rate_exprs[idx] = cast(
            sp.Expr, parse_rhs(rate_map[idx]).subs(expr_sub).subs(obs_sub)
        )
    rate_sub = {rate_syms[i]: rate_exprs[i] for i in range(n_rate)}

    odes: List[sp.Expr] = [sp.Integer(0) for _ in range(n_species)]
    for idx in range(n_species):
        if idx in deriv_map:
            odes[idx] = cast(sp.Expr, parse_rhs(deriv_map[idx]).subs(rate_sub))

    return SympyOdes(
        t=t,
        species=species_symbols,
        params=param_symbols,
        odes=odes,
        species_names=species_names,
        param_names=param_names,
        source_path=mex_c_path,
    )


def _extract_define_int(text: str, define_name: str) -> Optional[int]:
    m = re.search(
        rf"^\s*#define\s+{re.escape(define_name)}\s+(\d+)\s*$", text, flags=re.M
    )
    if not m:
        return None
    return int(m.group(1))


def _extract_function_body(text: str, func_name: str) -> str:
    # Best-effort extraction; BioNetGen-generated mex code uses simple, non-nested bodies.
    m = re.search(
        rf"\b{re.escape(func_name)}\b\s*\([^)]*\)\s*\{{(.*?)^\}}\s*$",
        text,
        flags=re.S | re.M,
    )
    if not m:
        return ""
    return m.group(1)


def _extract_nv_assignments(body: str, lhs_var: str) -> Dict[int, str]:
    if not body:
        return {}
    eq_map: Dict[int, str] = {}
    pattern = rf"NV_Ith_S\s*\(\s*{re.escape(lhs_var)}\s*,\s*(\d+)\s*\)\s*=\s*(.*?);"
    for match in re.finditer(pattern, body, flags=re.S):
        idx = int(match.group(1))
        eq_map[idx] = match.group(2).strip()
    return eq_map


def _extract_array_assignments(body: str, lhs_var: str) -> Dict[int, str]:
    if not body:
        return {}
    eq_map: Dict[int, str] = {}
    pattern = rf"\b{re.escape(lhs_var)}\s*\[\s*(\d+)\s*\]\s*=\s*(.*?);"
    for match in re.finditer(pattern, body, flags=re.S):
        eq_map[int(match.group(1))] = match.group(2).strip()
    return eq_map


def _extract_define_int_any(text: str, define_name: str) -> Optional[int]:
    match = re.search(
        rf"^\s*#define\s+{re.escape(define_name)}\s+(\d+)\s*$",
        text,
        flags=re.M,
    )
    return int(match.group(1)) if match else None


def _max_cpp_reference_index(text: str, array_name: str) -> int:
    indices = [
        int(match.group(1))
        for match in re.finditer(rf"\b{re.escape(array_name)}\s*\[\s*(\d+)\s*\]", text)
    ]
    return max(indices, default=-1) + 1


def _replace_cpp_array_symbols(
    expr: str,
    species_names: List[str],
    param_names: List[str],
    expr_syms: List[sp.Symbol],
    obs_syms: List[sp.Symbol],
    rate_syms: List[sp.Symbol],
) -> str:
    def replace(match: re.Match[str]) -> str:
        array_name = match.group(1)
        idx = int(match.group(2))
        if array_name == "species":
            return species_names[idx] if idx < len(species_names) else f"s{idx}"
        if array_name == "parameters":
            return param_names[idx] if idx < len(param_names) else f"p{idx}"
        if array_name == "expressions":
            return expr_syms[idx].name if idx < len(expr_syms) else f"e{idx}"
        if array_name == "observables":
            return obs_syms[idx].name if idx < len(obs_syms) else f"o{idx}"
        if array_name == "ratelaws":
            return rate_syms[idx].name if idx < len(rate_syms) else f"r{idx}"
        return match.group(0)

    return re.sub(
        r"\b(species|parameters|expressions|observables|ratelaws)\s*\[\s*(\d+)\s*\]",
        replace,
        expr,
    )


def _replace_parameters_brackets(expr: str, param_names: List[str]) -> str:
    def repl(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        if idx >= len(param_names):
            return f"p{idx}"
        return param_names[idx]

    return re.sub(r"\bparameters\s*\[\s*(\d+)\s*\]", repl, expr)


def _replace_nv_ith_s(
    expr: str,
    species_symbol_names: List[str],
    expr_syms: List[sp.Symbol],
    obs_syms: List[sp.Symbol],
    rate_syms: List[sp.Symbol],
) -> str:
    def repl(match: re.Match[str]) -> str:
        var = match.group(1)
        idx = int(match.group(2))
        if var == "species":
            return (
                species_symbol_names[idx]
                if idx < len(species_symbol_names)
                else f"s{idx}"
            )
        if var == "expressions":
            return expr_syms[idx].name if idx < len(expr_syms) else f"e{idx}"
        if var == "observables":
            return obs_syms[idx].name if idx < len(obs_syms) else f"o{idx}"
        if var == "ratelaws":
            return rate_syms[idx].name if idx < len(rate_syms) else f"r{idx}"
        if var == "Dspecies":
            return f"ds{idx}"
        # Unknown NV_Ith_S target; leave it as-is
        return match.group(0)

    return re.sub(r"NV_Ith_S\s*\(\s*(\w+)\s*,\s*(\d+)\s*\)", repl, expr)


def _max_bracket_index(text: str, array_name: str) -> Optional[int]:
    max_idx: Optional[int] = None
    for m in re.finditer(rf"\b{re.escape(array_name)}\s*\[\s*(\d+)\s*\]", text):
        idx = int(m.group(1))
        max_idx = idx if max_idx is None else max(max_idx, idx)
    return max_idx


def _extract_name_array(text: str, patterns: List[str]) -> List[str]:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.S)
        if match:
            return re.findall(r"\"([^\"]+)\"", match.group(1))
    return []


def _extract_ode_assignments(text: str) -> Dict[int, str]:
    eq_map: Dict[int, str] = {}
    patterns = [
        r"NV_Ith_S\s*\(\s*ydot\s*,\s*(\d+)\s*\)\s*=\s*(.*?);",
        r"\b(?:ydot|dydt)\s*\[\s*(\d+)\s*\]\s*=\s*(.*?);",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.S):
            idx = int(match.group(1))
            expr = match.group(2).strip()
            eq_map[idx] = expr
        if eq_map:
            break
    return eq_map


def _bng_is_bool(val: Any) -> bool:
    return isinstance(val, bool) or (
        _SympyBoolean is not None
        and isinstance(val, _SympyBoolean)
        and not isinstance(val, sp.Symbol)
    )


def _bng_is_zero(val: Any) -> bool:
    return val == 0 or (isinstance(val, sp.Basic) and val.is_zero is True)


def _bng_cond(cond: Any) -> Any:
    if isinstance(cond, bool):
        return sp.true if cond else sp.false
    if _bng_is_bool(cond):
        return cond
    return sp.Ne(cond, 0)


def _bng_is_one(val: Any) -> bool:
    if isinstance(val, bool) or _bng_is_bool(val):
        return False
    if isinstance(val, (int, float)):
        return val == 1
    if isinstance(val, sp.Expr):
        return (val - 1).is_zero is True
    return False


def _bng_not(val: Any) -> Any:
    return sp.Piecewise((1, sp.Not(_bng_cond(val))), (0, True))


def _bng_eq(lhs: Any, rhs: Any) -> Any:
    lhs_bool = _bng_is_bool(lhs)
    rhs_bool = _bng_is_bool(rhs)
    if lhs_bool and rhs_bool:
        return sp.Equivalent(lhs, rhs)
    if lhs_bool and _bng_is_zero(rhs):
        return sp.Not(lhs)
    if rhs_bool and _bng_is_zero(lhs):
        return sp.Not(rhs)
    if lhs_bool and _bng_is_one(rhs):
        return lhs
    if rhs_bool and _bng_is_one(lhs):
        return rhs
    if lhs_bool:
        return sp.Eq(sp.Piecewise((1, lhs), (0, True)), rhs)
    if rhs_bool:
        return sp.Eq(lhs, sp.Piecewise((1, rhs), (0, True)))
    return sp.Eq(lhs, rhs)


def _bng_ne(lhs: Any, rhs: Any) -> Any:
    lhs_bool = _bng_is_bool(lhs)
    rhs_bool = _bng_is_bool(rhs)
    if lhs_bool and rhs_bool:
        return sp.Xor(lhs, rhs)
    if lhs_bool and _bng_is_zero(rhs):
        return lhs
    if rhs_bool and _bng_is_zero(lhs):
        return rhs
    if lhs_bool and _bng_is_one(rhs):
        return sp.Not(lhs)
    if rhs_bool and _bng_is_one(lhs):
        return sp.Not(rhs)
    if lhs_bool:
        return sp.Ne(sp.Piecewise((1, lhs), (0, True)), rhs)
    if rhs_bool:
        return sp.Ne(lhs, sp.Piecewise((1, rhs), (0, True)))
    return sp.Ne(lhs, rhs)


def _bng_fmod(a: Any, b: Any) -> Any:
    """Truncating floating-point remainder matching C std::fmod / BNGL '%'."""
    quotient = a / b
    return a - b * sp.Piecewise(
        (sp.floor(quotient), quotient >= 0),
        (sp.ceiling(quotient), True),
    )


def _bng_sat(vmax: Any, km: Any, s: Any) -> Any:
    return vmax * s / (km + s)


def _bng_mm4(kcat: Any, km: Any, st: Any, et: Any) -> Any:
    return (
        2
        * kcat
        * st
        * et
        / ((st + km + et) + sp.sqrt((st - km - et) ** 2 + 4 * st * km))
    )


def _bng_hill(vmax: Any, kh: Any, n: Any, s: Any) -> Any:
    sn = sp.Pow(s, n)
    return vmax * sn / (sp.Pow(kh, n) + sn)


def _bng_quotient(a: Any, b: Any) -> Any:
    quotient = a / b
    return sp.Piecewise(
        (sp.floor(quotient), quotient >= 0),
        (sp.ceiling(quotient), True),
    )


def _bng_arrhenius(phi: Any, ea: Any) -> Any:
    del phi
    return sp.exp(-ea)


def _bng_mratio(a: Any, b: Any, z: Any) -> Any:
    return sp.hyper([a + 1], [b + 1], z) / sp.hyper([a], [b], z)


def _extract_tfun_arrays(text: str) -> Dict[str, Tuple[float, ...]]:
    """Extract static const double bng_tfun_[xy]_<i>[] arrays from C++ MEX output."""
    arrays: Dict[str, Tuple[float, ...]] = {}
    pattern = re.compile(
        r"static\s+const\s+double\s+(bng_tfun_[xy]_\d+)\s*\[\s*\]\s*=\s*\{([^}]*)\}\s*;"
    )
    for match in pattern.finditer(text):
        name = match.group(1)
        raw_vals = [tok.strip() for tok in match.group(2).split(",") if tok.strip()]
        arrays[name] = tuple(float(tok) for tok in raw_vals)
    return arrays


def _bng_tfun(xs: Any, ys: Any, n: Any, x: Any, is_step: Any) -> Any:
    """Lower MexWriter bng_tfun(xs, ys, n, x, is_step) to an exact SymPy Piecewise."""
    if not isinstance(xs, tuple) or not isinstance(ys, tuple):
        raise ValueError("bng_tfun requires table arrays extracted from MEX source")
    n_int = int(n)
    if n_int <= 0 or not xs or not ys:
        return sp.Float(0.0)
    if n_int != len(xs) or n_int != len(ys):
        raise ValueError("bng_tfun table length mismatch")
    if n_int == 1:
        return sp.Float(ys[0])

    step_mode = int(is_step) != 0
    pieces: List[Tuple[Any, Any]] = [(sp.Float(ys[0]), x < sp.Float(xs[0]))]
    for i in range(n_int - 1):
        if xs[i + 1] == xs[i]:
            continue
        if step_mode or ys[i] == ys[i + 1]:
            val: Any = sp.Float(ys[i])
        else:
            dx = sp.Float(xs[i + 1] - xs[i])
            alpha = (x - sp.Float(xs[i])) / dx
            val = (1 - alpha) * sp.Float(ys[i]) + alpha * sp.Float(ys[i + 1])
        pieces.append((val, x < sp.Float(xs[i + 1])))
    pieces.append((sp.Float(ys[n_int - 1]), True))
    return sp.Piecewise(*pieces)


def _bng_isnan(x: Any) -> Any:
    return sp.S.true if x is sp.nan else sp.S.false


_FORBIDDEN_MEX_NAMES = frozenset(
    {
        "__import__",
        "__builtins__",
        "__loader__",
        "__spec__",
        "__subclasses__",
        "__globals__",
        "__code__",
        "__class__",
        "__bases__",
        "__mro__",
        "__dict__",
        "__init__",
        "__new__",
        "__reduce__",
        "__reduce_ex__",
        "__getattribute__",
        "eval",
        "exec",
        "compile",
        "open",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "type",
        "breakpoint",
        "input",
        "exit",
        "quit",
        "help",
        "memoryview",
        "object",
        "super",
        "classmethod",
        "staticmethod",
        "property",
        "len",
        "ord",
        "chr",
        "repr",
        "str",
        "bytes",
        "bytearray",
        "print",
    }
)

_ALLOWED_MEX_FUNCS = frozenset(
    {
        "Pow",
        "Abs",
        "Max",
        "Min",
        "Piecewise",
        "And",
        "Or",
        "Not",
        "Eq",
        "Ne",
        "Lt",
        "Le",
        "Gt",
        "Ge",
        "_bng_cond",
        "_bng_eq",
        "_bng_ne",
        "_bng_not",
        "bng_truthy",
        "bng_sat",
        "bng_mm4",
        "bng_rint",
        "bng_sign",
        "isnan",
        "bng_min",
        "bng_max",
        "bng_hill",
        "bng_quotient",
        "bng_rem",
        "bng_arrhenius",
        "bng_mratio",
        "bng_tfun",
        "tgamma",
        "exp",
        "log",
        "ln",
        "log10",
        "log2",
        "sqrt",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "floor",
        "ceil",
        "rint",
        "fmod",
        "Integer",
        "Float",
        "Rational",
        "Mod",
    }
)


def _safe_parse_mex_expr(expr: str, local_dict: Dict[str, object]) -> sp.Expr:
    """Validate a C-derived math expression AST strictly before SymPy parsing."""
    from sympy.core.sympify import SympifyError

    if not isinstance(expr, str):
        raise SympifyError(f"Unsupported expression type: {type(expr).__name__}")
    text = expr.strip()
    if not text:
        raise SympifyError("Empty mathematical expression")
    if len(text) > 100_000:
        raise SympifyError("Mathematical expression exceeds maximum allowed length")

    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise SympifyError(f"Invalid mathematical expression syntax: {exc}") from exc

    allowed_binops = (
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Pow,
    )
    allowed_unaryops = (ast.UAdd, ast.USub, ast.Not)
    allowed_boolops = (ast.And, ast.Or)
    allowed_cmpops = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)

    node_count = 0
    for node in ast.walk(tree):
        node_count += 1
        if node_count > 20_000:
            raise SympifyError("Mathematical expression exceeds maximum AST complexity")
        if isinstance(node, (ast.Expression, ast.Load, ast.Tuple)):
            continue
        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, allowed_binops):
                raise SympifyError(
                    f"Disallowed binary operator: {type(node.op).__name__}"
                )
            continue
        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, allowed_unaryops):
                raise SympifyError(
                    f"Disallowed unary operator: {type(node.op).__name__}"
                )
            continue
        if isinstance(node, ast.BoolOp):
            if not isinstance(node.op, allowed_boolops):
                raise SympifyError(
                    f"Disallowed boolean operator: {type(node.op).__name__}"
                )
            continue
        if isinstance(node, ast.Compare):
            if not all(isinstance(op, allowed_cmpops) for op in node.ops):
                raise SympifyError("Disallowed comparison operator")
            continue
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float, complex, bool)):
                raise SympifyError(
                    f"Disallowed literal type in mathematical expression: {type(node.value).__name__}"
                )
            continue
        if isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_MEX_NAMES or (
                node.id.startswith("__") and node.id.endswith("__")
            ):
                raise SympifyError(
                    f"Disallowed identifier in mathematical expression: {node.id}"
                )
            continue
        if isinstance(node, ast.Call):
            if node.keywords:
                raise SympifyError(
                    "Keyword arguments are not allowed in mathematical expressions"
                )
            if not isinstance(node.func, ast.Name):
                raise SympifyError("Dynamic or attribute call targets are not allowed")
            func_name = node.func.id
            if func_name in _FORBIDDEN_MEX_NAMES or func_name not in _ALLOWED_MEX_FUNCS:
                raise SympifyError(
                    f"Disallowed function call in mathematical expression: {func_name}"
                )
            continue
        if isinstance(
            node, (allowed_binops, allowed_unaryops, allowed_boolops, allowed_cmpops)
        ):
            continue
        raise SympifyError(
            f"Disallowed syntax construct in mathematical expression: {type(node).__name__}"
        )

    class _NormalizeCompareAST(ast.NodeTransformer):
        _CMP_MAP = {
            ast.Eq: "Eq",
            ast.NotEq: "Ne",
            ast.Lt: "Lt",
            ast.LtE: "Le",
            ast.Gt: "Gt",
            ast.GtE: "Ge",
        }
        _BOOL_CALLS = frozenset({"And", "Or", "Not", "_bng_cond", "bng_truthy"})

        def visit_in_bool_ctx(self, node: ast.AST) -> ast.AST:
            if isinstance(node, ast.Compare):
                return self._compare_to_sympy_bool(node)
            if isinstance(node, ast.BoolOp):
                fn = "And" if isinstance(node.op, ast.And) else "Or"
                return ast.Call(
                    func=ast.Name(id=fn, ctx=ast.Load()),
                    args=[self.visit_in_bool_ctx(v) for v in node.values],
                    keywords=[],
                )
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                return ast.Call(
                    func=ast.Name(id="Not", ctx=ast.Load()),
                    args=[self.visit_in_bool_ctx(node.operand)],
                    keywords=[],
                )
            return self.visit(node)

        def _compare_to_sympy_bool(self, node: ast.Compare) -> ast.AST:
            left_val = self.visit(node.left)
            parts: list[ast.AST] = []
            prev = left_val
            for op, comp in zip(node.ops, node.comparators):
                comp_val = self.visit(comp)
                fn_name = self._CMP_MAP[type(op)]
                parts.append(
                    ast.Call(
                        func=ast.Name(id=fn_name, ctx=ast.Load()),
                        args=[prev, comp_val],
                        keywords=[],
                    )
                )
                prev = comp_val
            if len(parts) == 1:
                return parts[0]
            return ast.Call(
                func=ast.Name(id="And", ctx=ast.Load()),
                args=parts,
                keywords=[],
            )

        def visit_Compare(self, node: ast.Compare) -> ast.AST:
            cond = self._compare_to_sympy_bool(node)
            return ast.Call(
                func=ast.Name(id="Piecewise", ctx=ast.Load()),
                args=[
                    ast.Tuple(
                        elts=[ast.Constant(value=1), cond],
                        ctx=ast.Load(),
                    ),
                    ast.Tuple(
                        elts=[ast.Constant(value=0), ast.Constant(value=True)],
                        ctx=ast.Load(),
                    ),
                ],
                keywords=[],
            )

        def visit_Call(self, node: ast.Call) -> ast.AST:
            if isinstance(node.func, ast.Name):
                fname = node.func.id
                if fname == "Piecewise":
                    new_args: list[ast.AST] = []
                    for arg in node.args:
                        if isinstance(arg, ast.Tuple) and len(arg.elts) == 2:
                            val_node = self.visit(arg.elts[0])
                            cond_node = self.visit_in_bool_ctx(arg.elts[1])
                            new_args.append(
                                ast.Tuple(elts=[val_node, cond_node], ctx=ast.Load())
                            )
                        else:
                            new_args.append(self.visit(arg))
                    return ast.Call(func=node.func, args=new_args, keywords=[])
                if fname in self._BOOL_CALLS:
                    return ast.Call(
                        func=node.func,
                        args=[self.visit_in_bool_ctx(a) for a in node.args],
                        keywords=[],
                    )
            return self.generic_visit(node)

    tree = ast.fix_missing_locations(_NormalizeCompareAST().visit(tree))
    text = ast.unparse(tree)

    global_dict: Dict[str, object] = {
        "__builtins__": {},
        "Symbol": sp.Symbol,
        "Integer": sp.Integer,
        "Float": sp.Float,
        "Rational": sp.Rational,
        "Number": sp.Number,
        "Mod": sp.Mod,
        "True": True,
        "False": False,
    }
    return cast(
        sp.Expr,
        parse_expr(
            text,
            local_dict=local_dict,
            global_dict=global_dict,
            transformations=standard_transformations,
        ),
    )


def _math_local_dict(t: sp.Symbol) -> Dict[str, object]:
    return {
        "t": t,
        "time": t,
        "Pow": sp.Pow,
        "Abs": sp.Abs,
        "Max": sp.Max,
        "Min": sp.Min,
        "Piecewise": sp.Piecewise,
        "And": sp.And,
        "Or": sp.Or,
        "Not": sp.Not,
        "Eq": sp.Eq,
        "Ne": sp.Ne,
        "Lt": sp.Lt,
        "Le": sp.Le,
        "Gt": sp.Gt,
        "Ge": sp.Ge,
        "_bng_cond": _bng_cond,
        "_bng_eq": _bng_eq,
        "_bng_ne": _bng_ne,
        "_bng_not": _bng_not,
        "bng_truthy": _bng_cond,
        "bng_sat": _bng_sat,
        "bng_mm4": _bng_mm4,
        "bng_rint": lambda x: sp.floor(x + sp.Rational(1, 2)),
        "bng_sign": sp.sign,
        "isnan": _bng_isnan,
        "bng_min": sp.Min,
        "bng_max": sp.Max,
        "bng_hill": _bng_hill,
        "bng_quotient": _bng_quotient,
        "bng_rem": _bng_fmod,
        "bng_arrhenius": _bng_arrhenius,
        "bng_mratio": _bng_mratio,
        "bng_tfun": _bng_tfun,
        "tgamma": sp.gamma,
        "NAN": sp.nan,
        "exp": sp.exp,
        "log": sp.log,
        "ln": sp.log,
        "log10": lambda x: sp.log(x, 10),
        "log2": lambda x: sp.log(x, 2),
        "sqrt": sp.sqrt,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "asin": sp.asin,
        "acos": sp.acos,
        "atan": sp.atan,
        "sinh": sp.sinh,
        "cosh": sp.cosh,
        "tanh": sp.tanh,
        "asinh": sp.asinh,
        "acosh": sp.acosh,
        "atanh": sp.atanh,
        "floor": sp.floor,
        "ceil": sp.ceiling,
        "rint": lambda x: sp.floor(x + sp.Rational(1, 2)),
        "fmod": _bng_fmod,
        "pi": sp.pi,
        "E": sp.E,
    }


def _strip_outer_parens(expr: str) -> str:
    text = expr.strip()
    while len(text) >= 2 and text[0] == "(" and text[-1] == ")":
        depth = 0
        matched = True
        for idx, ch in enumerate(text):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(text) - 1:
                    matched = False
                    break
        if matched and depth == 0:
            text = text[1:-1].strip()
        else:
            break
    return text


def _split_top_level_ops(
    expr: str, ops: Tuple[str, ...]
) -> Optional[Tuple[str, str, str]]:
    depth = 0
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif depth == 0:
            for op in ops:
                if expr.startswith(op, i):
                    return expr[:i].strip(), op, expr[i + len(op) :].strip()
        i += 1
    return None


def _find_c_unary_operand_end(expr: str, start: int) -> int:
    n = len(expr)
    i = start
    while i < n and expr[i].isspace():
        i += 1
    while i < n:
        if expr[i] == "!" and not expr.startswith("!=", i):
            i += 1
        elif expr[i] in "+-":
            i += 1
        else:
            break
        while i < n and expr[i].isspace():
            i += 1
    if i >= n:
        return -1
    if expr[i] == "(":
        depth = 1
        i += 1
        while i < n and depth > 0:
            if expr[i] == "(":
                depth += 1
            elif expr[i] == ")":
                depth -= 1
            i += 1
        if depth != 0:
            return -1
    elif expr[i].isalpha() or expr[i] == "_":
        while i < n and (expr[i].isalnum() or expr[i] == "_"):
            i += 1
    elif expr[i].isdigit() or expr[i] == ".":
        while i < n and (expr[i].isdigit() or expr[i] == "."):
            i += 1
        if i < n and expr[i] in "eE":
            exp_pos = i + 1
            if exp_pos < n and expr[exp_pos] in "+-":
                exp_pos += 1
            if exp_pos < n and expr[exp_pos].isdigit():
                i = exp_pos
                while i < n and expr[i].isdigit():
                    i += 1
    else:
        return -1
    while i < n and expr[i] in "([":
        open_ch = expr[i]
        close_ch = ")" if open_ch == "(" else "]"
        depth = 1
        i += 1
        while i < n and depth > 0:
            if expr[i] == open_ch:
                depth += 1
            elif expr[i] == close_ch:
                depth -= 1
            i += 1
        if depth != 0:
            return -1
    return i


def _split_leading_unary_not(expr: str) -> Optional[str]:
    if not (expr.startswith("!") and not expr.startswith("!=")):
        return None
    end = _find_c_unary_operand_end(expr, 1)
    if end == -1 or expr[end:].strip():
        return None
    return expr[1:end].strip()


def _rewrite_c_unary_not(expr: str) -> str:
    if "!" not in expr:
        return expr
    out: List[str] = []
    i = 0
    n = len(expr)
    while i < n:
        if expr[i] == "!" and not expr.startswith("!=", i):
            end = _find_c_unary_operand_end(expr, i + 1)
            if end != -1:
                operand = expr[i + 1 : end].strip()
                out.append(f"_bng_not({_rewrite_c_bool(operand)})")
                i = end
                continue
        out.append(expr[i])
        i += 1
    return "".join(out)


def _rewrite_c_bool_operand(expr: str) -> str:
    text = _rewrite_c_ternary(expr.strip())
    inner = _strip_outer_parens(text)
    if (
        _split_top_level_ops(inner, ("||", "&&", "==", "!=")) is not None
        or _split_leading_unary_not(inner) is not None
    ):
        return _rewrite_c_bool(inner)
    return _rewrite_c_unary_not(text)


def _rewrite_c_bool(expr: str) -> str:
    text = _rewrite_c_ternary(expr.strip())
    inner = _strip_outer_parens(text)
    split = _split_top_level_ops(inner, ("||",))
    if split is not None:
        lhs, _, rhs = split
        return f"Or({_rewrite_c_bool(lhs)}, {_rewrite_c_bool(rhs)})"
    split = _split_top_level_ops(inner, ("&&",))
    if split is not None:
        lhs, _, rhs = split
        return f"And({_rewrite_c_bool(lhs)}, {_rewrite_c_bool(rhs)})"
    split = _split_top_level_ops(inner, ("==", "!="))
    if split is not None:
        lhs, op, rhs = split
        fn = "_bng_eq" if op == "==" else "_bng_ne"
        return f"{fn}({_rewrite_c_bool_operand(lhs)}, {_rewrite_c_bool_operand(rhs)})"
    unary_operand = _split_leading_unary_not(inner)
    if unary_operand is not None:
        return f"Not({_rewrite_c_bool(unary_operand)})"
    return f"_bng_cond({_rewrite_c_unary_not(inner)})"


def _split_top_level_commas(expr: str) -> List[str]:
    parts: List[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(expr):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(expr[start:i])
            start = i + 1
    parts.append(expr[start:])
    return parts


def _rewrite_c_ternary(expr: str) -> str:
    if "?" not in expr:
        return expr
    comma_parts = _split_top_level_commas(expr)
    if len(comma_parts) > 1:
        return ", ".join(_rewrite_c_ternary(part.strip()) for part in comma_parts)
    n = len(expr)
    depth = 0
    q_pos = -1
    for i, ch in enumerate(expr):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == "?" and depth == 0:
            q_pos = i
            break
    if q_pos != -1:
        depth = 0
        ternary_depth = 0
        colon_pos = -1
        for i in range(q_pos + 1, n):
            ch = expr[i]
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth -= 1
            elif depth == 0:
                if ch == "?":
                    ternary_depth += 1
                elif ch == ":":
                    if ternary_depth == 0:
                        colon_pos = i
                        break
                    ternary_depth -= 1
        if colon_pos != -1:
            cond_str = _rewrite_c_bool(expr[:q_pos])
            true_str = _rewrite_c_ternary(expr[q_pos + 1 : colon_pos].strip())
            false_str = _rewrite_c_ternary(expr[colon_pos + 1 :].strip())
            return f"Piecewise(({true_str}, {cond_str}), ({false_str}, True))"

    # No top-level ternary: recursively rewrite any parenthesized subexpressions.
    out: List[str] = []
    i = 0
    while i < n:
        if expr[i] == "(":
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                if expr[j] == "(":
                    depth += 1
                elif expr[j] == ")":
                    depth -= 1
                j += 1
            inner = expr[i + 1 : j - 1]
            if "?" in inner:
                out.append("(" + _rewrite_c_ternary(inner) + ")")
            else:
                out.append(expr[i:j])
            i = j
        else:
            out.append(expr[i])
            i += 1
    return "".join(out)


def _normalize_expr(expr: str) -> str:
    expr = re.sub(r"\(\s*(?:realtype|double|float|int)\s*\)", "", expr)
    expr = re.sub(r"\bpow\s*\(", "Pow(", expr)
    expr = re.sub(r"\bfabs\s*\(", "Abs(", expr)
    expr = re.sub(r"\bfmax\s*\(", "Max(", expr)
    expr = re.sub(r"\bfmin\s*\(", "Min(", expr)
    expr = re.sub(r"\bM_PI\b", "pi", expr)
    expr = re.sub(r"\bM_E\b", "E", expr)
    expr = _rewrite_c_ternary(expr)
    expr = _rewrite_c_unary_not(expr)
    return expr


def _replace_indexed_symbols(
    expr: str, species_names: List[str], param_names: List[str]
) -> str:
    def repl_species(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        if idx >= len(species_names):
            return f"s{idx}"
        return species_names[idx]

    def repl_param(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        if idx >= len(param_names):
            return f"p{idx}"
        return param_names[idx]

    expr = re.sub(r"NV_Ith_S\s*\(\s*y\s*,\s*(\d+)\s*\)", repl_species, expr)
    expr = re.sub(r"\by\s*\[\s*(\d+)\s*\]", repl_species, expr)
    expr = re.sub(r"\bparams\s*\[\s*(\d+)\s*\]", repl_param, expr)
    expr = re.sub(r"\bparam\s*\[\s*(\d+)\s*\]", repl_param, expr)
    expr = re.sub(r"\bp\s*\[\s*(\d+)\s*\]", repl_param, expr)
    return expr


def _build_symbol_names(
    names: List[str], expected_len: Optional[int], prefix: str
) -> Tuple[List[str], List[str]]:
    if expected_len is None:
        expected_len = len(names)

    cleaned: List[str] = []
    final_names: List[str] = list(names)
    seen = set()

    for idx in range(expected_len):
        raw = names[idx] if idx < len(names) else ""
        base = re.sub(r"[^0-9a-zA-Z_]", "_", raw)
        if not base:
            base = f"{prefix}{idx}"
        if base[0].isdigit():
            base = f"{prefix}_{base}"
        if base in seen:
            base = f"{base}_{idx}"
        cleaned.append(base)
        seen.add(base)

    if expected_len > len(final_names):
        for idx in range(len(final_names), expected_len):
            final_names.append(f"{prefix}{idx}")

    return cleaned, final_names


def _max_indexed_param(expressions) -> Optional[int]:
    max_idx = None
    for expr in expressions:
        for match in re.finditer(r"\b(?:params|param|p)\s*\[\s*(\d+)\s*\]", expr):
            idx = int(match.group(1))
            if max_idx is None or idx > max_idx:
                max_idx = idx
    return max_idx


def _find_mex_c_file(out_dir: str, mex_suffix: str) -> str:
    patterns = []
    if mex_suffix:
        patterns.extend(
            [
                f"*{mex_suffix}*.c",
                f"*{mex_suffix}*.cpp",
                f"*{mex_suffix}*.C",
            ]
        )
    patterns.extend(["*mex*.c", "*mex*.cpp", "*.c", "*.cpp"])

    for pattern in patterns:
        matches = glob.glob(os.path.join(out_dir, pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"Could not locate mex C output in {out_dir}. "
        "Expected a file like *_mex.c or with the provided suffix."
    )


def _safe_rmtree(path: str) -> None:
    try:
        import shutil

        shutil.rmtree(path)
    except Exception:
        pass
