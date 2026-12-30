"""High-level Python model interface wrapping the C++ BioNetGen engine."""

from __future__ import annotations

import math
import importlib
import operator
from pathlib import Path
import re
import sys
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Union

# Development builds: the native extension may live in build/cpp (the CMake
# binary directory for this checkout) rather than inside the installed
# package. When build/cpp/ contains the extension, re-point the
# scikit-build redirect finder to the build-tree .so so that stale
# site-packages copies are never used. This keeps the source checkout's
# compiled extension authoritative across all interpreter entry points
# (pytest, CLI, notebooks, subprocesses) without bypassing meta-path finders
# that callers (including tests) may have injected for error-propagation checks.
_build_cpp = Path(__file__).resolve().parents[2] / "build" / "cpp"
_build_cpp_so = next(iter(_build_cpp.glob("_bionetgen_cpp*.so")), None)
if _build_cpp_so is not None:
    for _finder in sys.meta_path:
        if type(_finder).__name__ == "ScikitBuildRedirectingFinder":
            for _key in list(getattr(_finder, "known_wheel_files", {})):
                if _key.endswith("._bionetgen_cpp"):
                    _finder.known_wheel_files[_key] = str(_build_cpp_so)
try:
    _cpp = importlib.import_module(f"{__package__}._bionetgen_cpp")
except ModuleNotFoundError as exc:
    if exc.name != f"{__package__}._bionetgen_cpp":
        raise
    try:
        _cpp = importlib.import_module("_bionetgen_cpp")
    except ModuleNotFoundError as exc:
        if exc.name != "_bionetgen_cpp":
            raise
        _cpp = None
    else:
        _module_name = f"{__package__}._bionetgen_cpp"
        sys.modules.setdefault(_module_name, _cpp)
        _package = sys.modules.get(__package__)
        if _package is not None:
            setattr(_package, "_bionetgen_cpp", _cpp)

from bionetgen.result import GpuBatchSimResult, SimResult


def _is_constant_species_name(name: str) -> bool:
    """Return True if a BNG2-canonical species name carries the constant `$` marker."""
    if name.startswith("$"):
        return True
    if "::" in name:
        return name.split("::", 1)[1].startswith("$")
    if name.startswith("@") and ":" in name:
        return name.split(":", 1)[1].startswith("$")
    return False


@dataclass(frozen=True)
class CRNSpecies:
    """One species in a generated reaction network."""

    index: int
    name: str
    is_constant: bool = False
    crn_id: str = ""
    provenance: Optional[Any] = None


@dataclass(frozen=True)
class CRNComplex:
    """One reaction complex (multiset of species) in a reaction network."""

    index: int
    species: tuple[int, ...]
    crn_id: str = ""
    provenance: Optional[Any] = None


@dataclass(frozen=True)
class CRNRateLaw:
    """Rate law and parameters for one generated reaction."""

    type: str
    expression: str
    factor: float = 1.0
    rule_name: str = ""
    parameters: tuple[str, ...] = ()
    functions: tuple[str, ...] = ()
    observables: tuple[str, ...] = ()
    parameter_units: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class CRNReaction:
    """One generated reaction with participant species and complex indices."""

    index: int
    label: str
    reactants: tuple[int, ...]
    products: tuple[int, ...]
    reactant_complex: int = -1
    product_complex: int = -1
    rate_law: Optional[CRNRateLaw] = None
    crn_id: str = ""
    origin_rules: tuple[str, ...] = ()
    provenance: Optional[Any] = None


class BioNetGenModel:
    """A BNGL model backed by the C++ engine.

    Provides Pythonic access to model components (parameters, molecule types,
    reaction rules, observables, seed species) and simulation methods.
    """

    def __init__(
        self,
        cpp_model: _cpp.Model,
        source_path: Optional[str] = None,
        source_metadata: Optional[str] = None,
        algebraic_rules=None,
    ):
        self._model = cpp_model
        self._source_path = source_path
        self._source_metadata = source_metadata or ""
        self._algebraic_rules = list(algebraic_rules or [])
        self._network: Optional[_cpp.GeneratedNetwork] = None
        self._crn_bundle_cache: Optional[tuple[Any, Any]] = None
        self._continuation_network: Optional[_cpp.GeneratedNetwork] = None
        self._network_from_continuation = False
        self._simulation_has_run = False
        self._nf_continuation = None
        # Parameter values set through set_parameter, in the order they were
        # set, so a topology edit can rebuild the model and keep them.
        self._parameter_overrides: dict = {}

    @property
    def parameters(self) -> list:
        return self._model.parameters

    @property
    def molecule_types(self) -> list:
        return self._model.molecule_types

    @property
    def seed_species(self) -> list:
        return self._model.seed_species

    def _get_crn_network(self):
        if self._network is None:
            self.generate_network()
        return self._network

    def _build_crn_bundle(self):
        """Build and cache provenance-linked (species, complexes, reactions, provenance)."""
        network = self._get_crn_network()
        if self._crn_bundle_cache is not None and self._crn_bundle_cache[0] is network:
            return self._crn_bundle_cache[1]

        from bionetgen.crnt import build_crn_provenance

        raw_const = getattr(network, "species_is_constant", None)
        base_species = tuple(
            CRNSpecies(
                index,
                name,
                is_constant=(
                    bool(raw_const[index])
                    if raw_const is not None and index < len(raw_const)
                    else _is_constant_species_name(name)
                ),
                crn_id=f"S{index}",
            )
            for index, name in enumerate(network.species_names)
        )

        complex_map: dict[tuple[int, ...], int] = {}
        base_complexes_list: list[CRNComplex] = []
        for reactants, products in network.reaction_participants:
            for multiset in (tuple(sorted(reactants)), tuple(sorted(products))):
                if multiset not in complex_map:
                    idx = len(base_complexes_list)
                    complex_map[multiset] = idx
                    base_complexes_list.append(
                        CRNComplex(idx, multiset, crn_id=f"C{idx}")
                    )
        base_complexes = tuple(base_complexes_list)

        rate_laws = getattr(network, "reaction_rate_laws", None)
        factors = getattr(network, "reaction_factors", None)
        rule_names = getattr(network, "reaction_rules", None)
        origin_rules_all = getattr(network, "reaction_origin_rules", None)

        volume_scales: Optional[list[float]] = None
        effective_stat_factors: Optional[list[float]] = None
        try:
            flat = _cpp.jax_ode_flatten(
                self._model, network, list(self._algebraic_rules or [])
            )
            raw_eff = flat.get("effective_stat_factors")
            if raw_eff is not None and len(raw_eff) == len(network.reaction_strings):
                effective_stat_factors = [float(v) for v in raw_eff]
            raw_scales = flat.get("volume_scales")
            if raw_scales is not None and len(raw_scales) == len(
                network.reaction_strings
            ):
                volume_scales = [float(v) for v in raw_scales]
        except Exception:
            volume_scales = None
            effective_stat_factors = None
        has_unit_annotations = (
            str(getattr(self._model, "options", {}).get("units", "off")).strip().lower()
            != "off"
            or bool(getattr(self._model, "unit_defaults", {}))
            or bool(getattr(self._model, "unit_definitions", []))
            or any(getattr(p, "unit", "") for p in self.parameters)
            or any(getattr(c, "unit", "") for c in self.compartments)
            or any(
                getattr(s, "unit", "") for s in getattr(self._model, "seed_species", [])
            )
        )
        if volume_scales is None and (self.compartments or has_unit_annotations):
            from bionetgen.bngir import (
                _EXACT_ITEM_UNIT,
                _EXACT_SECOND_UNIT,
                _build_model_unit_table,
                _exact_unit_conversion_factor,
                _infer_expr_exact_unit,
                _model_number_per_quantity,
                _parse_exact_unit,
                _strip_and_bind_local_suffix,
            )

            comp_dim = {c.name: int(c.dimension) for c in self.compartments}
            raw_comp_vol = {c.name: float(c.volume) for c in self.compartments}
            comp_vol = dict(raw_comp_vol)
            npq_opt = getattr(self._model, "options", {}).get("NumberPerQuantityUnit")
            if npq_opt is not None:
                npq_float = float(npq_opt)
                comp_vol = {k: v * npq_float for k, v in raw_comp_vol.items()}

            species_comp: list[Optional[str]] = []
            for sname in network.species_names:
                m_pre = re.match(r"^\$?@([A-Za-z_][A-Za-z0-9_]*)::?", sname.strip())
                if m_pre:
                    species_comp.append(m_pre.group(1))
                    continue
                m_suf = re.search(r"@([A-Za-z_][A-Za-z0-9_]*)$", sname.strip())
                species_comp.append(m_suf.group(1) if m_suf else None)

            unit_table: dict[str, Any] = {}
            model_npq = None
            comp_units_map: dict[str, Any] = {}
            param_units_map: dict[str, Any] = {}
            param_exprs_map: dict[str, str] = {}
            zero_arg_fn_bodies: dict[str, str] = {}
            if has_unit_annotations:
                try:
                    unit_table = _build_model_unit_table(self)
                    model_npq = _model_number_per_quantity(self)
                    unit_defaults = getattr(self._model, "unit_defaults", {}) or {}
                    for c in self.compartments:
                        raw_cu = str(getattr(c, "unit", "") or "").strip()
                        if not raw_cu:
                            role = (
                                "areaUnits"
                                if int(c.dimension) == 2
                                and "areaUnits" in unit_defaults
                                else (
                                    "lengthUnits"
                                    if int(c.dimension) == 1
                                    and "lengthUnits" in unit_defaults
                                    else "volumeUnits"
                                )
                            )
                            raw_cu = str(unit_defaults.get(role, "") or "").strip()
                        comp_units_map[c.name] = (
                            _parse_exact_unit(raw_cu, unit_table) if raw_cu else None
                        )
                    for p in self._model.parameters:
                        raw_pu = str(getattr(p, "unit", "") or "").strip()
                        param_units_map[p.name] = (
                            _parse_exact_unit(raw_pu, unit_table) if raw_pu else None
                        )
                        param_exprs_map[p.name] = p.expression.to_string()
                    for fn in self._model.functions:
                        if not fn.args:
                            zero_arg_fn_bodies[fn.name] = fn.expression.to_string()
                except Exception:
                    unit_table = {}

            computed_scales: list[float] = []
            for rxn_idx, (reactants, products) in enumerate(
                network.reaction_participants
            ):
                scale: Optional[float] = None
                if (
                    has_unit_annotations
                    and unit_table
                    and rate_laws is not None
                    and rxn_idx < len(rate_laws)
                ):
                    try:
                        clean_rate = _strip_and_bind_local_suffix(rate_laws[rxn_idx])
                        inferred_u = _infer_expr_exact_unit(
                            clean_rate,
                            param_units_map,
                            param_exprs_map,
                            zero_arg_fn_bodies,
                        )
                    except Exception:
                        inferred_u = None
                    if inferred_u is not None:
                        try:
                            exp_sub = 1 - len(reactants)
                            target_unit = _EXACT_ITEM_UNIT.power(exp_sub).mul(
                                _EXACT_SECOND_UNIT.power(-1), 1
                            )
                            if inferred_u.length == 0:
                                scale = float(
                                    _exact_unit_conversion_factor(
                                        inferred_u, target_unit, model_npq
                                    )
                                )
                            else:
                                rxn_comps = {
                                    species_comp[i]
                                    for i in (reactants or products)
                                    if i < len(species_comp) and species_comp[i]
                                }
                                if len(rxn_comps) == 1:
                                    cname = next(iter(rxn_comps))
                                    comp_u = comp_units_map.get(cname)
                                    c_vol = raw_comp_vol.get(cname)
                                    if (
                                        comp_u is not None
                                        and c_vol is not None
                                        and c_vol > 0.0
                                    ):
                                        adjusted = inferred_u.mul(
                                            comp_u.power(exp_sub), 1
                                        )
                                        conv = float(
                                            _exact_unit_conversion_factor(
                                                adjusted, target_unit, model_npq
                                            )
                                        )
                                        scale = (c_vol**exp_sub) * conv
                        except Exception:
                            scale = None

                if scale is None:
                    scale = 1.0
                    if reactants:
                        r_geoms = []
                        for idx in reactants:
                            cname = (
                                species_comp[idx] if idx < len(species_comp) else None
                            )
                            if cname and cname in comp_dim:
                                r_geoms.append((comp_dim[cname], comp_vol[cname]))
                        if len(r_geoms) > 1:
                            anchor = next(
                                (i for i, (d, _) in enumerate(r_geoms) if d == 2),
                                None,
                            )
                            if anchor is None:
                                anchor = next(
                                    (i for i, (d, _) in enumerate(r_geoms) if d == 3),
                                    0,
                                )
                            for i, (_, vol) in enumerate(r_geoms):
                                if i != anchor and vol > 0.0:
                                    scale /= vol
                    elif products:
                        p_comps = [
                            species_comp[idx] if idx < len(species_comp) else None
                            for idx in products
                        ]
                        if (
                            p_comps
                            and all(c and c == p_comps[0] for c in p_comps)
                            and p_comps[0] in raw_comp_vol
                        ):
                            scale = raw_comp_vol[p_comps[0]]
                computed_scales.append(scale)
            volume_scales = computed_scales

        model_params = {p.name: p for p in self.parameters}
        model_functions = {f.name: f for f in self.functions}
        model_observables = {o.name for o in self.observables}
        rule_labels: dict[str, str] = {}
        rules_by_key: dict[str, Any] = {}
        for index, rule in enumerate(self.reaction_rules, start=1):
            default_key = f"R{index}"
            display_label = rule.label.rstrip(":") or default_key
            rule_labels[default_key] = display_label
            rules_by_key[default_key] = rule
            if rule.rule_name:
                rule_labels.setdefault(rule.rule_name, display_label)
                rules_by_key.setdefault(rule.rule_name, rule)
        abs_flux_rules = {
            tok.strip()
            for tok in str(
                getattr(self._model, "options", {}).get("BNG3AbsoluteFluxRules", "")
            ).split(",")
            if tok.strip()
        }

        def dependencies(expression: str):
            """Resolve parameter, function, observable, and time references in a rate law."""
            parameter_names: set[str] = set()
            function_names: set[str] = set()
            observable_names: set[str] = set()
            visited_functions: set[str] = set()
            uses_time = False

            def visit(text: str, bound: Optional[set[str]] = None) -> None:
                nonlocal uses_time
                identifiers = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text))
                if bound:
                    identifiers.difference_update(bound)
                if "tfun" in identifiers:
                    uses_time = True
                if (
                    "time" in identifiers
                    and "time" not in model_params
                    and "time" not in model_observables
                    and "time" not in model_functions
                ):
                    uses_time = True
                parameter_names.update(identifiers & model_params.keys())
                observable_names.update(identifiers & model_observables)
                for name in sorted(identifiers & model_functions.keys()):
                    function_names.add(name)
                    if name in visited_functions:
                        continue
                    visited_functions.add(name)
                    function = model_functions[name]
                    visit(
                        function.expression.to_string(),
                        set(function.args),
                    )

            visit(expression)
            return (
                tuple(sorted(parameter_names)),
                tuple(sorted(function_names)),
                tuple(sorted(observable_names)),
                uses_time,
            )

        def classify_rate_law(
            expression: str,
            raw_rname: str,
            referenced_functions: tuple[str, ...],
            referenced_observables: tuple[str, ...],
            uses_time: bool,
        ) -> str:
            stripped = expression.strip()
            if re.match(r"^Arrhenius\s*\(", stripped):
                return "arrhenius"
            if re.match(r"^Sat\s*\(", stripped):
                return "sat"
            if re.match(r"^MM\s*\(", stripped):
                return "mm"
            if re.match(r"^Hill\s*\(", stripped):
                return "hill"
            if uses_time:
                return "time_dependent"
            base_key = (
                raw_rname[len("_reverse__") :]
                if raw_rname not in rules_by_key and raw_rname.startswith("_reverse__")
                else raw_rname
            )
            origin_rule = rules_by_key.get(base_key)
            is_total_rate = base_key in abs_flux_rules or (
                origin_rule is not None
                and any(
                    str(mod).strip().lower() == "totalrate"
                    for mod in origin_rule.modifiers
                )
            )
            if is_total_rate:
                return "total_rate"
            if (
                referenced_observables
                or referenced_functions
                or re.search(r"\bFunctionProduct\s*\(", stripped)
            ):
                return "functional"
            return "mass_action"

        def format_rule_display(raw_name: str) -> str:
            if raw_name not in rule_labels and raw_name.startswith("_reverse__"):
                base_rname = raw_name[len("_reverse__") :]
                return f"_reverse__{rule_labels.get(base_rname, base_rname)}"
            return rule_labels.get(raw_name, raw_name)

        base_reactions_list: list[CRNReaction] = []
        for index, (label, (reactants, products)) in enumerate(
            zip(network.reaction_strings, network.reaction_participants)
        ):
            r_c = complex_map[tuple(sorted(reactants))]
            p_c = complex_map[tuple(sorted(products))]
            expr = (
                rate_laws[index]
                if rate_laws is not None and index < len(rate_laws)
                else ""
            )
            raw_factor = (
                factors[index] if factors is not None and index < len(factors) else 1.0
            )
            vol_scale = (
                volume_scales[index]
                if volume_scales is not None and index < len(volume_scales)
                else 1.0
            )
            raw_rname = (
                rule_names[index]
                if rule_names is not None and index < len(rule_names)
                else ""
            )
            rname = format_rule_display(raw_rname)
            if origin_rules_all is not None and index < len(origin_rules_all):
                origin_display = tuple(
                    format_rule_display(name) for name in origin_rules_all[index]
                )
            elif rname:
                origin_display = (rname,)
            else:
                origin_display = ()

            (
                referenced_params,
                referenced_functions,
                referenced_observables,
                uses_time,
            ) = dependencies(expr)
            rl_type = classify_rate_law(
                expr,
                raw_rname,
                referenced_functions,
                referenced_observables,
                uses_time,
            )
            if effective_stat_factors is not None and index < len(
                effective_stat_factors
            ):
                factor = float(effective_stat_factors[index])
            elif rl_type == "total_rate":
                factor = 1.0
            else:
                factor = float(raw_factor) * float(vol_scale)
            rate_law = CRNRateLaw(
                type=rl_type,
                expression=expr,
                factor=factor,
                rule_name=rname,
                parameters=referenced_params,
                functions=referenced_functions,
                observables=referenced_observables,
                parameter_units=tuple(
                    (name, model_params[name].unit)
                    for name in referenced_params
                    if model_params[name].unit
                ),
            )
            base_reactions_list.append(
                CRNReaction(
                    index=index,
                    label=label,
                    reactants=tuple(reactants),
                    products=tuple(products),
                    reactant_complex=r_c,
                    product_complex=p_c,
                    rate_law=rate_law,
                    crn_id=f"R{index}",
                    origin_rules=origin_display,
                )
            )
        base_reactions = tuple(base_reactions_list)

        provenance = build_crn_provenance(
            self,
            network,
            base_species,
            base_complexes,
            base_reactions,
            volume_scales=volume_scales,
        )

        linked_species = tuple(
            CRNSpecies(
                index=sp.index,
                name=sp.name,
                is_constant=sp.is_constant,
                crn_id=sp_prov.crn_id,
                provenance=sp_prov,
            )
            for sp, sp_prov in zip(base_species, provenance.species)
        )
        linked_complexes = tuple(
            CRNComplex(
                index=comp.index,
                species=comp.species,
                crn_id=comp_prov.crn_id,
                provenance=comp_prov,
            )
            for comp, comp_prov in zip(base_complexes, provenance.complexes)
        )
        linked_reactions = tuple(
            CRNReaction(
                index=rxn.index,
                label=rxn.label,
                reactants=rxn.reactants,
                products=rxn.products,
                reactant_complex=rxn.reactant_complex,
                product_complex=rxn.product_complex,
                rate_law=rxn.rate_law,
                crn_id=rxn_prov.crn_id,
                origin_rules=rxn.origin_rules,
                provenance=rxn_prov,
            )
            for rxn, rxn_prov in zip(base_reactions, provenance.reactions)
        )

        bundle = (linked_species, linked_complexes, linked_reactions, provenance)
        self._crn_bundle_cache = (network, bundle)
        return bundle

    @property
    def species(self) -> tuple[CRNSpecies, ...]:
        """Generated network species in native network order."""
        return self._build_crn_bundle()[0]

    @property
    def complexes(self) -> tuple[CRNComplex, ...]:
        """Unique reaction complexes (multisets of species) in network order."""
        return self._build_crn_bundle()[1]

    @property
    def reactions(self) -> tuple[CRNReaction, ...]:
        """Generated reactions in native network order."""
        return self._build_crn_bundle()[2]

    @property
    def crn_provenance(self):
        """Strict bidirectional BNGL <-> CRN provenance graph."""
        return self._build_crn_bundle()[3]

    @property
    def stoichiometric_matrix(self):
        """Dense integer N[species, reaction] matrix from the native network.

        Boundary/constant species (`$X`) have zero net stoichiometry in every reaction.
        """
        matrix = self._get_crn_network().stoichiometric_matrix
        species = self.species
        if any(s.is_constant for s in species):
            matrix = matrix.copy()
            for s in species:
                if s.is_constant:
                    matrix[s.index, :] = 0
        return matrix

    def to_crn(self) -> dict:
        """Export the chemical reaction network as a portable dictionary with provenance."""
        from bionetgen.crnt import CRN_PROVENANCE_VERSION

        species, complexes, reactions, provenance = self._build_crn_bundle()
        return {
            "version": "1.0",
            "provenance_version": CRN_PROVENANCE_VERSION,
            "name": self.name,
            "units": {
                "substance": self._model.substance_units,
                "defaults": dict(self._model.unit_defaults),
                "definitions": list(self._model.unit_definitions),
            },
            "compartments": [
                {
                    "name": c.name,
                    "dimension": c.dimension,
                    "volume": c.volume,
                    "parent": c.parent or None,
                    "unit": c.unit or None,
                }
                for c in self.compartments
            ],
            "parameters": [
                {
                    "name": p.name,
                    "expression": p.expression.to_string(),
                    "value": p.value,
                    "unit": p.unit,
                }
                for p in self.parameters
            ],
            "molecule_types": [
                {
                    "index": idx,
                    "name": mt.name,
                    "components": [
                        {
                            "name": comp.name,
                            "allowed_states": list(comp.allowed_states),
                        }
                        for comp in mt.components
                    ],
                    "is_population": bool(mt.is_population),
                }
                for idx, mt in enumerate(self.molecule_types)
            ],
            "seed_species": [
                {
                    "index": idx,
                    "pattern": s.pattern,
                    "amount": s.amount.to_string(),
                    "is_constant": bool(s.is_constant),
                    "compartment": s.compartment or None,
                    "unit": s.unit or None,
                    "species_index": provenance.seed_species_to_species.get(idx),
                }
                for idx, s in enumerate(self.seed_species)
            ],
            "observables": [
                {
                    "index": idx,
                    "name": o.name,
                    "type": o.type,
                    "patterns": list(o.patterns),
                }
                for idx, o in enumerate(self.observables)
            ],
            "functions": [
                {
                    "index": idx,
                    "name": f.name,
                    "args": list(f.args),
                    "expression": f.expression.to_string(),
                }
                for idx, f in enumerate(self.functions)
            ],
            "reaction_rules": [
                {
                    "index": idx,
                    "label": (r.label or "").rstrip(":") or f"R{idx + 1}",
                    "rule_name": getattr(r, "rule_name", "") or f"R{idx + 1}",
                    "is_bidirectional": bool(r.is_bidirectional),
                    "has_delay": bool(getattr(r, "has_delay", False)),
                    "reactant_patterns": list(r.reactant_patterns),
                    "product_patterns": list(r.product_patterns),
                    "rates": list(r.rates),
                    "modifiers": list(r.modifiers),
                }
                for idx, r in enumerate(self.reaction_rules)
            ],
            "species": [
                {
                    "index": s.index,
                    "crn_id": s.crn_id,
                    "name": s.name,
                    "is_constant": s.is_constant,
                    "provenance": (
                        s.provenance.to_dict() if s.provenance is not None else None
                    ),
                }
                for s in species
            ],
            "complexes": [
                {
                    "index": c.index,
                    "crn_id": c.crn_id,
                    "species": list(c.species),
                    "provenance": (
                        c.provenance.to_dict() if c.provenance is not None else None
                    ),
                }
                for c in complexes
            ],
            "reactions": [
                {
                    "index": r.index,
                    "crn_id": r.crn_id,
                    "label": r.label,
                    "reactants": list(r.reactants),
                    "products": list(r.products),
                    "reactant_complex": r.reactant_complex,
                    "product_complex": r.product_complex,
                    "origin_rules": list(r.origin_rules),
                    "rate_law": (
                        {
                            "type": r.rate_law.type,
                            "expression": r.rate_law.expression,
                            "factor": r.rate_law.factor,
                            "rule_name": r.rate_law.rule_name,
                            "parameters": list(r.rate_law.parameters),
                            "functions": list(r.rate_law.functions),
                            "observables": list(r.rate_law.observables),
                            "parameter_units": dict(r.rate_law.parameter_units),
                        }
                        if r.rate_law is not None
                        else None
                    ),
                    "provenance": (
                        r.provenance.to_dict() if r.provenance is not None else None
                    ),
                }
                for r in reactions
            ],
            "stoichiometric_matrix": self.stoichiometric_matrix.tolist(),
            "provenance": provenance.to_dict(),
        }

    def write_crn(self, path: Union[str, Path]) -> None:
        """Write the generated CRN to a JSON file."""
        import json

        p = Path(path)
        p.write_text(json.dumps(self.to_crn(), indent=2), encoding="utf-8")

    def to_crnt_lean_data(self, *, include_constant_species: bool = False):
        """Export the CRN to ``marpaia/crnt-lean`` ``NetworkData`` payload + provenance."""
        from bionetgen.crnt import export_crnt_lean_network_data

        return export_crnt_lean_network_data(
            self, include_constant_species=include_constant_species
        )

    def analyze_crnt(
        self,
        *,
        crnt_lean_root: Optional[Union[str, Path]] = None,
        analyze_bin: Optional[Union[str, Path]] = None,
        include_constant_species: bool = False,
        allow_non_mass_action: bool = False,
        allow_incomplete: bool = False,
        allow_delays: bool = False,
        timeout: float = 60.0,
    ):
        """Run ``marpaia/crnt-lean`` analyzer (v19/v20) with strict soundness & provenance."""
        from bionetgen.crnt import analyze_with_crnt_lean

        return analyze_with_crnt_lean(
            self,
            crnt_lean_root=crnt_lean_root,
            analyze_bin=analyze_bin,
            include_constant_species=include_constant_species,
            allow_non_mass_action=allow_non_mass_action,
            allow_incomplete=allow_incomplete,
            allow_delays=allow_delays,
            timeout=timeout,
        )

    def crnt_simulation_advisory(
        self,
        result=None,
        *,
        copy_number_threshold: float = 100.0,
        crnt_lean_root: Optional[Union[str, Path]] = None,
        analyze_bin: Optional[Union[str, Path]] = None,
        include_constant_species: bool = False,
    ):
        """Build a structural simulation advisory from a CRNT analysis result."""
        from bionetgen.crnt import build_crnt_simulation_advisory

        if result is None:
            result = self.analyze_crnt(
                crnt_lean_root=crnt_lean_root,
                analyze_bin=analyze_bin,
                include_constant_species=include_constant_species,
            )
        return build_crnt_simulation_advisory(
            result, self, copy_number_threshold=copy_number_threshold
        )

    def to_crnt_lean_certificate(
        self,
        *,
        namespace: str = "CRNT.Generated.BNG3",
        include_constant_species: bool = False,
        include_weak_reversibility_proof: bool = True,
        include_unconditional_persistence_proof: bool = True,
    ):
        """Emit a kernel-checkable ``marpaia/crnt-lean`` Lean 4 certificate."""
        from bionetgen.crnt import generate_crnt_lean_certificate

        return generate_crnt_lean_certificate(
            self,
            namespace=namespace,
            include_constant_species=include_constant_species,
            include_weak_reversibility_proof=include_weak_reversibility_proof,
            include_unconditional_persistence_proof=include_unconditional_persistence_proof,
        )

    def write_crnt_lean_certificate(
        self,
        path: Union[str, Path],
        *,
        namespace: str = "CRNT.Generated.BNG3",
        include_constant_species: bool = False,
        include_weak_reversibility_proof: bool = True,
        include_unconditional_persistence_proof: bool = True,
        write_sidecar: bool = True,
    ) -> tuple[Path, Optional[Path]]:
        """Write a Lean 4 certificate file and optional ``.provenance.json`` sidecar."""
        import json

        cert = self.to_crnt_lean_certificate(
            namespace=namespace,
            include_constant_species=include_constant_species,
            include_weak_reversibility_proof=include_weak_reversibility_proof,
            include_unconditional_persistence_proof=include_unconditional_persistence_proof,
        )
        lean_path = Path(path)
        lean_path.write_text(cert.lean_source, encoding="utf-8")
        sidecar_path: Optional[Path] = None
        if write_sidecar:
            sidecar_path = lean_path.with_suffix(".provenance.json")
            sidecar_path.write_text(
                json.dumps(cert.sidecar_dict(), indent=2) + "\n", encoding="utf-8"
            )
        return lean_path, sidecar_path

    @property
    def observables(self) -> list:
        return self._model.observables

    @property
    def reaction_rules(self) -> list:
        return self._model.reaction_rules

    @property
    def functions(self) -> list:
        return self._model.functions

    @property
    def compartments(self) -> list:
        return self._model.compartments

    @property
    def actions(self) -> list:
        return self._model.actions

    @property
    def name(self) -> str:
        return self._model.model_name

    def _require_export_supported(self, operation: str) -> None:
        if getattr(self, "_native_bngir_v02_only", False):
            raise NotImplementedError(
                f"{operation} is not supported for native BNGIR v0.2 imports; "
                "use to_bngir(version='0.2') to preserve the structural model"
            )

    def _require_no_algebraic_rules(self, operation: str) -> None:
        if getattr(self, "_algebraic_rules", None):
            raise ValueError(
                f"{operation} does not preserve SBML algebraic rules; "
                "use write_sbml() or sbml_multi() instead"
            )

    @property
    def source_path(self) -> Optional[str]:
        return self._source_path

    def get_parameter(self, name: str):
        return self._model.get_parameter(name)

    def set_parameter(self, name: str, value: float) -> None:
        if isinstance(value, bool):
            raise TypeError("parameter value must be a finite number")
        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as exc:
            raise TypeError("parameter value must be a finite number") from exc
        if not math.isfinite(numeric_value):
            raise ValueError("parameter value must be finite")
        previous_network = self._network or self._continuation_network
        can_continue = self._simulation_has_run and previous_network is not None
        try:
            self._model.set_parameter(name, numeric_value)
            overrides = self.__dict__.setdefault("_parameter_overrides", {})
            overrides.pop(name, None)
            overrides[name] = numeric_value
        finally:
            # Generated networks contain evaluated seed amounts and other
            # parameter-dependent compile results. Also discard the cache if
            # parameter reevaluation raises after changing the model.
            self._continuation_network = previous_network if can_continue else None
            self._network = None
            self._crn_bundle_cache = None
            self._network_from_continuation = False
            self._simulation_has_run = can_continue

    def reset_simulation(self) -> None:
        """Discard the current native trajectory and regenerate from model seeds."""
        if self._network is not None and _cpp is not None:
            _cpp.reset_simulation(self._network)
        self._network = None
        self._crn_bundle_cache = None
        self._continuation_network = None
        self._network_from_continuation = False
        self._simulation_has_run = False
        self._nf_continuation = None

    def parameter_scan(self, *args, **kwargs):
        from bionetgen.scan import parameter_scan as _parameter_scan

        return _parameter_scan(self, *args, **kwargs)

    def parameter_scan_2d(self, *args, **kwargs):
        from bionetgen.scan import parameter_scan_2d as _parameter_scan_2d

        return _parameter_scan_2d(self, *args, **kwargs)

    def sensitivity_analysis(self, *args, **kwargs):
        from bionetgen.sensitivity import sensitivity_analysis as _sensitivity

        return _sensitivity(self, *args, **kwargs)

    def global_sensitivity(self, *args, **kwargs):
        from bionetgen.gsa import global_sensitivity as _global_sensitivity

        return _global_sensitivity(self, *args, **kwargs)

    def structural_identifiability(self, *args, **kwargs):
        from bionetgen.identifiability import (
            structural_identifiability as _structural_identifiability,
        )

        return _structural_identifiability(self, *args, **kwargs)

    def contact_map(self, path: Optional[str] = None):
        from bionetgen.viz import write_contact_map

        return write_contact_map(self, path)

    def regulatory_graph(self, path: Optional[str] = None):
        from bionetgen.viz import write_regulatory_graph

        return write_regulatory_graph(self, path)

    def rule_influence_graph(self, path: Optional[str] = None):
        from bionetgen.viz import write_rule_influence_graph

        return write_rule_influence_graph(self, path)

    def reaction_network_graph(self, path: Optional[str] = None):
        from bionetgen.viz import write_reaction_network_graph

        return write_reaction_network_graph(self, path)

    def ruleviz_pattern(self, path: Optional[str] = None):
        from bionetgen.viz import write_ruleviz_pattern

        return write_ruleviz_pattern(self, path)

    def ruleviz_operation(self, path: Optional[str] = None):
        from bionetgen.viz import write_ruleviz_operation

        return write_ruleviz_operation(self, path)

    def process_graph(self, path: Optional[str] = None):
        from bionetgen.viz import write_process_graph

        return write_process_graph(self, path)

    def sbml_multi(self, path: Optional[str] = None):
        from bionetgen.viz import write_sbml_multi

        return write_sbml_multi(self, path)

    # ------------------------------------------------------------------
    # Topology edits
    #
    # Each edit regenerates the model's BNGL, changes one block, and parses
    # the result again, so an edited model behaves exactly like a model
    # written with that change in BNGL. The edit is atomic: if the edited
    # model does not parse, the model is left unchanged. Parameter values set
    # with set_parameter are kept. An edit discards any generated network and
    # simulation continuation state, because the species set may change.
    # ------------------------------------------------------------------

    _IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
    _BLOCK_ORDER = (
        "parameters",
        "compartments",
        "molecule types",
        "seed species",
        "observables",
        "functions",
        "energy patterns",
        "barrier patterns",
        "reaction rules",
    )

    @staticmethod
    def _block_line(block: str, kind: str) -> re.Pattern:
        words = r"[ \t]+".join(re.escape(word) for word in block.split())
        return re.compile(rf"(?im)^[ \t]*{kind}[ \t]+{words}[ \t]*$")

    @classmethod
    def _insert_block_line(cls, text: str, block: str, line: str) -> str:
        end = cls._block_line(block, "end").search(text)
        if end is not None:
            return text[: end.start()] + "  " + line + "\n" + text[end.start() :]
        position = None
        for later in cls._BLOCK_ORDER[cls._BLOCK_ORDER.index(block) + 1 :]:
            begin = cls._block_line(later, "begin").search(text)
            if begin is not None:
                position = begin.start()
                break
        if position is None:
            end_model = cls._block_line("model", "end").search(text)
            if end_model is None:
                raise ValueError("model BNGL has no 'end model' line")
            position = end_model.start()
        return (
            text[:position]
            + f"begin {block}\n  {line}\nend {block}\n\n"
            + text[position:]
        )

    @classmethod
    def _block_body(cls, text: str, block: str):
        begin = cls._block_line(block, "begin").search(text)
        end = cls._block_line(block, "end").search(text)
        if begin is None or end is None or end.start() < begin.end():
            return None
        return begin.end(), end.start()

    @staticmethod
    def _split_seed_line(line: str):
        """Return (constant, compartment, pattern, rest) for one seed line."""
        stripped = line.split("#", 1)[0].strip()
        if not stripped:
            return None
        parts = stripped.split(None, 1)
        token = parts[0]
        rest = parts[1] if len(parts) > 1 else ""
        constant = False
        if token.startswith("$"):
            constant = True
            token = token[1:]
        compartment = None
        match = re.match(r"^@([A-Za-z_][A-Za-z0-9_]*)::?(.*)$", token)
        if match:
            compartment, token = match.group(1), match.group(2)
        if token.startswith("$"):
            constant = True
            token = token[1:]
        if "." not in token:
            suffix = re.match(r"^([^@]+)@([A-Za-z_][A-Za-z0-9_]*)$", token)
            if suffix:
                token = suffix.group(1)
                if compartment is None:
                    compartment = suffix.group(2)
        return constant, compartment, token, rest

    @staticmethod
    def _split_pattern_compartment(
        pattern: str, compartment: Optional[str]
    ) -> tuple[str, Optional[str]]:
        text = re.sub(r"\s+", "", str(pattern))
        leading_const = False
        if text.startswith("$"):
            leading_const = True
            text = text[1:]
        match = re.match(r"^@([A-Za-z_][A-Za-z0-9_]*)::?(.*)$", text)
        if match:
            pat_comp, pat_body = match.group(1), match.group(2)
            if compartment is not None and compartment != pat_comp:
                raise ValueError(
                    f"pattern compartment {pat_comp!r} conflicts with compartment {compartment!r}"
                )
            text, compartment = pat_body, pat_comp
        if "." not in text:
            suffix = re.match(r"^([^@]+)@([A-Za-z_][A-Za-z0-9_]*)$", text)
            if suffix:
                pat_body, pat_comp = suffix.group(1), suffix.group(2)
                if compartment is not None and compartment != pat_comp:
                    raise ValueError(
                        f"pattern compartment {pat_comp!r} conflicts with compartment {compartment!r}"
                    )
                text, compartment = pat_body, pat_comp
        if leading_const and not text.startswith("$"):
            text = "$" + text
        return text, compartment

    def _seed_line_indices(self, text: str, pattern: str, compartment):
        span = self._block_body(text, "seed species")
        if span is None:
            return span, []
        pat_clean = re.sub(r"\s+", "", str(pattern))
        if pat_clean.startswith("$"):
            pat_clean = pat_clean[1:]
        wanted, compartment = self._split_pattern_compartment(pat_clean, compartment)
        if wanted.startswith("$"):
            wanted = wanted[1:]
        lines = text[span[0] : span[1]].split("\n")
        matches = []
        for index, line in enumerate(lines):
            parsed = self._split_seed_line(line)
            if parsed is None:
                continue
            _constant, seed_compartment, seed_pattern, _rest = parsed
            if re.sub(r"\s+", "", seed_pattern) != wanted:
                continue
            if compartment is not None and seed_compartment != compartment:
                continue
            matches.append(index)
        return span, matches

    def _replace_seed_line(self, operation, pattern, compartment, replace):
        def edit(text: str) -> str:
            span, matches = self._seed_line_indices(text, pattern, compartment)
            where = f" in compartment {compartment!r}" if compartment else ""
            if not matches:
                raise ValueError(f"no seed species {pattern!r}{where}")
            if len(matches) > 1:
                raise ValueError(
                    f"seed species {pattern!r}{where} matches {len(matches)} "
                    "entries; pass compartment= to choose one"
                )
            lines = text[span[0] : span[1]].split("\n")
            replacement = replace(self._split_seed_line(lines[matches[0]]))
            if replacement is None:
                del lines[matches[0]]
            else:
                lines[matches[0]] = "  " + replacement
            return text[: span[0]] + "\n".join(lines) + text[span[1] :]

        self._edit_topology(operation, edit)

    @staticmethod
    def _format_amount(amount) -> str:
        if isinstance(amount, bool):
            raise TypeError("amount must be a number or a BNGL expression")
        if isinstance(amount, (int, float)):
            if not math.isfinite(float(amount)) or float(amount) < 0:
                raise ValueError("amount must be finite and nonnegative")
            return repr(float(amount)) if isinstance(amount, float) else str(amount)
        text = str(amount).strip()
        if not text or "\n" in text:
            raise ValueError("amount expression must be one nonempty line")
        return text

    @staticmethod
    def _format_parameter_value(value) -> str:
        if isinstance(value, bool):
            raise TypeError("parameter value must be a number or expression")
        if isinstance(value, (int, float)):
            if not math.isfinite(float(value)):
                raise ValueError("parameter value must be finite")
            return repr(float(value)) if isinstance(value, float) else str(value)
        text = str(value).strip()
        if not text or "\n" in text:
            raise ValueError("parameter expression must be one nonempty line")
        return text

    def _parameter_line_indices(self, text: str, name: str):
        span = self._block_body(text, "parameters")
        if span is None:
            return span, []
        lines = text[span[0] : span[1]].split("\n")
        matches = []
        for index, line in enumerate(lines):
            stripped = line.split("#", 1)[0].strip()
            if not stripped:
                continue
            parts = stripped.split()
            pname = parts[1] if parts[0].isdigit() and len(parts) > 1 else parts[0]
            if pname == name:
                matches.append(index)
        return span, matches

    def _rule_line_indices(self, text: str, name_or_label: str):
        span = self._block_body(text, "reaction rules")
        if span is None:
            return span, []
        lines = text[span[0] : span[1]].split("\n")
        matches = []
        target = name_or_label.strip()
        target_label = target.rstrip(":").strip()
        native_rules = list(getattr(self._model, "reaction_rules", []) or [])
        rule_idx = 0
        for index, line in enumerate(lines):
            stripped = line.split("#", 1)[0].strip()
            if not stripped:
                continue
            native_name = (
                str(getattr(native_rules[rule_idx], "rule_name", "") or "")
                if rule_idx < len(native_rules)
                else ""
            )
            rule_idx += 1
            match = re.match(
                r"^(?:(\d+)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.*)$", stripped
            )
            if match:
                lbl = match.group(2)
                rule_body = match.group(3).strip()
                if (
                    lbl == target
                    or (target_label and lbl == target_label)
                    or stripped == target
                    or rule_body == target
                    or (native_name and native_name == target)
                ):
                    matches.append(index)
                    continue
            parts = stripped.split(None, 1)
            body = parts[1] if parts[0].isdigit() and len(parts) > 1 else stripped
            if (
                body == target
                or stripped == target
                or (native_name and native_name == target)
            ):
                matches.append(index)
        return span, matches

    def _observable_line_indices(self, text: str, name: str):
        span = self._block_body(text, "observables")
        if span is None:
            return span, []
        lines = text[span[0] : span[1]].split("\n")
        matches = []
        for index, line in enumerate(lines):
            stripped = line.split("#", 1)[0].strip()
            if not stripped:
                continue
            parts = stripped.split()
            idx = 1 if parts[0].isdigit() else 0
            if len(parts) > idx + 1 and parts[idx + 1] == name:
                matches.append(index)
        return span, matches

    def _compartment_line_indices(self, text: str, name: str):
        span = self._block_body(text, "compartments")
        if span is None:
            return span, []
        lines = text[span[0] : span[1]].split("\n")
        matches = []
        for index, line in enumerate(lines):
            stripped = line.split("#", 1)[0].strip()
            if not stripped:
                continue
            parts = stripped.split()
            idx = 1 if parts[0].isdigit() else 0
            if len(parts) > idx and parts[idx] == name:
                matches.append(index)
        return span, matches

    def _molecule_type_line_indices(self, text: str, name_or_pattern: str):
        span = self._block_body(text, "molecule types")
        if span is None:
            return span, []
        lines = text[span[0] : span[1]].split("\n")
        matches = []
        target = name_or_pattern.strip()
        target_name = target.split("(", 1)[0].strip()
        for index, line in enumerate(lines):
            stripped = line.split("#", 1)[0].strip()
            if not stripped:
                continue
            parts = stripped.split(None, 1)
            mol_def = parts[1] if parts[0].isdigit() and len(parts) > 1 else stripped
            mol_name = mol_def.split("(", 1)[0].strip()
            if mol_name == target_name or mol_def == target:
                matches.append(index)
        return span, matches

    def _function_line_indices(self, text: str, name: str):
        span = self._block_body(text, "functions")
        if span is None:
            return span, []
        lines = text[span[0] : span[1]].split("\n")
        matches = []
        for index, line in enumerate(lines):
            stripped = line.split("#", 1)[0].strip()
            if not stripped:
                continue
            parts = stripped.split()
            idx = 1 if parts[0].isdigit() else 0
            if len(parts) > idx:
                fn_token = parts[idx]
                fn_name = fn_token.split("(", 1)[0].strip()
                if fn_name == name:
                    matches.append(index)
        return span, matches

    _CANONICAL_ACTION_NAMES = {
        "setparameter": "setParameter",
        "setconcentration": "setConcentration",
        "addconcentration": "addConcentration",
        "saveconcentrations": "saveConcentrations",
        "resetconcentrations": "resetConcentrations",
        "saveparameters": "saveParameters",
        "resetparameters": "resetParameters",
        "setvolume": "setVolume",
        "writexml": "writeXML",
        "writesbml": "writeSBML",
        "writesbmlmulti": "writeSBMLMulti",
        "writemodel": "writeModel",
        "writenetwork": "writeNetwork",
        "writefile": "writeFile",
        "writemfile": "writeMfile",
        "writemexfile": "writeMexfile",
        "writecppfile": "writeCPPfile",
        "writecpyfile": "writeCPYfile",
        "writelatex": "writeLatex",
        "writemdl": "writeMDL",
        "writessc": "writeSSC",
        "writessccfg": "writeSSCcfg",
        "readfile": "readFile",
        "linearparametersensitivity": "LinearParameterSensitivity",
    }

    @staticmethod
    def _format_action_bngl(action) -> str:
        raw_name = str(action.name)
        lower_name = raw_name.lower()
        name = BioNetGenModel._CANONICAL_ACTION_NAMES.get(lower_name, raw_name)
        args = dict(getattr(action, "arguments", {}) or {})
        if lower_name in {
            "setconcentration",
            "addconcentration",
            "setparameter",
            "setvolume",
        } and ("target" in args and "value" in args):
            raw_target = str(args["target"])
            if len(raw_target) >= 2 and (
                (raw_target[0] == '"' and raw_target[-1] == '"')
                or (raw_target[0] == "'" and raw_target[-1] == "'")
            ):
                raw_target = raw_target[1:-1]
            target = raw_target.replace("\\", "\\\\").replace('"', '\\"')
            return f'{name}("{target}", {args["value"]})'
        if not args:
            return f"{name}()"
        if list(args.keys()) == ["value"]:
            return f"{name}({args['value']})"
        formatted = ", ".join(f"{k}=>{v}" for k, v in args.items())
        return f"{name}({{{formatted}}})"

    @staticmethod
    def _inject_preserved_directives(
        bngl_text: str,
        *,
        model_name: str = "",
        actions: Optional[Sequence[Any]] = None,
        protocol_actions: Optional[Sequence[Any]] = None,
    ) -> str:
        text = bngl_text
        if model_name and not re.search(r"(?im)^[ \t]*setModelName\s*\(", text):
            escaped = str(model_name).replace("\\", "\\\\").replace('"', '\\"')
            text = f'setModelName("{escaped}")\n' + text
        if (
            protocol_actions
            and BioNetGenModel._block_line("protocol", "begin").search(text) is None
        ):
            proto_lines = "\n".join(
                "  " + BioNetGenModel._format_action_bngl(act)
                for act in protocol_actions
            )
            end_model = BioNetGenModel._block_line("model", "end").search(text)
            if end_model is not None:
                text = (
                    text[: end_model.start()]
                    + "begin protocol\n"
                    + proto_lines
                    + "\nend protocol\n"
                    + text[end_model.start() :]
                )
        if actions:
            action_lines = "\n".join(
                BioNetGenModel._format_action_bngl(act) for act in actions
            )
            if not text.endswith("\n"):
                text += "\n"
            text += action_lines + "\n"
        return text

    def _edit_topology(
        self,
        operation: str,
        edit,
        *,
        drop_parameter_override: Optional[str] = None,
    ) -> None:
        self._require_export_supported(operation)
        if _cpp is None:
            raise RuntimeError("the BNG3 native extension is not available")
        saved_name = str(getattr(self._model, "model_name", "") or "")
        saved_actions = list(getattr(self._model, "actions", []) or [])
        saved_protocol = list(getattr(self._model, "protocol_actions", []) or [])
        edited = edit(_cpp.io.write_bngl_string(self._model))
        edited = self._inject_preserved_directives(
            edited,
            model_name=saved_name,
            actions=saved_actions,
            protocol_actions=saved_protocol,
        )
        try:
            model = _cpp.parse_string(edited, source_path=self._source_path or "")
        except TypeError:
            # An extension built before parse_string accepted a source path.
            model = _cpp.parse_string(edited)
        except Exception as exc:
            raise ValueError(f"{operation} produced an invalid model: {exc}") from exc
        if saved_name and not model.model_name:
            model.set_model_name(saved_name)
        overrides = self.__dict__.get("_parameter_overrides", {})
        for name, value in overrides.items():
            if name == drop_parameter_override:
                continue
            model.set_parameter(name, value)
        try:
            _cpp.generate_network(model, max_iter=0)
        except Exception as exc:
            raise ValueError(f"{operation} produced an invalid model: {exc}") from exc
        self._model = model
        if drop_parameter_override is not None:
            overrides.pop(drop_parameter_override, None)
        self._network = None
        self._crn_bundle_cache = None
        self._continuation_network = None
        self._network_from_continuation = False
        self._simulation_has_run = False
        self._nf_continuation = None

    def add_parameter(self, name: str, value) -> None:
        """Add a parameter, as a line in the BNGL parameters block."""
        if not self._IDENTIFIER.match(str(name)):
            raise ValueError(f"invalid parameter name {name!r}")
        val_str = self._format_parameter_value(value)
        line = f"{name} {val_str}"

        def edit(text: str) -> str:
            _span, matches = self._parameter_line_indices(text, name)
            if matches:
                raise ValueError(f"parameter {name!r} already exists")
            return self._insert_block_line(text, "parameters", line)

        self._edit_topology("add_parameter", edit)

    def remove_parameter(self, name: str) -> None:
        """Remove one parameter by name."""
        target = str(name).strip()
        if not target:
            raise ValueError("parameter name must be non-empty")

        def edit(text: str) -> str:
            span, matches = self._parameter_line_indices(text, target)
            if not matches:
                raise ValueError(f"no parameter {target!r}")
            if len(matches) > 1:
                raise ValueError(f"parameter {target!r} matches {len(matches)} entries")
            lines = text[span[0] : span[1]].split("\n")
            del lines[matches[0]]
            return text[: span[0]] + "\n".join(lines) + text[span[1] :]

        self._edit_topology("remove_parameter", edit, drop_parameter_override=target)

    def add_compartment(
        self,
        name: str,
        dimension: int,
        volume,
        parent: Optional[str] = None,
    ) -> None:
        """Add a compartment, as a line in the BNGL compartments block."""
        if not self._IDENTIFIER.match(str(name)):
            raise ValueError(f"invalid compartment name {name!r}")
        if isinstance(dimension, bool) or int(dimension) != dimension or dimension < 0:
            raise ValueError("dimension must be a nonnegative integer")
        if parent is not None and not self._IDENTIFIER.match(str(parent)):
            raise ValueError(f"invalid parent compartment name {parent!r}")
        line = f"{name} {int(dimension)} {self._format_amount(volume)}"
        if parent is not None:
            line += f" {parent}"
        self._edit_topology(
            "add_compartment",
            lambda text: self._insert_block_line(text, "compartments", line),
        )

    def remove_compartment(self, name: str) -> None:
        """Remove a compartment by name."""
        target = str(name).strip()
        if not target:
            raise ValueError("compartment name must be non-empty")

        def edit(text: str) -> str:
            span, matches = self._compartment_line_indices(text, target)
            if not matches:
                raise ValueError(f"no compartment {target!r}")
            if len(matches) > 1:
                raise ValueError(
                    f"compartment {target!r} matches {len(matches)} entries"
                )
            pattern = rf"@\s*{re.escape(target)}\b"
            for block in (
                "seed species",
                "reaction rules",
                "observables",
                "compartments",
            ):
                bspan = self._block_body(text, block)
                if bspan is not None:
                    block_text = text[bspan[0] : bspan[1]]
                    if block == "compartments":
                        lines = [
                            l
                            for i, l in enumerate(block_text.split("\n"))
                            if i != matches[0]
                        ]
                        if any(
                            re.search(rf"\b{re.escape(target)}\b", l.split("#", 1)[0])
                            for l in lines
                        ):
                            raise ValueError(
                                f"compartment {target!r} is still referenced as parent in compartments"
                            )
                    elif re.search(pattern, block_text):
                        raise ValueError(
                            f"compartment {target!r} is still referenced in {block}"
                        )
            lines = text[span[0] : span[1]].split("\n")
            del lines[matches[0]]
            return text[: span[0]] + "\n".join(lines) + text[span[1] :]

        self._edit_topology("remove_compartment", edit)

    def add_molecule_type(self, definition: str) -> None:
        """Add a molecule type, for example ``"A(b,s~U~P)"`` or ``"B"``."""
        text = str(definition).strip()
        if (
            not text
            or "\n" in text
            or not re.match(
                r"^[A-Za-z_][A-Za-z0-9_]*(?:\([^()]*\))?(?:\s+population)?$", text
            )
        ):
            raise ValueError(f"invalid molecule type definition {definition!r}")
        self._edit_topology(
            "add_molecule_type",
            lambda model: self._insert_block_line(model, "molecule types", text),
        )

    def remove_molecule_type(self, name_or_definition: str) -> None:
        """Remove a molecule type by name or definition."""
        target = str(name_or_definition).strip()
        if not target:
            raise ValueError("molecule type name or definition must be non-empty")

        def edit(text: str) -> str:
            span, matches = self._molecule_type_line_indices(text, target)
            if not matches:
                raise ValueError(f"no molecule type {target!r}")
            if len(matches) > 1:
                raise ValueError(
                    f"molecule type {target!r} matches {len(matches)} entries"
                )
            mol_name = target.split("(", 1)[0].strip()
            pattern = rf"\b{re.escape(mol_name)}\s*\("
            for block in ("seed species", "reaction rules", "observables"):
                bspan = self._block_body(text, block)
                if bspan is not None:
                    if re.search(pattern, text[bspan[0] : bspan[1]]):
                        raise ValueError(
                            f"molecule type {target!r} is still referenced in {block}"
                        )
            lines = text[span[0] : span[1]].split("\n")
            del lines[matches[0]]
            return text[: span[0]] + "\n".join(lines) + text[span[1] :]

        self._edit_topology("remove_molecule_type", edit)

    def add_seed_species(
        self,
        pattern: str,
        amount,
        compartment: Optional[str] = None,
        constant: bool = False,
    ) -> None:
        """Add a seed species with an initial amount (a number or expression)."""
        text, compartment = self._split_pattern_compartment(pattern, compartment)
        pat_constant = False
        if text.startswith("$"):
            pat_constant = True
            text = text[1:]
        if not text:
            raise ValueError("pattern must be nonempty")
        if compartment is not None and not self._IDENTIFIER.match(str(compartment)):
            raise ValueError(f"invalid compartment name {compartment!r}")
        is_constant = bool(constant or pat_constant)
        line = ("$" if is_constant else "") + (
            f"@{compartment}:" if compartment is not None else ""
        )
        line += f"{text} {self._format_amount(amount)}"
        self._edit_topology(
            "add_seed_species",
            lambda model: self._insert_block_line(model, "seed species", line),
        )

    def remove_seed_species(
        self, pattern: str, compartment: Optional[str] = None
    ) -> None:
        """Remove one seed species, matched by pattern and compartment."""
        self._replace_seed_line(
            "remove_seed_species", pattern, compartment, lambda _parsed: None
        )

    def set_seed_species_amount(
        self, pattern: str, amount, compartment: Optional[str] = None
    ) -> None:
        """Set the initial amount of one seed species."""
        formatted = self._format_amount(amount)

        def replace(parsed):
            constant, seed_compartment, seed_pattern, rest = parsed
            unit = re.search(r"\[[^\]]*\]\s*$", rest)
            prefix = ("$" if constant else "") + (
                f"@{seed_compartment}:" if seed_compartment else ""
            )
            return f"{prefix}{seed_pattern} {formatted}" + (
                f" {unit.group(0).strip()}" if unit else ""
            )

        self._replace_seed_line(
            "set_seed_species_amount", pattern, compartment, replace
        )

    def move_species_to_compartment(
        self,
        pattern: str,
        compartment: str,
        from_compartment: Optional[str] = None,
    ) -> None:
        """Move one seed species to another compartment, keeping its amount."""
        if not self._IDENTIFIER.match(str(compartment)):
            raise ValueError(f"invalid compartment name {compartment!r}")

        def replace(parsed):
            constant, _old, seed_pattern, rest = parsed
            return ("$" if constant else "") + f"@{compartment}:{seed_pattern} {rest}"

        self._replace_seed_line(
            "move_species_to_compartment", pattern, from_compartment, replace
        )

    def add_observable(
        self, name: str, pattern: str, obs_type: str = "Molecules"
    ) -> None:
        """Add an observable to the observables block."""
        if not self._IDENTIFIER.match(str(name)):
            raise ValueError(f"invalid observable name {name!r}")
        if obs_type not in ("Molecules", "Species"):
            raise ValueError(
                f"observable type must be 'Molecules' or 'Species', got {obs_type!r}"
            )
        pat = str(pattern).strip()
        if not pat or "\n" in pat:
            raise ValueError("observable pattern must be a single non-empty expression")
        line = f"{obs_type} {name} {pat}"

        def edit(text: str) -> str:
            _span, matches = self._observable_line_indices(text, name)
            if matches:
                raise ValueError(f"observable {name!r} already exists")
            return self._insert_block_line(text, "observables", line)

        self._edit_topology("add_observable", edit)

    def remove_observable(self, name: str) -> None:
        """Remove an observable by name."""
        target = str(name).strip()
        if not target:
            raise ValueError("observable name must be non-empty")

        def edit(text: str) -> str:
            span, matches = self._observable_line_indices(text, target)
            if not matches:
                raise ValueError(f"no observable {target!r}")
            if len(matches) > 1:
                raise ValueError(
                    f"observable {target!r} matches {len(matches)} entries"
                )
            lines = text[span[0] : span[1]].split("\n")
            del lines[matches[0]]
            return text[: span[0]] + "\n".join(lines) + text[span[1] :]

        self._edit_topology("remove_observable", edit)

    def add_reaction_rule(self, definition: str, name: Optional[str] = None) -> None:
        """Add a reaction rule to the reaction rules block."""
        text_def = str(definition).strip()
        if not text_def or "\n" in text_def:
            raise ValueError("reaction rule definition must be a single non-empty line")
        if name is not None:
            if not self._IDENTIFIER.match(str(name)):
                raise ValueError(f"invalid reaction rule name {name!r}")
            match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.*)$", text_def)
            line = f"{name}: {match.group(2)}" if match else f"{name}: {text_def}"
        else:
            line = text_def

        self._edit_topology(
            "add_reaction_rule",
            lambda text: self._insert_block_line(text, "reaction rules", line),
        )

    def remove_reaction_rule(self, name_or_label: str) -> None:
        """Remove a reaction rule by name/label or definition."""
        target = str(name_or_label).strip()
        if not target:
            raise ValueError("reaction rule name or definition must be non-empty")

        def edit(text: str) -> str:
            span, matches = self._rule_line_indices(text, target)
            if not matches:
                raise ValueError(f"no reaction rule {target!r}")
            if len(matches) > 1:
                raise ValueError(
                    f"reaction rule {target!r} matches {len(matches)} entries"
                )
            lines = text[span[0] : span[1]].split("\n")
            del lines[matches[0]]
            return text[: span[0]] + "\n".join(lines) + text[span[1] :]

        self._edit_topology("remove_reaction_rule", edit)

    def add_function(self, definition: str, name: Optional[str] = None) -> None:
        """Add a function to the functions block."""
        text_def = str(definition).strip()
        if not text_def or "\n" in text_def:
            raise ValueError("function definition must be a single non-empty line")
        if name is not None:
            if not self._IDENTIFIER.match(str(name)):
                raise ValueError(f"invalid function name {name!r}")
            has_header = bool(
                re.match(rf"^{re.escape(name)}\s*(?:\([^)]*\))?\s*=", text_def)
            )
            if not has_header:
                line = f"{name}() = {text_def}"
            else:
                line = text_def
        else:
            line = text_def

        self._edit_topology(
            "add_function",
            lambda text: self._insert_block_line(text, "functions", line),
        )

    def remove_function(self, name: str) -> None:
        """Remove a function by name."""
        target = str(name).strip()
        if not target:
            raise ValueError("function name must be non-empty")

        def edit(text: str) -> str:
            span, matches = self._function_line_indices(text, target)
            if not matches:
                raise ValueError(f"no function {target!r}")
            if len(matches) > 1:
                raise ValueError(f"function {target!r} matches {len(matches)} entries")
            lines = text[span[0] : span[1]].split("\n")
            del lines[matches[0]]
            return text[: span[0]] + "\n".join(lines) + text[span[1] :]

        self._edit_topology("remove_function", edit)

    def generate_network(self, max_iter: Optional[int] = None) -> _cpp.GeneratedNetwork:
        carrying_session = self._continuation_network is not None
        if max_iter is None:
            for action in getattr(self._model, "actions", []):
                if action.name == "generate_network" and "max_iter" in action.arguments:
                    try:
                        max_iter = int(action.arguments["max_iter"])
                        break
                    except ValueError:
                        pass
        kwargs = {}
        if max_iter is not None:
            kwargs["max_iter"] = max_iter
        self._network = _cpp.generate_network(self._model, **kwargs)
        if carrying_session:
            _cpp.continue_simulation_from(self._continuation_network, self._network)
            self._continuation_network = None
        self._network_from_continuation = carrying_session
        return self._network

    def check_bngsim_lowering(self) -> dict:
        """Check whether this model's generated network can be lowered to BNGsim.

        Returns a dictionary with keys ``"supported"`` (bool) and
        ``"blockers"`` (list of diagnostic strings). This semantic check is
        independent of whether BNGsim is installed or compiled in.
        """
        if _cpp is None or not hasattr(_cpp, "check_bngsim_lowering"):
            raise RuntimeError("BNGsim lowering check is unavailable in this build")
        if self._network is None:
            self.generate_network()
        return dict(_cpp.check_bngsim_lowering(self._model, self._network))

    def simulate_nfnext_gpu(
        self,
        sample_times,
        *,
        seed: int = 0,
        batch_size: int = 1024,
        backend: str = "metal",
        max_events: int = 1_000_000,
        max_particles: int = 1_000_000,
        mode: str = "unary",
    ) -> GpuBatchSimResult:
        """Run an explicit network-free GPU batch from this model.

        The current GPU implementation supports one molecule type,
        one stateful site, fixed integer seed populations, static elementary
        state-change rates, and one-term ``Molecules`` observables. It has no
        CPU fallback; ``backend`` must select a compiled GPU route with a
        usable device. Sample times must be exactly representable as float32.

        Each observable array has shape ``(batch_size, len(sample_times))``.
        ``max_events`` is a per-trajectory event limit and ``max_particles``
        bounds the compiled seed population.
        """
        if _cpp is None or not hasattr(_cpp, "simulate_nfnext_gpu"):
            raise RuntimeError(
                "this installation does not include the NFnext GPU entry point"
            )
        if not isinstance(backend, str):
            raise TypeError("backend must be a string")
        try:
            times = [float(value) for value in sample_times]
        except (TypeError, ValueError) as exc:
            raise TypeError("sample_times must be a sequence of numbers") from exc
        if not times:
            raise ValueError("sample_times must not be empty")

        def integer_option(value, name: str, minimum: int) -> int:
            if isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
            try:
                result = operator.index(value)
            except TypeError as exc:
                raise TypeError(f"{name} must be an integer") from exc
            if result < minimum:
                qualifier = "positive" if minimum == 1 else "non-negative"
                raise ValueError(f"{name} must be {qualifier}")
            return result

        seed = integer_option(seed, "seed", 0)
        if seed > (1 << 64) - 1:
            raise ValueError("seed must fit an unsigned 64-bit integer")
        batch_size = integer_option(batch_size, "batch_size", 1)
        max_events = integer_option(max_events, "max_events", 1)
        max_particles = integer_option(max_particles, "max_particles", 0)
        raw = _cpp.simulate_nfnext_gpu(
            self._model,
            times,
            seed=seed,
            batch_size=batch_size,
            backend=backend,
            max_events=max_events,
            max_particles=max_particles,
            mode=mode,
        )
        return GpuBatchSimResult(raw)

    def simulate_batch_ssa(
        self,
        *,
        batch_size: int = 1000,
        t_end: float = 10.0,
        n_steps: int = 10,
        t_start: float = 0.0,
        base_seed: int = 42,
        max_sim_steps: int = 0,
        backend: str = "auto",
        threads: int = 0,
    ) -> dict:
        """Run finite-network batched direct SSA on GPU or CPU thread pool.

        ``backend="auto"`` uses the default available GPU backend when present
        and falls back to the CPU pool otherwise. Explicit ``"metal"`` and
        ``"cuda"`` fail closed if that backend is unavailable; ``"none"`` or
        ``"cpu"`` forces the CPU thread pool.
        """
        if _cpp is None:
            raise RuntimeError("this installation does not include the C++ engine")
        if self._algebraic_rules:
            raise ValueError(
                "SBML algebraic rules require method='ode' and are not supported by simulate_batch_ssa"
            )
        if not isinstance(backend, str):
            raise TypeError("backend must be a string")
        for name, value, minimum in (
            ("batch_size", batch_size, 1),
            ("n_steps", n_steps, 0),
            ("base_seed", base_seed, 0),
            ("max_sim_steps", max_sim_steps, 0),
            ("threads", threads, 0),
        ):
            if isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
            try:
                parsed = operator.index(value)
            except TypeError as exc:
                raise TypeError(f"{name} must be an integer") from exc
            if parsed < minimum:
                qualifier = "positive" if minimum == 1 else "non-negative"
                raise ValueError(f"{name} must be {qualifier}")
            if name == "batch_size":
                batch_size = parsed
            elif name == "n_steps":
                n_steps = parsed
            elif name == "base_seed":
                base_seed = parsed
            elif name == "max_sim_steps":
                max_sim_steps = parsed
            else:
                threads = parsed
        if not math.isfinite(float(t_start)) or not math.isfinite(float(t_end)):
            raise ValueError("t_start and t_end must be finite")
        if float(t_end) < float(t_start):
            raise ValueError("t_end must be greater than or equal to t_start")

        if self._network is None:
            self.generate_network()

        key = backend.strip().lower()
        if key in ("none", "cpu", "off"):
            return _cpp.simulate_batch_ssa_cpu(
                self._model,
                self._network,
                batch_size=batch_size,
                t_end=float(t_end),
                n_steps=n_steps,
                t_start=float(t_start),
                base_seed=base_seed,
                threads=threads,
                max_sim_steps=max_sim_steps,
            )
        if key in ("", "auto") and _cpp.default_gpu_backend() == "none":
            return _cpp.simulate_batch_ssa_cpu(
                self._model,
                self._network,
                batch_size=batch_size,
                t_end=float(t_end),
                n_steps=n_steps,
                t_start=float(t_start),
                base_seed=base_seed,
                threads=threads,
                max_sim_steps=max_sim_steps,
            )
        try:
            return _cpp.simulate_batch_ssa_gpu(
                self._model,
                self._network,
                batch_size=batch_size,
                t_end=float(t_end),
                n_steps=n_steps,
                t_start=float(t_start),
                base_seed=base_seed,
                max_sim_steps=max_sim_steps,
                backend=backend,
            )
        except RuntimeError as exc:
            msg = str(exc).lower()
            is_arg_error = any(
                tok in msg
                for tok in (
                    "batch_size",
                    "n_steps",
                    "t_end",
                    "t_start",
                    "simulation interval",
                    "max_sim_steps",
                    "different network",
                )
            )
            if (
                key in ("", "auto")
                and not is_arg_error
                and any(
                    tok in msg
                    for tok in (
                        "falling back to cpu",
                        "unavailable",
                        "not supported",
                        "unsupported",
                        "gpu",
                        "metal backend:",
                        "cuda backend:",
                        "invalid/non-finite functional rate",
                        "overflowed int32",
                        "exceeded float32",
                        "exceeds float32",
                    )
                )
            ):
                return _cpp.simulate_batch_ssa_cpu(
                    self._model,
                    self._network,
                    batch_size=batch_size,
                    t_end=float(t_end),
                    n_steps=n_steps,
                    t_start=float(t_start),
                    base_seed=base_seed,
                    threads=threads,
                    max_sim_steps=max_sim_steps,
                )
            raise

    def simulate(
        self,
        method: str = "ode",
        t_end: float = 100.0,
        n_steps: int = 100,
        t_start: float = 0.0,
        rtol: float = 1e-8,
        atol: float = 1e-12,
        seed: int = 0,
        pla_config: str = "",
        psa_poplevel: float = 100.0,
        verbose: bool = False,
        max_step: float = 0.0,
        steady_state: bool = False,
        steady_state_tol: Optional[float] = None,
        stop_if: str = "",
        sample_times=None,
        max_sim_steps: int = 0,
        output_step_interval: int = 0,
        sparse: bool = False,
        check_product_scale: Optional[float] = None,
        equilibrate: float = 0.0,
        traversal_limit: int = -1,
        backend: Optional[str] = None,
        continue_simulation: bool = False,
        population_threshold: int = 0,
        batch_size: int = 0,
        batch_gpu_preferred: bool = True,
        batch_gpu_backend: str = "auto",
        max_num_steps: int = 0,
        ida_constraint_preconditioner: bool = False,
    ) -> SimResult:
        """Run a simulation using the specified method.

        Parameters
        ----------
        method : str
            One of "ode", "ssa", "nf" (network-free default, NFnext), "nfcore",
            "nfnext", "pla", or "psa".
        t_end : float
            End time for simulation.
        n_steps : int
            Number of output time steps.
        t_start : float
            Absolute start time for the simulation. NF uses this time for
            time-dependent functions and output coordinates.
        continue_simulation : bool
            Continue the last successful native ODE/SSA or hybrid NF
            trajectory from ``t_start``. Hybrid stages must use the same
            engine and start at the previous endpoint. Parameter changes
            between stages update rates while preserving the live state.
            The default starts a fresh trajectory.
        rtol, atol : float
            Relative and absolute tolerances (ODE only).
        seed : int
            Random seed for SSA/NF and random SBML event assignments in ODE
            simulations (0 = system default). It has no effect on deterministic
            ODE trajectories without random event assignments.
        pla_config : str
            PLA configuration string (PLA only).
        psa_poplevel : float
            Population level threshold for PSA (PSA only).
        verbose : bool
            Print progress information.
        max_step : float
            Maximum internal CVODE step size (ODE only; 0 disables the limit).
        max_num_steps : int
            Maximum internal CVODE/IDA steps per output interval (ODE only;
            0 uses the default adaptive budget of 2,000 up to 10,000).
        steady_state : bool
            Stop an ODE run when the derivative norm is below the tolerance.
        steady_state_tol : float, optional
            Derivative tolerance for steady-state stopping.
        stop_if : str
            Expression evaluated at output points/events; a nonzero value stops
            ODE/SSA simulation.
        sample_times : sequence of float, optional
            Strictly increasing ODE/SSA/NF output times between ``t_start``
            and ``t_end``. If the final time is omitted, ``t_end`` is appended.
        max_sim_steps : int
            Maximum internal SSA reaction events (0 = unlimited).
        output_step_interval : int
            Output every N internal SSA reaction events when ``sample_times``
            is not set.
        sparse : bool
            Request the iterative sparse (GMRES) CVODE linear solver. When
            ``False`` (default), uses the dense linear solver at any network
            size, matching BNG2.
        ida_constraint_preconditioner : bool
            Opt in to a constraint-block left preconditioner for native sparse
            IDA. Requires algebraic rules and sparse=True. Smooth constraints
            with independent algebraic targets are supported; other structures
            use unpreconditioned GMRES. Neither residual nor error tolerances change.
            The returned ida_constraint_stats records the actual solver.
        check_product_scale : float
            Warn when an ODE species exceeds this positive threshold.
        equilibrate : float
            NFcore equilibration time before sampling. NFcore only
            (``method="nfcore"``).
        traversal_limit : int
            NFsim bonded-neighborhood traversal depth. ``-1`` uses the
            adapter's model-derived recommendation; non-negative values mirror
            NFsim's ``-utl`` control. NFcore only (``method="nfcore"``).
        backend : str, optional
            Finite-network backend selector for ODE/SSA: ``"auto"`` (default,
            resolves to native BNG3), ``"native"``, or opt-in ``"bngsim"``.
            When omitted, falls back to the ``BIONETGEN_FINITE_BACKEND``
            environment variable (default ``"auto"``). Explicit
            ``backend="bngsim"`` fails closed if neither the compiled C++
            adapter (``BUILD_BNGSIM_ADAPTER``) nor the optional Python
            ``bngsim`` package is available, or if the model/options use
            constructs BNGsim cannot execute faithfully.

        Returns
        -------
        SimResult
            Object containing time, observable, and concentration arrays.
        """
        if not isinstance(method, str):
            raise TypeError("method must be a string")
        if not isinstance(continue_simulation, bool):
            raise TypeError("continue_simulation must be a boolean")
        method = method.lower()
        if method == "nfcore2":
            raise ValueError(
                "method='nfcore2' is an unpromoted prototype engine; "
                "use method='nfcore' for NFcore or method='nf'/'nfnext' for NFnext"
            )
        if method not in {"ode", "ssa", "nf", "nfcore", "nfnext", "pla", "psa", "rm"}:
            raise ValueError(
                "Unknown simulation method: "
                f"{method!r}. Use 'ode', 'ssa', 'nf', 'nfcore', 'nfnext', 'pla', 'psa', or 'rm'."
            )
        if self._algebraic_rules and method != "ode":
            raise ValueError("SBML algebraic rules require method='ode'")
        if not isinstance(ida_constraint_preconditioner, bool):
            raise TypeError("ida_constraint_preconditioner must be a boolean")
        if ida_constraint_preconditioner and (
            not sparse or method != "ode" or not self._algebraic_rules
        ):
            raise ValueError(
                "ida_constraint_preconditioner requires sparse native IDA and algebraic rules"
            )
        nf_method = "nfnext" if method == "nf" else method
        is_network_free = nf_method in {"nfcore", "nfnext", "rm"}
        retain_nf_state = nf_method in {"nfcore", "nfnext"}
        if continue_simulation and method not in {"ode", "ssa"} and not retain_nf_state:
            raise ValueError(
                "continue_simulation requires native ODE, SSA, or hybrid NF"
            )
        native_fresh_run = method in {"ode", "ssa"} and not continue_simulation
        if (
            not continue_simulation
            and self._simulation_has_run
            and not native_fresh_run
        ):
            self.reset_simulation()
        if not math.isfinite(float(t_start)) or not math.isfinite(float(t_end)):
            raise ValueError("t_start and t_end must be finite")
        if t_end < t_start:
            raise ValueError("t_end must be greater than or equal to t_start")
        if isinstance(n_steps, bool):
            raise TypeError("n_steps must be a positive integer")
        try:
            n_steps = operator.index(n_steps)
        except TypeError as exc:
            raise TypeError("n_steps must be a positive integer") from exc
        if n_steps < 0 or (n_steps == 0 and sample_times is None):
            raise ValueError("n_steps must be positive unless sample_times is set")
        if not math.isfinite(float(rtol)) or rtol <= 0.0:
            raise ValueError("rtol must be finite and positive")
        if not math.isfinite(float(atol)) or atol <= 0.0:
            raise ValueError("atol must be finite and positive")
        if not math.isfinite(float(psa_poplevel)):
            raise ValueError("psa_poplevel must be finite")
        if not math.isfinite(float(max_step)) or max_step < 0.0:
            raise ValueError("max_step must be finite and non-negative")
        if steady_state_tol is None:
            steady_state_tol = atol
        if not math.isfinite(float(steady_state_tol)) or steady_state_tol <= 0.0:
            raise ValueError("steady_state_tol must be finite and positive")
        if not isinstance(stop_if, str):
            raise TypeError("stop_if must be a string")
        if check_product_scale is not None:
            if (
                not math.isfinite(float(check_product_scale))
                or float(check_product_scale) < 0.0
            ):
                raise ValueError("check_product_scale must be finite and non-negative")
        ode_check_product_scale = (
            float(check_product_scale) if check_product_scale is not None else 0.0
        )
        if not math.isfinite(float(equilibrate)) or equilibrate < 0.0:
            raise ValueError("equilibrate must be finite and non-negative")
        if isinstance(traversal_limit, bool):
            raise TypeError("traversal_limit must be -1 or a non-negative integer")
        try:
            traversal_limit = operator.index(traversal_limit)
        except TypeError as exc:
            raise TypeError(
                "traversal_limit must be -1 or a non-negative integer"
            ) from exc
        if traversal_limit < -1:
            raise ValueError("traversal_limit must be -1 or a non-negative integer")
        if method != "nfcore" and equilibrate != 0.0:
            raise ValueError("equilibrate is supported only for method='nfcore'")
        if method != "nfcore" and traversal_limit != -1:
            raise ValueError("traversal_limit is supported only for method='nfcore'")
        if isinstance(batch_size, bool):
            raise TypeError("batch_size must be a non-negative integer")
        try:
            batch_size = operator.index(batch_size)
        except TypeError as exc:
            raise TypeError("batch_size must be a non-negative integer") from exc
        if batch_size < 0:
            raise ValueError("batch_size must be a non-negative integer")
        if not isinstance(batch_gpu_preferred, bool):
            raise TypeError("batch_gpu_preferred must be a boolean")
        if not isinstance(batch_gpu_backend, str):
            raise TypeError("batch_gpu_backend must be a string")
        if batch_size > 0 and method != "ssa":
            raise ValueError("batch_size is supported only for method='ssa'")
        for option_name, option_value in {
            "max_sim_steps": max_sim_steps,
            "output_step_interval": output_step_interval,
            "max_num_steps": max_num_steps,
        }.items():
            if isinstance(option_value, bool):
                raise TypeError(f"{option_name} must be a non-negative integer")
            try:
                option_value = operator.index(option_value)
            except TypeError as exc:
                raise TypeError(
                    f"{option_name} must be a non-negative integer"
                ) from exc
            if option_value < 0:
                raise ValueError(f"{option_name} must be a non-negative integer")
            if option_name == "max_sim_steps":
                max_sim_steps = option_value
            elif option_name == "output_step_interval":
                output_step_interval = option_value
            else:
                max_num_steps = option_value

        normalized_sample_times = []
        if sample_times is not None:
            try:
                normalized_sample_times = [float(value) for value in sample_times]
            except (TypeError, ValueError) as exc:
                raise TypeError("sample_times must be a sequence of numbers") from exc
            if not normalized_sample_times:
                raise ValueError("sample_times must not be empty")
            if any(not math.isfinite(value) for value in normalized_sample_times):
                raise ValueError("sample_times must contain only finite values")
            if any(
                later <= earlier
                for earlier, later in zip(
                    normalized_sample_times, normalized_sample_times[1:]
                )
            ):
                raise ValueError("sample_times must be strictly increasing")
            if (
                normalized_sample_times[0] < t_start
                or normalized_sample_times[-1] > t_end
            ):
                raise ValueError("sample_times must lie between t_start and t_end")
            if normalized_sample_times[-1] < t_end:
                normalized_sample_times.append(float(t_end))
        if n_steps == 0 and not normalized_sample_times:
            raise ValueError("n_steps must be positive unless sample_times is set")

        ode_only_options = max_step > 0.0 or max_num_steps > 0 or steady_state or sparse
        if method != "ode" and ode_only_options:
            raise ValueError(
                "max_step, max_num_steps, steady-state, and sparse are "
                "supported only for method='ode'"
            )
        if check_product_scale is not None and float(check_product_scale) > 0.0:
            if method not in {"ode", "psa"}:
                raise ValueError(
                    "check_product_scale is supported only for method='ode' or method='psa'"
                )
        if method == "ode" and (max_sim_steps or output_step_interval):
            raise ValueError(
                "max_sim_steps and output_step_interval are supported only "
                "for method='ssa'"
            )
        if method not in {"ode", "ssa"} and (
            stop_if or max_sim_steps or output_step_interval
        ):
            raise ValueError(
                "stop_if, max_sim_steps, and output_step_interval are supported "
                "only for method='ode' or method='ssa'"
            )

        nf_state = None
        if is_network_free and continue_simulation:
            previous = self._nf_continuation
            if previous is None or previous[0] != nf_method:
                raise ValueError(
                    "hybrid continuation requires a previous stage on the same engine"
                )
            if previous[1] != t_start:
                raise ValueError(
                    "hybrid continuation must start at the previous endpoint"
                )
            nf_state = previous[2]

        from bionetgen.bngsim_backend import (
            bngsim_capabilities as _bngsim_capabilities,
            normalize_finite_backend as _normalize_finite_backend,
            simulate_nf_via_python_bngsim as _simulate_nf_via_python_bngsim,
            simulate_via_python_bngsim as _simulate_via_python_bngsim,
            validate_nf_backend as _validate_nf_backend,
        )

        use_bngsim = False
        bngsim_provider = None
        if is_network_free:
            use_bngsim_nf = _validate_nf_backend(backend, method)
            if use_bngsim_nf:
                bngsim_nf_res = _simulate_nf_via_python_bngsim(
                    self._model,
                    method=method,
                    t_start=t_start,
                    t_end=t_end,
                    n_steps=n_steps,
                    sample_times=normalized_sample_times,
                    seed=seed,
                )
                bngsim_nf_res["backend"] = "bngsim"
                bngsim_nf_res["construction_path"] = "python-bngsim"
                return SimResult(bngsim_nf_res)
            if nf_method == "rm":
                raise ValueError(
                    "method='rm' on model.simulate() currently requires backend='bngsim'"
                )
            if nf_method == "nfnext":
                # DECISIONS.md item 4: after full network-free corpus parity,
                # method="nf" defaults to NFnext. NFcore remains explicitly
                # selectable via method="nfcore".
                zero_duration_grid = not normalized_sample_times and float(
                    t_end
                ) == float(t_start)
                times = normalized_sample_times
                if zero_duration_grid:
                    times = [float(t_start)]
                    expected_zero_len = n_steps + 1
                elif not times:
                    dt = (t_end - t_start) / float(n_steps)
                    times = [t_start + i * dt for i in range(n_steps)] + [t_end]
                    expected_zero_len = None
                else:
                    expected_zero_len = None
                requested_count = len(times)
                if retain_nf_state and times[-1] < t_end:
                    times = [*times, t_end]
                time_offset = (
                    -float(t_start)
                    if (nf_state is None and float(t_start) < 0.0)
                    else 0.0
                )
                sim_t_start = float(t_start) + time_offset
                sim_times = [float(tv) + time_offset for tv in times]
                raw = _cpp.simulate_nfnext(
                    self._model,
                    sample_times=sim_times,
                    seed=seed,
                    max_events=max_sim_steps if max_sim_steps > 0 else 1_000_000,
                    t_start=sim_t_start,
                    continuation=nf_state,
                    retain_state=retain_nf_state,
                    population_threshold=population_threshold,
                )
                if time_offset != 0.0:
                    import numpy as np

                    raw["time"] = np.asarray(raw["time"], dtype=float) - time_offset
                if len(times) != requested_count:
                    raw["time"] = raw["time"][:requested_count]
                    raw["observables"] = {
                        name: values[:requested_count]
                        for name, values in raw["observables"].items()
                    }
                if expected_zero_len is not None and len(raw["time"]) == 1:
                    import numpy as np

                    raw["time"] = np.full(
                        expected_zero_len, float(t_start), dtype=float
                    )
                    raw["observables"] = {
                        name: np.repeat(
                            np.asarray(values, dtype=float), expected_zero_len
                        )
                        for name, values in raw["observables"].items()
                    }
                    if "functions" in raw and isinstance(raw["functions"], dict):
                        raw["functions"] = {
                            name: np.repeat(
                                np.asarray(values, dtype=float), expected_zero_len
                            )
                            for name, values in raw["functions"].items()
                        }
                if isinstance(raw, dict) and "backend" not in raw:
                    raw["backend"] = "nfnext"
            else:
                raw = _cpp.simulate_nf(
                    self._model,
                    t_end=t_end,
                    n_steps=n_steps,
                    t_start=t_start,
                    seed=seed,
                    verbose=verbose,
                    equilibrate=equilibrate,
                    source_path=self._source_path or "",
                    sample_times=normalized_sample_times,
                    traversal_limit=traversal_limit,
                    require_direct=getattr(self, "_native_bngir_v02_only", False),
                    continuation=nf_state,
                    retain_state=retain_nf_state,
                )
                # NFsim path remains independent; annotate backend for diagnostics.
                if isinstance(raw, dict) and "backend" not in raw:
                    raw["backend"] = "nfsim"
        else:
            # Finite-network backend dispatch (ADR 0003).
            # Native BNG3 solvers are the strict default ("auto" -> "native").
            # Explicit "bngsim" opts into LANL BNGsim (compiled C++ adapter
            # first, optional Python bngsim package bridge second) and fails
            # closed if unavailable or not faithfully lowerable.
            eb = _normalize_finite_backend(backend)

            fresh_snapshot = None
            if native_fresh_run and eb != "bngsim":
                fresh_snapshot = (
                    self._network,
                    self._continuation_network,
                    self._network_from_continuation,
                    self._simulation_has_run,
                )

            def restore_failed_fresh_run():
                if fresh_snapshot is not None:
                    (
                        self._network,
                        self._continuation_network,
                        self._network_from_continuation,
                        self._simulation_has_run,
                    ) = fresh_snapshot

            if eb == "bngsim" and self._simulation_has_run and not continue_simulation:
                self.reset_simulation()

            if native_fresh_run:
                if self._network is None:
                    # A parameter change retains the previous network only
                    # for an explicit continuation. Fresh compilation uses
                    # current seeds.
                    self._continuation_network = None
                elif self._network_from_continuation:
                    self._network = None
                    self._network_from_continuation = False
                    self._continuation_network = None

            if self._network is None:
                try:
                    self.generate_network()
                except Exception:
                    restore_failed_fresh_run()
                    raise

            # Native BNG3 is the permanent default (ADR 0003); explicit bngsim
            # fails closed on unavailability or unsupported constructs.
            use_bngsim = eb == "bngsim"
            bngsim_blockers = None

            if use_bngsim:
                if self._algebraic_rules:
                    raise RuntimeError(
                        "SBML algebraic rules require the native IDA solver"
                    )
                if continue_simulation:
                    raise RuntimeError(
                        "continue_simulation requires the native ODE or SSA backend"
                    )
                # PLA is not claimed for BNGsim — fail closed before any
                # lowering check so the message is precise even when the build
                # is unavailable.
                if method == "pla":
                    raise RuntimeError(
                        "BNGsim backend does not yet support method='pla'; native fallback required"
                    )
                if method in ("ssa", "psa") and batch_size > 0:
                    raise RuntimeError(
                        "BNGsim backend does not support batch_size; "
                        "use backend='native' or 'auto'"
                    )
                # Solver availability and semantic lowerability are separate
                # capabilities; check each boundary before dispatch.
                if _cpp is None or not hasattr(_cpp, "check_bngsim_lowering"):
                    raise RuntimeError("BNGsim backend unavailable in this build")
                caps = _bngsim_capabilities()
                bngsim_provider = caps.get("provider")
                if not caps.get("available", False) or bngsim_provider is None:
                    raise RuntimeError(
                        "BNGsim backend unavailable: build without BUILD_BNGSIM_ADAPTER "
                        "and optional Python 'bngsim' package is not installed"
                    )
                try:
                    chk = _cpp.check_bngsim_lowering(self._model, self._network)
                    if not chk.get("supported", False):
                        blockers = chk.get("blockers", [])
                        bngsim_blockers = (
                            "; ".join(blockers) if blockers else "unsupported"
                        )
                        # Distinguish build vs semantic for the error prefix.
                        if any("unavailable" in b.lower() for b in blockers):
                            raise RuntimeError(
                                f"BNGsim backend unavailable: {bngsim_blockers}"
                            )
                        raise RuntimeError(
                            f"BioNetGen finite-network backend cannot represent model for BNGsim: {bngsim_blockers}"
                        )
                except RuntimeError:
                    raise
                except Exception as exc:
                    raise RuntimeError(f"BNGsim lowering check failed: {exc}") from exc

            if method == "ode":
                if use_bngsim:
                    if bngsim_provider == "cpp":
                        raw = _cpp.simulate_ode_bngsim(
                            self._model,
                            self._network,
                            t_end=t_end,
                            n_steps=n_steps,
                            t_start=t_start,
                            rtol=rtol,
                            atol=atol,
                            method="cvode",
                            max_step=max_step,
                            steady_state=steady_state,
                            steady_state_tol=steady_state_tol,
                            stop_if=stop_if,
                            sample_times=normalized_sample_times,
                            max_sim_steps=max_sim_steps,
                            output_step_interval=output_step_interval,
                            sparse=sparse,
                            check_product_scale=ode_check_product_scale,
                            max_num_steps=max_num_steps,
                        )
                    else:
                        raw = _simulate_via_python_bngsim(
                            self._model,
                            self._network,
                            method="ode",
                            t_start=t_start,
                            t_end=t_end,
                            n_steps=n_steps,
                            rtol=rtol,
                            atol=atol,
                            seed=seed,
                            max_step=max_step,
                            steady_state=steady_state,
                            steady_state_tol=steady_state_tol,
                            stop_if=stop_if,
                            sample_times=normalized_sample_times,
                            max_sim_steps=max_sim_steps,
                            output_step_interval=output_step_interval,
                            sparse=sparse,
                            check_product_scale=ode_check_product_scale,
                            batch_size=batch_size,
                            max_num_steps=max_num_steps,
                        )
                    if isinstance(raw, dict) and "backend" not in raw:
                        raw["backend"] = "bngsim"
                else:
                    try:
                        raw = _cpp.simulate_ode(
                            self._model,
                            self._network,
                            t_end=t_end,
                            n_steps=n_steps,
                            t_start=t_start,
                            rtol=rtol,
                            atol=atol,
                            method="cvode",
                            seed=seed,
                            max_step=max_step,
                            steady_state=steady_state,
                            steady_state_tol=steady_state_tol,
                            stop_if=stop_if,
                            sample_times=normalized_sample_times,
                            max_sim_steps=max_sim_steps,
                            output_step_interval=output_step_interval,
                            continue_simulation=continue_simulation,
                            fresh_from_initial_state=native_fresh_run,
                            sparse=sparse,
                            check_product_scale=ode_check_product_scale,
                            algebraic_rules=self._algebraic_rules,
                            ida_constraint_preconditioner=ida_constraint_preconditioner,
                            max_num_steps=max_num_steps,
                        )
                    except Exception:
                        restore_failed_fresh_run()
                        raise
                    if isinstance(raw, dict) and "backend" not in raw:
                        raw["backend"] = "native"
            elif method == "ssa":
                if use_bngsim:
                    if bngsim_provider == "cpp":
                        raw = _cpp.simulate_ssa_bngsim(
                            self._model,
                            self._network,
                            t_end=t_end,
                            n_steps=n_steps,
                            t_start=t_start,
                            seed=seed,
                            stop_if=stop_if,
                            sample_times=normalized_sample_times,
                            max_sim_steps=max_sim_steps,
                            output_step_interval=output_step_interval,
                        )
                    else:
                        raw = _simulate_via_python_bngsim(
                            self._model,
                            self._network,
                            method="ssa",
                            t_start=t_start,
                            t_end=t_end,
                            n_steps=n_steps,
                            rtol=rtol,
                            atol=atol,
                            seed=seed,
                            max_step=max_step,
                            steady_state=steady_state,
                            steady_state_tol=steady_state_tol,
                            stop_if=stop_if,
                            sample_times=normalized_sample_times,
                            max_sim_steps=max_sim_steps,
                            output_step_interval=output_step_interval,
                            sparse=sparse,
                            check_product_scale=ode_check_product_scale,
                            batch_size=batch_size,
                        )
                    if isinstance(raw, dict) and "backend" not in raw:
                        raw["backend"] = "bngsim"
                else:
                    try:
                        raw = _cpp.simulate_ssa(
                            self._model,
                            self._network,
                            t_end=t_end,
                            n_steps=n_steps,
                            t_start=t_start,
                            seed=seed,
                            stop_if=stop_if,
                            sample_times=normalized_sample_times,
                            max_sim_steps=max_sim_steps,
                            output_step_interval=output_step_interval,
                            batch_size=batch_size,
                            batch_gpu_preferred=batch_gpu_preferred,
                            batch_gpu_backend=batch_gpu_backend,
                            continue_simulation=continue_simulation,
                            fresh_from_initial_state=native_fresh_run,
                        )
                    except Exception:
                        restore_failed_fresh_run()
                        raise
                    if isinstance(raw, dict) and "backend" not in raw:
                        raw["backend"] = "native"
            elif method == "pla":
                # PLA/PSA not yet routed through BNGsim in this phase; keep native
                # but surface a precise message if backend=bngsim was requested.
                if use_bngsim:
                    raise RuntimeError(
                        "BNGsim backend does not yet support method='pla'; native fallback required"
                    )
                raw = _cpp.simulate_pla(
                    self._model,
                    self._network,
                    t_end=t_end,
                    n_steps=n_steps,
                    config_str=pla_config,
                    t_start=t_start,
                    seed=seed,
                    sample_times=normalized_sample_times,
                )
                if (
                    not normalized_sample_times
                    and float(t_end) == float(t_start)
                    and n_steps > 0
                    and len(raw["time"]) == 1
                ):
                    import numpy as np

                    expected_len = n_steps + 1
                    raw["time"] = np.full(expected_len, float(t_start), dtype=float)
                    raw["observables"] = {
                        name: np.repeat(np.asarray(values, dtype=float), expected_len)
                        for name, values in raw["observables"].items()
                    }
                    if "functions" in raw and isinstance(raw["functions"], dict):
                        raw["functions"] = {
                            name: np.repeat(
                                np.asarray(values, dtype=float), expected_len
                            )
                            for name, values in raw["functions"].items()
                        }
                    if raw.get("concentrations") is not None:
                        conc = np.asarray(raw["concentrations"], dtype=float)
                        if conc.ndim == 2 and conc.shape[0] == 1:
                            raw["concentrations"] = np.repeat(
                                conc, expected_len, axis=0
                            )
                if isinstance(raw, dict) and "backend" not in raw:
                    raw["backend"] = "native"
            elif method == "psa":
                if use_bngsim:
                    if bngsim_provider == "cpp":
                        raw = _cpp.simulate_psa_bngsim(
                            self._model,
                            self._network,
                            t_end=t_end,
                            n_steps=n_steps,
                            poplevel=psa_poplevel,
                            t_start=t_start,
                            seed=seed,
                            stop_if=stop_if,
                            sample_times=normalized_sample_times,
                            max_sim_steps=max_sim_steps,
                            output_step_interval=output_step_interval,
                        )
                    else:
                        raw = _simulate_via_python_bngsim(
                            self._model,
                            self._network,
                            method="psa",
                            t_start=t_start,
                            t_end=t_end,
                            n_steps=n_steps,
                            rtol=rtol,
                            atol=atol,
                            seed=seed,
                            max_step=max_step,
                            steady_state=steady_state,
                            steady_state_tol=steady_state_tol,
                            stop_if=stop_if,
                            sample_times=normalized_sample_times,
                            max_sim_steps=max_sim_steps,
                            output_step_interval=output_step_interval,
                            sparse=sparse,
                            check_product_scale=ode_check_product_scale,
                            batch_size=batch_size,
                            psa_poplevel=psa_poplevel,
                        )
                    if isinstance(raw, dict) and "backend" not in raw:
                        raw["backend"] = "bngsim"
                else:
                    raw = _cpp.simulate_psa(
                        self._model,
                        self._network,
                        t_end=t_end,
                        n_steps=n_steps,
                        poplevel=psa_poplevel,
                        t_start=t_start,
                        seed=seed,
                        sample_times=normalized_sample_times,
                        check_product_scale=check_product_scale,
                    )
                    if isinstance(raw, dict) and "backend" not in raw:
                        raw["backend"] = "native"
            else:
                raise AssertionError("validated method dispatch is incomplete")

        if method in {"ode", "ssa"} and not use_bngsim:
            self._simulation_has_run = True
        result = SimResult(raw)
        state = raw.pop("_continuation", None)
        self._nf_continuation = (nf_method, t_end, state) if state is not None else None
        return result

    def execute(self, verbose: bool = False) -> None:
        """Execute all actions defined in the model's action block."""
        self._require_export_supported("Action execution")
        source = self._source_path or "model.bngl"
        self._nf_continuation = None
        _cpp.execute(self._model, source, verbose=verbose)

    def write_xml(self, path: str) -> None:
        self._require_export_supported("BNG-XML export")
        self._require_no_algebraic_rules("BNG-XML export")
        _cpp.io.write_xml(self._model, path)

    def to_xml(self) -> str:
        """Serialize the model to an in-memory BNG-XML string."""
        self._require_export_supported("BNG-XML export")
        self._require_no_algebraic_rules("BNG-XML export")
        return _cpp.io.write_xml_string(self._model)

    def write_bngl(self, path: str) -> None:
        self._require_export_supported("BNGL export")
        self._require_no_algebraic_rules("BNGL export")
        _cpp.io.write_bngl(self._model, path)

    def save(self, path: str) -> None:
        """Save the model to a BNGL file (compatibility alias)."""
        self.write_bngl(path)

    def write_model(self, path: str) -> None:
        """Write the model to a BNGL file (PyBioNetGen-style alias)."""
        self.write_bngl(path)

    def _serialize_bngl_for_worker(self) -> str:
        """Serialize BNGL text including model name and actions for parallel workers."""
        self._require_export_supported("BNGL export")
        text = _cpp.io.write_bngl_string(self._model)
        saved_name = str(getattr(self._model, "model_name", "") or "")
        saved_actions = list(getattr(self._model, "actions", []) or [])
        saved_protocol = list(getattr(self._model, "protocol_actions", []) or [])
        return self._inject_preserved_directives(
            text,
            model_name=saved_name,
            actions=saved_actions,
            protocol_actions=saved_protocol,
        )

    def to_bngl(self) -> str:
        """Serialize the model to an in-memory BNGL string."""
        self._require_export_supported("BNGL export")
        self._require_no_algebraic_rules("BNGL export")
        text = _cpp.io.write_bngl_string(self._model)
        saved_name = str(getattr(self._model, "model_name", "") or "")
        if saved_name and not re.search(r"(?im)^[ \t]*setModelName\s*\(", text):
            escaped = saved_name.replace("\\", "\\\\").replace('"', '\\"')
            text = f'setModelName("{escaped}")\n' + text
        return text

    def to_bngir(self, *, provenance=None, version="0.2") -> str:
        """Serialize semantic model entities as deterministic BNGIR JSON.

        Version ``0.1`` is the compatibility wire format. Version ``0.2`` is
        the structural semantic format backed by ``bng::compile::CompiledModel``.
        """
        from bionetgen.bngir import to_bngir

        return to_bngir(self, provenance=provenance, version=version)

    def write_net(self, path: str) -> None:
        self._require_export_supported("NET export")
        self._require_no_algebraic_rules("NET export")
        if self._network is None:
            self.generate_network()
        _cpp.io.write_net(self._model, self._network, path)

    @property
    def sbml_metadata(self) -> dict:
        """Return parsed SBML source metadata (including layout/render/groups), if any."""
        if not self._source_metadata:
            return {}
        import json

        try:
            parsed = json.loads(self._source_metadata)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}

    def write_sbml(self, path: str, *, preserve_packages: bool = True) -> None:
        self._require_export_supported("SBML export")
        if self._network is None:
            self.generate_network()
        _cpp.io.write_sbml(
            self._model,
            self._network,
            path,
            source_metadata=self._source_metadata,
            algebraic_rules=self._algebraic_rules,
        )
        if preserve_packages and self._source_metadata:
            from bionetgen.atomizer.modern.metadata import (
                attach_preserved_package_metadata,
            )

            out_path = Path(path)
            original_xml = out_path.read_text(encoding="utf-8")
            updated_xml = attach_preserved_package_metadata(
                original_xml, self._source_metadata
            )
            if updated_xml != original_xml:
                out_path.write_text(updated_xml, encoding="utf-8")

    def write_matlab(self, path: str) -> None:
        self._require_export_supported("MATLAB export")
        self._require_no_algebraic_rules("MATLAB export")
        if self._network is None:
            self.generate_network()
        _cpp.io.write_matlab(self._model, self._network, path)

    def write_latex(self, path: str) -> None:
        self._require_export_supported("LaTeX export")
        self._require_no_algebraic_rules("LaTeX export")
        if self._network is None:
            self.generate_network()
        _cpp.io.write_latex(self._model, self._network, path)

    def __repr__(self) -> str:
        name = self.name or "(unnamed)"
        return (
            f"<BioNetGenModel '{name}' "
            f"rules={len(self.reaction_rules)} "
            f"species={len(self.seed_species)}>"
        )

    def _repr_html_(self) -> str:
        from bionetgen.display import render_model_html

        return render_model_html(self)


def load(path: Union[str, Path]) -> BioNetGenModel:
    """Load a BNGL model file.

    Parameters
    ----------
    path : str or Path
        Path to the .bngl file.

    Returns
    -------
    BioNetGenModel
        The loaded model.
    """
    path = str(Path(path).resolve())
    cpp_model = _cpp.parse_file(path)
    return BioNetGenModel(cpp_model, source_path=path)


def run(
    path: Union[str, Path],
    method: str = "ode",
    t_end: float = 100.0,
    n_steps: int = 100,
    **kwargs,
) -> SimResult:
    """Load a model and run its simulation in one call.

    Parameters
    ----------
    path : str or Path
        Path to the .bngl file.
    method : str
        Simulation method ("ode", "ssa", "nf", "nfcore", "nfnext", "pla", or "psa").
    t_end : float
        End time.
    n_steps : int
        Number of output steps.

    Returns
    -------
    SimResult
        Simulation results.
    """
    model = load(path)
    return model.simulate(method=method, t_end=t_end, n_steps=n_steps, **kwargs)
