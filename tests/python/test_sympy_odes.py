import pytest

pytest.importorskip("bionetgen._bionetgen_cpp")
pytest.importorskip("sympy")

from bionetgen.modelapi.sympy_odes import SympyOdes, export_sympy_odes


def test_export_sympy_odes_uses_modern_cpp_writer(tmp_path):
    bngl = tmp_path / "sympy_decay.bngl"
    bngl.write_text("""
begin model
begin parameters
    k 0.1
end parameters
begin molecule types
    X()
end molecule types
begin seed species
    X() 10
end seed species
begin observables
    Molecules Xtot X()
end observables
begin reaction rules
    X() -> 0 k
end reaction rules
end model
""")
    output_dir = tmp_path / "mex"

    result = export_sympy_odes(
        str(bngl), out_dir=str(output_dir), mex_suffix="sym", keep_files=True
    )

    assert isinstance(result, SympyOdes)
    assert result.source_path == str(output_dir / "sympy_decay_sym_mex.c")
    assert len(result.species) == 1
    assert len(result.params) == 1
    assert len(result.odes) == 1
    assert str(result.odes[0]) == "-p0*s0"


def test_ternary_inside_multi_arg_function_preserves_trailing_args():
    import sympy
    from bionetgen.modelapi.sympy_odes import (
        _math_local_dict,
        _normalize_expr,
        _safe_parse_mex_expr,
    )

    x, y, t = sympy.symbols("x y t")
    local = {"x": x, "y": y, **_math_local_dict(t)}

    expr_pow = _safe_parse_mex_expr(_normalize_expr("pow(x > 0 ? x : 1, 2)"), local)
    assert float(expr_pow.subs({x: 3})) == pytest.approx(9.0)
    assert float(expr_pow.subs({x: -2})) == pytest.approx(1.0)

    expr_max = _safe_parse_mex_expr(
        _normalize_expr("fmax(x > 0 ? x : 0, y > 0 ? y : 0)"), local
    )
    assert float(expr_max.subs({x: -5, y: 4})) == pytest.approx(4.0)
    assert float(expr_max.subs({x: 7, y: -1})) == pytest.approx(7.0)
    assert float(expr_max.subs({x: -2, y: -3})) == pytest.approx(0.0)


def test_boolean_comparison_with_one_and_zero():
    import sympy
    from bionetgen.modelapi.sympy_odes import (
        _math_local_dict,
        _normalize_expr,
        _safe_parse_mex_expr,
    )

    x, y, t = sympy.symbols("x y t")
    local = {"x": x, "y": y, **_math_local_dict(t)}

    expr_eq1 = _safe_parse_mex_expr(_normalize_expr("((x < y) == 1) ? 10 : 20"), local)
    assert float(expr_eq1.subs({x: 1, y: 5})) == pytest.approx(10.0)
    assert float(expr_eq1.subs({x: 5, y: 1})) == pytest.approx(20.0)

    expr_ne1 = _safe_parse_mex_expr(_normalize_expr("((x < y) != 1) ? 10 : 20"), local)
    assert float(expr_ne1.subs({x: 1, y: 5})) == pytest.approx(20.0)
    assert float(expr_ne1.subs({x: 5, y: 1})) == pytest.approx(10.0)


def test_unary_c_logical_not_and_numeric_symbol_conditions():
    import sympy
    from bionetgen.modelapi.sympy_odes import (
        _math_local_dict,
        _normalize_expr,
        _safe_parse_mex_expr,
    )

    x, y, t = sympy.symbols("x y t")
    local = {"x": x, "y": y, **_math_local_dict(t)}

    expr_not = _safe_parse_mex_expr(_normalize_expr("(!(x < y)) ? 10 : 20"), local)
    assert float(expr_not.subs({x: 1, y: 5})) == pytest.approx(20.0)
    assert float(expr_not.subs({x: 5, y: 1})) == pytest.approx(10.0)

    expr_not_eq0 = _safe_parse_mex_expr(
        _normalize_expr("((!(x < y)) == 0) ? 10 : 20"), local
    )
    assert float(expr_not_eq0.subs({x: 1, y: 5})) == pytest.approx(10.0)
    assert float(expr_not_eq0.subs({x: 5, y: 1})) == pytest.approx(20.0)

    expr_not_and = _safe_parse_mex_expr(_normalize_expr("(!x && y) ? 10 : 20"), local)
    assert float(expr_not_and.subs({x: 0, y: 3})) == pytest.approx(10.0)
    assert float(expr_not_and.subs({x: 2, y: 3})) == pytest.approx(20.0)
    assert float(expr_not_and.subs({x: 0, y: 0})) == pytest.approx(20.0)


def test_boolean_equality_with_booleans_and_symbols():
    import sympy
    from bionetgen.modelapi.sympy_odes import (
        _math_local_dict,
        _normalize_expr,
        _safe_parse_mex_expr,
    )

    x, y, z, t = sympy.symbols("x y z t")
    local = {"x": x, "y": y, "z": z, **_math_local_dict(t)}

    expr_bool_eq = _safe_parse_mex_expr(
        _normalize_expr("(((x < y) && (y < z)) == ((x < y) || (y < z))) ? 10 : 20"),
        local,
    )
    assert float(expr_bool_eq.subs({x: 1, y: 2, z: 3})) == pytest.approx(10.0)
    assert float(expr_bool_eq.subs({x: 1, y: 5, z: 3})) == pytest.approx(20.0)

    expr_bool_ne = _safe_parse_mex_expr(
        _normalize_expr("(((x < y) && (y < z)) != ((x < y) || (y < z))) ? 10 : 20"),
        local,
    )
    assert float(expr_bool_ne.subs({x: 1, y: 2, z: 3})) == pytest.approx(20.0)
    assert float(expr_bool_ne.subs({x: 1, y: 5, z: 3})) == pytest.approx(10.0)

    expr_not_eq = _safe_parse_mex_expr(
        _normalize_expr("((!(x < y)) == (!(y < z))) ? 10 : 20"), local
    )
    assert float(expr_not_eq.subs({x: 5, y: 1, z: 0})) == pytest.approx(10.0)
    assert float(expr_not_eq.subs({x: 1, y: 5, z: 0})) == pytest.approx(20.0)

    expr_bool_sym = _safe_parse_mex_expr(
        _normalize_expr("(((x < y) && (y < z)) == z) ? 10 : 20"), local
    )
    assert float(expr_bool_sym.subs({x: 0, y: 0.5, z: 1})) == pytest.approx(10.0)
    assert float(expr_bool_sym.subs({x: 5, y: 1, z: 0})) == pytest.approx(10.0)
    assert float(expr_bool_sym.subs({x: 0, y: 0.5, z: 2})) == pytest.approx(20.0)


def test_unary_c_logical_not_precedence_and_arithmetic():
    import sympy
    from bionetgen.modelapi.sympy_odes import (
        _math_local_dict,
        _normalize_expr,
        _safe_parse_mex_expr,
    )

    x, y, z, t = sympy.symbols("x y z t")
    local = {"x": x, "y": y, "z": z, **_math_local_dict(t)}

    expr_rel = _safe_parse_mex_expr(_normalize_expr("(!x < y) ? 10 : 20"), local)
    assert float(expr_rel.subs({x: 0, y: 2})) == pytest.approx(10.0)
    assert float(expr_rel.subs({x: 0, y: 0.5})) == pytest.approx(20.0)
    assert float(expr_rel.subs({x: 2, y: 0.5})) == pytest.approx(10.0)

    expr_arith = _safe_parse_mex_expr(
        _normalize_expr("(!(x < y) + 1) ? 10 : 20"), local
    )
    assert float(expr_arith.subs({x: 1, y: 5})) == pytest.approx(10.0)

    expr_sum = _safe_parse_mex_expr(_normalize_expr("((!x) + (!y)) ? 10 : 20"), local)
    assert float(expr_sum.subs({x: 0, y: 1})) == pytest.approx(10.0)
    assert float(expr_sum.subs({x: 1, y: 1})) == pytest.approx(20.0)

    expr_outside = _safe_parse_mex_expr(_normalize_expr("1 + !(x < y)"), local)
    assert float(expr_outside.subs({x: 1, y: 5})) == pytest.approx(1.0)
    assert float(expr_outside.subs({x: 5, y: 1})) == pytest.approx(2.0)

    expr_double_not = _safe_parse_mex_expr(_normalize_expr("(!!x) ? 10 : 20"), local)
    assert float(expr_double_not.subs({x: 0})) == pytest.approx(20.0)
    assert float(expr_double_not.subs({x: 5})) == pytest.approx(10.0)


def _load_redteam_bngl(source: str):
    import bionetgen
    from bionetgen import _bionetgen_cpp as cpp

    return bionetgen.BioNetGenModel(cpp.parse_string(source))


def test_sympy_odes_state_dependent_sign_matches_native_ode():
    """RT-2026-12-22-01: export_sympy_odes must support state-dependent sign()."""
    sympy = pytest.importorskip("sympy")
    from bionetgen.modelapi.sympy_odes import export_sympy_odes

    bngl = """
begin model
begin parameters
  k0 0.1
end parameters
begin molecule types
  A()
  B()
end molecule types
begin seed species
  A() 50
  B() 0
end seed species
begin observables
  Molecules Atot A()
  Molecules Btot B()
end observables
begin functions
  f() = k0 * (2 + sign(Atot - 30))
end functions
begin reaction rules
  A() -> B() f()
end reaction rules
end model
"""
    model = _load_redteam_bngl(bngl)
    so = export_sympy_odes(model)
    assert len(so.odes) == 2

    for a_val, expected_sign in [(50.0, 1.0), (30.0, 0.0), (10.0, -1.0)]:
        subs = {
            so.t: sympy.Float(0.0),
            so.params[0]: sympy.Float(0.1),
            so.species[0]: sympy.Float(a_val),
            so.species[1]: sympy.Float(0.0),
        }
        dB_sym = float(so.odes[1].subs(subs).evalf())
        expected = 0.1 * (2.0 + expected_sign) * a_val
        assert dB_sym == pytest.approx(expected, rel=1e-12, abs=1e-12)

    res = model.simulate(method="ode", t_end=1e-5, n_steps=1, rtol=1e-10, atol=1e-12)
    dB_nat = res.observables["Btot"][-1] / 1e-5
    dB_sym_init = float(
        so.odes[1]
        .subs(
            {
                so.t: sympy.Float(0.0),
                so.params[0]: sympy.Float(0.1),
                so.species[0]: sympy.Float(50.0),
                so.species[1]: sympy.Float(0.0),
            }
        )
        .evalf()
    )
    assert dB_sym_init == pytest.approx(dB_nat, rel=1e-3)


def test_sympy_odes_legacy_isnan_ternary_in_mex(tmp_path):
    """RT-2026-12-22-01: extract_odes_from_mexfile handles legacy inline isnan() sign ternaries."""
    sympy = pytest.importorskip("sympy")
    from bionetgen.modelapi.sympy_odes import extract_odes_from_mexfile

    mex_c = """
#define N_SPECIES 2
#define N_PARAMETERS 1
#define N_EXPRESSIONS 1
#define N_OBSERVABLES 1
#define N_RATELAWS 1
static void calc_expressions(const double *parameters, double *expressions) {
    expressions[0] = parameters[0];
}
static void calc_observables(const double *species, double *observables) {
    observables[0] = species[0];
}
static void calc_ratelaws(double t, const double *species, const double *expressions,
                          const double *observables, double *ratelaws) {
    ratelaws[0] = (expressions[0] * (2.0 + (isnan(observables[0] - 30.0) ? (observables[0] - 30.0) : ((observables[0] - 30.0) > 0.0 ? 1.0 : ((observables[0] - 30.0) < 0.0 ? -1.0 : 0.0))))) * species[0];
}
static void calc_species_deriv(double t, const double *species, double *dydt,
                               const double *expressions) {
    dydt[0] = -ratelaws[0];
    dydt[1] = ratelaws[0];
}
"""
    mex_path = tmp_path / "legacy_sign_mex.c"
    mex_path.write_text(mex_c, encoding="utf-8")
    so = extract_odes_from_mexfile(str(mex_path))
    for a_val, expected_sign in [(50.0, 1.0), (30.0, 0.0), (10.0, -1.0)]:
        subs = {
            so.t: sympy.Float(0.0),
            so.params[0]: sympy.Float(0.1),
            so.species[0]: sympy.Float(a_val),
            so.species[1]: sympy.Float(0.0),
        }
        dB_sym = float(so.odes[1].subs(subs).evalf())
        assert dB_sym == pytest.approx(0.1 * (2.0 + expected_sign) * a_val, rel=1e-12)


@pytest.mark.parametrize("method", ["step", "linear"])
def test_sympy_odes_inline_time_tfun_matches_native_ode(method):
    """RT-2026-12-22-02: export_sympy_odes must lower MexWriter bng_tfun tables to exact Piecewise."""
    import math

    sympy = pytest.importorskip("sympy")
    from bionetgen.modelapi.sympy_odes import export_sympy_odes

    bngl = f"""
begin model
begin parameters
  k0 1.0
end parameters
begin molecule types
  A()
  B()
end molecule types
begin seed species
  A() 100
  B() 0
end seed species
begin observables
  Molecules Atot A()
  Molecules Btot B()
end observables
begin functions
  f() = k0 * tfun([0.5, 1.5, 2.5], [0.2, 1.4, 0.6], time, method=>"{method}")
end functions
begin reaction rules
  A() -> B() f()
end reaction rules
end model
"""
    model = _load_redteam_bngl(bngl)
    so = export_sympy_odes(model)
    assert len(so.odes) == 2

    expected_points = (
        [
            (0.0, 0.2),
            (0.5, 0.2),
            (1.0, 0.2),
            (1.5, 1.4),
            (2.0, 1.4),
            (2.5, 0.6),
            (4.0, 0.6),
        ]
        if method == "step"
        else [
            (0.0, 0.2),
            (0.5, 0.2),
            (1.0, 0.8),
            (1.5, 1.4),
            (2.0, 1.0),
            (2.5, 0.6),
            (4.0, 0.6),
        ]
    )
    for t_val, expected_rate in expected_points:
        subs = {
            so.t: sympy.Float(t_val),
            so.params[0]: sympy.Float(1.0),
            so.species[0]: sympy.Float(100.0),
            so.species[1]: sympy.Float(0.0),
        }
        dB_sym = float(so.odes[1].subs(subs).evalf())
        assert dB_sym == pytest.approx(100.0 * expected_rate, rel=1e-12, abs=1e-12)

    integral = 2.0 if method == "step" else 2.2
    expected_B3 = 100.0 * (1.0 - math.exp(-integral))
    res = model.simulate(method="ode", t_end=3.0, n_steps=30, rtol=1e-10, atol=1e-12)
    assert res.observables["Btot"][-1] == pytest.approx(expected_B3, rel=1e-5)


def test_sympy_odes_observable_indexed_linear_tfun():
    """RT-2026-12-22-02: observable-indexed tfun lowers to exact Piecewise in species symbols."""
    sympy = pytest.importorskip("sympy")
    from bionetgen.modelapi.sympy_odes import export_sympy_odes

    bngl = """
begin model
begin parameters
  k0 1.0
end parameters
begin molecule types
  A()
  B()
end molecule types
begin seed species
  A() 50
  B() 0
end seed species
begin observables
  Molecules Atot A()
  Molecules Btot B()
end observables
begin functions
  f() = k0 * tfun([20.0, 60.0], [0.1, 0.5], Atot, method=>"linear")
end functions
begin reaction rules
  A() -> B() f()
end reaction rules
end model
"""
    model = _load_redteam_bngl(bngl)
    so = export_sympy_odes(model)
    dB_sym = float(
        so.odes[1]
        .subs(
            {
                so.t: sympy.Float(0.0),
                so.params[0]: sympy.Float(1.0),
                so.species[0]: sympy.Float(50.0),
                so.species[1]: sympy.Float(0.0),
            }
        )
        .evalf()
    )
    assert dB_sym == pytest.approx(50.0 * 0.4, rel=1e-12)
    res = model.simulate(method="ode", t_end=1e-5, n_steps=1, rtol=1e-10, atol=1e-12)
    dB_nat = res.observables["Btot"][-1] / 1e-5
    assert dB_sym == pytest.approx(dB_nat, rel=1e-3)


def test_sympy_odes_reuses_bounded_cached_network():
    """RT-2026-12-22-03: export_sympy_odes must reuse model._network when already generated."""
    sympy = pytest.importorskip("sympy")
    from bionetgen.modelapi.sympy_odes import export_sympy_odes

    bngl = """
begin model
begin parameters
  k1 0.5
end parameters
begin molecule types
  A(s~0~1~2~3~4)
end molecule types
begin seed species
  A(s~0) 100
end seed species
begin observables
  Molecules A0 A(s~0)
  Molecules A1 A(s~1)
end observables
begin reaction rules
  A(s~0) -> A(s~1) k1
  A(s~1) -> A(s~2) k1
  A(s~2) -> A(s~3) k1
  A(s~3) -> A(s~4) k1
end reaction rules
end model
"""
    model = _load_redteam_bngl(bngl)
    net = model.generate_network(max_iter=1)
    assert net.num_species == 2

    so = export_sympy_odes(model)
    assert len(so.odes) == 2
    assert len(so.species) == 2

    res = model.simulate(method="ode", t_end=1e-5, n_steps=1, rtol=1e-10, atol=1e-12)
    dA1_nat = res.observables["A1"][-1] / 1e-5
    dA1_sym = float(
        so.odes[1]
        .subs(
            {
                so.t: sympy.Float(0.0),
                so.params[0]: sympy.Float(0.5),
                so.species[0]: sympy.Float(100.0),
                so.species[1]: sympy.Float(0.0),
            }
        )
        .evalf()
    )
    assert dA1_sym == pytest.approx(dA1_nat, rel=1e-3)
