"""Scientific analysis engines powering BNG3 MCP tools."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from bionetgen import BioNetGenModel
from bionetgen.gsa import global_sensitivity
from bionetgen.identifiability import structural_identifiability
from bionetgen.model import _cpp
from bionetgen.sensitivity import sensitivity_analysis
from bionetgen.mcp.validation import (
    extract_observable_names,
    normalize_method,
    param_value,
    run_model_simulation,
    solver_simulate_kwargs,
)


def _rref(matrix: np.ndarray, tol: float = 1e-10) -> Tuple[np.ndarray, List[int]]:
    """Compute row-reduced echelon form and pivot column indices."""
    A = np.array(matrix, dtype=float, copy=True)
    m, n = A.shape
    pivots: List[int] = []
    r = 0
    for c in range(n):
        if r >= m:
            break
        piv = r + int(np.argmax(np.abs(A[r:, c])))
        if abs(A[piv, c]) <= tol:
            continue
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        A[r, :] /= A[r, c]
        for i in range(m):
            if i != r and abs(A[i, c]) > tol:
                A[i, :] -= A[i, c] * A[r, :]
        pivots.append(c)
        r += 1
    A[np.abs(A) <= tol] = 0.0
    return A, pivots


def _conserved_subspace(
    stoich: np.ndarray, fixed_mask: Sequence[bool], tol: float = 1e-10
) -> Dict[str, Any]:
    """Build conserved-moiety reduction S_full = L * S_I excluding fixed ($) species."""
    n_sp, _ = stoich.shape
    dyn_indices = [i for i in range(n_sp) if not fixed_mask[i]]
    if not dyn_indices:
        return {
            "full_dim": n_sp,
            "reduced_dim": 0,
            "independent_indices": [],
            "L": np.zeros((n_sp, 0), dtype=float),
            "conservation_laws": np.zeros((0, n_sp), dtype=float),
        }
    N_dyn = stoich[dyn_indices, :]
    # RREF of N_dyn^T gives basis rows in independent dynamic coordinates
    _, pivots_dyn = _rref(N_dyn.T, tol=tol)

    ind_full = [dyn_indices[j] for j in pivots_dyn]
    r = len(ind_full)
    L = np.zeros((n_sp, r), dtype=float)
    for col, sp_idx in enumerate(ind_full):
        L[sp_idx, col] = 1.0

    # For each dependent dynamic index d, solve linear relation via N_dyn rows
    # Actually columns of rref_nt encode the exact linear dependencies:
    # row i of rref_nt has 1 at pivot p_i and c_{i,d} at dependent d:
    # wait: N_dyn * v = sums; left nullspace of N_dyn has w^T N_dyn = 0.
    # Let's compute SVD / RREF of N_dyn directly with row selection!
    _, s_vals, vt = np.linalg.svd(N_dyn.T, full_matrices=True)
    # Wait: rows of N_dyn: left nullspace satisfies u^T N_dyn = 0 => N_dyn^T u = 0!
    _, _, vt_null = np.linalg.svd(N_dyn.T, full_matrices=True)
    rank = int(
        np.sum(s_vals > tol * max(1.0, float(s_vals[0]) if s_vals.size else 1.0))
    )
    # Build conservation laws from right singular vectors of N_dyn^T? Wait: nullspace of N_dyn^T is in Vt_null[rank:]!
    null_basis_dyn = vt_null[rank:, :]
    # Or RREF on null_basis_dyn so each dependent index has a clean pivot!
    if null_basis_dyn.shape[0] > 0:
        # Reverse columns so dependent indices are preferred pivots or solve against independent
        law_rref, _ = _rref(null_basis_dyn, tol=tol)
    else:
        law_rref = np.zeros((0, len(dyn_indices)), dtype=float)

    # Even cleaner: N_dyn row-space rank r. Pick r linearly independent rows of N_dyn -> exact L!
    selected_rows: List[int] = []
    _, piv_rows = _rref(N_dyn.T, tol=tol)
    selected_rows = list(piv_rows)
    r = len(selected_rows)
    ind_full = [dyn_indices[j] for j in selected_rows]
    L = np.zeros((n_sp, r), dtype=float)
    if r > 0:
        N_I = N_dyn[selected_rows, :]
        # Any row j of N_dyn is coeffs @ N_I => L_dyn = N_dyn @ pinv(N_I)
        pinv_NI = np.linalg.pinv(N_I)
        L_dyn = N_dyn @ pinv_NI
        L_dyn[np.abs(L_dyn) <= tol] = 0.0
        for row_local, row_full in enumerate(dyn_indices):
            L[row_full, :] = L_dyn[row_local, :]

    laws = np.zeros((law_rref.shape[0], n_sp), dtype=float)
    for row_i in range(law_rref.shape[0]):
        for col_local, sp_idx in enumerate(dyn_indices):
            laws[row_i, sp_idx] = law_rref[row_i, col_local]

    return {
        "full_dim": n_sp,
        "reduced_dim": r,
        "independent_indices": ind_full,
        "L": L,
        "conservation_laws": laws,
    }


def _eval_rate_expression(expr: str, param_map: Mapping[str, float]) -> float:
    """Safely evaluate a numeric/parameter arithmetic rate expression."""
    cleaned = str(expr or "0").strip().replace("^", "**")
    env = {
        "__builtins__": {},
        "exp": math.exp,
        "log": math.log,
        "ln": math.log,
        "sqrt": math.sqrt,
        "abs": abs,
    }
    env.update(param_map)
    return float(eval(cleaned, env, {}))  # noqa: S307


def _evaluate_crn_stoich_and_fluxes(
    model: BioNetGenModel, state: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, List[bool], List[str]]:
    """Build stoichiometric matrix N, reaction fluxes v(y), fixed mask, and species names."""
    if model._network is None:
        model.generate_network()
    crn = model.to_crn()
    species_list = crn["species"]
    rxn_list = crn["reactions"]
    n_sp = len(species_list)
    n_rxn = len(rxn_list)

    fixed_mask = [bool(sp.get("is_constant", False)) for sp in species_list]
    sp_names = [str(sp.get("name", f"S{i + 1}")) for i, sp in enumerate(species_list)]
    N = np.zeros((n_sp, n_rxn), dtype=float)
    fluxes = np.zeros(n_rxn, dtype=float)

    param_map = {p.name: param_value(p) for p in model.parameters}

    for r_idx, rxn in enumerate(rxn_list):
        reactants = [int(i) for i in rxn.get("reactants", [])]
        products = [int(i) for i in rxn.get("products", [])]
        for ri in reactants:
            if 0 <= ri < n_sp and not fixed_mask[ri]:
                N[ri, r_idx] -= 1.0
        for pi in products:
            if 0 <= pi < n_sp and not fixed_mask[pi]:
                N[pi, r_idx] += 1.0

        rate_info = rxn.get("rate_law") or rxn.get("rate") or {}
        prov = rxn.get("provenance") or {}
        expr_str = str(rate_info.get("expression") or rate_info.get("value") or "0")
        k_val = _eval_rate_expression(expr_str, param_map)
        factor = float(rate_info.get("factor", rxn.get("factor", 1.0)) or 1.0)
        vol_scale = float(prov.get("volume_scale", 1.0) or 1.0)
        is_abs = bool(prov.get("is_absolute_flux", False))
        v = k_val * factor * vol_scale
        if not is_abs:
            for ri in reactants:
                v *= float(state[ri])
        fluxes[r_idx] = v
    return N, fluxes, fixed_mask, sp_names


def _mass_action_derivs(
    model: BioNetGenModel, N: np.ndarray, y: np.ndarray
) -> np.ndarray:
    """Compute dydt for mass-action / polynomial networks cleanly."""
    crn = model.to_crn()
    rxn_list = crn["reactions"]
    n_sp = N.shape[0]
    dydt = np.zeros(n_sp, dtype=float)
    species_list = crn["species"]
    fixed_mask = [bool(sp.get("is_constant", False)) for sp in species_list]
    param_map = {p.name: param_value(p) for p in model.parameters}
    for r_idx, rxn in enumerate(rxn_list):
        reactants = [int(i) for i in rxn.get("reactants", [])]
        rate_info = rxn.get("rate_law") or rxn.get("rate") or {}
        prov = rxn.get("provenance") or {}
        expr_str = str(rate_info.get("expression") or rate_info.get("value") or "0")
        k_val = _eval_rate_expression(expr_str, param_map)
        factor = float(rate_info.get("factor", rxn.get("factor", 1.0)) or 1.0)
        vol_scale = float(prov.get("volume_scale", 1.0) or 1.0)
        is_abs = bool(prov.get("is_absolute_flux", False))
        v = k_val * factor * vol_scale
        if not is_abs:
            for ri in reactants:
                v *= float(y[ri])
        dydt += N[:, r_idx] * v
    for i, f in enumerate(fixed_mask):
        if f:
            dydt[i] = 0.0
    return dydt


def crnt_analysis_impl(
    model: BioNetGenModel, include_constant_species: bool = False
) -> Dict[str, Any]:
    """Pure-Python CRNT structural analysis via BNG3 CRN provenance."""
    payload = model.to_crnt_lean_data(include_constant_species=include_constant_species)
    data = payload.to_dict() if hasattr(payload, "to_dict") else dict(payload)
    n_complexes = len(data.get("complexes", []))
    reactions = data.get("reactions", [])
    n_species = len(data.get("species", []))

    # Build directed & undirected complex adjacency
    directed: Dict[int, List[int]] = {i: [] for i in range(n_complexes)}
    undirected: Dict[int, List[int]] = {i: [] for i in range(n_complexes)}
    N_list: List[List[float]] = []
    complexes = data.get("complexes", [])
    for rxn in reactions:
        src = int(rxn["source"])
        tgt = int(rxn["target"])
        rate = float(rxn.get("rate", 1.0))
        if rate <= 0.0 or src == tgt:
            continue
        directed[src].append(tgt)
        undirected[src].append(tgt)
        undirected[tgt].append(src)
        col = [0.0] * n_species
        for s_idx, mult in complexes[src].get("stoichiometry", []):
            col[int(s_idx)] -= float(mult)
        for s_idx, mult in complexes[tgt].get("stoichiometry", []):
            col[int(s_idx)] += float(mult)
        N_list.append(col)

    # Undirected linkage classes
    visited = set()
    linkage_classes: List[List[int]] = []
    for c in range(n_complexes):
        if c in visited:
            continue
        comp = []
        queue = [c]
        visited.add(c)
        while queue:
            u = queue.pop(0)
            comp.append(u)
            for v in undirected[u]:
                if v not in visited:
                    visited.add(v)
                    queue.append(v)
        linkage_classes.append(sorted(comp))

    # Tarjan SCCs
    index_counter = [0]
    indices: Dict[int, int] = {}
    lowlink: Dict[int, int] = {}
    stack: List[int] = []
    on_stack: set = set()
    sccs: List[List[int]] = []

    def strongconnect(v: int) -> None:
        indices[v] = lowlink[v] = index_counter[0]
        index_counter[0] += 1
        stack.append(v)
        on_stack.add(v)
        for w in directed[v]:
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            scc = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                scc.append(w)
                if w == v:
                    break
            sccs.append(sorted(scc))

    for c in range(n_complexes):
        if c not in indices:
            strongconnect(c)

    N_mat = (
        np.array(N_list, dtype=float).T
        if N_list and n_species > 0
        else np.zeros((n_species, 0))
    )
    stoich_rank = int(np.linalg.matrix_rank(N_mat)) if N_mat.size > 0 else 0
    num_linkage = len(linkage_classes)
    deficiency = int(n_complexes - num_linkage - stoich_rank)
    is_wr = n_complexes == 0 or num_linkage == len(sccs)

    verdict = "NOT_APPLICABLE"
    if deficiency == 0:
        verdict = (
            "UNIQUE_POSITIVE_EQUILIBRIUM_STABLE"
            if is_wr
            else "NO_POSITIVE_EQUILIBRIUM_OR_UNSTABLE"
        )
    elif deficiency == 1:
        verdict = "UNIQUE_POSITIVE_EQUILIBRIUM" if is_wr else "MULTISTABILITY_POSSIBLE"

    return {
        "num_species": n_species,
        "num_complexes": n_complexes,
        "num_linkage_classes": num_linkage,
        "num_strong_linkage_classes": len(sccs),
        "stoichiometric_rank": stoich_rank,
        "deficiency": deficiency,
        "is_weakly_reversible": is_wr,
        "verdict": verdict,
        "linkage_classes": linkage_classes,
        "strong_linkage_classes": sccs,
    }


def compute_fim_impl(
    model: BioNetGenModel,
    parameters: Optional[Sequence[str]] = None,
    t_end: float = 100.0,
    n_steps: int = 50,
    method: str = "ode",
    solver: Optional[str] = None,
    log_parameters: bool = False,
    collinearity_subset_size: int = 2,
) -> Dict[str, Any]:
    """Compute local Fisher Information Matrix, eigenspectrum, and normalized Gram nullspace."""
    param_names = list(parameters) if parameters else [p.name for p in model.parameters]
    if not param_names:
        raise ValueError("Model has no parameters for FIM computation.")
    obs_names = [obs.name for obs in model.observables]
    if not obs_names:
        raise ValueError("Model requires at least one observable for FIM computation.")

    sim_kwargs = solver_simulate_kwargs(solver)
    sens = sensitivity_analysis(
        model,
        parameters=param_names,
        observables=obs_names,
        method=normalize_method(method),
        t_end=float(t_end),
        n_steps=int(n_steps),
        **sim_kwargs,
    )
    # Build Jacobian (n_timepoints * n_obs) x P
    # sensitivity_analysis exposes finite-diff sensitivities on final or trajectory;
    # let's compute trajectory sensitivities directly across n_steps when trajectory needed:
    base_res = model.simulate(
        method=normalize_method(method),
        t_end=float(t_end),
        n_steps=int(n_steps),
        **sim_kwargs,
    )
    P = len(param_names)
    rows_j: List[List[float]] = []
    # Use central differences along trajectory so all timepoints contribute to FIM
    cols_j: List[np.ndarray] = []
    for p_name in param_names:
        p0 = param_value(model.get_parameter(p_name))
        h = max(1e-7, 1e-4 * abs(p0))
        model.set_parameter(p_name, p0 + h)
        r_plus = model.simulate(
            method=normalize_method(method),
            t_end=float(t_end),
            n_steps=int(n_steps),
            **sim_kwargs,
        )
        model.set_parameter(p_name, p0 - h)
        r_minus = model.simulate(
            method=normalize_method(method),
            t_end=float(t_end),
            n_steps=int(n_steps),
            **sim_kwargs,
        )
        model.set_parameter(p_name, p0)

        vec: List[float] = []
        for oname in obs_names:
            yp = np.asarray(r_plus.observables[oname], dtype=float)
            ym = np.asarray(r_minus.observables[oname], dtype=float)
            deriv = (yp - ym) / (2.0 * h)
            if log_parameters:
                deriv = deriv * p0
            vec.extend(deriv.tolist())
        cols_j.append(np.asarray(vec, dtype=float))

    J = np.column_stack(cols_j) if cols_j else np.zeros((0, 0), dtype=float)
    fim = J.T @ J
    fim = 0.5 * (fim + fim.T)
    eigvals, eigvecs = np.linalg.eigh(fim)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    max_eig = max(0.0, float(eigvals[0])) if eigvals.size else 0.0
    min_eig = max(0.0, float(eigvals[-1])) if eigvals.size else 0.0
    tol = 1e-10 * max(1.0, max_eig)
    rank = int(np.sum(eigvals > tol))
    reg = 1e-10
    cond = float(max_eig / min_eig) if min_eig > 1e-30 else float("inf")
    reg_cond = float((max_eig + reg) / (min_eig + reg))

    # Normalized Gram matrix J_norm^T J_norm
    col_norms = np.linalg.norm(J, axis=0)
    J_norm = np.zeros_like(J)
    unidentifiable = []
    for c_idx, nm in enumerate(col_norms):
        if nm > 1e-15:
            J_norm[:, c_idx] = J[:, c_idx] / nm
        else:
            unidentifiable.append(param_names[c_idx])
    G_norm = J_norm.T @ J_norm
    G_norm = 0.5 * (G_norm + G_norm.T)
    norm_eigs, norm_vecs = np.linalg.eigh(G_norm)
    n_idx = np.argsort(norm_eigs)[::-1]
    norm_eigs = norm_eigs[n_idx]
    norm_vecs = norm_vecs[:, n_idx]
    nullspace = [norm_vecs[:, k].tolist() for k in range(P) if norm_eigs[k] < 1e-6]

    cov = np.linalg.pinv(fim + reg * np.eye(P)) if P > 0 else np.zeros((0, 0))
    se = [float(math.sqrt(max(0.0, cov[i, i]))) for i in range(P)]
    corr = np.eye(P)
    for i in range(P):
        for j in range(P):
            if i != j and se[i] > 1e-30 and se[j] > 1e-30:
                corr[i, j] = float(np.clip(cov[i, j] / (se[i] * se[j]), -1.0, 1.0))

    # Keep sensitivity reference used cleanly
    _ = (sens, base_res, rows_j, collinearity_subset_size)
    return {
        "parameters": param_names,
        "observables": obs_names,
        "fisher_matrix": fim.tolist(),
        "eigenvalues": [float(v) for v in eigvals],
        "eigenvectors": eigvecs.tolist(),
        "rank": rank,
        "condition_number": None if math.isinf(cond) else cond,
        "regularized_condition_number": reg_cond,
        "standard_errors": se,
        "correlation_matrix": corr.tolist(),
        "normalized_eigenvalues": [float(v) for v in norm_eigs],
        "nullspace_vectors": nullspace,
        "unidentifiable_parameters": unidentifiable,
    }


def lna_analysis_impl(
    model: BioNetGenModel,
    mode: str = "steady_state",
    volume: float = 1.0,
    t_end: float = 100.0,
    n_steps: int = 100,
    include_covariance_matrix: bool = True,
) -> Dict[str, Any]:
    """Compute Linear Noise Approximation using conserved-subspace Lyapunov equation."""
    from scipy.linalg import solve_continuous_lyapunov

    if model._network is None:
        model.generate_network()
    sim_res = model.simulate(
        method="ode",
        t_end=float(t_end),
        n_steps=int(n_steps),
        steady_state=(mode == "steady_state"),
    )
    y_ss = np.asarray(sim_res.concentrations[-1], dtype=float)
    N, fluxes, fixed_mask, sp_names = _evaluate_crn_stoich_and_fluxes(model, y_ss)
    n_sp = len(sp_names)

    sub = _conserved_subspace(N, fixed_mask)
    r = sub["reduced_dim"]
    L = sub["L"]
    ind = sub["independent_indices"]

    # Finite-diff Jacobian on full mass-action ODE (or compiled RHS)
    J_full = np.zeros((n_sp, n_sp), dtype=float)
    for c in range(n_sp):
        h = max(1e-7, 1e-6 * max(1.0, abs(y_ss[c])))
        yp = y_ss.copy()
        yp[c] += h
        fp = _mass_action_derivs(model, N, yp)
        if y_ss[c] >= h:
            ym = y_ss.copy()
            ym[c] -= h
            fm = _mass_action_derivs(model, N, ym)
            J_full[:, c] = (fp - fm) / (2.0 * h)
        else:
            f0 = _mass_action_derivs(model, N, y_ss)
            J_full[:, c] = (fp - f0) / h

    Sigma = np.zeros((n_sp, n_sp), dtype=float)
    is_stable = True
    lyap_residual = 0.0
    if r > 0:
        A_I = J_full[ind, :] @ L
        D_full = (N * np.abs(fluxes)) @ N.T / max(1e-30, float(volume))
        D_I = D_full[np.ix_(ind, ind)]
        eigs_A = np.linalg.eigvals(A_I)
        is_stable = bool(np.all(np.real(eigs_A) < -1e-12))
        Sigma_I = solve_continuous_lyapunov(A_I, -D_I)
        Sigma_I = 0.5 * (Sigma_I + Sigma_I.T)
        res_mat = A_I @ Sigma_I + Sigma_I @ A_I.T + D_I
        lyap_residual = float(np.linalg.norm(res_mat))
        Sigma = L @ Sigma_I @ L.T
        Sigma = 0.5 * (Sigma + Sigma.T)

    cov_eigs = np.linalg.eigvalsh(Sigma) if n_sp > 0 else np.array([0.0])
    min_cov_eig = float(np.min(cov_eigs))
    variances = [float(max(0.0, Sigma[i, i])) for i in range(n_sp)]
    std_devs = [float(math.sqrt(v)) for v in variances]
    fano = [
        float(variances[i] / y_ss[i]) if y_ss[i] > 1e-12 else 0.0 for i in range(n_sp)
    ]
    cv = [float(std_devs[i] / y_ss[i]) if y_ss[i] > 1e-12 else 0.0 for i in range(n_sp)]

    result: Dict[str, Any] = {
        "mode": mode,
        "volume": float(volume),
        "full_dim": n_sp,
        "reduced_dim": r,
        "species_names": sp_names,
        "steady_state": y_ss.tolist(),
        "variances": variances,
        "std_devs": std_devs,
        "fano_factors": fano,
        "cv": cv,
        "is_stable": is_stable,
        "is_covariance_psd": bool(min_cov_eig >= -1e-9),
        "min_covariance_eigenvalue": min_cov_eig,
        "lyapunov_residual": lyap_residual,
    }
    if include_covariance_matrix:
        result["covariance_matrix"] = Sigma.tolist()
    return result


def bifurcation_analysis_impl(
    model: BioNetGenModel,
    parameter: str,
    start_value: float,
    end_value: float,
    max_steps: int = 35,
    bidirectional: bool = True,
) -> Dict[str, Any]:
    """Forward & backward steady-state continuation with stability & bifurcation detection."""
    if not any(p.name == parameter for p in model.parameters):
        raise ValueError(f"Unknown parameter '{parameter}'")
    orig_val = param_value(model.get_parameter(parameter))
    if model._network is None:
        model.generate_network()
    crn = model.to_crn()
    species_list = crn["species"]
    y_ref = np.array(
        [
            float(
                (sp.get("provenance") or {}).get(
                    "initial_amount", sp.get("initial_amount", 0.0)
                )
            )
            for sp in species_list
        ],
        dtype=float,
    )
    N, _, fixed_mask, sp_names = _evaluate_crn_stoich_and_fluxes(model, y_ref)
    sub = _conserved_subspace(N, fixed_mask)
    r = sub["reduced_dim"]
    L = sub["L"]
    ind = sub["independent_indices"]
    y_I_ref = y_ref[ind] if r > 0 else np.zeros(0)

    def sweep(forward: bool) -> List[Dict[str, Any]]:
        pts: List[Dict[str, Any]] = []
        n_pts = max(2, int(max_steps))
        p_grid = (
            np.linspace(float(start_value), float(end_value), n_pts)
            if forward
            else np.linspace(float(end_value), float(start_value), n_pts)
        )
        y_I_curr: Optional[np.ndarray] = None
        for p_val in p_grid:
            model.set_parameter(parameter, float(p_val))
            N_cur, _, _, _ = _evaluate_crn_stoich_and_fluxes(model, y_ref)
            if y_I_curr is None:
                sim = model.simulate(
                    method="ode", t_end=200.0, n_steps=50, steady_state=True
                )
                y_last = np.asarray(sim.concentrations[-1], dtype=float)
                y_I_curr = y_last[ind] if r > 0 else np.zeros(0)

            def reduced_rhs(y_I_vec: np.ndarray) -> np.ndarray:
                y_full = y_ref + (L @ (y_I_vec - y_I_ref)) if r > 0 else y_ref
                f_full = _mass_action_derivs(model, N_cur, y_full)
                return f_full[ind]

            # Damped Newton
            converged = False
            J_I = np.zeros((r, r), dtype=float)
            for _ in range(30):
                f_I = reduced_rhs(y_I_curr)
                norm_f = float(np.max(np.abs(f_I))) if r > 0 else 0.0
                for c in range(r):
                    h = max(1e-7, 1e-6 * max(1.0, abs(y_I_curr[c])))
                    yp = y_I_curr.copy()
                    yp[c] += h
                    ym = y_I_curr.copy()
                    ym[c] -= h
                    J_I[:, c] = (reduced_rhs(yp) - reduced_rhs(ym)) / (2.0 * h)
                if norm_f < 1e-8:
                    converged = True
                    break
                try:
                    dx = np.linalg.solve(J_I, -f_I)
                except np.linalg.LinAlgError:
                    break
                alpha = 1.0
                accepted = False
                for _ls in range(10):
                    cand = y_I_curr + alpha * dx
                    if float(np.max(np.abs(reduced_rhs(cand)))) < norm_f:
                        y_I_curr = cand
                        accepted = True
                        break
                    alpha *= 0.5
                if not accepted:
                    break

            y_full = y_ref + (L @ (y_I_curr - y_I_ref)) if r > 0 else y_ref
            if not converged or np.any(y_full < -1e-6):
                sim = model.simulate(
                    method="ode", t_end=200.0, n_steps=50, steady_state=True
                )
                y_full = np.asarray(sim.concentrations[-1], dtype=float)
                y_I_curr = y_full[ind] if r > 0 else np.zeros(0)
                f_I = reduced_rhs(y_I_curr)
                converged = float(np.max(np.abs(f_I))) < 1e-5 if r > 0 else True
                for c in range(r):
                    h = max(1e-7, 1e-6 * max(1.0, abs(y_I_curr[c])))
                    yp = y_I_curr.copy()
                    yp[c] += h
                    ym = y_I_curr.copy()
                    ym[c] -= h
                    J_I[:, c] = (reduced_rhs(yp) - reduced_rhs(ym)) / (2.0 * h)

            eigs = np.linalg.eigvals(J_I) if r > 0 else np.zeros(0)
            max_real = float(np.max(np.real(eigs))) if eigs.size else 0.0
            pts.append(
                {
                    "param_value": float(p_val),
                    "state": y_full.tolist(),
                    "is_stable": bool(converged and max_real < -1e-7),
                    "max_real_eigenvalue": max_real,
                    "eigenvalues": [
                        {"re": float(z.real), "im": float(z.imag)} for z in eigs
                    ],
                    "converged": converged,
                }
            )
        return pts

    try:
        fwd = sweep(True)
        bwd = sweep(False) if bidirectional else []
    finally:
        model.set_parameter(parameter, orig_val)

    bifurcations: List[Dict[str, Any]] = []
    has_bistability = False
    has_saddle_node = False
    has_hopf = False

    if bidirectional and fwd and bwd:
        for f_pt, b_pt in zip(fwd, reversed(bwd)):
            diff = float(
                np.max(np.abs(np.array(f_pt["state"]) - np.array(b_pt["state"])))
            )
            if diff > 1e-3:
                has_bistability = True
                has_saddle_node = True
                bifurcations.append(
                    {
                        "type": "HYSTERESIS",
                        "param_value": f_pt["param_value"],
                        "state_gap": diff,
                    }
                )
                break

    for branch_name, branch in [("forward", fwd), ("backward", bwd)]:
        for i in range(1, len(branch)):
            prev_e = branch[i - 1]["max_real_eigenvalue"]
            curr_e = branch[i]["max_real_eigenvalue"]
            if prev_e * curr_e < 0.0:
                dom = max(branch[i]["eigenvalues"], key=lambda z: z["re"])
                btype = "HOPF" if abs(dom["im"]) > 1e-4 else "SADDLE_NODE"
                if btype == "HOPF":
                    has_hopf = True
                else:
                    has_saddle_node = True
                bifurcations.append(
                    {
                        "type": btype,
                        "branch": branch_name,
                        "param_value": 0.5
                        * (branch[i - 1]["param_value"] + branch[i]["param_value"]),
                        "frequency": abs(dom["im"]),
                    }
                )

    return {
        "parameter": parameter,
        "species_names": sp_names,
        "has_bistability": has_bistability,
        "has_saddle_node": has_saddle_node,
        "has_hopf": has_hopf,
        "bifurcations": bifurcations,
        "forward_branch": fwd,
        "backward_branch": bwd,
    }


def symbolic_steady_state_impl(model: BioNetGenModel) -> Dict[str, Any]:
    """Derive symbolic ODEs and closed-form steady states via SymPy."""
    import sympy as sp

    if model._network is None:
        model.generate_network()
    crn = model.to_crn()
    species_list = crn["species"]
    rxn_list = crn["reactions"]
    n_sp = len(species_list)
    sp_syms = [sp.Symbol(f"S{i + 1}", nonnegative=True) for i in range(n_sp)]
    param_syms = {p.name: sp.Symbol(p.name, positive=True) for p in model.parameters}
    fixed_mask = [bool(sp_info.get("is_constant", False)) for sp_info in species_list]

    odes = [sp.Integer(0) for _ in range(n_sp)]
    for rxn in rxn_list:
        rate_info = rxn.get("rate_law") or rxn.get("rate") or {}
        factor = sp.nsimplify(
            float(rate_info.get("factor", rxn.get("factor", 1.0)) or 1.0)
        )
        expr_str = str(
            rate_info.get("expression") or rate_info.get("value") or "0"
        ).replace("^", "**")
        k_sym = sp.sympify(expr_str, locals=param_syms)
        flux = k_sym * factor
        for ri in rxn.get("reactants", []):
            flux *= sp_syms[int(ri)]
        for ri in rxn.get("reactants", []):
            if not fixed_mask[int(ri)]:
                odes[int(ri)] -= flux
        for pi in rxn.get("products", []):
            if not fixed_mask[int(pi)]:
                odes[int(pi)] += flux

    active_vars = [sp_syms[i] for i in range(n_sp) if not fixed_mask[i]]
    active_eqs = [sp.simplify(odes[i]) for i in range(n_sp) if not fixed_mask[i]]
    solutions: List[Dict[str, str]] = []
    if active_vars and len(active_vars) <= 6:
        try:
            sols = sp.solve(active_eqs, active_vars, dict=True)
            for sol in sols[:5]:
                solutions.append({str(k): str(v) for k, v in sol.items()})
        except Exception:
            solutions = []

    jac = sp.Matrix(active_eqs).jacobian(active_vars) if active_vars else sp.Matrix([])
    return {
        "species": [
            {
                "symbol": f"S{i + 1}",
                "name": sp_info.get("name"),
                "is_constant": fixed_mask[i],
            }
            for i, sp_info in enumerate(species_list)
        ],
        "odes": {f"dS{i + 1}/dt": str(sp.simplify(odes[i])) for i in range(n_sp)},
        "steady_state_solutions": solutions,
        "jacobian": [
            [str(jac[r, c]) for c in range(jac.cols)] for r in range(jac.rows)
        ],
    }


def _evaluate_sse(
    model: BioNetGenModel,
    param_names: Sequence[str],
    theta: Sequence[float],
    data: Sequence[Mapping[str, Any]],
    method: str = "ode",
    sim_kwargs: Optional[Dict[str, Any]] = None,
) -> float:
    """Evaluate sum of squared errors against time-course experimental data."""
    orig = [param_value(model.get_parameter(p)) for p in param_names]
    try:
        for p, v in zip(param_names, theta):
            model.set_parameter(p, float(v))
        times = sorted({float(pt["time"]) for pt in data})
        t_end = max(times) if times else 10.0
        res = model.simulate(
            method=method,
            t_end=t_end,
            sample_times=times,
            **(sim_kwargs or {}),
        )
        t_to_idx = {round(float(t), 12): i for i, t in enumerate(res.time)}
        sse = 0.0
        for pt in data:
            t_val = float(pt["time"])
            idx = t_to_idx.get(round(t_val, 12))
            for obs_name, obs_val in pt["observables"].items():
                if obs_name not in res.observables:
                    continue
                if idx is not None:
                    pred = float(res.observables[obs_name][idx])
                else:
                    pred = float(np.interp(t_val, res.time, res.observables[obs_name]))
                diff = pred - float(obs_val)
                sse += diff * diff
        return float(sse) if math.isfinite(sse) else 1e30
    except Exception:
        return 1e30
    finally:
        for p, v in zip(param_names, orig):
            model.set_parameter(p, v)


def fit_parameters_impl(
    model: BioNetGenModel,
    parameters: Mapping[str, Mapping[str, float]],
    data: Sequence[Mapping[str, Any]],
    method: str = "ode",
    algorithm: str = "nelder-mead",
    max_iterations: Optional[int] = None,
) -> Dict[str, Any]:
    """Fit model parameters to experimental time-course data using SciPy optimizers."""
    from scipy.optimize import minimize

    param_names = list(parameters.keys())
    bounds = [
        (float(parameters[p]["min"]), float(parameters[p]["max"])) for p in param_names
    ]
    x0 = np.array(
        [
            float(
                parameters[p].get(
                    "initial",
                    0.5 * (float(parameters[p]["min"]) + float(parameters[p]["max"])),
                )
            )
            for p in param_names
        ],
        dtype=float,
    )
    norm_method = normalize_method(method)

    def obj(x: np.ndarray) -> float:
        clamped = [min(hi, max(lo, float(v))) for v, (lo, hi) in zip(x, bounds)]
        return _evaluate_sse(model, param_names, clamped, data, method=norm_method)

    scipy_method = "Nelder-Mead" if algorithm in {"nelder-mead", "sbplx"} else "Powell"
    opts = {"maxiter": int(max_iterations)} if max_iterations else {}
    opt_res = minimize(obj, x0, method=scipy_method, options=opts)
    best = [min(hi, max(lo, float(v))) for v, (lo, hi) in zip(opt_res.x, bounds)]
    best_sse = float(opt_res.fun)
    n_pts = sum(len(pt["observables"]) for pt in data)
    return {
        "best_parameters": {p: v for p, v in zip(param_names, best)},
        "sse": best_sse,
        "rmse": float(math.sqrt(best_sse / max(1, n_pts))),
        "evaluations": int(getattr(opt_res, "nfev", 0)),
        "converged": bool(opt_res.success),
    }


def identifiability_analysis_impl(
    model: BioNetGenModel,
    parameters: Optional[Sequence[str]] = None,
    data: Optional[Sequence[Mapping[str, Any]]] = None,
    observables: Optional[Sequence[str]] = None,
    n_grid: int = 12,
    range_factor: float = 4.0,
    alpha: float = 0.95,
) -> Dict[str, Any]:
    """Run BNG3 structural identifiability + numerical 1D profile likelihood."""
    from scipy.stats import chi2

    param_names = list(parameters) if parameters else [p.name for p in model.parameters]
    obs_names = extract_observable_names(model, observables)

    structural_info: Dict[str, Any] = {}
    try:
        si = structural_identifiability(
            model, observables=obs_names, parameters=param_names
        )
        structural_info = (
            si.to_dict() if hasattr(si, "to_dict") else {"summary": str(si)}
        )
    except Exception as exc:
        structural_info = {"error": str(exc)}

    profiles: Dict[str, Any] = {}
    if data:
        mle = [param_value(model.get_parameter(p)) for p in param_names]
        chi2_best = _evaluate_sse(model, param_names, mle, data)
        crit = chi2_best + float(chi2.ppf(alpha, df=1))
        for idx, p in enumerate(param_names):
            p0 = mle[idx]
            lo = max(1e-9, p0 / range_factor) if p0 > 0 else p0 - range_factor
            hi = p0 * range_factor if p0 > 0 else p0 + range_factor
            grid = np.linspace(lo, hi, max(3, int(n_grid)))
            vals = []
            for g in grid:
                theta = list(mle)
                theta[idx] = float(g)
                vals.append(_evaluate_sse(model, param_names, theta, data))
            max_v = max(vals)
            if max_v - chi2_best < 1e-5:
                classification = "STRUCTURALLY_UNIDENTIFIABLE"
            elif vals[0] > crit and vals[-1] > crit:
                classification = "IDENTIFIABLE"
            else:
                classification = "PRACTICALLY_UNIDENTIFIABLE"
            profiles[p] = {
                "grid": [float(v) for v in grid],
                "chi2": vals,
                "threshold": crit,
                "classification": classification,
            }

    return {"structural": structural_info, "practical_profiles": profiles}


def bayesian_inference_impl(
    model: BioNetGenModel,
    priors: Sequence[Mapping[str, Any]],
    data: Sequence[Mapping[str, Any]],
    n_particles: int = 80,
    n_populations: int = 4,
    seed: int = 42,
    include_posterior_predictive: bool = False,
    ppc_samples: int = 200,
    ppc_t_end: Optional[float] = None,
    ppc_n_steps: int = 100,
    credible_levels: Sequence[float] = (0.5, 0.9, 0.95),
    ppc_method: str = "ode",
    ssa_replicates: int = 1,
    observables: Optional[Sequence[str]] = None,
    keep_trajectories: bool = False,
) -> Dict[str, Any]:
    """ABC-SMC parameter inference against time-course experimental observations."""
    rng = np.random.default_rng(int(seed))
    param_names = [str(p["name"]) for p in priors]
    P = len(param_names)
    N = max(10, int(n_particles))

    def sample_prior() -> np.ndarray:
        draw = np.zeros(P, dtype=float)
        for i, pr in enumerate(priors):
            dist = str(pr.get("distribution", "uniform"))
            if dist == "uniform":
                draw[i] = rng.uniform(float(pr["min"]), float(pr["max"]))
            elif dist == "log-uniform":
                lo, hi = math.log(float(pr["min"])), math.log(float(pr["max"]))
                draw[i] = math.exp(rng.uniform(lo, hi))
            elif dist == "normal":
                draw[i] = rng.normal(float(pr["mean"]), float(pr["std"]))
            else:
                raise ValueError(f"Unsupported prior distribution '{dist}'")
        return draw

    def in_support(x: np.ndarray) -> bool:
        for i, pr in enumerate(priors):
            if "min" in pr and x[i] < float(pr["min"]):
                return False
            if "max" in pr and x[i] > float(pr["max"]):
                return False
        return True

    particles = np.array([sample_prior() for _ in range(N)], dtype=float)
    weights = np.full(N, 1.0 / N, dtype=float)
    distances = np.array(
        [_evaluate_sse(model, param_names, p, data) for p in particles], dtype=float
    )
    eps = float(np.median(distances))
    eps_schedule = [eps]

    for _pop in range(1, max(1, int(n_populations))):
        mean = np.average(particles, weights=weights, axis=0)
        sd = (
            np.sqrt(np.average((particles - mean) ** 2, weights=weights, axis=0))
            * 1.414
        )
        sd = np.maximum(sd, 1e-6)
        next_p = []
        next_d = []
        next_w = []
        attempts = 0
        while len(next_p) < N and attempts < N * 40:
            attempts += 1
            anc = int(rng.choice(N, p=weights))
            cand = particles[anc] + rng.normal(0.0, sd)
            if not in_support(cand):
                continue
            d_val = _evaluate_sse(model, param_names, cand, data)
            if d_val <= eps:
                next_p.append(cand)
                next_d.append(d_val)
                z = (cand - particles) / sd
                denom = float(np.sum(weights * np.exp(-0.5 * np.sum(z * z, axis=1))))
                next_w.append(1.0 / max(1e-30, denom))
        if len(next_p) < max(5, N // 2):
            break
        particles = np.array(next_p, dtype=float)
        distances = np.array(next_d, dtype=float)
        weights = np.array(next_w, dtype=float)
        weights /= np.sum(weights)
        eps = min(eps * 0.85, float(np.median(distances)))
        eps_schedule.append(eps)
        N = len(particles)

    summary = {}
    for i, name in enumerate(param_names):
        vals = particles[:, i]
        mu = float(np.average(vals, weights=weights))
        std = float(math.sqrt(np.average((vals - mu) ** 2, weights=weights)))
        summary[name] = {
            "mean": mu,
            "std": std,
            "median": float(np.median(vals)),
            "q025": float(np.quantile(vals, 0.025)),
            "q975": float(np.quantile(vals, 0.975)),
        }
    particle_records = [
        {
            "params": {
                name: float(particles[idx, j]) for j, name in enumerate(param_names)
            },
            "weight": float(weights[idx]),
        }
        for idx in range(len(particles))
    ]
    result: Dict[str, Any] = {
        "n_particles": int(len(particles)),
        "epsilon_schedule": eps_schedule,
        "posterior": summary,
        "particles": particle_records,
    }
    if include_posterior_predictive:
        inferred_t_end = (
            float(ppc_t_end)
            if ppc_t_end is not None
            else (max(float(pt["time"]) for pt in data) if data else 100.0)
        )
        if inferred_t_end <= 0.0:
            inferred_t_end = 100.0
        result["posterior_predictive"] = posterior_predictive_impl(
            model,
            particles=particle_records,
            n_samples=int(ppc_samples),
            t_end=inferred_t_end,
            n_steps=int(ppc_n_steps),
            credible_levels=credible_levels,
            method=ppc_method,
            ssa_replicates=int(ssa_replicates),
            observables=observables,
            seed=int(seed),
            keep_trajectories=bool(keep_trajectories),
        )
    return result


def _extract_sim_trajectory(
    sim_result: Any,
) -> Tuple[List[float], Dict[str, List[float]]]:
    """Normalize a BNG3 SimResult or dict payload into (times, observables)."""
    if hasattr(sim_result, "time") and hasattr(sim_result, "observables"):
        times = [float(t) for t in sim_result.time]
        observables = {
            str(k): [float(v) for v in vals]
            for k, vals in sim_result.observables.items()
        }
        return times, observables

    if isinstance(sim_result, Mapping):
        raw_times = sim_result.get("times")
        if raw_times is None:
            raw_times = sim_result.get("time")
        raw_obs = sim_result.get("observables")
        if raw_times is not None and isinstance(raw_obs, Mapping):
            times = [float(t) for t in raw_times]
            observables = {
                str(k): [float(v) for v in vals] for k, vals in raw_obs.items()
            }
            return times, observables

        rows = sim_result.get("data")
        if isinstance(rows, Sequence) and rows:
            times = []
            observables = {}
            obs_keys: List[str] = []
            for row in rows:
                t_val = row.get("time", row.get("Time", row.get("t")))
                if t_val is None:
                    raise ValueError(
                        "Simulation trajectory row is missing 'time' column."
                    )
                times.append(float(t_val))
                for k in row.keys():
                    if k not in ("time", "Time", "t") and k not in observables:
                        observables[str(k)] = []
                        obs_keys.append(str(k))
            for row in rows:
                for k in obs_keys:
                    observables[k].append(float(row.get(k, 0.0)))
            return times, observables

    raise ValueError(
        "Provide either a simulation trajectory ('times'/'observables' or 'data') or a BNGL model."
    )


def analyze_residuals_impl(
    experimental_data: Sequence[Mapping[str, Any]],
    *,
    sim_result: Any = None,
    model: Optional[BioNetGenModel] = None,
    method: str = "ode",
    solver: Optional[str] = None,
    t_end: Optional[float] = None,
    n_steps: int = 100,
) -> Dict[str, Any]:
    """Compute per-observable and overall residual statistics via native C++ ResidualAnalyzer."""
    exp_points = [
        {
            "time": float(pt["time"]),
            "observables": {
                str(k): float(v) for k, v in (pt.get("observables") or {}).items()
            },
        }
        for pt in experimental_data
    ]
    if not exp_points:
        raise ValueError("experimental_data must be a non-empty list of time points.")

    if sim_result is None:
        if model is None:
            raise ValueError(
                "Provide either 'simulation' trajectory or BNGL 'code'/'file'."
            )
        sim_t_end = (
            float(t_end)
            if t_end is not None
            else max(float(pt["time"]) for pt in exp_points)
        )
        if sim_t_end <= 0.0:
            sim_t_end = 10.0
        sim_result = run_model_simulation(
            model,
            method=method,
            solver=solver,
            t_end=sim_t_end,
            n_steps=int(n_steps),
        )

    sim_times, sim_observables = _extract_sim_trajectory(sim_result)
    raw_json = _cpp.analysis.analyze_residuals(sim_times, sim_observables, exp_points)
    return json.loads(raw_json)


def posterior_predictive_impl(
    model: BioNetGenModel,
    particles: Sequence[Any],
    weights: Optional[Sequence[float]] = None,
    parameter_names: Optional[Sequence[str]] = None,
    n_samples: int = 200,
    t_end: float = 100.0,
    n_steps: int = 100,
    credible_levels: Sequence[float] = (0.5, 0.9, 0.95),
    method: str = "ode",
    ssa_replicates: int = 1,
    observables: Optional[Sequence[str]] = None,
    seed: int = 12345,
    keep_trajectories: bool = False,
) -> Dict[str, Any]:
    """Run forward posterior predictive simulations via native C++ ParameterEstimation."""
    if not particles:
        raise ValueError("Posterior contains no particles.")

    first = particles[0]
    extracted_weights: List[float] = []
    if isinstance(first, Mapping) and "params" in first:
        param_names = (
            list(parameter_names)
            if parameter_names
            else list((first.get("params") or {}).keys())
        )
        matrix: List[List[float]] = []
        for p in particles:
            pmap = p.get("params") or {}
            matrix.append([float(pmap[name]) for name in param_names])
            if weights is None and "weight" in p:
                extracted_weights.append(float(p["weight"]))
    elif isinstance(first, Mapping):
        param_names = list(parameter_names) if parameter_names else list(first.keys())
        matrix = [[float(p[name]) for name in param_names] for p in particles]
    else:
        if not parameter_names:
            raise ValueError(
                "parameter_names is required when particles are provided as numeric rows."
            )
        param_names = list(parameter_names)
        matrix = [[float(v) for v in row] for row in particles]

    if weights is not None:
        weight_list = [float(w) for w in weights]
    elif extracted_weights and len(extracted_weights) == len(matrix):
        weight_list = extracted_weights
    else:
        weight_list = []

    if model._network is None:
        model.generate_network()
    obs_filter = extract_observable_names(model, observables) if observables else []
    raw_json = _cpp.analysis.posterior_predictive(
        model._model,
        model._network,
        param_names,
        matrix,
        weight_list,
        n_samples=int(n_samples),
        t_end=float(t_end),
        n_steps=int(n_steps),
        credible_levels=[float(lvl) for lvl in credible_levels],
        method=str(method),
        ssa_replicates=int(ssa_replicates),
        observables=obs_filter,
        seed=int(seed),
        keep_trajectories=bool(keep_trajectories),
    )
    return json.loads(raw_json)


def check_mass_balance_impl(
    model: BioNetGenModel,
    *,
    check_expanded_reactions: bool = False,
) -> List[Dict[str, Any]]:
    """Run native C++ molecule-level mass balance check on rules and optional expanded reactions."""
    network = None
    if check_expanded_reactions:
        network = (
            model._network if model._network is not None else model.generate_network()
        )
    return list(_cpp.analysis.check_mass_balance(model._model, network))


def sobol_sensitivity_impl(
    model: BioNetGenModel,
    parameters: Sequence[Mapping[str, Any]],
    observables: Optional[Sequence[str]] = None,
    n_samples: int = 128,
    n_bootstrap: int = 100,
    log_scale: bool = False,
    seed: int = 42,
    method: str = "ode",
    t_end: float = 100.0,
    n_steps: int = 50,
    solver: Optional[str] = None,
) -> Dict[str, Any]:
    """Run BNG3 global Sobol sensitivity analysis."""
    bounds = {str(p["name"]): (float(p["min"]), float(p["max"])) for p in parameters}
    obs_names = extract_observable_names(model, observables)
    sim_kwargs = solver_simulate_kwargs(solver)
    res = global_sensitivity(
        model,
        parameters=bounds,
        observables=obs_names,
        method="sobol",
        n_samples=int(n_samples),
        num_resamples=int(n_bootstrap),
        scale="log" if log_scale else "linear",
        seed=int(seed),
        sim_method=normalize_method(method),
        t_end=float(t_end),
        n_steps=int(n_steps),
        **sim_kwargs,
    )
    return res.to_dict() if hasattr(res, "to_dict") else {"result": str(res)}


def check_hysteresis_impl(
    model: BioNetGenModel,
    parameter: str,
    sweep_range: Sequence[float],
    steps: int = 20,
    observable: Optional[str] = None,
    method: str = "ode",
    t_end: float = 50.0,
) -> Dict[str, Any]:
    """Sweep parameter upward and downward checking history-dependent hysteresis."""
    obs_name = observable or model.observables[0].name
    lo, hi = float(sweep_range[0]), float(sweep_range[1])
    orig_val = param_value(model.get_parameter(parameter))
    fwd_grid = np.linspace(lo, hi, max(2, int(steps)))
    bwd_grid = np.linspace(hi, lo, max(2, int(steps)))
    fwd_vals: List[float] = []
    bwd_vals: List[float] = []
    try:
        for i, p_val in enumerate(fwd_grid):
            model.set_parameter(parameter, float(p_val))
            sim = model.simulate(
                method=normalize_method(method),
                t_end=float(t_end) * (i + 1) if i > 0 else float(t_end),
                t_start=float(t_end) * i if i > 0 else 0.0,
                n_steps=20,
                continue_simulation=(i > 0),
            )
            fwd_vals.append(float(sim.observables[obs_name][-1]))
        for i, p_val in enumerate(bwd_grid):
            model.set_parameter(parameter, float(p_val))
            sim = model.simulate(
                method=normalize_method(method),
                t_end=float(t_end) * (len(fwd_grid) + i + 1),
                t_start=float(t_end) * (len(fwd_grid) + i),
                n_steps=20,
                continue_simulation=True,
            )
            bwd_vals.append(float(sim.observables[obs_name][-1]))
    finally:
        model.set_parameter(parameter, orig_val)

    diffs = [abs(f - b) for f, b in zip(fwd_vals, reversed(bwd_vals))]
    max_gap = max(diffs) if diffs else 0.0
    scale = max(1.0, max(abs(v) for v in fwd_vals + bwd_vals))
    return {
        "parameter": parameter,
        "observable": obs_name,
        "forward_values": [
            {"param": float(p), "value": v} for p, v in zip(fwd_grid, fwd_vals)
        ],
        "backward_values": [
            {"param": float(p), "value": v} for p, v in zip(bwd_grid, bwd_vals)
        ],
        "max_hysteresis_gap": max_gap,
        "has_hysteresis": bool(max_gap / scale > 0.02),
    }


def check_phase_handoff_impl(
    model: BioNetGenModel,
    parameter: str,
    initial_value: float,
    final_value: float,
    transition_time: float,
    observable: Optional[str] = None,
    method: str = "ode",
    t_end: Optional[float] = None,
) -> Dict[str, Any]:
    """Equilibrate at initial_value then continue across parameter handoff to final_value."""
    obs_name = observable or model.observables[0].name
    orig_val = param_value(model.get_parameter(parameter))
    phase2_end = float(transition_time) + float(
        t_end if t_end is not None else transition_time
    )
    try:
        model.set_parameter(parameter, float(initial_value))
        r1 = model.simulate(
            method=normalize_method(method),
            t_start=0.0,
            t_end=float(transition_time),
            n_steps=25,
        )
        end_p1 = float(r1.observables[obs_name][-1])
        model.set_parameter(parameter, float(final_value))
        r2 = model.simulate(
            method=normalize_method(method),
            t_start=float(transition_time),
            t_end=phase2_end,
            n_steps=25,
            continue_simulation=True,
        )
        start_p2 = float(r2.observables[obs_name][0])
        end_p2 = float(r2.observables[obs_name][-1])
    finally:
        model.set_parameter(parameter, orig_val)
    return {
        "parameter": parameter,
        "observable": obs_name,
        "transition_time": float(transition_time),
        "phase1_end_value": end_p1,
        "phase2_start_value": start_p2,
        "phase2_end_value": end_p2,
        "handoff_continuity_error": abs(end_p1 - start_p2),
        "net_response": end_p2 - end_p1,
    }


def dose_response_impl(
    model: BioNetGenModel,
    input_parameter: str,
    input_min: float,
    input_max: float,
    observables: Sequence[str],
    n_points: int = 25,
    log_scale: bool = True,
    t_end: float = 200.0,
) -> Dict[str, Any]:
    """Compute steady-state dose-response curve and EC50 estimates."""
    obs_names = extract_observable_names(model, observables)
    orig_val = param_value(model.get_parameter(input_parameter))
    if log_scale and input_min > 0 and input_max > 0:
        doses = np.geomspace(float(input_min), float(input_max), max(2, int(n_points)))
    else:
        doses = np.linspace(float(input_min), float(input_max), max(2, int(n_points)))

    responses: Dict[str, List[float]] = {name: [] for name in obs_names}
    try:
        for d in doses:
            model.set_parameter(input_parameter, float(d))
            sim = model.simulate(
                method="ode", t_end=float(t_end), n_steps=40, steady_state=True
            )
            for name in obs_names:
                responses[name].append(float(sim.observables[name][-1]))
    finally:
        model.set_parameter(input_parameter, orig_val)

    summaries: Dict[str, Any] = {}
    for name in obs_names:
        vals = np.asarray(responses[name], dtype=float)
        ymin, ymax = float(np.min(vals)), float(np.max(vals))
        half = 0.5 * (ymin + ymax)
        ec50 = None
        for i in range(len(doses) - 1):
            if (vals[i] - half) * (vals[i + 1] - half) <= 0.0 and vals[i] != vals[
                i + 1
            ]:
                frac = (half - vals[i]) / (vals[i + 1] - vals[i])
                ec50 = float(doses[i] + frac * (doses[i + 1] - doses[i]))
                break
        summaries[name] = {
            "min": ymin,
            "max": ymax,
            "ec50": ec50,
            "fold_change": float(ymax / ymin) if abs(ymin) > 1e-12 else None,
        }
    return {
        "input_parameter": input_parameter,
        "doses": [float(d) for d in doses],
        "responses": responses,
        "summaries": summaries,
    }


def _perturbed_rules(model: BioNetGenModel, fraction: float):
    rules = model.reaction_rules
    if not rules:
        return
    # The native writer emits one line per rule in model order. Work on
    # that representation so continuations and comments cannot shift indices.
    source = model.to_bngl()
    start, end = model._block_body(source, "reaction rules")
    lines = source[start:end].strip("\n").splitlines()
    if len(lines) != len(rules):
        raise ValueError("Cannot map reaction rules to serialized model")
    for r_idx, rule in enumerate(rules):
        edited = lines.copy()
        if fraction == 0:
            del edited[r_idx]
        else:
            # Both the snapshot and the writer use Expression.toBnglString.
            # Scale the selected rates, never a parameter shared with other rules.
            rates = ", ".join(rule.rates)
            field = rf"(?<!\S){re.escape(rates)}(?!\S)"
            scaled = ", ".join(f"({rate})*{fraction}" for rate in rule.rates)
            edited[r_idx], count = re.subn(
                field, lambda _, value=scaled: value, lines[r_idx]
            )
            if not rates or count != 1:
                raise ValueError(f"Cannot isolate rates for rule {rule.rule_name}")
        updated = source[:start] + "\n" + "\n".join(edited) + "\n" + source[end:]
        yield rule.label or f"Rule_{r_idx + 1}", BioNetGenModel(
            _cpp.parse_string(updated)
        )


def perturbation_screen_impl(
    model: BioNetGenModel,
    observables: Sequence[str],
    perturbations: Sequence[str],
    t_end: float = 50.0,
    n_steps: int = 50,
    knockdown_fraction: float = 0.0,
    metric: str = "rmsd",
    code: str = "",
) -> Dict[str, Any]:
    """Screen rule knockouts / species knockdowns against wild-type trajectory."""
    obs_names = extract_observable_names(model, observables)
    wt = model.simulate(method="ode", t_end=float(t_end), n_steps=int(n_steps))
    entries: List[Dict[str, Any]] = []

    def score_delta(sim_res: Any) -> float:
        diffs = []
        for name in obs_names:
            w = np.asarray(wt.observables[name], dtype=float)
            p = np.asarray(sim_res.observables[name], dtype=float)
            diffs.append(p - w)
        dmat = np.stack(diffs)
        if metric == "max_absolute":
            return float(np.max(np.abs(dmat)))
        if metric == "endpoint":
            return float(
                math.sqrt(
                    sum(
                        (wt.observables[n][-1] - sim_res.observables[n][-1]) ** 2
                        for n in obs_names
                    )
                )
            )
        if metric == "integral_absolute":
            # Integrate the summed absolute deviation on the actual output grid.
            total = np.abs(dmat).sum(axis=0)
            return float(np.dot(np.diff(wt.time), (total[1:] + total[:-1]) / 2))
        return float(np.sqrt(np.mean(dmat**2)))

    if "rule_knockout" in perturbations or "pairwise_rules" in perturbations:
        for target, perturbed in _perturbed_rules(model, knockdown_fraction):
            sim_ko = perturbed.simulate(
                method="ode", t_end=float(t_end), n_steps=int(n_steps)
            )
            entries.append(
                {
                    "type": "rule_knockout",
                    "target": target,
                    "score": score_delta(sim_ko),
                }
            )

    if "species_knockdown" in perturbations or "molecule_knockout" in perturbations:
        source = code or model.to_bngl()
        for seed in model.seed_species:
            perturbed = BioNetGenModel(_cpp.parse_string(source))
            perturbed.set_seed_species_amount(
                seed.pattern,
                f"({seed.amount.to_bngl_string()}) * {float(knockdown_fraction)}",
                compartment=seed.compartment or None,
            )
            sim_kd = perturbed.simulate(
                method="ode", t_end=float(t_end), n_steps=int(n_steps)
            )
            entries.append(
                {
                    "type": "species_knockdown",
                    "target": seed.pattern,
                    "score": score_delta(sim_kd),
                }
            )

    entries.sort(key=lambda e: e["score"], reverse=True)
    return {"metric": metric, "observables": obs_names, "perturbations": entries}


def first_passage_time_impl(
    model: BioNetGenModel,
    thresholds: Sequence[Mapping[str, Any]],
    n_trajectories: int = 30,
    t_end: float = 50.0,
    n_steps: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute empirical first-passage time distributions across an SSA ensemble."""
    n_traj = min(500, max(1, int(n_trajectories)))
    results: List[Dict[str, Any]] = []
    trajectories = [
        model.simulate(
            method="ssa", t_end=float(t_end), n_steps=int(n_steps), seed=int(seed) + i
        )
        for i in range(n_traj)
    ]
    for cond in thresholds:
        obs = str(cond["observable"])
        thresh = float(cond["value"])
        direction = str(cond["direction"])
        fpts: List[float] = []
        for sim in trajectories:
            vals = sim.observables[obs]
            times = sim.time
            for t, v in zip(times, vals):
                hit = (v >= thresh) if direction == "above" else (v <= thresh)
                if hit:
                    fpts.append(float(t))
                    break
        results.append(
            {
                "observable": obs,
                "threshold": thresh,
                "direction": direction,
                "label": cond.get("label") or f"{obs} {direction} {thresh}",
                "n_trajectories": n_traj,
                "crossing_probability": float(len(fpts) / n_traj),
                "mean_fpt": float(np.mean(fpts)) if fpts else None,
                "std_fpt": float(np.std(fpts)) if fpts else None,
                "median_fpt": float(np.median(fpts)) if fpts else None,
                "fpt_samples": fpts,
            }
        )
    return {"thresholds": results}


def optimal_experiment_impl(
    model: BioNetGenModel,
    observables: Optional[Sequence[str]] = None,
    candidate_times: Optional[Sequence[float]] = None,
    n_samples: int = 8,
    t_end: float = 100.0,
) -> Dict[str, Any]:
    """Select optimal measurement times maximizing FIM D-optimality (log det(J^T J))."""
    obs_names = extract_observable_names(model, observables)
    param_names = [p.name for p in model.parameters]
    times = (
        sorted(float(t) for t in candidate_times)
        if candidate_times
        else np.linspace(0.0, float(t_end), 21)[1:].tolist()
    )
    # Build sensitivity tensor across candidate_times
    cols = []
    for p_name in param_names:
        p0 = param_value(model.get_parameter(p_name))
        h = max(1e-7, 1e-4 * abs(p0))
        model.set_parameter(p_name, p0 + h)
        rp = model.simulate(method="ode", t_end=max(times), sample_times=times)
        model.set_parameter(p_name, p0 - h)
        rm = model.simulate(method="ode", t_end=max(times), sample_times=times)
        model.set_parameter(p_name, p0)
        per_t = []
        for t_idx in range(len(times)):
            per_t.append(
                [
                    (float(rp.observables[o][t_idx]) - float(rm.observables[o][t_idx]))
                    / (2.0 * h)
                    for o in obs_names
                ]
            )
        cols.append(per_t)

    # Greedy D-optimal time selection
    k_sel = min(len(times), max(1, int(n_samples)))
    chosen: List[int] = []
    P = len(param_names)
    fim = 1e-9 * np.eye(P)
    for _ in range(k_sel):
        best_idx = -1
        best_score = -float("inf")
        for idx in range(len(times)):
            if idx in chosen:
                continue
            j_t = np.column_stack(
                [np.asarray(cols[p][idx], dtype=float) for p in range(P)]
            )
            cand_fim = fim + j_t.T @ j_t
            sign, logdet = np.linalg.slogdet(cand_fim)
            score = float(logdet) if sign > 0 else -1e30
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx < 0:
            break
        chosen.append(best_idx)
        j_t = np.column_stack(
            [np.asarray(cols[p][best_idx], dtype=float) for p in range(P)]
        )
        fim = fim + j_t.T @ j_t

    chosen.sort()
    return {
        "recommended_times": [times[i] for i in chosen],
        "d_optimality_logdet": float(np.linalg.slogdet(fim)[1]),
        "observables": obs_names,
        "parameters": param_names,
    }


def temporal_and_info_flow_impl(
    model: BioNetGenModel,
    t_end: float = 100.0,
    n_steps: int = 100,
    seed: int = 42,
    history_length: int = 1,
) -> Dict[str, Any]:
    """Run SSA and compute quantized Mutual Information, Transfer Entropy, and Hilbert PLV."""
    sim = model.simulate(
        method="ssa", t_end=float(t_end), n_steps=int(n_steps), seed=int(seed)
    )
    names = list(sim.observable_names)
    if not names:
        return {
            "channels": [],
            "mutual_information_bits": [],
            "transfer_entropy_bits": [],
            "phase_locking_value": [],
        }
    series = np.column_stack(
        [np.asarray(sim.observables[n], dtype=float) for n in names]
    )
    B, C = series.shape
    L = 3
    q = np.zeros((B, C), dtype=int)
    for c in range(C):
        col = series[:, c]
        span = float(np.max(col) - np.min(col))
        if span > 1e-12:
            q[:, c] = np.minimum(L - 1, ((col - np.min(col)) / span * L).astype(int))

    mi = np.zeros((C, C), dtype=float)
    te = np.zeros((C, C), dtype=float)
    plv = np.eye(C, dtype=float)

    for i in range(C):
        for j in range(i, C):
            px = np.bincount(q[:, i], minlength=L) / B
            py = np.bincount(q[:, j], minlength=L) / B
            pxy = np.zeros((L, L), dtype=float)
            for b in range(B):
                pxy[q[b, i], q[b, j]] += 1.0
            pxy /= B
            val = 0.0
            for x in range(L):
                for y in range(L):
                    if pxy[x, y] > 0 and px[x] > 0 and py[y] > 0:
                        val += pxy[x, y] * math.log2(pxy[x, y] / (px[x] * py[y]))
            mi[i, j] = mi[j, i] = max(0.0, val)

    lag = max(1, int(history_length))
    if B > lag:
        M = B - lag
        for src in range(C):
            for dst in range(C):
                if src == dst:
                    continue
                c3 = np.zeros((L, L, L), dtype=float)
                c_yy = np.zeros((L, L), dtype=float)
                c_yx = np.zeros((L, L), dtype=float)
                c_y = np.zeros(L, dtype=float)
                for t in range(M):
                    yn, y, x = q[t + lag, dst], q[t, dst], q[t, src]
                    c3[yn, y, x] += 1.0
                    c_yy[yn, y] += 1.0
                    c_yx[y, x] += 1.0
                    c_y[y] += 1.0
                val = 0.0
                for yn in range(L):
                    for y in range(L):
                        for x in range(L):
                            if (
                                c3[yn, y, x] > 0
                                and c_yx[y, x] > 0
                                and c_yy[yn, y] > 0
                                and c_y[y] > 0
                            ):
                                val += (c3[yn, y, x] / M) * math.log2(
                                    (c3[yn, y, x] / c_yx[y, x]) / (c_yy[yn, y] / c_y[y])
                                )
                te[src, dst] = max(0.0, val)

    # Analytic signal phase via FFT Hilbert
    phases = []
    for c in range(C):
        sig = series[:, c] - np.mean(series[:, c])
        fft = np.fft.fft(sig)
        h = np.zeros(B)
        h[0] = 1.0
        if B % 2 == 0:
            h[B // 2] = 1.0
            h[1 : B // 2] = 2.0
        else:
            h[1 : (B + 1) // 2] = 2.0
        analytic = np.fft.ifft(fft * h)
        phases.append(np.angle(analytic))
    for i in range(C):
        for j in range(i + 1, C):
            val = float(np.abs(np.mean(np.exp(1j * (phases[i] - phases[j])))))
            plv[i, j] = plv[j, i] = val

    return {
        "channels": names,
        "num_bins": B,
        "mutual_information_bits": mi.tolist(),
        "transfer_entropy_bits": te.tolist(),
        "phase_locking_value": plv.tolist(),
    }


def pkpd_impl(args: Mapping[str, Any]) -> Dict[str, Any]:
    """PK/PD compartmental simulation and Non-Compartmental Analysis metrics."""
    action = str(args.get("action", "compute_metrics"))
    dose = float(args.get("dose", 100.0))
    if action == "generate_model":
        ke = 0.25
        vd = 10.0
        code = f"""begin model
begin parameters
  dose {dose}
  ke {ke}
  Vd {vd}
end parameters
begin molecule types
  Drug()
end molecule types
begin seed species
  Drug() dose
end seed species
begin observables
  Molecules Drug_obs Drug()
end observables
begin reaction rules
  Elim: Drug() -> 0 ke
end reaction rules
end model"""
        return {"code": code, "model_type": args.get("model_type", "1comp_iv")}

    code = str(args.get("code", "") or "")
    if not code:
        code = pkpd_impl({"action": "generate_model", "dose": dose})["code"]
    cpp_model = _cpp.parse_string(code)
    m = BioNetGenModel(cpp_model)
    sim = m.simulate(method="ode", t_end=24.0, n_steps=96)
    obs = str(args.get("observable") or m.observables[0].name)
    t = np.asarray(sim.time, dtype=float)
    c = np.asarray(sim.observables[obs], dtype=float)

    cmax = float(np.max(c))
    tmax = float(t[int(np.argmax(c))])
    auc_last = float(np.trapezoid(c, t) if hasattr(np, "trapezoid") else np.trapz(c, t))
    aumc_last = float(
        np.trapezoid(t * c, t) if hasattr(np, "trapezoid") else np.trapz(t * c, t)
    )

    pos_idx = np.where(c > 0)[0]
    lambda_z = 0.0
    if len(pos_idx) >= 3:
        tail = pos_idx[-min(6, len(pos_idx)) :]
        slope, _ = np.polyfit(t[tail], np.log(c[tail]), 1)
        if slope < 0:
            lambda_z = float(-slope)
    c_last = float(c[pos_idx[-1]]) if len(pos_idx) else 0.0
    t_last = float(t[pos_idx[-1]]) if len(pos_idx) else float(t[-1])
    auc_inf = auc_last + (c_last / lambda_z if lambda_z > 0 else 0.0)
    aumc_inf = aumc_last + (
        (t_last * c_last / lambda_z + c_last / (lambda_z**2)) if lambda_z > 0 else 0.0
    )
    t_half = float(math.log(2.0) / lambda_z) if lambda_z > 0 else None
    mrt = float(aumc_inf / auc_inf) if auc_inf > 0 else 0.0
    cl_f = float(dose / auc_inf) if auc_inf > 0 else None
    vz_f = float(cl_f / lambda_z) if (cl_f is not None and lambda_z > 0) else None
    return {
        "observable": obs,
        "dose": dose,
        "cmax": cmax,
        "tmax": tmax,
        "auc_0_last": auc_last,
        "auc_0_inf": auc_inf,
        "lambda_z": lambda_z,
        "t_half": t_half,
        "mrt": mrt,
        "cl_f": cl_f,
        "vz_f": vz_f,
    }


def edit_model_impl(
    code: str, operations: Sequence[Mapping[str, Any]]
) -> Dict[str, Any]:
    """Deterministically apply explicit model edits to BNGL source."""
    lines = code.splitlines()
    applied = []

    def insert_in_block(block_names: Sequence[str], new_line: str) -> bool:
        for i, ln in enumerate(lines):
            if any(ln.strip().lower() == f"end {bn}" for bn in block_names):
                lines.insert(i, f"  {new_line}")
                return True
        return False

    def remove_in_block(block: str, entry: str) -> bool:
        in_block = False
        for i, line in enumerate(lines):
            text = line.partition("#")[0].strip()
            marker = " ".join(text.lower().split())
            if marker == f"begin {block}":
                in_block = True
            elif marker == f"end {block}":
                in_block = False
            elif in_block and re.match(entry, text):
                end = i + 1
                while (
                    end < len(lines)
                    and "#" not in lines[end - 1]
                    and lines[end - 1].rstrip().endswith("\\")
                ):
                    end += 1
                del lines[i:end]
                return True
        return False

    for op in operations:
        act = str(op["action"])
        if act in {"set_parameter", "add_parameter"}:
            name = str(op["name"])
            val = float(op["value"])
            replaced = False
            in_params = False
            for i, ln in enumerate(lines):
                s = ln.strip().lower()
                if s == "begin parameters":
                    in_params = True
                elif s == "end parameters":
                    if not replaced:
                        lines.insert(i, f"  {name} {val}")
                        replaced = True
                    break
                elif in_params and ln.strip() and not ln.strip().startswith("#"):
                    if ln.strip().split()[0] == name:
                        lines[i] = f"  {name} {val}"
                        replaced = True
            if replaced:
                applied.append(op)
        elif act == "set_concentration":
            sp = str(op["species"])
            val = float(op["value"])
            in_seed = False
            for i, ln in enumerate(lines):
                s = ln.strip().lower()
                if s in {"begin seed species", "begin species"}:
                    in_seed = True
                elif s in {"end seed species", "end species"}:
                    in_seed = False
                elif in_seed and ln.strip() and not ln.strip().startswith("#"):
                    if ln.strip().split()[0] == sp:
                        lines[i] = f"  {sp} {val}"
                        applied.append(op)
        elif act == "add_observable":
            obs_line = f"{op['type']} {op['name']} {op['pattern']}"
            if insert_in_block(["observables"], obs_line):
                applied.append(op)
        elif act == "remove_observable":
            name = re.escape(str(op["name"]))
            if remove_in_block(
                "observables", rf"(?i:Molecules|Species|Counter)\s+{name}(?!\S)"
            ):
                applied.append(op)
        elif act == "add_rule":
            if insert_in_block(["reaction rules"], str(op["rule"])):
                applied.append(op)
        elif act in {"remove_rule", "knockout_rule"}:
            label = str(op["name"]).strip().removesuffix(":")
            if label and remove_in_block("reaction rules", rf"{re.escape(label)}\s*:"):
                applied.append(op)
        elif act == "add_molecule_type":
            if insert_in_block(["molecule types"], str(op["definition"])):
                applied.append(op)
        elif act == "add_species":
            if insert_in_block(
                ["seed species", "species"], f"{op['species']} {op['concentration']}"
            ):
                applied.append(op)

    updated = "\n".join(lines) + "\n"
    _cpp.parse_string(updated)
    return {"code": updated, "applied_operations": len(applied)}
