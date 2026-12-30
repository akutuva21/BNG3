"""Manufactured local DAE benchmark; no wall-time assertion or biological speed claim.

PYTHONPATH=python:build/cpp python bench/bench_ida_constraint_block.py --pairs 32 --repeats 5
Pair i has x'=-k*z and a*(z-x)=0, so x=z=exp(-kt). Positive row
rescalings a change neither the DAE solution nor its index.
"""

import argparse
import json
import statistics
import time

import numpy as np
import bionetgen
from bionetgen import _bionetgen_cpp as cpp


def build(n, stress):
    names = [name for i in range(n) for name in (f"X{i}", f"Z{i}")]
    rates = np.linspace(0.1, 1.0, n)
    model = "\n".join(
        ["begin model", "begin molecule types"]
        + [f"  {s}()" for s in names]
        + ["end molecule types", "begin seed species"]
        + [f"  {s}() 1" for s in names]
        + ["end seed species", "begin observables"]
        + [f"  Molecules O{s} {s}()" for s in names]
        + ["end observables", "begin reaction rules"]
        + [f"  X{i}() -> 0 {k:.17g}*OZ{i}/OX{i}" for i, k in enumerate(rates)]
        + ["end reaction rules", "end model"]
    )
    scales = np.geomspace(0.125, 8.0, n) if stress else np.ones(n)
    rules = [(f"OZ{i}", f"{a:.17e}*(OZ{i}-OX{i})") for i, a in enumerate(scales)]
    result = bionetgen.BioNetGenModel(cpp.parse_string(model), algebraic_rules=rules)
    result.generate_network()
    return result, rates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--stress",
        action="store_true",
        help="Heterogeneous algebraic row scales; unpreconditioned GMRES may fail the accuracy gate.",
    )
    parser.add_argument(
        "--step-budget",
        type=int,
        default=1000,
        help="Same max_num_steps per output interval for all methods (default 1000).",
    )
    args = parser.parse_args()
    if min(args.pairs, args.repeats, args.step_budget) < 1:
        parser.error("pairs, repeats, and step budget must be positive")
    modes = ("dense", "unpreconditioned", "constraint_block")
    models = {mode: build(args.pairs, args.stress) for mode in modes}
    data = {mode: [] for mode in modes}
    # Rotate execution order and discard one warmup per mode.
    for i in range(args.repeats + 1):
        offset = i % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            m, rates = models[mode]
            start = time.perf_counter()
            r = m.simulate(
                t_end=1,
                n_steps=20,
                rtol=1e-9,
                atol=1e-12,
                max_num_steps=args.step_budget,
                sparse=mode != "dense",
                ida_constraint_preconditioner=mode == "constraint_block",
            )
            elapsed = time.perf_counter() - start
            truth = np.exp(-np.outer(r.time, rates))
            x, z = (
                np.column_stack([r.observables[f"O{s}{j}"] for j in range(args.pairs)])
                for s in ("X", "Z")
            )
            err = float(max(np.max(np.abs(x - truth)), np.max(np.abs(z - truth))))
            residual = float(np.max(np.abs(z - x)))
            qualifies = bool(
                err <= 2e-7
                and residual <= 2e-7
                and len(r.time) == 21
                and r.time[-1] == 1.0
            )
            if i:
                data[mode].append(
                    {
                        "qualifies": qualifies,
                        "seconds": elapsed,
                        "max_abs_error": err,
                        "max_unscaled_constraint": residual,
                        **r.ida_constraint_stats,
                    }
                )
    for mode, rows in data.items():
        print(
            json.dumps(
                {
                    "states": 2 * args.pairs,
                    "stress": args.stress,
                    "step_budget": args.step_budget,
                    "requested": mode,
                    "runs": rows,
                    "median_seconds": statistics.median(row["seconds"] for row in rows),
                }
            )
        )
    # Preserve the observations, including a failed baseline; never report a
    # speed ratio against invalid output or conflate dense retries with GMRES.
    if any(not row["qualifies"] for rows in data.values() for row in rows):
        raise SystemExit(
            "Some rows failed the trajectory/constraint gate; see JSON above."
        )


if __name__ == "__main__":
    main()
