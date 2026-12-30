#ifndef BNG3_HOST_HOST_ABI_H
#define BNG3_HOST_HOST_ABI_H

#include <stdint.h>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define BNG_HOST_EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define BNG_HOST_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * BNG3 Narrow Versioned Host C ABI v1 (0x00010000)
 *
 * Shared across all modular hosted WASM and native host targets:
 *   - bng3_finite      (PR-B2: parser, compiler, NetworkGenerator,
 *                       ODE/SSA/PLA/PSA, InMemoryActionExecutor,
 *                       1D/2D parameter_scan, dynamic observables, text/viz)
 *   - bng3_nf          (PR-B3: NFsim: NFinput_fromAst + NFcore, bng_nfnext)
 *   - bng3_interchange (PR-B4: SBML Core/Multi Reader+Writer, SED-ML/OMEX/ODE,
 *                       and scientific analyses)
 *
 * ABI Version Encoding: (major << 16) | minor => 0x00010000u (v1.0).
 * ========================================================================= */

#define BNG_HOST_ABI_MAJOR 1u
#define BNG_HOST_ABI_MINOR 0u
#define BNG_HOST_ABI_VERSION \
    (((uint32_t)BNG_HOST_ABI_MAJOR << 16) | (uint32_t)BNG_HOST_ABI_MINOR)

/* Return codes for bng_host_* C functions */
#define BNG_HOST_OK 0
#define BNG_HOST_ERR_INVALID_CTX (-1)
#define BNG_HOST_ERR_INVALID_HANDLE (-2)
#define BNG_HOST_ERR_INVALID_ARG (-3)
#define BNG_HOST_ERR_INVALID_BUFFER (-4)
#define BNG_HOST_ERR_OUT_OF_RANGE (-5)
#define BNG_HOST_ERR_INTERNAL (-6)

/* Default explicit resource budgets (fail closed or return truncated=true) */
#define BNG_HOST_DEFAULT_MAX_SPECIES 50000u
#define BNG_HOST_DEFAULT_MAX_REACTIONS 200000u
#define BNG_HOST_DEFAULT_MAX_ITERATIONS 200u
#define BNG_HOST_DEFAULT_MAX_SIM_STEPS 1000000u
#define BNG_HOST_DEFAULT_MAX_EVENTS 2000000u
#define BNG_HOST_DEFAULT_MAX_FIRING_EVENTS 100000u
#define BNG_HOST_DEFAULT_MAX_SCAN_PTS 5000u

/* Record byte stride for firing_log ("f64_u32_pairs"):
 *   +0..7  : f64_le time
 *   +8..11 : u32_le reaction_index (0-based in generated network)
 *   +12..15: u32_le rule_index (0-based or 0xFFFFFFFFu if unattributed) */
#define BNG_HOST_FIRING_LOG_RECORD_BYTES 16u

/* =========================================================================
 * Exported Host C ABI Functions
 *
 * Lifecycle:
 *   1. Host calls bng_host_abi() and verifies == 0x00010000u.
 *   2. Host calls bng_host_open() to obtain a non-zero context handle `ctx`.
 *   3. Host allocates request bytes with bng_host_alloc(req_len), copies UTF-8
 *      JSON into linear memory, and invokes bng_host_call(ctx, req, len, &resp).
 *   4. Host inspects Buffer 0 (UTF-8 JSON metadata) and Buffers 1..N via
 *      bng_host_buffer_size() and bng_host_copy().
 *   5. Host releases response handles (and cached `session_handle`s when done)
 *      via bng_host_release(ctx, handle).
 *   6. Host calls bng_host_close(ctx) to destroy the context and all handles.
 * ========================================================================= */

/** Returns BNG_HOST_ABI_VERSION (0x00010000u for v1.0). */
BNG_HOST_EXPORT uint32_t bng_host_abi(void);

/** Creates a new host context; returns non-zero ctx id, or 0 on OOM. */
BNG_HOST_EXPORT uint32_t bng_host_open(void);

/**
 * Executes a UTF-8 JSON request inside `ctx`.
 * On BNG_HOST_OK, `*out_resp_handle` receives a non-zero response handle whose
 * Buffer 0 contains the UTF-8 JSON response envelope (including semantic errors).
 */
BNG_HOST_EXPORT int32_t bng_host_call(uint32_t ctx,
                                      const uint8_t* req_json,
                                      uint32_t req_len,
                                      uint32_t* out_resp_handle);

/** Queries byte size of buffer `buf_idx` in `resp_handle`. */
BNG_HOST_EXPORT int32_t bng_host_buffer_size(uint32_t ctx,
                                             uint32_t resp_handle,
                                             uint32_t buf_idx,
                                             uint32_t* out_bytes);

/** Copies `n` bytes starting at `offset` from buffer `buf_idx` into `dst`. */
BNG_HOST_EXPORT int32_t bng_host_copy(uint32_t ctx,
                                      uint32_t resp_handle,
                                      uint32_t buf_idx,
                                      uint32_t offset,
                                      uint8_t* dst,
                                      uint32_t n);

/** Releases either a response handle or a session handle owned by `ctx`. */
BNG_HOST_EXPORT int32_t bng_host_release(uint32_t ctx, uint32_t handle);

/** Destroys `ctx` and releases all remaining response and session handles. */
BNG_HOST_EXPORT void bng_host_close(uint32_t ctx);

/** Allocates `n` bytes in the module heap (returns NULL on OOM). */
BNG_HOST_EXPORT void* bng_host_alloc(uint32_t n);

/** Frees memory previously returned by bng_host_alloc(). */
BNG_HOST_EXPORT void bng_host_free(void* p);

/* =========================================================================
 * JSON Request / Response Buffer-0 Schema (ABI v1)
 *
 * All request payloads (`req_json`) and Buffer 0 responses are UTF-8 JSON
 * objects using snake_case keys.
 *
 * 1. Request Operations (`"op"`):
 *    - Universal:
 *        "hello"
 *    - bng3_finite (PR-B2):
 *        "session_open"             { bngl_source, source_name?, parameter_overrides?,
 *                                     species_overrides?, compartment_overrides? }
 *        "session_validate"         { session_handle } or { bngl_source, source_name? }
 *        "session_update"           { session_handle, parameter_overrides?,
 *                                     species_overrides?, compartment_overrides?,
 *                                     actions?: [{ op, name?, value?, label? }] }
 *        "session_generate_network" { session_handle, max_species?, max_reactions?,
 *                                     max_iterations?, max_agg?, max_stoich? }
 *        "session_run_actions"      { session_handle, mode?: "authored"|"one_phase",
 *                                     phase_options?, include_species_data?,
 *                                     include_expanded_network?,
 *                                     record_firings?, max_firing_events?,
 *                                     max_events?, max_sim_steps?, max_species?,
 *                                     max_reactions?, max_iterations? }
 *        "session_resume"           { session_handle, yield_id, ok, completed,
 *                                     truncated, truncation_reason?, last_valid_time?,
 *                                     final_observables?, final_species?, error? }
 *        "session_eval_observable"  { session_handle, pattern,
 *                                     observable_type?: "Molecules"|"Species",
 *                                     evaluate_trajectory?: boolean }
 *        "session_parameter_scan"   { session_handle,
 *                                     parameters: [{ name, values: number[] }],
 *                                     mode?: "authored"|"one_phase",
 *                                     phase_options?, reset_state?: boolean,
 *                                     steady_state?: boolean,
 *                                     observable_names?: string[],
 *                                     max_scan_pts?, max_events?, max_sim_steps?,
 *                                     max_species?, max_reactions?, max_iterations? }
 *        "session_export_text"      { session_handle, format: "bngl"|"net"|
 *                                     "contactmap"|"regulatory"|"rinf"|
 *                                     "reaction_network"|"process" }
 *    - bng3_nf (PR-B3):
 *        "nf_run"                   { bngl_source, source_name?, engine?: "nfcore"|"nfnext",
 *                                     parameter_overrides?, species_overrides?,
 *                                     compartment_overrides?, t_start?, t_end, n_steps,
 *                                     seed?, utl?, gml?, cb?, equil?, max_events?,
 *                                     max_sim_steps?, continue?, binary_output? }
 *    - bng3_interchange (PR-B4):
 *        "sbml_to_bngl"             { sbml_xml, options?: { atomize?, source_name?,
 *                                     bng2_dialect? } }
 *        "bngl_to_export"           { bngl_source, source_name?,
 *                                     format: "sbml"|"sbml_multi"|"sedml"|"ode"|
 *                                     "omex"|"net"|"bngl",
 *                                     parameter_overrides?, species_overrides?,
 *                                     compartment_overrides?, options? }
 *        "analyze"                  { bngl_source?, source_name?,
 *                                     analysis: "crnt"|"fim"|"flux"|
 *                                     "bifurcation_stability"|"equilibrium_continuation"|"network_metrics"|
 *                                     "lna"|"nca"|"fit_parameters"|
 *                                     "profile_likelihood"|"abc_smc"|"sobol"|
 *                                     "temporal_it",
 *                                     parameter_overrides?, species_overrides?,
 *                                     compartment_overrides?, options? }
 *
 * 2. Response Buffer 0 Envelope:
 *    {
 *      "ok": boolean,
 *      "status": "complete"|"stopped"|"limit"|"yield"|"unsupported"|"cancelled"|"failed",
 *      "op": string,
 *      "abi_version": 65536,           // 0x00010000
 *      "session_handle"?: uint32,
 *      "yield"?: ActionYield,          // present when status == "yield"
 *      "buffers": [
 *        {
 *          "index": uint32,            // 1..N
 *          "name": string,             // "time"|"species"|"observables"|"functions"|"firing_log"|"scan_grid"|"scan_status"|"values"|"text"|"bngl"|...
 *          "dtype": "f64_le"|"u32_le"|"i32_le"|"f64_u32_pairs"|"utf8",
 *          "layout": "contiguous"|"column_major",
 *          "rows": uint32,
 *          "cols": uint32,
 *          "headers": string[]
 *        }
 *      ],
 *      "warnings": string[],
 *      "diagnostics": [
 *        {
 *          "severity": "info"|"warning"|"error",
 *          "code"?: string,
 *          "stage"?: string,
 *          "message": string,
 *          "line"?: uint32,
 *          "column"?: uint32,
 *          "entity"?: string
 *        }
 *      ],
 *      "error"?: { "stage": string, "code": string, "message": string },
 *      "provenance": {
 *        "network_free": boolean,
 *        "engine_core": string,        // "cvode"|"cvode_sparse"|"rk4"|"euler"|"ssa"|"pla"|"psa"|"nfcore"|"nfnext"|"interchange"|"none"
 *        "xml_bypassed": boolean,
 *        "fallback_used": boolean,     // MUST be false in BNG3 production paths
 *        "truncated": boolean,
 *        "truncation_reason": string | null, // "maxEvents"|"maxSimSteps"|"maxFiringEvents"|"maxSpecies"|"maxReactions"|"maxIterations"|"maxScanPts"|"stop_if"|"steady_state"|null
 *        "last_valid_time": number | null,
 *        "phases_executed": uint32,
 *        "phases_requested": uint32,
 *        "bng3_commit": string,
 *        "abi_version": 65536,
 *        "module": "bng3_finite"|"bng3_nf"|"bng3_interchange",
 *        "solver": string,
 *        "seed"?: uint32 | null
 *      }
 *    }
 *
 * 3. Multi-Phase Continuation, Suffixes, and Boundary Deduplication:
 *    - `phases` entries in `session_run_actions` / `session_resume` contain:
 *      { phase_index, suffix, continue, method, solver, t_start, t_end,
 *        sample_count, row_start, row_count, truncated, truncation_reason,
 *        last_valid_time, seed }.
 *    - Boundary deduplication (`continue=>1`): matching `OdeIntegrator::writeOutputFiles`,
 *      when `phase.continue` is true for `phase_index > 0`, its `suffix` matches
 *      the active accumulated stream (or both are empty), and
 *      `abs(phase.timePoints[0] - prevLastTime) <= 1e-12 * max(1, abs(prevLastTime))`,
 *      row 0 of that phase is omitted from the aggregated `time`/`species`/
 *      `observables`/`functions` buffers (`row_count = nRows - 1`).
 *
 * 4. ActionYield Contract (cross-module Worker coordination for mixed actions):
 *    InMemoryActionExecutor yields when an authored action requires another
 *    module (`simulate({method=>"nf"})`, `writeSBML()`, etc.):
 *    - status: "COMPLETED" | "YIELD_NF_PHASE" | "YIELD_INTERCHANGE_OP"
 *    - For YIELD_NF_PHASE:
 *      {
 *        "status": "YIELD_NF_PHASE",
 *        "yield_id": string,
 *        "session_handle": uint32,
 *        "phase_index": uint32,
 *        "action_index": uint32,
 *        "action_name": string,
 *        "target_module": "bng3_nf",
 *        "bngl_source": string,
 *        "parameter_overrides": { [name]: number },
 *        "species_overrides": { [name]: number },
 *        "compartment_overrides"?: { [name]: number },
 *        "phase_options": {
 *          "method": "nf"|"nfsim",
 *          "engine"?: "nfcore"|"nfnext",
 *          "t_start": number,
 *          "t_end": number,
 *          "n_steps": uint32,
 *          "seed"?: uint32,
 *          "max_events"?: uint32,
 *          "max_sim_steps"?: uint32,
 *          "utl"?: uint32,
 *          "gml"?: uint32,
 *          "cb"?: boolean,
 *          "equil"?: number,
 *          "continue"?: boolean,
 *          "suffix"?: string
 *        }
 *      }
 *    - For YIELD_INTERCHANGE_OP:
 *      {
 *        "status": "YIELD_INTERCHANGE_OP",
 *        "yield_id": string,
 *        "session_handle": uint32,
 *        "phase_index": uint32,
 *        "action_index": uint32,
 *        "action_name": string,
 *        "target_module": "bng3_interchange",
 *        "bngl_source": string,
 *        "parameter_overrides": { [name]: number },
 *        "species_overrides": { [name]: number },
 *        "format": string,
 *        "options"?: object
 *      }
 *    - If the yielded module returns `truncated == true` or `!ok`, the Worker
 *      MUST NOT start subsequent phases and MUST preserve `last_valid_time`
 *      and `phases_executed`. Otherwise the Worker invokes `session_resume`
 *      on `bng3_finite` if further actions remain.
 *
 * 5. Numeric & Binary Buffers 1..N:
 *    - "f64_le": little-endian IEEE-754 float64, column-major (`col * rows + row`)
 *      or contiguous (`rows` elements for `cols == 1`).
 *    - "f64_u32_pairs" (for `firing_log`): contiguous array of `rows` records
 *      (`cols == 2`), 16 bytes per record:
 *        bytes +0..7  : f64_le `time`
 *        bytes +8..11 : u32_le `reaction_index`
 *        bytes +12..15: u32_le `rule_index` (0xFFFFFFFFu if none)
 *    - "u32_le" / "i32_le": little-endian 32-bit integers.
 *    - "utf8": UTF-8 encoded text payload.
 *    - Consumers resolve buffers by descriptor `name` and verify `index`,
 *      `rows`, `cols`, `dtype`, and byte length before reading.
 * ========================================================================= */

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* BNG3_HOST_HOST_ABI_H */
