# BioNetGen 3 MCP Server (`bionetgen mcp`)

BioNetGen 3 ships a native Python Model Context Protocol (MCP) server (`python/bionetgen/mcp/`) backed directly by the C++20 BNG3 engine—zero Node.js, TypeScript, or WebAssembly runtime required.

## Running the Server

```bash
# Default full profile (42 tools)
bionetgen mcp

# Stable profile (39 task-oriented tools, excluding legacy export aliases)
bionetgen mcp --profile stable

# Or via Python module directly
python -m bionetgen.mcp --profile stable
```

The server speaks JSON-RPC 2.0 over `stdio` (supporting both newline-delimited and LSP-style `Content-Length` framing).

## Client Configuration (Claude Desktop / Claude Code / Codex)

```json
{
  "mcpServers": {
    "bionetgen": {
      "command": "bionetgen",
      "args": ["mcp", "--profile", "stable"]
    }
  }
}
```

## Capabilities

- **39 `stable` / 42 `full` native tools**:
  - Core: `parse_bngl`, `generate_network`, `simulate`, `parameter_scan`, `validate_model` (includes molecule-level mass-balance checking via optional `check_expanded_reactions`), `get_contact_map`, `from_sbml`
  - Calibration & Sensitivity: `fit_parameters`, `import_petab`, `sobol_sensitivity`, `identifiability_analysis`, `bayesian_inference` (with optional `include_posterior_predictive`), `analyze_residuals`, `posterior_predictive`, `optimal_experiment`, `compute_fim` (serializes full `fisherMatrix`, `covarianceMatrix`, `correlationMatrix`, `eigenvectors`, `nullspaceVectors`, `vif`, and `normalizedEigenvalues`)
  - Dynamical & Verification: `analyze_crnt`, `bifurcation_analysis`, `temporal_analysis`, `symbolic_steady_state`, `compare_models`, `check_hysteresis`, `check_phase_handoff`, `qssa_reduction`, `reduce_model`, `verify_model`
  - Applied & Intelligence: `pkpd`, `perturbation_screen`, `dose_response`, `first_passage_time`, `lna_analysis`, `reaction_information_flow`, `edit_model`, `diagnose_model` (includes mass-balance checks and optional `experimental_data` residual diagnostics), `explain_model`
  - Integration & Discovery: `annotate_model` (MIRIAM UniProt/ChEBI/Reactome/GO suggestions and SBML RDF blocks), `export_model` (supports optional `annotate`, `resolve_online`, and `organism` for SBML/annotations; plus legacy `full`-profile aliases `export_sbml`, `export_sedml`, `export_omex`), `query_pathway_commons`, `search_models`
- **RuleHub Resources (`rulehub://model/{id}`)**:
  - Bundled offline catalog (`462` curated models) for instant `search_models` queries and `resources/list` discovery.
  - Reads exact BNGL source from `RULEHUB_ROOT` when set locally, or fetches from `RuleWorld/RuleHub` on GitHub.
- **Interactive MCP Apps (`io.modelcontextprotocol/ui`)**:
  - Bundles Playground's single-file React/Cytoscape/Recharts result viewer (`python/bionetgen/mcp/assets/bng-results.html.gz`) served as `text/html;profile=mcp-app` for all 5 interactive views:
    - `ui://bngplayground/model-structure.html` (`parse_bngl`)
    - `ui://bngplayground/simulation.html` (`simulate`)
    - `ui://bngplayground/contact-map.html` (`get_contact_map`)
    - `ui://bngplayground/parameter-scan.html` (`parameter_scan`)
    - `ui://bngplayground/validation.html` (`validate_model`)
