include(Catch)

add_test(
    NAME bng3_release_lto_contract
    COMMAND ${CMAKE_COMMAND}
        -DCONTRACT_PATH=${CMAKE_BINARY_DIR}/bng3_lto_contract.txt
        -P ${CMAKE_CURRENT_SOURCE_DIR}/test_release_lto.cmake
)

add_test(
    NAME bng_cpp_action_errors
    COMMAND ${CMAKE_COMMAND}
        -DBNG_CPP_PATH=$<TARGET_FILE:bng_cpp>
        -DMODEL_PATH=${CMAKE_SOURCE_DIR}/tests/fixtures/issue_328_missing_net.bngl
        -P ${CMAKE_CURRENT_SOURCE_DIR}/test_bng_cpp_action_errors.cmake
)

add_test(
    NAME bng_cpp_physical_units_xml_fallback
    COMMAND ${CMAKE_COMMAND}
        -DBNG_CPP_PATH=$<TARGET_FILE:bng_cpp>
        -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/physical_units_xml_fallback
        -P ${CMAKE_CURRENT_SOURCE_DIR}/test_bng_cpp_physical_units_xml_fallback.cmake
)

add_test(
    NAME signaling_action_params
    COMMAND ${CMAKE_COMMAND}
        -DBNG_CPP_PATH=$<TARGET_FILE:bng_cpp>
        -P ${CMAKE_CURRENT_SOURCE_DIR}/test_signaling_action_params.cmake
)

add_test(
    NAME bng_cpp_setparameter_numeric_power
    COMMAND ${CMAKE_COMMAND}
        -DBNG_CPP_PATH=$<TARGET_FILE:bng_cpp>
        -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/setparameter_numeric_power
        -P ${CMAKE_CURRENT_SOURCE_DIR}/test_bng_cpp_setparameter_numeric.cmake
)

add_test(
    NAME bng_cpp_setparameter_identifier_spelling
    COMMAND ${CMAKE_COMMAND}
        -DBNG_CPP_PATH=$<TARGET_FILE:bng_cpp>
        -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/setparameter_identifier_spelling
        -P ${CMAKE_CURRENT_SOURCE_DIR}/test_bng_cpp_setparameter_identifier_spelling.cmake
)

add_test(
    NAME bng_cpp_expression_strictness
    COMMAND ${CMAKE_COMMAND}
        -DBNG_CPP_PATH=$<TARGET_FILE:bng_cpp>
        -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/expression_strictness
        -P ${CMAKE_CURRENT_SOURCE_DIR}/test_bng_cpp_expression_strictness.cmake
)

add_test(
    NAME bng_cpp_stop_if_initial_state
    COMMAND ${CMAKE_COMMAND}
        -DBNG_CPP_PATH=$<TARGET_FILE:bng_cpp>
        -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/stop_if_initial_state
        -P ${CMAKE_CURRENT_SOURCE_DIR}/test_bng_cpp_stop_if_initial_state.cmake
)

add_test(
    NAME bng_cpp_setparameter_language_boundary
    COMMAND ${CMAKE_COMMAND}
        -DBNG_CPP_PATH=$<TARGET_FILE:bng_cpp>
        -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/setparameter_language_boundary
        -P ${CMAKE_CURRENT_SOURCE_DIR}/test_bng_cpp_setparameter_language_boundary.cmake
)

add_test(
    NAME psa_issue_265_reaction_order_stress
    COMMAND ${CMAKE_COMMAND}
        -DBNG_CPP_PATH=$<TARGET_FILE:bng_cpp>
        -DFIXTURE_DIR=${CMAKE_SOURCE_DIR}/tests/fixtures/upstream_issues
        -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/issue_265_stress
        -P ${CMAKE_CURRENT_SOURCE_DIR}/test_psa_issue265_stress.cmake
)
set_tests_properties(psa_issue_265_reaction_order_stress PROPERTIES TIMEOUT 15)

add_executable(test_batch_runner test_batch_runner.cpp)
target_compile_definitions(test_batch_runner PRIVATE
    BNG_CPP_PATH="$<TARGET_FILE:bng_cpp>"
)
target_link_libraries(test_batch_runner PRIVATE Catch2::Catch2WithMain Catch2::Catch2)
add_dependencies(test_batch_runner bng_cpp)
catch_discover_tests(test_batch_runner)

# localfunc_test
add_executable(localfunc_test localfunc_test.cpp)
target_include_directories(localfunc_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/mocks
    ${sundials_SOURCE_DIR}/include
    ${sundials_BINARY_DIR}/include
)
target_link_libraries(localfunc_test PRIVATE
    Catch2::Catch2WithMain
    sundials_nvecserial_static
    sundials_cvode_static
)
catch_discover_tests(localfunc_test)

# test_run_network
add_executable(test_run_network test_run_network.cpp)
target_link_libraries(test_run_network PRIVATE Catch2::Catch2WithMain Catch2::Catch2)
catch_discover_tests(test_run_network)

# test_pla_simulator
add_executable(test_pla_simulator test_pla_simulator.cpp)
target_include_directories(test_pla_simulator PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/parser
    ${CMAKE_SOURCE_DIR}/cpp/parser/generated
    ${antlr4_runtime_SOURCE_DIR}/runtime/Cpp/runtime/src
    ${sundials_SOURCE_DIR}/include
    ${sundials_BINARY_DIR}/include
)
target_link_libraries(test_pla_simulator PRIVATE
    Catch2::Catch2WithMain
    Catch2::Catch2
    bng_engine
    bng_ast
    bng_core
    antlr4_static
)
catch_discover_tests(test_pla_simulator)

# test_psa_simulator
add_executable(test_psa_simulator test_psa_simulator.cpp)
target_link_libraries(test_psa_simulator PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bng_engine bng_ast)
catch_discover_tests(test_psa_simulator)

add_executable(test_catalytic_families test_catalytic_families.cpp)
target_link_libraries(test_catalytic_families PRIVATE Catch2::Catch2WithMain bng_engine)
catch_discover_tests(test_catalytic_families)

# test_ode_options
add_executable(test_ode_options test_ode_options.cpp)
target_include_directories(test_ode_options PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/parser
    ${CMAKE_SOURCE_DIR}/cpp/parser/generated
    ${antlr4_runtime_SOURCE_DIR}/runtime/Cpp/runtime/src
    ${sundials_SOURCE_DIR}/include
    ${sundials_BINARY_DIR}/include
)
target_link_libraries(test_ode_options PRIVATE
    Catch2::Catch2WithMain
    Catch2::Catch2
    bng_engine
    bng_ast
    antlr4_static
)
catch_discover_tests(test_ode_options)

# Reproduces BIOMD0000000451's singular-zero Hill Jacobian with a reduced,
# checked-in model while exercising BDF-to-Adams CVODE recovery.
add_executable(test_cvode_adams_fallback test_cvode_adams_fallback.cpp)
target_compile_definitions(test_cvode_adams_fallback PRIVATE
    BNG3_CVODE_ADAMS_FIXTURE_PATH="${CMAKE_SOURCE_DIR}/tests/fixtures/biomodels_0451_cvode_adams_restart.bngl"
)
target_link_libraries(test_cvode_adams_fallback PRIVATE
    Catch2::Catch2WithMain
    Catch2::Catch2
    bng_engine
    bng_ast
)
catch_discover_tests(test_cvode_adams_fallback)

# test_ode_function_index — invalidation regression tests for the per-model
# function index in OdeIntegrator (functionIndex_, zeroArgumentFunctionSet_,
# resultFunctionIndices_).
add_executable(test_ode_function_index test_ode_function_index.cpp)
target_include_directories(test_ode_function_index PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/parser
    ${CMAKE_SOURCE_DIR}/cpp/parser/generated
    ${antlr4_runtime_SOURCE_DIR}/runtime/Cpp/runtime/src
    ${sundials_SOURCE_DIR}/include
    ${sundials_BINARY_DIR}/include
)
target_link_libraries(test_ode_function_index PRIVATE
    Catch2::Catch2WithMain
    Catch2::Catch2
    bng_engine
    bng_ast
    antlr4_static
)
catch_discover_tests(test_ode_function_index)

# test_pk_rate_laws — Sat/MM/Hill rate-law lowering against closed-form PK/PD laws.
add_executable(test_pk_rate_laws test_pk_rate_laws.cpp)
target_include_directories(test_pk_rate_laws PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/parser
    ${CMAKE_SOURCE_DIR}/cpp/parser/generated
    ${antlr4_runtime_SOURCE_DIR}/runtime/Cpp/runtime/src
    ${sundials_SOURCE_DIR}/include
    ${sundials_BINARY_DIR}/include
)
target_link_libraries(test_pk_rate_laws PRIVATE
    Catch2::Catch2WithMain
    Catch2::Catch2
    bng_engine
    bng_ast
    antlr4_static
)
catch_discover_tests(test_pk_rate_laws)

# Batched-SSA GPU backend registry: selection, naming, and fail-closed lookup.
add_executable(test_gpu_batch_ssa_backend test_gpu_batch_ssa_backend.cpp)
target_link_libraries(test_gpu_batch_ssa_backend PRIVATE
    Catch2::Catch2WithMain
    Catch2::Catch2
    bng_engine
    bng_parser
    bng_nfnext
)
catch_discover_tests(test_gpu_batch_ssa_backend)

# test_batch_ssa_reproducibility — the multi-worker CPU batch pool must give
# the same ensemble for the same seed, including for a state-dependent rate
# law, which resolves its rate against an observable.
add_executable(test_batch_ssa_reproducibility test_batch_ssa_reproducibility.cpp)
target_compile_definitions(test_batch_ssa_reproducibility PRIVATE
    BNG3_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
target_include_directories(test_batch_ssa_reproducibility PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/parser
    ${CMAKE_SOURCE_DIR}/cpp/parser/generated
    ${antlr4_runtime_SOURCE_DIR}/runtime/Cpp/runtime/src
    ${sundials_SOURCE_DIR}/include
    ${sundials_BINARY_DIR}/include
)
target_link_libraries(test_batch_ssa_reproducibility PRIVATE
    Catch2::Catch2WithMain
    Catch2::Catch2
    bng_engine
    bng_ast
    antlr4_static
)
catch_discover_tests(test_batch_ssa_reproducibility)

# test_hybrid_model_generator
add_executable(test_hybrid_model_generator test_hybrid_model_generator.cpp)
target_link_libraries(test_hybrid_model_generator PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bng_engine bng_ast)
catch_discover_tests(test_hybrid_model_generator)

# test_network_generator
add_executable(test_network_generator test_network_generator.cpp)
target_include_directories(test_network_generator PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
)
target_link_libraries(test_network_generator PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bng_engine bng_ast)
catch_discover_tests(test_network_generator)

# test_node_operator
add_executable(test_node_operator test_node_operator.cpp)
target_include_directories(test_node_operator PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/core
)
target_link_libraries(test_node_operator PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bng_core)
catch_discover_tests(test_node_operator)

# test_expression_evaluator
add_executable(test_expression_evaluator test_expression_evaluator.cpp)
target_include_directories(test_expression_evaluator PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
)
target_link_libraries(test_expression_evaluator PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bng_ast bng_parser)
catch_discover_tests(test_expression_evaluator)

# test_observable_counting — BNG2 CountAll/CountUnique observable modes
add_executable(test_observable_counting test_observable_counting.cpp)
target_include_directories(test_observable_counting PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/parser
    ${CMAKE_SOURCE_DIR}/cpp/parser/generated
    ${antlr4_runtime_SOURCE_DIR}/runtime/Cpp/runtime/src
)
target_link_libraries(test_observable_counting PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bng_engine bng_parser bng_compile bng_core)
catch_discover_tests(test_observable_counting)

# test_signaling_rate_laws — rate-law spellings a phosphorylation pair hits
add_executable(test_signaling_rate_laws test_signaling_rate_laws.cpp)
target_include_directories(test_signaling_rate_laws PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/parser
    ${CMAKE_SOURCE_DIR}/cpp/parser/generated
    ${antlr4_runtime_SOURCE_DIR}/runtime/Cpp/runtime/src
)
target_link_libraries(test_signaling_rate_laws PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bng_parser bng_ast)
catch_discover_tests(test_signaling_rate_laws)

# test_model_options — setOption validation against the BNG2 oracle
add_executable(test_model_options test_model_options.cpp)
target_include_directories(test_model_options PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
)
target_link_libraries(test_model_options PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bng_ast)
catch_discover_tests(test_model_options)

# test_units
add_executable(test_units test_units.cpp)
target_include_directories(test_units PRIVATE ${CMAKE_SOURCE_DIR}/cpp)
target_link_libraries(test_units PRIVATE Catch2::Catch2WithMain Catch2::Catch2 bng_units)
catch_discover_tests(test_units)

# test_parser_units
add_executable(test_parser_units test_parser_units.cpp)
target_include_directories(test_parser_units PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/parser
    ${CMAKE_SOURCE_DIR}/cpp/parser/generated
    ${antlr4_runtime_SOURCE_DIR}/runtime/Cpp/runtime/src
)
target_link_libraries(test_parser_units PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bng_parser bng_compile bng_engine)
catch_discover_tests(test_parser_units)

# SBML Core and SBML-Multi share the same unit definitions and attributes.
add_executable(test_dae_ida test_dae_ida.cpp)
target_include_directories(test_dae_ida PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/parser
    ${CMAKE_SOURCE_DIR}/cpp/parser/generated
    ${antlr4_runtime_SOURCE_DIR}/runtime/Cpp/runtime/src
)
target_link_libraries(test_dae_ida PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bng_engine)
catch_discover_tests(test_dae_ida)

add_executable(test_sbml_units test_sbml_units.cpp)
target_include_directories(test_sbml_units PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/parser
    ${CMAKE_SOURCE_DIR}/cpp/parser/generated
    ${antlr4_runtime_SOURCE_DIR}/runtime/Cpp/runtime/src
)
target_link_libraries(test_sbml_units PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bng_engine nfsim_core)
catch_discover_tests(test_sbml_units)

# test_reaction_rule_expansion
add_executable(test_reaction_rule_expansion test_reaction_rule_expansion.cpp)
target_include_directories(test_reaction_rule_expansion PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/parser
    ${CMAKE_SOURCE_DIR}/cpp/parser/generated
    ${antlr4_runtime_SOURCE_DIR}/runtime/Cpp/runtime/src
)
target_link_libraries(test_reaction_rule_expansion PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bng_engine bng_ast)
catch_discover_tests(test_reaction_rule_expansion)

# test_symbol_table
add_executable(test_symbol_table test_symbol_table.cpp)
target_include_directories(test_symbol_table PRIVATE ${CMAKE_SOURCE_DIR}/cpp)
target_link_libraries(test_symbol_table PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bng_compile bng_ast)
catch_discover_tests(test_symbol_table)

# test_hnauty
add_executable(test_hnauty test_hnauty.cpp)
target_compile_definitions(test_hnauty PRIVATE
    BNG3_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
target_include_directories(test_hnauty PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/parser
    ${CMAKE_SOURCE_DIR}/cpp/parser/generated
    ${antlr4_runtime_SOURCE_DIR}/runtime/Cpp/runtime/src
)
target_link_libraries(test_hnauty PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bng_engine bng_ast nfsim_core)
catch_discover_tests(test_hnauty)

# test_graph_identity_contract
add_executable(test_graph_identity_contract test_graph_identity_contract.cpp)
target_include_directories(test_graph_identity_contract PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/core
    ${CMAKE_SOURCE_DIR}/cpp/parser
    ${CMAKE_SOURCE_DIR}/cpp/parser/generated
    ${antlr4_runtime_SOURCE_DIR}/runtime/Cpp/runtime/src
)
target_link_libraries(test_graph_identity_contract PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bng_engine bng_ast nfsim_core)
catch_discover_tests(test_graph_identity_contract)

# test_ullmann
add_executable(test_ullmann test_ullmann.cpp)
target_include_directories(test_ullmann PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/parser
    ${CMAKE_SOURCE_DIR}/cpp/parser/generated
    ${antlr4_runtime_SOURCE_DIR}/runtime/Cpp/runtime/src
)
target_link_libraries(test_ullmann PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bng_engine bng_ast)
catch_discover_tests(test_ullmann)

# test_compartment_transport
add_executable(test_compartment_transport test_compartment_transport.cpp)
target_include_directories(test_compartment_transport PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/parser
    ${CMAKE_SOURCE_DIR}/cpp/parser/generated
    ${antlr4_runtime_SOURCE_DIR}/runtime/Cpp/runtime/src
)
target_link_libraries(test_compartment_transport PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bng_engine bng_ast)
catch_discover_tests(test_compartment_transport)

# test_nfsim_ast_adapter
add_executable(test_nfsim_ast_adapter test_nfsim_ast_adapter.cpp)
target_include_directories(test_nfsim_ast_adapter PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/nfsim
    ${CMAKE_SOURCE_DIR}/cpp/nfsim/NFcore
    ${CMAKE_SOURCE_DIR}/cpp/nfsim/NFinput
)
target_link_libraries(test_nfsim_ast_adapter PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2
    bionetgen_core
    # ReactionRule's local-observable fingerprinting reaches parser symbols
    # through bng_ast. Repeat the parser archive after the aggregate target so
    # GNU ld resolves the static-archive cycle on this test target.
    bng_parser)
catch_discover_tests(test_nfsim_ast_adapter)

# test_nfcore2_parity
add_executable(test_nfcore2_parity test_nfcore2_parity.cpp)
target_include_directories(test_nfcore2_parity PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/nfsim
    ${CMAKE_SOURCE_DIR}/cpp/nfsim/NFcore
    ${CMAKE_SOURCE_DIR}/cpp/nfsim/NFinput
    ${CMAKE_SOURCE_DIR}/legacy/nfcore2
)
target_compile_definitions(test_nfcore2_parity PRIVATE BNG_NFCORE2_PROTOTYPE)
target_link_libraries(test_nfcore2_parity PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2
    bionetgen_core
    bng_nfcore2
    bng_parser)
catch_discover_tests(test_nfcore2_parity)

# test_nfsim_reactant_tree
add_executable(test_nfsim_reactant_tree test_nfsim_reactant_tree.cpp)
target_include_directories(test_nfsim_reactant_tree PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/nfsim
    ${CMAKE_SOURCE_DIR}/cpp/nfsim/NFcore
    ${CMAKE_SOURCE_DIR}/cpp/nfsim/NFinput
)
target_link_libraries(test_nfsim_reactant_tree PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2
    bionetgen_core
    bng_parser)
catch_discover_tests(test_nfsim_reactant_tree)

# test_nfsim_profile
add_executable(test_nfsim_profile test_nfsim_profile.cpp)
target_include_directories(test_nfsim_profile PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/nfsim
)
target_link_libraries(test_nfsim_profile PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2
    nfsim_core)
catch_discover_tests(test_nfsim_profile)

# test_sbml_reader
add_executable(test_sbml_reader test_sbml_reader.cpp)
target_include_directories(test_sbml_reader PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/nfsim
    ${CMAKE_SOURCE_DIR}/cpp/nfsim/NFinput
    ${CMAKE_SOURCE_DIR}/cpp/nfsim/NFinput/TinyXML
)
target_compile_definitions(test_sbml_reader PRIVATE
    BNG3_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
target_link_libraries(test_sbml_reader PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bionetgen_core)
catch_discover_tests(test_sbml_reader)

# test_sbml_delay_writer — SBML Level 3 Version 2 delay/rateOf csymbols
add_executable(test_sbml_delay_writer test_sbml_delay_writer.cpp)
target_include_directories(test_sbml_delay_writer PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/nfsim
    ${CMAKE_SOURCE_DIR}/cpp/nfsim/NFinput
    ${CMAKE_SOURCE_DIR}/cpp/nfsim/NFinput/TinyXML
)
target_link_libraries(test_sbml_delay_writer PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bionetgen_core)
catch_discover_tests(test_sbml_delay_writer)

add_executable(test_delayed_reactions test_delayed_reactions.cpp)
target_include_directories(test_delayed_reactions PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/nfsim
    ${CMAKE_SOURCE_DIR}/cpp/nfsim/NFinput
    ${CMAKE_SOURCE_DIR}/cpp/nfsim/NFinput/TinyXML
)
target_link_libraries(test_delayed_reactions PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bionetgen_core)
catch_discover_tests(test_delayed_reactions)

# test_total_rate_capability — one owner for the TotalRate capability
add_executable(test_total_rate_capability test_total_rate_capability.cpp)
target_include_directories(test_total_rate_capability PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/nfsim
    ${CMAKE_SOURCE_DIR}/cpp/nfsim/NFinput
    ${CMAKE_SOURCE_DIR}/cpp/nfsim/NFinput/TinyXML
)
target_link_libraries(test_total_rate_capability PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bionetgen_core)
catch_discover_tests(test_total_rate_capability)

add_executable(test_finite_backend test_finite_backend.cpp)
target_include_directories(test_finite_backend PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/parser
    ${CMAKE_SOURCE_DIR}/cpp/parser/generated
    ${antlr4_runtime_SOURCE_DIR}/runtime/Cpp/runtime/src
    ${sundials_SOURCE_DIR}/include
    ${sundials_BINARY_DIR}/include
)
target_link_libraries(test_finite_backend PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bng_finite_backend bng_engine bng_ast nfsim_core)
catch_discover_tests(test_finite_backend)

if(BUILD_BNGSIM_ADAPTER)
    add_executable(test_bngsim_adapter test_bngsim_adapter.cpp)
    target_include_directories(test_bngsim_adapter PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp
        ${BNGSIM_INCLUDE_DIR}
    )
    target_link_libraries(test_bngsim_adapter PRIVATE
        Catch2::Catch2WithMain Catch2::Catch2 bng_engine)
    catch_discover_tests(test_bngsim_adapter)
endif()

# Byte format of the .gdat/.cdat numeric output loop (OdeIntegrator::writeOutputFiles)
add_executable(test_gdat_output_format test_gdat_output_format.cpp)
target_include_directories(test_gdat_output_format PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/parser
    ${CMAKE_SOURCE_DIR}/cpp/parser/generated
    ${antlr4_runtime_SOURCE_DIR}/runtime/Cpp/runtime/src
    ${sundials_SOURCE_DIR}/include
    ${sundials_BINARY_DIR}/include
)
target_link_libraries(test_gdat_output_format PRIVATE
    Catch2::Catch2WithMain
    Catch2::Catch2
    bng_engine
    bng_ast
    antlr4_static
)
catch_discover_tests(test_gdat_output_format)

# test_correctness_regressions — four independently-fixed defects
add_executable(test_correctness_regressions test_correctness_regressions.cpp)
target_include_directories(test_correctness_regressions PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
)
target_link_libraries(test_correctness_regressions PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bng_engine bng_ast bng_parser bng_compile)
catch_discover_tests(test_correctness_regressions)

# test_node_label_parity — NodeType/EntityType/BondType label construction must
# stay byte-identical to the historical stringstream-based construction.
add_executable(test_node_label_parity test_node_label_parity.cpp)
target_include_directories(test_node_label_parity PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/core
)
target_link_libraries(test_node_label_parity PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bng_core)
catch_discover_tests(test_node_label_parity)

# test_xml_writer — BNG2-parity regressions for XmlWriter reaction-rule
# deletion, observable quantifiers, bond-swap operation order, and
# zero-order synthesis bonds (report slice: XmlWriter).
add_executable(test_xml_writer test_xml_writer.cpp)
target_include_directories(test_xml_writer PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
)
target_link_libraries(test_xml_writer PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bng_engine bng_ast bng_parser bng_compile)
catch_discover_tests(test_xml_writer)

add_executable(test_math_audit_round5 test_math_audit_round5.cpp)
target_include_directories(test_math_audit_round5 PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/nfsim
    ${CMAKE_SOURCE_DIR}/cpp/nfsim/NFinput
    ${CMAKE_SOURCE_DIR}/cpp/nfsim/NFinput/TinyXML
    ${CMAKE_SOURCE_DIR}/cpp/nfnext/include
)
target_link_libraries(test_math_audit_round5 PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bionetgen_core)
catch_discover_tests(test_math_audit_round5)

add_executable(test_in_memory_action_executor test_in_memory_action_executor.cpp)
target_include_directories(test_in_memory_action_executor PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/parser
    ${CMAKE_SOURCE_DIR}/cpp/parser/generated
    ${antlr4_runtime_SOURCE_DIR}/runtime/Cpp/runtime/src
)
target_link_libraries(test_in_memory_action_executor PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bionetgen_core antlr4_static)
catch_discover_tests(test_in_memory_action_executor)

# test_analysis_interchange — PR-B4 interchange writers/readers & scientific analyzers
add_executable(test_analysis_interchange test_analysis_interchange.cpp test_analysis_math.cpp)
target_include_directories(test_analysis_interchange PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/nfsim/NFinput/TinyXML
)
target_link_libraries(test_analysis_interchange PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bng_analysis bng_engine bng_ast bng_parser bng_compile bng_tinyxml)
catch_discover_tests(test_analysis_interchange)

add_executable(test_delay_support test_delay_support.cpp)
target_include_directories(test_delay_support PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
)
target_link_libraries(test_delay_support PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2)
catch_discover_tests(test_delay_support)

# test_atomizer_stage1 — Pure-C++20 SBML Stage 1 IR / comp flattener / archive tests
add_executable(test_atomizer_stage1 test_atomizer_stage1.cpp)
target_include_directories(test_atomizer_stage1 PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp
)
target_link_libraries(test_atomizer_stage1 PRIVATE
    Catch2::Catch2WithMain Catch2::Catch2 bng_atomizer)
add_test(NAME atomizer_stage1 COMMAND test_atomizer_stage1)
catch_discover_tests(test_atomizer_stage1)
