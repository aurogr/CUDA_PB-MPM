# Runs mpm_run on an explicit scene with a time step far above the stability limit and
# checks that the run stops with exit code 3 and status "diverged" in the manifest.
#   cmake -DMPM_RUN=<exe> -DSCENE=<toml> -DDIR=<out> -P check_divergence.cmake
file(REMOVE_RECURSE "${DIR}")
execute_process(
    COMMAND "${MPM_RUN}" "${SCENE}" --out "${DIR}" --quiet --set simulation.dt=0.02 --end-time 2
    RESULT_VARIABLE code
    ERROR_VARIABLE err)
if(NOT code EQUAL 3)
    message(FATAL_ERROR "expected exit code 3 (diverged), got ${code}: ${err}")
endif()
file(READ "${DIR}/manifest.json" manifest)
string(JSON status GET "${manifest}" status)
if(NOT status STREQUAL "diverged")
    message(FATAL_ERROR "manifest status is '${status}', expected 'diverged'")
endif()
string(JSON step GET "${manifest}" diverged_at step)
message(STATUS "diverged at step ${step}")
