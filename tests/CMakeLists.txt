find_package(Catch2 3 REQUIRED CONFIG)
include(Catch)

add_executable(mpm_tests
    test_constitutive.cpp
    test_legacy_scenes.cpp
    test_math.cpp
    test_mls.cpp
    test_runs.cpp
    test_scene.cpp
)
target_compile_definitions(mpm_tests PRIVATE MPM_SCENES_DIR="${PROJECT_SOURCE_DIR}/scenes")
target_link_libraries(mpm_tests PRIVATE
    mpm::scene
    mpm::io
    mpm::core
    mpm::options
    Catch2::Catch2WithMain
)

catch_discover_tests(mpm_tests)

# End-to-end: the runner produces its outputs for a short run.
set(MPM_TEST_RUN_DIR ${PROJECT_BINARY_DIR}/test_runs/elastic_drop_2d)
add_test(NAME mpm_run.elastic_drop_2d
    COMMAND mpm_run ${PROJECT_SOURCE_DIR}/scenes/elastic_drop_2d.toml
            --out ${MPM_TEST_RUN_DIR} --end-time 0.05 --snapshot-interval 0.025 --quiet)
add_test(NAME mpm_run.outputs
    COMMAND ${CMAKE_COMMAND} -DDIR=${MPM_TEST_RUN_DIR} -P ${CMAKE_CURRENT_SOURCE_DIR}/check_run_outputs.cmake)
set_tests_properties(mpm_run.outputs PROPERTIES DEPENDS mpm_run.elastic_drop_2d)

# The explicit solver through the runner, with the elastic energy column filled in.
set(MPM_TEST_MLS_DIR ${PROJECT_BINARY_DIR}/test_runs/neohookean_drop_2d)
add_test(NAME mpm_run.neohookean_drop_2d
    COMMAND mpm_run ${PROJECT_SOURCE_DIR}/scenes/neohookean_drop_2d.toml
            --out ${MPM_TEST_MLS_DIR} --end-time 0.05 --snapshot-interval 0.025 --quiet)
add_test(NAME mpm_run.mls_outputs
    COMMAND ${CMAKE_COMMAND} -DDIR=${MPM_TEST_MLS_DIR} -DEXPECT_ELASTIC=ON -P ${CMAKE_CURRENT_SOURCE_DIR}/check_run_outputs.cmake)
set_tests_properties(mpm_run.mls_outputs PROPERTIES DEPENDS mpm_run.neohookean_drop_2d)
