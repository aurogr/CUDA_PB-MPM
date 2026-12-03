find_package(Catch2 3 REQUIRED CONFIG)
include(Catch)

add_executable(mpm_tests
    test_math.cpp
    test_legacy_scenes.cpp
)
target_link_libraries(mpm_tests PRIVATE
    mpm::scenes
    mpm::core
    mpm::options
    Catch2::Catch2WithMain
)

catch_discover_tests(mpm_tests)
