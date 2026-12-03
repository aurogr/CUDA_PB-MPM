find_package(Catch2 3 REQUIRED CONFIG)
include(Catch)

add_executable(mpm_tests
    test_math.cpp
)
target_link_libraries(mpm_tests PRIVATE
    mpm::core
    mpm::options
    Catch2::Catch2WithMain
)

catch_discover_tests(mpm_tests)
