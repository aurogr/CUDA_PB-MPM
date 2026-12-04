# Checks that the viewer wrote a screenshot with content in it: an empty frame (background
# only) compresses to a few kilobytes, a rendered scene to tens of kilobytes.
#   cmake -DFILE=<png> -P check_screenshot.cmake
if(NOT EXISTS "${FILE}")
    message(FATAL_ERROR "missing screenshot ${FILE}")
endif()
file(SIZE "${FILE}" bytes)
if(bytes LESS 20000)
    message(FATAL_ERROR "${FILE} is only ${bytes} bytes: nothing was rendered?")
endif()
