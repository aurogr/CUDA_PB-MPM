# Checks that an mpm_run output directory (DIR) has the expected files.
foreach(f manifest.json scene.toml metrics.csv snapshots/frame_000000.ply snapshots/frame_000002.ply)
    if(NOT EXISTS ${DIR}/${f})
        message(FATAL_ERROR "missing ${DIR}/${f}")
    endif()
endforeach()

file(READ ${DIR}/manifest.json manifest)
if(NOT manifest MATCHES "\"status\": \"completed\"")
    message(FATAL_ERROR "manifest.json does not report a completed run")
endif()

# Header plus one row per 5 ms (metrics_interval) over 50 ms, plus the initial row.
file(STRINGS ${DIR}/metrics.csv rows)
list(LENGTH rows count)
if(NOT count EQUAL 12)
    message(FATAL_ERROR "metrics.csv has ${count} lines, expected 12")
endif()
