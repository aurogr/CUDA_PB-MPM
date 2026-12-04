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

# Energy-based solvers fill the elastic_energy column (6th); PB-MPM leaves it empty.
list(GET rows 0 header_row)
list(GET rows 1 first_row)
string(REPLACE "," ";" header_cols "${header_row}")
list(GET header_cols 5 col)
if(NOT col STREQUAL "elastic_energy")
    message(FATAL_ERROR "metrics.csv column 6 is '${col}', expected elastic_energy")
endif()
string(REPLACE "," ";" first_cols "${first_row}")
list(GET first_cols 5 elastic)
if(EXPECT_ELASTIC AND "${elastic}" STREQUAL "")
    message(FATAL_ERROR "elastic_energy is empty for an energy-based solver")
elseif(NOT EXPECT_ELASTIC AND NOT "${elastic}" STREQUAL "")
    message(FATAL_ERROR "elastic_energy is '${elastic}' for PB-MPM, expected empty")
endif()
