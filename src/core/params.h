#pragma once

// Plain parameter structs shared by host and device code. All values are in SI units
// (docs/CONVENTIONS.md).

#include <cstdint>

namespace mpm {

// Values match the material ids the legacy launcher sends.
enum class MaterialModel : int32_t {
    Water = 0,
    Snow = 1,
    Elastic = 2,
};

struct MaterialParams {
    MaterialModel model = MaterialModel::Elastic;
    float density = 1000.0f; // kg/m^3

    // PB-MPM constraint relaxation (all models).
    float relaxation = 1.0f;
    // Water: fraction of the deviatoric displacement removed per iteration.
    float viscosity = 0.0f;
    // Snow (Stomakhin et al. 2013): yield limits and hardening coefficient.
    float critCompression = 0.025f;
    float critStretch = 0.025f;
    float hardening = 10.0f;
    // Snow: upper bound of relaxation * hardening.
    float maxRelaxation = 1.0f;
    // Elastic: blend between shape (1) and volume (0) preservation targets.
    float elasticityRatio = 0.9f;
};

inline constexpr int kMaxMaterials = 16;

struct MaterialTable {
    MaterialParams entries[kMaxMaterials];
    int count = 0;
};

struct SimParams {
    int dim = 3;
    // Grid cells per axis; the grid has cells + 1 nodes per axis. cells[2] is unused in 2D.
    int cells[3] = {50, 25, 25};
    float dx = 0.04f;                    // m
    float gravity[3] = {0.0f, -9.81f, 0.0f}; // m/s^2
    float dt = 1e-3f;                    // s
    int solverIterations = 6;
    int maxParticles = 300000;
    // Grid nodes with less mass are treated as empty (kg). <= 0 selects 1e-5 of the mass of
    // a full cell of water.
    float gridMassThreshold = 0.0f;
    // Accumulate particle-to-grid transfers in fixed point so results do not depend on the
    // order of atomic additions: bitwise reproducible runs at a small cost.
    bool deterministic = false;
    // Time each solver phase with CUDA events (adds a synchronisation per step).
    bool profile = false;
};

} // namespace mpm
