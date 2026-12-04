#pragma once

// Plain parameter structs shared by host and device code. All values are in SI units
// (docs/CONVENTIONS.md).

#include <cstdint>

namespace mpm {

enum class SolverType : int32_t {
    Pbmpm, // position-based MPM (Lewin et al. 2024)
    Mls,   // explicit MLS-MPM (Hu et al. 2018)
};

enum class MaterialModel : int32_t {
    Water = 0,          // fluid: PB-MPM volume constraint, or weakly compressible EOS (bulk modulus)
    Snow = 1,           // fixed corotated elasticity + Stomakhin plasticity and hardening
    Elastic = 2,        // PB-MPM only: shape/volume constraint blend (no energy)
    FixedCorotated = 3, // hyperelastic (E, nu)
    NeoHookean = 4,     // hyperelastic (E, nu)
};

// Names as written in scene files.
constexpr const char* solverName(SolverType solver)
{
    switch (solver) {
    case SolverType::Pbmpm: return "pbmpm";
    case SolverType::Mls: return "mls";
    }
    return "?";
}

constexpr const char* modelName(MaterialModel model)
{
    switch (model) {
    case MaterialModel::Water: return "water";
    case MaterialModel::Snow: return "snow";
    case MaterialModel::Elastic: return "elastic";
    case MaterialModel::FixedCorotated: return "fixed_corotated";
    case MaterialModel::NeoHookean: return "neo_hookean";
    }
    return "?";
}

// Which solvers implement which models. Physical models (water, snow, the hyperelastic
// ones) belong to every family in principle; PB-MPM implements only the constraints of the
// original paper so far, and a position-based form of the hyperelastic models is the
// XPB-MPM work (docs/SOLVERS.md).
constexpr bool solverSupports(SolverType solver, MaterialModel model)
{
    switch (solver) {
    case SolverType::Pbmpm:
        return model == MaterialModel::Water || model == MaterialModel::Snow || model == MaterialModel::Elastic;
    case SolverType::Mls: return model != MaterialModel::Elastic;
    }
    return false;
}

struct MaterialParams {
    MaterialModel model = MaterialModel::Elastic;
    float density = 1000.0f; // kg/m^3

    // Physical parameters, used by every solver that models the material physically.
    float youngsModulus = 1e5f; // Pa (snow, fixed corotated, Neo-Hookean)
    float poissonRatio = 0.3f;  // (snow, fixed corotated, Neo-Hookean)
    float bulkModulus = 1e5f;   // Pa (water in force-based solvers)

    // Snow plasticity (Stomakhin et al. 2013), all solvers: yield limits on the singular
    // values of F and hardening coefficient.
    float critCompression = 0.025f;
    float critStretch = 0.025f;
    float hardening = 10.0f;

    // PB-MPM constraint parameters.
    float relaxation = 1.0f;      // constraint relaxation (all models)
    float viscosity = 0.0f;       // water: fraction of the deviatoric displacement removed
    float maxRelaxation = 1.0f;   // snow: upper bound of relaxation * hardening
    float elasticityRatio = 0.9f; // elastic: shape (1) vs volume (0) preservation target
};

inline constexpr int kMaxMaterials = 16;

struct MaterialTable {
    MaterialParams entries[kMaxMaterials];
    int count = 0;
};

struct SimParams {
    int dim = 3;
    SolverType solver = SolverType::Pbmpm;
    // Grid cells per axis; the grid has cells + 1 nodes per axis. cells[2] is unused in 2D.
    int cells[3] = {50, 25, 25};
    float dx = 0.04f;                        // m
    float gravity[3] = {0.0f, -9.81f, 0.0f}; // m/s^2
    float dt = 1e-3f;                        // s
    int solverIterations = 6;                // PB-MPM constraint iterations per step
    int maxParticles = 300000;
    // Grid nodes with less mass are treated as empty (kg). <= 0 selects 1e-5 of the mass of
    // a full cell of water.
    float gridMassThreshold = 0.0f;
    // Accumulate particle-to-grid transfers in fixed point so results do not depend on the
    // order of atomic additions: bitwise reproducible runs at a small cost.
    bool deterministic = false;
    // Time each solver phase with CUDA events (adds a synchronisation per step).
    bool profile = false;
    // Reorder particles by grid cell every this many steps (0: never). Sorted particles make
    // P2G much cheaper (fewer, less contended atomics); results do not depend on it, bit for
    // bit in deterministic mode.
    int sortInterval = 8;
};

} // namespace mpm
