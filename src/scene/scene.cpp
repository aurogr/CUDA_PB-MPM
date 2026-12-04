#include "scene/scene.h"

#include <toml++/toml.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <set>
#include <sstream>

#include "core/constitutive/hyperelastic.h"
#include "core/sampling.h"

namespace mpm::scene {
namespace {

constexpr float kDegToRad = 3.14159265358979f / 180.0f;
// Fraction of a cell an elastic wave may cross per explicit step. Measured on
// neohookean_drop_3d: stable up to 1.1 dx / c, blows up at 1.5 dx / c.
constexpr float kExplicitCfl = 1.0f;

[[noreturn]] void fail(const std::string& path, const std::string& message)
{
    throw SceneError(path + ": " + message);
}

// Reads the keys of one TOML table and reports keys that were never read, so typos in
// scene files fail loudly instead of being ignored.
class Reader {
public:
    Reader(const toml::table& table, std::string path) : table_(table), path_(std::move(path)) {}

    bool has(std::string_view key) const { return table_.contains(key); }

    double number(std::string_view key, double fallback) { return number(key, &fallback); }
    double number(std::string_view key) { return number(key, nullptr); }

    int64_t integer(std::string_view key, int64_t fallback)
    {
        const toml::node* n = take(key);
        if (!n) return fallback;
        if (!n->is_integer()) fail(where(key), "expected an integer");
        return *n->value<int64_t>();
    }

    bool boolean(std::string_view key, bool fallback)
    {
        const toml::node* n = take(key);
        if (!n) return fallback;
        if (!n->is_boolean()) fail(where(key), "expected true or false");
        return *n->value<bool>();
    }

    std::string string(std::string_view key, const std::string& fallback) { return string(key, &fallback); }
    std::string string(std::string_view key) { return string(key, nullptr); }

    // A vector with exactly `dim` components (unused components stay zero).
    Float3 vec(std::string_view key, int dim, const Float3& fallback) { return vec(key, dim, &fallback); }
    Float3 vec(std::string_view key, int dim) { return vec(key, dim, nullptr); }

    std::vector<int64_t> integers(std::string_view key, size_t count)
    {
        const toml::node* n = take(key);
        if (!n) fail(where(key), "missing");
        const toml::array* a = n->as_array();
        if (!a || a->size() != count) fail(where(key), "expected an array of " + std::to_string(count) + " integers");
        std::vector<int64_t> out;
        for (const toml::node& e : *a) {
            if (!e.is_integer()) fail(where(key), "expected integers");
            out.push_back(*e.value<int64_t>());
        }
        return out;
    }

    const toml::table* table(std::string_view key)
    {
        const toml::node* n = take(key);
        if (!n) return nullptr;
        if (!n->is_table()) fail(where(key), "expected a table");
        return n->as_table();
    }

    const toml::array* tables(std::string_view key)
    {
        const toml::node* n = take(key);
        if (!n) return nullptr;
        const toml::array* a = n->as_array();
        if (!a || !a->is_array_of_tables()) fail(where(key), "expected an array of tables ([[" + std::string(key) + "]])");
        return a;
    }

    void finish() const
    {
        for (auto&& [key, value] : table_)
            if (!used_.count(std::string(key.str()))) fail(where(key.str()), "unknown key");
    }

    std::string where(std::string_view key) const { return path_.empty() ? std::string(key) : path_ + "." + std::string(key); }

private:
    const toml::node* take(std::string_view key)
    {
        used_.insert(std::string(key));
        return table_.get(key);
    }

    double number(std::string_view key, const double* fallback)
    {
        const toml::node* n = take(key);
        if (!n) {
            if (!fallback) fail(where(key), "missing");
            return *fallback;
        }
        if (!n->is_number()) fail(where(key), "expected a number");
        return *n->value<double>();
    }

    std::string string(std::string_view key, const std::string* fallback)
    {
        const toml::node* n = take(key);
        if (!n) {
            if (!fallback) fail(where(key), "missing");
            return *fallback;
        }
        if (!n->is_string()) fail(where(key), "expected a string");
        return *n->value<std::string>();
    }

    Float3 vec(std::string_view key, int dim, const Float3* fallback)
    {
        const toml::node* n = take(key);
        if (!n) {
            if (!fallback) fail(where(key), "missing");
            return *fallback;
        }
        const toml::array* a = n->as_array();
        if (!a || static_cast<int>(a->size()) != dim)
            fail(where(key), "expected an array of " + std::to_string(dim) + " numbers");
        Float3 out{};
        for (int i = 0; i < dim; ++i) {
            const toml::node* e = a->get(i);
            if (!e->is_number()) fail(where(key), "expected numbers");
            out[i] = static_cast<float>(*e->value<double>());
        }
        return out;
    }

    const toml::table& table_;
    std::string path_;
    std::set<std::string> used_;
};

// --- Overrides ---

std::string trim(std::string_view s)
{
    size_t b = s.find_first_not_of(" \t");
    size_t e = s.find_last_not_of(" \t");
    return b == std::string_view::npos ? std::string() : std::string(s.substr(b, e - b + 1));
}

bool isIndex(const std::string& s)
{
    return !s.empty() && s.find_first_not_of("0123456789") == std::string::npos;
}

// Finds the child of an array of tables by position or by its "name" key.
toml::node* arrayChild(toml::array& array, const std::string& segment, const std::string& path)
{
    if (isIndex(segment)) {
        size_t i = std::stoul(segment);
        if (i >= array.size()) fail(path, "index out of range");
        return array.get(i);
    }
    for (toml::node& e : array)
        if (const toml::table* t = e.as_table())
            if (auto name = t->get_as<std::string>("name"); name && name->get() == segment) return &e;
    fail(path, "no element named '" + segment + "'");
}

void applyOverride(toml::table& root, const std::string& spec)
{
    size_t eq = spec.find('=');
    if (eq == std::string::npos) throw SceneError("override '" + spec + "': expected key=value");
    const std::string path = trim(std::string_view(spec).substr(0, eq));
    const std::string valueText = trim(std::string_view(spec).substr(eq + 1));

    std::vector<std::string> segments;
    std::stringstream ss(path);
    for (std::string seg; std::getline(ss, seg, '.');) segments.push_back(seg);
    if (segments.empty() || path.empty()) throw SceneError("override '" + spec + "': empty key");

    toml::node* current = &root;
    std::string walked;
    for (size_t i = 0; i + 1 < segments.size(); ++i) {
        const std::string& seg = segments[i];
        walked += (walked.empty() ? "" : ".") + seg;
        if (toml::table* t = current->as_table()) {
            if (!t->contains(seg)) t->insert(seg, toml::table{});
            current = t->get(seg);
        } else if (toml::array* a = current->as_array()) {
            current = arrayChild(*a, seg, "override " + walked);
        } else {
            fail("override " + walked, "is not a table");
        }
    }
    toml::table* parent = current->as_table();
    if (!parent) fail("override " + path, "parent is not a table");

    // Parse the value as TOML; anything that is not valid TOML is taken as a string.
    toml::table parsed;
    try {
        parsed = toml::parse("v = " + valueText);
    } catch (const toml::parse_error&) {
        parsed = toml::table{{"v", valueText}};
    }
    parsed.get("v")->visit([&](auto&& v) { parent->insert_or_assign(segments.back(), v); });
}

// --- Section parsers ---

MaterialModel parseModel(const std::string& s, const std::string& path)
{
    if (s == "water") return MaterialModel::Water;
    if (s == "snow") return MaterialModel::Snow;
    if (s == "elastic") return MaterialModel::Elastic;
    if (s == "fixed_corotated") return MaterialModel::FixedCorotated;
    if (s == "neo_hookean") return MaterialModel::NeoHookean;
    fail(path, "unknown model '" + s + "' (expected water, snow, elastic, fixed_corotated or neo_hookean)");
}

void parseSimulation(Reader& r, SceneDesc& scene)
{
    SimParams& sim = scene.sim;
    sim.dim = static_cast<int>(r.integer("dim", 3));
    if (sim.dim != 2 && sim.dim != 3) fail(r.where("dim"), "must be 2 or 3");
    sim.dx = static_cast<float>(r.number("dx"));
    if (sim.dx <= 0.0f) fail(r.where("dx"), "must be positive");
    // The grid is given either in cells or as a domain size in metres; the latter keeps the
    // domain fixed when a resolution sweep overrides dx.
    if (r.has("cells") == r.has("domain")) fail(r.where("cells"), "give either cells or domain (not both)");
    if (r.has("cells")) {
        std::vector<int64_t> cells = r.integers("cells", sim.dim);
        for (int i = 0; i < 3; ++i) sim.cells[i] = i < sim.dim ? static_cast<int>(cells[i]) : 0;
    } else {
        const Float3 domain = r.vec("domain", sim.dim);
        for (int i = 0; i < 3; ++i) {
            if (i >= sim.dim) {
                sim.cells[i] = 0;
                continue;
            }
            const double n = domain[i] / sim.dx;
            sim.cells[i] = static_cast<int>(std::lround(n));
            if (std::fabs(n - sim.cells[i]) > 1e-3)
                fail(r.where("domain"), "must be a whole number of cells (dx = " + std::to_string(sim.dx) + ")");
        }
    }
    for (int i = 0; i < sim.dim; ++i)
        if (sim.cells[i] < 4) fail(r.where(r.has("cells") ? "cells" : "domain"), "need at least 4 cells per axis");
    scene.explicitCfl = static_cast<float>(r.number("explicit_cfl", 0.0));
    if (scene.explicitCfl < 0.0f) fail(r.where("explicit_cfl"), "must be >= 0");
    sim.dt = static_cast<float>(r.number("dt", 1e-3));
    if (sim.dt <= 0.0f) fail(r.where("dt"), "must be positive");
    Float3 g = r.vec("gravity", sim.dim, sim.dim == 2 ? Float3{0, -9.81f, 0} : Float3{0, -9.81f, 0});
    for (int i = 0; i < 3; ++i) sim.gravity[i] = g[i];
    sim.maxParticles = static_cast<int>(r.integer("max_particles", sim.maxParticles));
    if (sim.maxParticles <= 0) fail(r.where("max_particles"), "must be positive");
    sim.gridMassThreshold = static_cast<float>(r.number("grid_mass_threshold", 0.0));
    sim.deterministic = r.boolean("deterministic", false);
    sim.sortInterval = static_cast<int>(r.integer("sort_interval", sim.sortInterval));
    if (sim.sortInterval < 0) fail(r.where("sort_interval"), "must be >= 0 (0 disables sorting)");
    r.finish();
}

void parseSolver(Reader& r, SceneDesc& scene)
{
    const std::string type = r.string("type", "pbmpm");
    if (type == "pbmpm")
        scene.sim.solver = SolverType::Pbmpm;
    else if (type == "mls")
        scene.sim.solver = SolverType::Mls;
    else
        fail(r.where("type"), "unknown solver '" + type + "' (expected pbmpm or mls)");
    scene.sim.solverIterations = static_cast<int>(r.integer("iterations", 4));
    if (scene.sim.solverIterations <= 0) fail(r.where("iterations"), "must be positive");
    r.finish();
}

void parseOutput(Reader& r, OutputSpec& out)
{
    out.endTime = r.number("end_time", out.endTime);
    out.metricsInterval = r.number("metrics_interval", out.metricsInterval);
    out.snapshotInterval = r.number("snapshot_interval", out.snapshotInterval);
    if (out.endTime <= 0.0) fail(r.where("end_time"), "must be positive");
    if (out.metricsInterval < 0.0 || out.snapshotInterval < 0.0) fail(r.where("metrics_interval"), "intervals must be >= 0");
    r.finish();
}

MaterialSpec parseMaterial(Reader& r)
{
    MaterialSpec m;
    m.name = r.string("name");
    MaterialParams& p = m.params;
    p.model = parseModel(r.string("model"), r.where("model"));
    p.density = static_cast<float>(r.number("density", p.density));
    p.youngsModulus = static_cast<float>(r.number("youngs_modulus", p.youngsModulus));
    p.poissonRatio = static_cast<float>(r.number("poisson_ratio", p.poissonRatio));
    p.bulkModulus = static_cast<float>(r.number("bulk_modulus", p.bulkModulus));
    p.relaxation = static_cast<float>(r.number("relaxation", p.relaxation));
    p.viscosity = static_cast<float>(r.number("viscosity", p.viscosity));
    p.critCompression = static_cast<float>(r.number("crit_compression", p.critCompression));
    p.critStretch = static_cast<float>(r.number("crit_stretch", p.critStretch));
    p.hardening = static_cast<float>(r.number("hardening", p.hardening));
    p.maxRelaxation = static_cast<float>(r.number("max_relaxation", p.maxRelaxation));
    p.elasticityRatio = static_cast<float>(r.number("elasticity_ratio", p.elasticityRatio));
    if (p.density <= 0.0f) fail(r.where("density"), "must be positive");
    if (p.youngsModulus <= 0.0f) fail(r.where("youngs_modulus"), "must be positive");
    if (p.poissonRatio <= -1.0f || p.poissonRatio >= 0.5f) fail(r.where("poisson_ratio"), "must be in (-1, 0.5)");
    if (p.bulkModulus <= 0.0f) fail(r.where("bulk_modulus"), "must be positive");
    r.finish();
    return m;
}

void parseWalls(Reader& r, WallsSpec& w)
{
    w.enabled = true;
    w.thickness = static_cast<float>(r.number("thickness"));
    w.friction = static_cast<float>(r.number("friction", w.friction));
    if (w.thickness <= 0.0f) fail(r.where("thickness"), "must be positive");
    r.finish();
}

ColliderDesc parseCollider(Reader& r, int dim)
{
    ColliderDesc c;
    const std::string shape = r.string("shape");
    c.center = r.vec("center", dim);
    c.friction = static_cast<float>(r.number("friction", c.friction));
    c.sticky = r.boolean("sticky", false);
    if (shape == "sphere") {
        c.shape = ColliderDesc::Shape::Sphere;
        c.radius = static_cast<float>(r.number("radius"));
    } else if (shape == "box") {
        c.shape = ColliderDesc::Shape::Box;
        c.halfExtents = r.vec("half_extents", dim);
        // Degrees: a single angle in 2D, [x, y, z] Euler angles (R = Rz Ry Rx) in 3D.
        if (dim == 2) {
            c.rotation[2] = static_cast<float>(r.number("rotation", 0.0)) * kDegToRad;
        } else {
            Float3 e = r.vec("rotation", 3, Float3{});
            for (int i = 0; i < 3; ++i) c.rotation[i] = e[i] * kDegToRad;
        }
    } else {
        fail(r.where("shape"), "unknown shape '" + shape + "' (expected sphere or box)");
    }
    r.finish();
    return c;
}

BodySpec parseBody(Reader& r, int dim)
{
    BodySpec b;
    const std::string shape = r.string("shape");
    b.material = r.string("material");
    b.center = r.vec("center", dim);
    if (shape == "ball") {
        b.shape = BodySpec::Shape::Ball;
        b.radius = static_cast<float>(r.number("radius"));
    } else if (shape == "box") {
        b.shape = BodySpec::Shape::Box;
        b.halfExtents = r.vec("half_extents", dim);
    } else {
        fail(r.where("shape"), "unknown shape '" + shape + "' (expected ball or box)");
    }
    b.velocity = r.vec("velocity", dim, Float3{});
    // rad/s: a vector in 3D, the z component (counter-clockwise) in 2D.
    if (dim == 2)
        b.angularVelocity = {0.0f, 0.0f, static_cast<float>(r.number("angular_velocity", 0.0))};
    else
        b.angularVelocity = r.vec("angular_velocity", 3, Float3{});
    b.particlesPerCell = static_cast<float>(r.number("particles_per_cell", b.particlesPerCell));
    b.jitter = static_cast<float>(r.number("jitter", b.jitter));
    b.seed = static_cast<uint32_t>(r.integer("seed", b.seed));
    b.enabled = r.boolean("enabled", true);
    if (b.particlesPerCell <= 0.0f) fail(r.where("particles_per_cell"), "must be positive");
    r.finish();
    return b;
}

EmitterSpec parseEmitter(Reader& r, int dim)
{
    EmitterSpec e;
    e.material = r.string("material");
    e.origin = r.vec("origin", dim);
    e.direction = r.vec("direction", dim);
    e.speed = static_cast<float>(r.number("speed"));
    e.radius = static_cast<float>(r.number("radius"));
    e.particlesPerCell = static_cast<float>(r.number("particles_per_cell", e.particlesPerCell));
    e.jitter = static_cast<float>(r.number("jitter", e.jitter));
    e.seed = static_cast<uint32_t>(r.integer("seed", e.seed));
    e.enabled = r.boolean("enabled", true);
    if (e.particlesPerCell <= 0.0f) fail(r.where("particles_per_cell"), "must be positive");
    r.finish();
    return e;
}

ProbeSpec parseProbe(Reader& r, int dim)
{
    ProbeSpec p;
    p.name = r.string("name");
    p.center = r.vec("center", dim);
    p.radius = static_cast<float>(r.number("radius"));
    if (p.radius <= 0.0f) fail(r.where("radius"), "must be positive");
    r.finish();
    return p;
}

template <typename T, typename F>
std::vector<T> parseArray(Reader& root, std::string_view key, F parse)
{
    std::vector<T> out;
    const toml::array* a = root.tables(key);
    if (!a) return out;
    for (size_t i = 0; i < a->size(); ++i) {
        Reader r(*a->get(i)->as_table(), std::string(key) + "[" + std::to_string(i) + "]");
        out.push_back(parse(r));
    }
    return out;
}

} // namespace

int SceneDesc::materialIndex(const std::string& materialName) const
{
    for (size_t i = 0; i < materials.size(); ++i)
        if (materials[i].name == materialName) return static_cast<int>(i);
    throw SceneError("unknown material '" + materialName + "'");
}

SceneDesc parseScene(std::string_view text, const std::vector<std::string>& overrides, std::string_view sourceName)
{
    toml::table root;
    try {
        root = toml::parse(text, sourceName);
    } catch (const toml::parse_error& e) {
        std::ostringstream msg;
        msg << sourceName << ":" << e.source().begin.line << ":" << e.source().begin.column << ": "
            << e.description();
        throw SceneError(msg.str());
    }
    for (const std::string& o : overrides) applyOverride(root, o);

    SceneDesc scene;
    std::ostringstream resolved;
    resolved << root;
    scene.resolvedToml = resolved.str();

    Reader r(root, "");
    scene.name = r.string("name", std::string(sourceName));
    scene.description = r.string("description", "");

    const toml::table* sim = r.table("simulation");
    if (!sim) fail("simulation", "missing [simulation] table");
    Reader simReader(*sim, "simulation");
    parseSimulation(simReader, scene);
    const int dim = scene.sim.dim;

    if (const toml::table* t = r.table("solver")) {
        Reader sr(*t, "solver");
        parseSolver(sr, scene);
    }
    if (const toml::table* t = r.table("output")) {
        Reader orr(*t, "output");
        parseOutput(orr, scene.output);
    }
    if (const toml::table* t = r.table("walls")) {
        Reader wr(*t, "walls");
        parseWalls(wr, scene.walls);
    }
    scene.materials = parseArray<MaterialSpec>(r, "materials", [](Reader& m) { return parseMaterial(m); });
    scene.colliders = parseArray<ColliderDesc>(r, "colliders", [dim](Reader& c) { return parseCollider(c, dim); });
    scene.bodies = parseArray<BodySpec>(r, "bodies", [dim](Reader& b) { return parseBody(b, dim); });
    scene.emitters = parseArray<EmitterSpec>(r, "emitters", [dim](Reader& e) { return parseEmitter(e, dim); });
    scene.probes = parseArray<ProbeSpec>(r, "probes", [dim](Reader& p) { return parseProbe(p, dim); });
    r.finish();
    {
        std::set<std::string> probeNames;
        for (const ProbeSpec& p : scene.probes)
            if (!probeNames.insert(p.name).second) fail("probes", "duplicate name '" + p.name + "'");
    }

    if (scene.materials.empty()) fail("materials", "at least one [[materials]] entry is required");
    if (static_cast<int>(scene.materials.size()) > kMaxMaterials)
        fail("materials", "at most " + std::to_string(kMaxMaterials) + " materials are supported");
    std::set<std::string> names;
    for (const MaterialSpec& m : scene.materials)
        if (!names.insert(m.name).second) fail("materials", "duplicate name '" + m.name + "'");
    for (size_t i = 0; i < scene.materials.size(); ++i) {
        const MaterialModel model = scene.materials[i].params.model;
        if (!solverSupports(scene.sim.solver, model))
            fail("materials[" + std::to_string(i) + "].model",
                 std::string("solver '") + solverName(scene.sim.solver) + "' does not implement '" + modelName(model) +
                     "'" + (model == MaterialModel::Elastic ? " (the PB-MPM constraint blend; use fixed_corotated or neo_hookean)"
                                                            : ""));
    }
    if (scene.sim.solver == SolverType::Mls) {
        // Explicit integration is stable only while elastic waves cross less than about
        // a cell per step.
        float speed = 0.0f;
        for (const MaterialSpec& m : scene.materials) speed = std::max(speed, elasticWaveSpeed(m.params));
        // simulation.explicit_cfl: dt becomes the largest step it allows, dt being the cap.
        if (scene.explicitCfl > 0.0f) scene.sim.dt = std::min(scene.sim.dt, scene.explicitCfl * scene.sim.dx / speed);
        const float limit = kExplicitCfl * scene.sim.dx / speed;
        if (scene.sim.dt > limit) {
            std::ostringstream w;
            w << "simulation.dt = " << scene.sim.dt << " s is above the explicit stability limit dx / c = " << limit
              << " s (fastest elastic wave c = " << speed << " m/s); the run will likely blow up";
            scene.warnings.push_back(w.str());
        }
    }
    for (size_t i = 0; i < scene.bodies.size(); ++i)
        if (!names.count(scene.bodies[i].material))
            fail("bodies[" + std::to_string(i) + "].material", "unknown material '" + scene.bodies[i].material + "'");
    for (size_t i = 0; i < scene.emitters.size(); ++i)
        if (!names.count(scene.emitters[i].material))
            fail("emitters[" + std::to_string(i) + "].material",
                 "unknown material '" + scene.emitters[i].material + "'");
    return scene;
}

SceneDesc loadScene(const std::filesystem::path& path, const std::vector<std::string>& overrides)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) throw SceneError("cannot open scene file " + path.string());
    std::stringstream buffer;
    buffer << in.rdbuf();
    const std::string text = buffer.str();
    SceneDesc scene = parseScene(text, overrides, path.string());
    // Default name: the file name without extension.
    if (scene.name == path.string()) scene.name = path.stem().string();
    return scene;
}

std::unique_ptr<Simulation> buildSimulation(const SceneDesc& scene)
{
    const int dim = scene.sim.dim;
    auto sim = Simulation::create(scene.sim);
    for (const MaterialSpec& m : scene.materials) sim->addMaterial(m.params);

    if (scene.walls.enabled) {
        Float3 size{};
        for (int a = 0; a < dim; ++a) size[a] = scene.sim.cells[a] * scene.sim.dx;
        const float t = scene.walls.thickness;
        for (int axis = 0; axis < dim; ++axis)
            for (int side = 0; side < 2; ++side) {
                ColliderDesc w;
                w.shape = ColliderDesc::Shape::Box;
                w.friction = scene.walls.friction;
                w.isBoundary = true;
                for (int a = 0; a < dim; ++a) {
                    w.center[a] = 0.5f * size[a];
                    w.halfExtents[a] = 0.5f * size[a];
                }
                w.center[axis] = side == 0 ? 0.5f * t : size[axis] - 0.5f * t;
                w.halfExtents[axis] = 0.5f * t;
                sim->addCollider(w);
            }
    }
    for (const ColliderDesc& c : scene.colliders) sim->addCollider(c);

    for (const BodySpec& b : scene.bodies) {
        if (!b.enabled) continue;
        const float spacing = scene.sim.dx / b.particlesPerCell;
        ParticleBatch batch;
        batch.material = scene.materialIndex(b.material);
        batch.velocity = b.velocity;
        batch.angularVelocity = b.angularVelocity;
        batch.center = b.center;
        batch.volume = std::pow(spacing, static_cast<float>(dim));
        batch.positions = b.shape == BodySpec::Shape::Ball
                              ? sampleBall(dim, b.center, b.radius, spacing, b.jitter, b.seed)
                              : sampleBox(dim, b.center, b.halfExtents, spacing, b.jitter, b.seed);
        sim->addParticles(batch);
    }

    for (const EmitterSpec& e : scene.emitters) {
        EmitterDesc d;
        d.origin = e.origin;
        d.direction = e.direction;
        d.speed = e.speed;
        d.radius = e.radius;
        d.spacing = scene.sim.dx / e.particlesPerCell;
        d.jitter = e.jitter;
        d.material = scene.materialIndex(e.material);
        d.seed = e.seed;
        d.enabled = e.enabled;
        sim->addEmitter(d);
    }
    return sim;
}

std::vector<int> probeParticles(const ProbeSpec& probe, const ParticleSnapshot& snapshot, int dim)
{
    std::vector<int> indices;
    const float r2 = probe.radius * probe.radius;
    for (size_t i = 0; i < snapshot.x.size(); ++i) {
        float d2 = 0.0f;
        for (int a = 0; a < dim; ++a) {
            const float d = snapshot.x[i][a] - probe.center[a];
            d2 += d * d;
        }
        if (d2 <= r2) indices.push_back(static_cast<int>(i));
    }
    return indices;
}

} // namespace mpm::scene
