// Shared fixture loading and default-pipeline compilation helpers for CPU benchmarks.

#pragma once

#include "clifft/circuit/parser.h"
#include "clifft/frontend/frontend.h"
#include "clifft/optimizer/pass_factory.h"
#include "clifft/sampling/executable_plan.h"
#include "clifft/sampling/planner.h"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace clifft::bench {

inline std::string fixture(const char* name) {
    const auto path = std::filesystem::path(CLIFFT_BENCHMARK_FIXTURES_DIR) / name;
    if (!std::filesystem::is_regular_file(path)) {
        throw std::runtime_error("benchmark fixture is missing: " + path.string());
    }
    return path.string();
}

inline std::string read_fixture(const char* name) {
    std::ifstream input(fixture(name));
    if (!input) {
        throw std::runtime_error("could not read benchmark fixture");
    }
    std::ostringstream source;
    source << input.rdbuf();
    return source.str();
}

inline sampling::ExecutablePlan compile_parsed(const Circuit& circuit) {
    auto hir = trace(circuit);
    default_hir_pass_manager().run(hir);
    return sampling::ExecutablePlan(sampling::plan_sampling(hir));
}

inline sampling::ExecutablePlan compile_circuit(const std::string& path) {
    return compile_parsed(parse_file(path));
}

inline sampling::ExecutablePlan compile_text(const std::string& text) {
    return compile_parsed(parse(text));
}

}  // namespace clifft::bench
