#pragma once

#include "tensorforge/ir.hpp"

#include <cstddef>
#include <string_view>
#include <vector>

namespace tensorforge::compiler {

struct OptimizationStats {
    std::size_t original_nodes{};
    std::size_t optimized_nodes{};
    std::size_t dead_nodes_eliminated{};
    std::size_t expressions_reused{};
    std::size_t identities_eliminated{};
    std::size_t constants_folded{};
    std::size_t pairs_fused{};
};

// Rebuild an append-only, well-typed graph. Retain all input nodes in the
// original order so the public Interpreter argument contract stays stable.
// Eliminate unreachable computations and deduplicate structurally identical
// pure operations. Simplify same-axis/inverse transposes and repeated ReLU.
// Never reassociate floating-point arithmetic or assume x+0/x*1 are identities.
struct OptimizationResult {
    Graph graph;
    OptimizationStats stats;
};

enum class PassKind { DeadCodeElimination, IdentitySimplification, CommonSubexpressions, ConstantFolding, AddReluFusion };

[[nodiscard]] std::string_view to_string(PassKind pass);

struct PassReport {
    PassKind pass;
    OptimizationStats stats;
};

struct PipelineResult {
    Graph graph;
    OptimizationStats stats;
    std::vector<PassReport> reports;
};

// An explicit schedule, not an implicit fixed-point loop. A single pass only
// performs its named transformation; callers can inspect each stage's counters.
class PassManager {
public:
    PassManager& add(PassKind pass);
    [[nodiscard]] const std::vector<PassKind>& passes() const noexcept;
    [[nodiscard]] PipelineResult run(const Graph& graph) const;
    [[nodiscard]] static PassManager standard();

private:
    std::vector<PassKind> passes_;
};

[[nodiscard]] OptimizationResult optimize(const Graph& graph);

// Conservative peak live memory for the naive eager interpreter: allocate a
// result before retiring dead operands; external inputs also count as live.
// Graph outputs are pinned until completion. This is *not* a memory allocator
// or a measured resident-set/heap-size benchmark.
[[nodiscard]] std::size_t estimate_peak_live_bytes(const Graph& graph);

} // namespace tensorforge::compiler
