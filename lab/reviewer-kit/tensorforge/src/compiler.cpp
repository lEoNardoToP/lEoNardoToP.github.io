#include "tensorforge/compiler.hpp"
#include "tensorforge/ops.hpp"

#include <algorithm>
#include <limits>
#include <locale>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace tensorforge::compiler {
namespace {
std::string signature(const Node& node, const std::vector<NodeId>& ids) {
    std::ostringstream key;
    key.imbue(std::locale::classic());
    key << static_cast<int>(node.op) << '/' << static_cast<int>(node.dtype) << '/';
    for (const auto dim : node.shape) key << dim << ',';
    key << '/';
    for (const auto id : ids) key << id << ',';
    key << '/';
    for (const auto attr : node.attributes) key << attr << ',';
    key << '/';
    for (const auto bits : node.constant_bits) key << bits << ',';
    return key.str();
}

std::size_t bytes(const Node& node) {
    std::size_t elements = 1;
    for (const auto dimension : node.shape) {
        if (dimension == 0 || elements > std::numeric_limits<std::size_t>::max() / dimension)
            throw std::overflow_error("invalid memory-plan tensor shape");
        elements *= dimension;
    }
    if (elements > std::numeric_limits<std::size_t>::max() / sizeof(float))
        throw std::overflow_error("tensor exceeds addressable byte range");
    return elements * sizeof(float);
}

std::optional<NodeId> identity_operand(
    const Node& node, const std::vector<NodeId>& inputs, const Graph& graph
) {
    if (node.op != OpCode::Transpose && node.op != OpCode::Relu)
        return std::nullopt;
    const auto input = inputs.at(0);
    const auto& previous = graph.nodes().at(input);
    if (node.op == OpCode::Relu) {
        if (previous.op == OpCode::Relu) return input;
        return std::nullopt;
    }
    const auto first = node.attributes.at(0);
    const auto second = node.attributes.at(1);
    if (first == second) return input;
    if (previous.op == OpCode::Transpose) {
        const auto a = previous.attributes.at(0);
        const auto b = previous.attributes.at(1);
        // Swapping (a,b) and then (b,a) restores the original layout too.
        if ((first == a && second == b) || (first == b && second == a))
            return previous.inputs.at(0);
    }
    return std::nullopt;
}

Tensor fold_value(const Node& node, const std::vector<const Tensor*>& inputs) {
    switch (node.op) {
        case OpCode::AddRelu: return ops::add_relu(*inputs.at(0), *inputs.at(1));
        case OpCode::Add: return ops::add(*inputs.at(0), *inputs.at(1));
        case OpCode::Multiply: return ops::multiply(*inputs.at(0), *inputs.at(1));
        case OpCode::Relu: return ops::relu(*inputs.at(0));
        case OpCode::MatMul: return ops::matmul(*inputs.at(0), *inputs.at(1));
        case OpCode::Sum: return ops::reduce_sum(*inputs.at(0), node.attributes.at(0));
        case OpCode::Transpose:
            return ops::transpose(*inputs.at(0), node.attributes.at(0), node.attributes.at(1));
        case OpCode::SumToLike: return ops::sum_to_like(*inputs.at(0), *inputs.at(1));
        case OpCode::BroadcastLike: return ops::broadcast_like(*inputs.at(0), *inputs.at(1));
        case OpCode::SumBackward: return ops::sum_backward(*inputs.at(0), *inputs.at(1), node.attributes.at(0));
        case OpCode::ReluBackward: return ops::relu_backward(*inputs.at(0), *inputs.at(1));
        case OpCode::Input:
        case OpCode::Constant: throw std::logic_error("not a foldable operation");
    }
    throw std::logic_error("unknown fold operation");
}

OptimizationResult run_pass(const Graph& original, PassKind pass) {
    if (original.outputs().empty())
        throw std::invalid_argument("cannot optimize graph without declared outputs");

    const auto& nodes = original.nodes();
    const bool eliminate_dead = pass == PassKind::DeadCodeElimination;
    std::vector<bool> reachable(nodes.size(), !eliminate_dead);
    for (const auto id : original.outputs()) {
        if (id >= nodes.size()) throw std::invalid_argument("invalid output");
        reachable[id] = true;
    }
    for (std::size_t cursor = nodes.size(); cursor > 0; --cursor) {
        const auto id = cursor - 1;
        if (!reachable[id]) continue;
        for (auto dependency : nodes[id].inputs) {
            if (dependency >= id)
                throw std::invalid_argument("graph is not topologically sorted");
            reachable[dependency] = true;
        }
    }

    // Count operand edges, not just distinct consumers: the producer can be
    // omitted only when its complete observable use is this single ReLU.
    std::vector<std::size_t> uses(nodes.size());
    std::vector<bool> pinned(nodes.size()), omit(nodes.size());
    std::vector<NodeId> fused_source(nodes.size(), nodes.size());
    if (pass == PassKind::AddReluFusion) {
        for (const auto& node : nodes)
            for (auto input : node.inputs) ++uses.at(input);
        for (auto output : original.outputs()) pinned.at(output) = true;
        for (const auto& node : nodes) {
            if (node.op != OpCode::Relu) continue;
            const auto input = node.inputs.at(0);
            if (nodes.at(input).op == OpCode::Add && uses[input] == 1 && !pinned[input]) {
                fused_source[node.id] = input;
                omit[input] = true;
            }
        }
    }

    OptimizationResult result;
    auto& rewritten = result.graph;
    std::vector<NodeId> mapped(nodes.size(), nodes.size());
    std::unordered_map<std::string, NodeId> expressions;
    auto& stats = result.stats;
    stats.original_nodes = nodes.size();

    // Preserve ALL original input IDs/order, including unused inputs, so
    // optimized graphs accept precisely the same input vector as before.
    for (auto id : original.input_ids()) {
        if (id >= nodes.size() || nodes[id].op != OpCode::Input)
            throw std::invalid_argument("invalid graph input list");
        mapped[id] = rewritten.add_input(nodes[id].shape, nodes[id].name);
    }
    std::vector<std::optional<Tensor>> known;
    if (pass == PassKind::ConstantFolding) known.resize(rewritten.nodes().size());
    for (const auto& node : nodes) {
        if (node.op == OpCode::Input) continue;
        if (!reachable[node.id]) {
            ++stats.dead_nodes_eliminated;
            continue;
        }
        if (omit[node.id]) continue;
        const bool fuse = fused_source[node.id] != nodes.size();
        const auto& source_inputs = fuse ? nodes[fused_source[node.id]].inputs : node.inputs;
        std::vector<NodeId> remapped;
        for (auto id : source_inputs) {
            if (id >= mapped.size() || mapped[id] == nodes.size())
                throw std::logic_error("compiler dependency is not available");
            remapped.push_back(mapped[id]);
        }
        if (fuse) {
            mapped[node.id] = rewritten.add_add_relu(remapped.at(0), remapped.at(1), node.name);
            ++stats.pairs_fused;
            continue;
        }
        if (pass == PassKind::ConstantFolding && node.op != OpCode::Constant) {
            std::vector<const Tensor*> values;
            for (auto id : remapped) {
                if (!known.at(id)) break;
                values.push_back(&*known[id]);
            }
            if (!remapped.empty() && values.size() == remapped.size()) {
                // Execute the same reference arithmetic, never infer values
                // for external inputs or apply x*0/x+0 algebraic assumptions.
                auto value = fold_value(node, values);
                mapped[node.id] = rewritten.add_constant(value, node.name);
                known.emplace_back(std::move(value));
                ++stats.constants_folded;
                continue;
            }
        }
        if (pass == PassKind::IdentitySimplification) {
            if (const auto identity = identity_operand(node, remapped, rewritten)) {
                mapped[node.id] = *identity;
                ++stats.identities_eliminated;
                continue;
            }
        }
        std::string key;
        if (pass == PassKind::CommonSubexpressions) {
            key = signature(node, remapped);
            const auto found = expressions.find(key);
            if (found != expressions.end()) {
                mapped[node.id] = found->second;
                ++stats.expressions_reused;
                continue;
            }
        }
        NodeId new_id{};
        switch (node.op) {
            case OpCode::Constant:
                new_id = rewritten.add_constant(constant_value(node), node.name); break;
            case OpCode::Input: throw std::logic_error("handled above");
            case OpCode::Add:
                new_id = rewritten.add_add(remapped.at(0), remapped.at(1), node.name); break;
            case OpCode::AddRelu:
                new_id = rewritten.add_add_relu(remapped.at(0), remapped.at(1), node.name); break;
            case OpCode::Multiply:
                new_id = rewritten.add_multiply(remapped.at(0), remapped.at(1), node.name); break;
            case OpCode::MatMul:
                new_id = rewritten.add_matmul(remapped.at(0), remapped.at(1), node.name); break;
            case OpCode::Relu:
                new_id = rewritten.add_relu(remapped.at(0), node.name); break;
            case OpCode::Sum:
                new_id = rewritten.add_sum(remapped.at(0), node.attributes.at(0), node.name); break;
            case OpCode::Transpose:
                new_id = rewritten.add_transpose(
                    remapped.at(0), node.attributes.at(0), node.attributes.at(1), node.name);
                break;
            case OpCode::SumToLike:
                new_id = rewritten.add_sum_to_like(remapped.at(0), remapped.at(1), node.name); break;
            case OpCode::BroadcastLike:
                new_id = rewritten.add_broadcast_like(remapped.at(0), remapped.at(1), node.name); break;
            case OpCode::SumBackward:
                new_id = rewritten.add_sum_backward(remapped.at(0), remapped.at(1), node.attributes.at(0), node.name); break;
            case OpCode::ReluBackward:
                new_id = rewritten.add_relu_backward(remapped.at(0), remapped.at(1), node.name); break;
        }
        mapped[node.id] = new_id;
        if (pass == PassKind::ConstantFolding) {
            if (node.op == OpCode::Constant) known.emplace_back(constant_value(node));
            else known.emplace_back();
        }
        if (pass == PassKind::CommonSubexpressions) expressions.emplace(key, new_id);
    }

    std::vector<NodeId> outputs;
    outputs.reserve(original.outputs().size());
    for (const auto id : original.outputs()) {
        if (mapped[id] == nodes.size()) throw std::logic_error("unmapped graph output");
        outputs.push_back(mapped[id]);
    }
    rewritten.set_outputs(std::move(outputs));
    stats.optimized_nodes = rewritten.nodes().size();
    return result;
}

} // namespace

std::string_view to_string(PassKind pass) {
    switch (pass) {
        case PassKind::DeadCodeElimination: return "dead-code-elimination";
        case PassKind::IdentitySimplification: return "identity-simplification";
        case PassKind::CommonSubexpressions: return "common-subexpressions";
        case PassKind::ConstantFolding: return "constant-folding";
        case PassKind::AddReluFusion: return "add-relu-fusion";
    }
    throw std::invalid_argument("unknown optimization pass");
}

PassManager& PassManager::add(PassKind pass) {
    (void)to_string(pass); // Reject invalid enum values before changing the schedule.
    passes_.push_back(pass);
    return *this;
}

const std::vector<PassKind>& PassManager::passes() const noexcept { return passes_; }

PassManager PassManager::standard() {
    PassManager manager;
    // Prune first so reports do not count transformations on dead branches.
    // Prune again because cancelling an inverse transpose can orphan its input.
    manager.add(PassKind::DeadCodeElimination)
           .add(PassKind::ConstantFolding)
           .add(PassKind::IdentitySimplification)
           .add(PassKind::CommonSubexpressions)
           .add(PassKind::DeadCodeElimination);
    return manager;
}

PipelineResult PassManager::run(const Graph& graph) const {
    if (graph.outputs().empty())
        throw std::invalid_argument("optimization pipeline requires declared outputs");
    PipelineResult result;
    result.graph = graph;
    result.stats.original_nodes = graph.nodes().size();
    result.stats.optimized_nodes = graph.nodes().size();
    result.reports.reserve(passes_.size());
    for (const auto pass : passes_) {
        auto stage = run_pass(result.graph, pass);
        result.reports.push_back({pass, stage.stats});
        result.stats.dead_nodes_eliminated += stage.stats.dead_nodes_eliminated;
        result.stats.identities_eliminated += stage.stats.identities_eliminated;
        result.stats.expressions_reused += stage.stats.expressions_reused;
        result.stats.constants_folded += stage.stats.constants_folded;
        result.stats.pairs_fused += stage.stats.pairs_fused;
        result.stats.optimized_nodes = stage.stats.optimized_nodes;
        result.graph = std::move(stage.graph);
    }
    return result;
}

OptimizationResult optimize(const Graph& graph) {
    auto pipeline = PassManager::standard().run(graph);
    return {std::move(pipeline.graph), pipeline.stats};
}

std::size_t estimate_peak_live_bytes(const Graph& graph) {
    if (graph.outputs().empty())
        throw std::invalid_argument("memory plan requires explicit graph outputs");
    const auto& nodes = graph.nodes();
    std::vector<std::size_t> remaining(nodes.size(), 0);
    for (const auto& node : nodes) {
        for (auto id : node.inputs) {
            if (id >= node.id) throw std::invalid_argument("memory plan requires DAG");
            ++remaining[id];
        }
    }
    // Output values are retained even if no later node reads them.
    for (auto id : graph.outputs()) ++remaining.at(id);
    std::size_t live = 0, peak = 0;
    for (const auto& node : nodes) {
        const auto allocation = bytes(node);
        if (live > std::numeric_limits<std::size_t>::max() - allocation)
            throw std::overflow_error("live memory size overflow");
        live += allocation;
        peak = std::max(peak, live);
        for (auto id : node.inputs) {
            if (--remaining[id] == 0)
                live -= bytes(nodes.at(id));
        }
        if (remaining[node.id] == 0)
            live -= allocation;
    }
    return peak;
}

} // namespace tensorforge::compiler
