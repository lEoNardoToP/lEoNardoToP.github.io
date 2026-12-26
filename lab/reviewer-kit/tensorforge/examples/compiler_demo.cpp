#include "tensorforge/compiler.hpp"
#include <iostream>
#include <vector>

int main() {
    tensorforge::Graph graph;
    const auto x = graph.add_input({2, 2}, "x");
    const auto y = graph.add_input({2, 2}, "y");
    const auto first = graph.add_add(x, y, "first addition");
    const auto identical = graph.add_add(x, y, "identical addition");
    (void)graph.add_relu(x, "unreachable branch");
    graph.set_outputs({graph.add_multiply(first, identical, "squared sum")});

    const auto optimized = tensorforge::compiler::optimize(graph);
    const std::vector<tensorforge::Tensor> inputs{
        tensorforge::Tensor::from_data({2, 2}, {1, 2, 3, 4}),
        tensorforge::Tensor::from_data({2, 2}, {1, 1, 1, 1}),
    };
    const auto original = tensorforge::Interpreter{}.run(graph, inputs);
    const auto after = tensorforge::Interpreter{}.run(
        tensorforge::Graph::parse(optimized.graph.serialize()), inputs);
    std::cout << "nodes " << optimized.stats.original_nodes << " -> "
              << optimized.stats.optimized_nodes << '\n'
              << "reused expressions " << optimized.stats.expressions_reused << '\n'
              << "dead computations " << optimized.stats.dead_nodes_eliminated << '\n'
              << "estimated peak eager bytes "
              << tensorforge::compiler::estimate_peak_live_bytes(graph)
              << " -> " << tensorforge::compiler::estimate_peak_live_bytes(optimized.graph)
              << '\n' << "result " << after[0].debug_string() << '\n';
    if (after[0].shape() != original[0].shape()) return 1;
    for (std::size_t i = 0; i < after[0].size(); ++i)
        if (after[0][i] != original[0][i]) return 2;
}
