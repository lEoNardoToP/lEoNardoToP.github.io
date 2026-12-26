#include "tensorforge/compiler.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tensorforge;

void expect(bool condition, const char* error) {
    if (!condition) throw std::runtime_error(error);
}

void same_outputs(
    const std::vector<Tensor>& lhs, const std::vector<Tensor>& rhs
) {
    expect(lhs.size() == rhs.size(), "output count mismatch");
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        expect(lhs[i].shape() == rhs[i].shape(), "output shape mismatch");
        for (std::size_t j = 0; j < lhs[i].size(); ++j)
            expect(std::fabs(lhs[i][j] - rhs[i][j]) < 1.0e-5f, "output value mismatch");
    }
}

void test_cse_dead_code_and_input_contract() {
    Graph original;
    const auto a = original.add_input({2, 3}, "a");
    const auto b = original.add_input({3}, "b");
    const auto unused = original.add_input({3}, "unused input");
    (void)unused;
    const auto add1 = original.add_add(a, b, "same expression 1");
    const auto add2 = original.add_add(a, b, "same expression 2");
    const auto product = original.add_multiply(add1, add2, "combine");
    const auto reduced = original.add_sum(product, 1, "rows");
    const auto ignored = original.add_relu(b, "dead");
    (void)original.add_transpose(ignored, 0, 0, "invalid never reached"); // invalid: 1D shape has axis 0, allowed
    original.set_outputs({add1, add2, reduced, reduced});
    const auto result = compiler::optimize(original);
    expect(result.stats.expressions_reused == 1, "CSE should reuse duplicate pure add");
    expect(result.stats.dead_nodes_eliminated == 2, "unreachable operations not pruned");
    expect(result.graph.input_ids().size() == 3, "input order must be retained");
    expect(result.graph.outputs()[0] == result.graph.outputs()[1],
           "identical additions must map to same output");
    expect(result.graph.serialize() == compiler::optimize(result.graph).graph.serialize(),
           "optimizer should be idempotent");
    const std::vector<Tensor> inputs{
        Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6}),
        Tensor::from_data({3}, {7, 8, 9}),
        Tensor::from_data({3}, {3, 2, 1}),
    };
    same_outputs(Interpreter{}.run(original, inputs),
                 Interpreter{}.run(result.graph, inputs));
    same_outputs(Interpreter{}.run(original, inputs),
                 Interpreter{}.run(Graph::parse(result.graph.serialize()), inputs));
    expect(result.stats.optimized_nodes < result.stats.original_nodes,
           "optimizer should reduce node count");
    expect(compiler::estimate_peak_live_bytes(result.graph) <
               compiler::estimate_peak_live_bytes(original),
           "optimized eager live memory should be smaller in this graph");
}

void test_every_opcode_and_randomized_dags() {
    std::uint64_t state = 20261009;
    auto random = [&]() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    };
    for (int trial = 0; trial < 120; ++trial) {
        Graph g;
        const auto x = g.add_input({2, 2}, "x");
        const auto y = g.add_input({2, 2}, "y");
        const auto scale = g.add_input({}, "scalar");
        std::vector<NodeId> candidates{x, y};
        for (int step = 0; step < 12; ++step) {
            const auto a = candidates[random() % candidates.size()];
            const auto b = candidates[random() % candidates.size()];
            NodeId added;
            switch (random() % 6) {
                case 0: added = g.add_add(a, b, "add"); break;
                case 1: added = g.add_multiply(a, b, "multiply"); break;
                case 2: added = g.add_matmul(a, b, "matmul"); break;
                case 3: added = g.add_relu(a, "relu"); break;
                case 4: added = g.add_transpose(a, 0, 1, "transpose"); break;
                default: added = g.add_multiply(a, scale, "scalar multiply"); break;
            }
            candidates.push_back(added);
        }
        const auto row = g.add_sum(candidates.back(), 1, "sum");
        g.set_outputs({row, candidates[random() % candidates.size()]});
        auto optimized = compiler::optimize(g);
        std::vector<Tensor> inputs{
            Tensor::from_data({2, 2}, {1, 0, 0, 1}),
            Tensor::from_data({2, 2}, {2, 1, 1, 2}),
            Tensor::from_data({}, {1}),
        };
        same_outputs(Interpreter{}.run(g, inputs),
                     Interpreter{}.run(optimized.graph, inputs));
        same_outputs(Interpreter{}.run(g, inputs),
                     Interpreter{}.run(Graph::parse(optimized.graph.serialize()), inputs));
    }
}

void test_empty_and_pinned_outputs() {
    Graph g;
    const auto a = g.add_input({}, "scalar");
    bool rejected = false;
    try { (void)compiler::optimize(g); } catch (const std::invalid_argument&) { rejected = true; }
    expect(rejected, "optimizer accepted graph without outputs");
    g.set_outputs({a, a});
    const auto optimized = compiler::optimize(g);
    expect(optimized.graph.outputs().size() == 2, "duplicate output contract lost");
    expect(compiler::estimate_peak_live_bytes(g) == sizeof(float), "scalar memory estimate wrong");
}

int main() {
    try {
        test_cse_dead_code_and_input_contract();
        test_every_opcode_and_randomized_dags();
        test_empty_and_pinned_outputs();
        std::cout << "TensorForge compiler: DCE/CSE, liveness, 120 seeded DAGs OK\n";
    } catch (const std::exception& error) {
        std::cerr << "Compiler test failed: " << error.what() << '\n';
        return 1;
    }
}
