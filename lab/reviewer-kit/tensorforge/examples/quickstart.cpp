#include "tensorforge/ir.hpp"
#include "tensorforge/tensor.hpp"

#include <iostream>

int main() {
    using tensorforge::Graph;
    using tensorforge::Interpreter;
    using tensorforge::Tensor;

    Graph graph;
    const auto activations = graph.add_input({2, 3}, "activations");
    const auto weights = graph.add_input({3, 2}, "weights");
    const auto projected = graph.add_matmul(activations, weights, "projection");
    const auto output = graph.add_relu(projected, "relu");

    const Tensor x = Tensor::from_data(
        {2, 3},
        {1.0F, -2.0F, 3.0F, 4.0F, 0.5F, -1.0F}
    );
    const Tensor w = Tensor::from_data(
        {3, 2},
        {1.0F, 2.0F, -1.0F, 0.5F, 3.0F, -2.0F}
    );

    std::cout << "TensorForge IR\n" << graph.dump() << '\n';
    std::cout << "Result\n"
              << Interpreter{}.run(graph, {x, w}, output).debug_string()
              << '\n';
}
