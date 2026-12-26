#pragma once

#include "tensorforge/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace tensorforge {

using NodeId = std::size_t;

// Float32 is the only executable type today; the IR makes this limitation explicit.
enum class DType { Float32 };

enum class OpCode {
    Input,
    Add,
    Multiply,
    Relu,
    MatMul,
    Sum,
    Transpose,
    Constant,
    AddRelu,
    SumToLike,
    BroadcastLike,
    SumBackward,
    ReluBackward,
};

struct Node {
    NodeId id{};
    OpCode op{OpCode::Input};
    std::vector<NodeId> inputs;
    std::vector<std::size_t> shape;
    std::string name;
    // Immutable after graph construction: axis metadata for non-elementwise ops.
    std::vector<std::size_t> attributes;
    DType dtype{DType::Float32};
    // IEEE f32 bits keep signed zero and NaN payloads out of decimal parsing.
    std::vector<std::uint32_t> constant_bits;
};

class Graph {
public:
    [[nodiscard]] NodeId add_constant(const Tensor& value, std::string name);
    [[nodiscard]] NodeId add_input(
        std::vector<std::size_t> shape,
        std::string name
    );
    [[nodiscard]] NodeId add_add(NodeId left, NodeId right, std::string name);
    // One f32 sum followed by the existing ReLU zero/NaN convention.
    [[nodiscard]] NodeId add_add_relu(NodeId left, NodeId right, std::string name);
    [[nodiscard]] NodeId add_multiply(NodeId left, NodeId right, std::string name);
    [[nodiscard]] NodeId add_sum(NodeId input, std::size_t axis, std::string name);
    [[nodiscard]] NodeId add_transpose(NodeId input, std::size_t first, std::size_t second, std::string name);
    [[nodiscard]] NodeId add_relu(NodeId input, std::string name);
    [[nodiscard]] NodeId add_matmul(NodeId left, NodeId right, std::string name);
    // The 'like' operand supplies shape only, never values. These explicit
    // primitives keep broadcast/reduction derivatives representable in IR.
    [[nodiscard]] NodeId add_sum_to_like(NodeId input, NodeId like, std::string name);
    [[nodiscard]] NodeId add_broadcast_like(NodeId input, NodeId like, std::string name);
    [[nodiscard]] NodeId add_sum_backward(NodeId input, NodeId like, std::size_t axis, std::string name);
    [[nodiscard]] NodeId add_relu_backward(NodeId gradient, NodeId activation, std::string name);

    [[nodiscard]] const std::vector<Node>& nodes() const noexcept;
    [[nodiscard]] const std::vector<NodeId>& input_ids() const noexcept;
    [[nodiscard]] std::string dump() const;
    // Explicit graph results, in caller-selected order. Nodes are append-only.
    void set_outputs(std::vector<NodeId> outputs);
    [[nodiscard]] const std::vector<NodeId>& outputs() const noexcept;
    // Lossless, versioned textual IR; parser rechecks shapes/topology.
    [[nodiscard]] std::string serialize() const;
    [[nodiscard]] static Graph parse(std::string_view source);

private:
    std::vector<Node> nodes_;
    std::vector<NodeId> input_ids_;
    std::vector<NodeId> outputs_;

    [[nodiscard]] const Node& node(NodeId id) const;
    [[nodiscard]] NodeId append(Node node);
};

class Interpreter {
public:
    [[nodiscard]] Tensor run(
        const Graph& graph,
        const std::vector<Tensor>& inputs,
        NodeId output
    ) const;
    [[nodiscard]] std::vector<Tensor> run(
        const Graph& graph,
        const std::vector<Tensor>& inputs
    ) const;
};

[[nodiscard]] std::string to_string(OpCode op);
[[nodiscard]] std::string to_string(DType dtype);
[[nodiscard]] Tensor constant_value(const Node& node);

}  // namespace tensorforge
