#include "tensorforge/ir.hpp"
#include "tensorforge/ops.hpp"
#include "tensorforge/registry.hpp"

#include <sstream>
#include <bit>
#include <limits>
#include <stdexcept>
#include <utility>

namespace tensorforge {

std::string to_string(const DType dtype) {
    if (dtype == DType::Float32) return "f32";
    throw std::invalid_argument("unsupported tensor dtype");
}

std::string to_string(const OpCode op) {
    return std::string(operation_info(op).name);
}

NodeId Graph::append(Node node_value) {
    validate_operation_signature(node_value.op, node_value.inputs.size(), node_value.attributes.size());
    if (node_value.name.empty() || node_value.name.find_first_of("\r\n") != std::string::npos)
        throw std::invalid_argument("IR node name must be nonempty and single-line");
    if (node_value.dtype != DType::Float32)
        throw std::invalid_argument("only f32 IR nodes are executable");
    std::size_t numel = 1;
    for (auto dim : node_value.shape) {
        if (dim == 0 || numel > std::numeric_limits<std::size_t>::max() / dim)
            throw std::invalid_argument("invalid or overflowing IR tensor shape");
        numel *= dim;
    }
    if (node_value.op == OpCode::Constant) {
        if (node_value.constant_bits.size() != numel)
            throw std::invalid_argument("constant payload size does not match shape");
    } else if (!node_value.constant_bits.empty()) {
        throw std::invalid_argument("nonconstant node has a constant payload");
    }
    for (const auto id : node_value.inputs) {
        if (id >= nodes_.size())
            throw std::invalid_argument("IR input does not precede consumer (topology)");
    }
    node_value.id = nodes_.size();
    nodes_.push_back(std::move(node_value));
    return nodes_.back().id;
}

const Node& Graph::node(const NodeId id) const {
    if (id >= nodes_.size()) {
        throw std::out_of_range("Graph node id out of range");
    }
    return nodes_[id];
}

NodeId Graph::add_input(std::vector<std::size_t> shape, std::string name) {
    const NodeId id = append(Node{
        .op = OpCode::Input,
        .inputs = {},
        .shape = std::move(shape),
        .name = std::move(name),
    });
    input_ids_.push_back(id);
    return id;
}

NodeId Graph::add_constant(const Tensor& value, std::string name) {
    static_assert(sizeof(float) == sizeof(std::uint32_t) && std::numeric_limits<float>::is_iec559);
    Node result;
    result.op = OpCode::Constant;
    result.shape = value.shape();
    result.name = std::move(name);
    result.constant_bits.reserve(value.size());
    for (auto item : value.data()) result.constant_bits.push_back(std::bit_cast<std::uint32_t>(item));
    return append(std::move(result));
}

Tensor constant_value(const Node& node) {
    if (node.op != OpCode::Constant) throw std::invalid_argument("node is not constant");
    std::vector<float> values;
    values.reserve(node.constant_bits.size());
    for (auto bits : node.constant_bits) values.push_back(std::bit_cast<float>(bits));
    return Tensor::from_data(node.shape, std::move(values));
}

NodeId Graph::add_add(const NodeId left, const NodeId right, std::string name) {
    const Node& left_node = node(left);
    const Node& right_node = node(right);
    const auto shape = ops::broadcast_shape(left_node.shape, right_node.shape);
    return append(Node{
        .op = OpCode::Add,
        .inputs = {left, right},
        .shape = shape,
        .name = std::move(name),
    });
}

NodeId Graph::add_add_relu(const NodeId left, const NodeId right, std::string name) {
    const auto shape = ops::broadcast_shape(node(left).shape, node(right).shape);
    return append(Node{
        .op = OpCode::AddRelu, .inputs = {left, right},
        .shape = shape, .name = std::move(name),
    });
}

NodeId Graph::add_multiply(const NodeId left, const NodeId right, std::string name) {
    const auto shape = ops::broadcast_shape(node(left).shape, node(right).shape);
    return append(Node{
        .op = OpCode::Multiply, .inputs = {left, right},
        .shape = shape, .name = std::move(name),
    });
}

NodeId Graph::add_sum(const NodeId input, const std::size_t axis, std::string name) {
    auto shape = node(input).shape;
    if (axis >= shape.size()) {
        throw std::out_of_range("IR sum axis out of range");
    }
    shape.erase(shape.begin() + static_cast<std::ptrdiff_t>(axis));
    return append(Node{
        .op = OpCode::Sum, .inputs = {input},
        .shape = std::move(shape), .name = std::move(name), .attributes = {axis},
    });
}

NodeId Graph::add_transpose(
    const NodeId input, const std::size_t first, const std::size_t second, std::string name
) {
    auto shape = node(input).shape;
    if (first >= shape.size() || second >= shape.size()) {
        throw std::out_of_range("IR transpose axis out of range");
    }
    std::swap(shape[first], shape[second]);
    return append(Node{
        .op = OpCode::Transpose, .inputs = {input},
        .shape = std::move(shape), .name = std::move(name),
        .attributes = {first, second},
    });
}

NodeId Graph::add_relu(const NodeId input, std::string name) {
    return append(Node{
        .op = OpCode::Relu,
        .inputs = {input},
        .shape = node(input).shape,
        .name = std::move(name),
    });
}

NodeId Graph::add_matmul(const NodeId left, const NodeId right, std::string name) {
    const Node& left_node = node(left);
    const Node& right_node = node(right);
    if (left_node.shape.size() != 2 || right_node.shape.size() != 2) {
        throw std::invalid_argument("IR matmul currently supports matrices only");
    }
    if (left_node.shape[1] != right_node.shape[0]) {
        throw std::invalid_argument("IR matmul inner dimensions must match");
    }
    return append(Node{
        .op = OpCode::MatMul,
        .inputs = {left, right},
        .shape = {left_node.shape[0], right_node.shape[1]},
        .name = std::move(name),
    });
}

NodeId Graph::add_sum_to_like(NodeId input, NodeId like, std::string name) {
    if (ops::broadcast_shape(node(like).shape, node(input).shape) != node(input).shape)
        throw std::invalid_argument("IR sum_to_like target cannot broadcast to input");
    return append(Node{.op=OpCode::SumToLike, .inputs={input,like},
        .shape=node(like).shape, .name=std::move(name)});
}

NodeId Graph::add_broadcast_like(NodeId input, NodeId like, std::string name) {
    if (ops::broadcast_shape(node(input).shape, node(like).shape) != node(like).shape)
        throw std::invalid_argument("IR broadcast_like input cannot broadcast to target");
    return append(Node{.op=OpCode::BroadcastLike, .inputs={input,like},
        .shape=node(like).shape, .name=std::move(name)});
}

NodeId Graph::add_sum_backward(NodeId input, NodeId like, std::size_t axis, std::string name) {
    auto expected = node(like).shape;
    if (axis >= expected.size()) throw std::out_of_range("IR sum_backward axis out of range");
    expected.erase(expected.begin() + static_cast<std::ptrdiff_t>(axis));
    if (node(input).shape != expected)
        throw std::invalid_argument("IR sum_backward gradient shape mismatch");
    return append(Node{.op=OpCode::SumBackward, .inputs={input,like},
        .shape=node(like).shape, .name=std::move(name), .attributes={axis}});
}

NodeId Graph::add_relu_backward(NodeId gradient, NodeId activation, std::string name) {
    if (node(gradient).shape != node(activation).shape)
        throw std::invalid_argument("IR relu_backward operands must have equal shapes");
    return append(Node{.op=OpCode::ReluBackward, .inputs={gradient,activation},
        .shape=node(gradient).shape, .name=std::move(name)});
}

const std::vector<Node>& Graph::nodes() const noexcept { return nodes_; }
const std::vector<NodeId>& Graph::input_ids() const noexcept { return input_ids_; }

void Graph::set_outputs(std::vector<NodeId> outputs) {
    if (outputs.empty()) throw std::invalid_argument("IR graph needs at least one output");
    for (const auto id : outputs) (void)node(id);
    outputs_.swap(outputs);
}

const std::vector<NodeId>& Graph::outputs() const noexcept { return outputs_; }

std::string Graph::dump() const {
    std::ostringstream stream;
    for (const Node& current : nodes_) {
        stream << '%' << current.id << " = " << to_string(current.op) << '(';
        for (std::size_t i = 0; i < current.inputs.size(); ++i) {
            if (i > 0) {
                stream << ", ";
            }
            stream << '%' << current.inputs[i];
        }
        stream << ")";
        if (!current.attributes.empty()) {
            stream << " {";
            for (std::size_t i = 0; i < current.attributes.size(); ++i) {
                if (i) stream << ",";
                stream << current.attributes[i];
            }
            stream << "}";
        }
        stream << " : [";
        for (std::size_t i = 0; i < current.shape.size(); ++i) {
            if (i > 0) {
                stream << 'x';
            }
            stream << current.shape[i];
        }
        stream << "]  # " << current.name << '\n';
    }
    return stream.str();
}

Tensor Interpreter::run(
    const Graph& graph,
    const std::vector<Tensor>& inputs,
    const NodeId output
) const {
    if (inputs.size() != graph.input_ids().size()) {
        throw std::invalid_argument("Interpreter input count mismatch");
    }
    if (output >= graph.nodes().size()) {
        throw std::out_of_range("Interpreter output id out of range");
    }

    std::vector<Tensor> values;
    values.reserve(graph.nodes().size());
    std::size_t next_input = 0;

    for (const Node& current : graph.nodes()) {
        switch (current.op) {
            case OpCode::Constant:
                values.push_back(constant_value(current));
                break;
            case OpCode::Input:
                if (inputs[next_input].shape() != current.shape) {
                    throw std::invalid_argument("Interpreter input shape mismatch");
                }
                values.push_back(inputs[next_input]);
                ++next_input;
                break;
            case OpCode::Add:
                values.push_back(ops::add(values.at(current.inputs[0]), values.at(current.inputs[1])));
                break;
            case OpCode::AddRelu:
                values.push_back(ops::add_relu(values.at(current.inputs[0]), values.at(current.inputs[1])));
                break;
            case OpCode::Multiply:
                values.push_back(ops::multiply(values.at(current.inputs[0]), values.at(current.inputs[1])));
                break;
            case OpCode::Sum:
                values.push_back(ops::reduce_sum(values.at(current.inputs[0]), current.attributes.at(0)));
                break;
            case OpCode::Transpose:
                values.push_back(ops::transpose(values.at(current.inputs[0]), current.attributes.at(0), current.attributes.at(1)));
                break;
            case OpCode::Relu:
                values.push_back(ops::relu(values.at(current.inputs[0])));
                break;
            case OpCode::MatMul:
                values.push_back(ops::matmul(values.at(current.inputs[0]), values.at(current.inputs[1])));
                break;
            case OpCode::SumToLike:
                values.push_back(ops::sum_to_like(values.at(current.inputs[0]), values.at(current.inputs[1])));
                break;
            case OpCode::BroadcastLike:
                values.push_back(ops::broadcast_like(values.at(current.inputs[0]), values.at(current.inputs[1])));
                break;
            case OpCode::SumBackward:
                values.push_back(ops::sum_backward(values.at(current.inputs[0]), values.at(current.inputs[1]), current.attributes.at(0)));
                break;
            case OpCode::ReluBackward:
                values.push_back(ops::relu_backward(values.at(current.inputs[0]), values.at(current.inputs[1])));
                break;
        }
    }

    return values.at(output);
}

std::vector<Tensor> Interpreter::run(
    const Graph& graph, const std::vector<Tensor>& inputs
) const {
    if (graph.outputs().empty()) throw std::invalid_argument("graph outputs not set");
    std::vector<Tensor> values;
    values.reserve(graph.outputs().size());
    for (const auto id : graph.outputs()) values.push_back(run(graph, inputs, id));
    return values;
}

}  // namespace tensorforge
