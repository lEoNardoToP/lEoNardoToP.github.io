#include "tensorforge/registry.hpp"

#include <array>
#include <bit>
#include <stdexcept>
#include <utility>

namespace tensorforge {
namespace {
constexpr std::array<OperationInfo, 13> operations{{
    {OpCode::Input, "input", 0, 0},
    {OpCode::Add, "add", 2, 0},
    {OpCode::Multiply, "multiply", 2, 0},
    {OpCode::Relu, "relu", 1, 0},
    {OpCode::MatMul, "matmul", 2, 0},
    {OpCode::Sum, "sum", 1, 1},
    {OpCode::Transpose, "transpose", 1, 2},
    {OpCode::Constant, "constant", 0, 0},
    {OpCode::AddRelu, "add_relu", 2, 0},
    {OpCode::SumToLike, "sum_to_like", 2, 0},
    {OpCode::BroadcastLike, "broadcast_like", 2, 0},
    {OpCode::SumBackward, "sum_backward", 2, 1},
    {OpCode::ReluBackward, "relu_backward", 2, 0},
}};

constexpr bool unique_operations() {
    for (std::size_t i = 0; i < operations.size(); ++i)
        for (std::size_t j = i + 1; j < operations.size(); ++j)
            if (operations[i].opcode == operations[j].opcode || operations[i].name == operations[j].name)
                return false;
    return true;
}
static_assert(unique_operations(), "operation names and opcodes must be unique");
} // namespace

std::span<const OperationInfo> registered_operations() noexcept { return operations; }

const OperationInfo& operation_info(OpCode opcode) {
    for (const auto& info : operations) if (info.opcode == opcode) return info;
    throw std::logic_error("Unknown opcode");
}

const OperationInfo& operation_info(std::string_view name) {
    for (const auto& info : operations) if (info.name == name) return info;
    throw std::invalid_argument("unknown opcode: " + std::string(name));
}

void validate_operation_signature(OpCode opcode, std::size_t operands, std::size_t attributes) {
    const auto& info = operation_info(opcode);
    if (operands != info.operands || attributes != info.attributes)
        throw std::invalid_argument(std::string(info.name) + " requires " +
            std::to_string(info.operands) + " operands and " +
            std::to_string(info.attributes) + " attributes");
}

NodeId build_registered_operation(Graph& graph, OpCode opcode,
    const std::vector<NodeId>& inputs, const std::vector<std::size_t>& attrs,
    const std::vector<std::size_t>& shape, std::string name,
    const std::vector<std::uint32_t>& bits) {
    // Validate before indexing operands and before any graph mutation.
    validate_operation_signature(opcode, inputs.size(), attrs.size());
    if (opcode != OpCode::Constant && !bits.empty())
        throw std::invalid_argument("only constant nodes may carry constant payloads");
    switch (opcode) {
        case OpCode::Constant: {
            std::vector<float> values;
            values.reserve(bits.size());
            for (auto value : bits) values.push_back(std::bit_cast<float>(value));
            return graph.add_constant(Tensor::from_data(shape, std::move(values)), std::move(name));
        }
        case OpCode::Input: return graph.add_input(shape, std::move(name));
        case OpCode::Add: return graph.add_add(inputs[0], inputs[1], std::move(name));
        case OpCode::AddRelu: return graph.add_add_relu(inputs[0], inputs[1], std::move(name));
        case OpCode::Multiply: return graph.add_multiply(inputs[0], inputs[1], std::move(name));
        case OpCode::Relu: return graph.add_relu(inputs[0], std::move(name));
        case OpCode::MatMul: return graph.add_matmul(inputs[0], inputs[1], std::move(name));
        case OpCode::Sum: return graph.add_sum(inputs[0], attrs[0], std::move(name));
        case OpCode::Transpose: return graph.add_transpose(inputs[0], attrs[0], attrs[1], std::move(name));
        case OpCode::SumToLike: return graph.add_sum_to_like(inputs[0], inputs[1], std::move(name));
        case OpCode::BroadcastLike: return graph.add_broadcast_like(inputs[0], inputs[1], std::move(name));
        case OpCode::SumBackward: return graph.add_sum_backward(inputs[0], inputs[1], attrs[0], std::move(name));
        case OpCode::ReluBackward: return graph.add_relu_backward(inputs[0], inputs[1], std::move(name));
    }
    throw std::logic_error("Unknown opcode");
}
} // namespace tensorforge
