#pragma once

#include "tensorforge/ir.hpp"
#include <span>

namespace tensorforge {

struct OperationInfo {
    OpCode opcode;
    std::string_view name;
    std::size_t operands;
    std::size_t attributes;
};

// Immutable built-ins. Registration is not a plugin-loading or kernel ABI.
[[nodiscard]] std::span<const OperationInfo> registered_operations() noexcept;
[[nodiscard]] const OperationInfo& operation_info(OpCode opcode);
[[nodiscard]] const OperationInfo& operation_info(std::string_view name);
void validate_operation_signature(OpCode opcode, std::size_t operands, std::size_t attributes);

// Shape is explicit for Input/Constant; other shapes are inferred by checked
// graph builders. Callers parsing a declared result shape compare it afterward.
[[nodiscard]] NodeId build_registered_operation(
    Graph& graph, OpCode opcode, const std::vector<NodeId>& operands,
    const std::vector<std::size_t>& attributes,
    const std::vector<std::size_t>& input_shape, std::string name,
    const std::vector<std::uint32_t>& constant_bits = {}
);

} // namespace tensorforge
