#include "tensorforge/ir.hpp"
#include "tensorforge/registry.hpp"

#include <charconv>
#include <algorithm>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tensorforge {
namespace {

std::size_t integer(std::istringstream& in, const char* field) {
    std::string raw;
    if (!(in >> raw)) throw std::invalid_argument(std::string("missing ") + field);
    std::size_t value{};
    const auto [end, error] = std::from_chars(raw.data(), raw.data() + raw.size(), value);
    if (error != std::errc{} || end != raw.data() + raw.size())
        throw std::invalid_argument(std::string("invalid ") + field + ": " + raw);
    return value;
}

void nothing_else(std::istringstream& in) {
    std::string extra;
    if (in >> extra) throw std::invalid_argument("unexpected trailing token: " + extra);
}

std::vector<std::size_t> numbers(std::istringstream& in, std::size_t count, const char* name,
                               std::size_t maximum = 32) {
    if (count > maximum) throw std::invalid_argument(std::string(name) + " exceeds element limit");
    std::vector<std::size_t> values;
    values.reserve(count);
    for (std::size_t i = 0; i < count; ++i) values.push_back(integer(in, name));
    return values;
}

} // namespace

// Canonical, versioned ASCII grammar:
// TFIR 1
// %ID OP "NAME" f32 RANK DIMS... NINPUT IDS... NATTR ATTRS...
// OUTPUTS COUNT IDS...
// TFIR 2 adds NCONST UINT32_BITS... to every node, including a zero count
// for nonconstant nodes. TFIR 3 keeps that grammar and permits add_relu.
// TFIR 4 adds explicit gradient primitives with the same payload grammar.
// Other graphs keep their minimum TFIR 1/2/3 encoding.
// The parser rebuilds graph nodes through normal checked builders.
std::string Graph::serialize() const {
    if (outputs_.empty()) throw std::invalid_argument("cannot serialize graph without outputs");
    std::ostringstream out;
    out.imbue(std::locale::classic());
    const bool gradients = std::any_of(nodes_.begin(), nodes_.end(), [](const auto& node) {
        return node.op == OpCode::SumToLike || node.op == OpCode::BroadcastLike ||
               node.op == OpCode::SumBackward || node.op == OpCode::ReluBackward;
    });
    const bool fused = std::any_of(nodes_.begin(), nodes_.end(), [](const auto& node) {
        return node.op == OpCode::AddRelu;
    });
    const bool payloads = gradients || fused || std::any_of(nodes_.begin(), nodes_.end(), [](const auto& node) {
        return node.op == OpCode::Constant;
    });
    out << (gradients ? "TFIR 4\n" : fused ? "TFIR 3\n" : payloads ? "TFIR 2\n" : "TFIR 1\n");
    for (const auto& node : nodes_) {
        out << '%' << node.id << ' ' << to_string(node.op) << ' '
            << std::quoted(node.name) << ' ' << to_string(node.dtype) << ' '
            << node.shape.size();
        for (auto dim : node.shape) out << ' ' << dim;
        out << ' ' << node.inputs.size();
        for (auto id : node.inputs) out << ' ' << id;
        out << ' ' << node.attributes.size();
        for (auto value : node.attributes) out << ' ' << value;
        if (payloads) {
            out << ' ' << node.constant_bits.size();
            for (auto bits : node.constant_bits) out << ' ' << bits;
        }
        out << '\n';
    }
    out << "OUTPUTS " << outputs_.size();
    for (auto id : outputs_) out << ' ' << id;
    out << '\n';
    return out.str();
}

Graph Graph::parse(std::string_view source) {
    std::istringstream file{std::string(source)};
    std::string line;
    std::size_t line_number = 0;
    if (!std::getline(file, line) || (line != "TFIR 1" && line != "TFIR 2" && line != "TFIR 3" && line != "TFIR 4"))
        throw std::invalid_argument("TFIR line 1: expected 'TFIR 1', 'TFIR 2', 'TFIR 3' or 'TFIR 4' header");
    const bool gradients = line == "TFIR 4";
    const bool fused = gradients || line == "TFIR 3";
    const bool payloads = fused || line == "TFIR 2";
    ++line_number;
    Graph graph;
    bool saw_outputs = false;
    while (std::getline(file, line)) {
        ++line_number;
        if (line.empty()) throw std::invalid_argument(
            "TFIR line " + std::to_string(line_number) + ": blank line");
        std::istringstream tokens(line);
        tokens.imbue(std::locale::classic());
        std::string op;
        std::string name;
        std::string shape_text = "<unknown>";
        try {
            std::string marker;
            if (!(tokens >> marker)) throw std::invalid_argument("missing node marker");
            if (saw_outputs) throw std::invalid_argument("data after graph outputs");
            if (marker == "OUTPUTS") {
                const auto count = integer(tokens, "output count");
                if (count == 0) throw std::invalid_argument("empty graph output list");
                auto outputs = numbers(tokens, count, "outputs", source.size());
                nothing_else(tokens);
                graph.set_outputs(std::move(outputs));
                saw_outputs = true;
                continue;
            }
            if (marker.size() < 2 || marker[0] != '%')
                throw std::invalid_argument("expected %NODE_ID or OUTPUTS");
            std::istringstream node_stream(marker.substr(1));
            const auto id = integer(node_stream, "node ID");
            nothing_else(node_stream);
            if (id != graph.nodes().size())
                throw std::invalid_argument("node identifiers must be consecutive and topological");
            if (!(tokens >> op)) throw std::invalid_argument("missing opcode");
            tokens >> std::ws;
            if (tokens.peek() != '"') throw std::invalid_argument("expected quoted node name");
            if (!(tokens >> std::quoted(name))) throw std::invalid_argument("missing quoted node name");
            std::string dtype;
            if (!(tokens >> dtype) || dtype != "f32")
                throw std::invalid_argument("unsupported dtype (expected f32)");
            const auto shape = numbers(tokens, integer(tokens, "rank"), "shape", source.size());
            shape_text = "[";
            for (std::size_t i = 0; i < shape.size(); ++i) {
                if (i) shape_text += "x";
                shape_text += std::to_string(shape[i]);
            }
            shape_text += "]";
            const auto inputs = numbers(tokens, integer(tokens, "input count"), "inputs");
            const auto attrs = numbers(tokens, integer(tokens, "attribute count"), "attributes");
            std::vector<std::uint32_t> bits;
            if (payloads) {
                // A count cannot exceed the entire source's character count.
                // Bound it before reserve(), without limiting valid tensors
                // to the small axis-metadata limit used by TFIR 1.
                const auto raw = numbers(tokens, integer(tokens, "constant count"),
                                         "constant payload", source.size());
                bits.reserve(raw.size());
                for (auto value : raw) {
                    if (value > std::numeric_limits<std::uint32_t>::max())
                        throw std::invalid_argument("constant payload exceeds f32 bit width");
                    bits.push_back(static_cast<std::uint32_t>(value));
                }
            }
            nothing_else(tokens);

            const auto& registered = operation_info(op);
            if (registered.opcode == OpCode::Constant && !payloads)
                throw std::invalid_argument("constant nodes require TFIR 2 or newer");
            if (registered.opcode == OpCode::AddRelu && !fused)
                throw std::invalid_argument("add_relu nodes require TFIR 3");
            if (!gradients && (registered.opcode == OpCode::SumToLike ||
                    registered.opcode == OpCode::BroadcastLike || registered.opcode == OpCode::SumBackward ||
                    registered.opcode == OpCode::ReluBackward))
                throw std::invalid_argument("gradient primitives require TFIR 4");
            const auto added = build_registered_operation(
                graph, registered.opcode, inputs, attrs, shape, name, bits);
            if (graph.nodes().at(added).shape != shape)
                throw std::invalid_argument("declared shape disagrees with inferred shape");
        } catch (const std::exception& error) {
            throw std::invalid_argument(
                "TFIR line " + std::to_string(line_number) +
                " node=" + (name.empty() ? "<unknown>" : name) +
                " op=" + (op.empty() ? "<none>" : op) +
                " shape=" + shape_text + ": " + error.what()
            );
        }
    }
    if (!saw_outputs) throw std::invalid_argument("TFIR missing OUTPUTS declaration");
    return graph;
}

} // namespace tensorforge
