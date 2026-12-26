#include "tensorforge/ir.hpp"
#include "tensorforge/ops.hpp"
#include "tensorforge/tensor.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <locale>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(const bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void require_close(const float actual, const float expected) {
    require(std::fabs(actual - expected) < 1.0e-5F, "float comparison failed");
}

void test_layout_and_indexing() {
    tensorforge::Tensor tensor({2, 3});
    require(tensor.size() == 6, "incorrect tensor size");
    require(tensor.strides() == std::vector<std::size_t>({3, 1}), "incorrect strides");
    tensor.at({1, 2}) = 7.0F;
    require_close(tensor[5], 7.0F);
}

class CommaNumbers final : public std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
    char do_thousands_sep() const override { return '.'; }
    std::string do_grouping() const override { return "\3"; }
};

void test_diagnostic_formatting() {
    require(tensorforge::Tensor::from_data({}, {-2.5F}).debug_string() ==
                "Tensor(shape=[], data=[-2.5])", "scalar formatting");
    auto matrix = tensorforge::Tensor::from_data({2, 2}, {1, -2.5F, 0, 4.25F});
    require(matrix.debug_string() ==
                "Tensor(shape=[2, 2], data=[1, -2.5, 0, 4.25])", "matrix formatting");
    matrix.reshape({1, 2, 2});
    require(matrix.debug_string() ==
                "Tensor(shape=[1, 2, 2], data=[1, -2.5, 0, 4.25])", "reshape formatting");
    matrix[0] = 8;
    require(matrix.debug_string() ==
                "Tensor(shape=[1, 2, 2], data=[8, -2.5, 0, 4.25])", "updated data formatting");

    // A synthetic locale makes this regression portable: no installed OS
    // language packs are required, and stack unwinding restores global state.
    struct RestoreLocale {
        std::locale original = std::locale();
        ~RestoreLocale() { std::locale::global(original); }
    } restore;
    std::locale::global(std::locale(restore.original, new CommaNumbers));
    const auto vector = tensorforge::Tensor::from_data({2}, {1234.5F, -0.25F});
    require(vector.debug_string() ==
                "Tensor(shape=[2], data=[1234.5, -0.25])", "locale-independent values");
    const auto long_shape = tensorforge::Tensor({1000}).debug_string();
    require(long_shape.starts_with("Tensor(shape=[1000], data=[0, 0"),
            "locale-independent dimensions");
    require(long_shape.ends_with("0])"), "diagnostic terminator");
    require(vector[0] == 1234.5F && vector[1] == -0.25F,
            "formatting must preserve tensor data");
}

void test_ops() {
    const auto left = tensorforge::Tensor::from_data({2, 2}, {1, 2, 3, 4});
    const auto right = tensorforge::Tensor::from_data({2, 2}, {5, 6, 7, 8});
    const auto sum = tensorforge::ops::add(left, right);
    require_close(sum.at({1, 1}), 12.0F);
    const auto product = tensorforge::ops::matmul(left, right);
    require_close(product.at({0, 0}), 19.0F);
    require_close(product.at({1, 1}), 50.0F);
}

void test_ir_interpreter() {
    tensorforge::Graph graph;
    const auto x = graph.add_input({2, 2}, "x");
    const auto w = graph.add_input({2, 2}, "w");
    const auto product = graph.add_matmul(x, w, "matmul");
    const auto activated = graph.add_relu(product, "relu");

    const auto x_value = tensorforge::Tensor::from_data({2, 2}, {1, -2, 3, 4});
    const auto w_value = tensorforge::Tensor::from_data({2, 2}, {2, 1, -1, 2});
    const auto result = tensorforge::Interpreter{}.run(graph, {x_value, w_value}, activated);

    require_close(result.at({0, 0}), 4.0F);
    require_close(result.at({0, 1}), 0.0F);
    require_close(result.at({1, 0}), 2.0F);
    require_close(result.at({1, 1}), 11.0F);
}

}  // namespace

int main() {
    try {
        test_layout_and_indexing();
        test_diagnostic_formatting();
        test_ops();
        test_ir_interpreter();
        std::cout << "All TensorForge tests passed.\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "Test failure: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
