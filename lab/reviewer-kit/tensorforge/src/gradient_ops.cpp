#include "tensorforge/ops.hpp"
#include <stdexcept>

namespace tensorforge::ops {
namespace {
std::size_t projected_offset(const Tensor& smaller, const Tensor& larger, std::size_t linear) {
    std::size_t offset = 0;
    const auto leading = larger.rank() - smaller.rank();
    for (std::size_t axis = 0; axis < larger.rank(); ++axis) {
        const auto coordinate = linear / larger.strides()[axis];
        linear %= larger.strides()[axis];
        if (axis >= leading && smaller.shape()[axis - leading] != 1)
            offset += coordinate * smaller.strides()[axis - leading];
    }
    return offset;
}
} // namespace

Tensor sum_to_like(const Tensor& input, const Tensor& like) {
    if (broadcast_shape(like.shape(), input.shape()) != input.shape())
        throw std::invalid_argument("sum_to_like target cannot broadcast to input");
    Tensor result(like.shape());
    // A single ascending source traversal makes the f32 accumulation order
    // explicit, including missing leading axes and singleton dimensions.
    for (std::size_t i = 0; i < input.size(); ++i)
        result[projected_offset(result, input, i)] += input[i];
    return result;
}

Tensor broadcast_like(const Tensor& input, const Tensor& like) {
    if (broadcast_shape(input.shape(), like.shape()) != like.shape())
        throw std::invalid_argument("broadcast_like input cannot broadcast to target");
    Tensor result(like.shape());
    for (std::size_t i = 0; i < result.size(); ++i)
        result[i] = input[projected_offset(input, result, i)];
    return result;
}

Tensor sum_backward(const Tensor& input, const Tensor& like, std::size_t axis) {
    auto expected = like.shape();
    if (axis >= expected.size()) throw std::out_of_range("sum_backward axis out of range");
    expected.erase(expected.begin() + static_cast<std::ptrdiff_t>(axis));
    if (input.shape() != expected) throw std::invalid_argument("sum_backward gradient shape mismatch");
    Tensor result(like.shape());
    for (std::size_t linear = 0; linear < result.size(); ++linear) {
        auto remainder = linear;
        std::size_t source = 0, source_axis = 0;
        for (std::size_t dim = 0; dim < result.rank(); ++dim) {
            const auto coordinate = remainder / result.strides()[dim];
            remainder %= result.strides()[dim];
            if (dim != axis) source += coordinate * input.strides()[source_axis++];
        }
        result[linear] = input[source];
    }
    return result;
}

Tensor relu_backward(const Tensor& gradient, const Tensor& activation) {
    if (gradient.shape() != activation.shape())
        throw std::invalid_argument("relu_backward operands must have equal shapes");
    Tensor result(gradient.shape());
    for (std::size_t i = 0; i < result.size(); ++i)
        result[i] = activation[i] > 0.0F ? gradient[i] : 0.0F;
    return result;
}
} // namespace tensorforge::ops
