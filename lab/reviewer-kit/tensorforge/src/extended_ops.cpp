#include "tensorforge/ops.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tensorforge::ops {

std::vector<std::size_t> broadcast_shape(
    const std::vector<std::size_t>& left,
    const std::vector<std::size_t>& right
) {
    const auto rank = std::max(left.size(), right.size());
    std::vector<std::size_t> output(rank, 1);
    for (std::size_t axis = 0; axis < rank; ++axis) {
        const auto l = axis < rank - left.size() ? 1 : left[axis - (rank - left.size())];
        const auto r = axis < rank - right.size() ? 1 : right[axis - (rank - right.size())];
        if (l != r && l != 1 && r != 1)
            throw std::invalid_argument("incompatible broadcast dimensions");
        output[axis] = std::max(l, r);
    }
    return output;
}

namespace {

template <typename Function>
Tensor elementwise(const Tensor& left, const Tensor& right, Function function) {
    Tensor result(broadcast_shape(left.shape(), right.shape()));
    const auto rank = result.rank();
    for (std::size_t linear = 0; linear < result.size(); ++linear) {
        std::size_t remainder = linear;
        std::size_t left_offset = 0;
        std::size_t right_offset = 0;
        for (std::size_t axis = 0; axis < rank; ++axis) {
            const auto coordinate = remainder / result.strides()[axis];
            remainder %= result.strides()[axis];
            if (axis >= rank - left.rank()) {
                const auto source_axis = axis - (rank - left.rank());
                left_offset += (left.shape()[source_axis] == 1 ? 0 : coordinate)
                             * left.strides()[source_axis];
            }
            if (axis >= rank - right.rank()) {
                const auto source_axis = axis - (rank - right.rank());
                right_offset += (right.shape()[source_axis] == 1 ? 0 : coordinate)
                              * right.strides()[source_axis];
            }
        }
        result[linear] = function(left[left_offset], right[right_offset]);
    }
    return result;
}

} // namespace

Tensor add_broadcast(const Tensor& left, const Tensor& right) {
    return elementwise(left, right, [](float a, float b) { return a + b; });
}

Tensor add_relu(const Tensor& left, const Tensor& right) {
    return elementwise(left, right, [](float a, float b) {
        const float sum = a + b;
        return std::max(0.0F, sum);
    });
}

Tensor multiply(const Tensor& left, const Tensor& right) {
    return elementwise(left, right, [](float a, float b) { return a * b; });
}

Tensor reduce_sum(const Tensor& input, std::size_t axis) {
    if (axis >= input.rank()) throw std::out_of_range("reduction axis out of range");
    auto shape = input.shape();
    shape.erase(shape.begin() + static_cast<std::ptrdiff_t>(axis));
    Tensor output(shape);
    for (std::size_t linear = 0; linear < input.size(); ++linear) {
        std::size_t remainder = linear;
        std::size_t dst = 0;
        std::size_t dst_axis = 0;
        for (std::size_t i = 0; i < input.rank(); ++i) {
            const auto coordinate = remainder / input.strides()[i];
            remainder %= input.strides()[i];
            if (i != axis) dst += coordinate * output.strides()[dst_axis++];
        }
        output[dst] += input[linear];
    }
    return output;
}

Tensor transpose(const Tensor& input, std::size_t first, std::size_t second) {
    if (first >= input.rank() || second >= input.rank())
        throw std::out_of_range("transpose axis out of range");
    auto shape = input.shape();
    std::swap(shape[first], shape[second]);
    Tensor result(shape);
    for (std::size_t linear = 0; linear < result.size(); ++linear) {
        std::vector<std::size_t> coords(result.rank());
        std::size_t remainder = linear;
        for (std::size_t i = 0; i < result.rank(); ++i) {
            coords[i] = remainder / result.strides()[i];
            remainder %= result.strides()[i];
        }
        std::swap(coords[first], coords[second]);
        result[linear] = input.at(coords);
    }
    return result;
}

} // namespace tensorforge::ops
