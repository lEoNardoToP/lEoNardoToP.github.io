#pragma once

#include "tensorforge/tensor.hpp"

namespace tensorforge::ops {

// Right-aligned NumPy-style broadcasting; dimensions must agree or be 1.
[[nodiscard]] std::vector<std::size_t> broadcast_shape(const std::vector<std::size_t>& left, const std::vector<std::size_t>& right);
[[nodiscard]] Tensor add_relu(const Tensor& left, const Tensor& right);
[[nodiscard]] Tensor add_broadcast(const Tensor& left, const Tensor& right);
[[nodiscard]] Tensor multiply(const Tensor& left, const Tensor& right);
[[nodiscard]] Tensor reduce_sum(const Tensor& input, std::size_t axis);
[[nodiscard]] Tensor transpose(const Tensor& input, std::size_t first, std::size_t second);
[[nodiscard]] Tensor sum_to_like(const Tensor& input, const Tensor& like);
[[nodiscard]] Tensor broadcast_like(const Tensor& input, const Tensor& like);
[[nodiscard]] Tensor sum_backward(const Tensor& input, const Tensor& like, std::size_t axis);
[[nodiscard]] Tensor relu_backward(const Tensor& gradient, const Tensor& activation);


[[nodiscard]] Tensor add(const Tensor& left, const Tensor& right);
[[nodiscard]] Tensor relu(const Tensor& input);
[[nodiscard]] Tensor matmul(const Tensor& left, const Tensor& right);
// Explicit CPU alternative; preserves ascending-k accumulation per output.
// No automatic dispatch or speed guarantee is implied by tiling.
[[nodiscard]] Tensor matmul_tiled(const Tensor& left, const Tensor& right);
// Explicit bounded CPU threading: 1..32 workers, clamped to output rows.
// Threads own disjoint rows and join before return; reduction order is unchanged.
[[nodiscard]] Tensor matmul_tiled_parallel(const Tensor& left, const Tensor& right, std::size_t workers);

}  // namespace tensorforge::ops
