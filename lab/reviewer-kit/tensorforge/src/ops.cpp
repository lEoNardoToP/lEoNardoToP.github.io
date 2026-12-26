#include "tensorforge/ops.hpp"

#include <algorithm>
#include <stdexcept>
#include <thread>

namespace tensorforge::ops {

Tensor add(const Tensor& left, const Tensor& right) {
    return add_broadcast(left, right);
}

Tensor relu(const Tensor& input) {
    Tensor output(input.shape());
    for (std::size_t i = 0; i < output.size(); ++i) {
        output[i] = std::max(0.0F, input[i]);
    }
    return output;
}

Tensor matmul(const Tensor& left, const Tensor& right) {
    if (left.rank() != 2 || right.rank() != 2) {
        throw std::invalid_argument("matmul currently supports rank-2 tensors only");
    }

    const std::size_t rows = left.shape()[0];
    const std::size_t inner = left.shape()[1];
    const std::size_t right_inner = right.shape()[0];
    const std::size_t columns = right.shape()[1];

    if (inner != right_inner) {
        throw std::invalid_argument("matmul inner dimensions must match");
    }

    Tensor output({rows, columns});
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            float value = 0.0F;
            for (std::size_t k = 0; k < inner; ++k) {
                value += left.at({row, k}) * right.at({k, column});
            }
            output.at({row, column}) = value;
        }
    }
    return output;
}

namespace {
void tiled_rows(std::span<const float> a, std::span<const float> b, std::span<float> c,
                std::size_t inner, std::size_t columns, std::size_t begin, std::size_t end) {
    constexpr std::size_t tile = 32;
    // Row/k/column traversal reuses an A value across contiguous B and C
    // cells. K tiles and their elements remain ascending for every output;
    // do not parallelize the reduction or reassociate partial sums here.
    for (std::size_t row_start = begin; row_start < end;) {
        const auto row_end = row_start + std::min(tile, end - row_start);
        for (std::size_t col_start = 0; col_start < columns;) {
            const auto col_end = col_start + std::min(tile, columns - col_start);
            for (std::size_t k_start = 0; k_start < inner;) {
                const auto k_end = k_start + std::min(tile, inner - k_start);
                for (auto row = row_start; row < row_end; ++row)
                    for (auto k = k_start; k < k_end; ++k) {
                        const auto value = a[row * inner + k];
                        for (auto column = col_start; column < col_end; ++column)
                            c[row * columns + column] += value * b[k * columns + column];
                    }
                k_start = k_end;
            }
            col_start = col_end;
        }
        row_start = row_end;
    }
}

void validate_matmul(const Tensor& left, const Tensor& right) {
    if (left.rank() != 2 || right.rank() != 2 || left.shape()[1] != right.shape()[0])
        throw std::invalid_argument("tiled matmul needs compatible rank-2 tensors");
}
} // namespace

Tensor matmul_tiled(const Tensor& left, const Tensor& right) {
    validate_matmul(left, right);
    Tensor output({left.shape()[0], right.shape()[1]});
    tiled_rows(left.data(), right.data(), output.data(), left.shape()[1], right.shape()[1],
               0, left.shape()[0]);
    return output;
}

Tensor matmul_tiled_parallel(const Tensor& left, const Tensor& right, std::size_t workers) {
    validate_matmul(left, right);
    if (workers == 0 || workers > 32)
        throw std::invalid_argument("matmul worker count must be between 1 and 32");
    const auto rows = left.shape()[0], inner = left.shape()[1], columns = right.shape()[1];
    workers = std::min(workers, rows);
    Tensor output({rows, columns});
    const auto a = left.data(), b = right.data();
    const auto c = output.data();
    auto boundary = [=](std::size_t index) {
        return (rows / workers) * index + std::min(index, rows % workers);
    };
    {
        // Destruction joins every worker before output can move or return,
        // even without NRVO. Partial thread-creation failure also joins the
        // already-started workers before output storage is destroyed.
        std::vector<std::jthread> threads;
        threads.reserve(workers - 1);
        for (std::size_t worker = 0; worker + 1 < workers; ++worker) {
            const auto begin = boundary(worker), end = boundary(worker + 1);
            threads.emplace_back([=] { tiled_rows(a, b, c, inner, columns, begin, end); });
        }
        tiled_rows(a, b, c, inner, columns, boundary(workers - 1), rows);
    }
    return output;
}

}  // namespace tensorforge::ops
