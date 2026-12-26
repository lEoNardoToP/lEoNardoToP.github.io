#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace tensorforge {

class Tensor {
public:
    explicit Tensor(std::vector<std::size_t> shape, float fill_value = 0.0F);

    static Tensor from_data(
        std::vector<std::size_t> shape,
        std::vector<float> values
    );

    [[nodiscard]] const std::vector<std::size_t>& shape() const noexcept;
    [[nodiscard]] const std::vector<std::size_t>& strides() const noexcept;
    [[nodiscard]] std::size_t rank() const noexcept;
    [[nodiscard]] std::size_t size() const noexcept;
    // Reshaping adjusts metadata only; the number of elements is invariant.
    void reshape(std::vector<std::size_t> new_shape);

    [[nodiscard]] float at(const std::vector<std::size_t>& indices) const;
    float& at(const std::vector<std::size_t>& indices);

    [[nodiscard]] float operator[](std::size_t flat_index) const;
    float& operator[](std::size_t flat_index);

    [[nodiscard]] std::span<const float> data() const noexcept;
    [[nodiscard]] std::span<float> data() noexcept;

    // Row-major diagnostic preview with classic-locale numbers. Float output
    // uses default stream precision; this is not a lossless tensor data format.
    [[nodiscard]] std::string debug_string() const;

private:
    std::vector<std::size_t> shape_;
    std::vector<std::size_t> strides_;
    std::vector<float> data_;

    [[nodiscard]] std::size_t offset(
        const std::vector<std::size_t>& indices
    ) const;
};

}  // namespace tensorforge
