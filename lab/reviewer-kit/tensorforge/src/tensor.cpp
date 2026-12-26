#include "tensorforge/tensor.hpp"

#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace tensorforge {
namespace {

std::size_t checked_numel(const std::vector<std::size_t>& shape) {
    std::size_t total = 1;
    for (const std::size_t dimension : shape) {
        if (dimension == 0) {
            throw std::invalid_argument("Tensor dimensions must be greater than zero");
        }
        if (total > std::numeric_limits<std::size_t>::max() / dimension) {
            throw std::overflow_error("Tensor element count overflow");
        }
        total *= dimension;
    }
    return total;
}

std::vector<std::size_t> row_major_strides(
    const std::vector<std::size_t>& shape
) {
    std::vector<std::size_t> strides(shape.size(), 1);
    for (std::size_t i = shape.size(); i-- > 1;) {
        strides[i - 1] = strides[i] * shape[i];
    }
    return strides;
}

}  // namespace

Tensor::Tensor(std::vector<std::size_t> shape, const float fill_value)
    : shape_(std::move(shape)),
      strides_(row_major_strides(shape_)),
      data_(checked_numel(shape_), fill_value) {}

Tensor Tensor::from_data(
    std::vector<std::size_t> shape,
    std::vector<float> values
) {
    const std::size_t expected = checked_numel(shape);
    if (values.size() != expected) {
        throw std::invalid_argument("Tensor data size does not match shape");
    }

    Tensor tensor(std::move(shape));
    tensor.data_ = std::move(values);
    return tensor;
}

const std::vector<std::size_t>& Tensor::shape() const noexcept { return shape_; }
const std::vector<std::size_t>& Tensor::strides() const noexcept { return strides_; }
std::size_t Tensor::rank() const noexcept { return shape_.size(); }
std::size_t Tensor::size() const noexcept { return data_.size(); }

void Tensor::reshape(std::vector<std::size_t> new_shape) {
    if (checked_numel(new_shape) != size()) {
        throw std::invalid_argument("reshape must preserve the number of elements");
    }
    auto new_strides = row_major_strides(new_shape);
    shape_.swap(new_shape);
    strides_.swap(new_strides);
}

float Tensor::at(const std::vector<std::size_t>& indices) const {
    return data_.at(offset(indices));
}

float& Tensor::at(const std::vector<std::size_t>& indices) {
    return data_.at(offset(indices));
}

float Tensor::operator[](const std::size_t flat_index) const {
    return data_.at(flat_index);
}

float& Tensor::operator[](const std::size_t flat_index) {
    return data_.at(flat_index);
}

std::span<const float> Tensor::data() const noexcept { return data_; }
std::span<float> Tensor::data() noexcept { return data_; }

std::size_t Tensor::offset(const std::vector<std::size_t>& indices) const {
    if (indices.size() != shape_.size()) {
        throw std::invalid_argument("Index rank does not match tensor rank");
    }

    std::size_t flat = 0;
    for (std::size_t i = 0; i < indices.size(); ++i) {
        if (indices[i] >= shape_[i]) {
            throw std::out_of_range("Tensor index out of range");
        }
        flat += indices[i] * strides_[i];
    }
    return flat;
}

std::string Tensor::debug_string() const {
    std::ostringstream stream;
    // Diagnostics use one decimal convention even when the host application
    // changes its global locale. This remains a preview, not serialization.
    stream.imbue(std::locale::classic());
    stream << "Tensor(shape=[";
    for (std::size_t i = 0; i < shape_.size(); ++i) {
        if (i > 0) {
            stream << ", ";
        }
        stream << shape_[i];
    }
    stream << "], data=[";
    for (std::size_t i = 0; i < data_.size(); ++i) {
        if (i > 0) {
            stream << ", ";
        }
        stream << data_[i];
    }
    stream << "])";
    return stream.str();
}

}  // namespace tensorforge
