/**
 * @file inference_common.cpp
 * @brief Typed access to host tensors, the shared-tensor tuple and the allocation limit.
 */

#include "inference_common.h"

#include <algorithm>
#include <iostream>
#include <utils/logging/CLogger.h>

namespace ptafdeploy::inference
{
    namespace
    {
        [[nodiscard]] std::string QuoteTensorName(const std::string &name)
        {
            return name.empty() ? std::string{"<unnamed>"} : "'" + name + "'";
        }

        [[nodiscard]] std::string FormatShape(const std::vector<int64_t> &shape)
        {
            std::string text = "[";
            for (size_t i = 0U; i < shape.size(); ++i)
            {
                if (i > 0U)
                {
                    text += ',';
                }
                text += std::to_string(shape[i]);
            }

            return text + "]";
        }

        [[nodiscard]] std::vector<std::shared_ptr<STensorBuffer>>::const_iterator
        FindTensorByName(const std::vector<std::shared_ptr<STensorBuffer>> &tensors,
                         const std::string &name)
        {
            return std::find_if(tensors.begin(), tensors.end(),
                                [&name](const std::shared_ptr<STensorBuffer> &tensor)
                                { return tensor->descriptor.name == name; });
        }
    } // namespace

    namespace detail
    {
        size_t CheckTensorValueAccess(const STensorBuffer &tensor,
                                      const ETensorElementType requested_dtype)
        {
            const STensorDescriptor &descriptor = tensor.descriptor;
            if (descriptor.dtype != requested_dtype)
            {
                throw std::invalid_argument("Tensor " + QuoteTensorName(descriptor.name) +
                                            " holds " + ToString(descriptor.dtype) +
                                            " values; requested " + ToString(requested_dtype) +
                                            ".");
            }

            const size_t count = ComputeElementCount(descriptor.shape);
            const size_t expected_bytes = ComputeByteCount(descriptor);
            if (tensor.storage.size() != expected_bytes)
            {
                throw std::invalid_argument("Tensor " + QuoteTensorName(descriptor.name) +
                                            " stores " + std::to_string(tensor.storage.size()) +
                                            " bytes; shape " + FormatShape(descriptor.shape) +
                                            " needs " + std::to_string(expected_bytes) + ".");
            }

            return count;
        }

        STensorDescriptor MakeHostTensorDescriptor(std::string name, const ETensorElementType dtype,
                                                   std::vector<int64_t> shape,
                                                   const size_t value_count)
        {
            const size_t expected_count = ComputeElementCount(shape);
            if (value_count != expected_count)
            {
                throw std::invalid_argument("Tensor " + QuoteTensorName(name) + " has " +
                                            std::to_string(value_count) + " values; shape " +
                                            FormatShape(shape) + " needs " +
                                            std::to_string(expected_count) + ".");
            }

            return STensorDescriptor{std::move(name), dtype, std::move(shape),
                                     EMemoryLocation::host};
        }
    } // namespace detail

    STensorView MakeTensorView(const SFloatTensor &tensor)
    {
        STensorView view;
        view.descriptor.name = tensor.name;
        view.descriptor.dtype = ETensorElementType::float32;
        view.descriptor.shape = tensor.shape;
        view.descriptor.location = EMemoryLocation::host;
        view.data = tensor.values.empty() ? nullptr : tensor.values.data();
        view.bytes = tensor.values.size() * sizeof(float);
        return view;
    }

    STensorBuffer MakeTensorBuffer(const SFloatTensor &tensor)
    {
        return MakeTensorBuffer<float>(tensor.name, tensor.shape, tensor.values);
    }

    SFloatTensor MakeFloatTensor(const STensorBuffer &tensor)
    {
        const std::span<const float> values = GetTensorValues<float>(tensor);
        return SFloatTensor{tensor.descriptor.name, tensor.descriptor.shape,
                            std::vector<float>(values.begin(), values.end())};
    }

    CTensorTuple::CTensorTuple(std::vector<STensorBuffer> tensors)
    {
        tensors_.reserve(tensors.size());
        for (STensorBuffer &tensor : tensors)
        {
            append(std::make_shared<STensorBuffer>(std::move(tensor)));
        }
    }

    void CTensorTuple::append(std::shared_ptr<STensorBuffer> tensor)
    {
        // Python None and an empty MATLAB handle both arrive here as a null pointer.
        if (tensor == nullptr)
        {
            throw std::invalid_argument("Cannot append a null tensor to a tensor tuple.");
        }

        const std::string &name = tensor->descriptor.name;
        if (contains(name))
        {
            throw std::invalid_argument("Tensor tuple already holds a tensor named '" + name +
                                        "'.");
        }

        tensors_.push_back(std::move(tensor));
    }

    void CTensorTuple::append(const SFloatTensor &float_tensor)
    {
        append(std::make_shared<STensorBuffer>(MakeTensorBuffer(float_tensor)));
    }

    size_t CTensorTuple::size() const noexcept
    {
        return tensors_.size();
    }

    std::shared_ptr<STensorBuffer> CTensorTuple::get(const size_t index) const
    {
        if (index >= tensors_.size())
        {
            throw std::out_of_range("Tensor index " + std::to_string(index) +
                                    " is outside a tuple of " + std::to_string(tensors_.size()) +
                                    " tensor(s).");
        }

        return tensors_[index];
    }

    bool CTensorTuple::contains(const std::string &name) const
    {
        return !name.empty() && FindTensorByName(tensors_, name) != tensors_.end();
    }

    std::shared_ptr<STensorBuffer> CTensorTuple::getByName(const std::string &name) const
    {
        if (name.empty())
        {
            throw std::invalid_argument("Tensor lookup requires a non-empty name.");
        }

        const auto match = FindTensorByName(tensors_, name);
        if (match == tensors_.end())
        {
            throw std::invalid_argument("Tensor tuple has no tensor named '" + name + "'.");
        }

        return *match;
    }

    std::vector<std::string> CTensorTuple::names() const
    {
        std::vector<std::string> names;
        names.reserve(tensors_.size());
        for (const std::shared_ptr<STensorBuffer> &tensor : tensors_)
        {
            names.push_back(tensor->descriptor.name);
        }

        return names;
    }

    void CheckAllocationRequest(const std::uint64_t bytes, const std::uint64_t max_allocation_bytes,
                                const std::string_view operation)
    {
        if (max_allocation_bytes != 0U && bytes > max_allocation_bytes)
        {
            const std::string message =
                "Native allocation refused for " + std::string(operation) +
                ": requested_bytes=" + std::to_string(bytes) +
                ", max_allocation_bytes=" + std::to_string(max_allocation_bytes);
            static logging::CLogger logger("inference_common", logging::ELogLevel::Error,
                                           logging::ELogColorMode::Disabled, std::cout, std::cerr);
            static const bool environment_applied = logger.setLevelFromEnvironment();
            static_cast<void>(environment_applied);
            logger.error(message);
            throw std::runtime_error(message);
        }
    }
} // namespace ptafdeploy::inference
