// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include <cstring>
#include <limits>
#include <vector>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/opbuilder/base_op_builder.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_utils.h"

namespace onnxruntime {
namespace qnn {

namespace {

struct DftConfig {
  TensorInfo signal;
  std::vector<uint32_t> output_shape;
  std::vector<uint32_t> permutation;
  std::vector<uint32_t> inverse_permutation;
  uint32_t batch = 1;
  uint32_t signal_length = 0;
  uint32_t normalized_length = 0;
  uint32_t length = 0;
  uint32_t bins = 0;
  uint32_t components = 0;
  bool inverse = false;
  bool onesided = false;
  bool inverse_real = false;
};

bool IsDftIdentityPerm(const std::vector<uint32_t>& perm) {
  for (size_t i = 0; i < perm.size(); ++i) {
    if (perm[i] != static_cast<uint32_t>(i)) {
      return false;
    }
  }
  return true;
}

// QNN client-buffer byte counts are uint32, including for graph inputs/outputs.
// Bound generated native tensors as well as constants before creating any wrappers.
Ort::Status CheckDftTensorSize(const std::vector<uint32_t>& shape) {
  constexpr uint64_t max_elements = std::numeric_limits<uint32_t>::max() / sizeof(float);
  uint64_t elements = 1;
  for (uint32_t dimension : shape) {
    RETURN_IF(dimension == 0 || elements > max_elements / dimension,
              "DFT tensor dimensions must be positive and its FP32 byte count must fit in uint32.");
    elements *= dimension;
  }
  RETURN_IF(elements > std::numeric_limits<size_t>::max() / sizeof(float),
            "DFT tensor byte count exceeds the host size limit.");
  return Ort::Status();
}

Ort::Status GetDftShape(const OrtNodeUnitIODef& tensor, std::vector<uint32_t>& shape) {
  RETURN_IF_NOT(tensor.shape.has_value() && tensor.shape->size() >= 2 &&
                    tensor.shape->size() <= std::numeric_limits<uint32_t>::max(),
                "DFT requires a static tensor shape of rank at least two.");
  for (int64_t dimension : *tensor.shape) {
    RETURN_IF(dimension <= 0 || dimension > std::numeric_limits<uint32_t>::max(),
              "DFT tensor dimensions must be positive static values that fit in uint32.");
    shape.push_back(static_cast<uint32_t>(dimension));
  }
  return CheckDftTensorSize(shape);
}

Ort::Status ReadDftScalar(QnnModelWrapper& model, const OrtNodeUnitIODef& input,
                          const char* parameter, bool allow_int32, int64_t& value) {
  const std::string prefix = std::string("DFT ") + parameter;
  RETURN_IF_NOT(input.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
                    (allow_int32 && input.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32),
                (prefix + (allow_int32 ? " must be int32 or int64." : " must be int64.")).c_str());
  // GetTensorInfo normalizes ONNX scalars to QNN shape [1], so inspect the ONNX rank directly.
  RETURN_IF_NOT(input.shape.has_value() && input.shape->empty() && !input.quant_param.has_value(),
                (prefix + " must be an unquantized scalar.").c_str());
  RETURN_IF_NOT(model.IsConstantInput(input.name), (prefix + " must be a constant initializer.").c_str());
  const OrtValueInfo* initializer = model.GetConstantTensor(input.name);
  RETURN_IF(initializer == nullptr, (prefix + " initializer must not be null.").c_str());

  const bool is_int32 = input.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
  const size_t byte_count = is_int32 ? sizeof(int32_t) : sizeof(int64_t);
  std::vector<uint8_t> bytes;
  RETURN_IF_ERROR(model.UnpackInitializerData(initializer, bytes, true, byte_count));
  RETURN_IF(bytes.size() != byte_count, (prefix + " initializer has an invalid byte count.").c_str());
  if (is_int32) {
    int32_t scalar = 0;
    std::memcpy(&scalar, bytes.data(), sizeof(scalar));
    value = scalar;
  } else {
    std::memcpy(&value, bytes.data(), sizeof(value));
  }
  return Ort::Status();
}

Ort::Status ParseDftConfig(QnnModelWrapper& model, const OrtNodeUnit& node, DftConfig& config) {
  RETURN_IF(model.GetQnnBackendType() != QnnBackendType::HTP, "DFT requires the HTP backend.");
  RETURN_IF(node.UnitType() != OrtNodeUnit::Type::SingleNode, "DFT does not support QDQ node groups.");
  const auto& inputs = node.Inputs();
  const auto& outputs = node.Outputs();
  RETURN_IF_NOT(!inputs.empty() && inputs[0].Exists() && inputs.size() <= 3 &&
                    outputs.size() == 1 && outputs[0].Exists(),
                "DFT requires a signal input and exactly one output.");
  RETURN_IF_NOT(inputs[0].type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
                    outputs[0].type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
                    !inputs[0].quant_param.has_value() && !outputs[0].quant_param.has_value(),
                "DFT requires unquantized FP32 input and output.");

  // A shared/graph output can prevent the selector from absorbing its Q node.
  // Check direct quantization edges too so those graphs retain the same fallback.
  const Ort::ConstNode original_node(&node.GetNode());
  const auto original_inputs = original_node.GetInputs();
  const auto original_outputs = original_node.GetOutputs();
  RETURN_IF_NOT(!original_inputs.empty() && original_outputs.size() == 1,
                "DFT requires a signal input and exactly one output.");
  const OrtNode* signal_producer = nullptr;
  ORT_CXX_RETURN_ON_API_FAIL(model.GetOrtApi().ValueInfo_GetValueProducer(original_inputs[0],
                                                                          &signal_producer, nullptr));
  RETURN_IF(signal_producer != nullptr && Ort::ConstNode(signal_producer).GetOperatorType() == "DequantizeLinear",
            "DFT does not support a dequantized signal input.");
  for (const auto& consumer : original_outputs[0].GetConsumers()) {
    RETURN_IF(consumer.node != nullptr && Ort::ConstNode(consumer.node).GetOperatorType() == "QuantizeLinear",
              "DFT does not support a quantized output.");
  }

  std::vector<uint32_t> signal_shape;
  RETURN_IF_ERROR(GetDftShape(inputs[0], signal_shape));
  std::vector<uint32_t> output_shape;
  RETURN_IF_ERROR(GetDftShape(outputs[0], output_shape));
  const uint32_t rank = static_cast<uint32_t>(signal_shape.size());
  config.components = signal_shape.back();
  RETURN_IF(config.components != 1 && config.components != 2,
            "DFT signal's final dimension must contain one real or two complex components.");

  OrtNodeAttrHelper attributes(node);
  const int64_t inverse = attributes.Get("inverse", int64_t{0});
  const int64_t onesided = attributes.Get("onesided", int64_t{0});
  RETURN_IF((inverse != 0 && inverse != 1) || (onesided != 0 && onesided != 1),
            "DFT inverse and onesided attributes must be zero or one.");
  config.inverse = inverse == 1;
  config.onesided = onesided == 1;
  config.inverse_real = config.inverse && config.onesided;
  RETURN_IF(config.onesided && ((!config.inverse && config.components != 1) ||
                                (config.inverse && config.components != 2)),
            "DFT onesided requires real forward input or complex inverse input.");

  int64_t axis = node.SinceVersion() < 20 ? attributes.Get("axis", int64_t{1}) : -2;
  if (node.SinceVersion() >= 20 && inputs.size() > 2 && inputs[2].Exists()) {
    RETURN_IF_ERROR(ReadDftScalar(model, inputs[2], "axis", false, axis));
  }
  RETURN_IF(axis < -static_cast<int64_t>(rank) || axis >= static_cast<int64_t>(rank) - 1 || axis == -1,
            "DFT axis must select a signal dimension, excluding the final component dimension.");
  if (axis < 0) {
    axis += rank;
  }
  const uint32_t normalized_axis = static_cast<uint32_t>(axis);
  config.signal_length = signal_shape[normalized_axis];
  // IRFFT's omitted length reconstructs an even signal from M half-spectrum bins.
  int64_t length = config.inverse_real ? 2 * static_cast<int64_t>(config.signal_length - 1)
                                       : config.signal_length;
  if (inputs.size() > 1 && inputs[1].Exists()) {
    RETURN_IF_ERROR(ReadDftScalar(model, inputs[1], "dft_length", true, length));
  }
  RETURN_IF(length <= 0 || length > std::numeric_limits<uint32_t>::max(),
            "DFT dft_length must be positive and fit in uint32.");
  config.length = static_cast<uint32_t>(length);
  config.normalized_length = config.inverse_real ? config.length / 2 + 1 : config.length;
  config.bins = config.onesided && !config.inverse ? config.length / 2 + 1 : config.length;

  config.output_shape = signal_shape;
  config.output_shape[normalized_axis] = config.bins;
  config.output_shape.back() = config.inverse_real ? 1 : 2;
  RETURN_IF(output_shape != config.output_shape,
            "DFT output shape does not match its axis, length and onesided setting.");
  for (uint32_t i = 0; i < rank - 1; ++i) {
    if (i != normalized_axis) {
      // The checked signal product bounds this batch product to uint32 as well.
      config.batch *= signal_shape[i];
      config.permutation.push_back(i);
    }
  }
  config.permutation.push_back(normalized_axis);
  config.permutation.push_back(rank - 1);
  config.inverse_permutation.resize(rank);
  for (uint32_t i = 0; i < rank; ++i) {
    config.inverse_permutation[config.permutation[i]] = i;
  }

  RETURN_IF_ERROR(CheckDftTensorSize(config.output_shape));
  RETURN_IF_ERROR(CheckDftTensorSize({config.batch, config.normalized_length, config.components}));
  RETURN_IF_ERROR(CheckDftTensorSize({config.batch, config.length, config.components}));
  RETURN_IF_ERROR(CheckDftTensorSize({config.batch, 1, config.bins, 2}));
  // StridedSlice ranges use signed int32. Check every possible end before narrowing it.
  constexpr uint32_t max_slice_dimension = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
  RETURN_IF(config.batch > max_slice_dimension || config.signal_length > max_slice_dimension ||
                config.length > max_slice_dimension || config.bins > max_slice_dimension,
            "DFT generated slice dimensions must fit in int32.");
  RETURN_IF_ERROR(model.GetTensorInfo(inputs[0], config.signal));
  RETURN_IF(config.signal.qnn_data_type != QNN_DATATYPE_FLOAT_32 || config.signal.quant_param.IsQuantized(),
            "DFT requires an unquantized QNN FP32 signal.");
  return Ort::Status();
}

}  // namespace

class DFTOpBuilder : public BaseOpBuilder {
 public:
  DFTOpBuilder() : BaseOpBuilder("DFTOpBuilder") {}
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(DFTOpBuilder);

  Ort::Status IsOpSupported(QnnModelWrapper& model, const OrtNodeUnit& node,
                            const Ort::Logger& logger) const override {
    QnnModelWrapper::FusionValidationGuard guard(model);
    auto status = AddToModelBuilder(model, node, logger, true);
    if (status.IsOK()) {
      guard.Commit();
    }
    return status;
  }

 protected:
  Ort::Status ProcessInputs(QnnModelWrapper& model, const OrtNodeUnit& node, const Ort::Logger& logger,
                            std::vector<std::string>& input_names, bool do_op_validation) const override {
    ORT_UNUSED_PARAMETER(do_op_validation);
    DftConfig config;
    RETURN_IF_ERROR(ParseDftConfig(model, node, config));
    // Length and axis are compile-time controls; only signal is a QNN data input.
    return ProcessInput(model, node.Inputs()[0], logger, input_names);
  }

  Ort::Status ProcessAttributesAndOutputs(QnnModelWrapper& model, const OrtNodeUnit& node,
                                          std::vector<std::string>&& input_names, const Ort::Logger& logger,
                                          bool do_op_validation) const override;
};

Ort::Status DFTOpBuilder::ProcessAttributesAndOutputs(QnnModelWrapper& model, const OrtNodeUnit& node,
                                                      std::vector<std::string>&& input_names,
                                                      const Ort::Logger& logger, bool do_op_validation) const {
  ORT_UNUSED_PARAMETER(logger);
  DftConfig config;
  RETURN_IF_ERROR(ParseDftConfig(model, node, config));
  const QnnQuantParamsWrapper no_quantization;
  const std::string prefix = utils::NodeUnitBaseName(node) + "_dft_" + std::to_string(node.Index());
  auto name = [&](const char* suffix) { return utils::UniqueNameGenerator().New(prefix, suffix); };
  auto tensor = [&](const std::string& tensor_name, const std::vector<uint32_t>& shape,
                    std::vector<uint8_t> bytes = {}) -> Ort::Status {
    RETURN_IF_ERROR(CheckDftTensorSize(shape));
    const Qnn_TensorType_t type = bytes.empty() ? QNN_TENSOR_TYPE_NATIVE : QNN_TENSOR_TYPE_STATIC;
    RETURN_IF_NOT(model.AddTensorWrapper(QnnTensorWrapper(tensor_name, type, QNN_DATATYPE_FLOAT_32,
                                                          no_quantization.Copy(), std::vector<uint32_t>(shape),
                                                          std::move(bytes))),
                  "Failed to add DFT intermediate tensor.");
    return Ort::Status();
  };
  auto op = [&](const char* type, std::vector<std::string> inputs, const std::string& output,
                std::vector<std::string> params = {}) -> Ort::Status {
    RETURN_IF_NOT(model.CreateQnnNode(name(type), QNN_OP_PACKAGE_NAME_QTI_AISW, type,
                                      std::move(inputs), {output}, std::move(params), do_op_validation),
                  "Failed to validate or create a DFT decomposition node.");
    return Ort::Status();
  };
  auto reshape = [&](const std::string& input, const std::string& output,
                     const std::vector<uint32_t>& from, const std::vector<uint32_t>& to,
                     bool graph_output = false) -> Ort::Status {
    return model.AddReshapeNode(input, output, from, to, QNN_DATATYPE_FLOAT_32,
                                no_quantization, do_op_validation, false, graph_output);
  };
  auto slice = [&](const std::string& input, const std::string& output,
                   const std::vector<uint32_t>& shape, uint32_t axis,
                   uint32_t begin, uint32_t end) -> Ort::Status {
    std::vector<uint32_t> output_shape = shape;
    output_shape[axis] = end - begin;
    RETURN_IF_ERROR(tensor(output, output_shape));
    std::vector<uint32_t> ranges;
    for (uint32_t i = 0; i < shape.size(); ++i) {
      ranges.push_back(i == axis ? begin : 0);
      ranges.push_back(i == axis ? end : shape[i]);
      ranges.push_back(1);
    }
    QnnParamWrapper range_param(node.Index(), output, QNN_OP_STRIDED_SLICE_PARAM_RANGES,
                                {static_cast<uint32_t>(shape.size()), 3}, std::move(ranges), true);
    std::vector<std::string> params{range_param.GetParamTensorName()};
    RETURN_IF_NOT(model.AddParamWrapper(std::move(range_param)), "Failed to add DFT slice ranges.");
    return op(QNN_OP_STRIDED_SLICE, {input}, output, std::move(params));
  };
  auto concat = [&](const std::string& first, const std::string& second, const std::string& output,
                    const std::vector<uint32_t>& shape) -> Ort::Status {
    RETURN_IF_ERROR(tensor(output, shape));
    std::vector<std::string> params;
    RETURN_IF_ERROR(AddQnnScalar<uint32_t>(model, node.Index(), output, static_cast<uint32_t>(shape.size() - 1),
                                           QNN_OP_CONCAT_PARAM_AXIS, params));
    return op(QNN_OP_CONCAT, {first, second}, output, std::move(params));
  };
  auto constant = [&](const std::string& output, const std::vector<uint32_t>& shape,
                      const std::vector<float>& values) -> Ort::Status {
    RETURN_IF_ERROR(CheckDftTensorSize(shape));
    std::vector<uint8_t> bytes(values.size() * sizeof(float));
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return tensor(output, shape, std::move(bytes));
  };

  const auto& signal_shape = config.signal.shape;
  std::string signal = input_names[0];
  std::vector<uint32_t> transposed_shape;
  for (uint32_t dimension : config.permutation) {
    transposed_shape.push_back(signal_shape[dimension]);
  }
  if (!IsDftIdentityPerm(config.permutation)) {
    const auto transposed = name("_signal_transposed");
    RETURN_IF_ERROR(model.AddTransposeNode(node.Index(), signal, transposed, signal_shape, config.permutation,
                                           transposed_shape, QNN_DATATYPE_FLOAT_32, no_quantization,
                                           do_op_validation, false, false));
    signal = transposed;
  }
  std::vector<uint32_t> normalized_shape{config.batch, config.signal_length, config.components};
  if (transposed_shape != normalized_shape) {
    const auto canonical = name("_signal_canonical");
    RETURN_IF_ERROR(reshape(signal, canonical, transposed_shape, normalized_shape));
    signal = canonical;
  }
  if (config.normalized_length < config.signal_length) {
    const auto cropped = name("_signal_cropped");
    RETURN_IF_ERROR(slice(signal, cropped, normalized_shape, 1, 0, config.normalized_length));
    signal = cropped;
  } else if (config.normalized_length > config.signal_length) {
    const auto padded = name("_signal_padded");
    RETURN_IF_ERROR(tensor(padded, {config.batch, config.normalized_length, config.components}));
    QnnParamWrapper amounts(node.Index(), padded, QNN_OP_PAD_PARAM_PAD_AMOUNT, {3, 2},
                            {0, 0, 0, config.normalized_length - config.signal_length, 0, 0});
    std::vector<std::string> params{amounts.GetParamTensorName()};
    RETURN_IF_NOT(model.AddParamWrapper(std::move(amounts)), "Failed to add DFT padding amounts.");
    RETURN_IF_ERROR(AddQnnScalar<uint32_t>(model, node.Index(), padded, QNN_OP_PAD_SCHEME_CONSTANT,
                                           QNN_OP_PAD_PARAM_SCHEME, params));
    RETURN_IF_ERROR(AddQnnScalar<float>(model, node.Index(), padded, 0.0f,
                                        QNN_OP_PAD_PARAM_PAD_CONSTANT_VALUE, params));
    RETURN_IF_ERROR(op(QNN_OP_PAD, {signal}, padded, std::move(params)));
    signal = padded;
  }
  normalized_shape[1] = config.normalized_length;

  if (config.inverse_real && config.length > 1) {
    // Reconstruct the full Hermitian spectrum from the stored nonnegative bins.
    // Imaginary DC/even-N Nyquist components never contribute to a real result.
    std::vector<int32_t> indices(config.length);
    std::vector<float> mask(static_cast<size_t>(config.length) * 2, 1.0f);
    std::vector<uint8_t> keep_component(static_cast<size_t>(config.length) * 2, 1);
    for (uint32_t k = 0; k < config.length; ++k) {
      const bool nonnegative_bin = k < config.normalized_length;
      indices[k] = static_cast<int32_t>(nonnegative_bin ? k : config.length - k);
      const size_t imaginary_index = static_cast<size_t>(k) * 2 + 1;
      mask[imaginary_index] = nonnegative_bin ? 1.0f : -1.0f;
      if (k == 0 || (config.length % 2 == 0 && k == config.length / 2)) {
        keep_component[imaginary_index] = 0;
      }
    }
    const auto index_tensor = name("_hermitian_indices");
    std::vector<uint8_t> index_bytes(indices.size() * sizeof(int32_t));
    std::memcpy(index_bytes.data(), indices.data(), index_bytes.size());
    RETURN_IF_NOT(model.AddTensorWrapper(QnnTensorWrapper(index_tensor, QNN_TENSOR_TYPE_STATIC, QNN_DATATYPE_INT_32,
                                                          no_quantization.Copy(), {config.length},
                                                          std::move(index_bytes))),
                  "Failed to add DFT Hermitian spectrum indices.");
    const auto gathered = name("_hermitian_gathered");
    const std::vector<uint32_t> full_shape{config.batch, config.length, 2};
    RETURN_IF_ERROR(tensor(gathered, full_shape));
    std::vector<std::string> params;
    RETURN_IF_ERROR(AddQnnScalar<int32_t>(model, node.Index(), gathered, 1, QNN_OP_GATHER_PARAM_AXIS, params));
    RETURN_IF_ERROR(op(QNN_OP_GATHER, {signal, index_tensor}, gathered, std::move(params)));
    // Select exact zeros rather than multiply by zero: discarded imaginary
    // DC/Nyquist values may be nonfinite, and zero * NaN would retain a NaN.
    const auto keep_tensor = name("_hermitian_keep_component");
    RETURN_IF_NOT(model.AddTensorWrapper(QnnTensorWrapper(keep_tensor, QNN_TENSOR_TYPE_STATIC, QNN_DATATYPE_BOOL_8,
                                                          no_quantization.Copy(), {1, config.length, 2},
                                                          std::move(keep_component))),
                  "Failed to add DFT Hermitian component selection.");
    const auto discarded_zero = name("_hermitian_discarded_zero");
    RETURN_IF_ERROR(constant(discarded_zero, {1, 1, 1}, {0.0f}));
    const auto selected = name("_hermitian_selected");
    RETURN_IF_ERROR(tensor(selected, full_shape));
    RETURN_IF_ERROR(op(QNN_OP_ELEMENT_WISE_SELECT, {keep_tensor, gathered, discarded_zero}, selected));
    const auto symmetry_mask = name("_hermitian_mask");
    RETURN_IF_ERROR(constant(symmetry_mask, {1, config.length, 2}, mask));
    const auto hermitian = name("_hermitian_spectrum");
    RETURN_IF_ERROR(tensor(hermitian, full_shape));
    RETURN_IF_ERROR(op(QNN_OP_ELEMENT_WISE_MULTIPLY, {selected, symmetry_mask}, hermitian));
    signal = hermitian;
    normalized_shape = full_shape;
  }

  std::string result;
  std::vector<uint32_t> result_shape;
  if (config.length == 1) {
    // A one-point transform is exactly its single sample, in either direction.
    result_shape = {config.batch, 1, 2};
    result = signal;
    if (config.inverse_real) {
      result = name("_one_point_real");
      RETURN_IF_ERROR(slice(signal, result, normalized_shape, 2, 0, 1));
      result_shape.back() = 1;
    } else if (config.components == 1) {
      const auto imaginary_zero = name("_imaginary_zero");
      RETURN_IF_ERROR(constant(imaginary_zero, normalized_shape, std::vector<float>(config.batch, 0.0f)));
      result = name("_one_point_complex");
      RETURN_IF_ERROR(concat(signal, imaginary_zero, result, result_shape));
    }
  } else {
    const auto window = name("_rectangular_window");
    RETURN_IF_ERROR(constant(window, {config.length}, std::vector<float>(config.length, 1.0f)));
    result_shape = {config.batch, 1, config.bins, 2};
    auto stft = [&](const std::string& input, const std::string& output) -> Ort::Status {
      RETURN_IF_ERROR(tensor(output, result_shape));
      std::vector<std::string> params;
      RETURN_IF_ERROR(AddQnnScalar<uint32_t>(model, node.Index(), output, config.length,
                                             QNN_OP_STFT_PARAM_FRAME_STEP, params));
      RETURN_IF_ERROR(AddQnnScalar<uint32_t>(model, node.Index(), output, config.length,
                                             QNN_OP_STFT_PARAM_FRAME_LENGTH, params));
      RETURN_IF_ERROR(AddQnnScalar<bool>(model, node.Index(), output, config.onesided && !config.inverse,
                                         QNN_OP_STFT_PARAM_ONESIDED, params));
      return op(QNN_OP_STFT, {input, window}, output, std::move(params));
    };
    result = name("_real_spectrum");
    if (config.components == 1) {
      RETURN_IF_ERROR(stft(signal, result));
    } else {
      // FFT(a + ib) = (Ar - Bi) + i(Ai + Br). Use real STFT inputs deliberately.
      const auto real_input = name("_real_signal");
      const auto imaginary_input = name("_imaginary_signal");
      RETURN_IF_ERROR(slice(signal, real_input, normalized_shape, 2, 0, 1));
      RETURN_IF_ERROR(slice(signal, imaginary_input, normalized_shape, 2, 1, 2));
      RETURN_IF_ERROR(stft(real_input, result));
      const auto imaginary_spectrum = name("_imaginary_spectrum");
      RETURN_IF_ERROR(stft(imaginary_input, imaginary_spectrum));
      const auto ar = name("_ar");
      const auto ai = name("_ai");
      const auto br = name("_br");
      const auto bi = name("_bi");
      RETURN_IF_ERROR(slice(result, ar, result_shape, 3, 0, 1));
      RETURN_IF_ERROR(slice(result, ai, result_shape, 3, 1, 2));
      RETURN_IF_ERROR(slice(imaginary_spectrum, br, result_shape, 3, 0, 1));
      RETURN_IF_ERROR(slice(imaginary_spectrum, bi, result_shape, 3, 1, 2));
      const std::vector<uint32_t> component_shape{config.batch, 1, config.bins, 1};
      const auto real = name("_real_result");
      const auto imaginary = name("_imaginary_result");
      RETURN_IF_ERROR(tensor(real, component_shape));
      RETURN_IF_ERROR(tensor(imaginary, component_shape));
      if (config.inverse) {
        // IFFT(a + ib) = ((Ar + Bi) + i(Br - Ai)) / N.
        RETURN_IF_ERROR(op(QNN_OP_ELEMENT_WISE_ADD, {ar, bi}, real));
        RETURN_IF_ERROR(op(QNN_OP_ELEMENT_WISE_SUBTRACT, {br, ai}, imaginary));
      } else {
        RETURN_IF_ERROR(op(QNN_OP_ELEMENT_WISE_SUBTRACT, {ar, bi}, real));
        RETURN_IF_ERROR(op(QNN_OP_ELEMENT_WISE_ADD, {ai, br}, imaginary));
      }
      result = name("_complex_spectrum");
      RETURN_IF_ERROR(concat(real, imaginary, result, result_shape));
    }
    if (config.inverse) {
      const float scale = 1.0f / static_cast<float>(config.length);
      const auto normalization = name("_inverse_scale");
      if (config.components == 1) {
        // For real input, conjugate the forward spectrum while normalizing it.
        RETURN_IF_ERROR(constant(normalization, {1, 1, 1, 2}, {scale, -scale}));
      } else {
        RETURN_IF_ERROR(constant(normalization, {1, 1, 1, 1}, {scale}));
      }
      const auto normalized = name("_inverse_result");
      RETURN_IF_ERROR(tensor(normalized, result_shape));
      RETURN_IF_ERROR(op(QNN_OP_ELEMENT_WISE_MULTIPLY, {result, normalization}, normalized));
      result = normalized;
    }
    if (config.inverse_real) {
      const auto real_output = name("_real_inverse_result");
      RETURN_IF_ERROR(slice(result, real_output, result_shape, 3, 0, 1));
      result = real_output;
      result_shape.back() = 1;
    }
  }

  std::vector<uint32_t> restored_shape;
  for (uint32_t dimension : config.permutation) {
    restored_shape.push_back(config.output_shape[dimension]);
  }
  const std::string& output = node.Outputs()[0].name;
  const bool graph_output = model.IsGraphOutput(output);
  if (IsDftIdentityPerm(config.inverse_permutation)) {
    RETURN_IF_ERROR(reshape(result, output, result_shape, config.output_shape, graph_output));
  } else {
    const auto restored = name("_restored_shape");
    RETURN_IF_ERROR(reshape(result, restored, result_shape, restored_shape));
    RETURN_IF_ERROR(model.AddTransposeNode(node.Index(), restored, output, restored_shape,
                                           config.inverse_permutation, config.output_shape,
                                           QNN_DATATYPE_FLOAT_32, no_quantization, do_op_validation,
                                           false, graph_output));
  }
  return Ort::Status();
}

void CreateDFTOpBuilder(const std::string& op_type, OpBuilderRegistrations& op_registrations) {
  op_registrations.AddOpBuilder(op_type, std::make_unique<DFTOpBuilder>());
}

}  // namespace qnn
}  // namespace onnxruntime
