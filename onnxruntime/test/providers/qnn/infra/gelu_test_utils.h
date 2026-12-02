// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "test/providers/qnn/infra/specs/builder/opbuilder/gelu_specs.h"
#include "test/providers/qnn/qnn_node_group/gelu_test_models.h"

namespace onnxruntime {
namespace test {
namespace gelu_test {

inline ProviderOptions GeluProviderOptions(bool direct = false) {
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
#if defined(__linux__) && !defined(__aarch64__)
  if (!direct) options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#else
  (void)direct;
#endif
  return options;
}

inline int GeluOpset(const GeluSpec& spec) { return spec.kind == GeluKind::Direct ? 11 : 13; }

// Preserve effective numerical options: Erf routes and positive Tanh routes
// already dump graphs in legacy; direct Gelu and the three Tanh rejections do not.
inline bool GeluLegacyUsesGraphDump(const GeluSpec& spec) {
  switch (spec.kind) {
    case GeluKind::Direct:
    case GeluKind::TanhWrongCoeff:
    case GeluKind::TanhShared:
    case GeluKind::TanhSharedForward:
      return false;
    default:
      return true;
  }
}

inline TestInputDef<float> GeluInput(const GeluSpec& spec) {
  return spec.kind == GeluKind::Direct
             ? MakeDirectGeluInput(spec.quant == GeluQuant::U16, spec.enhancement)
             : TestInputDef<float>(spec.shape, false, spec.minimum, spec.maximum);
}

inline GetTestModelFn GeluFloatModel(const GeluSpec& spec) {
  const auto input = GeluInput(spec);
  switch (spec.kind) {
    case GeluKind::Direct:
      return BuildOpTestCase<float>("Gelu_node", "Gelu", {input}, {}, {}, kMSDomain);
    case GeluKind::Erf1:
      return BuildGeluPattern1TestCase(input, spec.use_mul);
    case GeluKind::Erf2:
      return BuildGeluPattern2TestCase(input, spec.use_mul);
    case GeluKind::Erf3:
      return BuildGeluPattern3TestCase(input, spec.use_mul);
    case GeluKind::Erf4:
      return BuildGeluPattern4TestCase(input, spec.use_mul);
    // Preserve the legacy F32 reference even for the two negative QDQ graphs.
    case GeluKind::ErfInternalQDQ:
    case GeluKind::ErfWrongSkip:
      return BuildGeluPattern1TestCase(input, false);
    case GeluKind::Tanh:
      return BuildTanhGeluTestCase(input);
    case GeluKind::TanhSwapped:
      return BuildTanhGeluTestCaseSwappedInputs(input);
    case GeluKind::TanhFp16:
      return BuildTanhGeluTestCaseFp16(input);
    case GeluKind::TanhWrongCoeff:
      return BuildTanhGeluWrongCoeffTestCase(input);
    case GeluKind::TanhShared:
      return BuildTanhGeluSharedIntermediateTestCase(input);
    case GeluKind::TanhSharedForward:
      return BuildTanhGeluSharedForwardIntermediateTestCase(input);
  }
  throw std::runtime_error("Unknown Gelu scenario");
}

template <typename QType>
inline GetTestQDQModelFn<QType> GeluQDQModel(const GeluSpec& spec) {
  const auto input = GeluInput(spec);
  switch (spec.kind) {
    case GeluKind::Direct:
      return BuildQDQOpTestCase<QType>("Gelu_node", "Gelu", {input}, {}, {}, kMSDomain,
                                       spec.quant == GeluQuant::U16);
    case GeluKind::Erf1:
      return BuildQDQGeluPattern1TestCase<QType>(input, spec.use_mul);
    case GeluKind::Erf2:
      return BuildQDQGeluPattern2TestCase<QType>(input, spec.use_mul);
    case GeluKind::Erf3:
      return BuildQDQGeluPattern3TestCase<QType>(input, spec.use_mul);
    case GeluKind::Erf4:
      return BuildQDQGeluPattern4TestCase<QType>(input, spec.use_mul);
    case GeluKind::ErfInternalQDQ:
      return BuildQDQGeluPatternWithInternalQDQ<QType>(input);
    case GeluKind::ErfWrongSkip:
      return BuildQDQGeluPatternWithWrongSkipConnection<QType>(input);
    default:
      throw std::runtime_error("Scenario has no QDQ model");
  }
}

// Same CPU reference and GetDataQuantParams policy as TestQDQModelAccuracy.
// A fixed or input-equals-output scale would lose legacy setup parity.
template <typename QType>
inline std::vector<QuantParams<QType>> GeluOutputQuantParams(const GeluSpec& spec) {
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, GeluFloatModel(spec), GeluOpset(spec));
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(model->model_data, "gelu_snapshot_reference", model->builder.feeds_, outputs);
  if (outputs.size() != 1) throw std::runtime_error("Gelu reference must have one output");
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) throw std::runtime_error("Gelu QDQ reference must be float32");
  return {GetDataQuantParams<QType>(gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()))};
}

template <typename QType>
inline GetTestModelFn GeluQuantizedSessionModel(const GeluSpec& spec) {
  return [fn = GeluQDQModel<QType>(spec), qparams = GeluOutputQuantParams<QType>(spec)](ModelTestBuilder& builder) mutable { fn(builder, qparams); };
}

inline GetTestModelFn GeluSessionModel(const GeluSpec& spec) {
  if (spec.quant == GeluQuant::U8) return GeluQuantizedSessionModel<uint8_t>(spec);
  if (spec.quant == GeluQuant::U16) return GeluQuantizedSessionModel<uint16_t>(spec);
  return GeluFloatModel(spec);
}

// Optional generation evidence uses the actual ModelTestBuilder/CPU helper,
// including RNG draw order, FP16 bits, initializers and effective QDQ constants.
inline void WriteGeluSetupEvidence(const GeluSpec& spec) {
  const char* directory = std::getenv("QNN_GELU_SETUP_EVIDENCE_DIR");
  if (directory == nullptr || directory[0] == '\0') return;
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, GeluSessionModel(spec), GeluOpset(spec));
  nlohmann::json evidence;
  evidence["scenario"] = spec.name;
  for (const auto& [name, value] : model->builder.feeds_) {
    const auto info = value.GetTensorTypeAndShapeInfo();
    auto& feed = evidence["feeds"][name];
    feed["shape"] = info.GetShape();
    feed["dtype"] = info.GetElementType();
    const auto count = info.GetElementCount();
    if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      const auto* data = value.GetTensorData<float>();
      feed["values"] = std::vector<float>(data, data + count);
    } else {
      if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) throw std::runtime_error("Gelu setup feed must be float32 or float16");
      const auto* data = value.GetTensorData<Ort::Float16_t>();
      feed["bits"] = nlohmann::json::array();
      for (size_t i = 0; i < count; ++i) feed["bits"].push_back(data[i].val);
    }
  }
  const auto path = std::filesystem::path(directory);
  std::filesystem::create_directories(path);
  // ONNX raw_data is preserved exactly; feeds are stored separately above.
  std::ofstream onnx(path / (std::string(spec.name) + ".onnx"), std::ios::binary);
  ASSERT_TRUE(onnx.is_open());
  onnx.write(model->model_data.data(), static_cast<std::streamsize>(model->model_data.size()));
  std::ofstream json(path / (std::string(spec.name) + ".json"));
  ASSERT_TRUE(json.is_open());
  json << evidence.dump(2) << '\n';
  ASSERT_TRUE(onnx.good() && json.good());
}

}  // namespace gelu_test
}  // namespace test
}  // namespace onnxruntime
