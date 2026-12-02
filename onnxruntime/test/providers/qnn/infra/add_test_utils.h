// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Shared legacy Add model builders. Keep data generation and QDQ derivation
// on the original helpers so paired focused scenarios retain setup and skips.

#pragma once

#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <type_traits>
#include "nlohmann/json.hpp"

#include "test/providers/qnn/infra/specs/builder/opbuilder/add_specs.h"
#include "test/providers/qnn/qnn_test_utils.h"

namespace onnxruntime {
namespace test {

inline std::vector<TestInputDef<float>> AddInputDefs(AddScenario scenario) {
  if (scenario == AddScenario::U8) {
    // Fresh ModelTestBuilders retain the legacy generator, seed and input draw order.
    return {TestInputDef<float>({1, 2, 2, 2}, false, -10.0f, 10.0f),
            TestInputDef<float>({1, 2, 2, 2}, false, -10.0f, 10.0f)};
  }
  if (scenario == AddScenario::StaticBroadcastU8) {
    return {TestInputDef<float>({1, 2, 2, 2}, false, {-4.0f, -2.0f, 0.0f, 2.0f, 4.0f, 6.0f, 8.0f, 10.0f}),
            TestInputDef<float>({2}, true, {1.0f, -1.0f})};
  }
  const auto input0 = GetFloatDataInRange(-10.0f, 10.0f, 8);
  const auto input1 = scenario == AddScenario::U16 ? input0 : GetFloatDataInRange(-20.0f, 20.0f, 8);
  return {TestInputDef<float>({1, 2, 2, 2}, false, input0),
          TestInputDef<float>({1, 2, 2, 2}, false, input1)};
}

// Evidence is opt-in so normal tests avoid feed/model serialization.
// Preserve actual built inputs rather than rebuilding and consuming more RNG draws.
inline bool AddSetupEvidenceEnabled() {
#ifdef _WIN32
  char* value = nullptr;
  size_t size = 0;
  const auto result = _dupenv_s(&value, &size, "QNN_ADD_SETUP_EVIDENCE");
  const bool enabled = result == 0 && value != nullptr && std::string(value) == "1";
  std::free(value);
  return enabled;
#else
  const char* value = std::getenv("QNN_ADD_SETUP_EVIDENCE");
  return value != nullptr && std::string(value) == "1";
#endif
}

// Retain actual generated feeds and initializer bytes in GTest results. A seed
// alone is not a portable data identity across standard-library implementations.
inline void RecordAddSetup(ModelTestBuilder& builder, int opset, const char* key,
                           nlohmann::json output_quantization = nullptr) {
  if (!AddSetupEvidenceEnabled()) return;
  nlohmann::json setup;
  setup["opset"] = opset;
  for (const auto& [name, value] : builder.feeds_) {
    const auto info = value.GetTensorTypeAndShapeInfo();
    const auto* data = value.GetTensorData<float>();
    setup["feeds"][name] = {{"shape", info.GetShape()},
                            {"data", std::vector<float>(data, data + info.GetElementCount())}};
  }
  const std::string model = builder.model_.SerializeAsString();
  constexpr char hex[] = "0123456789abcdef";
  std::string model_hex;
  model_hex.reserve(model.size() * 2);
  for (const unsigned char byte : model) {
    model_hex.push_back(hex[byte >> 4]);
    model_hex.push_back(hex[byte & 15]);
  }
  setup["model_hex"] = std::move(model_hex);
  setup["output_quantization"] = std::move(output_quantization);
  ::testing::Test::RecordProperty(key, setup.dump());
}

inline GetTestModelFn WithAddSetupEvidence(GetTestModelFn build, int opset) {
  if (!AddSetupEvidenceEnabled()) return build;
  return [build = std::move(build), opset](ModelTestBuilder& builder) {
    build(builder);
    RecordAddSetup(builder, opset, "add_f32_setup");
  };
}

template <typename QType>
inline GetTestQDQModelFn<QType> WithAddQDQSetupEvidence(GetTestQDQModelFn<QType> build, int opset) {
  if (!AddSetupEvidenceEnabled()) return build;
  return [build = std::move(build), opset](ModelTestBuilder& builder,
                                           std::vector<QuantParams<QType>>& qparams) {
    build(builder, qparams);
    nlohmann::json outputs = nlohmann::json::array();
    for (const auto& qp : qparams) {
      outputs.push_back({{"scale", qp.scale}, {"zero_point", static_cast<int64_t>(qp.zero_point)}});
    }
    RecordAddSetup(builder, opset, "add_qdq_setup", outputs);
  };
}

inline GetTestQDQModelFn<uint16_t> BuildQDQConvertAddTestCase(const TestInputDef<float>& input0_def,
                                                              const TestInputDef<float>& input1_def) {
  return [input0_def, input1_def](ModelTestBuilder& builder, std::vector<QuantParams<uint16_t>>& output_qparams) {
    constexpr bool use_contrib_qdq = true;

    MakeTestInput<float>(builder, "input0", input0_def);
    MakeTestInput<float>(builder, "input1", input1_def);

    // Input0 -> Quantize(u8) -> Dequantize(u8 to float) -> input0_after_qdq
    const QuantParams<uint8_t> input0_u8_qparams = GetTestInputQuantParams<uint8_t>(input0_def);
    const std::string input0_after_qdq =
        AddQDQNodePair<uint8_t>(builder, "input0_u8", "input0",
                                input0_u8_qparams.scale, input0_u8_qparams.zero_point, use_contrib_qdq);

    // input0_after_qdq -> Quantize(u16) -> Dequantize(u16 to float) -> input0_after_convert
    const QuantParams<uint16_t> input0_u16_qparams = GetTestInputQuantParams<uint16_t>(input0_def);
    const std::string input0_after_convert =
        AddQDQNodePair<uint16_t>(builder, "input0_u16", input0_after_qdq,
                                 input0_u16_qparams.scale, input0_u16_qparams.zero_point, use_contrib_qdq);

    // Input1 -> Quantize(u16) -> Dequantize(u16 to float) -> input1_after_qdq
    const QuantParams<uint16_t> input1_qparams = GetTestInputQuantParams<uint16_t>(input1_def);
    const std::string input1_after_qdq =
        AddQDQNodePair<uint16_t>(builder, "input1_u16", "input1",
                                 input1_qparams.scale, input1_qparams.zero_point, use_contrib_qdq);

    // Add op -> op_output
    builder.AddNode("Add",
                    "Add",
                    {input0_after_convert, input1_after_qdq},
                    {"add_out"});

    // op_output -> Q -> DQ -> output
    output_qparams[0] = output_qparams[0];  // no-op, but explicit about use.
    AddQDQNodePairWithOutputAsGraphOutput<uint16_t>(builder, "qdq_out", "add_out",
                                                    output_qparams[0].scale, output_qparams[0].zero_point,
                                                    use_contrib_qdq);
  };
}

template <typename Input0QType, typename Input1QType, typename OutputQType>
inline GetTestQDQModelFn<OutputQType> BuildQDQBinaryMixedDtypeTestCase(const std::string& op_type,
                                                                       const TestInputDef<float>& input0_def,
                                                                       const TestInputDef<float>& input1_def) {
  return [op_type, input0_def, input1_def](ModelTestBuilder& builder,
                                           std::vector<QuantParams<OutputQType>>& output_qparams) {
    MakeTestInput<float>(builder, "input0", input0_def);
    const QuantParams<Input0QType> input0_qparams = GetTestInputQuantParams<Input0QType>(input0_def);
    const std::string input0_after_qdq =
        AddQDQNodePair<Input0QType>(builder, "qdq_in0", "input0", input0_qparams.scale, input0_qparams.zero_point);

    MakeTestInput<float>(builder, "input1", input1_def);
    const QuantParams<Input1QType> input1_qparams = GetTestInputQuantParams<Input1QType>(input1_def);
    const std::string input1_after_qdq =
        AddQDQNodePair<Input1QType>(builder, "qdq_in1", "input1", input1_qparams.scale, input1_qparams.zero_point);

    builder.AddNode(op_type, op_type, {input0_after_qdq, input1_after_qdq}, {"Y"}, kOnnxDomain);

    AddQDQNodePairWithOutputAsGraphOutput<OutputQType>(builder, "qdq_out", "Y",
                                                       output_qparams[0].scale, output_qparams[0].zero_point);
  };
}

inline GetTestModelFn BuildAddFP64Model() {
  return [](ModelTestBuilder& builder) {
    MakeTestInput<float>(builder, "input", TestInputDef<float>({1, 2, 2, 3}, false, -1.0, 1.0));

    builder.AddNode("cast1",
                    "Cast",
                    {"input"},
                    {"cast1_output"},
                    kOnnxDomain,
                    {builder.MakeScalarAttribute(
                        "to",
                        static_cast<int64_t>(ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_DOUBLE))});

    MakeTestInput<double>(builder, "add_const", TestInputDef<double>({3}, true, {1.0, 0.5, -0.3}));
    builder.AddNode("add", "Add", {"cast1_output", "add_const"}, {"add_output"}, kOnnxDomain);

    builder.AddNode("cast2",
                    "Cast",
                    {"add_output"},
                    {"output"},
                    kOnnxDomain,
                    {builder.MakeScalarAttribute(
                        "to",
                        static_cast<int64_t>(ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_FLOAT))});
    builder.MakeOutput("output");
  };
}

inline GetTestModelFn BuildAddFloatModel(const AddSpec& spec) {
  return spec.scenario == AddScenario::FP64
             ? BuildAddFP64Model()
             : BuildOpTestCase<float>("Add_node", "Add", AddInputDefs(spec.scenario), {}, {}, kOnnxDomain);
}

template <typename QType>
inline GetTestQDQModelFn<QType> BuildAddQDQModel(const AddSpec& spec) {
  const auto inputs = AddInputDefs(spec.scenario);
  if constexpr (std::is_same_v<QType, uint16_t>) {
    if (spec.scenario == AddScenario::ExplicitConvert) {
      return BuildQDQConvertAddTestCase(inputs[0], inputs[1]);
    }
  } else {
    if (spec.scenario == AddScenario::MixedSignedness) {
      return BuildQDQBinaryMixedDtypeTestCase<uint8_t, int8_t, uint8_t>("Add", inputs[0], inputs[1]);
    }
  }
  return BuildQDQOpTestCase<QType>("Add_node", "Add", inputs, {}, {}, kOnnxDomain,
                                   spec.scenario == AddScenario::U16);
}

inline ProviderOptions AddProviderOptions(const AddSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}};
  if (spec.scenario == AddScenario::FP64) {
    options["enable_htp_fp16_precision"] = "1";
#if defined(__linux__) && !defined(__aarch64__)
    options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif
  } else {
    options["offload_graph_io_quantization"] = "0";
  }
  return options;
}

// CPU F32 output-derived encoding, identical to TestQDQModelAccuracy. The
// caller must run this before installing a mock global OrtApi override.
template <typename QType>
inline QuantParams<QType> AddOutputQuantParams(const AddSpec& spec) {
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, BuildAddFloatModel(spec), spec.opset);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(model->model_data, "add_snapshot_f32", model->builder.feeds_, outputs);
  QNN_ASSERT(outputs.size() == 1);
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  QNN_ASSERT(info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  return GetDataQuantParams<QType>(
      gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()));
}

}  // namespace test
}  // namespace onnxruntime
