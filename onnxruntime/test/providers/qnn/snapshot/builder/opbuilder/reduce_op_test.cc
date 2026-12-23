// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <type_traits>
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducel2_utils.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"

namespace onnxruntime {
namespace test {
namespace {

// Direct Snapshot builds a mock node unit; only its CPU reference needs ONNX.
// Keep this builder local rather than coupling the mock path to session builders.
GetTestModelFn BuildReduceL2Fp32ReferenceModel(const ReduceL2Spec& spec) {
  return [spec](ModelTestBuilder& builder) {
    MakeTestInput<float>(builder, "input", MakeReduceL2Input(spec));
    RecordReduceL2InputData(builder);
    std::vector<std::string> inputs{"input"};
    std::vector<ONNX_NAMESPACE::AttributeProto> attrs{MakeAttribute("keepdims", static_cast<int64_t>(spec.keepdims))};
    if (ReduceOpHasAxesInput("ReduceL2", spec.opset)) {
      builder.MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
      inputs.push_back("axes");
      attrs.push_back(MakeAttribute("noop_with_empty_axes", static_cast<int64_t>(spec.noop_with_empty_axes)));
    } else {
      attrs.push_back(MakeAttribute("axes", spec.axes));
    }
    builder.MakeOutput("output");
    builder.AddNode("reduce", "ReduceL2", inputs, {"output"}, "", attrs);
  };
}

// Derive direct Snapshot output QDQ from its actual tier-local float CPU reference.
template <typename QType>
inline std::vector<QuantParams<QType>> MakeReduceL2OutputQuantParams(const ReduceL2Spec& spec,
                                                                     const GetTestModelFn& build_reference) {
  ModelTestBuilder builder;
  build_reference(builder);
  const std::unordered_map<std::string, int> versions{{"", spec.opset}, {kMSDomain, 1}};
  for (const auto& [domain, version] : versions) {
    auto* entry = builder.model_.add_opset_import();
    entry->set_domain(domain);
    entry->set_version(version);
  }
  builder.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  std::string model_data;
  if (!builder.model_.SerializeToString(&model_data)) throw std::runtime_error("Cannot serialize ReduceL2 reference");
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(model_data, "ReduceL2_reference", builder.feeds_, outputs);
  if (outputs.size() != 1u) throw std::runtime_error("ReduceL2 reference must have one output");
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) throw std::runtime_error("ReduceL2 reference must be float32");
  const float* data = outputs[0].GetTensorData<float>();
  ::testing::Test::RecordProperty("reduce_float_reference", nlohmann::json(std::vector<float>(data, data + info.GetElementCount())).dump());
  return {GetDataQuantParams<QType>(gsl::span<const float>(data, info.GetElementCount()))};
}

void InitializeReduceL2AxesInitializer(const ReduceL2Spec& s) {
  if (s.opset < 18) return;
  MockInitSpec axes;
  axes.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  axes.dims = {static_cast<int64_t>(s.axes.size())};
  axes.raw_bytes.resize(s.axes.size() * sizeof(int64_t));
  std::memcpy(axes.raw_bytes.data(), s.axes.data(), axes.raw_bytes.size());
  g_mock_init_reg.Add("axes", std::move(axes));
}

std::vector<FakeOpAttr> MakeReduceL2Attributes(const ReduceL2Spec& s) {
  std::vector<FakeOpAttr> attrs{FakeOpAttr::MakeInt64("keepdims", s.keepdims ? 1 : 0)};
  if (s.opset < 18)
    attrs.push_back(FakeOpAttr::MakeInt64s("axes", s.axes));
  else
    attrs.push_back(FakeOpAttr::MakeInt64("noop_with_empty_axes", s.noop_with_empty_axes ? 1 : 0));
  return attrs;
}

template <typename QType>
void RunReduceL2QDQSnapshot(const ReduceL2Spec& s) {
  // CPU inference must finish before MockNodeUnit overrides the global OrtApi.
  const auto output_params = MakeReduceL2OutputQuantParams<QType>(s, BuildReduceL2Fp32ReferenceModel(s));
  const auto input_params = GetTestInputQuantParams<QType>(MakeReduceL2Input(s));
  g_mock_init_reg.clear();
  InitializeReduceL2AxesInitializer(s);
  const auto* input_scale = g_mock_init_reg.AddScalarFloat("input_scale", input_params.scale);
  const auto* output_scale = g_mock_init_reg.AddScalarFloat("output_scale", output_params[0].scale);
  const auto add_zp = [](const char* name, QType value) {
    if constexpr (std::is_same_v<QType, uint16_t>)
      return g_mock_init_reg.AddScalarUint16(name, value);
    else if constexpr (std::is_same_v<QType, int8_t>)
      return g_mock_init_reg.AddScalarInt8(name, value);
    else
      return g_mock_init_reg.AddScalarUint8(name, value);
  };
  const auto* input_zp = add_zp("input_zero_point", input_params.zero_point);
  const auto* output_zp = add_zp("output_zero_point", output_params[0].zero_point);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"input"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  std::vector<OrtNodeUnitIODef> inputs{MakeMockQDQIODef("input", s.qdq_dtype, s.input_shape, input_scale, input_zp)};
  if (s.opset >= 18) inputs.push_back(MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                                                    std::vector<int64_t>{static_cast<int64_t>(s.axes.size())}));
  auto output = MakeMockQDQIODef("output", s.qdq_dtype, MakeReduceL2OutputShape(s), output_scale, output_zp);
  auto unit = MakeMockQDQNodeUnit("ReduceL2", inputs, {output}, "reduce", "", s.opset, 0, MakeReduceL2Attributes(s));
  const auto* builder = qnn::GetOpBuilder("ReduceL2");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  AssertReduceL2Graph(wrapper->GetQnnJSONGraph(), s, input_params.scale, input_params.zero_point,
                      output_params[0].scale, output_params[0].zero_point);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  AssertSnapshotJson(*wrapper, s.name);
}

}  // namespace

class QnnSnapshot_ReduceL2_OpBuilder_QDQTest : public ::testing::TestWithParam<ReduceL2Spec> {};

TEST_P(QnnSnapshot_ReduceL2_OpBuilder_QDQTest, Case) {
  const auto& s = GetParam();
  switch (s.qdq_dtype) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
      RunReduceL2QDQSnapshot<uint8_t>(s);
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
      RunReduceL2QDQSnapshot<int8_t>(s);
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
      RunReduceL2QDQSnapshot<uint16_t>(s);
      break;
    default:
      FAIL() << "Unsupported ReduceL2 QDQ dtype";
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceL2_OpBuilder_QDQTest, ::testing::ValuesIn(kReduceL2QDQSpecs),
    [](const ::testing::TestParamInfo<ReduceL2Spec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
