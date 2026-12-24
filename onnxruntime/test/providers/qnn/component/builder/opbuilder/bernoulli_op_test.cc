// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/bernoulli/bernoulli_specs.h"

namespace onnxruntime::test {
namespace {

struct BernoulliTensorRecord {
  std::string name;
  Qnn_DataType_t dtype;
  Qnn_TensorType_t type;
  std::vector<uint32_t> shape;
};

struct BernoulliValidationRecord {
  std::string type;
  std::vector<BernoulliTensorRecord> inputs;
  std::vector<BernoulliTensorRecord> outputs;
};

BernoulliTensorRecord MakeBernoulliTensorRecord(const Qnn_Tensor_t& tensor) {
  const char* name = qnn::GetQnnTensorName(tensor);
  EXPECT_NE(name, nullptr);
  const auto rank = qnn::GetQnnTensorRank(tensor);
  const auto* dimensions = qnn::GetQnnTensorDims(tensor);
  std::vector<uint32_t> shape;
  if (rank > 0) {
    EXPECT_NE(dimensions, nullptr);
    if (dimensions != nullptr) {
      shape.assign(dimensions, dimensions + rank);
    }
  }
  return {name != nullptr ? name : "", qnn::GetQnnTensorDataType(tensor),
          qnn::GetQnnTensorType(tensor), std::move(shape)};
}

void InstallBernoulliValidationStubs(OpBuilderTestContext& ctx,
                                     std::vector<BernoulliValidationRecord>& records) {
  // Copy callback metadata while its pointers are valid; no live SDK backend is used.
  ctx.backend_handle = reinterpret_cast<Qnn_BackendHandle_t>(&records);
  ctx.qnn_interface.backendValidateOpConfig = [](Qnn_BackendHandle_t handle,
                                                 Qnn_OpConfig_t config) -> Qnn_ErrorHandle_t {
    EXPECT_EQ(config.version, QNN_OPCONFIG_VERSION_1);
    if (config.version != QNN_OPCONFIG_VERSION_1) {
      return QNN_SUCCESS;
    }
    auto& captured = *reinterpret_cast<std::vector<BernoulliValidationRecord>*>(handle);
    EXPECT_NE(config.v1.typeName, nullptr);
    BernoulliValidationRecord record{config.v1.typeName != nullptr ? config.v1.typeName : "", {}, {}};
    for (uint32_t i = 0; i < config.v1.numOfInputs; ++i) {
      record.inputs.push_back(MakeBernoulliTensorRecord(config.v1.inputTensors[i]));
    }
    for (uint32_t i = 0; i < config.v1.numOfOutputs; ++i) {
      record.outputs.push_back(MakeBernoulliTensorRecord(config.v1.outputTensors[i]));
    }
    captured.push_back(std::move(record));
    return QNN_SUCCESS;
  };
}

MockNodeUnit MakeBernoulliNode(const BernoulliSpec& spec) {
  std::vector<FakeOpAttr> attributes;
  if (spec.dtype.has_value()) {
    attributes.push_back(FakeOpAttr::MakeInt64("dtype", *spec.dtype));
  }
  const auto output_dtype = spec.dtype.has_value() ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
                                                   : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  return MakeMockNodeUnit("Bernoulli",
                          {MakeMockIODef("prob", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.shape)},
                          {MakeMockIODef("out", output_dtype, spec.shape)},
                          "Bernoulli", "", spec.opset, 0, std::move(attributes));
}

void AssertBernoulliCast(const std::vector<BernoulliValidationRecord>& records,
                         const BernoulliSpec& spec) {
  const auto is_cast = [](const auto& record) { return record.type == "Cast"; };
  const auto is_less = [](const auto& record) { return record.type == "ElementWiseLess"; };
  ASSERT_EQ(std::count_if(records.begin(), records.end(), is_cast), 1);
  ASSERT_EQ(std::count_if(records.begin(), records.end(), is_less), 1);
  const auto& cast = *std::find_if(records.begin(), records.end(), is_cast);
  const auto& less = *std::find_if(records.begin(), records.end(), is_less);
  ASSERT_EQ(cast.inputs.size(), 1u);
  ASSERT_EQ(cast.outputs.size(), 1u);
  ASSERT_EQ(less.inputs.size(), 2u);
  ASSERT_EQ(less.outputs.size(), 1u);
  std::vector<uint32_t> shape(spec.shape.size());
  std::transform(spec.shape.begin(), spec.shape.end(), shape.begin(),
                 [](int64_t dim) { return static_cast<uint32_t>(dim); });
  const auto output_dtype = spec.dtype.has_value() ? QNN_DATATYPE_INT_32 : QNN_DATATYPE_FLOAT_32;

  EXPECT_EQ(cast.inputs[0].dtype, QNN_DATATYPE_BOOL_8);
  EXPECT_EQ(cast.inputs[0].shape, shape);
  EXPECT_EQ(cast.outputs[0].dtype, output_dtype);
  EXPECT_EQ(cast.outputs[0].shape, shape);
  EXPECT_EQ(cast.outputs[0].name, "out");
  EXPECT_EQ(cast.outputs[0].type, QNN_TENSOR_TYPE_APP_READ);

  EXPECT_EQ(less.inputs[1].name, "prob");
  EXPECT_EQ(less.inputs[1].dtype, QNN_DATATYPE_FLOAT_32);
  EXPECT_EQ(less.inputs[0].shape, shape);
  EXPECT_EQ(less.inputs[1].shape, shape);
  EXPECT_EQ(less.outputs[0].dtype, QNN_DATATYPE_BOOL_8);
  EXPECT_EQ(less.outputs[0].shape, shape);
  EXPECT_EQ(cast.inputs[0].name, less.outputs[0].name);
}

void RunBernoulliDtypeValidation(const BernoulliSpec& spec) {
  OpBuilderTestContext ctx;
  std::vector<BernoulliValidationRecord> records;
  InstallBernoulliValidationStubs(ctx, records);
  ctx.input_info.indices["prob"] = 0;
  ctx.input_info.names.push_back("prob");
  ctx.output_info.indices["out"] = 0;
  ctx.output_info.names.push_back("out");
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{}, qnn::QnnBackendType::HTP);
  auto node = MakeBernoulliNode(spec);
  const auto* builder = qnn::GetOpBuilder("Bernoulli");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, true);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_NO_FATAL_FAILURE(AssertBernoulliCast(records, spec));
}

void AssertBernoulliSymbolicShapeRejected() {
  OpBuilderTestContext ctx;
  std::vector<BernoulliValidationRecord> records;
  InstallBernoulliValidationStubs(ctx, records);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{}, qnn::QnnBackendType::HTP);
  auto spec = kBernoulliFloat32Spec;
  spec.shape = {-1, 4};
  auto node = MakeBernoulliNode(spec);
  const auto* builder = qnn::GetOpBuilder("Bernoulli");
  ASSERT_NE(builder, nullptr);
  // Bypass generic IsOpSupported shape checks to reach Bernoulli's own rejection.
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, true);
  ASSERT_FALSE(status.IsOK());
  const std::string message = status.GetErrorMessage();
  EXPECT_NE(message.find("QNN EP Bernoulli requires static input dimensions."), std::string::npos);
  EXPECT_NE(message.find("Found symbolic/unknown dimension in input shape."), std::string::npos);
  EXPECT_TRUE(records.empty());
  EXPECT_TRUE(wrapper->GetModelTensorsMap().empty());
}

}  // namespace

// Parity: isolated dtype dispatch and connected Cast, without a session or SDK validation.
TEST(QnnUnit_Bernoulli_OpBuilderTest, Bernoulli_Float32_HTP) {
  RunBernoulliDtypeValidation(kBernoulliFloat32Spec);
}

TEST(QnnUnit_Bernoulli_OpBuilderTest, Bernoulli_Int32Output_HTP) {
  RunBernoulliDtypeValidation(kBernoulliInt32OutputSpec);
}

// Enhancement: a symbolic input dimension must fail before tensor/validator side effects.
TEST(QnnUnit_Bernoulli_OpBuilderTest, Bernoulli_RejectsSymbolicInputShape) {
  AssertBernoulliSymbolicShapeRejected();
}

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
