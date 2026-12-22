// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstring>
#include <deque>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"

namespace onnxruntime {
namespace test {
namespace {

struct RankCompactionInitializer : FakeOrtValue {
  explicit RankCompactionInitializer(std::vector<float> data) : values(std::move(data)) {}

  std::vector<float> values;
};

struct ValidatedCompactionOp {
  std::string type;
  std::string input_name;
  std::string output_name;
  std::vector<uint32_t> input_shape;
  std::vector<uint32_t> output_shape;
  Qnn_DataType_t input_type;
  Qnn_DataType_t output_type;
  uint32_t input_count = 0;
  std::vector<float> additional_float_inputs;
  std::vector<std::pair<std::string, float>> float_params;
};

std::vector<ValidatedCompactionOp> validated_compaction_ops;
bool reject_compaction_validation = false;
size_t compaction_policy_scan_count = 0;
decltype(OrtApi{}.ReadOpAttr) read_non_float_attribute = nullptr;

Qnn_ErrorHandle_t CaptureCompactionValidation(Qnn_BackendHandle_t, Qnn_OpConfig_t op) {
  if (op.v1.numOfInputs < 1 || op.v1.numOfOutputs != 1) return static_cast<Qnn_ErrorHandle_t>(1);
  const auto& input = op.v1.inputTensors[0];
  const auto& output = op.v1.outputTensors[0];
  const auto* input_dims = qnn::GetQnnTensorDims(input);
  const auto* output_dims = qnn::GetQnnTensorDims(output);
  validated_compaction_ops.push_back(
      {op.v1.typeName, qnn::GetQnnTensorName(input), qnn::GetQnnTensorName(output), {input_dims, input_dims + qnn::GetQnnTensorRank(input)}, {output_dims, output_dims + qnn::GetQnnTensorRank(output)}, qnn::GetQnnTensorDataType(input), qnn::GetQnnTensorDataType(output)});
  auto& captured = validated_compaction_ops.back();
  captured.input_count = op.v1.numOfInputs;
  for (uint32_t index = 1; index < op.v1.numOfInputs; ++index) {
    const auto& tensor = op.v1.inputTensors[index];
    const auto& buffer = qnn::GetQnnTensorClientBuf(tensor);
    if (qnn::GetQnnTensorRank(tensor) != 1 || qnn::GetQnnTensorDims(tensor)[0] != 1 ||
        qnn::GetQnnTensorType(tensor) != QNN_TENSOR_TYPE_STATIC || buffer.data == nullptr) {
      return static_cast<Qnn_ErrorHandle_t>(1);
    }
    if (qnn::GetQnnTensorDataType(tensor) == QNN_DATATYPE_FLOAT_32 && buffer.dataSize == sizeof(float)) {
      float value = 0.0f;
      std::memcpy(&value, buffer.data, sizeof(value));
      captured.additional_float_inputs.push_back(value);
    } else if (qnn::GetQnnTensorDataType(tensor) == QNN_DATATYPE_FLOAT_16 && buffer.dataSize == sizeof(uint16_t)) {
      Ort::Float16_t value;
      std::memcpy(&value.val, buffer.data, sizeof(value.val));
      captured.additional_float_inputs.push_back(value.ToFloat());
    } else {
      return static_cast<Qnn_ErrorHandle_t>(1);
    }
  }
  for (uint32_t index = 0; index < op.v1.numOfParams; ++index) {
    const auto& param = op.v1.params[index];
    if (param.paramType == QNN_PARAMTYPE_SCALAR && param.scalarParam.dataType == QNN_DATATYPE_FLOAT_32) {
      captured.float_params.emplace_back(param.name, param.scalarParam.floatValue);
    }
  }
  return reject_compaction_validation ? static_cast<Qnn_ErrorHandle_t>(1) : QNN_SUCCESS;
}

const std::vector<int64_t> kAbsRank6Shape{2, 1, 4, 1, 3, 1};
const std::vector<uint32_t> kAbsRank6Dims{2, 1, 4, 1, 3, 1};
const std::vector<uint32_t> kAbsCompactDims{2, 4, 3};

// Provide stable graph nodes and tensor metadata for eligibility checks.
struct AbsGraphContext {
  OpBuilderTestContext ctx;
  FakeGraph graph;
  std::deque<FakeValueInfo> values;
  std::deque<FakeOpAttr> attributes;
  std::unique_ptr<OrtGlobalApiOverride> global_api;

  AbsGraphContext() {
    InstallFakeGraphApiStubs(ctx.stub_ort_api);
    read_non_float_attribute = ctx.stub_ort_api.ReadOpAttr;
    ctx.stub_ort_api.ReadOpAttr = [](const OrtOpAttr* attribute, OrtOpAttrType type, void* buffer,
                                     size_t size, size_t* output_size) noexcept -> OrtStatus* {
      const auto* attr = reinterpret_cast<const FakeOpAttr*>(attribute);
      if (type == ORT_OP_ATTR_FLOAT && attr->type == ORT_OP_ATTR_FLOAT) {
        *output_size = sizeof(float);
        const auto bits = static_cast<uint32_t>(attr->int64_value);
        if (buffer != nullptr && size >= sizeof(float)) std::memcpy(buffer, &bits, sizeof(float));
        return nullptr;
      }
      return read_non_float_attribute(attribute, type, buffer, size, output_size);
    };
    ctx.qnn_interface.backendValidateOpConfig = CaptureCompactionValidation;
    ctx.stub_ort_api.Graph_GetModelPath = [](const OrtGraph*, const ORTCHAR_T** path) noexcept -> OrtStatus* {
      static const ORTCHAR_T empty[] = ORT_TSTR("");
      *path = empty;
      return nullptr;
    };
    ctx.stub_ort_api.ValueInfo_IsConstantInitializer =
        [](const OrtValueInfo* value, bool* is_constant) noexcept -> OrtStatus* {
      *is_constant = reinterpret_cast<const FakeValueInfo*>(value)->initializer_value != nullptr;
      return nullptr;
    };
    ctx.stub_ort_api.ValueInfo_GetExternalInitializerInfo =
        [](const OrtValueInfo*, OrtExternalInitializerInfo** external) noexcept -> OrtStatus* {
      *external = nullptr;
      return nullptr;
    };
    ctx.stub_ort_api.GetTensorData = [](const OrtValue* value, const void** data) noexcept -> OrtStatus* {
      const auto* tensor = static_cast<const RankCompactionInitializer*>(reinterpret_cast<const FakeOrtValue*>(value));
      *data = tensor->values.data();
      return nullptr;
    };
    graph.nodes.reserve(4);
    global_api = std::make_unique<OrtGlobalApiOverride>(&ctx.stub_ort_api);
  }

  FakeValueInfo* Value(const std::string& name, ONNXTensorElementDataType type,
                       const std::vector<int64_t>& shape = kAbsRank6Shape) {
    values.push_back(FakeValueInfo{name, type, shape});
    return &values.back();
  }

  void AddNode(FakeValueInfo* input, FakeValueInfo* output, const char* name, const char* type = "Abs") {
    FakeNode node;
    node.name = name;
    node.op_type = type;
    node.since_version = 13;
    node.id = graph.nodes.size();
    node.inputs = {input};
    node.outputs = {output};
    graph.nodes.push_back(std::move(node));
    input->consumers.push_back(&graph.nodes.back());
    output->producer = &graph.nodes.back();
  }

  void SetFloatAttribute(size_t node_index, const char* name, float value) {
    FakeOpAttr attribute;
    attribute.name = name;
    attribute.type = ORT_OP_ATTR_FLOAT;
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(value));
    attribute.int64_value = bits;
    attributes.push_back(std::move(attribute));
    graph.nodes[node_index].attrs[name] = &attributes.back();
  }

  std::unique_ptr<qnn::QnnModelWrapper> Wrapper(qnn::QnnBackendType backend = qnn::QnnBackendType::HTP) {
    ctx.backend_manager.BackendType() = backend;
    return std::make_unique<qnn::QnnModelWrapper>(
        *graph.AsGraph(), ctx.api_ptrs, ctx.ort_logger, *ctx.backend_manager.GetMutable(),
        ctx.input_info, ctx.output_info, qnn::ModelSettings{});
  }

  Ort::Status Validate(qnn::QnnModelWrapper& wrapper, size_t index = 0) {
    OrtNodeUnit node(graph.nodes[index].AsNode(), ctx.stub_ort_api);
    const auto* builder = qnn::GetOpBuilder(graph.nodes[index].op_type);
    if (builder == nullptr) return Ort::Status("Operator builder missing", ORT_FAIL);
    return builder->IsOpSupported(wrapper, node, ctx.ort_logger);
  }
};

}  // namespace

class QnnUnit_AbsRankCompaction_ComponentTest : public ::testing::Test {
 protected:
  void SetUp() override {
    validated_compaction_ops.clear();
    reject_compaction_validation = false;
    compaction_policy_scan_count = 0;
    g_mock_init_reg.clear();
  }
};

TEST_F(QnnUnit_AbsRankCompaction_ComponentTest, CompactsPhysicalDescriptorsPreservingLogicalGraphIO) {
  AbsGraphContext graph;
  auto* input = graph.Value("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
  auto* output = graph.Value("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
  graph.AddNode(input, output, "abs");
  graph.graph.inputs = {input};
  graph.graph.outputs = {output};
  graph.ctx.input_info.indices = {{"input", 0}};
  graph.ctx.output_info.indices = {{"output", 0}};
  auto wrapper = graph.Wrapper();
  const auto status = graph.Validate(*wrapper);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_EQ(validated_compaction_ops.size(), 1u);
  const auto& op = validated_compaction_ops[0];
  EXPECT_EQ(op.type, "ElementWiseAbs");
  EXPECT_EQ(op.input_name, "input");
  EXPECT_EQ(op.output_name, "output");
  EXPECT_EQ(op.input_shape, kAbsCompactDims);
  EXPECT_EQ(op.output_shape, kAbsCompactDims);
  EXPECT_EQ(op.input_type, QNN_DATATYPE_FLOAT_16);
  EXPECT_EQ(op.output_type, QNN_DATATYPE_FLOAT_16);
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("input").GetTensorType(), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("output").GetTensorType(), QNN_TENSOR_TYPE_APP_READ);
  EXPECT_EQ(input->shape, kAbsRank6Shape);
  EXPECT_EQ(output->shape, kAbsRank6Shape);
}

TEST_F(QnnUnit_AbsRankCompaction_ComponentTest, RejectedAbsRollsBackNewDescriptors) {
  AbsGraphContext graph;
  auto* input = graph.Value("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  auto* output = graph.Value("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  graph.AddNode(input, output, "abs");
  auto wrapper = graph.Wrapper();
  ASSERT_TRUE(wrapper->AddTensorWrapper(qnn::QnnTensorWrapper(
      "existing", QNN_TENSOR_TYPE_NATIVE, QNN_DATATYPE_FLOAT_32,
      qnn::QnnQuantParamsWrapper(), std::vector<uint32_t>{4})));
  reject_compaction_validation = true;
  const auto status = graph.Validate(*wrapper);
  EXPECT_FALSE(status.IsOK());
  ASSERT_EQ(validated_compaction_ops.size(), 1u);
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("input"));
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("output"));
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("existing").GetTensorDims(), (std::vector<uint32_t>{4}));
}

TEST_F(QnnUnit_AbsRankCompaction_ComponentTest, SharedStaticInputPreservesBytesAndLogicalShape) {
  AbsGraphContext graph;
  auto* input = graph.Value("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  auto* first = graph.Value("first", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  auto* second = graph.Value("second", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  RankCompactionInitializer initializer(std::vector<float>(24, -7.5f));
  initializer.shape = kAbsRank6Shape;
  input->initializer_value = &initializer;
  graph.graph.initializers = {input};
  graph.AddNode(input, first, "first_abs");
  graph.AddNode(input, second, "second_abs");
  auto wrapper = graph.Wrapper();
  for (size_t index = 0; index < 2; ++index) {
    const auto status = graph.Validate(*wrapper, index);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  }
  ASSERT_EQ(validated_compaction_ops.size(), 2u);
  EXPECT_EQ(validated_compaction_ops[0].input_name, "input");
  EXPECT_EQ(validated_compaction_ops[1].input_name, "input");
  const auto& physical_input = wrapper->GetQnnTensorWrapper("input");
  EXPECT_EQ(physical_input.GetTensorDims(), kAbsCompactDims);
  EXPECT_EQ(physical_input.GetTensorType(), QNN_TENSOR_TYPE_STATIC);
  const auto& buffer = qnn::GetQnnTensorClientBuf(physical_input.GetQnnTensor());
  ASSERT_EQ(buffer.dataSize, initializer.values.size() * sizeof(float));
  ASSERT_NE(buffer.data, nullptr);
  EXPECT_EQ(std::memcmp(buffer.data, initializer.values.data(), buffer.dataSize), 0);
  EXPECT_EQ(input->shape, kAbsRank6Shape);
  EXPECT_EQ(initializer.shape, kAbsRank6Shape);
}

TEST_F(QnnUnit_AbsRankCompaction_ComponentTest, AbsChainUsesConsistentIntermediateDescriptor) {
  AbsGraphContext graph;
  auto* input = graph.Value("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  auto* middle = graph.Value("middle", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  auto* output = graph.Value("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  graph.AddNode(input, middle, "first_abs");
  graph.AddNode(middle, output, "second_abs");
  graph.graph.inputs = {input};
  graph.graph.outputs = {middle, output};
  graph.ctx.input_info.indices = {{"input", 0}};
  graph.ctx.output_info.indices = {{"middle", 0}, {"output", 1}};
  auto wrapper = graph.Wrapper();
  for (size_t index = 0; index < 2; ++index) {
    const auto status = graph.Validate(*wrapper, index);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  }
  ASSERT_EQ(validated_compaction_ops.size(), 2u);
  EXPECT_EQ(validated_compaction_ops[0].output_name, "middle");
  EXPECT_EQ(validated_compaction_ops[1].input_name, "middle");
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("middle").GetTensorDims(), kAbsCompactDims);
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("middle").GetTensorType(), QNN_TENSOR_TYPE_APP_READ);
  EXPECT_EQ(middle->shape, kAbsRank6Shape);
}

TEST_F(QnnUnit_AbsRankCompaction_ComponentTest, MixedGraphKeepsOriginalDescriptors) {
  AbsGraphContext graph;
  auto* input = graph.Value("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  auto* first = graph.Value("first", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  auto* second = graph.Value("second", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  graph.AddNode(input, first, "abs");
  graph.AddNode(input, second, "add", "Add");
  graph.graph.nodes.back().inputs = {input, input};
  auto wrapper = graph.Wrapper();
  const auto status = graph.Validate(*wrapper);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_EQ(validated_compaction_ops.size(), 1u);
  EXPECT_EQ(validated_compaction_ops[0].input_shape, kAbsRank6Dims);
  EXPECT_EQ(validated_compaction_ops[0].output_shape, kAbsRank6Dims);
}

TEST_F(QnnUnit_AbsRankCompaction_ComponentTest, LowerRankAbsMemberDisablesRank6Compaction) {
  AbsGraphContext graph;
  auto* input = graph.Value("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  auto* output = graph.Value("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  auto* lower_input = graph.Value("lower_input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 4, 3});
  auto* lower_output = graph.Value("lower_output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 4, 3});
  graph.AddNode(input, output, "rank6_abs");
  graph.AddNode(lower_input, lower_output, "rank3_abs");
  auto wrapper = graph.Wrapper();
  const auto status = graph.Validate(*wrapper);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_EQ(validated_compaction_ops.size(), 1u);
  EXPECT_EQ(validated_compaction_ops[0].input_shape, kAbsRank6Dims);
  EXPECT_EQ(validated_compaction_ops[0].output_shape, kAbsRank6Dims);
}

TEST_F(QnnUnit_AbsRankCompaction_ComponentTest, IneligibleShapeTypeAndBackendKeepOriginalValidation) {
  for (size_t variant = 0; variant < 5; ++variant) {
    validated_compaction_ops.clear();
    AbsGraphContext graph;
    const auto shape = variant == 0 ? std::vector<int64_t>(6, 2) : kAbsRank6Shape;
    const auto input_type = variant == 4 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    auto* input = graph.Value("input", input_type, shape);
    auto* output = graph.Value("output", variant == 1 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 : input_type,
                               variant == 2 ? std::vector<int64_t>{2, 4, 3} : shape);
    graph.AddNode(input, output, "abs");
    auto wrapper = graph.Wrapper(variant == 3 ? qnn::QnnBackendType::CPU : qnn::QnnBackendType::HTP);
    const auto status = graph.Validate(*wrapper);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
    ASSERT_EQ(validated_compaction_ops.size(), 1u);
    EXPECT_EQ(validated_compaction_ops[0].input_shape.size(), 6u);
    EXPECT_EQ(wrapper->GetQnnTensorWrapper("input").GetTensorDims().size(), 6u);
  }
}

TEST_F(QnnUnit_AbsRankCompaction_ComponentTest, PassthroughGraphInputDisablesCompaction) {
  AbsGraphContext graph;
  auto* input = graph.Value("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  auto* output = graph.Value("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  graph.AddNode(input, output, "abs");
  graph.graph.inputs = {input};
  graph.graph.outputs = {input, output};
  auto wrapper = graph.Wrapper();
  const auto status = graph.Validate(*wrapper);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_EQ(validated_compaction_ops.size(), 1u);
  EXPECT_EQ(validated_compaction_ops[0].input_shape, kAbsRank6Dims);
}

TEST_F(QnnUnit_AbsRankCompaction_ComponentTest, InitializerGraphOutputDisablesCompaction) {
  AbsGraphContext graph;
  auto* input = graph.Value("initializer", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  auto* output = graph.Value("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  RankCompactionInitializer initializer(std::vector<float>(24, -7.5f));
  initializer.shape = kAbsRank6Shape;
  input->initializer_value = &initializer;
  graph.graph.initializers = {input};
  graph.graph.outputs = {input, output};
  graph.ctx.output_info.indices = {{"initializer", 0}, {"output", 1}};
  graph.AddNode(input, output, "abs");
  auto wrapper = graph.Wrapper();
  const auto status = graph.Validate(*wrapper);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_EQ(validated_compaction_ops.size(), 1u);
  EXPECT_EQ(validated_compaction_ops[0].input_shape, kAbsRank6Dims);
  EXPECT_EQ(validated_compaction_ops[0].output_shape, kAbsRank6Dims);
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("initializer").GetTensorDims(), kAbsRank6Dims);
  EXPECT_EQ(input->shape, kAbsRank6Shape);
  EXPECT_EQ(initializer.shape, kAbsRank6Shape);
  const auto* policy = wrapper->GetCachedRankCompactionGraphPlan();
  ASSERT_NE(policy, nullptr);
  EXPECT_TRUE(policy->eligible_nodes.empty());
}

TEST_F(QnnUnit_AbsRankCompaction_ComponentTest, ConflictingExistingDescriptorIsPreserved) {
  AbsGraphContext graph;
  auto* input = graph.Value("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  auto* output = graph.Value("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  graph.AddNode(input, output, "abs");
  auto wrapper = graph.Wrapper();
  ASSERT_TRUE(wrapper->AddTensorWrapper(qnn::QnnTensorWrapper(
      "input", QNN_TENSOR_TYPE_NATIVE, QNN_DATATYPE_FLOAT_32,
      qnn::QnnQuantParamsWrapper(), std::vector<uint32_t>(kAbsRank6Dims))));
  const auto status = graph.Validate(*wrapper);
  EXPECT_FALSE(status.IsOK());
  EXPECT_TRUE(validated_compaction_ops.empty());
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("input").GetTensorDims(), kAbsRank6Dims);
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("output"));
}

TEST_F(QnnUnit_AbsRankCompaction_ComponentTest, UnknownAndNegativeDimensionsAreRejectedBeforeCompaction) {
  AbsGraphContext graph;
  auto wrapper = graph.Wrapper();
  std::vector<uint32_t> shape;
  EXPECT_FALSE(wrapper->GetOnnxShape(std::nullopt, shape));
  EXPECT_FALSE(wrapper->GetOnnxShape(std::vector<int64_t>{2, 1, -1, 1, 3, 1}, shape));
}

TEST_F(QnnUnit_AbsRankCompaction_ComponentTest, PolicyCachesAreIndependentAndKeepFirstDecision) {
  AbsGraphContext graph;
  auto* input = graph.Value("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  auto* first = graph.Value("first", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  auto* second = graph.Value("second", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  graph.AddNode(input, first, "first_abs");
  graph.AddNode(input, second, "second_abs");
  const auto* first_node = graph.graph.nodes[0].AsNode();
  const auto* second_node = graph.graph.nodes[1].AsNode();
  auto first_wrapper = graph.Wrapper();
  auto second_wrapper = graph.Wrapper();
  EXPECT_EQ(first_wrapper->GetCachedRankCompactionGraphPlan(), nullptr);
  EXPECT_EQ(second_wrapper->GetCachedRankCompactionGraphPlan(), nullptr);
  const auto* first_cache = &first_wrapper->GetRankCompactionGraphPlan();
  EXPECT_EQ(first_wrapper->GetCachedRankCompactionGraphPlan(), first_cache);
  EXPECT_EQ(&first_wrapper->GetRankCompactionGraphPlan(), first_cache);
  EXPECT_EQ(second_wrapper->GetCachedRankCompactionGraphPlan(), nullptr);
  const auto* second_cache = &second_wrapper->GetRankCompactionGraphPlan();
  EXPECT_NE(first_cache, second_cache);
  EXPECT_EQ(first_cache->eligible_nodes.count(first_node), 1u);
  EXPECT_EQ(first_cache->eligible_nodes.count(second_node), 1u);
  EXPECT_EQ(second_cache->eligible_nodes.count(first_node), 1u);
  EXPECT_EQ(second_cache->eligible_nodes.count(second_node), 1u);
  EXPECT_EQ(first_cache->tensor_shapes.at("input").logical_shape, kAbsRank6Dims);
  EXPECT_EQ(first_cache->tensor_shapes.at("input").physical_shape, kAbsCompactDims);
  EXPECT_EQ(first_cache->tensor_shapes.at("input").qnn_data_type, QNN_DATATYPE_FLOAT_32);
}

TEST_F(QnnUnit_AbsRankCompaction_ComponentTest, CachedIneligiblePolicyDiffersFromUnevaluatedPolicy) {
  AbsGraphContext graph;
  auto wrapper = graph.Wrapper();
  EXPECT_EQ(wrapper->GetCachedRankCompactionGraphPlan(), nullptr);
  const auto* cache = &wrapper->GetRankCompactionGraphPlan();
  EXPECT_EQ(wrapper->GetCachedRankCompactionGraphPlan(), cache);
  EXPECT_TRUE(cache->eligible_nodes.empty());
  EXPECT_TRUE(cache->tensor_shapes.empty());
  EXPECT_EQ(&wrapper->GetRankCompactionGraphPlan(), cache);
}

TEST_F(QnnUnit_AbsRankCompaction_ComponentTest, WholeGraphEligibilityIsScannedOncePerWrapper) {
  AbsGraphContext graph;
  auto* input = graph.Value("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  auto* first = graph.Value("first", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  auto* second = graph.Value("second", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  graph.AddNode(input, first, "first_abs");
  graph.AddNode(input, second, "second_abs");
  graph.ctx.stub_ort_api.Graph_GetNumNodes = [](const OrtGraph* value, size_t* count) noexcept -> OrtStatus* {
    ++compaction_policy_scan_count;
    *count = reinterpret_cast<const FakeGraph*>(value)->nodes.size();
    return nullptr;
  };
  auto wrapper = graph.Wrapper();
  compaction_policy_scan_count = 0;
  for (size_t index = 0; index < 2; ++index) {
    const auto status = graph.Validate(*wrapper, index);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
    EXPECT_EQ(compaction_policy_scan_count, 1u);
  }
  ASSERT_EQ(validated_compaction_ops.size(), 2u);
  for (const auto& op : validated_compaction_ops) EXPECT_EQ(op.input_shape, kAbsCompactDims);
}

TEST_F(QnnUnit_AbsRankCompaction_ComponentTest, EmptyGraphCannotAuthorizeDetachedNode) {
  AbsGraphContext graph;
  auto* input = graph.Value("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  auto* output = graph.Value("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  FakeNode detached;
  detached.op_type = "Abs";
  detached.since_version = 13;
  detached.inputs = {input};
  detached.outputs = {output};
  OrtNodeUnit node(detached.AsNode(), graph.ctx.stub_ort_api);
  auto wrapper = graph.Wrapper();
  const auto* builder = qnn::GetOpBuilder("Abs");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->IsOpSupported(*wrapper, node, graph.ctx.ort_logger);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_EQ(validated_compaction_ops.size(), 1u);
  EXPECT_EQ(validated_compaction_ops[0].input_shape, kAbsRank6Dims);
  const auto* policy = wrapper->GetCachedRankCompactionGraphPlan();
  ASSERT_NE(policy, nullptr);
  EXPECT_TRUE(policy->eligible_nodes.empty());
}

TEST_F(QnnUnit_AbsRankCompaction_ComponentTest, PerChannelQDQBypassesCompactionPolicy) {
  const auto* scales = g_mock_init_reg.AddTensorFloat("scales", {4}, {0.25f, 0.25f, 0.25f, 0.25f});
  const auto* zero_points = g_mock_init_reg.AddTensorUint8("zero_points", {4}, {0, 0, 0, 0});
  OpBuilderTestContext ctx;
  InstallFakeGraphApiStubs(ctx.stub_ort_api);
  SetupMockInitRegistryStubs(ctx);
  ctx.qnn_interface.backendValidateOpConfig = CaptureCompactionValidation;
  auto input = MakeMockQDQIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, kAbsRank6Shape, scales, zero_points, 2);
  auto output = MakeMockQDQIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, kAbsRank6Shape, scales, zero_points, 2);
  auto node = MakeMockQDQNodeUnit("Abs", {input}, {output}, "abs_qdq", "", 13);
  // Use the initializer registry for explicit and global ORT API calls.
  OrtGlobalApiOverride initializer_api(&ctx.stub_ort_api);
  ASSERT_EQ(node.Get().UnitType(), OrtNodeUnit::Type::QDQGroup);
  const auto* target = reinterpret_cast<const FakeNode*>(&node.Get().GetNode());
  FakeGraph graph;
  ASSERT_NE(target->inputs[0]->producer, nullptr);
  ASSERT_FALSE(target->outputs[0]->consumers.empty());
  graph.nodes = {*target->inputs[0]->producer, *target, *target->outputs[0]->consumers[0]};
  auto wrapper = std::make_unique<qnn::QnnModelWrapper>(
      *graph.AsGraph(), ctx.api_ptrs, ctx.ort_logger, *ctx.backend_manager.GetMutable(),
      ctx.input_info, ctx.output_info, qnn::ModelSettings{});
  const auto* builder = qnn::GetOpBuilder("Abs");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_EQ(validated_compaction_ops.size(), 1u);
  EXPECT_EQ(validated_compaction_ops[0].input_shape, kAbsRank6Dims);
  EXPECT_TRUE(wrapper->GetRankCompactionGraphPlan().eligible_nodes.empty());
  EXPECT_TRUE(wrapper->GetQnnTensorWrapper("input").GetQnnQuantParams().IsPerChannel());
}

TEST_F(QnnUnit_AbsRankCompaction_ComponentTest, PoliciesRemainPerOperatorWithSharedBuilders) {
  ASSERT_EQ(qnn::GetOpBuilder("Abs"), qnn::GetOpBuilder("Add"));
  for (const char* op : {"Abs", "Neg", "Ceil", "Floor", "Round", "Relu", "Sqrt", "Elu", "LeakyRelu"}) {
    SCOPED_TRACE(op);
    EXPECT_EQ(qnn::GetRankCompactionPolicy(op), qnn::RankCompactionPolicy::PointwiseUnary);
  }
  for (const char* op : {"Add", "Transpose", "MatMul", "Softmax", "ReduceSum"}) {
    SCOPED_TRACE(op);
    EXPECT_EQ(qnn::GetRankCompactionPolicy(op), qnn::RankCompactionPolicy::Disabled);
  }
}

TEST_F(QnnUnit_AbsRankCompaction_ComponentTest, MixedUnaryChainSharesPhysicalViewsAndKeepsLogicalShapes) {
  AbsGraphContext graph;
  auto* input = graph.Value("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  auto* absolute = graph.Value("absolute", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  auto* negative = graph.Value("negative", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  auto* output = graph.Value("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  graph.AddNode(input, absolute, "abs", "Abs");
  graph.AddNode(absolute, negative, "neg", "Neg");
  graph.AddNode(negative, output, "sqrt", "Sqrt");
  graph.graph.inputs = {input};
  graph.graph.outputs = {output};
  graph.ctx.input_info.indices = {{"input", 0}};
  graph.ctx.output_info.indices = {{"output", 0}};
  auto wrapper = graph.Wrapper();
  for (size_t index = 0; index < 3; ++index) {
    const auto status = graph.Validate(*wrapper, index);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
    OrtNodeUnit node(graph.graph.nodes[index].AsNode(), graph.ctx.stub_ort_api);
    qnn::TensorInfo logical;
    const auto logical_status = wrapper->GetTensorInfo(node.Inputs()[0], logical);
    ASSERT_TRUE(logical_status.IsOK()) << logical_status.GetErrorMessage();
    EXPECT_EQ(logical.shape, kAbsRank6Dims);
  }
  ASSERT_EQ(validated_compaction_ops.size(), 3u);
  for (const auto& op : validated_compaction_ops) {
    EXPECT_EQ(op.input_shape, kAbsCompactDims);
    EXPECT_EQ(op.output_shape, kAbsCompactDims);
    EXPECT_EQ(op.input_count, 1u);
  }
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("absolute").GetTensorDims(), kAbsCompactDims);
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("negative").GetTensorDims(), kAbsCompactDims);
  EXPECT_EQ(absolute->shape, kAbsRank6Shape);
  EXPECT_EQ(negative->shape, kAbsRank6Shape);
}

TEST_F(QnnUnit_AbsRankCompaction_ComponentTest, SingleUnitMixedUnaryChainUsesRank3PhysicalViews) {
  const std::vector<int64_t> logical_shape{1, 2, 2, 2, 2, 2};
  const std::vector<uint32_t> physical_shape{8, 2, 2};
  AbsGraphContext graph;
  auto* input = graph.Value("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, logical_shape);
  auto* negative = graph.Value("negative", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, logical_shape);
  auto* absolute = graph.Value("absolute", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, logical_shape);
  auto* output = graph.Value("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, logical_shape);
  graph.AddNode(input, negative, "neg", "Neg");
  graph.AddNode(negative, absolute, "abs", "Abs");
  graph.AddNode(absolute, output, "sqrt", "Sqrt");
  graph.graph.inputs = {input};
  graph.graph.outputs = {output};
  graph.ctx.input_info.indices = {{"input", 0}};
  graph.ctx.output_info.indices = {{"output", 0}};
  auto wrapper = graph.Wrapper();
  for (size_t index = 0; index < 3; ++index) {
    const auto status = graph.Validate(*wrapper, index);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  }
  ASSERT_EQ(validated_compaction_ops.size(), 3u);
  for (const auto& op : validated_compaction_ops) {
    EXPECT_EQ(op.input_shape, physical_shape);
    EXPECT_EQ(op.output_shape, physical_shape);
  }
  EXPECT_EQ(input->shape, logical_shape);
  EXPECT_EQ(negative->shape, logical_shape);
  EXPECT_EQ(absolute->shape, logical_shape);
  EXPECT_EQ(output->shape, logical_shape);
}

TEST_F(QnnUnit_AbsRankCompaction_ComponentTest, SharedStaticInputWorksAcrossDifferentUnaryOperators) {
  AbsGraphContext graph;
  auto* input = graph.Value("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  auto* first = graph.Value("first", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  auto* second = graph.Value("second", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  RankCompactionInitializer initializer(std::vector<float>(24, 4.0f));
  initializer.shape = kAbsRank6Shape;
  input->initializer_value = &initializer;
  graph.graph.initializers = {input};
  graph.AddNode(input, first, "neg", "Neg");
  graph.AddNode(input, second, "sqrt", "Sqrt");
  graph.graph.outputs = {first, second};
  auto wrapper = graph.Wrapper();
  for (size_t index = 0; index < 2; ++index) {
    const auto status = graph.Validate(*wrapper, index);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  }
  ASSERT_EQ(validated_compaction_ops.size(), 2u);
  const auto& tensor = wrapper->GetQnnTensorWrapper("input");
  EXPECT_EQ(tensor.GetTensorDims(), kAbsCompactDims);
  EXPECT_EQ(tensor.GetTensorType(), QNN_TENSOR_TYPE_STATIC);
  const auto& buffer = qnn::GetQnnTensorClientBuf(tensor.GetQnnTensor());
  ASSERT_EQ(buffer.dataSize, initializer.values.size() * sizeof(float));
  ASSERT_NE(buffer.data, nullptr);
  EXPECT_EQ(std::memcmp(buffer.data, initializer.values.data(), buffer.dataSize), 0);
  EXPECT_EQ(input->shape, kAbsRank6Shape);
}

TEST_F(QnnUnit_AbsRankCompaction_ComponentTest, EluKeepsNonDefaultAlphaAttribute) {
  for (auto type : {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16}) {
    validated_compaction_ops.clear();
    AbsGraphContext graph;
    auto* input = graph.Value("input", type);
    auto* output = graph.Value("output", type);
    graph.AddNode(input, output, "elu", "Elu");
    graph.SetFloatAttribute(0, "alpha", 1.5f);
    auto wrapper = graph.Wrapper();
    const auto status = graph.Validate(*wrapper);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
    ASSERT_EQ(validated_compaction_ops.size(), 1u);
    const auto& op = validated_compaction_ops[0];
    EXPECT_EQ(op.input_count, 1u);
    EXPECT_EQ(op.input_shape, kAbsCompactDims);
    EXPECT_EQ(op.output_shape, kAbsCompactDims);
    ASSERT_EQ(op.float_params.size(), 1u);
    EXPECT_EQ(op.float_params[0].first, "alpha");
    EXPECT_EQ(op.float_params[0].second, 1.5f);
  }
}

TEST_F(QnnUnit_AbsRankCompaction_ComponentTest, LeakyReluKeepsTypedScalarAlphaInput) {
  for (auto type : {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16}) {
    validated_compaction_ops.clear();
    AbsGraphContext graph;
    auto* input = graph.Value("input", type);
    auto* output = graph.Value("output", type);
    graph.AddNode(input, output, "leaky_relu", "LeakyRelu");
    graph.SetFloatAttribute(0, "alpha", 0.5f);
    auto wrapper = graph.Wrapper();
    const auto status = graph.Validate(*wrapper);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
    ASSERT_EQ(validated_compaction_ops.size(), 1u);
    const auto& op = validated_compaction_ops[0];
    EXPECT_EQ(op.input_count, 2u);
    EXPECT_EQ(op.input_shape, kAbsCompactDims);
    EXPECT_EQ(op.output_shape, kAbsCompactDims);
    ASSERT_EQ(op.additional_float_inputs.size(), 1u);
    EXPECT_EQ(op.additional_float_inputs[0], 0.5f);
  }
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
