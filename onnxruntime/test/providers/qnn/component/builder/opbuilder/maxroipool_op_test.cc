// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "QnnOpDef.h"
#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_utils.h"
#include "core/providers/qnn/common/qnn_graph_utils.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/maxroipool/maxroipool_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime {
namespace test {
namespace {

using Json = nlohmann::json;
size_t maxroipool_validation_calls = 0;
size_t maxroipool_emission_calls = 0;
decltype(OrtApi::ReadOpAttr) maxroipool_read_op_attr = nullptr;

// The maintained fake graph supports string/int attributes. Keep this model's
// float adapter local so spatial_scale is read as an actual FLOAT attribute.
void InstallMaxRoiPoolAttributeStubs(OrtApi& api) {
  maxroipool_read_op_attr = api.ReadOpAttr;
  api.ReadOpAttr = [](const OrtOpAttr* attr, OrtOpAttrType expected_type, void* buffer,
                      size_t buffer_size, size_t* out_size) noexcept -> OrtStatus* {
    const auto* fake = reinterpret_cast<const FakeOpAttr*>(attr);
    if (fake->type == OrtOpAttrType::ORT_OP_ATTR_FLOAT && expected_type == OrtOpAttrType::ORT_OP_ATTR_FLOAT) {
      *out_size = sizeof(float);
      if (buffer != nullptr && buffer_size >= sizeof(float) && fake->string_value.size() == sizeof(float)) {
        std::memcpy(buffer, fake->string_value.data(), sizeof(float));
      }
      return nullptr;
    }
    return maxroipool_read_op_attr(attr, expected_type, buffer, buffer_size, out_size);
  };
}

void InstallMaxRoiPoolStubs(OpBuilderTestContext& ctx) {
  maxroipool_validation_calls = 0;
  maxroipool_emission_calls = 0;
  SetupMockInitRegistryStubs(ctx);
  ctx.input_info.names = {"X"};
  ctx.input_info.indices = {{"X", 0}};
  ctx.output_info.names = {"Y"};
  ctx.output_info.indices = {{"Y", 0}};
  ctx.qnn_interface.graphCreate = [](Qnn_ContextHandle_t context, const char*, const QnnGraph_Config_t**,
                                     Qnn_GraphHandle_t* graph) -> Qnn_ErrorHandle_t {
    *graph = reinterpret_cast<Qnn_GraphHandle_t>(context);
    return QNN_GRAPH_NO_ERROR;
  };
  ctx.qnn_interface.tensorCreateGraphTensor = [](Qnn_GraphHandle_t, Qnn_Tensor_t*) -> Qnn_ErrorHandle_t {
    return QNN_TENSOR_NO_ERROR;
  };
  ctx.qnn_interface.graphAddNode = [](Qnn_GraphHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t {
    ++maxroipool_emission_calls;
    return QNN_GRAPH_NO_ERROR;
  };
  ctx.qnn_interface.backendValidateOpConfig = [](Qnn_BackendHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t {
    ++maxroipool_validation_calls;
    return QNN_SUCCESS;
  };
}

void InitializeMaxRoiPoolGraph(OpBuilderTestContext& ctx, qnn::QnnModelWrapper& wrapper) {
  ctx.graph_emitter = ctx.backend_manager.GetMutable()->CreateGraphEmitter();
  ASSERT_NE(ctx.graph_emitter, nullptr);
  ASSERT_TRUE(wrapper.CreateQnnGraph(*ctx.graph_emitter,
                                     reinterpret_cast<Qnn_ContextHandle_t>(&ctx.fake_graph_sentinel_), "maxroipool"));
}

std::vector<FakeOpAttr> MakeMaxRoiPoolAttributes(const MaxRoiPoolSpec& spec) {
  FakeOpAttr scale;
  scale.name = "spatial_scale";
  scale.type = OrtOpAttrType::ORT_OP_ATTR_FLOAT;
  scale.string_value.assign(reinterpret_cast<const char*>(&spec.spatial_scale), sizeof(float));
  return {FakeOpAttr::MakeInt64s("pooled_shape", spec.pooled_shape), scale};
}

OrtNodeUnitIODef MakeMaxRoiPoolInput(const MaxRoiPoolSpec& spec, bool nhwc) {
  const auto& s = spec.input_shape;
  const auto shape = nhwc ? std::vector<int64_t>{s[0], s[2], s[3], s[1]} : s;
  return MakeMockIODef("X", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, shape);
}

MockNodeUnit BuildMaxRoiPoolModel(const MaxRoiPoolSpec& spec, bool nhwc) {
  const int64_t num_rois = static_cast<int64_t>(spec.rois.size() / 5);
  const auto channels = spec.input_shape[1];
  const auto shape = nhwc ? std::vector<int64_t>{num_rois, spec.pooled_shape[0], spec.pooled_shape[1], channels}
                          : std::vector<int64_t>{num_rois, channels, spec.pooled_shape[0], spec.pooled_shape[1]};
  return MakeMockNodeUnit("MaxRoiPool",
                          {MakeMaxRoiPoolInput(spec, nhwc),
                           MakeMockIODef("rois", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{num_rois, 5})},
                          {MakeMockIODef("Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, shape)},
                          "maxroipool_node", nhwc ? kMSInternalNHWCDomain : kOnnxDomain, 13, 0,
                          MakeMaxRoiPoolAttributes(spec));
}

void AssertMaxRoiPoolAttributes(const OrtNodeUnit& node, const MaxRoiPoolSpec& spec) {
  OrtNodeAttrHelper attributes(node);
  EXPECT_EQ(attributes.Get("pooled_shape", std::vector<int64_t>{}), spec.pooled_shape);
  EXPECT_FLOAT_EQ(attributes.Get("spatial_scale", 1.f), spec.spatial_scale);
}

void AssertMaxRoiPoolTensor(const Json& tensors, const std::string& name,
                            const std::vector<int64_t>& shape, Qnn_TensorType_t type) {
  ASSERT_TRUE(tensors.contains(name)) << name;
  const auto& tensor = tensors.at(name);
  AssertQnnGraphTensor(tensor, shape, QNN_DATATYPE_FLOAT_32);
  EXPECT_EQ(tensor.at("type"), type);
  EXPECT_EQ(tensor.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
}

void AssertMaxRoiPoolScalar(const Json& node, const char* name, Qnn_DataType_t dtype, uint32_t value) {
  EXPECT_EQ(node.at("scalar_params").at(name),
            (Json{{std::to_string(static_cast<uint32_t>(dtype)), value}}));
}

void AssertMaxRoiPoolTranslation(qnn::QnnModelWrapper& wrapper, const MaxRoiPoolSpec& spec) {
  const auto& graph = wrapper.GetQnnJSONGraph().at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  ASSERT_EQ(nodes.size(), spec.total_nodes);
  std::map<std::string, const Json*> producers;
  std::map<std::string, size_t> counts;
  for (const auto& node : nodes) {
    const auto type = node.at("type").get<std::string>();
    EXPECT_TRUE(type == QNN_OP_STRIDED_SLICE || type == QNN_OP_REDUCE_MAX ||
                type == QNN_OP_CONCAT || type == QNN_OP_RESHAPE)
        << type;
    EXPECT_EQ(node.at("package"), QNN_OP_PACKAGE_NAME_QTI_AISW);
    ++counts[type];
    ASSERT_EQ(node.at("output_names").size(), 1u);
    for (const auto& input : node.at("input_names")) {
      EXPECT_TRUE(tensors.contains(input.get<std::string>())) << input;
    }
    const auto name = node.at("output_names").at(0).get<std::string>();
    EXPECT_TRUE(tensors.contains(name)) << name;
    EXPECT_TRUE(producers.emplace(name, &node).second) << name;
  }
  const std::array<const char*, 4> types{QNN_OP_STRIDED_SLICE, QNN_OP_REDUCE_MAX, QNN_OP_CONCAT, QNN_OP_RESHAPE};
  for (size_t i = 0; i < types.size(); ++i) EXPECT_EQ(counts[types[i]], spec.node_counts[i]) << types[i];
  EXPECT_FALSE(tensors.contains("rois"));
  EXPECT_FALSE(wrapper.IsQnnTensorWrapperExist("rois"));
  for (auto it = tensors.begin(); it != tensors.end(); ++it) {
    EXPECT_EQ(it.value().at("data_type"), QNN_DATATYPE_FLOAT_32);
    EXPECT_EQ(it.value().at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
    if (it.key() != "X" && it.value().at("type") != QNN_TENSOR_TYPE_STATIC) {
      EXPECT_EQ(producers.count(it.key()), 1u) << it.key();
    }
  }

  const int64_t channels = spec.input_shape[1];
  const int64_t ph = spec.pooled_shape[0];
  const int64_t pw = spec.pooled_shape[1];
  const size_t bins_per_roi = static_cast<size_t>(ph * pw);
  const size_t num_rois = spec.rois.size() / 5;
  ASSERT_EQ(spec.bins.size(), num_rois * bins_per_roi);
  ASSERT_NO_FATAL_FAILURE(AssertMaxRoiPoolTensor(tensors, "X",
                                                 {spec.input_shape[0], spec.input_shape[2], spec.input_shape[3], channels},
                                                 QNN_TENSOR_TYPE_APP_WRITE));
  ASSERT_NO_FATAL_FAILURE(AssertMaxRoiPoolTensor(tensors, "Y", {static_cast<int64_t>(num_rois), ph, pw, channels},
                                                 QNN_TENSOR_TYPE_APP_READ));
  const std::string base = "maxroipool_node0";
  const std::string zero_name = base + "_zero_bin";
  std::vector<std::vector<std::string>> bin_outputs(num_rois);
  size_t empty_bins = 0;
  for (size_t i = 0; i < spec.bins.size(); ++i) {
    const auto& b = spec.bins[i];
    const auto roi = i / bins_per_roi;
    const auto row = (i % bins_per_roi) / static_cast<size_t>(pw);
    const auto column = i % static_cast<size_t>(pw);
    SCOPED_TRACE(spec.name);
    SCOPED_TRACE(i);
    const auto suffix = "_r" + std::to_string(roi) + "_p" + std::to_string(row) + std::to_string(column) +
                        "_h" + std::to_string(b[1]) + "_w" + std::to_string(b[3]);
    const auto slice_name = base + "_slice" + suffix;
    const auto reduce_name = base + "_rmax" + suffix;
    if (b[2] <= b[1] || b[4] <= b[3]) {
      ++empty_bins;
      EXPECT_FALSE(tensors.contains(slice_name));
      EXPECT_FALSE(tensors.contains(reduce_name));
      bin_outputs[roi].push_back(zero_name);
      continue;
    }
    ASSERT_NE(producers.find(slice_name), producers.end());
    const auto& slice = *producers.at(slice_name);
    AssertQnnGraphNode(slice, QNN_OP_STRIDED_SLICE, {"X"}, {slice_name});
    ASSERT_EQ(slice.at("tensor_params").size(), 1u);
    EXPECT_TRUE(slice.at("scalar_params").empty());
    const auto& range_group = slice.at("tensor_params").at(QNN_OP_STRIDED_SLICE_PARAM_RANGES);
    ASSERT_EQ(range_group.size(), 1u);
    const auto ranges = range_group.begin().value();
    EXPECT_EQ(ranges.at("dims"), (Json{4, 3}));
    EXPECT_EQ(ranges.at("data_type"), QNN_DATATYPE_INT_32);
    EXPECT_EQ(ranges.at("data"), (Json{{b[0], b[0] + 1, 1}, {b[1], b[2], 1}, {b[3], b[4], 1}, {0, channels, 1}}));
    ASSERT_NO_FATAL_FAILURE(AssertMaxRoiPoolTensor(tensors, slice_name, {1, b[2] - b[1], b[4] - b[3], channels},
                                                   QNN_TENSOR_TYPE_NATIVE));
    ASSERT_NE(producers.find(reduce_name), producers.end());
    const auto& reduce = *producers.at(reduce_name);
    AssertQnnGraphNode(reduce, QNN_OP_REDUCE_MAX, {slice_name}, {reduce_name});
    ASSERT_EQ(reduce.at("tensor_params").size(), 1u);
    const auto& axes_group = reduce.at("tensor_params").at(QNN_OP_REDUCE_MAX_PARAM_AXES);
    ASSERT_EQ(axes_group.size(), 1u);
    const auto axes = axes_group.begin().value();
    EXPECT_EQ(axes.at("dims"), (Json{2}));
    EXPECT_EQ(axes.at("data_type"), QNN_DATATYPE_UINT_32);
    EXPECT_EQ(axes.at("data"), (Json{1, 2}));
    ASSERT_EQ(reduce.at("scalar_params").size(), 1u);
    AssertMaxRoiPoolScalar(reduce, QNN_OP_REDUCE_MAX_PARAM_KEEP_DIMS, QNN_DATATYPE_BOOL_8, 1);
    ASSERT_NO_FATAL_FAILURE(AssertMaxRoiPoolTensor(tensors, reduce_name, {1, 1, 1, channels}, QNN_TENSOR_TYPE_NATIVE));
    bin_outputs[roi].push_back(reduce_name);
  }

  size_t static_tensors = 0;
  for (const auto& [name, tensor] : wrapper.GetModelTensorsMap()) {
    if (tensor.GetTensorType() != QNN_TENSOR_TYPE_STATIC) continue;
    ++static_tensors;
    EXPECT_EQ(name, zero_name);
    EXPECT_EQ(tensor.GetTensorDataType(), QNN_DATATYPE_FLOAT_32);
    EXPECT_EQ(tensor.GetTensorDims(), (std::vector<uint32_t>{1, 1, 1, static_cast<uint32_t>(channels)}));
    const auto& qnn_tensor = tensor.GetQnnTensor();
    EXPECT_EQ(qnn::GetQnnTensorQParams(qnn_tensor).encodingDefinition, QNN_DEFINITION_UNDEFINED);
    const auto& buffer = qnn::GetQnnTensorClientBuf(qnn_tensor);
    ASSERT_EQ(buffer.dataSize, static_cast<size_t>(channels) * sizeof(float));
    ASSERT_NE(buffer.data, nullptr);
    const auto* bytes = static_cast<const uint8_t*>(buffer.data);
    for (size_t i = 0; i < buffer.dataSize; ++i) EXPECT_EQ(bytes[i], 0u);
  }
  EXPECT_EQ(static_tensors, empty_bins == 0 ? 0u : 1u);
  if (empty_bins != 0) {
    ASSERT_NO_FATAL_FAILURE(AssertMaxRoiPoolTensor(tensors, zero_name, {1, 1, 1, channels}, QNN_TENSOR_TYPE_STATIC));
    size_t zero_consumers = 0;
    for (const auto& node : nodes) {
      for (const auto& input : node.at("input_names")) zero_consumers += input == zero_name;
    }
    EXPECT_EQ(zero_consumers, empty_bins);
    EXPECT_EQ(producers.count(zero_name), 0u);
  }

  std::vector<std::string> tiles;
  for (size_t roi = 0; roi < num_rois; ++roi) {
    const auto concat_name = base + "_roi_concat_r" + std::to_string(roi);
    ASSERT_NE(producers.find(concat_name), producers.end());
    const auto& concat = *producers.at(concat_name);
    AssertQnnGraphNode(concat, bins_per_roi == 1 ? QNN_OP_RESHAPE : QNN_OP_CONCAT, bin_outputs[roi], {concat_name});
    EXPECT_TRUE(concat.at("tensor_params").empty());
    if (bins_per_roi > 1) {
      ASSERT_EQ(concat.at("scalar_params").size(), 1u);
      AssertMaxRoiPoolScalar(concat, QNN_OP_CONCAT_PARAM_AXIS, QNN_DATATYPE_UINT_32, 1);
    } else {
      EXPECT_TRUE(concat.at("scalar_params").empty());
    }
    ASSERT_NO_FATAL_FAILURE(AssertMaxRoiPoolTensor(tensors, concat_name, {1, ph * pw, 1, channels}, QNN_TENSOR_TYPE_NATIVE));
    const auto tile_name = base + "_roi_tile_r" + std::to_string(roi);
    ASSERT_NE(producers.find(tile_name), producers.end());
    const auto& tile = *producers.at(tile_name);
    AssertQnnGraphNode(tile, QNN_OP_RESHAPE, {concat_name}, {tile_name});
    EXPECT_TRUE(tile.at("scalar_params").empty());
    EXPECT_TRUE(tile.at("tensor_params").empty());
    ASSERT_NO_FATAL_FAILURE(AssertMaxRoiPoolTensor(tensors, tile_name, {1, ph, pw, channels}, QNN_TENSOR_TYPE_NATIVE));
    tiles.push_back(tile_name);
  }
  ASSERT_NE(producers.find("Y"), producers.end());
  const auto& output = *producers.at("Y");
  AssertQnnGraphNode(output, num_rois == 1 ? QNN_OP_RESHAPE : QNN_OP_CONCAT, tiles, {"Y"});
  EXPECT_TRUE(output.at("tensor_params").empty());
  if (num_rois > 1) {
    ASSERT_EQ(output.at("scalar_params").size(), 1u);
    AssertMaxRoiPoolScalar(output, QNN_OP_CONCAT_PARAM_AXIS, QNN_DATATYPE_UINT_32, 0);
  } else {
    EXPECT_TRUE(output.at("scalar_params").empty());
  }
}

// Common deterministic builder contracts use mock composition; this does not
// execute the retiring QNN CPU backend or claim HTP/device numerical support.
void RunMaxRoiPoolTranslation(const MaxRoiPoolSpec& spec) {
  g_mock_init_reg.clear();
  qnn::utils::UniqueNameGenerator().Reset();
  g_mock_init_reg.AddTensorFloat("rois", {static_cast<int64_t>(spec.rois.size() / 5), 5}, spec.rois);
  OpBuilderTestContext ctx;
  InstallMaxRoiPoolStubs(ctx);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  const auto* builder = qnn::GetOpBuilder("MaxRoiPool");
  ASSERT_NE(builder, nullptr);
  {
    auto original = BuildMaxRoiPoolModel(spec, false);
    OrtApi attr_api = Ort::GetApi();
    InstallMaxRoiPoolAttributeStubs(attr_api);
    OrtGlobalApiOverride attributes(&attr_api);
    ASSERT_NO_FATAL_FAILURE(AssertMaxRoiPoolAttributes(original, spec));
    const auto supported = builder->IsOpSupported(*wrapper, original, ctx.ort_logger);
    ASSERT_TRUE(supported.IsOK()) << supported.GetErrorMessage();
    EXPECT_TRUE(wrapper->GetModelTensorsMap().empty());
    EXPECT_EQ(maxroipool_validation_calls, 0u);
  }
  auto node = BuildMaxRoiPoolModel(spec, true);
  OrtApi attr_api = Ort::GetApi();
  InstallMaxRoiPoolAttributeStubs(attr_api);
  OrtGlobalApiOverride attributes(&attr_api);
  ASSERT_NO_FATAL_FAILURE(AssertMaxRoiPoolAttributes(node, spec));
  ASSERT_NO_FATAL_FAILURE(InitializeMaxRoiPoolGraph(ctx, *wrapper));
  const auto supported = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  ASSERT_TRUE(supported.IsOK()) << supported.GetErrorMessage();
  EXPECT_EQ(maxroipool_validation_calls, spec.total_nodes);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  EXPECT_EQ(maxroipool_emission_calls, spec.total_nodes);
  ASSERT_NO_FATAL_FAILURE(AssertMaxRoiPoolTranslation(*wrapper, spec));
}

void AssertMaxRoiPoolRejected(const MaxRoiPoolSpec& spec, bool during_build, const char* diagnostic) {
  g_mock_init_reg.clear();
  qnn::utils::UniqueNameGenerator().Reset();
  if (spec.constant_rois) {
    g_mock_init_reg.AddTensorFloat("rois", {static_cast<int64_t>(spec.rois.size() / 5), 5}, spec.rois);
  }
  OpBuilderTestContext ctx;
  InstallMaxRoiPoolStubs(ctx);
  if (!spec.constant_rois) {
    ctx.input_info.names.push_back("rois");
    ctx.input_info.indices.emplace("rois", 1);
  }
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  auto node = BuildMaxRoiPoolModel(spec, during_build);
  OrtApi attr_api = Ort::GetApi();
  InstallMaxRoiPoolAttributeStubs(attr_api);
  OrtGlobalApiOverride attributes(&attr_api);
  ASSERT_NO_FATAL_FAILURE(AssertMaxRoiPoolAttributes(node, spec));
  const auto* builder = qnn::GetOpBuilder("MaxRoiPool");
  ASSERT_NE(builder, nullptr);
  const auto status = during_build ? builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, true)
                                   : builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(status.GetErrorMessage().find(diagnostic), std::string::npos) << status.GetErrorMessage();
  EXPECT_EQ(maxroipool_validation_calls, 0u);
  EXPECT_EQ(maxroipool_emission_calls, 0u);
  EXPECT_TRUE(wrapper->GetQnnJSONGraph().at("graph").at("nodes").empty());
  if (during_build) {
    // ProcessInputs registers X before the ROI batch-index check, but emits no bin/output.
    ASSERT_EQ(wrapper->GetModelTensorsMap().size(), 1u);
    EXPECT_TRUE(wrapper->IsQnnTensorWrapperExist("X"));
    EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("Y"));
  } else {
    EXPECT_TRUE(wrapper->GetModelTensorsMap().empty());
  }
}

}  // namespace

TEST(QnnUnit_MaxRoiPool_ParityTest, Basic) { RunMaxRoiPoolTranslation(kMaxRoiPoolParitySpecs[0]); }
TEST(QnnUnit_MaxRoiPool_ParityTest, SpatialScale) { RunMaxRoiPoolTranslation(kMaxRoiPoolParitySpecs[1]); }
TEST(QnnUnit_MaxRoiPool_ParityTest, NonConstantRoisRejected) {
  AssertMaxRoiPoolRejected(kMaxRoiPoolParitySpecs[2], false, "constant initializer");
}
TEST(QnnUnit_MaxRoiPool_ParityTest, AdaptiveBins) { RunMaxRoiPoolTranslation(kMaxRoiPoolParitySpecs[3]); }
TEST(QnnUnit_MaxRoiPool_ParityTest, EmptyBins) { RunMaxRoiPoolTranslation(kMaxRoiPoolParitySpecs[4]); }
TEST(QnnUnit_MaxRoiPool_ParityTest, MultiRoi) { RunMaxRoiPoolTranslation(kMaxRoiPoolParitySpecs[5]); }
TEST(QnnUnit_MaxRoiPool_ParityTest, MultiImage) { RunMaxRoiPoolTranslation(kMaxRoiPoolParitySpecs[6]); }

TEST(QnnUnit_MaxRoiPool_EnhancementTest, SingleBinUsesReshape) { RunMaxRoiPoolTranslation(kMaxRoiPoolEnhancementSpecs[0]); }
TEST(QnnUnit_MaxRoiPool_EnhancementTest, FractionalRoisRoundAwayFromZero) {
  RunMaxRoiPoolTranslation(kMaxRoiPoolEnhancementSpecs[1]);
}
TEST(QnnUnit_MaxRoiPool_EnhancementTest, RejectExcessiveBinCount) {
  AssertMaxRoiPoolRejected(kMaxRoiPoolEnhancementSpecs[2], false, "supported bin count");
}
TEST(QnnUnit_MaxRoiPool_EnhancementTest, RejectOutOfRangeBatch) {
  auto spec = kMaxRoiPoolEnhancementSpecs[3];
  for (float batch : {-1.f, 2.f}) {
    SCOPED_TRACE(batch);
    spec.rois[0] = batch;
    AssertMaxRoiPoolRejected(spec, true, "batch_index is out of range");
  }
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
