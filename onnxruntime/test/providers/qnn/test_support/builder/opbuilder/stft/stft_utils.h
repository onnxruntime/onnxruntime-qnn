// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "QnnOpDef.h"
#include "QnnTypes.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/stft/stft_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime {
namespace test {

inline std::vector<float> MakeStftInputData(const StftSpec& spec) {
  std::vector<float> values(128, 1.0f);
  if (spec.signed_signal) {
    // Fixed binary fractions exercise nonzero spectral components without a
    // random generator or dependence on seed/draw order.
    constexpr float pattern[] = {0.0f, 0.0078125f, -0.015625f, 0.0234375f,
                                 0.0f, -0.0078125f, 0.015625f, -0.0234375f};
    for (size_t i = 0; i < values.size(); ++i) values[i] = pattern[i % 8];
  }
  return values;
}

// Accuracy and Integration share real-session construction. Direct Snapshot
// keeps its mock NodeUnit construction in its test file. Preserve legacy data
// and input creation order for both scalar dtypes.
template <typename Scalar>
inline void BuildStftScalarModel(ModelTestBuilder& builder, const StftSpec& spec) {
  builder.MakeInput<float>("signal", spec.MakeStftInputShape(), MakeStftInputData(spec));
  if (spec.constant_step) {
    builder.MakeInitializer<Scalar>("frame_step", {}, std::vector<Scalar>{8});
  } else {
    builder.MakeInput<Scalar>("frame_step", {}, std::vector<Scalar>{8});
  }
  if (spec.has_window) builder.MakeInitializer<float>("window", {16}, std::vector<float>(16, 1.0f));
  if (spec.has_length) {
    if (spec.constant_length) {
      builder.MakeInitializer<Scalar>("frame_length", {}, std::vector<Scalar>{16});
    } else {
      builder.MakeInput<Scalar>("frame_length", {}, std::vector<Scalar>{16});
    }
  }
  std::vector<std::string> inputs{"signal", "frame_step"};
  if (spec.has_window || spec.has_length) inputs.push_back(spec.has_window ? "window" : "");
  if (spec.has_length) inputs.push_back("frame_length");
  builder.MakeOutput("Y");
  if (spec.onesided) {
    builder.AddNode("STFT", "STFT", inputs, {"Y"}, "",
                    {builder.MakeScalarAttribute("onesided", *spec.onesided)});
  } else {
    builder.AddNode("STFT", "STFT", inputs, {"Y"}, "");
  }
}

inline void BuildStftModel(ModelTestBuilder& builder, const StftSpec& spec) {
  if (spec.scalar_int64) {
    BuildStftScalarModel<int64_t>(builder, spec);
  } else {
    BuildStftScalarModel<int32_t>(builder, spec);
  }
}

inline void AssertStftScalar(const nlohmann::json& node, const char* name, uint32_t dtype, int64_t value) {
  const auto& parameter = node.at("scalar_params").at(name);
  ASSERT_EQ(parameter.size(), 1u);
  EXPECT_EQ(parameter.at(std::to_string(dtype)), value);
}

// Legacy leaves htp_bf16_enable at its false default. Check the FP32 STFT
// graph, including Rank2 expansion, in both Snapshot and Accuracy fallback.
inline void AssertStftGraph(const nlohmann::json& json, const StftSpec& spec) {
  SCOPED_TRACE(json.dump(2));
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  ASSERT_EQ(nodes.size(), 1u + static_cast<size_t>(spec.rank2));
  const nlohmann::json* stft = nullptr;
  const nlohmann::json* expand = nullptr;
  for (const auto& node : nodes) {
    EXPECT_EQ(node.at("package"), QNN_OP_PACKAGE_NAME_QTI_AISW);
    if (node.at("type") == QNN_OP_STFT) {
      ASSERT_EQ(stft, nullptr);
      stft = &node;
    } else if (node.at("type") == QNN_OP_EXPAND_DIMS) {
      ASSERT_EQ(expand, nullptr);
      expand = &node;
    } else {
      FAIL() << "Unexpected STFT graph node: " << node.at("type");
    }
  }
  ASSERT_NE(stft, nullptr);
  AssertQnnGraphTensor(tensors.at("signal"), spec.MakeStftInputShape(), QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at("Y"), spec.MakeStftOutputShape(), QNN_DATATYPE_FLOAT_32);
  EXPECT_EQ(tensors.at("signal").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at("Y").at("type"), QNN_TENSOR_TYPE_APP_READ);

  const std::string stft_signal = spec.rank2 ? "signal_expanded" : "signal";
  std::vector<std::string> stft_inputs{stft_signal};
  if (spec.has_window) stft_inputs.push_back("window");
  AssertQnnGraphNode(*stft, QNN_OP_STFT, stft_inputs, {"Y"});
  if (spec.has_window) {
    AssertQnnGraphTensor(tensors.at("window"), {16}, QNN_DATATYPE_FLOAT_32);
    EXPECT_EQ(tensors.at("window").at("type"), QNN_TENSOR_TYPE_STATIC);
  }
  if (spec.rank2) {
    ASSERT_NE(expand, nullptr);
    AssertQnnGraphNode(*expand, QNN_OP_EXPAND_DIMS, {"signal"}, {stft_signal});
    AssertQnnGraphTensor(tensors.at(stft_signal), {1, 128, 1}, QNN_DATATYPE_FLOAT_32);
    AssertStftScalar(*expand, QNN_OP_EXPAND_DIMS_PARAM_AXIS, QNN_DATATYPE_UINT_32, 2);
  } else {
    EXPECT_EQ(expand, nullptr);
  }
  AssertStftScalar(*stft, QNN_OP_STFT_PARAM_FRAME_STEP, QNN_DATATYPE_UINT_32, 8);
  if (spec.has_length) {
    AssertStftScalar(*stft, QNN_OP_STFT_PARAM_FRAME_LENGTH, QNN_DATATYPE_UINT_32, 16);
  } else {
    EXPECT_EQ(stft->at("scalar_params").count(QNN_OP_STFT_PARAM_FRAME_LENGTH), 0u);
  }
  AssertStftScalar(*stft, QNN_OP_STFT_PARAM_ONESIDED, QNN_DATATYPE_BOOL_8, spec.onesided.value_or(1));
  EXPECT_EQ(stft->at("scalar_params").size(), spec.has_length ? 3u : 2u);
  EXPECT_TRUE(stft->at("tensor_params").empty());
}

}  // namespace test
}  // namespace onnxruntime
