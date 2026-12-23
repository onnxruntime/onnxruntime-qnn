// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>

#include "QnnTypes.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reduceprod_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#endif

namespace onnxruntime::test {

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
inline void AssertReduceProdBuilderGraph(qnn::QnnModelWrapper& wrapper, const ReduceProdSpec& spec) {
  const auto& graph = wrapper.GetQnnJSONGraph().at("graph");
  const auto& nodes = graph.at("nodes");
  ASSERT_EQ(nodes.size(), 1u);
  const auto& node = nodes.begin().value();
  AssertQnnGraphNode(node, "ReduceProd", {"input"}, {"output"});
  const auto& tensors = graph.at("tensors");
  AssertQnnGraphTensor(tensors.at("input"), spec.input_shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at("output"), spec.output_shape, QNN_DATATYPE_FLOAT_32);
  auto axes = spec.axes;
  if (axes.empty()) {
    axes.resize(spec.input_shape.size());
    std::iota(axes.begin(), axes.end(), int64_t{0});
  } else {
    for (auto& axis : axes) {
      if (axis < 0) axis += static_cast<int64_t>(spec.input_shape.size());
    }
    std::sort(axes.begin(), axes.end());
    axes.erase(std::unique(axes.begin(), axes.end()), axes.end());
  }
  const auto& axes_params = node.at("tensor_params").at("axes");
  ASSERT_EQ(axes_params.size(), 1u);
  const auto& axes_param = axes_params.begin().value();
  EXPECT_EQ(axes_param.at("data"), nlohmann::json(axes));
  EXPECT_EQ(axes_param.at("dims"), nlohmann::json(std::vector<int64_t>{static_cast<int64_t>(axes.size())}));
  EXPECT_EQ(axes_param.at("data_type"), QNN_DATATYPE_UINT_32);
  EXPECT_EQ(node.at("scalar_params").at("keep_dims").at("1288"), spec.keepdims ? 1 : 0);
  // An axes initializer is translated into a parameter.
  EXPECT_FALSE(wrapper.IsQnnTensorWrapperExist("axes"));
  EXPECT_EQ(wrapper.GetQnnTensorWrapper("input").GetTensorType(), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(wrapper.GetQnnTensorWrapper("output").GetTensorType(), QNN_TENSOR_TYPE_APP_READ);
}

inline void AssertReduceProdRejectedGraph(const qnn::QnnModelWrapper& wrapper) {
  EXPECT_FALSE(wrapper.IsQnnTensorWrapperExist("output"));
}

inline void AssertReduceProdHtpRejectedGraph(const qnn::QnnModelWrapper& wrapper) {
  EXPECT_FALSE(wrapper.IsQnnTensorWrapperExist("input"));
  AssertReduceProdRejectedGraph(wrapper);
}
#endif

}  // namespace onnxruntime::test
