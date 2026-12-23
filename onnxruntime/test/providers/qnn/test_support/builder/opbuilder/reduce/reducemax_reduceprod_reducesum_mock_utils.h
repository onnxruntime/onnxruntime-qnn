// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemax_reduceprod_reducesum_utils.h"

namespace onnxruntime {
namespace test {

inline void SetupReduceAxesInitializer(const std::vector<int64_t>& axes) {
  MockInitSpec init;
  init.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  init.dims = {static_cast<int64_t>(axes.size())};
  init.raw_bytes.resize(axes.size() * sizeof(int64_t));
  if (!axes.empty()) std::memcpy(init.raw_bytes.data(), axes.data(), init.raw_bytes.size());
  g_mock_init_reg.Add("axes", std::move(init));
}

inline std::vector<FakeOpAttr> MakeReduceMockAttributes(const ReduceSpec& spec) {
  std::vector<FakeOpAttr> attrs{FakeOpAttr::MakeInt64("keepdims", spec.keepdims)};
  if (ReduceOpHasAxesInput(spec.op_type, spec.opset)) {
    attrs.push_back(FakeOpAttr::MakeInt64("noop_with_empty_axes", 0));
  } else {
    attrs.push_back(FakeOpAttr::MakeInt64s("axes", spec.axes));
  }
  return attrs;
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
