// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include "test/providers/qnn/qnn_test_utils.h"

namespace onnxruntime {
namespace test {

using SequenceSessionCheck = std::function<void(Ort::Session&, const std::vector<const char*>&,
                                                std::vector<Ort::Value>&, const std::vector<const char*>&)>;

// Keep sequence feeds and overridable initializers intact when invoking the public session API.
inline void WithSequenceSession(const GetTestModelFn& build_model,
                                const ProviderOptions& provider_options,
                                std::optional<ExpectedEPNodeAssignment> expected_assignment,
                                const SequenceSessionCheck& check) {
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, build_model, 11);
  RegisteredEpDeviceUniquePtr ep;
  Ort::SessionOptions options;
  options.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
  options.SetLogSeverityLevel(ORT_LOGGING_LEVEL_ERROR);
  options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
  RegisterQnnEpLibrary(ep, options, kQnnExecutionProvider, provider_options);

  Ort::Session session{nullptr};
  ASSERT_NO_THROW(session = Ort::Session(*GetOrtEnv(), model->model_data.data(), model->model_data.size(), options));
  ScopedOrtSession scoped(std::move(ep), std::move(session));
  if (expected_assignment.has_value()) {
    ASSERT_NO_FATAL_FAILURE(VerifyEPNodeAssignment(scoped.session(), kQnnExecutionProvider, *expected_assignment));
  }

  std::vector<const char*> input_names;
  std::vector<Ort::Value> inputs;
  for (auto& [name, value] : model->builder.feeds_) {
    input_names.push_back(name.c_str());
    inputs.push_back(std::move(value));
  }
  std::vector<const char*> output_names;
  for (const auto& output : model->builder.graph_->output()) {
    output_names.push_back(output.name().c_str());
  }
  check(scoped.session(), input_names, inputs, output_names);
}

inline void AssertSequenceLengthValue(const Ort::Value& value, int64_t expected_length) {
  ASSERT_TRUE(value.IsTensor());
  const auto info = value.GetTensorTypeAndShapeInfo();
  ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
  EXPECT_EQ(info.GetShape(), std::vector<int64_t>{});
  ASSERT_EQ(info.GetElementCount(), 1u);
  EXPECT_EQ(value.GetTensorData<int64_t>()[0], expected_length);
}

}  // namespace test
}  // namespace onnxruntime
