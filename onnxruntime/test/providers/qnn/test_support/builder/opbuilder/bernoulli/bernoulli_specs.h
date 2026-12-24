// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

namespace onnxruntime::test {

struct BernoulliSpec {
  const char* name;
  const char* graph_name;
  std::vector<int64_t> shape;
  std::vector<float> probabilities;
  std::optional<int64_t> dtype;
  int opset = 15;
};

inline const BernoulliSpec kBernoulliFloat32Spec{
    "Bernoulli_Float32_HTP", "bernoulli_float32_htp", {2, 4}, {0.1f, 0.5f, 0.9f, 0.3f, 0.2f, 0.6f, 0.8f, 0.4f}, std::nullopt};

inline const BernoulliSpec kBernoulliInt32OutputSpec{
    "Bernoulli_Int32Output_HTP", "bernoulli_int32_output_htp", {3, 4}, {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.1f, 0.3f, 0.5f, 0.9f}, int64_t{6}};

}  // namespace onnxruntime::test
