// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime::test {

struct SpaceToDepthSpec {
  const char* golden_name;
  std::vector<int64_t> input_nchw;
  std::vector<int64_t> input_nhwc;
  std::vector<int64_t> output_nhwc;
  int64_t block_size;
  int opset;
};

inline const std::vector<float> kSpaceToDepthInputValues{
    0.f, .1f, .2f, .3f, 1.f, 1.1f, 1.2f, 1.3f, 2.f, 2.1f, 2.2f, 2.3f, 3.f, 3.1f, 3.2f, 3.3f};

inline const SpaceToDepthSpec kSpaceToDepthQDQU8Block2{
    "SpaceToDepth_QDQU8Block2", {1, 2, 2, 4}, {1, 2, 4, 2}, {1, 1, 2, 8}, 2, 11};
inline const SpaceToDepthSpec kSpaceToDepthQDQU16Block2{
    "SpaceToDepth_QDQU16Block2", {1, 2, 2, 4}, {1, 2, 4, 2}, {1, 1, 2, 8}, 2, 11};
inline const SpaceToDepthSpec kSpaceToDepthFp32Block2{
    "", {1, 2, 2, 4}, {1, 2, 4, 2}, {1, 1, 2, 8}, 2, 7};
inline const SpaceToDepthSpec kSpaceToDepthFp32Block3{
    "", {2, 3, 3, 6}, {2, 3, 6, 3}, {2, 1, 2, 27}, 3, 7};

}  // namespace onnxruntime::test
