// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime::test {

struct ConcatInputSpec {
  std::vector<int64_t> shape;
  float min;
  float max;
  bool empty = false;
  bool initializer = false;
};

struct ConcatSpec {
  const char* golden_name;
  std::vector<ConcatInputSpec> inputs;
  std::vector<int64_t> output_shape;
  int64_t axis;
  uint32_t canonical_axis;
  bool qdq = false;
  int opset = 13;
};

inline const ConcatSpec kConcatEmptyDynamicFp32{
    "Concat_EmptyDynamicFp32", {{{1, 3, 4, 4}, -10.f, 10.f}, {{1, 0, 4, 4}, 0.f, 0.f, true}}, {1, 3, 4, 4}, 1, 1};
inline const ConcatSpec kConcatEmptyInitializerFp32{
    "Concat_EmptyInitializerFp32", {{{1, 3, 4, 4}, -10.f, 10.f}, {{1, 0, 4, 4}, 0.f, 0.f, true, true}}, {1, 3, 4, 4}, 1, 1};
inline const ConcatSpec kConcatQDQU8ThreeInputsLastAxis{
    "Concat_QDQU8ThreeInputsLastAxis", {{{1, 2, 2, 2}, -10.f, 10.f}, {{1, 2, 2, 3}, -1.f, 1.f}, {{1, 2, 2, 1}, -2.f, 2.f}}, {1, 2, 2, 6}, -1, 3, true};
inline const ConcatSpec kConcatQDQU8TwoInputsSecondAxis{
    "Concat_QDQU8TwoInputsSecondAxis", {{{1, 2, 2, 2}, -10.f, 10.f}, {{1, 3, 2, 2}, -2.f, 2.f}}, {1, 5, 2, 2}, 1, 1, true};

}  // namespace onnxruntime::test
