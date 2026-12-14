// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>

namespace onnxruntime {
namespace test {

// Shared data schema for variadic Sum/Max/Min translation scenarios.
struct SimpleFoldSpec {
  const char* name;
  const char* op;
  size_t input_count;
  bool broadcast;
  bool int64;
};

}  // namespace test
}  // namespace onnxruntime
