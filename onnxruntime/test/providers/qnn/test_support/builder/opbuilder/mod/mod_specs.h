// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime::test {

struct ModSpec {
  const char* name;
  bool divisor_is_initializer;
  std::vector<int64_t> dividend;
  std::vector<int64_t> divisor;
};

}  // namespace onnxruntime::test
