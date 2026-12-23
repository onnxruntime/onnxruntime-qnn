// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace onnxruntime::test {

enum class LSTMDataKind { Fp32,
                          Fp16,
                          QDQU8 };
enum class LSTMInputData { UniformRandom,
                           EvenlySpaced };

// Definitions only. Each model owns one seeded generator; input slot order is
// X,W,R,B,sequence_lens,initial_h,initial_c,P, including initializer draws.
struct LSTMInputSpec {
  bool present;
  bool initializer;
  std::vector<int64_t> shape;
  float min;
  float max;
  LSTMInputData data;
};

struct LSTMSpec {
  const char* name;
  LSTMDataKind kind;
  const char* direction;
  int64_t hidden_size;
  int64_t layout;
  bool monolithic;
  float tolerance;
  int opset;
  std::array<bool, 3> outputs;
  std::array<LSTMInputSpec, 8> inputs;
};

}  // namespace onnxruntime::test
