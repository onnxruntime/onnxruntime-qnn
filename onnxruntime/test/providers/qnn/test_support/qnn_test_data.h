// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime {
namespace test {

struct RandomFloatInputSpec {
  float min;
  float max;
  uint32_t seed;
};

enum class QnnTestQuantType { UInt8,
                              UInt16 };

struct QnnTestQparams {
  float scale;
  uint32_t zero_point;
};

// Samples the high 24 bits of a seeded MT19937 stream. Passing sample_offset
// lets a multi-input fixture consume successive, non-overlapping draws.
std::vector<float> MakeRandomFloatInput(const std::vector<int64_t>& shape,
                                        const RandomFloatInputSpec& spec,
                                        uint64_t sample_offset = 0);

QnnTestQparams ComputeTestQparams(float min, float max, QnnTestQuantType type,
                                  bool symmetric = false);
QnnTestQparams ComputeTestQparams(const std::vector<float>& values, QnnTestQuantType type,
                                  bool symmetric = false);

}  // namespace test
}  // namespace onnxruntime
