// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime::test {

struct DepthToSpaceSpec {
  const char* golden_name;
  const char* mode;
  bool crd;
  int opset;
};

inline constexpr int64_t kDepthToSpaceBlock = 2;
inline const std::vector<int64_t> kDepthToSpaceInputNchw{1, 4, 2, 3};
inline const std::vector<int64_t> kDepthToSpaceOutputNchw{1, 1, 4, 6};
inline const std::vector<int64_t> kDepthToSpaceInputNhwc{1, 2, 3, 4};
inline const std::vector<int64_t> kDepthToSpaceOutputNhwc{1, 4, 6, 1};
inline const std::vector<float> kDepthToSpaceInputValues{
    0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 9.f, 10.f, 11.f, 12.f, 13.f, 14.f,
    18.f, 19.f, 20.f, 21.f, 22.f, 23.f, 27.f, 28.f, 29.f, 30.f, 31.f, 32.f};

inline constexpr DepthToSpaceSpec kDepthToSpaceQDQU8Crd{"DepthToSpace_QDQU8Crd", "CRD", true, 11};
inline constexpr DepthToSpaceSpec kDepthToSpaceQDQU16Crd{"DepthToSpace_QDQU16Crd", "CRD", true, 11};
inline constexpr DepthToSpaceSpec kDepthToSpaceQDQU8Dcr{"DepthToSpace_QDQU8Dcr", "DCR", false, 11};
inline constexpr DepthToSpaceSpec kDepthToSpaceConvQuantizedInputCrdU8{
    "DepthToSpace_ConvQuantizedInputCrdU8", "CRD", true, 13};

}  // namespace onnxruntime::test
