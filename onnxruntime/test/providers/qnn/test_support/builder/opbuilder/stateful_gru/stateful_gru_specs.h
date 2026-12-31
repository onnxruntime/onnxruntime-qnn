// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once
#include <array>
#include <cstdint>

namespace onnxruntime::test {
enum class StatefulGruDataKind { Fp32,
                                 QDQU8,
                                 QDQU16 };
struct StatefulGruSpec {
  const char* name;
  uint32_t sequence, batch, input, hidden;
  const char* direction;
  StatefulGruDataKind kind;
  bool bias, initial_h, y, yh, reset;
  int64_t linear_before_reset;
  bool literal;
};
inline const std::array<StatefulGruSpec, 16> kStatefulGruParitySpecs{{
    {"StatefulGRU_Fp32_sanity_forward", 6, 3, 5, 4, "forward", StatefulGruDataKind::Fp32, true, true, true, true, false, 0, false},
    {"StatefulGRU_Fp32_sanity_forward_wo_B", 6, 3, 5, 4, "forward", StatefulGruDataKind::Fp32, false, true, true, true, false, 0, false},
    {"StatefulGRU_Fp32_forward_Y_only", 6, 3, 5, 4, "forward", StatefulGruDataKind::Fp32, false, false, true, false, false, 0, false},
    {"StatefulGRU_QDQ_u8_fallback_forward_lbr0", 6, 3, 5, 4, "forward", StatefulGruDataKind::QDQU8, true, true, true, true, false, 0, false},
    {"StatefulGRU_QDQ_u8_fallback_forward_lbr0_with_reset", 6, 3, 5, 4, "forward", StatefulGruDataKind::QDQU8, true, true, true, true, true, 0, false},
    {"StatefulGRU_QDQ_u8_native_forward_lbr1", 6, 3, 5, 4, "forward", StatefulGruDataKind::QDQU8, true, true, true, true, false, 1, false},
    {"StatefulGRU_QDQ_u16_sanity_forward", 6, 3, 5, 4, "forward", StatefulGruDataKind::QDQU16, true, true, true, true, false, 0, false},
    {"StatefulGRU_QDQ_u8_missing_Y_h_fallback", 6, 3, 5, 4, "forward", StatefulGruDataKind::QDQU8, false, false, true, false, false, 1, false},
    {"StatefulGRU_Fp32_bidirectional", 6, 3, 5, 4, "bidirectional", StatefulGruDataKind::Fp32, true, true, true, true, false, 0, false},
    {"StatefulGRU_Fp32_bidirectional_Y_h_only", 6, 3, 5, 4, "bidirectional", StatefulGruDataKind::Fp32, false, false, false, true, false, 0, false},
    {"StatefulGRU_extra_input_Unsupported", 4, 1, 3, 2, "forward", StatefulGruDataKind::Fp32, false, false, true, true, false, 0, false},
    {"StatefulGRU_extra_output_Unsupported", 4, 1, 3, 2, "forward", StatefulGruDataKind::Fp32, false, false, true, true, false, 0, false},
    {"StatefulGRU_Fp32_with_reset", 5, 1, 3, 4, "forward", StatefulGruDataKind::Fp32, false, false, true, true, true, 0, true},
    {"StatefulGRU_Fp32_reset_restores_initial_state", 5, 1, 3, 4, "forward", StatefulGruDataKind::Fp32, false, false, true, true, true, 0, true},
    {"StatefulGRU_Fp32_matches_standard_gru_across_inferences", 5, 1, 3, 4, "forward", StatefulGruDataKind::Fp32, false, false, true, true, true, 0, true},
    {"StatefulGRU_Fp32_omitted_reset_retains_state", 5, 1, 3, 4, "forward", StatefulGruDataKind::Fp32, false, false, true, true, false, 0, true},
}};
}  // namespace onnxruntime::test
