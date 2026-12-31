// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace onnxruntime::test {

enum class StatefulLstmDataKind { Fp16,
                                  Fp32,
                                  QDQU8,
                                  QDQU16 };

struct StatefulLstmSpec {
  const char* name;
  StatefulLstmDataKind kind;
  int opset;
  const char* node_name;
  std::array<std::vector<int64_t>, 8> input_shapes;
  std::array<std::vector<int64_t>, 3> output_shapes;
  std::array<bool, 3> active_outputs;
  size_t input_count;
  const char* direction;
  bool literal_inputs;
  bool six_activations;
  int64_t input_forget;
  float clip;
  bool has_reset;
};

inline const std::array<std::string, 8> kStatefulLstmInputNames{
    "X", "W", "R", "B", "", "initial_h", "initial_c", ""};
inline const std::array<std::string, 3> kStatefulLstmOutputNames{"Y", "Y_h", "Y_c"};
inline const std::vector<std::string> kStatefulLstmActivations{
    "sigmoid", "tanh", "tanh", "sigmoid", "tanh", "tanh"};

// Effective legacy setup, in the original file order. Fp16 case labels are retained
// even where the original helper builds FLOAT. All model data inputs are feeds.
inline const std::array<StatefulLstmSpec, 15> kStatefulLstmSpecs{{
    {"StatefulLSTM_Fp16_sanity_forward", StatefulLstmDataKind::Fp16, 13, "slstm", {{{6, 3, 5}, {1, 16, 5}, {1, 16, 4}, {1, 32}, {}, {1, 3, 4}, {1, 3, 4}, {}}}, {{{6, 1, 3, 4}, {1, 3, 4}, {1, 3, 4}}}, {true, true, true}, 8, "forward", false, false, 0, 0.0f, false},
    {"StatefulLSTM_Fp16_sanity_bidirectional", StatefulLstmDataKind::Fp16, 13, "slstm", {{{6, 3, 5}, {2, 16, 5}, {2, 16, 4}, {2, 32}, {}, {2, 3, 4}, {2, 3, 4}, {}}}, {{{6, 2, 3, 4}, {2, 3, 4}, {2, 3, 4}}}, {true, true, true}, 8, "bidirectional", false, false, 0, 0.0f, false},
    {"StatefulLSTM_Fp16_sanity_forward_wo_B", StatefulLstmDataKind::Fp16, 13, "slstm", {{{6, 3, 5}, {1, 16, 5}, {1, 16, 4}, {}, {}, {1, 3, 4}, {1, 3, 4}, {}}}, {{{6, 1, 3, 4}, {1, 3, 4}, {1, 3, 4}}}, {true, true, true}, 8, "forward", false, false, 0, 0.0f, false},
    {"StatefulLSTM_Fp16_forward_Y_only", StatefulLstmDataKind::Fp16, 13, "slstm", {{{6, 3, 5}, {1, 16, 5}, {1, 16, 4}, {}, {}, {}, {}, {}}}, {{{6, 1, 3, 4}, {1, 3, 4}, {1, 3, 4}}}, {true, false, false}, 8, "forward", false, false, 0, 0.0f, false},
    {"StatefulLSTM_Fp16_bidirectional_Y_h_only", StatefulLstmDataKind::Fp16, 13, "slstm", {{{6, 3, 5}, {2, 16, 5}, {2, 16, 4}, {}, {}, {}, {}, {}}}, {{{6, 2, 3, 4}, {2, 3, 4}, {2, 3, 4}}}, {false, true, false}, 8, "bidirectional", false, false, 0, 0.0f, false},
    {"StatefulLSTM_QDQ_u8_sanity_forward", StatefulLstmDataKind::QDQU8, 21, "slstm", {{{6, 3, 5}, {1, 16, 5}, {1, 16, 4}, {1, 32}, {}, {1, 3, 4}, {1, 3, 4}, {}}}, {{{6, 1, 3, 4}, {1, 3, 4}, {1, 3, 4}}}, {true, true, true}, 8, "forward", false, false, 0, 0.0f, false},
    {"StatefulLSTM_QDQ_u16_sanity_forward", StatefulLstmDataKind::QDQU16, 21, "slstm", {{{6, 3, 5}, {1, 16, 5}, {1, 16, 4}, {1, 32}, {}, {1, 3, 4}, {1, 3, 4}, {}}}, {{{6, 1, 3, 4}, {1, 3, 4}, {1, 3, 4}}}, {true, true, true}, 8, "forward", false, false, 0, 0.0f, false},
    {"StatefulLSTM_QDQ_u8_bidirectional", StatefulLstmDataKind::QDQU8, 21, "slstm", {{{6, 3, 5}, {2, 16, 5}, {2, 16, 4}, {2, 32}, {}, {2, 3, 4}, {2, 3, 4}, {}}}, {{{6, 2, 3, 4}, {2, 3, 4}, {2, 3, 4}}}, {true, true, true}, 8, "bidirectional", false, false, 0, 0.0f, false},
    {"StatefulLSTM_QDQ_u16_bidirectional", StatefulLstmDataKind::QDQU16, 21, "slstm", {{{6, 3, 5}, {2, 16, 5}, {2, 16, 4}, {2, 32}, {}, {2, 3, 4}, {2, 3, 4}, {}}}, {{{6, 2, 3, 4}, {2, 3, 4}, {2, 3, 4}}}, {true, true, true}, 8, "bidirectional", false, false, 0, 0.0f, false},
    {"StatefulLSTM_Fp16_bidir_6activations_accepted", StatefulLstmDataKind::Fp32, 13, "slstm_act", {{{6, 3, 5}, {2, 16, 5}, {2, 16, 4}, {}, {}, {}, {}, {}}}, {{{6, 2, 3, 4}, {2, 3, 4}, {2, 3, 4}}}, {true, true, true}, 3, "bidirectional", false, true, 0, 0.0f, false},
    {"StatefulLSTM_Fp16_input_forget_Unsupported", StatefulLstmDataKind::Fp32, 13, "slstm", {{{5, 1, 3}, {1, 16, 3}, {1, 16, 4}, {}, {}, {}, {}, {}}}, {{{5, 1, 1, 4}, {1, 1, 4}, {1, 1, 4}}}, {true, false, false}, 3, "forward", false, false, 1, 0.0f, false},
    {"StatefulLSTM_Fp16_with_reset", StatefulLstmDataKind::Fp32, 13, "slstm_with_reset", {{{5, 1, 3}, {1, 16, 3}, {1, 16, 4}, {}, {}, {}, {}, {}}}, {{{5, 1, 1, 4}, {1, 1, 4}, {1, 1, 4}}}, {true, true, true}, 9, "forward", true, false, 0, 0.0f, true},
    {"StatefulLSTM_Fp16_reset_restores_initial_state", StatefulLstmDataKind::Fp32, 13, "slstm_with_reset", {{{5, 1, 3}, {1, 16, 3}, {1, 16, 4}, {}, {}, {}, {}, {}}}, {{{5, 1, 1, 4}, {1, 1, 4}, {1, 1, 4}}}, {true, true, true}, 9, "forward", true, false, 0, 0.0f, true},
    {"StatefulLSTM_Fp16_matches_standard_lstm_across_inferences", StatefulLstmDataKind::Fp32, 13, "slstm_with_reset", {{{5, 1, 3}, {1, 16, 3}, {1, 16, 4}, {}, {}, {}, {}, {}}}, {{{5, 1, 1, 4}, {1, 1, 4}, {1, 1, 4}}}, {true, true, true}, 9, "forward", true, false, 0, 0.0f, true},
    {"StatefulLSTM_Fp16_omitted_reset_retains_state", StatefulLstmDataKind::Fp32, 13, "slstm_with_reset", {{{5, 1, 3}, {1, 16, 3}, {1, 16, 4}, {}, {}, {}, {}, {}}}, {{{5, 1, 1, 4}, {1, 1, 4}, {1, 1, 4}}}, {true, true, true}, 8, "forward", true, false, 0, 0.0f, false},
}};

}  // namespace onnxruntime::test
