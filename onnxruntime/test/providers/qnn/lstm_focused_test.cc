// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && (QNN_EP_INTERNAL_SYMBOL_ACCESS || QNN_EP_ENABLE_ACCURACY_TESTS)

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
#include <memory>
#include <utility>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_htp_graph_configs.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#endif

#if QNN_EP_ENABLE_ACCURACY_TESTS
#include <chrono>
#include <filesystem>
#include <fstream>
#include <unordered_map>
#endif

#include "test/providers/qnn/test_support/builder/opbuilder/lstm/lstm_utils.h"

namespace onnxruntime::test {
namespace {

// Keep all scenarios from lstm_test.cc in this file. The graph and Accuracy
// suites share IDs and model data, while retaining their own compile gates.
const std::vector<LSTMSpec> kLSTMSpecs{
    {"LSTM_QDQ_sanity_forward", LSTMDataKind::QDQU8, "forward", 4, 0, false, 0.004f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {1, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {1, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {1, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}}}},
    {"LSTM_QDQ_sanity_reverse", LSTMDataKind::QDQU8, "reverse", 4, 0, false, 0.004f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {1, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {1, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {1, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}}}},
    {"LSTM_QDQ_sanity_bidirectional", LSTMDataKind::QDQU8, "bidirectional", 4, 0, false, 0.004f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}}}},
    {"LSTM_QDQ_sanity_bidirectional_wo_B", LSTMDataKind::QDQU8, "bidirectional", 4, 0, false, 0.004f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}}}},
    {"LSTM_QDQ_sanity_bidirectional_wo_H", LSTMDataKind::QDQU8, "bidirectional", 4, 0, false, 0.004f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}}}},
    {"LSTM_QDQ_sanity_bidirectional_wo_C", LSTMDataKind::QDQU8, "bidirectional", 4, 0, false, 0.004f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {false, false, {}, 0.f, 0.f, {}}}}},
    {"LSTM_QDQ_sanity_bidirectional_all_initializer", LSTMDataKind::QDQU8, "bidirectional", 4, 0, false, 0.008f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -0.5f, 0.5f, {}}, {true, true, {2, 16, 5}, -0.5f, 0.5f, {}}, {true, true, {2, 16, 4}, -0.5f, 0.5f, {}}, {true, true, {2, 32}, -0.5f, 0.5f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, true, {2, 3, 4}, -0.5f, 0.5f, {}}, {true, true, {2, 3, 4}, -0.5f, 0.5f, {}}, {false, false, {}, 0.f, 0.f, {}}}}},
    {"LSTM_QDQ_sanity_bidirectional_Y_only", LSTMDataKind::QDQU8, "bidirectional", 4, 0, false, 0.004f, 22, {true, false, false}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}}}},
    {"LSTM_QDQ_sanity_bidirectional_Y_h_only", LSTMDataKind::QDQU8, "bidirectional", 4, 0, false, 0.004f, 22, {false, true, false}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}}}},
    {"LSTM_QDQ_sanity_bidirectional_Y_c_only", LSTMDataKind::QDQU8, "bidirectional", 4, 0, false, 0.004f, 22, {false, false, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}}}},
    {"LSTM_Fp16_sanity_forward", LSTMDataKind::Fp16, "forward", 4, 0, false, 0.51f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {1, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {1, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {1, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}}}},
    {"LSTM_Fp16_sanity_reverse", LSTMDataKind::Fp16, "reverse", 4, 0, false, 0.27f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {1, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {1, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {1, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}}}},
    {"LSTM_Fp16_sanity_bidirectional", LSTMDataKind::Fp16, "bidirectional", 4, 0, false, 0.5f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}}}},
    {"LSTM_Fp16_sanity_bidirectional_wo_B", LSTMDataKind::Fp16, "bidirectional", 4, 0, false, 0.15f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}}}},
    {"LSTM_Fp16_sanity_bidirectional_wo_H", LSTMDataKind::Fp16, "bidirectional", 4, 0, false, 0.035f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}}}},
    {"LSTM_Fp16_sanity_bidirectional_wo_C", LSTMDataKind::Fp16, "bidirectional", 4, 0, false, 0.17f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {false, false, {}, 0.f, 0.f, {}}}}},
    {"LSTM_Fp16_sanity_bidirectional_all_initializer", LSTMDataKind::Fp16, "bidirectional", 4, 0, false, 0.5f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, true, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, true, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, true, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, true, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, true, {2, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}}}},
    {"LSTM_Fp16_sanity_bidirectional_Y_only", LSTMDataKind::Fp16, "bidirectional", 4, 0, false, 0.5f, 22, {true, false, false}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}}}},
    {"LSTM_Fp16_sanity_bidirectional_Y_h_only", LSTMDataKind::Fp16, "bidirectional", 4, 0, false, 0.1f, 22, {false, true, false}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}}}},
    {"LSTM_Fp16_sanity_bidirectional_Y_c_only", LSTMDataKind::Fp16, "bidirectional", 4, 0, false, 0.1f, 22, {false, false, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}}}},
    {"LSTM_QDQ_sanity_forward_monolithic_lstm", LSTMDataKind::QDQU8, "forward", 4, 0, true, 0.004f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {1, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {1, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {1, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 12}, -1.0f, 1.0f, LSTMInputData::EvenlySpaced}}}},
    {"LSTM_QDQ_sanity_reverse_monolithic_lstm", LSTMDataKind::QDQU8, "reverse", 4, 0, true, 0.004f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {1, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {1, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {1, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 12}, -1.0f, 1.0f, LSTMInputData::EvenlySpaced}}}},
    {"LSTM_QDQ_sanity_bidirectional_monolithic_lstm", LSTMDataKind::QDQU8, "bidirectional", 4, 0, true, 0.004f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 12}, -1.0f, 1.0f, LSTMInputData::EvenlySpaced}}}},
    {"LSTM_QDQ_sanity_bidirectional_wo_B_monolithic_lstm", LSTMDataKind::QDQU8, "bidirectional", 4, 0, true, 0.004f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 12}, -1.0f, 1.0f, LSTMInputData::EvenlySpaced}}}},
    {"LSTM_QDQ_sanity_bidirectional_wo_H_monolithic_lstm", LSTMDataKind::QDQU8, "bidirectional", 4, 0, true, 0.004f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 12}, -1.0f, 1.0f, LSTMInputData::EvenlySpaced}}}},
    {"LSTM_QDQ_sanity_bidirectional_wo_C_monolithic_lstm", LSTMDataKind::QDQU8, "bidirectional", 4, 0, true, 0.004f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 12}, -1.0f, 1.0f, LSTMInputData::EvenlySpaced}}}},
    {"LSTM_QDQ_sanity_bidirectional_wo_P_monolithic_lstm", LSTMDataKind::QDQU8, "bidirectional", 4, 0, true, 0.004f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}}}},
    {"LSTM_QDQ_sanity_bidirectional_all_initializer_monolithic_lstm", LSTMDataKind::QDQU8, "bidirectional", 4, 0, true, 0.008f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -0.5f, 0.5f, {}}, {true, true, {2, 16, 5}, -0.5f, 0.5f, {}}, {true, true, {2, 16, 4}, -0.5f, 0.5f, {}}, {true, true, {2, 32}, -0.5f, 0.5f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, true, {2, 3, 4}, -0.5f, 0.5f, {}}, {true, true, {2, 3, 4}, -0.5f, 0.5f, {}}, {true, false, {2, 12}, -1.0f, 1.0f, LSTMInputData::EvenlySpaced}}}},
    {"LSTM_QDQ_sanity_bidirectional_Y_only_monolithic_lstm", LSTMDataKind::QDQU8, "bidirectional", 4, 0, true, 0.004f, 22, {true, false, false}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 12}, -1.0f, 1.0f, LSTMInputData::EvenlySpaced}}}},
    {"LSTM_QDQ_sanity_bidirectional_Y_h_only_monolithic_lstm", LSTMDataKind::QDQU8, "bidirectional", 4, 0, true, 0.004f, 22, {false, true, false}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 12}, -1.0f, 1.0f, LSTMInputData::EvenlySpaced}}}},
    {"LSTM_QDQ_sanity_bidirectional_Y_c_only_monolithic_lstm", LSTMDataKind::QDQU8, "bidirectional", 4, 0, true, 0.004f, 22, {false, false, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 12}, -1.0f, 1.0f, LSTMInputData::EvenlySpaced}}}},
    {"LSTM_Fp16_sanity_forward_monolithic_lstm", LSTMDataKind::Fp16, "forward", 4, 0, true, 0.51f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {1, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {1, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {1, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 12}, -1.0f, 1.0f, LSTMInputData::EvenlySpaced}}}},
    {"LSTM_Fp16_sanity_reverse_monolithic_lstm", LSTMDataKind::Fp16, "reverse", 4, 0, true, 0.013f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {1, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {1, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {1, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 12}, -1.0f, 1.0f, LSTMInputData::EvenlySpaced}}}},
    {"LSTM_Fp16_sanity_bidirectional_monolithic_lstm", LSTMDataKind::Fp16, "bidirectional", 4, 0, true, 0.05f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 12}, -1.0f, 1.0f, LSTMInputData::EvenlySpaced}}}},
    {"LSTM_Fp16_sanity_bidirectional_wo_B_monolithic_lstm", LSTMDataKind::Fp16, "bidirectional", 4, 0, true, 0.7f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 12}, -1.0f, 1.0f, LSTMInputData::EvenlySpaced}}}},
    {"LSTM_Fp16_sanity_bidirectional_wo_H_monolithic_lstm", LSTMDataKind::Fp16, "bidirectional", 4, 0, true, 0.12f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 12}, -1.0f, 1.0f, LSTMInputData::EvenlySpaced}}}},
    {"LSTM_Fp16_sanity_bidirectional_wo_C_monolithic_lstm", LSTMDataKind::Fp16, "bidirectional", 4, 0, true, 0.03f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 12}, -1.0f, 1.0f, LSTMInputData::EvenlySpaced}}}},
    {"LSTM_Fp16_sanity_bidirectional_wo_P_monolithic_lstm", LSTMDataKind::Fp16, "bidirectional", 4, 0, true, 0.55f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}}}},
    {"LSTM_Fp16_sanity_bidirectional_all_initializer_monolithic_lstm", LSTMDataKind::Fp16, "bidirectional", 4, 0, true, 0.05f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, true, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, true, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, true, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, true, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, true, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 12}, -1.0f, 1.0f, LSTMInputData::EvenlySpaced}}}},
    {"LSTM_Fp16_sanity_bidirectional_Y_only_monolithic_lstm", LSTMDataKind::Fp16, "bidirectional", 4, 0, true, 0.06f, 22, {true, false, false}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 12}, -1.0f, 1.0f, LSTMInputData::EvenlySpaced}}}},
    {"LSTM_Fp16_sanity_bidirectional_Y_h_only_monolithic_lstm", LSTMDataKind::Fp16, "bidirectional", 4, 0, true, 0.04f, 22, {false, true, false}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 12}, -1.0f, 1.0f, LSTMInputData::EvenlySpaced}}}},
    {"LSTM_Fp16_sanity_bidirectional_Y_c_only_monolithic_lstm", LSTMDataKind::Fp16, "bidirectional", 4, 0, true, 0.04f, 22, {false, false, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 12}, -1.0f, 1.0f, LSTMInputData::EvenlySpaced}}}},
    {"LSTM_FP32_sanity_forward", LSTMDataKind::Fp32, "forward", 4, 0, false, 0.004f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {1, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {1, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {1, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 12}, -1.0f, 1.0f, {}}}}},
    {"LSTM_FP32_sanity_reverse", LSTMDataKind::Fp32, "reverse", 4, 0, false, 0.004f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {1, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {1, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {1, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 12}, -1.0f, 1.0f, {}}}}},
    {"LSTM_FP32_sanity_bidirectional", LSTMDataKind::Fp32, "bidirectional", 4, 0, false, 0.004f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 12}, -1.0f, 1.0f, {}}}}},
    {"LSTM_FP32_sanity_bidirectional_wo_B", LSTMDataKind::Fp32, "bidirectional", 4, 0, false, 0.004f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 12}, -1.0f, 1.0f, {}}}}},
    {"LSTM_FP32_sanity_bidirectional_wo_H", LSTMDataKind::Fp32, "bidirectional", 4, 0, false, 0.004f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 12}, -1.0f, 1.0f, {}}}}},
    {"LSTM_FP32_sanity_bidirectional_wo_C", LSTMDataKind::Fp32, "bidirectional", 4, 0, false, 0.004f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 12}, -1.0f, 1.0f, {}}}}},
    {"LSTM_FP32_sanity_bidirectional_wo_HC", LSTMDataKind::Fp32, "bidirectional", 4, 0, false, 0.004f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {false, false, {}, 0.f, 0.f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 12}, -1.0f, 1.0f, {}}}}},
    {"LSTM_FP32_sanity_bidirectional_wo_P", LSTMDataKind::Fp32, "forward", 4, 0, false, 0.004f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {1, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {1, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {1, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 3, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}}}},
    {"LSTM_FP32_sanity_bidirectional_all_initializer", LSTMDataKind::Fp32, "bidirectional", 4, 0, false, 0.004f, 22, {true, true, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, true, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, true, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, true, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, true, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, true, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, true, {2, 12}, -1.0f, 1.0f, {}}}}},
    {"LSTM_FP32_sanity_bidirectional_Y_only", LSTMDataKind::Fp32, "bidirectional", 4, 0, false, 0.004f, 22, {true, false, false}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 12}, -1.0f, 1.0f, {}}}}},
    {"LSTM_FP32_sanity_bidirectional_Y_h_only", LSTMDataKind::Fp32, "bidirectional", 4, 0, false, 0.004f, 22, {false, true, false}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 12}, -1.0f, 1.0f, {}}}}},
    {"LSTM_FP32_sanity_bidirectional_Y_c_only", LSTMDataKind::Fp32, "bidirectional", 4, 0, false, 0.004f, 22, {false, false, true}, {{{true, false, {6, 3, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {2, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 3, 4}, -1.0f, 1.0f, {}}, {true, false, {2, 12}, -1.0f, 1.0f, {}}}}},
    {"LSTM_FP32_layout1_forward", LSTMDataKind::Fp32, "forward", 4, 1, false, 0.004f, 22, {true, true, true}, {{{true, false, {6, 6, 5}, -1.0f, 1.0f, {}}, {true, false, {1, 16, 5}, -1.0f, 1.0f, {}}, {true, false, {1, 16, 4}, -1.0f, 1.0f, {}}, {true, false, {1, 32}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}, {true, false, {6, 1, 4}, -1.0f, 1.0f, {}}, {true, false, {6, 1, 4}, -1.0f, 1.0f, {}}, {false, false, {}, 0.f, 0.f, {}}}}},
};

const LSTMSpec& GetLSTMSpec(const std::string& name) {
  const auto spec = std::find_if(kLSTMSpecs.begin(), kLSTMSpecs.end(),
                                 [&](const auto& value) { return name == value.name; });
  if (spec == kLSTMSpecs.end()) {
    throw std::invalid_argument("Unknown LSTM case: " + name);
  }
  return *spec;
}

}  // namespace

#if QNN_EP_INTERNAL_SYMBOL_ACCESS

// Component
namespace {

class QnnUnit_LSTM_OpBuilderTest : public ::testing::Test {};

// Only graph emission is stubbed. Production input adaptation and synthesized
// buffers remain real; these tests make no QNN CPU device/runtime claim.
void RunLSTMComponent(const LSTMSpec& spec) {
  ModelTestBuilder model;
  BuildLSTMFp32Model(spec)(model);
  qnn::utils::UniqueNameGenerator().Reset();
  OpBuilderTestContext ctx;
  ctx.qnn_interface.graphCreate = [](Qnn_ContextHandle_t context, const char*,
                                     const QnnGraph_Config_t**, Qnn_GraphHandle_t* graph) -> Qnn_ErrorHandle_t {
    *graph = context;
    return QNN_SUCCESS;
  };
  ctx.qnn_interface.tensorCreateGraphTensor = [](Qnn_GraphHandle_t, Qnn_Tensor_t*) -> Qnn_ErrorHandle_t {
    return QNN_SUCCESS;
  };
  ctx.qnn_interface.graphAddNode = [](Qnn_GraphHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t {
    return QNN_SUCCESS;
  };
  auto node = MakeLSTMNode(model, spec, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  SetupMockInitRegistryStubs(ctx);
  ctx.input_info.names = MakeLSTMInputNames(spec);
  for (size_t i = 0; i < ctx.input_info.names.size(); ++i) {
    ctx.input_info.indices[ctx.input_info.names[i]] = i;
  }
  ctx.output_info.names = MakeLSTMOutputNames(spec);
  for (size_t i = 0; i < ctx.output_info.names.size(); ++i) {
    ctx.output_info.indices[ctx.output_info.names[i]] = i;
  }
  qnn::ModelSettings settings{};
  settings.enable_htp_monolithic_lstm = spec.monolithic;
  auto wrapper = ctx.CreateWrapper(settings);
  ASSERT_NE(wrapper, nullptr);
  ctx.graph_emitter = ctx.backend_manager.Get()->CreateGraphEmitter();
  ASSERT_TRUE(wrapper->CreateQnnGraph(*ctx.graph_emitter,
                                      reinterpret_cast<Qnn_ContextHandle_t>(&ctx.fake_graph_sentinel_), "lstm_component"));
  const auto* builder = qnn::GetOpBuilder("LSTM");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  const auto& tensors = wrapper->GetModelTensorsMap();
  for (size_t i = 0; i < spec.inputs.size(); ++i) {
    if (!spec.inputs[i].present) continue;
    const auto found = tensors.find(kLSTMInputNames[i]);
    ASSERT_NE(found, tensors.end()) << kLSTMInputNames[i];
    EXPECT_EQ(found->second.GetTensorDataType(), QNN_DATATYPE_FLOAT_32);
    const auto& dims = found->second.GetTensorDims();
    EXPECT_EQ(std::vector<int64_t>(dims.begin(), dims.end()), spec.inputs[i].shape);
    EXPECT_EQ(found->second.GetTensorType(), spec.inputs[i].initializer ? QNN_TENSOR_TYPE_STATIC : QNN_TENSOR_TYPE_APP_WRITE);
    EXPECT_EQ(qnn::GetQnnTensorQParams(found->second.GetQnnTensor()).encodingDefinition, QNN_DEFINITION_UNDEFINED);
  }
  for (size_t i = 0; i < spec.outputs.size(); ++i) {
    const auto found = tensors.find(kLSTMOutputNames[i]);
    if (!spec.outputs[i]) {
      EXPECT_EQ(found, tensors.end());
      continue;
    }
    ASSERT_NE(found, tensors.end());
    const auto& dims = found->second.GetTensorDims();
    EXPECT_EQ(std::vector<int64_t>(dims.begin(), dims.end()), MakeLSTMOutputShape(spec, i));
    EXPECT_EQ(found->second.GetTensorDataType(), QNN_DATATYPE_FLOAT_32);
    EXPECT_EQ(found->second.GetTensorType(), QNN_TENSOR_TYPE_APP_READ);
    EXPECT_EQ(qnn::GetQnnTensorQParams(found->second.GetQnnTensor()).encodingDefinition, QNN_DEFINITION_UNDEFINED);
  }
  ASSERT_NO_FATAL_FAILURE(AssertLSTMInitializerBuffers(*wrapper, model));
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  // Shared zero-content owner for corresponding FLOAT32 QDQ LSTM cases. The
  // constructors run before the unrolled/monolithic production branch.
  ASSERT_NO_FATAL_FAILURE(AssertLSTMDefaultBuffers(*wrapper, wrapper->GetQnnJSONGraph(), spec));
}

void AssertLSTMRejected(const LSTMSpec& spec, std::vector<FakeOpAttr> attributes,
                        const char* diagnostic) {
  ModelTestBuilder model;
  BuildLSTMFp32Model(spec)(model);
  OpBuilderTestContext ctx;
  auto node = MakeLSTMNode(model, spec, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::move(attributes));
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  const auto* builder = qnn::GetOpBuilder("LSTM");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(status.GetErrorMessage().find(diagnostic), std::string::npos);
  EXPECT_TRUE(wrapper->GetModelTensorsMap().empty());
  EXPECT_FALSE(wrapper->ComposeQnnGraph(true));
}

}  // namespace

TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_sanity_forward) { RunLSTMComponent(GetLSTMSpec("LSTM_FP32_sanity_forward")); }
TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_sanity_reverse) { RunLSTMComponent(GetLSTMSpec("LSTM_FP32_sanity_reverse")); }
TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_sanity_bidirectional) { RunLSTMComponent(GetLSTMSpec("LSTM_FP32_sanity_bidirectional")); }
TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_sanity_bidirectional_wo_B) {
  auto spec = GetLSTMSpec("LSTM_FP32_sanity_bidirectional_wo_B");
  ASSERT_NO_FATAL_FAILURE(RunLSTMComponent(spec));
  spec.monolithic = true;
  ASSERT_NO_FATAL_FAILURE(RunLSTMComponent(spec));
}
TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_sanity_bidirectional_wo_H) {
  auto spec = GetLSTMSpec("LSTM_FP32_sanity_bidirectional_wo_H");
  ASSERT_NO_FATAL_FAILURE(RunLSTMComponent(spec));
  spec.monolithic = true;
  ASSERT_NO_FATAL_FAILURE(RunLSTMComponent(spec));
}
TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_sanity_bidirectional_wo_C) {
  auto spec = GetLSTMSpec("LSTM_FP32_sanity_bidirectional_wo_C");
  ASSERT_NO_FATAL_FAILURE(RunLSTMComponent(spec));
  spec.monolithic = true;
  ASSERT_NO_FATAL_FAILURE(RunLSTMComponent(spec));
}
TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_sanity_bidirectional_wo_HC) {
  auto spec = GetLSTMSpec("LSTM_FP32_sanity_bidirectional_wo_HC");
  ASSERT_NO_FATAL_FAILURE(RunLSTMComponent(spec));
  spec.monolithic = true;
  ASSERT_NO_FATAL_FAILURE(RunLSTMComponent(spec));
}
TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_sanity_bidirectional_wo_P) { RunLSTMComponent(GetLSTMSpec("LSTM_FP32_sanity_bidirectional_wo_P")); }
TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_sanity_bidirectional_all_initializer) { RunLSTMComponent(GetLSTMSpec("LSTM_FP32_sanity_bidirectional_all_initializer")); }
TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_sanity_bidirectional_Y_only) { RunLSTMComponent(GetLSTMSpec("LSTM_FP32_sanity_bidirectional_Y_only")); }
TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_sanity_bidirectional_Y_h_only) { RunLSTMComponent(GetLSTMSpec("LSTM_FP32_sanity_bidirectional_Y_h_only")); }
TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_sanity_bidirectional_Y_c_only) { RunLSTMComponent(GetLSTMSpec("LSTM_FP32_sanity_bidirectional_Y_c_only")); }
TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_layout1_forward) { AssertLSTMRejected(GetLSTMSpec("LSTM_FP32_layout1_forward"), {}, "Unsupported layout mode1"); }
TEST_F(QnnUnit_LSTM_OpBuilderTest, RejectNonDefaultActivations) {
  AssertLSTMRejected(GetLSTMSpec("LSTM_FP32_sanity_forward"),
                     {FakeOpAttr::MakeStrings("activations", {"Relu", "Tanh", "Tanh"})}, "non-default activations");
}
TEST_F(QnnUnit_LSTM_OpBuilderTest, RejectNonzeroClip) {
  AssertLSTMRejected(GetLSTMSpec("LSTM_FP32_sanity_forward"), {FakeOpAttr::MakeFloat("clip", 0.5f)}, "gate-input activation clamp");
}
TEST_F(QnnUnit_LSTM_OpBuilderTest, RejectInvalidDirection) {
  auto spec = GetLSTMSpec("LSTM_FP32_sanity_forward");
  spec.direction = "invalid";
  AssertLSTMRejected(spec, {}, "direction must be one of");
}

#endif  // QNN_EP_INTERNAL_SYMBOL_ACCESS

#if QNN_EP_INTERNAL_SYMBOL_ACCESS

// Snapshot
namespace {

class QnnSnapshot_LSTM_OpBuilderTest : public ::testing::Test {};

void RunLSTMFp16Snapshot(const LSTMSpec& spec) {
  // Finish real ORT model/data construction before installing the mock API.
  // This owner stays alive through initializer adaptation and graph emission.
  ModelTestBuilder model;
  BuildLSTMFp16Model(spec)(model);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  OpBuilderTestContext ctx;
  auto node = MakeLSTMNode(model, spec, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
  SetupMockInitRegistryStubs(ctx);

  qnn::ModelSettings settings{};
  settings.enable_htp_monolithic_lstm = spec.monolithic;
  qnn::HtpGraphConfigs_t graph_settings{};
  graph_settings.enable_htp_monolithic_lstm = spec.monolithic;
  // The production custom-config owner outlives CreateQnnGraph and wrapper.
  qnn::QnnConfigsBuilder<QnnGraph_Config_t, QnnHtpGraph_CustomConfig_t> configs(
      QNN_GRAPH_CONFIG_INIT, QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT);
  qnn::PopulateHtpGraphConfigs(qnn::QnnBackendType::HTP, graph_settings, configs);
  const QnnGraph_Config_t** graph_configs = configs.GetQnnConfigs();
  size_t monolithic_configs = 0;
  if (graph_configs != nullptr) {
    for (size_t i = 0; graph_configs[i] != nullptr; ++i) {
      if (graph_configs[i]->option != QNN_GRAPH_CONFIG_OPTION_CUSTOM) continue;
      const auto* custom = static_cast<const QnnHtpGraph_CustomConfig_t*>(graph_configs[i]->customConfig);
      ASSERT_NE(custom, nullptr);
      if (custom->option == QNN_HTP_GRAPH_CONFIG_OPTION_MONOLITHIC_LSTM) {
        EXPECT_TRUE(custom->monolithicLstm);
        ++monolithic_configs;
      }
    }
  }
  ASSERT_EQ(monolithic_configs, spec.monolithic ? 1u : 0u);
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, MakeLSTMInputNames(spec),
                                            MakeLSTMOutputNames(spec), settings, graph_configs);
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("LSTM");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_NO_FATAL_FAILURE(AssertLSTMInitializerBuffers(*wrapper, model));
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto& graph = wrapper->GetQnnJSONGraph();
  ASSERT_NO_FATAL_FAILURE(AssertLSTMGraph(graph, spec, 1));
  ASSERT_NO_FATAL_FAILURE(AssertLSTMDefaultBuffers(*wrapper, graph, spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/lstm");
}

}  // namespace

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_forward) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_forward"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_reverse) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_reverse"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_wo_B) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_B"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_wo_H) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_H"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_wo_C) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_C"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_all_initializer) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_all_initializer"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_Y_only) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_Y_only"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_Y_h_only) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_Y_h_only"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_Y_c_only) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_Y_c_only"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_forward_monolithic_lstm) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_forward_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_reverse_monolithic_lstm) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_reverse_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_monolithic_lstm) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_wo_B_monolithic_lstm) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_B_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_wo_H_monolithic_lstm) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_H_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_wo_C_monolithic_lstm) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_C_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_wo_P_monolithic_lstm) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_P_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_all_initializer_monolithic_lstm) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_all_initializer_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_Y_only_monolithic_lstm) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_Y_only_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_Y_h_only_monolithic_lstm) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_Y_h_only_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_Y_c_only_monolithic_lstm) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_Y_c_only_monolithic_lstm"));
}

#endif  // QNN_EP_INTERNAL_SYMBOL_ACCESS

#if QNN_EP_INTERNAL_SYMBOL_ACCESS

// Session Snapshot
namespace {

class QnnSnapshot_LSTM_SessionTest : public QnnHTPBackendTests {};

std::vector<QuantParams<uint8_t>> MakeLSTMOutputQuantParams(const LSTMSpec& spec) {
  // Match TestQDQModelAccuracy's native CPU FP32 reference, including the
  // single per-model generator and present-output order. No QNN inference.
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, BuildLSTMFp32Model(spec), spec.opset);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(model->model_data, "lstm_session_fp32_reference", model->builder.feeds_, outputs);
  EXPECT_EQ(outputs.size(), MakeLSTMOutputNames(spec).size());
  if (::testing::Test::HasFailure()) return {};
  std::vector<QuantParams<uint8_t>> params;
  for (const auto& output : outputs) {
    const auto info = output.GetTensorTypeAndShapeInfo();
    EXPECT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    if (::testing::Test::HasFailure()) return {};
    params.push_back(GetDataQuantParams<uint8_t>(
        gsl::span<const float>(output.GetTensorData<float>(), info.GetElementCount())));
  }
  return params;
}

void RunLSTMQDQU8SessionSnapshot(const LSTMSpec& spec) {
  auto options = MakeLSTMProviderOptions(spec);
  if (IsLSTMUnsupportedLinuxHtpArchitecture()) {
    GTEST_SKIP() << "LSTM preserves the legacy HTP <= V68 inference restriction on Linux x86_64; cached HTP architecture="
                 << static_cast<int>(QnnHTPBackendTests::GetPlatformAttributes().htp_arch);
  }
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  const auto output_params = MakeLSTMOutputQuantParams(spec);
  ASSERT_EQ(output_params.size(), MakeLSTMOutputNames(spec).size());
  auto build = [spec, params = output_params](ModelTestBuilder& model) mutable {
    BuildLSTMQDQU8Model(spec)(model, params);
  };
  auto check = [spec, output_params](const nlohmann::json& graph) {
    // The maintained Session helper verifies exactly one actual dump before
    // this callback; independent Q/DQ nodes require real ORT partitioning.
    AssertLSTMGraph(graph, spec, 1, output_params);
  };
  AssertSessionSnapshotJson(build, options, spec.opset, spec.name,
                            "session_snapshot/builder/opbuilder/lstm", check);
}

}  // namespace

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_forward) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_forward"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_reverse) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_reverse"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_wo_B) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_B"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_wo_H) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_H"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_wo_C) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_C"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_all_initializer) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_all_initializer"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_Y_only) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_Y_only"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_Y_h_only) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_Y_h_only"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_Y_c_only) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_Y_c_only"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_forward_monolithic_lstm) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_forward_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_reverse_monolithic_lstm) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_reverse_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_monolithic_lstm) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_wo_B_monolithic_lstm) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_B_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_wo_H_monolithic_lstm) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_H_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_wo_C_monolithic_lstm) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_C_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_wo_P_monolithic_lstm) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_P_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_all_initializer_monolithic_lstm) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_all_initializer_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_Y_only_monolithic_lstm) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_Y_only_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_Y_h_only_monolithic_lstm) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_Y_h_only_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_Y_c_only_monolithic_lstm) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_Y_c_only_monolithic_lstm"));
}

#endif  // QNN_EP_INTERNAL_SYMBOL_ACCESS

#if QNN_EP_ENABLE_ACCURACY_TESTS

// Accuracy
namespace {

class QnnAcc_LSTM_AccuracyTest : public QnnHTPBackendTests {};

using LSTMGraphDumpTimes = std::unordered_map<std::string, std::filesystem::file_time_type>;

LSTMGraphDumpTimes GetLSTMGraphDumpTimes(const std::filesystem::path& directory) {
  LSTMGraphDumpTimes times;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    const auto name = entry.path().filename().string();
    if (entry.path().extension() == ".json" && name.find("_tensor_log") == std::string::npos) {
      times.emplace(name, entry.last_write_time());
    }
  }
  return times;
}

nlohmann::json GetLSTMGraphDump(const std::filesystem::path& directory,
                                const LSTMGraphDumpTimes& previous, size_t& partition_count) {
  std::vector<std::filesystem::path> dumps;
  for (const auto& [name, time] : GetLSTMGraphDumpTimes(directory)) {
    const auto old = previous.find(name);
    if (old == previous.end() || old->second != time) dumps.push_back(directory / name);
  }
  partition_count = dumps.size();
  EXPECT_EQ(partition_count, 1u) << "Expected one current LSTM QNN partition in " << directory;
  if (partition_count != 1) return {};
  std::ifstream stream(dumps.front());
  EXPECT_TRUE(stream.is_open());
  if (!stream.is_open()) return {};
  nlohmann::json graph;
  stream >> graph;
  return graph;
}

// Accuracy-only capture ownership. Preserve requested diagnostic dumps and
// discard only the temporary directory created by this owner. Existing dumps
// are timestamped so they cannot count as current partition evidence.
struct LSTMAccuracyGraphCapture {
  std::filesystem::path temporary;
  std::filesystem::path directory;
  LSTMGraphDumpTimes previous;

  LSTMAccuracyGraphCapture() {
    const auto slot = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    temporary = std::filesystem::temp_directory_path() / ("qnn_lstm_accuracy_" + slot);
    if (!std::filesystem::create_directory(temporary)) {
      throw std::runtime_error("Cannot create LSTM graph capture directory");
    }
    directory = QNNTestEnvironment::GetInstance().dump_json()
                    ? QNNTestEnvironment::GetInstance().CreateTestcaseDirs()
                    : temporary;
    previous = GetLSTMGraphDumpTimes(directory);
  }

  ~LSTMAccuracyGraphCapture() {
    std::error_code error;
    std::filesystem::remove_all(temporary, error);
  }
};

void RunLSTMQDQU8Accuracy(const LSTMSpec& spec) {
  auto options = MakeLSTMProviderOptions(spec);
  if (IsLSTMUnsupportedLinuxHtpArchitecture()) {
    GTEST_SKIP() << "LSTM preserves the legacy HTP <= V68 inference restriction on Linux x86_64; cached HTP architecture="
                 << static_cast<int>(QnnHTPBackendTests::GetPlatformAttributes().htp_arch);
  }
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  LSTMAccuracyGraphCapture capture;
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = capture.directory.string();
  std::vector<QuantParams<uint8_t>> output_params;
  // Retain the native three-run helper and its assignment/tolerance/skip
  // defaults. Observe the CPU-derived params passed to the actual QDQ model.
  TestQDQModelAccuracy(BuildLSTMFp32Model(spec), BuildLSTMQDQU8Model(spec, &output_params),
                       options, spec.opset, ExpectedEPNodeAssignment::All, QDQTolerance(spec.tolerance));
  if (::testing::Test::HasFailure() || ::testing::Test::IsSkipped()) return;
  size_t partitions = 0;
  const auto graph = GetLSTMGraphDump(capture.directory, capture.previous, partitions);
  ASSERT_EQ(partitions, 1u);
  ASSERT_NO_FATAL_FAILURE(AssertLSTMGraph(graph, spec, partitions, output_params));
}

void RunLSTMFp16Accuracy(const LSTMSpec& spec) {
  auto options = MakeLSTMProviderOptions(spec);
  if (IsLSTMUnsupportedLinuxHtpArchitecture()) {
    GTEST_SKIP() << "LSTM preserves the legacy HTP <= V68 inference restriction on Linux x86_64; cached HTP architecture="
                 << static_cast<int>(QnnHTPBackendTests::GetPlatformAttributes().htp_arch);
  }
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  LSTMAccuracyGraphCapture capture;
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = capture.directory.string();
  // Same shared model emitter as direct Snapshot. Preserve the maintained
  // FP32 CPU / FP16 CPU / FP16 QNN comparison and original per-case tolerance.
  TestFp16ModelAccuracy(BuildLSTMFp32Model(spec), BuildLSTMFp16Model(spec), options,
                        spec.opset, ExpectedEPNodeAssignment::All, spec.tolerance);
  if (::testing::Test::HasFailure() || ::testing::Test::IsSkipped()) return;
  size_t partitions = 0;
  const auto graph = GetLSTMGraphDump(capture.directory, capture.previous, partitions);
  ASSERT_EQ(partitions, 1u);
  ASSERT_NO_FATAL_FAILURE(AssertLSTMGraph(graph, spec, partitions));
}

}  // namespace

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_forward) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_forward"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_reverse) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_reverse"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_wo_B) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_B"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_wo_H) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_H"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_wo_C) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_C"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_all_initializer) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_all_initializer"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_Y_only) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_Y_only"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_Y_h_only) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_Y_h_only"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_Y_c_only) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_Y_c_only"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_forward) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_forward"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_reverse) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_reverse"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_wo_B) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_B"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_wo_H) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_H"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_wo_C) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_C"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_all_initializer) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_all_initializer"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_Y_only) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_Y_only"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_Y_h_only) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_Y_h_only"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_Y_c_only) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_Y_c_only"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_forward_monolithic_lstm) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_forward_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_reverse_monolithic_lstm) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_reverse_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_monolithic_lstm) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_wo_B_monolithic_lstm) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_B_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_wo_H_monolithic_lstm) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_H_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_wo_C_monolithic_lstm) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_C_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_wo_P_monolithic_lstm) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_P_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_all_initializer_monolithic_lstm) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_all_initializer_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_Y_only_monolithic_lstm) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_Y_only_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_Y_h_only_monolithic_lstm) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_Y_h_only_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_Y_c_only_monolithic_lstm) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_Y_c_only_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_forward_monolithic_lstm) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_forward_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_reverse_monolithic_lstm) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_reverse_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_monolithic_lstm) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_wo_B_monolithic_lstm) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_B_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_wo_H_monolithic_lstm) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_H_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_wo_C_monolithic_lstm) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_C_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_wo_P_monolithic_lstm) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_P_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_all_initializer_monolithic_lstm) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_all_initializer_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_Y_only_monolithic_lstm) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_Y_only_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_Y_h_only_monolithic_lstm) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_Y_h_only_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_Y_c_only_monolithic_lstm) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_Y_c_only_monolithic_lstm"));
}

#endif  // QNN_EP_ENABLE_ACCURACY_TESTS

}  // namespace onnxruntime::test

#endif  // QNN LSTM focused tests
