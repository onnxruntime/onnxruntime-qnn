// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

#include "core/providers/qnn/ort_api.h"
#include "core/providers/qnn/ep_options/qnn_ep_options.h"

namespace onnxruntime {
namespace qnn {

// Parses all QNN EP run options. rpc_control_latency falls back to ep_options.rpc_control_latency
// when unset or invalid.
QnnEpRunOptions ParseQnnEpRunOptions(const OrtApi& ort_api,
                                     const OrtRunOptions* run_options,
                                     const QnnEpOptions& ep_options,
                                     const Ort::Logger& logger);

}  // namespace qnn
}  // namespace onnxruntime
