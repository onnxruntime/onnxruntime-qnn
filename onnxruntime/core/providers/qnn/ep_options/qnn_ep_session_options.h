// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <string>

#include "core/providers/qnn/ort_api.h"
#include "core/providers/qnn/ep_options/qnn_ep_options.h"

namespace onnxruntime {
namespace qnn {

// Parses all QNN EP session options in three stages:
//   1. parse:  read each option and convert it to a value.
//   2. adjust: derive values from other options or from build gates
//   3. check:  validate combinations of options.
// Throws std::runtime_error on an invalid option or combination.
QnnEpOptions ParseQnnEpOptions(const OrtApi& ort_api,
                               const OrtSessionOptions& session_options,
                               const std::string& ep_name,
                               const Ort::Logger& logger);

}  // namespace qnn
}  // namespace onnxruntime
