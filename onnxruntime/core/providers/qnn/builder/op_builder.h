// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/providers/qnn/ort_api.h"

namespace onnxruntime {
namespace qnn {

class QnnModelWrapper;

class IOpBuilder {
 public:
  virtual ~IOpBuilder() = default;

  // Check whether the operator is supported or not
  virtual Ort::Status IsOpSupported(QnnModelWrapper& qnn_model_wrapper,
                                    const OrtNodeUnit& node,
                                    const Ort::Logger& logger) const ORT_MUST_USE_RESULT = 0;

  // Add the operator to QNN model
  virtual Ort::Status AddToModelBuilder(QnnModelWrapper& qnn_model_wrapper,
                                        const OrtNodeUnit& node,
                                        const Ort::Logger& logger,
                                        bool do_op_validation = false) const ORT_MUST_USE_RESULT = 0;

  virtual std::string GetOpBuilderType() const = 0;

  // Returns true when the FP32/FP16 input at `idx` is a valid float input on HTP v68 — meaning the
  // builder converts or discards it internally without registering a floating QNN tensor. Used by
  // RejectV68IncompatibleFloatTensors to allow specific initializer inputs through the check.
  // Only called when idx > 0, the input is an initializer, and the primary input (idx 0) is
  // non-float. Override in op builders that have such inputs; the default rejects all float inputs.
  virtual bool IsValidV68FloatInput(size_t /*idx*/) const { return false; }
};

}  // namespace qnn
}  // namespace onnxruntime
