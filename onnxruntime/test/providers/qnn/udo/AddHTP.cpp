// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "HTP/core/op_register_ext.h"
#include "HTP/core/simple_reg.h"

BEGIN_PKG_OP_DEFINITION(PKG_Add);

template <typename TensorType>
GraphStatus addImpl(TensorType& output, const TensorType& lhs, const TensorType& rhs) {
  const auto [batch, height, width, depth] = lhs.dims();
  // shortcut: equal-shaped test inputs only; add broadcasting when testing it.
  if (lhs.dims() != rhs.dims()) return GraphStatus::ErrorFatal;
  for (Idx b = 0; b < batch; ++b) {
    for (Idx h = 0; h < height; ++h) {
      for (Idx w = 0; w < width; ++w) {
        for (Idx d = 0; d < depth; ++d) {
          output(b, h, w, d) = lhs(b, h, w, d) + rhs(b, h, w, d);
        }
      }
    }
  }
  return GraphStatus::Success;
}

DEF_PACKAGE_OP((addImpl<Tensor>), "Add")

END_PKG_OP_DEFINITION(PKG_Add);
