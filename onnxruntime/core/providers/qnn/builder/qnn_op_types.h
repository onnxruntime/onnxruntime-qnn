// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

namespace onnxruntime {
namespace qnn {

// Operator names shared by fusion matching and dispatch.
inline constexpr char kOpAdd[] = "Add";
inline constexpr char kOpCast[] = "Cast";
inline constexpr char kOpChannelShuffle[] = "ChannelShuffle";
inline constexpr char kOpConcat[] = "Concat";
inline constexpr char kOpConvInteger[] = "ConvInteger";
inline constexpr char kOpConvert[] = "Convert";
inline constexpr char kOpDequantizeLinear[] = "DequantizeLinear";
inline constexpr char kOpDiv[] = "Div";
inline constexpr char kOpDynamicQuantizeLinear[] = "DynamicQuantizeLinear";
inline constexpr char kOpEinsum[] = "Einsum";
inline constexpr char kOpErf[] = "Erf";
inline constexpr char kOpFlatten[] = "Flatten";
inline constexpr char kOpGather[] = "Gather";
inline constexpr char kOpGemm[] = "Gemm";
inline constexpr char kOpHardSigmoid[] = "HardSigmoid";
inline constexpr char kOpLayerNormalization[] = "LayerNormalization";
inline constexpr char kOpMatMul[] = "MatMul";
inline constexpr char kOpMatMulInteger[] = "MatMulInteger";
inline constexpr char kOpMul[] = "Mul";
inline constexpr char kOpPow[] = "Pow";
inline constexpr char kOpQuantizeLinear[] = "QuantizeLinear";
inline constexpr char kOpReduceL2[] = "ReduceL2";
inline constexpr char kOpReduceMean[] = "ReduceMean";
inline constexpr char kOpReshape[] = "Reshape";
inline constexpr char kOpSequenceAt[] = "SequenceAt";
inline constexpr char kOpSequenceConstruct[] = "SequenceConstruct";
inline constexpr char kOpSequenceLength[] = "SequenceLength";
inline constexpr char kOpSlice[] = "Slice";
inline constexpr char kOpSoftmax[] = "Softmax";
inline constexpr char kOpSqrt[] = "Sqrt";
inline constexpr char kOpSub[] = "Sub";
inline constexpr char kOpTanh[] = "Tanh";
inline constexpr char kOpTranspose[] = "Transpose";

}  // namespace qnn
}  // namespace onnxruntime
