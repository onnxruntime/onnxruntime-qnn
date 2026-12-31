// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/qnn/builder/op_builder_factory.h"

#include <string>
#include <unordered_map>
#include <vector>

namespace onnxruntime {
namespace qnn {

OpBuilderRegistrations::OpBuilderRegistrations() {
  CreateAcosOpBuilder("Acos", *this);
  CreateArgMaxMinOpBuilder("ArgMax", *this);
  CreateArgMaxMinOpBuilder("ArgMin", *this);
  CreateArrayFeatureExtractorOpBuilder("ArrayFeatureExtractor", *this);
  CreateAttentionOpBuilder("Attention", *this);
  CreateBatchNormalizationOpBuilder("BatchNormalization", *this);
  CreateBernoulliOpBuilder("Bernoulli", *this);
  CreateBufferOpBuilder("Buffer", *this);
  CreateCastOpBuilder("Cast", *this);
  CreateCastOpBuilder("CastLike", *this);
  CreateClipOpBuilder("Clip", *this);
  CreateConcatOpBuilder("Concat", *this);
  CreateConvOpBuilder("Conv", *this);
  CreateConvOpBuilder("ConvTranspose", *this);
  CreateCumSumOpBuilder("CumSum", *this);
  CreateEinsumOpBuilder("Einsum", *this);
  CreateExpandOpBuilder("Expand", *this);
  CreateFusedMatMulOpBuilder("FusedMatMul", *this);
  CreateGatherOpBuilder("Gather", *this);
  CreateGatherOpBuilder("GatherElements", *this);
  CreateGatherBlockQuantizedOpBuilder("GatherBlockQuantized", *this);
  CreateGatherNDOpBuilder("GatherND", *this);
  CreateGemmOpBuilder("Gemm", *this);
  CreateGridSampleOpBuilder("GridSample", *this);
  CreateGroupNormalizationOpBuilder("GroupNormalization", *this);
  CreateGroupQueryAttentionOpBuilder("GroupQueryAttention", *this);
  CreateGRUOpBuilder("GRU", *this);
  CreateIdentityOpBuilder("Identity", *this);
  CreateIfOpBuilder("If", *this);
  CreateInstanceNormalizationOpBuilder("InstanceNormalization", *this);
  CreateInverseOpBuilder("Inverse", *this);
  CreateIsInfOpBuilder("IsInf", *this);
  CreateIsNaNOpBuilder("IsNaN", *this);
  CreateLayerNormalizationOpBuilder("LayerNormalization", *this);
  CreateLpPoolOpBuilder("LpPool", *this);
  CreateLRNOpBuilder("LRN", *this);
  CreateLSTMOpBuilder("LSTM", *this);
  CreateMatMulOpBuilder("MatMul", *this);
  CreateMatMulNBitsOpBuilder("MatMulNBits", *this);
  CreateMaxRoiPoolOpBuilder("MaxRoiPool", *this);
  CreateMeanOpBuilder("Mean", *this);
  CreateModOpBuilder("Mod", *this);
  CreateMultinomialOpBuilder("Multinomial", *this);
  CreateNonMaxSuppressionOpBuilder("NonMaxSuppression", *this);
  CreateNonZeroOpBuilder("NonZero", *this);
  CreateOneHotOpBuilder("OneHot", *this);
  CreatePadOpBuilder("Pad", *this);
  CreatePoolOpBuilder("AveragePool", *this);
  CreatePoolOpBuilder("GlobalAveragePool", *this);
  CreatePoolOpBuilder("GlobalMaxPool", *this);
  CreatePoolOpBuilder("MaxPool", *this);
  CreateQLinearConvOpBuilder("QLinearConv", *this);
  CreateQLinearMatMulOpBuilder("QLinearMatMul", *this);
  // QuickGelu and Swish share x * sigmoid(alpha * x); the builder applies each schema's default alpha.
  CreateQuickGeluOpBuilder("QuickGelu", *this);
  CreateQuickGeluOpBuilder("Swish", *this);
  CreateRandomNormalLikeOpBuilder("RandomNormalLike", *this);
  CreateRandomUniformLikeOpBuilder("RandomUniformLike", *this);
  CreateRangeOpBuilder("Range", *this);
  CreateReciprocalOpBuilder("Reciprocal", *this);
  CreateReduceOpBuilder("ReduceL2", *this);
  CreateReduceOpBuilder("ReduceLogSumExp", *this);
  CreateReduceOpBuilder("ReduceMax", *this);
  CreateReduceOpBuilder("ReduceMean", *this);
  CreateReduceOpBuilder("ReduceMin", *this);
  CreateReduceOpBuilder("ReduceProd", *this);
  CreateReduceOpBuilder("ReduceSum", *this);
  CreateReduceOpBuilder("ReduceSumSquare", *this);
  CreateReshapeOpBuilder("Flatten", *this);
  CreateReshapeOpBuilder("Reshape", *this);
  CreateReshapeOpBuilder("Squeeze", *this);
  CreateReshapeOpBuilder("Unsqueeze", *this);
  CreateResizeOpBuilder("Resize", *this);
  CreateRMSNormalizationOpBuilder("RMSNormalization", *this);
  CreateRMSNormalizationOpBuilder("SimplifiedLayerNormalization", *this);
  CreateRoiAlignOpBuilder("RoiAlign", *this);
  CreateRotaryEmbeddingOpBuilder("RotaryEmbedding", *this);
  CreateSimpleOpBuilder("Abs", *this, RankCompactionPolicy::PointwiseUnary);
  CreateSimpleOpBuilder("Add", *this);
  CreateSimpleOpBuilder("And", *this);
  CreateSimpleOpBuilder("Asin", *this);
  CreateSimpleOpBuilder("Atan", *this);
  CreateSimpleOpBuilder("Ceil", *this, RankCompactionPolicy::PointwiseUnary);
  CreateSimpleOpBuilder("Cos", *this);
  CreateSimpleOpBuilder("DequantizeLinear", *this);
  CreateSimpleOpBuilder("DepthToSpace", *this);
  CreateSimpleOpBuilder("Div", *this);
  CreateSimpleOpBuilder("Elu", *this, RankCompactionPolicy::PointwiseUnary);
  CreateSimpleOpBuilder("Equal", *this);
  CreateSimpleOpBuilder("Exp", *this);
  CreateSimpleOpBuilder("Floor", *this, RankCompactionPolicy::PointwiseUnary);
  CreateSimpleOpBuilder("Gelu", *this);
  CreateSimpleOpBuilder("Greater", *this);
  CreateSimpleOpBuilder("GreaterOrEqual", *this);
  CreateSimpleOpBuilder("HardSigmoid", *this);
  CreateSimpleOpBuilder("HardSwish", *this);
  CreateSimpleOpBuilder("LeakyRelu", *this, RankCompactionPolicy::PointwiseUnary);
  CreateSimpleOpBuilder("Less", *this);
  CreateSimpleOpBuilder("LessOrEqual", *this);
  CreateSimpleOpBuilder("Log", *this);
  CreateSimpleOpBuilder("LpNormalization", *this);
  CreateSimpleOpBuilder("Max", *this);
  CreateSimpleOpBuilder("Min", *this);
  CreateSimpleOpBuilder("Mul", *this);
  CreateSimpleOpBuilder("Neg", *this, RankCompactionPolicy::PointwiseUnary);
  CreateSimpleOpBuilder("Not", *this);
  CreateSimpleOpBuilder("Or", *this);
  CreateSimpleOpBuilder("Pow", *this);
  CreateSimpleOpBuilder("PRelu", *this);
  CreateSimpleOpBuilder("QuantizeLinear", *this);
  CreateSimpleOpBuilder("Relu", *this, RankCompactionPolicy::PointwiseUnary);
  CreateSimpleOpBuilder("Round", *this, RankCompactionPolicy::PointwiseUnary);
  CreateScatterElementsOpBuilder("ScatterElements", *this);
  CreateScatterNDOpBuilder("ScatterND", *this);
  CreateSeluOpBuilder("Selu", *this);
  CreateShapeOpBuilder("Shape", *this);
  CreateSimpleOpBuilder("Sigmoid", *this);
  CreateSimpleOpBuilder("Sign", *this);
  CreateSimpleOpBuilder("Sin", *this);
  CreateSimpleOpBuilder("Softplus", *this);
  CreateSimpleOpBuilder("SpaceToDepth", *this);
  CreateSimpleOpBuilder("Sqrt", *this, RankCompactionPolicy::PointwiseUnary);
  CreateSimpleOpBuilder("Sub", *this);
  CreateSimpleOpBuilder("Sum", *this);
  CreateSimpleOpBuilder("Tanh", *this);
  CreateSimpleOpBuilder("Where", *this);
  CreateSimpleOpBuilder("Xor", *this);
  CreateSliceOpBuilder("Slice", *this);
  CreateSoftmaxOpBuilder("LogSoftmax", *this);
  CreateSoftmaxOpBuilder("Softmax", *this);
  CreateSplitOpBuilder("Split", *this);
  CreateStatefulGruOpBuilder("StatefulGru", *this);
  CreateStatefulLstmOpBuilder("StatefulLstm", *this);
  CreateSTFTOpBuilder("STFT", *this);
  CreateTanOpBuilder("Tan", *this);
  CreateThresholdedReluOpBuilder("ThresholdedRelu", *this);
  CreateTileOpBuilder("Tile", *this);
  CreateTopKOpBuilder("TopK", *this);
  CreateTransposeOpBuilder("Transpose", *this);
  CreateUpsampleOpBuilder("Upsample", *this);
}

namespace {
const OpBuilderRegistrations& GetOpBuilderRegistrations() {
  static const OpBuilderRegistrations op_registrations;
  return op_registrations;
}
}  // namespace

const IOpBuilder* GetOpBuilder(const std::string& onnx_op_type) {
  return GetOpBuilderRegistrations().GetOpBuilderByOnnxOpType(onnx_op_type);
}

RankCompactionPolicy GetRankCompactionPolicy(const std::string& onnx_op_type) {
  return GetOpBuilderRegistrations().GetRankCompactionPolicy(onnx_op_type);
}

}  // namespace qnn
}  // namespace onnxruntime
