// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD)

#include <optional>
#include <string>
#include <vector>

#include "test/providers/qnn/qnn_test_utils.h"

#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

// ONNX ConstantOfShape has no native QNN op. The shape input must be a constant int64 initializer.
// The QNN EP materializes the filled tensor as a STATIC tensor and bridges it to the output with
// a Reshape (float32/int32) or a Cast int32->int64 (int64).
//
// `fill_value` unset: the "value" attribute is omitted, so ONNX defaults to a float32 zero.
template <typename T>
static void RunConstantOfShapeTest(const std::vector<int64_t>& shape,
                                   std::optional<T> fill_value,
                                   ONNX_NAMESPACE::TensorProto_DataType value_type,
                                   ExpectedEPNodeAssignment expected_ep_assignment,
                                   bool dynamic_shape = false,
                                   const std::string& backend_name = "htp") {
  ProviderOptions provider_options;
  provider_options["backend_type"] = backend_name;
  provider_options["offload_graph_io_quantization"] = "0";
#if defined(__linux__) && !defined(__aarch64__)
  if (backend_name == "htp") {
    provider_options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
  }
#endif

  auto build_model = [shape, fill_value, value_type, dynamic_shape](ModelTestBuilder& builder) {
    const std::vector<int64_t> shape_dims = {static_cast<int64_t>(shape.size())};
    if (dynamic_shape) {
      // A non-initializer shape input must be rejected by the QNN EP.
      MakeTestInput<int64_t>(builder, "shape", TestInputDef<int64_t>(shape_dims, /*is_initializer=*/false, shape));
    } else {
      builder.MakeInitializer<int64_t>("shape", shape_dims, shape);
    }

    std::vector<ONNX_NAMESPACE::AttributeProto> attrs;
    if (fill_value.has_value()) {
      ONNX_NAMESPACE::TensorProto value_proto;
      value_proto.set_data_type(value_type);
      value_proto.add_dims(1);  // "value" must be a one-element tensor.
      const T v = *fill_value;
      builder.SetRawDataInTensorProto(value_proto, reinterpret_cast<const char*>(&v), sizeof(T));

      ONNX_NAMESPACE::AttributeProto value_attr;
      value_attr.set_name("value");
      value_attr.set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_TENSOR);
      *value_attr.mutable_t() = value_proto;
      attrs.push_back(value_attr);
    }

    builder.MakeOutput("Y");
    builder.AddNode("ConstantOfShape_node", "ConstantOfShape", {"shape"}, {"Y"}, kOnnxDomain, attrs);
  };

  RunQnnModelTest(build_model,
                  provider_options,
                  /*opset_version=*/20,
                  EPVerificationParams{expected_ep_assignment});
}

// ConstantOfShape output feeds an Add (intermediate tensor, not a graph output):
//   Y = X + ConstantOfShape(shape, value)
static void RunConstantOfShapeIntermediateTest(const std::vector<int64_t>& shape, float fill_value) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";
#if defined(__linux__) && !defined(__aarch64__)
  provider_options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif

  size_t num_elems = 1;
  for (int64_t d : shape) {
    num_elems *= static_cast<size_t>(d);
  }
  const TestInputDef<float> x_def(shape, /*is_initializer=*/false, GetFloatDataInRange(-10.0f, 10.0f, num_elems));

  auto build_model = [shape, fill_value, x_def](ModelTestBuilder& builder) {
    MakeTestInput<float>(builder, "X", x_def);
    builder.MakeInitializer<int64_t>("shape", {static_cast<int64_t>(shape.size())}, shape);

    ONNX_NAMESPACE::TensorProto value_proto;
    value_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
    value_proto.add_dims(1);
    builder.SetRawDataInTensorProto(value_proto, reinterpret_cast<const char*>(&fill_value), sizeof(float));
    ONNX_NAMESPACE::AttributeProto value_attr;
    value_attr.set_name("value");
    value_attr.set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_TENSOR);
    *value_attr.mutable_t() = value_proto;

    builder.AddNode("ConstantOfShape_node", "ConstantOfShape", {"shape"}, {"C"}, kOnnxDomain, {value_attr});
    builder.MakeOutput("Y");
    builder.AddNode("Add_node", "Add", {"X", "C"}, {"Y"});
  };

  RunQnnModelTest(build_model,
                  provider_options,
                  /*opset_version=*/20,
                  // HTP runs float32 Add in fp16 precision. Inputs reach ~12.5, where fp16 spacing is ~0.008,
                  // so the default fp32 tolerance (1e-5) is too tight.
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(2e-2f)});
}

// ---------------------------------------------------------------------------
// HTP backend tests — only register on ARM64 or Linux (matches the repo
// convention used by range_op_test.cc, cumsum_test.cc, etc.).
// ---------------------------------------------------------------------------
#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

// No "value" attribute: defaults to float32 zeros.
TEST_F(QnnHTPBackendTests, ConstantOfShape_float32_default) {
  RunConstantOfShapeTest<float>({2, 3, 4}, std::nullopt, ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                                ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, ConstantOfShape_float32_value) {
  RunConstantOfShapeTest<float>({2, 3, 4}, 1.5f, ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                                ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, ConstantOfShape_int32_value) {
  RunConstantOfShapeTest<int32_t>({2, 3, 4}, 7, ONNX_NAMESPACE::TensorProto_DataType_INT32,
                                  ExpectedEPNodeAssignment::All);
}

// int64 takes the Cast(INT_32 -> INT_64) path.
TEST_F(QnnHTPBackendTests, ConstantOfShape_int64_value) {
  RunConstantOfShapeTest<int64_t>({2, 3, 4}, -5, ONNX_NAMESPACE::TensorProto_DataType_INT64,
                                  ExpectedEPNodeAssignment::All);
}

// ---- Rank coverage ----

TEST_F(QnnHTPBackendTests, ConstantOfShape_rank1) {
  RunConstantOfShapeTest<float>({16}, 3.0f, ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                                ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, ConstantOfShape_rank4) {
  RunConstantOfShapeTest<float>({1, 2, 3, 4}, 3.0f, ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                                ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, ConstantOfShape_rank4_int32) {
  RunConstantOfShapeTest<int32_t>({1, 2, 3, 4}, 7, ONNX_NAMESPACE::TensorProto_DataType_INT32,
                                  ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, ConstantOfShape_rank1_int64) {
  RunConstantOfShapeTest<int64_t>({16}, -5, ONNX_NAMESPACE::TensorProto_DataType_INT64,
                                  ExpectedEPNodeAssignment::All);
}

// Dimensions of size 1 (e.g. a broadcast-style shape).
TEST_F(QnnHTPBackendTests, ConstantOfShape_unit_dimensions) {
  RunConstantOfShapeTest<float>({1, 1, 5}, 3.0f, ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                                ExpectedEPNodeAssignment::All);
}

// ---- Intermediate tensor (graph-output placement is covered by the tests above). ----

TEST_F(QnnHTPBackendTests, ConstantOfShape_intermediate_float32) {
  RunConstantOfShapeIntermediateTest({2, 3, 4}, 2.5f);
}

// ---- int64 value that does not fit in int32 must be rejected (fallback to CPU EP). ----

TEST_F(QnnHTPBackendTests, ConstantOfShape_int64_value_out_of_int32_range_rejected) {
  RunConstantOfShapeTest<int64_t>({2, 3, 4}, int64_t{1} << 40, ONNX_NAMESPACE::TensorProto_DataType_INT64,
                                  ExpectedEPNodeAssignment::None);
}

// ---- Size limit boundary: exactly 64 MiB is accepted, just over is rejected (see oversized test below). ----

// 4096 * 4096 float32 elements is exactly 64 MiB, the largest constant the EP will materialize.
TEST_F(QnnHTPBackendTests, ConstantOfShape_at_size_limit) {
  RunConstantOfShapeTest<float>({4096, 4096}, 1.0f, ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                                ExpectedEPNodeAssignment::All);
}

// ---- Rejections: each must fall back to the CPU EP. ----

// Shape input that is not a constant initializer.
TEST_F(QnnHTPBackendTests, ConstantOfShape_dynamic_shape_input_rejected) {
  RunConstantOfShapeTest<float>({2, 3, 4}, 1.0f, ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                                ExpectedEPNodeAssignment::None, /*dynamic_shape=*/true);
}

// A zero dimension produces an empty tensor, which is not supported.
TEST_F(QnnHTPBackendTests, ConstantOfShape_zero_dimension_rejected) {
  RunConstantOfShapeTest<float>({2, 0, 4}, 1.0f, ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                                ExpectedEPNodeAssignment::None);
}

// 4097 * 4097 float32 elements is just over the 64 MiB static-constant limit.
TEST_F(QnnHTPBackendTests, ConstantOfShape_oversized_rejected) {
  RunConstantOfShapeTest<float>({4097, 4097}, 1.0f, ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                                ExpectedEPNodeAssignment::None);
}

// An empty shape input means a scalar (rank-0) output, which is not supported.
TEST_F(QnnHTPBackendTests, ConstantOfShape_empty_shape_input_rejected) {
  RunConstantOfShapeTest<float>({}, 1.0f, ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                                ExpectedEPNodeAssignment::None);
}

// Only float32, int32 and int64 fill values are supported.
TEST_F(QnnHTPBackendTests, ConstantOfShape_bool_value_rejected) {
  RunConstantOfShapeTest<bool>({2, 3, 4}, true, ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                               ExpectedEPNodeAssignment::None);
}

#endif  // defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
