// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "gtest/gtest.h"

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "core/providers/qnn/builder/qnn_def.h"
#include "core/providers/qnn/builder/qnn_json_graph.h"

namespace onnxruntime {
namespace test {

// =============================================================================
// QnnJSONGraph — exercises AppendQnnElemsToJSONArray data-type branches.
// TensorFixture owns the shape vector and raw data so Qnn_Tensor_t pointers
// remain valid throughout the test.
// =============================================================================

struct TensorFixture {
  std::string name;
  std::vector<uint32_t> shape;
  std::vector<uint8_t> raw_bytes;
  Qnn_Tensor_t tensor = QNN_TENSOR_INIT;

  template <typename T>
  void Init(std::string tensor_name, Qnn_DataType_t dt, std::vector<T> typed_data) {
    name = std::move(tensor_name);
    shape = {static_cast<uint32_t>(typed_data.size())};
    raw_bytes.resize(typed_data.size() * sizeof(T));
    std::memcpy(raw_bytes.data(), typed_data.data(), raw_bytes.size());
    tensor = QNN_TENSOR_INIT;
    qnn::SetQnnTensorName(tensor, name.c_str());
    qnn::SetQnnTensorType(tensor, QNN_TENSOR_TYPE_STATIC);
    qnn::SetQnnTensorDataType(tensor, dt);
    qnn::SetQnnTensorDim(tensor, shape);
    qnn::SetQnnTensorMemType(tensor, QNN_TENSORMEMTYPE_RAW);
    qnn::SetQnnTensorClientBuf(tensor, raw_bytes.data(),
                               static_cast<uint32_t>(raw_bytes.size()));
  }

  void InitIO(std::string tensor_name, Qnn_DataType_t dt, std::vector<uint32_t> dims) {
    name = std::move(tensor_name);
    shape = std::move(dims);
    tensor = QNN_TENSOR_INIT;
    qnn::SetQnnTensorName(tensor, name.c_str());
    qnn::SetQnnTensorDataType(tensor, dt);
    qnn::SetQnnTensorDim(tensor, shape);
  }
};

template <typename DataT>
static void RunJsonGraphParamTest(const char* op_name, Qnn_DataType_t param_dt,
                                  Qnn_DataType_t io_dt, std::vector<DataT> data) {
  TensorFixture param_fix, in_fix, out_fix;
  param_fix.Init<DataT>(std::string(op_name) + "_p", param_dt, std::move(data));
  in_fix.InitIO(std::string(op_name) + "_in", io_dt,
                {static_cast<uint32_t>(param_fix.shape[0])});
  out_fix.InitIO(std::string(op_name) + "_out", io_dt, in_fix.shape);

  Qnn_Param_t param{};
  param.paramType = QNN_PARAMTYPE_TENSOR;
  param.name = "w";
  param.tensorParam = param_fix.tensor;

  qnn::QnnOpConfigWrapper op(op_name, "qti.aisw", "Relu",
                             {in_fix.tensor}, {out_fix.tensor}, {param});
  qnn::utils::QnnJSONGraph json_graph;
  json_graph.AddOp(op);
  auto j = json_graph.Finalize();
  EXPECT_FALSE(j.dump().empty()) << "for op=" << op_name;
  ASSERT_TRUE(j.contains("graph")) << "missing 'graph' key for op=" << op_name;
  EXPECT_TRUE(!j["graph"]["nodes"].empty()) << "for op=" << op_name;
}

TEST(QnnUnit_UtilsTest, QnnJSONGraph_AddOp_SFixedPoint8) {
  RunJsonGraphParamTest<int8_t>("op_i8", QNN_DATATYPE_SFIXED_POINT_8,
                                QNN_DATATYPE_SFIXED_POINT_8, {-1, 0, 1, 2});
}

TEST(QnnUnit_UtilsTest, QnnJSONGraph_AddOp_SFixedPoint16) {
  RunJsonGraphParamTest<int16_t>("op_i16", QNN_DATATYPE_SFIXED_POINT_16,
                                 QNN_DATATYPE_SFIXED_POINT_16, {-100, 0, 100});
}

TEST(QnnUnit_UtilsTest, QnnJSONGraph_AddOp_Int32) {
  RunJsonGraphParamTest<int32_t>("op_i32", QNN_DATATYPE_INT_32,
                                 QNN_DATATYPE_INT_32, {1, 2});
}

TEST(QnnUnit_UtilsTest, QnnJSONGraph_AddOp_Int64) {
  RunJsonGraphParamTest<int64_t>("op_i64", QNN_DATATYPE_INT_64,
                                 QNN_DATATYPE_INT_64, {100000LL});
}

TEST(QnnUnit_UtilsTest, QnnJSONGraph_AddOp_UFixedPoint8) {
  RunJsonGraphParamTest<uint8_t>("op_u8", QNN_DATATYPE_UFIXED_POINT_8,
                                 QNN_DATATYPE_UFIXED_POINT_8, {10u, 20u, 30u});
}

TEST(QnnUnit_UtilsTest, QnnJSONGraph_AddOp_UFixedPoint16) {
  RunJsonGraphParamTest<uint16_t>("op_u16", QNN_DATATYPE_UFIXED_POINT_16,
                                  QNN_DATATYPE_UFIXED_POINT_16, {1u, 2u});
}

TEST(QnnUnit_UtilsTest, QnnJSONGraph_AddOp_UFixedPoint32) {
  RunJsonGraphParamTest<uint32_t>("op_u32", QNN_DATATYPE_UFIXED_POINT_32,
                                  QNN_DATATYPE_UFIXED_POINT_32, {5u});
}

TEST(QnnUnit_UtilsTest, QnnJSONGraph_AddOp_Uint64) {
  RunJsonGraphParamTest<uint64_t>("op_u64", QNN_DATATYPE_UINT_64,
                                  QNN_DATATYPE_UINT_64, {999999ULL});
}

TEST(QnnUnit_UtilsTest, QnnJSONGraph_AddOp_Float32) {
  RunJsonGraphParamTest<float>("op_f32", QNN_DATATYPE_FLOAT_32,
                               QNN_DATATYPE_FLOAT_32, {0.5f, -0.5f});
}

TEST(QnnUnit_UtilsTest, QnnJSONGraph_AddOp_Float16) {
  RunJsonGraphParamTest<Ort::Float16_t>("op_f16", QNN_DATATYPE_FLOAT_16,
                                        QNN_DATATYPE_FLOAT_16,
                                        {Ort::Float16_t(1.0f)});
}

TEST(QnnUnit_UtilsTest, QnnJSONGraph_AddOp_Int8Raw) {
  RunJsonGraphParamTest<int8_t>("op_i8_raw", QNN_DATATYPE_INT_8,
                                QNN_DATATYPE_INT_8, {-1, 0, 1, 2});
}

TEST(QnnUnit_UtilsTest, QnnJSONGraph_AddOp_Int16Raw) {
  RunJsonGraphParamTest<int16_t>("op_i16_raw", QNN_DATATYPE_INT_16,
                                 QNN_DATATYPE_INT_16, {-100, 0, 100});
}

TEST(QnnUnit_UtilsTest, QnnJSONGraph_AddOp_Uint8Raw) {
  RunJsonGraphParamTest<uint8_t>("op_u8_raw", QNN_DATATYPE_UINT_8,
                                 QNN_DATATYPE_UINT_8, {10u, 20u, 30u});
}

TEST(QnnUnit_UtilsTest, QnnJSONGraph_AddOp_Uint16Raw) {
  RunJsonGraphParamTest<uint16_t>("op_u16_raw", QNN_DATATYPE_UINT_16,
                                  QNN_DATATYPE_UINT_16, {1u, 2u});
}

TEST(QnnUnit_UtilsTest, QnnJSONGraph_AddOp_Uint32Raw) {
  RunJsonGraphParamTest<uint32_t>("op_u32_raw", QNN_DATATYPE_UINT_32,
                                  QNN_DATATYPE_UINT_32, {5u, 10u});
}

// =============================================================================
// QnnJSONGraph — exercises GetQnnScalarParamJSON via SCALAR params.
// =============================================================================

TEST(QnnUnit_UtilsTest, QnnJSONGraph_StringScalarParam) {
  Qnn_Param_t param{};
  param.paramType = QNN_PARAMTYPE_SCALAR;
  param.name = "string_param";
  param.scalarParam.dataType = QNN_DATATYPE_STRING;
  param.scalarParam.stringValue = "NONE";
  qnn::QnnOpConfigWrapper op("custom", "custom_package", "CustomOp", {}, {}, {param});
  qnn::utils::QnnJSONGraph graph;
  graph.AddOp(op);
  EXPECT_EQ(graph.Finalize()["graph"]["nodes"]["custom"]["scalar_params"]["string_param"]
                            [std::to_string(QNN_DATATYPE_STRING)],
            "NONE");

  param.scalarParam.stringValue = nullptr;
  qnn::QnnOpConfigWrapper null_op("custom_null", "custom_package", "CustomOp", {}, {}, {param});
  qnn::utils::QnnJSONGraph null_graph;
  null_graph.AddOp(null_op);
  EXPECT_TRUE(null_graph.Finalize()["graph"]["nodes"]["custom_null"]["scalar_params"]["string_param"]
                                   [std::to_string(QNN_DATATYPE_STRING)]
                                       .is_null());
}

static void RunJsonGraphScalarParamTest(const char* op_name, Qnn_DataType_t scalar_dt) {
  TensorFixture in_fix, out_fix;
  in_fix.InitIO(std::string(op_name) + "_in", QNN_DATATYPE_FLOAT_32, {4});
  out_fix.InitIO(std::string(op_name) + "_out", QNN_DATATYPE_FLOAT_32, {4});

  Qnn_Scalar_t scalar_val{};
  scalar_val.dataType = scalar_dt;

  Qnn_Param_t param{};
  param.paramType = QNN_PARAMTYPE_SCALAR;
  param.name = "axis";
  param.scalarParam = scalar_val;

  qnn::QnnOpConfigWrapper op(op_name, "qti.aisw", "Relu",
                             {in_fix.tensor}, {out_fix.tensor}, {param});
  qnn::utils::QnnJSONGraph json_graph;
  json_graph.AddOp(op);
  EXPECT_FALSE(json_graph.Finalize().dump().empty()) << "for op=" << op_name;
}

TEST(QnnUnit_UtilsTest, QnnJSONGraph_ScalarParam_Int16CoversBranch) {
  RunJsonGraphScalarParamTest("op_sp_i16", QNN_DATATYPE_INT_16);
}

TEST(QnnUnit_UtilsTest, QnnJSONGraph_ScalarParam_Uint8CoversBranch) {
  RunJsonGraphScalarParamTest("op_sp_u8", QNN_DATATYPE_UINT_8);
}

TEST(QnnUnit_UtilsTest, QnnJSONGraph_ScalarParam_Uint16CoversBranch) {
  RunJsonGraphScalarParamTest("op_sp_u16", QNN_DATATYPE_UINT_16);
}

static void RunJsonGraphStringScalarParamTest(const char* value) {
  Qnn_Param_t param = QNN_PARAM_INIT;
  param.paramType = QNN_PARAMTYPE_SCALAR;
  param.name = "mode";
  param.scalarParam.dataType = QNN_DATATYPE_STRING;
  param.scalarParam.stringValue = value;

  qnn::QnnOpConfigWrapper op("string_node", "test.package", "StringOp", {}, {}, {param});
  qnn::utils::QnnJSONGraph graph;
  graph.AddOp(op);
  const auto& actual = graph.Finalize();
  const std::string data_type_key = std::to_string(static_cast<uint64_t>(QNN_DATATYPE_STRING));
  const auto& scalar_json = actual.at("graph").at("nodes").at("string_node").at("scalar_params").at("mode");
  ASSERT_EQ(scalar_json.size(), 1u);
  const auto& value_json = scalar_json.at(data_type_key);
  if (value != nullptr) {
    ASSERT_TRUE(value_json.is_string());
    EXPECT_EQ(value_json.get<std::string>(), value);
  } else {
    EXPECT_TRUE(value_json.is_null());
  }
  EXPECT_EQ(nlohmann::json::parse(actual.dump()), actual);
}

TEST(QnnUnit_JSONGraphTest, StringScalarParam_PreservesValue) {
  RunJsonGraphStringScalarParamTest("mode");
}

TEST(QnnUnit_JSONGraphTest, StringScalarParam_EmptyStringPreservesValue) {
  RunJsonGraphStringScalarParamTest("");
}

TEST(QnnUnit_JSONGraphTest, StringScalarParam_LongStringPreservesValue) {
  const std::string value(256, 's');
  RunJsonGraphStringScalarParamTest(value.c_str());
}

TEST(QnnUnit_JSONGraphTest, StringScalarParam_EscapedCharactersRoundTrip) {
  RunJsonGraphStringScalarParamTest("\"quoted\"\\path\n\t");
}

TEST(QnnUnit_JSONGraphTest, StringScalarParam_NullPointerSerializesNull) {
  RunJsonGraphStringScalarParamTest(nullptr);
}

// Fixed field/value expectations are independent of the serializer and snapshot
// normalizer. In particular, no names, IDs, I/O bindings or quantization are removed.
static void RunGraphFormatContractTest(bool quantized) {
  TensorFixture input, weight, output, coefficients;
  const auto data_type = quantized ? QNN_DATATYPE_SFIXED_POINT_8 : QNN_DATATYPE_FLOAT_32;
  input.InitIO("input", data_type, {1, 2});
  output.InitIO("output", data_type, {1, 2});
  if (quantized) {
    weight.Init<int8_t>("weight", data_type, {1, -2});
    // Tensor metadata parameters use INT32 alongside quantized graph tensors.
    coefficients.Init<int32_t>("coefficients", QNN_DATATYPE_INT_32, {3, -4});
  } else {
    weight.Init<float>("weight", data_type, {1.0f, -2.0f});
    coefficients.Init<float>("coefficients", data_type, {3.0f, -4.0f});
  }
  weight.shape = {1, 2};
  coefficients.shape = {1, 2};
  qnn::SetQnnTensorDim(weight.tensor, weight.shape);
  qnn::SetQnnTensorDim(coefficients.tensor, coefficients.shape);
  qnn::SetQnnTensorType(input.tensor, QNN_TENSOR_TYPE_APP_WRITE);
  qnn::SetQnnTensorType(output.tensor, QNN_TENSOR_TYPE_APP_READ);
  qnn::SetQnnTensorID(input.tensor, 41);
  qnn::SetQnnTensorID(weight.tensor, 42);
  qnn::SetQnnTensorID(output.tensor, 43);
  qnn::SetQnnTensorID(coefficients.tensor, 51);
  if (quantized) {
    Qnn_QuantizeParams_t quant_params = QNN_QUANTIZE_PARAMS_INIT;
    quant_params.encodingDefinition = QNN_DEFINITION_DEFINED;
    quant_params.quantizationEncoding = QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
    quant_params.scaleOffsetEncoding = {0.25f, -3};
    for (auto* tensor : {&input.tensor, &weight.tensor, &output.tensor}) {
      qnn::SetQnnTensorQParams(*tensor, quant_params);
    }
  }

  Qnn_Param_t axis = QNN_PARAM_INIT;
  axis.paramType = QNN_PARAMTYPE_SCALAR;
  axis.name = "axis";
  axis.scalarParam.dataType = QNN_DATATYPE_INT_32;
  axis.scalarParam.int32Value = -1;
  Qnn_Param_t tensor_param = QNN_PARAM_INIT;
  tensor_param.paramType = QNN_PARAMTYPE_TENSOR;
  tensor_param.name = "coefficients_param";
  tensor_param.tensorParam = coefficients.tensor;

  qnn::QnnOpConfigWrapper op("add", "qti.aisw", "Add", {input.tensor, weight.tensor},
                             {output.tensor}, {axis, tensor_param});
  qnn::utils::QnnJSONGraph graph;
  graph.AddOp(op);
  // Adding an already-seen node/tensor retains its identity and avoids duplicates.
  graph.AddOp(op);

  auto expected = nlohmann::json::parse(R"json({
    "model.cpp": "N/A", "model.bin": "N/A", "converter_command": "",
    "copyright_str": "Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.",
    "op_types": ["Add"], "Total parameters": "", "Total MACs per inference": "",
    "graph": {
      "tensors": {
        "input": {"id": 41, "type": 0, "dataFormat": 0, "data_type": 562, "dims": [1, 2],
          "src_axis_format": "NOT_YET_DEFINED", "axis_format": "NOT_YET_DEFINED",
          "quant_params": {"definition": 2147483647, "encoding": 2147483647}},
        "weight": {"id": 42, "type": 4, "dataFormat": 0, "data_type": 562, "dims": [1, 2],
          "src_axis_format": "NOT_YET_DEFINED", "axis_format": "NOT_YET_DEFINED", "params_count": "2",
          "quant_params": {"definition": 2147483647, "encoding": 2147483647}},
        "output": {"id": 43, "type": 1, "dataFormat": 0, "data_type": 562, "dims": [1, 2],
          "src_axis_format": "NOT_YET_DEFINED", "axis_format": "NOT_YET_DEFINED",
          "quant_params": {"definition": 2147483647, "encoding": 2147483647}}
      },
      "nodes": {
        "add": {"package": "qti.aisw", "type": "Add", "input_names": ["input", "weight"],
          "output_names": ["output"], "macs_per_inference": "", "scalar_params": {"axis": {"50": -1}},
          "tensor_params": {"coefficients_param": {
            "coefficients": {"id": 51, "type": 4, "dataFormat": 0, "data_type": 562, "dims": [1, 2],
              "src_axis_format": "NOT_YET_DEFINED", "axis_format": "NOT_YET_DEFINED", "data": [[3.0, -4.0]],
              "quant_params": {"definition": 2147483647, "encoding": 2147483647}}
          }}
        }
      }
    }
  })json");
  if (quantized) {
    // Literal SDK enum values and a fixed scale/offset are part of the format contract.
    for (auto& tensor : expected["graph"]["tensors"]) {
      tensor["data_type"] = 776;
      tensor["quant_params"] = {{"definition", 1}, {"encoding", 0}, {"scale_offset", {{"scale", 0.25}, {"offset", -3}}}};
    }
    auto& param = expected["graph"]["nodes"]["add"]["tensor_params"]["coefficients_param"]["coefficients"];
    param["data_type"] = 50;
    param["data"] = {{3, -4}};
  }
  const auto& actual = graph.Finalize();
  EXPECT_EQ(actual, expected);
  EXPECT_EQ(actual.dump(), expected.dump());
  EXPECT_EQ(graph.Finalize().dump(), expected.dump());
}

TEST(QnnUnit_JSONGraphTest, FloatGraphFormatContract) {
  RunGraphFormatContractTest(false);
}

TEST(QnnUnit_JSONGraphTest, QuantizedGraphFormatContract) {
  RunGraphFormatContractTest(true);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
