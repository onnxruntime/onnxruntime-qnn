// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD)

#include <filesystem>
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/qnn_node_group/qnn_graph_checker.h"

namespace onnxruntime {
namespace test {
namespace {

void RunDataMovementRequantization(bool reshape, const std::string& mode,
                                   const std::vector<int64_t>& pads,
                                   float input_scale, uint8_t input_zero,
                                   float output_scale, uint8_t output_zero, bool explicit_constant = true) {
  GetTestModelFn build = [=](ModelTestBuilder& b) {
    std::vector<uint8_t> data(144);
    for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>((i * 37 + 11) % 256);
    MakeTestInput<uint8_t>(b, "x", TestInputDef<uint8_t>({1, 4, 6, 6}, false, data));
    b.AddDequantizeLinearNode<uint8_t>("x_dq", "x", input_scale, input_zero, "xf");
    if (reshape) {
      b.Make1DInitializer<int64_t>("shape", {1, 8, 3, 6});
      b.AddNode("reshape", "Reshape", {"xf", "shape"}, {"mid"});
    } else {
      b.Make1DInitializer<int64_t>("pads", pads);
      std::vector<std::string> inputs{"xf", "pads"};
      if (mode == "constant" && explicit_constant) {
        b.MakeScalarInitializer<float>("value", 0.7f);
        inputs.push_back("value");
      }
      b.AddNode("pad", "Pad", inputs, {"mid"}, "", {b.MakeStringAttribute("mode", mode)});
    }
    b.AddQuantizeLinearNode<uint8_t>("y_q", "mid", output_scale, output_zero, "y");
    b.AddDequantizeLinearNode<uint8_t>("y_dq", "y", output_scale, output_zero, "yf");
    b.MakeOutput("yf");
  };
  const std::string test_name = ::testing::UnitTest::GetInstance()->current_test_info()->name();
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_data_movement_" + test_name);
  std::filesystem::remove_all(directory);
  std::filesystem::create_directory(directory);
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  const auto verifier = ElementwiseAbsoluteVerifier(output_scale * 1.01f);
  RunQnnModelTest(build, options, 21, EPVerificationParams{ExpectedEPNodeAssignment::All, verifier});
  if (::testing::Test::IsSkipped()) return;
  const size_t conversions = !reshape && (input_scale != output_scale || input_zero != output_zero) ? 1 : 0;
  AssertOpInQnnGraph(directory, "Convert", conversions);
}

}  // namespace

TEST_F(QnnHTPBackendTests, ReshapeRequantizationZeroPointOnly) {
  RunDataMovementRequantization(true, "", {}, 0.02819487f, 255, 0.02819487f, 88);
}

TEST_F(QnnHTPBackendTests, ReshapeRequantizationScaleOnly) {
  RunDataMovementRequantization(true, "", {}, 0.02f, 128, 0.04f, 128);
}

TEST_F(QnnHTPBackendTests, ReshapeRequantizationScaleAndZeroPoint) {
  RunDataMovementRequantization(true, "", {}, 0.02f, 200, 0.05f, 30);
}

TEST_F(QnnHTPBackendTests, DataMovementEqualEncodingHasNoConvert) {
  RunDataMovementRequantization(true, "", {}, 0.02f, 128, 0.02f, 128);
  RunDataMovementRequantization(false, "edge", {0, 0, 1, 1, 0, 0, 1, 1}, 0.02f, 128, 0.02f, 128);
}

TEST_F(QnnHTPBackendTests, PadRequantizationModes) {
  for (const std::string mode : {"edge", "reflect", "constant"}) {
    SCOPED_TRACE(mode);
    RunDataMovementRequantization(false, mode, {0, 0, 1, 1, 0, 0, 1, 1}, 0.02f, 200, 0.05f, 30);
  }
}

TEST_F(QnnHTPBackendTests, PadRequantizationDefaultConstant) {
  RunDataMovementRequantization(false, "constant", {0, 0, 1, 1, 0, 0, 1, 1},
                                0.02f, 200, 0.05f, 30, false);
}

TEST_F(QnnHTPBackendTests, PadRequantizationScaleOrZeroPoint) {
  RunDataMovementRequantization(false, "edge", {0, 0, 1, 1, 0, 0, 1, 1},
                                0.02819487f, 255, 0.02819487f, 88);
  RunDataMovementRequantization(false, "edge", {0, 0, 1, 1, 0, 0, 1, 1}, 0.02f, 128, 0.04f, 128);
}

TEST_F(QnnHTPBackendTests, PadRequantizationNegativeAndMixedPads) {
  for (const auto& pads : {std::vector<int64_t>{0, 0, -1, -1, 0, 0, -1, -1},
                           std::vector<int64_t>{0, 0, -1, 2, 0, 0, 2, -1}}) {
    RunDataMovementRequantization(false, "edge", pads, 0.02f, 200, 0.05f, 30);
    RunDataMovementRequantization(false, "constant", pads, 0.02f, 200, 0.05f, 30);
  }
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
