// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD)

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "test/providers/qnn/qnn_node_group/qnn_graph_checker.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/unittest_util/qdq_test_utils.h"
#include "gtest/gtest.h"

// Declared in test_main.cc.
extern std::unique_ptr<Ort::Env> ort_env;

namespace onnxruntime {
namespace test {

#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

namespace {

enum class IndexElementType { kInt64,
                              kInt32 };

// [1,3,8,6] tiled strided-slice + concat stem (any NCHW input with even H/W
// shares the pattern); concat_order selects the Concat input sequence.
// multiaxis_slices emits the parallel form (4 dual-axis Slices off the input,
// as in production exports); otherwise the cascaded form (2 H-slices feeding
// 4 single-axis W-slices). concat_axis selects the Concat axis (1 or -3).
// extra_consumer adds a second consumer on one tile to exercise the
// single-consumer fail-closed gate.
template <typename QuantType = uint16_t>
GetTestModelFn BuildTiledSliceConcatTestCase(bool use_qdq, bool use_contrib_qdq,
                                             std::vector<std::string> concat_order = {"h0w0", "h1w0", "h0w1", "h1w1"},
                                             IndexElementType index_type = IndexElementType::kInt64,
                                             bool mismatched_scales = false,
                                             bool multiaxis_slices = false,
                                             int64_t concat_axis = 1,
                                             bool extra_consumer = false,
                                             bool cropped_parent_width = false,
                                             bool omit_slice_axes = false) {
  return [=](ModelTestBuilder& builder) -> void {
    builder.graph_->set_name("tiled_slice_concat_graph");
    const std::vector<int64_t> input_shape{1, 3, 8, 6};
    const auto input_def = TestInputDef<float>(input_shape, false, -1.0f, 1.0f);
    MakeTestInput<float>(builder, "image", input_def);

    std::string stem_in = "image";
    QuantParams<QuantType> stem_quant{0.05f, 0};
    if (use_qdq) {
      stem_quant = GetTestInputQuantParams<QuantType>(input_def);
      stem_in = AddQDQNodePair<QuantType>(builder, "qdq_in", "image", stem_quant.scale,
                                          stem_quant.zero_point, use_contrib_qdq);
    }

    auto add_slice = [&](const std::string& name, const std::string& data, int64_t axis,
                         int64_t start, int64_t end, const std::string& output) {
      if (index_type == IndexElementType::kInt64) {
        builder.Make1DInitializer<int64_t>(name + "_starts", {start});
        builder.Make1DInitializer<int64_t>(name + "_ends", {end});
        builder.Make1DInitializer<int64_t>(name + "_axes", {axis});
        builder.Make1DInitializer<int64_t>(name + "_steps", {2});
      } else {
        builder.Make1DInitializer<int32_t>(name + "_starts", {static_cast<int32_t>(start)});
        builder.Make1DInitializer<int32_t>(name + "_ends", {static_cast<int32_t>(end)});
        builder.Make1DInitializer<int32_t>(name + "_axes", {static_cast<int32_t>(axis)});
        builder.Make1DInitializer<int32_t>(name + "_steps", {2});
      }
      builder.AddNode(name, "Slice",
                      {data, name + "_starts", name + "_ends", name + "_axes", name + "_steps"},
                      {output}, kOnnxDomain);
    };

    if (multiaxis_slices) {
      // Parallel form: each tile cut from the input in one dual-axis Slice.
      auto add_tile = [&](const std::string& name, int64_t h_start, int64_t w_start,
                          const std::string& output) {
        if (index_type == IndexElementType::kInt64) {
          builder.Make1DInitializer<int64_t>(name + "_starts", {0, 0, h_start, w_start});
          builder.Make1DInitializer<int64_t>(name + "_ends", {1, 3, 8, 8});
          builder.Make1DInitializer<int64_t>(name + "_axes", {0, 1, 2, 3});
          builder.Make1DInitializer<int64_t>(name + "_steps", {1, 1, 2, 2});
        } else {
          builder.Make1DInitializer<int32_t>(name + "_starts", {0, 0, static_cast<int32_t>(h_start),
                                                                static_cast<int32_t>(w_start)});
          builder.Make1DInitializer<int32_t>(name + "_ends", {1, 3, 8, 8});
          builder.Make1DInitializer<int32_t>(name + "_axes", {0, 1, 2, 3});
          builder.Make1DInitializer<int32_t>(name + "_steps", {1, 1, 2, 2});
        }
        builder.AddNode(name, "Slice",
                        {stem_in, name + "_starts", name + "_ends", omit_slice_axes ? "" : name + "_axes", name + "_steps"},
                        {output}, kOnnxDomain);
      };
      add_tile("SliceH0W0", 0, 0, "h0w0");
      add_tile("SliceH1W0", 1, 0, "h1w0");
      add_tile("SliceH0W1", 0, 1, "h0w1");
      add_tile("SliceH1W1", 1, 1, "h1w1");
    } else {
      add_slice("SliceH0", stem_in, 2, 0, 8, "h0");
      add_slice("SliceH1", stem_in, 2, 1, 8, "h1");
      if (cropped_parent_width) {
        for (int64_t h = 0; h < 2; ++h) {
          const std::string name = "SliceCroppedH" + std::to_string(h);
          builder.Make1DInitializer<int64_t>(name + "_starts", {h, 1});
          builder.Make1DInitializer<int64_t>(name + "_ends", {8, 8});
          builder.Make1DInitializer<int64_t>(name + "_axes", {2, 3});
          builder.Make1DInitializer<int64_t>(name + "_steps", {2, 1});
          builder.AddNode(name, "Slice",
                          {stem_in, name + "_starts", name + "_ends", name + "_axes", name + "_steps"},
                          {name + "_out"}, kOnnxDomain);
          add_slice("SliceH" + std::to_string(h) + "W0", name + "_out", 3, 0, 8,
                    "h" + std::to_string(h) + "w0");
        }
      } else {
        add_slice("SliceH0W0", "h0", 3, 0, 8, "h0w0");
        add_slice("SliceH1W0", "h1", 3, 0, 8, "h1w0");
      }
      add_slice("SliceH0W1", "h0", 3, 1, 8, "h0w1");
      add_slice("SliceH1W1", "h1", 3, 1, 8, "h1w1");
    }

    // Optional intermediate requant with a different scale on one branch.
    // Fusion must fail closed here; S2D would skip the requant error.
    std::vector<std::string> concat_inputs = concat_order;
    if (mismatched_scales) {
      concat_inputs.back() = AddQDQNodePair<QuantType>(builder, "qdq_mismatch", concat_inputs.back(),
                                                       stem_quant.scale * 2.0f, stem_quant.zero_point,
                                                       use_contrib_qdq);
    }
    // Optional second consumer on one tile: fusion must fail closed rather than
    // silently drop the extra edge when lowering to S2D.
    if (extra_consumer) {
      builder.AddNode("ExtraRelu", "Relu", {"h0w0"}, {"extra_out"}, kOnnxDomain);
      builder.MakeOutput("extra_out");
    }
    builder.AddNode("Concat", "Concat", concat_inputs, {"cat_out"}, kOnnxDomain,
                    {test::MakeAttribute("axis", concat_axis)});

    std::string tail_in = "cat_out";
    if (use_qdq) {
      tail_in = AddQDQNodePair<QuantType>(builder, "qdq_out", "cat_out", stem_quant.scale,
                                          stem_quant.zero_point, use_contrib_qdq);
    }
    builder.MakeInitializer<float>("stem_w", {12, 12, 1, 1}, -1.f, 1.f);
    builder.AddNode("StemConv", "Conv", {tail_in, "stem_w"}, {"Y"}, kOnnxDomain);
    builder.MakeOutput("Y");
  };
}

// Unquantized parallel stem in Focus order over element type T.
template <typename T>
GetTestModelFn BuildUnquantizedTiledSliceConcatTestCase() {
  return [](ModelTestBuilder& builder) -> void {
    MakeTestInput<T>(builder, "image",
                     TestInputDef<T>({1, 3, 8, 6}, false, static_cast<T>(-1.0f), static_cast<T>(1.0f)));
    std::vector<std::string> tiles;
    for (int64_t h = 0; h < 2; ++h) {
      for (int64_t w = 0; w < 2; ++w) {
        const std::string name = "SliceH" + std::to_string(h) + "W" + std::to_string(w);
        builder.Make1DInitializer<int64_t>(name + "_starts", {0, 0, h, w});
        builder.Make1DInitializer<int64_t>(name + "_ends", {1, 3, 8, 6});
        builder.Make1DInitializer<int64_t>(name + "_axes", {0, 1, 2, 3});
        builder.Make1DInitializer<int64_t>(name + "_steps", {1, 1, 2, 2});
        builder.AddNode(name, "Slice",
                        {"image", name + "_starts", name + "_ends", name + "_axes", name + "_steps"},
                        {name + "_out"}, kOnnxDomain);
        tiles.push_back(name + "_out");
      }
    }
    builder.AddNode("Concat", "Concat", {tiles[0], tiles[2], tiles[1], tiles[3]}, {"Y"}, kOnnxDomain,
                    {test::MakeAttribute("axis", static_cast<int64_t>(1))});
    builder.MakeOutput("Y");
  };
}

ProviderOptions HtpOptions(uint32_t soc_model = QNN_SOC_MODEL_SM8550) {
  ProviderOptions options;
  options["backend_type"] = "htp";
  options["offload_graph_io_quantization"] = "0";
  options["soc_model"] = std::to_string(soc_model);
  return options;
}

void RunTiledSliceConcatFusionTest(const std::filesystem::path& dir, GetTestModelFn model_fn, int expect_s2d,
                                   int expect_gather, float tolerance = 1e-2f,
                                   uint32_t soc_model = QNN_SOC_MODEL_SM8550,
                                   ExpectedEPNodeAssignment ep_assignment = ExpectedEPNodeAssignment::All) {
  std::filesystem::remove_all(dir);
  ASSERT_TRUE(std::filesystem::create_directory(dir));
  auto cleanup = gsl::finally([&dir]() { std::filesystem::remove_all(dir); });

  ProviderOptions options = HtpOptions(soc_model);
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = dir.string();

  RunQnnModelTest(model_fn, options, /*opset_version=*/13,
                  EPVerificationParams{ep_assignment,
                                       ElementwiseAbsoluteVerifier(tolerance)},
                  OrtLoggingLevel::ORT_LOGGING_LEVEL_VERBOSE);
  // When no nodes are assigned to QNN EP there is no QNN graph and no JSON dump is written.
  if (ep_assignment != ExpectedEPNodeAssignment::None) {
    AssertOpInQnnGraph(dir, "SpaceToDepth", expect_s2d);
    AssertOpInQnnGraph(dir, "Gather", expect_gather);
  }
}

}  // namespace

// The default Concat order (h0w0, h1w0, h0w1, h1w1) is YOLO Focus: two chained S2D ops, no Gather.
TEST_F(QnnHTPBackendTests, TiledSliceConcat_QDQ_U16_Fused) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTiledSliceConcatFusionTest("TiledSliceConcatQDQU16_HTP", BuildTiledSliceConcatTestCase(true, true), 2, 0, 3e-2f);
}

TEST_F(QnnHTPBackendTests, TiledSliceConcat_QDQ_U16_Int32Indices_Fused) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTiledSliceConcatFusionTest("TiledSliceConcatQDQU16Int32_HTP",
                                BuildTiledSliceConcatTestCase(true, true, {"h0w0", "h1w0", "h0w1", "h1w1"},
                                                              IndexElementType::kInt32),
                                2, 0, 3e-2f);
}

// Canonical DCR order needs no reorder: bare S2D, no Gather.
TEST_F(QnnHTPBackendTests, TiledSliceConcat_QDQ_CanonicalOrder_FusedWithoutGather) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTiledSliceConcatFusionTest("TiledSliceConcatQDQCanonical_HTP",
                                BuildTiledSliceConcatTestCase(true, true, {"h0w0", "h0w1", "h1w0", "h1w1"}), 1, 0,
                                3e-2f);
}

// Parallel tiling (production export form): same lowering and numerics.
TEST_F(QnnHTPBackendTests, TiledSliceConcat_Parallel_QDQ_U16_Fused) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTiledSliceConcatFusionTest("TiledSliceConcatParallelQDQU16_HTP",
                                BuildTiledSliceConcatTestCase(true, true, {"h0w0", "h1w0", "h0w1", "h1w1"},
                                                              IndexElementType::kInt64, false, true),
                                2, 0, 3e-2f);
}

TEST_F(QnnHTPBackendTests, TiledSliceConcat_Parallel_QDQ_CanonicalOrder_FusedWithoutGather) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTiledSliceConcatFusionTest("TiledSliceConcatParallelQDQCanonical_HTP",
                                BuildTiledSliceConcatTestCase(true, true, {"h0w0", "h0w1", "h1w0", "h1w1"},
                                                              IndexElementType::kInt64, false, true),
                                1, 0, 3e-2f);
}

// W8A8 production quantization (uint8, standard QDQ): same fusion, same numerics.
TEST_F(QnnHTPBackendTests, TiledSliceConcat_QDQ_U8_Fused) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTiledSliceConcatFusionTest("TiledSliceConcatQDQU8_HTP",
                                BuildTiledSliceConcatTestCase<uint8_t>(
                                    true, false, {"h0w0", "h1w0", "h0w1", "h1w1"}),
                                2, 0, 3.9e-2f);
}

// Other orders use a channel Gather. A 4-cycle, unlike the involutions below, tells a permutation from its inverse.
TEST_F(QnnHTPBackendTests, TiledSliceConcat_QDQ_CyclicOrder_Fused) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTiledSliceConcatFusionTest("TiledSliceConcatQDQCyclic_HTP",
                                BuildTiledSliceConcatTestCase(true, true, {"h0w1", "h1w0", "h1w1", "h0w0"}), 1, 1,
                                3e-2f);
}

TEST_F(QnnHTPBackendTests, TiledSliceConcat_QDQ_ReversedOrder_Fused) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTiledSliceConcatFusionTest("TiledSliceConcatQDQReversed_HTP",
                                BuildTiledSliceConcatTestCase(true, true, {"h1w1", "h0w1", "h1w0", "h0w0"}), 1, 1,
                                3e-2f);
}

TEST_F(QnnHTPBackendTests, TiledSliceConcat_Float_Fused) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTiledSliceConcatFusionTest("TiledSliceConcatFloat_HTP", BuildTiledSliceConcatTestCase(false, false), 2, 0);
}

TEST_F(QnnHTPBackendTests, TiledSliceConcat_Float16_Fused) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTiledSliceConcatFusionTest("TiledSliceConcatFloat16_HTP",
                                BuildUnquantizedTiledSliceConcatTestCase<Ort::Float16_t>(), 2, 0);
}

// HTP v68 rejects FP32 tensors, so the float graph is not fused and falls back entirely to CPU.
// No QNN graph is built, so the SpaceToDepth and Gather counts are not checked.
// Requires a real v68 device: soc_model=SM8350 only affects capability checks, not GetHtpArch()
// after SetupBackend() queries the real device.
TEST_F(QnnHTPBackendTests, TiledSliceConcat_Float_V68_FallsBackToCpu) {
  QNN_SKIP_TEST_ON_LINUX_X86_64("V68 float fallback is validated on real hardware via soc_model override.");
#if defined(_WIN32)
  GTEST_SKIP() << "Requires real v68 hardware (Linux ARM64); soc_model override does not affect "
                  "GetHtpArch() after SetupBackend queries the real device.";
#endif
  RunTiledSliceConcatFusionTest("TiledSliceConcatFloatV68_HTP", BuildTiledSliceConcatTestCase(false, false),
                                /*expect_s2d=*/0, /*expect_gather=*/0, 1e-2f, QNN_SOC_MODEL_SM8350,
                                ExpectedEPNodeAssignment::None);
}

// Unquantized non-float tensors are not valid S2D input: fail closed. The AI Hub converter skips backend op
// validation, which would otherwise reject int32, so skip it here to reach the fusion's own dtype check.
// The IR serializer cannot execute, so only create the session.
TEST_F(QnnHTPBackendTests, TiledSliceConcat_Int32_SkipBackendValidation_NotFused) {
  QNN_SKIP_TEST_ON_LINUX_X86_64("QNN IR backend requires real hardware; not available on the x86-64 simulator.");
  if (IsIRBackendSupported() == BackendSupport::UNSUPPORTED) {
    GTEST_SKIP() << "QNN IR backend is not available! Skipping test.";
  }
  const std::filesystem::path dir = "TiledSliceConcatInt32_HTP";
  std::filesystem::remove_all(dir);
  ASSERT_TRUE(std::filesystem::create_directory(dir));
  auto cleanup = gsl::finally([&dir]() { std::filesystem::remove_all(dir); });

  ProviderOptions options = HtpOptions();
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = dir.string();
  options["skip_backend_op_validation"] = "1";
  options["dump_qnn_ir_dlc"] = "1";
  options["dump_qnn_ir_dlc_dir"] = (dir / "dlc").string();
#if defined(_WIN32)
  options["qnn_ir_backend_path"] = "QnnIr.dll";
#else
  options["qnn_ir_backend_path"] = "libQnnIr.so";
#endif

  ModelTestBuilder helper;
  BuildUnquantizedTiledSliceConcatTestCase<int32_t>()(helper);
  const gsl::not_null<ONNX_NAMESPACE::OperatorSetIdProto*> opset_id_proto{helper.model_.add_opset_import()};
  opset_id_proto->set_domain(kOnnxDomain);
  opset_id_proto->set_version(13);
  helper.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  std::string model_data;
  helper.model_.SerializeToString(&model_data);

  Ort::SessionOptions so;
  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnEpLibrary(registered_ep_device, so, kQnnExecutionProvider, options);
  ScopedOrtSession scoped(std::move(registered_ep_device),
                          Ort::Session(*ort_env, model_data.data(), model_data.size(), so));

  AssertOpInQnnGraph(dir, "SpaceToDepth", 0);
  AssertOpInQnnGraph(dir, "StridedSlice", 4);
}

// Duplicated phase must fail closed (S2D would drop a block).
TEST_F(QnnHTPBackendTests, TiledSliceConcat_DuplicatePhase_NotFused) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTiledSliceConcatFusionTest("TiledSliceConcatDuplicate_HTP",
                                BuildTiledSliceConcatTestCase(true, true, {"h0w0", "h0w0", "h1w0", "h1w1"}), 0, 0,
                                3e-2f);
}

TEST_F(QnnHTPBackendTests, TiledSliceConcat_MismatchedScales_NotFused) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTiledSliceConcatFusionTest("TiledSliceConcatMismatch_HTP",
                                BuildTiledSliceConcatTestCase(true, true, {"h0w0", "h1w0", "h0w1", "h1w1"},
                                                              IndexElementType::kInt64, /*mismatched_scales=*/true),
                                0, 0, 3e-2f);
}

// Negative channel axis (-3 == 1 for rank-4) must fuse identically.
TEST_F(QnnHTPBackendTests, TiledSliceConcat_QDQ_NegativeAxis_Fused) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTiledSliceConcatFusionTest("TiledSliceConcatQDQNegAxis_HTP",
                                BuildTiledSliceConcatTestCase(true, true, {"h0w0", "h1w0", "h0w1", "h1w1"},
                                                              IndexElementType::kInt64, false, false,
                                                              /*concat_axis=*/-3),
                                2, 0, 3e-2f);
}

// Extra consumer on a tile must fail closed; lowering to S2D would drop that edge.
TEST_F(QnnHTPBackendTests, TiledSliceConcat_ExtraConsumer_NotFused) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTiledSliceConcatFusionTest("TiledSliceConcatExtraConsumer_HTP",
                                BuildTiledSliceConcatTestCase(true, true, {"h0w0", "h1w0", "h0w1", "h1w1"},
                                                              IndexElementType::kInt64, false, false,
                                                              /*concat_axis=*/1, /*extra_consumer=*/true),
                                0, 0, 3e-2f);
}

TEST_F(QnnHTPBackendTests, TiledSliceConcat_CroppedParentWidth_NotFused) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTiledSliceConcatFusionTest("TiledSliceConcatCroppedParentWidth_HTP",
                                BuildTiledSliceConcatTestCase(true, true, {"h0w0", "h1w0", "h0w1", "h1w1"},
                                                              IndexElementType::kInt64, false, false, 1, false, true),
                                0, 0, 3e-2f);
}

// Omitted optional Slice inputs (axes/steps) must fail closed, not crash: the target-node
// walk preserves the null slots so the matcher rejects without dereferencing them.
TEST_F(QnnHTPBackendTests, TiledSliceConcat_OmittedSliceAxes_NotFused) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTiledSliceConcatFusionTest("TiledSliceConcatOmittedAxes_HTP",
                                BuildTiledSliceConcatTestCase(true, true, {"h0w0", "h1w0", "h0w1", "h1w1"},
                                                              IndexElementType::kInt64, false, true, 1, false,
                                                              false, true),
                                0, 0, 3e-2f);
}

#endif  // defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
