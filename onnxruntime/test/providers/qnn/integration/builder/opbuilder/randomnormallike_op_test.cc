// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "gsl/gsl"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

extern std::unique_ptr<Ort::Env> ort_env;

namespace onnxruntime {
namespace test {

class QnnIntegration_RandomNormalLike_Test : public QnnHTPBackendTests {};

TEST_F(QnnIntegration_RandomNormalLike_Test, GraphInputRegistered) {
  // This solo-generator session has no inference contract: the source input
  // supplies shape but is not a runtime QNN node input. Preserve the public
  // registration/session boundary rather than inventing an Accuracy partner.
  auto build = [](ModelTestBuilder& builder) {
    builder.graph_->set_name("solo_random_normal_like_graph");
    MakeTestInput<float>(builder, "x", TestInputDef<float>({2, 2}, false, {0, 1, 2, 3}));
    const std::vector<ONNX_NAMESPACE::AttributeProto> attrs{
        MakeAttribute("mean", 0.0f), MakeAttribute("scale", 1.0f), MakeAttribute("seed", 42.0f)};
    builder.AddNode("RandomNormalLike", "RandomNormalLike", {"x"}, {"y"}, kOnnxDomain, attrs);
    builder.MakeOutput("y");
  };
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, build, 14);
  Ort::SessionOptions session_options;
  session_options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
  ProviderOptions options;
  const auto directory = std::filesystem::temp_directory_path() /
                         ("qnn_randomnormallike_registration_" +
                          std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  ASSERT_TRUE(std::filesystem::create_directory(directory));
  auto cleanup = gsl::finally([&]() {
    std::error_code ec;
    std::filesystem::remove_all(directory, ec);
  });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
#if defined(_WIN32)
  options["backend_path"] = "QnnHtp.dll";
#else
  options["backend_path"] = "libQnnHtp.so";
#endif
  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnEpLibrary(registered_ep_device, session_options, kQnnExecutionProvider, options);
  ASSERT_NO_THROW({
    Ort::Session session(*ort_env, model->model_data.data(), model->model_data.size(), session_options);
    EXPECT_EQ(session.GetInputCount(), 1u);
    Ort::AllocatorWithDefaultOptions allocator;
    EXPECT_EQ(std::string(session.GetInputNameAllocated(0, allocator).get()), "x");
  });
  // Strengthen the legacy no-throw check: a CPU fallback would not produce a
  // compiled QNN generator graph. Original shape-only inputs are not serialized
  // by QnnJSONGraph::AddOp; their public session identity is checked above.
  std::vector<std::filesystem::path> dumps;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.path().extension() == ".json" && entry.path().filename().string().find("_tensor_log.") == std::string::npos) {
      dumps.push_back(entry.path());
    }
  }
  ASSERT_EQ(dumps.size(), 1u);
  std::ifstream stream(dumps.front());
  nlohmann::json root;
  stream >> root;
  const auto& graph = root.at("graph");
  size_t generators = 0;
  for (const auto& node : graph.at("nodes")) {
    if (node.at("type") == "RandomNormalLike") {
      ++generators;
      const auto inputs = node.at("input_names").get<std::vector<std::string>>();
      ASSERT_EQ(inputs.size(), 2u);
      EXPECT_NE(inputs[0], "x");
      AssertQnnGraphTensor(graph.at("tensors").at(inputs[0]), {2}, QNN_DATATYPE_UINT_32);
      EXPECT_EQ(graph.at("tensors").at(inputs[0]).at("type"), QNN_TENSOR_TYPE_STATIC);
    }
  }
  EXPECT_EQ(generators, 1u);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // non-minimal build on legacy HTP platforms
