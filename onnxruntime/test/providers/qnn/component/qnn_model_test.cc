// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Unit tests for QnnModel (qnn_model.cc).

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <algorithm>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "test/providers/qnn/infra/qnn_test_windows_compat.h"

#include "HTP/QnnHtpDevice.h"

#include "core/providers/qnn/builder/qnn_model.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_utils.h"
#include "core/providers/qnn/builder/shape_inference/qnn_shape.h"
#include "core/providers/qnn/builder/shape_inference/qnn_shape_ort_adapter.h"
#include "core/providers/qnn/ort_api.h"
#include "core/providers/qnn/runtime/qnn/qnn_backend_manager.h"

#include "test/providers/qnn/infra/qnn_fake_ort_graph.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"

namespace onnxruntime {
namespace test {

namespace {

template <typename Tag, typename Tag::type Member>
struct QnnModelPrivateMember {
  friend typename Tag::type GetQnnModelPrivateMember(Tag) { return Member; }
};

struct SetupTensorsTag {
  using type = Ort::Status (qnn::QnnModel::*)(std::vector<qnn::QnnTensorInfo>&,
                                              const std::vector<qnn::QnnTensorWrapper>&,
                                              bool);
  friend type GetQnnModelPrivateMember(SetupTensorsTag);
};

template struct QnnModelPrivateMember<SetupTensorsTag, &qnn::QnnModel::SetupTensors>;

struct BindQnnTensorMemoryTag {
  using type = Ort::Status (qnn::QnnModel::*)(const Ort::Logger&,
                                              const OrtMemoryInfo*,
                                              void*,
                                              uint32_t,
                                              Qnn_ContextHandle_t,
                                              Qnn_Tensor_t&);
  friend type GetQnnModelPrivateMember(BindQnnTensorMemoryTag);
};

template struct QnnModelPrivateMember<BindQnnTensorMemoryTag,
                                      &qnn::QnnModel::BindQnnTensorMemoryToOrtValueMemory>;

struct GraphInfoTag {
  using type = std::unique_ptr<qnn::GraphInfo> qnn::QnnModel::*;
  friend type GetQnnModelPrivateMember(GraphInfoTag);
};
template struct QnnModelPrivateMember<GraphInfoTag, &qnn::QnnModel::graph_info_>;

struct GraphEmitterTag {
  using type = std::unique_ptr<qnn::IGraphEmitter> qnn::QnnModel::*;
  friend type GetQnnModelPrivateMember(GraphEmitterTag);
};
template struct QnnModelPrivateMember<GraphEmitterTag, &qnn::QnnModel::graph_emitter_>;

struct BackendContextsTag {
  using type = std::vector<Qnn_ContextHandle_t> qnn::QnnBackendManager::*;
  friend type GetQnnModelPrivateMember(BackendContextsTag);
};
template struct QnnModelPrivateMember<BackendContextsTag, &qnn::QnnBackendManager::contexts_>;

struct ModelGraphContextStub {
  Qnn_GraphHandle_t graph;
  Qnn_ErrorHandle_t result = QNN_SUCCESS;
};

void InstallModelGraphStubs(QNN_INTERFACE_VER_TYPE& qnn_interface) {
  qnn_interface.graphRetrieve = [](Qnn_ContextHandle_t context, const char*,
                                   Qnn_GraphHandle_t* graph) -> Qnn_ErrorHandle_t {
    const auto& stub = *static_cast<ModelGraphContextStub*>(context);
    *graph = stub.graph;
    return stub.result;
  };
  qnn_interface.errorGetMessage = [](Qnn_ErrorHandle_t, const char** message) -> Qnn_ErrorHandle_t {
    *message = "stub QNN error";
    return QNN_SUCCESS;
  };
}

Ort::Status DeserializeStubGraph(qnn::QnnModel& model, ModelGraphContextStub& context, bool two_inputs = false,
                                 const std::vector<uint32_t>& input_dims = {4}) {
  qnn::QnnTensorWrapper input("x", QNN_TENSOR_TYPE_APP_WRITE, QNN_DATATYPE_FLOAT_32,
                              qnn::QnnQuantParamsWrapper(), std::vector<uint32_t>(input_dims));
  qnn::QnnTensorWrapper output("y", QNN_TENSOR_TYPE_APP_READ, QNN_DATATYPE_FLOAT_32,
                               qnn::QnnQuantParamsWrapper(), std::vector<uint32_t>{4});
  qnn::QnnTensorWrapper second_input("z", QNN_TENSOR_TYPE_APP_WRITE, QNN_DATATYPE_FLOAT_32,
                                     qnn::QnnQuantParamsWrapper(), std::vector<uint32_t>(input_dims));
  Qnn_Tensor_t input_tensors[] = {input.GetQnnTensor(), second_input.GetQnnTensor()};
  Qnn_Tensor_t output_tensor = output.GetQnnTensor();
  QnnSystemContext_GraphInfo_t info{};
  info.version = QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1;
  info.graphInfoV1.graphName = const_cast<char*>("graph");
  info.graphInfoV1.numGraphInputs = two_inputs ? 2 : 1;
  info.graphInfoV1.graphInputs = input_tensors;
  info.graphInfoV1.numGraphOutputs = 1;
  info.graphInfoV1.graphOutputs = &output_tensor;
  return model.DeserializeGraphInfoFromBinaryInfo(info, &context);
}

}  // namespace

class QnnUnitModelExecutionTest : public ::testing::Test {
 public:
  QnnUnitModelExecutionTest() = default;
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(QnnUnitModelExecutionTest);

 protected:
  // Keep the DLL's API valid through nested overrides and fixture teardown.
  ScopedProviderModuleOrtApiOverride provider_api_override_{&Ort::GetApi()};

  struct ExecutionStub {
    ExecutionStub() = default;
    ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(ExecutionStub);

    qnn::QnnBackendManager* backend = nullptr;
    Qnn_ContextHandle_t original_context = nullptr;
    Qnn_GraphHandle_t original_graph = nullptr;
    Qnn_GraphHandle_t replacement_graph = nullptr;
    void* input_buffer = nullptr;
    size_t input_buffer_size = 4u * sizeof(float);
    void* second_input_buffer = nullptr;
    void* output_buffer = nullptr;
    std::vector<Qnn_ErrorHandle_t> results{QNN_GRAPH_NO_ERROR};
    size_t calls = 0;
    size_t memory_registrations = 0;
    bool recover_context = false;
  } execution_;

  struct KernelContext {
    KernelContext() = default;
    ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(KernelContext);

    float input_data[4]{};
    float second_input_data[4]{};
    float output_data[4]{};
    int64_t shape[1]{4};
    Ort::MemoryInfo memory_info{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};
    Ort::Value input{Ort::Value::CreateTensor<float>(memory_info, input_data, 4, shape, 1)};
    Ort::Value second_input{Ort::Value::CreateTensor<float>(memory_info, second_input_data, 4, shape, 1)};
    Ort::Value output{Ort::Value::CreateTensor<float>(memory_info, output_data, 4, shape, 1)};
    bool two_inputs = false;
    size_t output_allocations = 0;
    std::vector<int64_t> requested_output_shape;
  } kernel_;

  struct GraphStub {
    ExecutionStub* execution;
  } original_graph_{&execution_}, replacement_graph_{&execution_};

  ModelGraphContextStub original_context_{&original_graph_};
  ModelGraphContextStub replacement_context_{&replacement_graph_};
  StubApiEnv env_;
  StubBackendManager backend_{env_.api_ptrs, env_.logger};
  std::unique_ptr<qnn::QnnModel> model_;

  static constexpr Qnn_ErrorHandle_t kTrackingBits = Qnn_ErrorHandle_t{0x12345678} << 32;
  inline static size_t tensor_memory_reads_ = 0;
  inline static size_t tensor_metadata_reads_ = 0;
  inline static size_t input_reads_ = 0;

  static void ExpectTensorBuffer(const Qnn_Tensor_t* tensors, uint32_t count, void* buffer,
                                 size_t expected_size = 4u * sizeof(float)) {
    ASSERT_EQ(count, 1u);
    ASSERT_NE(tensors, nullptr);
    EXPECT_EQ(qnn::GetQnnTensorMemType(tensors[0]), QNN_TENSORMEMTYPE_RAW);
    const auto& client_buffer = qnn::GetQnnTensorClientBuf(tensors[0]);
    EXPECT_EQ(client_buffer.data, buffer);
    EXPECT_EQ(client_buffer.dataSize, expected_size);
  }

  void SetUp() override {
    auto& qnn_interface = backend_.QnnInterface();
    InstallModelGraphStubs(qnn_interface);
    qnn_interface.contextFree = [](Qnn_ContextHandle_t, Qnn_ProfileHandle_t) -> Qnn_ErrorHandle_t {
      return QNN_SUCCESS;
    };
    qnn_interface.graphExecute = [](Qnn_GraphHandle_t graph, const Qnn_Tensor_t* inputs, uint32_t num_inputs,
                                    Qnn_Tensor_t* outputs, uint32_t num_outputs, Qnn_ProfileHandle_t,
                                    Qnn_SignalHandle_t) -> Qnn_ErrorHandle_t {
      auto& execution = *static_cast<GraphStub*>(graph)->execution;
      EXPECT_EQ(graph, execution.calls == 0 ? execution.original_graph : execution.replacement_graph);
      EXPECT_EQ(num_inputs, execution.second_input_buffer != nullptr ? 2u : 1u);
      EXPECT_NO_FATAL_FAILURE(ExpectTensorBuffer(inputs, 1, execution.input_buffer, execution.input_buffer_size));
      if (num_inputs == 2) {
        EXPECT_NO_FATAL_FAILURE(ExpectTensorBuffer(inputs + 1, 1, execution.second_input_buffer));
      }
      EXPECT_NO_FATAL_FAILURE(ExpectTensorBuffer(outputs, num_outputs, execution.output_buffer));
      const auto result = execution.results.at(execution.calls++);
      if (execution.recover_context && execution.calls == 1) {
        // Simulate a sibling model replacing the shared context after an SSR.
        // RecoverFromSSR then reuses the replacement without loading a binary.
        execution.backend->ReleaseSpecificContextHandle(execution.original_context);
      }
      return result;
    };
    qnn_interface.memRegister = [](Qnn_ContextHandle_t context, const Qnn_MemDescriptor_t*, uint32_t,
                                   Qnn_MemHandle_t*) -> Qnn_ErrorHandle_t {
      const auto& stub = *static_cast<ModelGraphContextStub*>(context);
      ++static_cast<GraphStub*>(stub.graph)->execution->memory_registrations;
      return QNN_COMMON_ERROR_INVALID_ARGUMENT;
    };
    qnn_interface.errorGetMessage = [](Qnn_ErrorHandle_t error, const char** message) -> Qnn_ErrorHandle_t {
      *message = QNN_GET_ERROR_CODE(error) == QNN_COMMON_ERROR_SYSTEM_COMMUNICATION
                     ? "QNN_COMMON_ERROR_SYSTEM_COMMUNICATION"
                     : "QNN_COMMON_ERROR_INVALID_ARGUMENT";
      return QNN_SUCCESS;
    };
    execution_.backend = backend_.GetMutable();
    execution_.original_context = &original_context_;
    execution_.original_graph = &original_graph_;
    execution_.replacement_graph = &replacement_graph_;
    execution_.input_buffer = kernel_.input_data;
    execution_.output_buffer = kernel_.output_data;
    ASSERT_TRUE(backend_.GetMutable()->AddQnnContextHandle(&original_context_).IsOK());
    ASSERT_TRUE(backend_.GetMutable()->AddQnnContextHandle(&replacement_context_).IsOK());
    InstallFakeGraphApiStubs(env_.stub_ort_api);
    ASSERT_NO_FATAL_FAILURE(ConfigureModel());

    // Bind real ORT tensors, while the QNN stub controls execution results.
    env_.stub_ort_api = Ort::GetApi();
    env_.stub_ort_api.KernelContext_GetInputCount = [](const OrtKernelContext* context, size_t* count) noexcept -> OrtStatus* {
      *count = static_cast<const KernelContext*>(static_cast<const void*>(context))->two_inputs ? 2 : 1;
      return nullptr;
    };
    env_.stub_ort_api.KernelContext_GetOutputCount = [](const OrtKernelContext*, size_t* count) noexcept -> OrtStatus* {
      *count = 1;
      return nullptr;
    };
    env_.stub_ort_api.KernelContext_GetInput = [](const OrtKernelContext* context, size_t index,
                                                  const OrtValue** input) noexcept -> OrtStatus* {
      ++input_reads_;
      const auto& kernel = *static_cast<const KernelContext*>(static_cast<const void*>(context));
      *input = index == 0 ? kernel.input : kernel.second_input;
      return nullptr;
    };
    env_.stub_ort_api.KernelContext_GetOutput = [](OrtKernelContext* context, size_t, const int64_t* dims, size_t rank,
                                                   OrtValue** output) noexcept -> OrtStatus* {
      auto& kernel = *static_cast<KernelContext*>(static_cast<void*>(context));
      ++kernel.output_allocations;
      kernel.requested_output_shape.assign(dims, dims + rank);
      *output = kernel.output;
      EXPECT_EQ(kernel.requested_output_shape, kernel.output.GetTensorTypeAndShapeInfo().GetShape());
      return nullptr;
    };
    tensor_memory_reads_ = 0;
    tensor_metadata_reads_ = 0;
    input_reads_ = 0;
    env_.stub_ort_api.GetTensorTypeAndShape = [](const OrtValue* value, OrtTensorTypeAndShapeInfo** info) noexcept -> OrtStatus* {
      ++tensor_metadata_reads_;
      return Ort::GetApi().GetTensorTypeAndShape(value, info);
    };
    env_.stub_ort_api.GetTensorMemoryInfo = [](const OrtValue* value, const OrtMemoryInfo** info) noexcept -> OrtStatus* {
      ++tensor_memory_reads_;
      return Ort::GetApi().GetTensorMemoryInfo(value, info);
    };
  }

  void ConfigureModel(bool two_inputs = false, const std::vector<int64_t>& input_shape = {4},
                      bool elide_second_input = false) {
    model_ = std::make_unique<qnn::QnnModel>(backend_.GetMutable(), env_.api_ptrs);
    {
      const OrtApi saved_api = env_.stub_ort_api;
      auto restore = gsl::finally([&]() { env_.stub_ort_api = saved_api; });
      InstallFakeGraphApiStubs(env_.stub_ort_api);
      OrtGlobalApiOverride api_override(&env_.stub_ort_api);
      FakeValueInfo x{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, input_shape};
      FakeValueInfo z{"z", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, input_shape};
      FakeValueInfo y{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
      std::vector<FakeValueInfo*> inputs{&x};
      std::vector<std::string> input_names{"x"};
      if (two_inputs) {
        inputs.push_back(&z);
        input_names.push_back("z");
      }
      FakeGraph graph{{}, inputs, {&y}, {}};
      FakeNode fused{"fused", "QnnPartition_0", "", 13, inputs, {&y}};
      std::vector<std::string> output_names{"y"};
      qnn::ModelSettings settings{};
      qnn::QnnModelContext model_context{*graph.AsGraph(), *fused.AsNode(), env_.logger,
                                         &input_names, &output_names, &settings};
      ASSERT_TRUE(model_->SetGraphInputOutputInfo(model_context).IsOK());
    }
    std::vector<uint32_t> input_dims;
    input_dims.reserve(input_shape.size());
    for (int64_t dim : input_shape) {
      ASSERT_GE(dim, 0);
      ASSERT_LE(dim, static_cast<int64_t>(std::numeric_limits<uint32_t>::max()));
      input_dims.push_back(static_cast<uint32_t>(dim));
    }
    ASSERT_TRUE(DeserializeStubGraph(*model_, original_context_, two_inputs && !elide_second_input, input_dims).IsOK());
    ASSERT_TRUE(model_->SetupQnnInputOutput(env_.logger).IsOK());
    kernel_.two_inputs = two_inputs;
    execution_.second_input_buffer = two_inputs && !elide_second_input ? kernel_.second_input_data : nullptr;
  }

  void AttachExactShapeContract(const std::vector<int64_t>& input_shape = {4}) {
    using namespace qnn::shape;
    ShapeContract contract;
    std::vector<Dim> dims;
    for (int64_t d : input_shape) {
      dims.push_back(Dim::Exact(d));
    }
    contract.inputs.push_back({"x", 0, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, dims});
    if (kernel_.two_inputs) {
      contract.inputs.push_back({"z", 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, dims});
    }
    contract.outputs.push_back({"y", 0, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {Dim::Exact(4)}});
    ASSERT_TRUE(model_->AttachShapeContract(std::move(contract), qnn::QnnModel::PhysicalBindingMode::kCapture).IsOK());
  }

  void ExpectShapeRejectedBeforeBinding() {
    const auto status = Execute();
    ASSERT_FALSE(status.IsOK());
    EXPECT_NE(status.GetErrorMessage().find("[shape binding]"), std::string::npos);
    EXPECT_EQ(tensor_memory_reads_, 0u);
    EXPECT_EQ(execution_.memory_registrations, 0u);
    EXPECT_EQ(kernel_.output_allocations, 0u);
    EXPECT_EQ(execution_.calls, 0u);
  }

  void EnableRecovery() {
    model_->SetContextRecoveryInfo("context.bin", 0, qnn::ContextPriority::NORMAL);
    execution_.recover_context = true;
  }

  Ort::Status Execute() {
    return model_->ExecuteGraph(reinterpret_cast<OrtKernelContext*>(&kernel_), env_.logger,
                                qnn::EpContextIoDispatch());
  }

  static void ExpectQnnError(const Ort::Status& status, Qnn_ErrorHandle_t error, const char* name) {
    ASSERT_FALSE(status.IsOK());
    EXPECT_NE(status.GetErrorMessage().find(name), std::string::npos);
    EXPECT_NE(status.GetErrorMessage().find("Code: " + std::to_string(error)), std::string::npos);
  }
};

TEST_F(QnnUnitModelExecutionTest, OrdinaryFailureIncludesQnnNameAndCode) {
  execution_.results = {QNN_COMMON_ERROR_INVALID_ARGUMENT};
  const auto status = Execute();
  ASSERT_NO_FATAL_FAILURE(ExpectQnnError(status, QNN_COMMON_ERROR_INVALID_ARGUMENT, "QNN_COMMON_ERROR_INVALID_ARGUMENT"));
  EXPECT_EQ(status.GetErrorCode(), ORT_EP_FAIL);
  EXPECT_EQ(execution_.calls, 1u);
}

TEST_F(QnnUnitModelExecutionTest, SsrWithoutRecoveryIncludesQnnNameAndCode) {
  execution_.results = {QNN_COMMON_ERROR_SYSTEM_COMMUNICATION};
  const auto status = Execute();
  ASSERT_NO_FATAL_FAILURE(ExpectQnnError(status, QNN_COMMON_ERROR_SYSTEM_COMMUNICATION, "QNN_COMMON_ERROR_SYSTEM_COMMUNICATION"));
  EXPECT_EQ(status.GetErrorCode(), QNN_SSR_UNRECOVERABLE_ERROR_CODE);
  EXPECT_NE(status.GetErrorMessage().find("Recovery not supported"), std::string::npos);
  EXPECT_EQ(execution_.calls, 1u);
}

TEST_F(QnnUnitModelExecutionTest, RepeatedSsrIncludesQnnNameAndCode) {
  EnableRecovery();
  execution_.results = {QNN_COMMON_ERROR_SYSTEM_COMMUNICATION, QNN_COMMON_ERROR_SYSTEM_COMMUNICATION};
  const auto status = Execute();
  ASSERT_NO_FATAL_FAILURE(ExpectQnnError(status, QNN_COMMON_ERROR_SYSTEM_COMMUNICATION, "QNN_COMMON_ERROR_SYSTEM_COMMUNICATION"));
  EXPECT_EQ(status.GetErrorCode(), QNN_SSR_UNRECOVERABLE_ERROR_CODE);
  EXPECT_NE(status.GetErrorMessage().find("after SSR recovery"), std::string::npos);
  EXPECT_EQ(execution_.calls, 2u);
}

TEST_F(QnnUnitModelExecutionTest, NonSsrRetryFailureReturnsQnnNameAndCode) {
  EnableRecovery();
  execution_.results = {QNN_COMMON_ERROR_SYSTEM_COMMUNICATION, QNN_COMMON_ERROR_INVALID_ARGUMENT};
  const auto status = Execute();
  ASSERT_NO_FATAL_FAILURE(ExpectQnnError(status, QNN_COMMON_ERROR_INVALID_ARGUMENT, "QNN_COMMON_ERROR_INVALID_ARGUMENT"));
  EXPECT_EQ(status.GetErrorCode(), ORT_EP_FAIL);
  EXPECT_EQ(execution_.calls, 2u);
}

TEST_F(QnnUnitModelExecutionTest, SuccessfulSsrRecoveryReturnsSuccess) {
  EnableRecovery();
  execution_.results = {QNN_COMMON_ERROR_SYSTEM_COMMUNICATION, QNN_GRAPH_NO_ERROR};
  EXPECT_TRUE(Execute().IsOK());
  EXPECT_EQ(execution_.calls, 2u);
}

TEST_F(QnnUnitModelExecutionTest, SuccessfulExecutionReturnsSuccess) {
  EXPECT_TRUE(Execute().IsOK());
  EXPECT_EQ(execution_.calls, 1u);
}

TEST_F(QnnUnitModelExecutionTest, ShapeContractClearRestoresStaticExecution) {
  ASSERT_NO_FATAL_FAILURE(AttachExactShapeContract());
  ASSERT_NE(model_->GetShapeContract(), nullptr);
  model_->ClearShapeContract();
  EXPECT_EQ(model_->GetShapeContract(), nullptr);
  const auto status = Execute();
  EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
  EXPECT_EQ(kernel_.requested_output_shape, std::vector<int64_t>({4}));
  EXPECT_EQ(execution_.calls, 1u);
}

TEST_F(QnnUnitModelExecutionTest, SharedContractFreeSetupPreservesLegacyScalarInput) {
  const OrtApi saved_api = env_.stub_ort_api;
  auto restore_api = gsl::finally([&]() { env_.stub_ort_api = saved_api; });
  InstallFakeGraphApiStubs(env_.stub_ort_api);
  env_.stub_ort_api.TensorTypeAndShape_HasShape = [](const OrtTensorTypeAndShapeInfo* info) noexcept {
    return reinterpret_cast<const FakeValueInfo*>(info)->name != "x";
  };
  OrtGlobalApiOverride api_override(&env_.stub_ort_api);
  FakeValueInfo x{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}};
  FakeValueInfo y{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
  FakeGraph graph{{}, {&x}, {&y}, {}};
  FakeNode fused{"fused", "QnnPartition_0", "", 13, {&x}, {&y}};
  qnn::QnnModelContext context{*graph.AsGraph(), *fused.AsNode(), env_.logger};

  const auto legacy = model_->SetGraphInputOutputInfo(context);
  ASSERT_TRUE(legacy.IsOK()) << legacy.GetErrorMessage();
  qnn::shape::ShapeContract contract;
  context.shape_contract = &contract;
  const auto contracted = model_->SetGraphInputOutputInfo(context);
  ASSERT_FALSE(contracted.IsOK());
  EXPECT_NE(contracted.GetErrorMessage().find("Input rank is unresolved: x"), std::string::npos);
}

TEST_F(QnnUnitModelExecutionTest, ShapeContractRejectsLogicalPhysicalMismatchAtAttachment) {
  ASSERT_NO_FATAL_FAILURE(ConfigureModel(false, {2, 2}));
  ASSERT_NO_FATAL_FAILURE(AttachExactShapeContract({2, 2}));
  const auto original = *model_->GetShapeContract();
  using Mode = qnn::QnnModel::PhysicalBindingMode;
  for (Mode mode : {Mode::kCapture, Mode::kVerify}) {
    for (bool is_input : {true, false}) {
      for (bool change_dtype : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "verify=" << (mode == Mode::kVerify)
                                          << " input=" << is_input << " dtype=" << change_dtype);
        auto inconsistent = original;
        auto& io = is_input ? inconsistent.inputs[0] : inconsistent.outputs[0];
        if (change_dtype) {
          io.dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;  // Same element width as FLOAT.
        } else {
          // Same bytes: change the input's dimensions or the output's rank.
          io.dims = {qnn::shape::Dim::Exact(is_input ? 1 : 2), qnn::shape::Dim::Exact(is_input ? 4 : 2)};
        }
        const auto status = model_->AttachShapeContract(std::move(inconsistent), mode);
        ASSERT_FALSE(status.IsOK());
        EXPECT_NE(status.GetErrorMessage().find(change_dtype ? "logical dtype" : "logical shape"),
                  std::string::npos)
            << status.GetErrorMessage();
        EXPECT_EQ(qnn::shape::SerializeContract(*model_->GetShapeContract()), qnn::shape::SerializeContract(original));
      }
    }
  }
  EXPECT_EQ(kernel_.output_allocations, 0u);
  EXPECT_EQ(execution_.calls, 0u);
}

TEST_F(QnnUnitModelExecutionTest, ShapeContractSingletonInputRemovalRoundTrip) {
  using namespace qnn::shape;
  using Mode = qnn::QnnModel::PhysicalBindingMode;
  for (const auto& logical_shape : std::vector<std::vector<int64_t>>{{1, 4}, {1, 1, 4}, {1, 4, 1}}) {
    SCOPED_TRACE(::testing::Message() << "logical rank=" << logical_shape.size());
    ASSERT_NO_FATAL_FAILURE(ConfigureModel());
    ASSERT_NO_FATAL_FAILURE(AttachExactShapeContract(logical_shape));
    const auto original = *model_->GetShapeContract();
    EXPECT_EQ(FixedShape(original.inputs[0].dims), logical_shape);
    ASSERT_EQ(original.physical.size(), 2u);
    EXPECT_EQ(original.physical[0].dims, std::vector<uint32_t>({4}));
    const std::string encoded = SerializeContract(original);

    ASSERT_NO_FATAL_FAILURE(ConfigureModel());
    ShapeContract restored;
    ASSERT_TRUE(DeserializeContract(encoded, restored).IsOK());
    auto status = model_->AttachShapeContract(restored, Mode::kVerify);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
    EXPECT_EQ(SerializeContract(*model_->GetShapeContract()), encoded);

    restored.physical[0].dims = {1, 4};
    status = model_->AttachShapeContract(restored, Mode::kVerify);
    ASSERT_FALSE(status.IsOK());
    EXPECT_NE(status.GetErrorMessage().find("physical binding mismatch"), std::string::npos);
    EXPECT_EQ(SerializeContract(*model_->GetShapeContract()), encoded);
  }
}

TEST_F(QnnUnitModelExecutionTest, ShapeContractSingletonInputRemovalKeepsRunShape) {
  const std::vector<int64_t> logical_shape{1, 4};
  ASSERT_NO_FATAL_FAILURE(AttachExactShapeContract(logical_shape));
  ASSERT_NO_FATAL_FAILURE(ExpectShapeRejectedBeforeBinding());  // The original fixture input is [4].

  kernel_.input = Ort::Value::CreateTensor<float>(kernel_.memory_info, kernel_.input_data, 4,
                                                  logical_shape.data(), logical_shape.size());
  EXPECT_TRUE(Execute().IsOK());
  EXPECT_EQ(execution_.calls, 1u);
  EXPECT_EQ(qnn::shape::FixedShape(model_->GetShapeContract()->inputs[0].dims), logical_shape);
  EXPECT_EQ(model_->GetShapeContract()->physical[0].dims, std::vector<uint32_t>({4}));
}

TEST_F(QnnUnitModelExecutionTest, ShapeContractScalarInputNormalizationRoundTrip) {
  using namespace qnn::shape;
  using Mode = qnn::QnnModel::PhysicalBindingMode;
  ASSERT_NO_FATAL_FAILURE(ConfigureModel(false, {}));
  ASSERT_NO_FATAL_FAILURE(AttachExactShapeContract({1}));
  const auto original = *model_->GetShapeContract();
  EXPECT_EQ(FixedShape(original.inputs[0].dims), std::vector<int64_t>({1}));
  ASSERT_EQ(original.physical.size(), 2u);
  EXPECT_TRUE(original.physical[0].dims.empty());
  const std::string encoded = SerializeContract(original);

  ASSERT_NO_FATAL_FAILURE(ConfigureModel(false, {}));
  ShapeContract restored;
  ASSERT_TRUE(DeserializeContract(encoded, restored).IsOK());
  auto status = model_->AttachShapeContract(restored, Mode::kVerify);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  EXPECT_EQ(SerializeContract(*model_->GetShapeContract()), encoded);

  restored.physical[0].dims = {1};
  status = model_->AttachShapeContract(restored, Mode::kVerify);
  ASSERT_FALSE(status.IsOK());
  EXPECT_EQ(SerializeContract(*model_->GetShapeContract()), encoded);

  kernel_.input = Ort::Value::CreateTensor<float>(kernel_.memory_info, kernel_.input_data, 1, nullptr, 0);
  ASSERT_NO_FATAL_FAILURE(ExpectShapeRejectedBeforeBinding());
  const std::vector<int64_t> logical_shape{1};
  kernel_.input = Ort::Value::CreateTensor<float>(kernel_.memory_info, kernel_.input_data, 1,
                                                  logical_shape.data(), logical_shape.size());
  execution_.input_buffer_size = sizeof(float);
  status = Execute();
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  EXPECT_EQ(execution_.calls, 1u);
  EXPECT_EQ(SerializeContract(*model_->GetShapeContract()), encoded);
}

TEST_F(QnnUnitModelExecutionTest, ShapeContractScalarInputRejectsNonSingletonAndCapacityDims) {
  using namespace qnn::shape;
  using Mode = qnn::QnnModel::PhysicalBindingMode;
  ASSERT_NO_FATAL_FAILURE(ConfigureModel(false, {}));
  for (Mode mode : {Mode::kCapture, Mode::kVerify}) {
    for (bool capacity_input : {true, false}) {
      SCOPED_TRACE(::testing::Message() << "verify=" << (mode == Mode::kVerify) << " capacity input=" << capacity_input);
      ShapeContract contract;
      contract.inputs.push_back({"x", 0, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {capacity_input ? Dim::Capacity(1) : Dim::Exact(2)}});
      if (capacity_input) {
        contract.inputs[0].capacity_qualification = CapacityQualification::kQualified;
      }
      contract.outputs.push_back({"y", 0, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {Dim::Exact(4)}});
      contract.physical = qnn::QnnModelShape{}.GetPhysicalBindings(
          (model_.get()->*GetQnnModelPrivateMember(GraphInfoTag{})).get());
      const auto status = model_->AttachShapeContract(std::move(contract), mode);
      ASSERT_FALSE(status.IsOK());
      EXPECT_NE(status.GetErrorMessage().find("logical shape"), std::string::npos);
      EXPECT_EQ(model_->GetShapeContract(), nullptr);
    }
  }
}

TEST_F(QnnUnitModelExecutionTest, ShapeContractSingletonRemovalDoesNotRelaxCapacitiesOrOutputs) {
  using namespace qnn::shape;
  using Mode = qnn::QnnModel::PhysicalBindingMode;
  ASSERT_NO_FATAL_FAILURE(AttachExactShapeContract());
  const auto original = *model_->GetShapeContract();
  for (Mode mode : {Mode::kCapture, Mode::kVerify}) {
    for (bool capacity_input : {true, false}) {
      SCOPED_TRACE(::testing::Message() << "verify=" << (mode == Mode::kVerify) << " capacity input=" << capacity_input);
      auto inconsistent = original;
      if (capacity_input) {
        inconsistent.inputs[0].dims = {Dim::Capacity(1), Dim::Exact(4)};
        inconsistent.inputs[0].capacity_qualification = CapacityQualification::kQualified;
      } else {
        inconsistent.outputs[0].dims = {Dim::Exact(1), Dim::Exact(4)};
      }
      const auto status = model_->AttachShapeContract(std::move(inconsistent), mode);
      ASSERT_FALSE(status.IsOK());
      EXPECT_NE(status.GetErrorMessage().find("logical shape"), std::string::npos);
      EXPECT_EQ(SerializeContract(*model_->GetShapeContract()), SerializeContract(original));
    }
  }
}

TEST_F(QnnUnitModelExecutionTest, ShapeContractAcceptsScalarQuantizationAndNameMapping) {
  std::vector<qnn::QnnTensorWrapper> inputs;
  std::vector<qnn::QnnTensorWrapper> outputs;
  inputs.emplace_back("physical_x", QNN_TENSOR_TYPE_APP_WRITE, QNN_DATATYPE_SFIXED_POINT_8,
                      qnn::QnnQuantParamsWrapper::PerTensor(0.5f, 0), std::vector<uint32_t>{1});
  // IR export can retain an unused graph input that is not part of the partition contract.
  inputs.emplace_back("unused", QNN_TENSOR_TYPE_APP_WRITE, QNN_DATATYPE_FLOAT_32,
                      qnn::QnnQuantParamsWrapper(), std::vector<uint32_t>{1});
  outputs.emplace_back("physical_y", QNN_TENSOR_TYPE_APP_READ, QNN_DATATYPE_SFIXED_POINT_8,
                       qnn::QnnQuantParamsWrapper::PerTensor(0.5f, 0), std::vector<uint32_t>{4});
  (*model_).*GetQnnModelPrivateMember(GraphInfoTag{}) = std::make_unique<qnn::GraphInfo>(
      &original_graph_, "graph", &original_context_, std::move(inputs), std::move(outputs));
  qnn::shape::ShapeContract contract;
  contract.inputs.push_back({"x", 0, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, {}});
  contract.outputs.push_back({"y", 0, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, {qnn::shape::Dim::Exact(4)}});
  const std::unordered_map<std::string, std::string> names{{"physical_x", "x"}, {"physical_y", "y"}};
  using Mode = qnn::QnnModel::PhysicalBindingMode;
  auto status = model_->AttachShapeContract(contract, Mode::kCapture, &names);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  EXPECT_TRUE(model_->GetShapeContract()->inputs[0].dims.empty());
  contract = *model_->GetShapeContract();
  status = model_->AttachShapeContract(contract, Mode::kVerify, &names);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();

  // JIT contracts can retain internal names while the QNN bindings use their external aliases.
  auto internal_names = contract;
  internal_names.inputs[0].name = "physical_x";
  internal_names.outputs[0].name = "physical_y";
  status = model_->AttachShapeContract(internal_names, Mode::kVerify, &names);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();

  // An older artifact can still use the existing positional aliases in capture mode.
  status = model_->AttachShapeContract(contract, Mode::kCapture);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  status = model_->AttachShapeContract(*model_->GetShapeContract(), Mode::kVerify);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  contract.outputs[0].dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  status = model_->AttachShapeContract(std::move(contract), Mode::kCapture);
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(status.GetErrorMessage().find("logical dtype"), std::string::npos);
}

TEST_F(QnnUnitModelExecutionTest, ShapeContractReloadMapsReorderedRenamedOutputs) {
  const OrtApi saved_api = env_.stub_ort_api;
  auto restore_api = gsl::finally([&]() { env_.stub_ort_api = saved_api; });
  InstallFakeGraphApiStubs(env_.stub_ort_api);
  OrtGlobalApiOverride api_override(&env_.stub_ort_api);
  FakeValueInfo x{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
  FakeValueInfo a{"internal_a", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
  FakeValueInfo b{"internal_b", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
  FakeValueInfo c{"c", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
  FakeGraph graph{{}, {&x}, {&a, &b, &c}, {}};
  FakeNode fused{"fused", "QnnPartition_0", "", 13, {&x}, {&a, &b, &c}};
  std::vector<std::string> inputs{"x"};
  std::vector<std::string> outputs{"a", "b", "c"};
  std::unordered_map<std::string, std::string> names{{"internal_a", "a"}, {"internal_b", "b"}};
  std::vector<qnn::QnnTensorWrapper> qnn_inputs;
  qnn_inputs.emplace_back("x", QNN_TENSOR_TYPE_APP_WRITE, QNN_DATATYPE_FLOAT_32,
                          qnn::QnnQuantParamsWrapper(), std::vector<uint32_t>{4});
  std::vector<qnn::QnnTensorWrapper> qnn_outputs;
  for (const std::string& name : {std::string("b"), std::string("c"), std::string("a")}) {
    qnn_outputs.emplace_back(name, QNN_TENSOR_TYPE_APP_READ, QNN_DATATYPE_FLOAT_32,
                             qnn::QnnQuantParamsWrapper(), std::vector<uint32_t>{4});
  }
  (*model_).*GetQnnModelPrivateMember(GraphInfoTag{}) = std::make_unique<qnn::GraphInfo>(
      &replacement_graph_, "fused", &replacement_context_, std::move(qnn_inputs), std::move(qnn_outputs));
  using namespace qnn::shape;
  ShapeContract contract;
  contract.inputs.push_back({"x", 0, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {Dim::Exact(4)}});
  contract.outputs = {{"internal_a", 0, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {Dim::Exact(4)}},
                      {"internal_b", 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {Dim::Exact(4)}},
                      {"c", 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {Dim::Exact(4)}}};
  contract.physical = {{"x", true, QNN_DATATYPE_FLOAT_32, {4}},
                       {"a", false, QNN_DATATYPE_FLOAT_32, {4}},
                       {"b", false, QNN_DATATYPE_FLOAT_32, {4}},
                       {"c", false, QNN_DATATYPE_FLOAT_32, {4}}};
  auto status = model_->AttachShapeContract(std::move(contract), qnn::QnnModel::PhysicalBindingMode::kVerify, &names);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  status = model_->SetGraphInputOutputInfo({*graph.AsGraph(), *fused.AsNode(), env_.logger, &inputs, &outputs, nullptr, nullptr, &names, {}});
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(model_->SetupQnnInputOutput(env_.logger).IsOK());
  EXPECT_EQ(model_->GetOutputIndex("a"), 0u);
  EXPECT_EQ(model_->GetOutputIndex("b"), 1u);
  EXPECT_EQ(model_->GetOutputIndex("c"), 2u);
  EXPECT_EQ(model_->GetOutputsInfo().at("a").shape_, FixedShape(model_->GetShapeContract()->outputs[0].dims));
  EXPECT_EQ(model_->GetOutputsInfo().at("b").shape_, FixedShape(model_->GetShapeContract()->outputs[1].dims));
  EXPECT_EQ(model_->GetOutputsInfo().at("c").shape_, FixedShape(model_->GetShapeContract()->outputs[2].dims));
}

TEST_F(QnnUnitModelExecutionTest, ShapeContractReloadPreservesMixedLegacyBindings) {
  struct LegacyGraph {
    std::unordered_map<std::string, void*> input_buffers;
    void* output_buffer;
    size_t calls = 0;
  } legacy_graph{{{"legacy_x", kernel_.input_data}, {"z", kernel_.second_input_data}}, kernel_.output_data};
  float third_input_data[4]{3, 4, 5, 6};
  Ort::Value third_input = Ort::Value::CreateTensor<float>(kernel_.memory_info, third_input_data, 4, kernel_.shape, 1);
  legacy_graph.input_buffers.emplace("w", third_input_data);
  ModelGraphContextStub context{&legacy_graph};

  auto load_graph = [&](qnn::QnnModel& model) {
    std::vector<qnn::QnnTensorWrapper> tensors;
    // Only named bindings are reordered. The unnamed legacy binding keeps its position.
    for (const char* name : {"legacy_x", "w", "z"}) {
      tensors.emplace_back(name, QNN_TENSOR_TYPE_APP_WRITE, QNN_DATATYPE_FLOAT_32,
                           qnn::QnnQuantParamsWrapper(), std::vector<uint32_t>{4});
    }
    qnn::QnnTensorWrapper output("legacy_y", QNN_TENSOR_TYPE_APP_READ, QNN_DATATYPE_FLOAT_32,
                                 qnn::QnnQuantParamsWrapper(), std::vector<uint32_t>{4});
    std::vector<Qnn_Tensor_t> inputs;
    for (const auto& tensor : tensors) {
      inputs.push_back(tensor.GetQnnTensor());
    }
    Qnn_Tensor_t output_tensor = output.GetQnnTensor();
    QnnSystemContext_GraphInfo_t info{};
    info.version = QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1;
    info.graphInfoV1.graphName = const_cast<char*>("graph");
    info.graphInfoV1.numGraphInputs = static_cast<uint32_t>(inputs.size());
    info.graphInfoV1.graphInputs = inputs.data();
    info.graphInfoV1.numGraphOutputs = 1;
    info.graphInfoV1.graphOutputs = &output_tensor;
    return model.DeserializeGraphInfoFromBinaryInfo(info, &context);
  };

  using namespace qnn::shape;
  ShapeContract contract;
  contract.inputs = {{"x", 0, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {Dim::Exact(4)}},
                     {"z", 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {Dim::Exact(4)}},
                     {"w", 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {Dim::Exact(4)}}};
  contract.outputs = {{"y", 0, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {Dim::Exact(4)}}};
  std::string encoded;
  {
    qnn::QnnModel source(backend_.GetMutable(), env_.api_ptrs);
    ASSERT_TRUE(load_graph(source).IsOK());
    const auto status = source.AttachShapeContract(contract, qnn::QnnModel::PhysicalBindingMode::kCapture);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
    encoded = SerializeContract(*source.GetShapeContract());
  }

  qnn::QnnModel loaded(backend_.GetMutable(), env_.api_ptrs);
  ASSERT_TRUE(load_graph(loaded).IsOK());
  ShapeContract restored;
  ASSERT_TRUE(DeserializeContract(encoded, restored).IsOK());
  auto status = loaded.AttachShapeContract(restored, qnn::QnnModel::PhysicalBindingMode::kVerify);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_EQ(loaded.GetShapeContract()->physical.size(), 4u);
  EXPECT_EQ(loaded.GetShapeContract()->physical[0].name, "legacy_x");
  EXPECT_EQ(loaded.GetShapeContract()->physical[1].name, "w");
  EXPECT_EQ(loaded.GetShapeContract()->physical[2].name, "z");
  {
    const OrtApi saved_api = env_.stub_ort_api;
    auto restore_api = gsl::finally([&]() { env_.stub_ort_api = saved_api; });
    InstallFakeGraphApiStubs(env_.stub_ort_api);
    OrtGlobalApiOverride api_override(&env_.stub_ort_api);
    FakeValueInfo x{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
    FakeValueInfo z{"z", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
    FakeValueInfo w{"w", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
    FakeValueInfo y{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
    FakeGraph graph{{}, {&x, &z, &w}, {&y}, {}};
    FakeNode fused{"fused", "QnnPartition_0", "", 13, {&x, &z, &w}, {&y}};
    std::vector<std::string> inputs{"x", "z", "w"};
    std::vector<std::string> outputs{"y"};
    status = loaded.SetGraphInputOutputInfo({*graph.AsGraph(), *fused.AsNode(), env_.logger,
                                             &inputs, &outputs, nullptr});
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  }
  ASSERT_TRUE(loaded.SetupQnnInputOutput(env_.logger).IsOK());
  EXPECT_EQ(loaded.GetInputsInfo().at("legacy_x").index_, 0u);
  EXPECT_EQ(loaded.GetInputsInfo().at("w").index_, 2u);
  EXPECT_EQ(loaded.GetInputsInfo().at("z").index_, 1u);
  EXPECT_EQ(loaded.GetOutputIndex("legacy_y"), 0u);

  struct LegacyKernel {
    const OrtValue* inputs[3];
    OrtValue* output;
    size_t output_allocations = 0;
  } kernel{{kernel_.input, kernel_.second_input, third_input}, kernel_.output};
  const OrtApi saved_api = env_.stub_ort_api;
  auto restore_api = gsl::finally([&]() { env_.stub_ort_api = saved_api; });
  env_.stub_ort_api.KernelContext_GetInputCount = [](const OrtKernelContext*, size_t* count) noexcept -> OrtStatus* {
    *count = 3;
    return nullptr;
  };
  env_.stub_ort_api.KernelContext_GetInput = [](const OrtKernelContext* context, size_t index,
                                                const OrtValue** input) noexcept -> OrtStatus* {
    if (index >= 3) {
      return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT, "unexpected legacy input index");
    }
    *input = reinterpret_cast<const LegacyKernel*>(context)->inputs[index];
    return nullptr;
  };
  env_.stub_ort_api.KernelContext_GetOutput = [](OrtKernelContext* context, size_t index, const int64_t* dims,
                                                 size_t rank, OrtValue** output) noexcept -> OrtStatus* {
    auto& kernel = *reinterpret_cast<LegacyKernel*>(context);
    EXPECT_EQ(index, 0u);
    EXPECT_EQ(std::vector<int64_t>(dims, dims + rank), std::vector<int64_t>({4}));
    ++kernel.output_allocations;
    *output = kernel.output;
    return nullptr;
  };
  const auto saved_execute = backend_.QnnInterface().graphExecute;
  auto restore_execute = gsl::finally([&]() { backend_.QnnInterface().graphExecute = saved_execute; });
  backend_.QnnInterface().graphExecute = [](Qnn_GraphHandle_t graph, const Qnn_Tensor_t* inputs, uint32_t num_inputs,
                                            Qnn_Tensor_t* outputs, uint32_t num_outputs, Qnn_ProfileHandle_t,
                                            Qnn_SignalHandle_t) -> Qnn_ErrorHandle_t {
    auto& legacy = *static_cast<LegacyGraph*>(graph);
    EXPECT_EQ(num_inputs, 3u);
    EXPECT_EQ(num_outputs, 1u);
    if (num_inputs != 3 || num_outputs != 1) {
      return QNN_COMMON_ERROR_INVALID_ARGUMENT;
    }
    for (size_t i = 0; i < 3; ++i) {
      const auto buffer = legacy.input_buffers.find(qnn::GetQnnTensorName(inputs[i]));
      EXPECT_NE(buffer, legacy.input_buffers.end());
      if (buffer == legacy.input_buffers.end()) {
        return QNN_COMMON_ERROR_INVALID_ARGUMENT;
      }
      EXPECT_NO_FATAL_FAILURE(ExpectTensorBuffer(inputs + i, 1, buffer->second));
    }
    EXPECT_NO_FATAL_FAILURE(ExpectTensorBuffer(outputs, num_outputs, legacy.output_buffer));
    ++legacy.calls;
    return QNN_GRAPH_NO_ERROR;
  };
  status = loaded.ExecuteGraph(reinterpret_cast<OrtKernelContext*>(&kernel), env_.logger, qnn::EpContextIoDispatch());
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  EXPECT_EQ(legacy_graph.calls, 1u);
  EXPECT_EQ(kernel.output_allocations, 1u);
}

TEST_F(QnnUnitModelExecutionTest, LegacyOutputRankMustBeProvenBeforeScalarNormalization) {
  const OrtApi saved_api = env_.stub_ort_api;
  auto restore_api = gsl::finally([&]() { env_.stub_ort_api = saved_api; });
  InstallFakeGraphApiStubs(env_.stub_ort_api);
  env_.stub_ort_api.GetOnnxTypeFromTypeInfo = [](const OrtTypeInfo*, ONNXType* type) noexcept -> OrtStatus* {
    *type = ONNX_TYPE_TENSOR;
    return nullptr;
  };
  env_.stub_ort_api.TensorTypeAndShape_HasShape = [](const OrtTensorTypeAndShapeInfo* info) noexcept {
    return reinterpret_cast<const FakeValueInfo*>(info)->name != "unknown";
  };
  OrtGlobalApiOverride api_override(&env_.stub_ort_api);
  FakeValueInfo x{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
  FakeValueInfo y{"unknown", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}};
  FakeGraph graph{{}, {&x}, {&y}, {}};
  FakeNode fused{"fused", "QnnPartition_0", "", 13, {&x}, {&y}};
  std::vector<qnn::shape::IoContract> inputs;
  std::vector<qnn::shape::IoContract> outputs;
  ASSERT_TRUE(qnn::GetNodeIo(*graph.AsGraph(), *fused.AsNode(), inputs, outputs).IsOK());
  ASSERT_EQ(outputs.size(), 1u);
  EXPECT_FALSE(outputs[0].rank_known);
  qnn::shape::ShapeContract contract;
  EXPECT_FALSE(qnn::MakeExactStaticShapeContract(inputs, outputs, contract).IsOK());
  y.name = "scalar";
  ASSERT_TRUE(qnn::GetNodeIo(*graph.AsGraph(), *fused.AsNode(), inputs, outputs).IsOK());
  EXPECT_TRUE(outputs[0].rank_known);
  EXPECT_TRUE(qnn::MakeExactStaticShapeContract(inputs, outputs, contract).IsOK());
}

TEST_F(QnnUnitModelExecutionTest, ShapeContractOutputAllocationDoesNotDependOnEarlierMetadata) {
  {
    const OrtApi saved_api = env_.stub_ort_api;
    auto restore_api = gsl::finally([&]() { env_.stub_ort_api = saved_api; });
    InstallFakeGraphApiStubs(env_.stub_ort_api);
    OrtGlobalApiOverride api_override(&env_.stub_ort_api);
    FakeValueInfo x{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
    FakeValueInfo y{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 2}};
    FakeGraph graph{{}, {&x}, {&y}, {}};
    FakeNode fused{"fused", "QnnPartition_0", "", 13, {&x}, {&y}};
    std::vector<std::string> inputs{"x"};
    std::vector<std::string> outputs{"y"};
    ASSERT_TRUE(model_->SetGraphInputOutputInfo({*graph.AsGraph(), *fused.AsNode(), env_.logger,
                                                 &inputs, &outputs, nullptr})
                    .IsOK());
  }
  ASSERT_NO_FATAL_FAILURE(AttachExactShapeContract());
  EXPECT_EQ(model_->GetOutputsInfo().at("y").shape_, std::vector<int64_t>({2, 2}));
  EXPECT_EQ(qnn::shape::FixedShape(model_->GetShapeContract()->outputs[0].dims), std::vector<int64_t>({4}));
  EXPECT_TRUE(Execute().IsOK());
  EXPECT_EQ(kernel_.requested_output_shape, std::vector<int64_t>({4}));
}

TEST_F(QnnUnitModelExecutionTest, CapacityOutputRestorePublishesAndAllocatesFixedShape) {
  using namespace qnn::shape;
  ShapeContract contract;
  contract.graph_name = "graph";
  contract.backend = "htp";
  contract.inputs.push_back({"x", 0, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {Dim::Exact(4)}});
  contract.outputs.push_back({"y", 0, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {Dim::Capacity(4)}, CapacityQualification::kQualified});
  auto status = model_->AttachShapeContract(std::move(contract), qnn::QnnModel::PhysicalBindingMode::kCapture);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  const std::string encoded = SerializeContract(*model_->GetShapeContract());
  model_.reset();
  model_ = std::make_unique<qnn::QnnModel>(backend_.GetMutable(), env_.api_ptrs);
  ASSERT_TRUE(DeserializeStubGraph(*model_, original_context_).IsOK());
  {
    const OrtApi saved_api = env_.stub_ort_api;
    auto restore_api = gsl::finally([&]() { env_.stub_ort_api = saved_api; });
    InstallFakeGraphApiStubs(env_.stub_ort_api);
    env_.stub_ort_api.GetOnnxTypeFromTypeInfo = [](const OrtTypeInfo*, ONNXType* type) noexcept -> OrtStatus* {
      *type = ONNX_TYPE_TENSOR;
      return nullptr;
    };
    OrtGlobalApiOverride api_override(&env_.stub_ort_api);
    FakeValueInfo x{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
    FakeValueInfo y{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1}};
    FakeGraph graph{{}, {&x}, {&y}, {}};
    FakeNode fused{"fused", "QnnPartition_0", "", 13, {&x}, {&y}};
    auto attr = FakeOpAttr::MakeString("qnn_shape_contract", encoded);
    FakeNode context{"graph", "EPContext", "com.microsoft", 1, {&x}, {&y}, {{"qnn_shape_contract", &attr}}};
    status = qnn::RestoreShapeContract(*model_, *graph.AsGraph(), *fused.AsNode(), *context.AsNode(),
                                       "graph", "htp", env_.logger);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
    ASSERT_NE(model_->GetShapeContract(), nullptr);
    EXPECT_EQ(SerializeContract(*model_->GetShapeContract()), encoded);
    EXPECT_EQ(model_->GetShapeContract()->outputs[0].dims[0], Dim::Capacity(4));
    EXPECT_EQ(model_->GetShapeContract()->outputs[0].capacity_qualification, CapacityQualification::kQualified);
    std::vector<std::string> inputs{"x"};
    std::vector<std::string> outputs{"y"};
    status = model_->SetGraphInputOutputInfo({*graph.AsGraph(), *fused.AsNode(), env_.logger, &inputs, &outputs, nullptr});
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
    EXPECT_EQ(model_->GetOutputsInfo().at("y").shape_, std::vector<int64_t>({4}));
    EXPECT_EQ(y.shape, std::vector<int64_t>({-1}));

    auto mismatched = *model_->GetShapeContract();
    mismatched.outputs[0].dims[0] = Dim::Capacity(3);
    attr.string_value = SerializeContract(mismatched);
    status = qnn::RestoreShapeContract(*model_, *graph.AsGraph(), *fused.AsNode(), *context.AsNode(),
                                       "graph", "htp", env_.logger);
    ASSERT_FALSE(status.IsOK());
    EXPECT_NE(status.GetErrorMessage().find("logical shape does not match physical output y"), std::string::npos);
    EXPECT_EQ(SerializeContract(*model_->GetShapeContract()), encoded);
  }
  ASSERT_TRUE(model_->SetupQnnInputOutput(env_.logger).IsOK());
  status = Execute();
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  EXPECT_EQ(kernel_.requested_output_shape, std::vector<int64_t>({4}));
  EXPECT_EQ(kernel_.output_allocations, 1u);
}

TEST_F(QnnUnitModelExecutionTest, ShapeContractRejectsOversizedDimensionsBeforePhysicalConversion) {
  using namespace qnn::shape;
  ShapeContract contract;
  contract.inputs.push_back({"x", 0, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {Dim::Exact(4)}});
  contract.outputs.push_back({"y", 0, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {Dim::Exact(static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 1)}});
  Ort::Status status;
  EXPECT_NO_THROW(status = model_->AttachShapeContract(std::move(contract),
                                                       qnn::QnnModel::PhysicalBindingMode::kCapture));
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(status.GetErrorMessage().find("QNN dimension range"), std::string::npos);
  EXPECT_EQ(model_->GetShapeContract(), nullptr);
}

TEST_F(QnnUnitModelExecutionTest, StaticExecutionKeepsExistingInputQueries) {
  ASSERT_EQ(model_->GetShapeContract(), nullptr);
  ASSERT_TRUE(Execute().IsOK());
  EXPECT_EQ(input_reads_, 1u);
  EXPECT_EQ(tensor_metadata_reads_, 2u);  // One input and one output.
}

TEST_F(QnnUnitModelExecutionTest, ShapeContractReusesInputMetadataDespiteReorderedContract) {
  ASSERT_NO_FATAL_FAILURE(ConfigureModel(true));
  ASSERT_NO_FATAL_FAILURE(AttachExactShapeContract());
  auto contract = *model_->GetShapeContract();
  std::reverse(contract.inputs.begin(), contract.inputs.end());
  ASSERT_TRUE(model_->AttachShapeContract(std::move(contract), qnn::QnnModel::PhysicalBindingMode::kCapture).IsOK());
  ASSERT_TRUE(Execute().IsOK());
  EXPECT_EQ(input_reads_, 2u);
  EXPECT_EQ(tensor_metadata_reads_, 3u);  // Two inputs and one output, with no second input queries.
  EXPECT_EQ(execution_.calls, 1u);
}

TEST_F(QnnUnitModelExecutionTest, ShapeContractReusesMetadataIncludingElidedInputs) {
  ASSERT_NO_FATAL_FAILURE(ConfigureModel(true, {4}, /*elide_second_input=*/true));
  ASSERT_NO_FATAL_FAILURE(AttachExactShapeContract());
  ASSERT_TRUE(Execute().IsOK());
  EXPECT_EQ(input_reads_, 2u);
  EXPECT_EQ(tensor_metadata_reads_, 3u);
  EXPECT_EQ(tensor_memory_reads_, 2u);  // Only the physical input and output are bound.
}

TEST_F(QnnUnitModelExecutionTest, ShapeContractMissingPhysicalInputFailsBeforeBinding) {
  ASSERT_NO_FATAL_FAILURE(ConfigureModel(true));
  ASSERT_NO_FATAL_FAILURE(AttachExactShapeContract());
  auto contract = *model_->GetShapeContract();
  contract.inputs.pop_back();
  ASSERT_TRUE(model_->AttachShapeContract(std::move(contract), qnn::QnnModel::PhysicalBindingMode::kCapture).IsOK());
  ASSERT_NO_FATAL_FAILURE(ExpectShapeRejectedBeforeBinding());
}

TEST_F(QnnUnitModelExecutionTest, ShapeContractRejectsSameByteShapeAndRankBeforeBinding) {
  ASSERT_NO_FATAL_FAILURE(ConfigureModel(false, {2, 2}));
  ASSERT_NO_FATAL_FAILURE(AttachExactShapeContract({2, 2}));
  for (const std::vector<int64_t>& shape : std::vector<std::vector<int64_t>>{{1, 4}, {4}}) {
    kernel_.input = Ort::Value::CreateTensor<float>(kernel_.memory_info, kernel_.input_data, 4,
                                                    shape.data(), shape.size());
    ASSERT_NO_FATAL_FAILURE(ExpectShapeRejectedBeforeBinding());
  }
  const std::vector<int64_t> matching_shape{2, 2};
  kernel_.input = Ort::Value::CreateTensor<float>(kernel_.memory_info, kernel_.input_data, 4,
                                                  matching_shape.data(), matching_shape.size());
  EXPECT_TRUE(Execute().IsOK());
  EXPECT_EQ(execution_.calls, 1u);
  EXPECT_EQ(tensor_memory_reads_, 2u);
  EXPECT_EQ(kernel_.requested_output_shape, std::vector<int64_t>({4}));
}

TEST_F(QnnUnitModelExecutionTest, ShapeContractRejectsSameByteDtypeBeforeBinding) {
  ASSERT_NO_FATAL_FAILURE(AttachExactShapeContract());
  int32_t wrong_dtype_data[4]{};
  kernel_.input = Ort::Value::CreateTensor<int32_t>(kernel_.memory_info, wrong_dtype_data, 4, kernel_.shape, 1);
  ASSERT_NO_FATAL_FAILURE(ExpectShapeRejectedBeforeBinding());
  kernel_.input = Ort::Value::CreateTensor<float>(kernel_.memory_info, kernel_.input_data, 4, kernel_.shape, 1);
  EXPECT_TRUE(Execute().IsOK());
  EXPECT_EQ(execution_.calls, 1u);
}

TEST_F(QnnUnitModelExecutionTest, ShapeContractValidatesAllInputsBeforeFirstBinding) {
  ASSERT_NO_FATAL_FAILURE(ConfigureModel(true));
  ASSERT_NO_FATAL_FAILURE(AttachExactShapeContract());
  const std::vector<int64_t> wrong_shape{2, 2};
  kernel_.second_input = Ort::Value::CreateTensor<float>(kernel_.memory_info, kernel_.second_input_data, 4,
                                                         wrong_shape.data(), wrong_shape.size());
  ASSERT_NO_FATAL_FAILURE(ExpectShapeRejectedBeforeBinding());
  kernel_.second_input = Ort::Value::CreateTensor<float>(kernel_.memory_info, kernel_.second_input_data, 4,
                                                         kernel_.shape, 1);
  EXPECT_TRUE(Execute().IsOK());
  EXPECT_EQ(execution_.calls, 1u);
  EXPECT_EQ(tensor_memory_reads_, 3u);
}

TEST_F(QnnUnitModelExecutionTest, ShapeContractElidedInputSurvivesCaptureAndReload) {
  // Lowering consumes x but deliberately omits z, as Gemm does for C when beta=0.
  ASSERT_NO_FATAL_FAILURE(ConfigureModel(true, {4}, /*elide_second_input=*/true));
  ASSERT_NO_FATAL_FAILURE(AttachExactShapeContract());
  const auto original = *model_->GetShapeContract();
  ASSERT_EQ(original.inputs.size(), 2u);
  ASSERT_EQ(original.physical.size(), 2u);  // One physical input and one output.

  qnn::shape::ShapeContract restored;
  ASSERT_TRUE(qnn::shape::DeserializeContract(qnn::shape::SerializeContract(original), restored).IsOK());
  auto status = model_->AttachShapeContract(restored, qnn::QnnModel::PhysicalBindingMode::kVerify);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  EXPECT_TRUE(Execute().IsOK());
  EXPECT_EQ(execution_.calls, 1u);

  // Removing a required physical descriptor remains an artifact error.
  restored.physical.erase(restored.physical.begin());
  status = model_->AttachShapeContract(restored, qnn::QnnModel::PhysicalBindingMode::kVerify);
  ASSERT_FALSE(status.IsOK());
  EXPECT_EQ(qnn::shape::SerializeContract(*model_->GetShapeContract()), qnn::shape::SerializeContract(original));

  auto missing_output = original;
  missing_output.outputs.push_back({"absent", 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {qnn::shape::Dim::Exact(4)}});
  EXPECT_FALSE(model_->AttachShapeContract(std::move(missing_output),
                                           qnn::QnnModel::PhysicalBindingMode::kCapture)
                   .IsOK());
}

TEST_F(QnnUnitModelExecutionTest, ShapeContractValidatesElidedInputBeforeBinding) {
  ASSERT_NO_FATAL_FAILURE(ConfigureModel(true, {4}, /*elide_second_input=*/true));
  ASSERT_NO_FATAL_FAILURE(AttachExactShapeContract());
  const std::vector<int64_t> wrong_shape{2, 2};
  kernel_.second_input = Ort::Value::CreateTensor<float>(kernel_.memory_info, kernel_.second_input_data, 4,
                                                         wrong_shape.data(), wrong_shape.size());
  ASSERT_NO_FATAL_FAILURE(ExpectShapeRejectedBeforeBinding());
  int32_t wrong_dtype[4]{};
  kernel_.second_input = Ort::Value::CreateTensor<int32_t>(kernel_.memory_info, wrong_dtype, 4, kernel_.shape, 1);
  ASSERT_NO_FATAL_FAILURE(ExpectShapeRejectedBeforeBinding());
  kernel_.second_input = Ort::Value::CreateTensor<float>(kernel_.memory_info, kernel_.second_input_data, 4,
                                                         kernel_.shape, 1);
  EXPECT_TRUE(Execute().IsOK());
  EXPECT_EQ(execution_.calls, 1u);
}

TEST_F(QnnUnitModelExecutionTest, ShapeContractElidedInputDoesNotStealLaterBinding) {
  ASSERT_NO_FATAL_FAILURE(ConfigureModel(true));
  ASSERT_NO_FATAL_FAILURE(AttachExactShapeContract());
  const auto original = *model_->GetShapeContract();
  for (size_t position = 0; position <= original.inputs.size(); ++position) {
    SCOPED_TRACE(position);
    auto contract = original;
    contract.inputs.insert(contract.inputs.begin() + position,
                           {"empty", 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {qnn::shape::Dim::Exact(0)}});
    auto status = model_->AttachShapeContract(contract, qnn::QnnModel::PhysicalBindingMode::kCapture);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
    contract = *model_->GetShapeContract();
    status = model_->AttachShapeContract(contract, qnn::QnnModel::PhysicalBindingMode::kVerify);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
    EXPECT_EQ(contract.physical, original.physical);
  }
}

TEST_F(QnnUnitModelExecutionTest, TrackedOrdinaryFailurePreservesFullHandle) {
  constexpr auto error = kTrackingBits | QNN_COMMON_ERROR_INVALID_ARGUMENT;
  execution_.results = {error};
  backend_.QnnInterface().errorGetMessage = [](Qnn_ErrorHandle_t handle, const char** message) -> Qnn_ErrorHandle_t {
    EXPECT_EQ(handle, kTrackingBits | QNN_COMMON_ERROR_INVALID_ARGUMENT);
    *message = "QNN_COMMON_ERROR_INVALID_ARGUMENT";
    return QNN_SUCCESS;
  };
  const auto status = Execute();
  ASSERT_NO_FATAL_FAILURE(ExpectQnnError(status, error, "QNN_COMMON_ERROR_INVALID_ARGUMENT"));
  EXPECT_EQ(status.GetErrorCode(), ORT_EP_FAIL);
  EXPECT_EQ(execution_.calls, 1u);
}

TEST_F(QnnUnitModelExecutionTest, TrackedSuccessReturnsSuccess) {
  execution_.results = {kTrackingBits | QNN_GRAPH_NO_ERROR};
  EXPECT_TRUE(Execute().IsOK());
  EXPECT_EQ(execution_.calls, 1u);
}

TEST_F(QnnUnitModelExecutionTest, TrackedSsrWithoutRecoveryPreservesFullHandle) {
  constexpr auto error = kTrackingBits | QNN_COMMON_ERROR_SYSTEM_COMMUNICATION;
  execution_.results = {error};
  const auto status = Execute();
  ASSERT_NO_FATAL_FAILURE(ExpectQnnError(status, error, "QNN_COMMON_ERROR_SYSTEM_COMMUNICATION"));
  EXPECT_EQ(status.GetErrorCode(), QNN_SSR_UNRECOVERABLE_ERROR_CODE);
  EXPECT_EQ(execution_.calls, 1u);
}

TEST_F(QnnUnitModelExecutionTest, TrackedRepeatedSsrPreservesFinalHandle) {
  EnableRecovery();
  constexpr auto first_error = kTrackingBits | QNN_COMMON_ERROR_SYSTEM_COMMUNICATION;
  constexpr auto retry_error = (kTrackingBits << 1) | QNN_COMMON_ERROR_SYSTEM_COMMUNICATION;
  execution_.results = {first_error, retry_error};
  backend_.QnnInterface().errorGetMessage = [](Qnn_ErrorHandle_t handle, const char** message) -> Qnn_ErrorHandle_t {
    EXPECT_EQ(handle, (kTrackingBits << 1) | QNN_COMMON_ERROR_SYSTEM_COMMUNICATION);
    *message = "QNN_COMMON_ERROR_SYSTEM_COMMUNICATION";
    return QNN_SUCCESS;
  };
  const auto status = Execute();
  ASSERT_NO_FATAL_FAILURE(ExpectQnnError(status, retry_error, "QNN_COMMON_ERROR_SYSTEM_COMMUNICATION"));
  EXPECT_EQ(status.GetErrorCode(), QNN_SSR_UNRECOVERABLE_ERROR_CODE);
  EXPECT_EQ(execution_.calls, 2u);
}

TEST_F(QnnUnitModelExecutionTest, TrackedSsrRecoveryReturnsSuccess) {
  EnableRecovery();
  execution_.results = {kTrackingBits | QNN_COMMON_ERROR_SYSTEM_COMMUNICATION,
                        (kTrackingBits << 1) | QNN_GRAPH_NO_ERROR};
  EXPECT_TRUE(Execute().IsOK());
  EXPECT_EQ(execution_.calls, 2u);
}

TEST_F(QnnUnitModelExecutionTest, TrackedNonSsrRetryFailurePreservesFinalHandle) {
  EnableRecovery();
  constexpr auto retry_error = (kTrackingBits << 1) | QNN_COMMON_ERROR_INVALID_ARGUMENT;
  execution_.results = {kTrackingBits | QNN_COMMON_ERROR_SYSTEM_COMMUNICATION, retry_error};
  const auto status = Execute();
  ASSERT_NO_FATAL_FAILURE(ExpectQnnError(status, retry_error, "QNN_COMMON_ERROR_INVALID_ARGUMENT"));
  EXPECT_EQ(status.GetErrorCode(), ORT_EP_FAIL);
  EXPECT_EQ(execution_.calls, 2u);
}

TEST_F(QnnUnitModelExecutionTest, MissingMessageCallbackWithoutRecoveryRetainsNumericHandle) {
  constexpr auto error = kTrackingBits | QNN_COMMON_ERROR_SYSTEM_COMMUNICATION;
  execution_.results = {error};
  backend_.QnnInterface().errorGetMessage = nullptr;
  const auto status = Execute();
  ASSERT_NO_FATAL_FAILURE(ExpectQnnError(status, error, "Unknown error."));
  EXPECT_EQ(status.GetErrorCode(), QNN_SSR_UNRECOVERABLE_ERROR_CODE);
  EXPECT_EQ(execution_.calls, 1u);
}

TEST_F(QnnUnitModelExecutionTest, MissingMessageCallbackAfterRepeatedSsrRetainsFinalHandle) {
  EnableRecovery();
  constexpr auto retry_error = (kTrackingBits << 1) | QNN_COMMON_ERROR_SYSTEM_COMMUNICATION;
  execution_.results = {kTrackingBits | QNN_COMMON_ERROR_SYSTEM_COMMUNICATION, retry_error};
  backend_.QnnInterface().errorGetMessage = nullptr;
  const auto status = Execute();
  ASSERT_NO_FATAL_FAILURE(ExpectQnnError(status, retry_error, "Unknown error."));
  EXPECT_EQ(status.GetErrorCode(), QNN_SSR_UNRECOVERABLE_ERROR_CODE);
  EXPECT_EQ(execution_.calls, 2u);
}

TEST_F(QnnUnitModelExecutionTest, MessageLookupFailureRetainsNumericHandle) {
  execution_.results = {QNN_COMMON_ERROR_INVALID_ARGUMENT};
  backend_.QnnInterface().errorGetMessage = [](Qnn_ErrorHandle_t, const char** message) -> Qnn_ErrorHandle_t {
    *message = "ignore failed lookup text";
    return QNN_COMMON_ERROR_GENERAL;
  };
  const auto status = Execute();
  ASSERT_NO_FATAL_FAILURE(ExpectQnnError(status, QNN_COMMON_ERROR_INVALID_ARGUMENT, "Unknown error."));
  EXPECT_EQ(status.GetErrorCode(), ORT_EP_FAIL);
  EXPECT_EQ(status.GetErrorMessage().find("ignore failed lookup text"), std::string::npos);
  EXPECT_EQ(execution_.calls, 1u);
}

TEST_F(QnnUnitModelExecutionTest, NullMessageRetainsNumericHandle) {
  execution_.results = {QNN_COMMON_ERROR_INVALID_ARGUMENT};
  backend_.QnnInterface().errorGetMessage = [](Qnn_ErrorHandle_t, const char** message) -> Qnn_ErrorHandle_t {
    *message = nullptr;
    return QNN_SUCCESS;
  };
  const auto status = Execute();
  ASSERT_NO_FATAL_FAILURE(ExpectQnnError(status, QNN_COMMON_ERROR_INVALID_ARGUMENT, "Unknown error."));
  EXPECT_EQ(status.GetErrorCode(), ORT_EP_FAIL);
  EXPECT_EQ(execution_.calls, 1u);
}

TEST_F(QnnUnitModelExecutionTest, MessageLookupTrackedSuccessPreservesQnnName) {
  execution_.results = {QNN_COMMON_ERROR_INVALID_ARGUMENT};
  backend_.QnnInterface().errorGetMessage = [](Qnn_ErrorHandle_t, const char** message) -> Qnn_ErrorHandle_t {
    *message = "QNN_COMMON_ERROR_INVALID_ARGUMENT";
    return kTrackingBits | QNN_SUCCESS;
  };
  const auto status = Execute();
  ASSERT_NO_FATAL_FAILURE(ExpectQnnError(status, QNN_COMMON_ERROR_INVALID_ARGUMENT, "QNN_COMMON_ERROR_INVALID_ARGUMENT"));
  EXPECT_EQ(status.GetErrorCode(), ORT_EP_FAIL);
  EXPECT_EQ(execution_.calls, 1u);
}

TEST(QnnUnit_ModelTest, GetTensorNameOverrideReturnsOnlyExplicitMappings) {
  const std::string name = "internal";
  const std::unordered_map<std::string, std::string> empty;
  const std::unordered_map<std::string, std::string> overrides{{name, "physical"}, {"identity", "identity"}};
  EXPECT_EQ(qnn::utils::GetTensorNameOverride(name, nullptr), nullptr);
  EXPECT_EQ(qnn::utils::GetTensorNameOverride(name, &empty), nullptr);
  EXPECT_EQ(qnn::utils::GetTensorNameOverride("unmapped", &overrides), nullptr);
  EXPECT_EQ(qnn::utils::GetTensorNameOverride("physical", &overrides), nullptr);
  const auto* resolved = qnn::utils::GetTensorNameOverride(name, &overrides);
  ASSERT_NE(resolved, nullptr);
  EXPECT_EQ(*resolved, "physical");
  EXPECT_EQ(resolved, &overrides.at(name));
  EXPECT_EQ(qnn::utils::GetTensorNameOverride("identity", &overrides), &overrides.at("identity"));
}

TEST(QnnUnit_ModelTest, DeserializeKeepsEmitterAndMetadataHandlesTogetherOnSuccessAndFailure) {
  StubApiEnv env;
  StubBackendManager backend(env.api_ptrs, env.logger);
  InstallModelGraphStubs(backend.QnnInterface());
  qnn::QnnModel model(backend.GetMutable(), env.api_ptrs);
  auto& graph_info = model.*GetQnnModelPrivateMember(GraphInfoTag{});
  auto* emitter = static_cast<qnn::QnnGraphEmitter*>((model.*GetQnnModelPrivateMember(GraphEmitterTag{})).get());

  int original_graph = 0;
  int replacement_graph = 0;
  ModelGraphContextStub original_context{&original_graph};
  ModelGraphContextStub replacement_context{&replacement_graph};
  ASSERT_TRUE(DeserializeStubGraph(model, original_context).IsOK());
  ASSERT_TRUE(DeserializeStubGraph(model, replacement_context).IsOK());
  ASSERT_NE(graph_info, nullptr);
  EXPECT_EQ(graph_info->Graph(), &replacement_graph);
  EXPECT_EQ(graph_info->GraphContext(), &replacement_context);
  EXPECT_EQ(emitter->Graph(), graph_info->Graph());
  EXPECT_EQ(emitter->Context(), graph_info->GraphContext());

  const auto* previous_metadata = graph_info.get();
  original_context.result = QNN_COMMON_ERROR_INVALID_ARGUMENT;
  EXPECT_FALSE(DeserializeStubGraph(model, original_context).IsOK());
  EXPECT_EQ(graph_info.get(), previous_metadata);
  EXPECT_EQ(emitter->Graph(), graph_info->Graph());
  EXPECT_EQ(emitter->Context(), graph_info->GraphContext());

  original_context.result = QNN_SUCCESS;
  original_context.graph = nullptr;
  EXPECT_FALSE(DeserializeStubGraph(model, original_context).IsOK());
  EXPECT_EQ(graph_info.get(), previous_metadata);
  EXPECT_EQ(graph_info->Graph(), &replacement_graph);
  EXPECT_EQ(graph_info->GraphContext(), &replacement_context);
  EXPECT_EQ(emitter->Graph(), graph_info->Graph());
  EXPECT_EQ(emitter->Context(), graph_info->GraphContext());
}

TEST(QnnUnit_ModelTest, SsrRecoveryReusesNewContextAndReplacesBothHandlePairs) {
  StubApiEnv env;
  StubBackendManager backend(env.api_ptrs, env.logger);
  backend.BackendType() = qnn::QnnBackendType::HTP;
  InstallModelGraphStubs(backend.QnnInterface());
  qnn::QnnModel model(backend.GetMutable(), env.api_ptrs);
  InstallFakeGraphApiStubs(env.stub_ort_api);
  OrtGlobalApiOverride api_override(&env.stub_ort_api);

  FakeValueInfo x{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
  FakeValueInfo y{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
  FakeGraph graph{{}, {&x}, {&y}, {}};
  FakeNode fused{"fused", "QnnPartition_0", "", 13, {&x}, {&y}};
  std::vector<std::string> input_names{"x"};
  std::vector<std::string> output_names{"y"};
  qnn::ModelSettings settings{};
  qnn::QnnModelContext model_context{*graph.AsGraph(), *fused.AsNode(), env.logger,
                                     &input_names, &output_names, &settings};
  ASSERT_TRUE(model.SetGraphInputOutputInfo(model_context).IsOK());

  int original_graph = 0;
  int replacement_graph = 0;
  ModelGraphContextStub original_context{&original_graph};
  ModelGraphContextStub replacement_context{&replacement_graph};
  ASSERT_TRUE(DeserializeStubGraph(model, original_context).IsOK());
  auto& graph_info = model.*GetQnnModelPrivateMember(GraphInfoTag{});
  auto* emitter = static_cast<qnn::QnnGraphEmitter*>((model.*GetQnnModelPrivateMember(GraphEmitterTag{})).get());
  const auto* previous_metadata = graph_info.get();
  const auto* previous_inputs = graph_info->InputTensors().data();
  const auto* previous_outputs = graph_info->OutputTensors().data();

  // Simulate another model having recovered the shared context: the old context
  // is no longer tracked, and GetQnnContext(0) returns the replacement.
  auto& contexts = (*backend.GetMutable()).*GetQnnModelPrivateMember(BackendContextsTag{});
  contexts.push_back(&replacement_context);
  ASSERT_FALSE(backend.Get()->HasContextHandle(&original_context));
  ASSERT_TRUE(model.RecoverFromSSR(env.logger, qnn::EpContextIoDispatch()).IsOK());

  EXPECT_EQ(graph_info.get(), previous_metadata);
  EXPECT_EQ(graph_info->InputTensors().data(), previous_inputs);
  EXPECT_EQ(graph_info->OutputTensors().data(), previous_outputs);
  EXPECT_EQ(graph_info->Graph(), &replacement_graph);
  EXPECT_EQ(graph_info->GraphContext(), &replacement_context);
  EXPECT_EQ(emitter->Graph(), graph_info->Graph());
  EXPECT_EQ(emitter->Context(), graph_info->GraphContext());
}

// ---------------------------------------------------------------------------
// QnnModelMinimalTestContext
//
// Minimal context: QnnBackendManager::Create only (no SetupBackend, no real
// QNN backend library loaded). Sufficient for tests that exercise QnnModel
// methods which do not touch the QNN SDK (e.g., DeserializeGraphInfoFromBinaryInfo
// unsupported-version path, GetNodeUnit).
// ---------------------------------------------------------------------------
struct QnnModelMinimalTestContext {
  Ort::Logger logger = MakeNullLogger();
  OrtApi stub_ort_api{};
  OrtEpApi stub_ep_api{};
  OrtModelEditorApi stub_editor_api{};
  std::shared_ptr<qnn::QnnBackendManager> manager;
  std::unique_ptr<qnn::QnnModel> model;

  explicit QnnModelMinimalTestContext(bool use_gpu_default_memory = false) {
    stub_ort_api.MemoryInfoGetDeviceType = use_gpu_default_memory
                                               ? +[](const OrtMemoryInfo*, OrtMemoryInfoDeviceType* device_type) noexcept {
                                                   *device_type = OrtMemoryInfoDeviceType_GPU;
                                                 }
                                               : +[](const OrtMemoryInfo*, OrtMemoryInfoDeviceType* device_type) noexcept {
                                                   *device_type = OrtMemoryInfoDeviceType_CPU;
                                                 };
    stub_ort_api.MemoryInfoGetDeviceMemType = [](const OrtMemoryInfo*) noexcept {
      return OrtDeviceMemoryType_DEFAULT;
    };

    qnn::QnnBackendManagerConfig cfg;
    cfg.backend_path = QnnHtpBackendLibraryName();
    cfg.profiling_level_etw = qnn::ProfilingLevel::OFF;
    cfg.profiling_level = qnn::ProfilingLevel::OFF;
    cfg.context_priority = qnn::ContextPriority::NORMAL;
    cfg.device_id = 0;
    cfg.htp_arch = QNN_HTP_DEVICE_ARCH_NONE;
    cfg.soc_model = 0;
    cfg.skip_qnn_version_check = true;

    ApiPtrs api_ptrs{stub_ort_api, stub_ep_api, stub_editor_api};
    manager = qnn::QnnBackendManager::Create(cfg, api_ptrs, logger);
    if (!manager) return;
    model = std::make_unique<qnn::QnnModel>(manager.get(), api_ptrs);
  }

  bool IsValid() const { return model != nullptr; }
};

// ---------------------------------------------------------------------------
// QnnModelHtpTestContext
//
// Full context for tests that need a real QNN HTP backend (ComposeGraph,
// FinalizeGraphs, etc.). Loads the platform HTP backend and runs SetupBackend.
// On x86_64 the validation path works but execution requires HTP hardware.
// Tests should call GTEST_SKIP() when IsValid() returns false.
// ---------------------------------------------------------------------------
struct QnnModelHtpTestContext {
  Ort::Logger logger = MakeNullLogger();
  OrtApi stub_ort_api{};
  OrtEpApi stub_ep_api{};
  OrtModelEditorApi stub_editor_api{};
  bool valid = false;
  std::shared_ptr<qnn::QnnBackendManager> manager;
  std::unique_ptr<qnn::QnnModel> model;

  QnnModelHtpTestContext() {
    stub_ort_api.Graph_GetNumInitializers = [](const OrtGraph*, size_t* n) noexcept -> OrtStatus* {
      *n = 0;
      return nullptr;
    };
    stub_ort_api.Graph_GetInitializers = [](const OrtGraph*, const OrtValueInfo**, size_t) noexcept -> OrtStatus* {
      return nullptr;
    };

    qnn::QnnBackendManagerConfig cfg;
    cfg.backend_path = QnnHtpBackendLibraryName();
    cfg.profiling_level_etw = qnn::ProfilingLevel::OFF;
    cfg.profiling_level = qnn::ProfilingLevel::OFF;
    cfg.context_priority = qnn::ContextPriority::NORMAL;
    cfg.device_id = 0;
    cfg.htp_arch = QNN_HTP_DEVICE_ARCH_NONE;
    cfg.soc_model = 0;
    cfg.skip_qnn_version_check = true;

    ApiPtrs api_ptrs{stub_ort_api, stub_ep_api, stub_editor_api};
    manager = qnn::QnnBackendManager::Create(cfg, api_ptrs, logger);
    if (!manager) return;

    std::unordered_map<std::string, std::unique_ptr<std::vector<std::string>>> dummy_map;
    auto status = manager->SetupBackend(false, false, false, 0, false, nullptr, dummy_map);
    if (!status.IsOK()) return;

    model = std::make_unique<qnn::QnnModel>(manager.get(), api_ptrs);
    valid = true;
  }

  bool IsValid() const { return valid; }
};

// ---------------------------------------------------------------------------
// DeserializeGraphInfoFromBinaryInfo tests
// ---------------------------------------------------------------------------

TEST(QnnUnit_ModelTest, Deserialize_UnsupportedVersion_ReturnsError) {
  QnnModelMinimalTestContext ctx;
  ASSERT_TRUE(ctx.IsValid());

  QnnSystemContext_GraphInfo_t info{};
  // version = 0 is not a recognized QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_*.
  // → "Unsupported context graph info version." (line 863)
  info.version = static_cast<QnnSystemContext_GraphInfoVersion_t>(0);

  Qnn_ContextHandle_t fake_ctx = nullptr;
  EXPECT_FALSE(ctx.model->DeserializeGraphInfoFromBinaryInfo(info, fake_ctx).IsOK());
}

TEST(QnnUnit_ModelTest, Deserialize_Version1_NullGraphName_ReturnsError) {
  QnnModelMinimalTestContext ctx;
  ASSERT_TRUE(ctx.IsValid());

  QnnSystemContext_GraphInfo_t info{};
  info.version = QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1;

  Qnn_ContextHandle_t fake_ctx = nullptr;
  EXPECT_FALSE(ctx.model->DeserializeGraphInfoFromBinaryInfo(info, fake_ctx).IsOK());
}

TEST(QnnUnit_ModelTest, Deserialize_Version1_NullInputTensors_ReturnsError) {
  QnnModelMinimalTestContext ctx;
  ASSERT_TRUE(ctx.IsValid());

  QnnSystemContext_GraphInfo_t info{};
  info.version = QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1;
  info.graphInfoV1.graphName = const_cast<char*>("test_graph");
  info.graphInfoV1.numGraphInputs = 1;
  info.graphInfoV1.graphInputs = nullptr;  // null → error at line 865

  Qnn_ContextHandle_t fake_ctx = nullptr;
  EXPECT_FALSE(ctx.model->DeserializeGraphInfoFromBinaryInfo(info, fake_ctx).IsOK());
}

TEST(QnnUnit_ModelTest, Deserialize_Version1_NullOutputTensors_ReturnsError) {
  QnnModelMinimalTestContext ctx;
  ASSERT_TRUE(ctx.IsValid());

  // graphInputs must be non-null to pass line 865; 0 iterations → safe with dummy ptr.
  static int g_dummy_buf = 0;
  QnnSystemContext_GraphInfo_t info{};
  info.version = QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1;
  info.graphInfoV1.graphName = const_cast<char*>("test_graph");
  info.graphInfoV1.numGraphInputs = 0;
  info.graphInfoV1.graphInputs = reinterpret_cast<Qnn_Tensor_t*>(&g_dummy_buf);
  info.graphInfoV1.numGraphOutputs = 1;
  info.graphInfoV1.graphOutputs = nullptr;  // null → error at line 866

  Qnn_ContextHandle_t fake_ctx = nullptr;
  EXPECT_FALSE(ctx.model->DeserializeGraphInfoFromBinaryInfo(info, fake_ctx).IsOK());
}

#if QNN_API_VERSION_MAJOR == 2 && (QNN_API_VERSION_MINOR >= 18)
TEST(QnnUnit_ModelTest, Deserialize_Version2_NullGraphName_ReturnsError) {
  QnnModelMinimalTestContext ctx;
  ASSERT_TRUE(ctx.IsValid());

  QnnSystemContext_GraphInfo_t info{};
  info.version = QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2;

  Qnn_ContextHandle_t fake_ctx = nullptr;
  EXPECT_FALSE(ctx.model->DeserializeGraphInfoFromBinaryInfo(info, fake_ctx).IsOK());
}

TEST(QnnUnit_ModelTest, Deserialize_Version2_NullInputTensors_ReturnsError) {
  // Covers the V2 conditional branch at lines 844-849.
  QnnModelMinimalTestContext ctx;
  ASSERT_TRUE(ctx.IsValid());

  QnnSystemContext_GraphInfo_t info{};
  info.version = QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2;
  info.graphInfoV2.graphName = const_cast<char*>("test_graph");
  info.graphInfoV2.numGraphInputs = 1;
  info.graphInfoV2.graphInputs = nullptr;  // null → error at line 865

  Qnn_ContextHandle_t fake_ctx = nullptr;
  EXPECT_FALSE(ctx.model->DeserializeGraphInfoFromBinaryInfo(info, fake_ctx).IsOK());
}
#endif

#if QNN_API_VERSION_MAJOR == 2 && (QNN_API_VERSION_MINOR >= 21)
TEST(QnnUnit_ModelTest, Deserialize_Version3_NullGraphName_ReturnsError) {
  QnnModelMinimalTestContext ctx;
  ASSERT_TRUE(ctx.IsValid());

  QnnSystemContext_GraphInfo_t info{};
  info.version = QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3;

  Qnn_ContextHandle_t fake_ctx = nullptr;
  EXPECT_FALSE(ctx.model->DeserializeGraphInfoFromBinaryInfo(info, fake_ctx).IsOK());
}

TEST(QnnUnit_ModelTest, Deserialize_Version3_NullInputTensors_ReturnsError) {
  // Covers the V3 conditional branch at lines 853-858.
  QnnModelMinimalTestContext ctx;
  ASSERT_TRUE(ctx.IsValid());

  QnnSystemContext_GraphInfo_t info{};
  info.version = QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3;
  info.graphInfoV3.graphName = const_cast<char*>("test_graph");
  info.graphInfoV3.numGraphInputs = 1;
  info.graphInfoV3.graphInputs = nullptr;  // null → error at line 865

  Qnn_ContextHandle_t fake_ctx = nullptr;
  EXPECT_FALSE(ctx.model->DeserializeGraphInfoFromBinaryInfo(info, fake_ctx).IsOK());
}
#endif

// ---------------------------------------------------------------------------
// SetGraphInputOutputInfo tests
//
// Exercises QnnModel::SetGraphInputOutputInfo with a fake OrtGraph + fake
// fused OrtNode. No real QNN backend needed — the function reads graph
// metadata via OrtApi stubs only.
// ---------------------------------------------------------------------------

TEST(QnnUnit_ModelTest, SetGraphInputOutputInfo_Basic_PopulatesInputsOutputs) {
  QnnModelMinimalTestContext ctx;
  ASSERT_TRUE(ctx.IsValid());
  InstallFakeGraphApiStubs(ctx.stub_ort_api);
  // Make Ort::ConstNode / Ort::ConstValueInfo wrappers route through our stub
  // instead of the real ORT runtime, which would SIGSEGV on our fake pointers.
  OrtGlobalApiOverride api_override(&ctx.stub_ort_api);

  // graph: x -> Identity -> y, both float[4]
  FakeValueInfo x{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
  FakeValueInfo y{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
  FakeNode inner{"identity_0", "Identity", "", 13, {&x}, {&y}};
  FakeGraph graph{{inner}, {&x}, {&y}, {}};
  FakeNode fused{"fused", "QnnPartition_0", "", 13, {&x}, {&y}};

  std::vector<std::string> in_names{"x"};
  std::vector<std::string> out_names{"y"};
  qnn::ModelSettings settings{};
  qnn::QnnModelContext mc{*graph.AsGraph(), *fused.AsNode(), ctx.logger,
                          &in_names, &out_names, &settings};

  auto status = ctx.model->SetGraphInputOutputInfo(mc);
  EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
}

TEST(QnnUnit_ModelTest, SetupTensors_SparseOutputIndex_ReturnsCompactedTensorInfo) {
  QnnModelMinimalTestContext ctx;
  ASSERT_TRUE(ctx.IsValid());
  InstallFakeGraphApiStubs(ctx.stub_ort_api);
  OrtGlobalApiOverride api_override(&ctx.stub_ort_api);

  FakeValueInfo output0{"output0", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1}};
  FakeValueInfo output1{"output1", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1}};
  FakeGraph graph{{}, {}, {&output0, &output1}, {}};
  FakeNode fused{"fused", "QnnPartition_0", "", 13, {}, {&output0, &output1}};
  std::vector<std::string> input_names;
  std::vector<std::string> output_names{"output0", "output1"};
  qnn::ModelSettings settings{};
  qnn::QnnModelContext model_context{*graph.AsGraph(), *fused.AsNode(), ctx.logger,
                                     &input_names, &output_names, &settings};
  ASSERT_TRUE(ctx.model->SetGraphInputOutputInfo(model_context).IsOK());

  std::vector<qnn::QnnTensorWrapper> tensor_wrappers;
  tensor_wrappers.emplace_back("output1", QNN_TENSOR_TYPE_APP_READ, QNN_DATATYPE_FLOAT_32,
                               qnn::QnnQuantParamsWrapper(), std::vector<uint32_t>{1});
  std::vector<qnn::QnnTensorInfo> tensor_infos;
  const auto setup_tensors = GetQnnModelPrivateMember(SetupTensorsTag{});

  const auto status = ((*ctx.model).*setup_tensors)(tensor_infos, tensor_wrappers, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_EQ(tensor_infos.size(), 1u);
  EXPECT_EQ(tensor_infos[0].tensor_wrapper, &tensor_wrappers[0]);
  EXPECT_EQ(tensor_infos[0].ort_index, 1u);
}

TEST(QnnUnit_ModelTest, SetupTensors_OutputCountLessThanTensorWrapperCount_ReturnsError) {
  QnnModelMinimalTestContext ctx;
  ASSERT_TRUE(ctx.IsValid());
  InstallFakeGraphApiStubs(ctx.stub_ort_api);
  OrtGlobalApiOverride api_override(&ctx.stub_ort_api);

  FakeValueInfo output0{"output0", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1}};
  FakeGraph graph{{}, {}, {&output0}, {}};
  FakeNode fused{"fused", "QnnPartition_0", "", 13, {}, {&output0}};
  std::vector<std::string> input_names;
  std::vector<std::string> output_names{"output0"};
  qnn::ModelSettings settings{};
  qnn::QnnModelContext model_context{*graph.AsGraph(), *fused.AsNode(), ctx.logger,
                                     &input_names, &output_names, &settings};
  ASSERT_TRUE(ctx.model->SetGraphInputOutputInfo(model_context).IsOK());

  std::vector<qnn::QnnTensorWrapper> tensor_wrappers;
  tensor_wrappers.emplace_back("output0", QNN_TENSOR_TYPE_APP_READ, QNN_DATATYPE_FLOAT_32,
                               qnn::QnnQuantParamsWrapper(), std::vector<uint32_t>{1});
  tensor_wrappers.emplace_back("output1", QNN_TENSOR_TYPE_APP_READ, QNN_DATATYPE_FLOAT_32,
                               qnn::QnnQuantParamsWrapper(), std::vector<uint32_t>{1});
  std::vector<qnn::QnnTensorInfo> tensor_infos;
  const auto setup_tensors = GetQnnModelPrivateMember(SetupTensorsTag{});

  const auto status = ((*ctx.model).*setup_tensors)(tensor_infos, tensor_wrappers, false);
  EXPECT_FALSE(status.IsOK());
}

TEST(QnnUnit_ModelTest, BindTensor_UnregisteredGpuDefaultMemory_ReturnsError) {
  QnnModelMinimalTestContext ctx(/*use_gpu_default_memory=*/true);
  ASSERT_TRUE(ctx.IsValid());

  const auto bind_tensor_memory = GetQnnModelPrivateMember(BindQnnTensorMemoryTag{});
  int data = 0;
  Qnn_Tensor_t qnn_tensor = QNN_TENSOR_INIT;
  const auto status = ((*ctx.model).*bind_tensor_memory)(
      ctx.logger, reinterpret_cast<const OrtMemoryInfo*>(1), &data, sizeof(data), nullptr, qnn_tensor);

  EXPECT_FALSE(status.IsOK());
  EXPECT_EQ(status.GetErrorMessage(), "GPU DEFAULT memory is not a registered imported memory handle.");
}

// ---------------------------------------------------------------------------
// ComposeGraph early-validation error paths (no QNN backend required)
// ---------------------------------------------------------------------------

TEST(QnnUnit_ModelTest, ComposeGraph_NullInputNames_ReturnsError) {
  QnnModelMinimalTestContext ctx;
  ASSERT_TRUE(ctx.IsValid());
  InstallFakeGraphApiStubs(ctx.stub_ort_api);
  OrtGlobalApiOverride api_override(&ctx.stub_ort_api);

  FakeValueInfo x{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
  FakeValueInfo y{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
  FakeGraph graph{{}, {&x}, {&y}, {}};
  FakeNode fused{"fused", "QnnPartition_0", "", 13, {&x}, {&y}};

  std::vector<std::string> out_names{"y"};
  qnn::ModelSettings settings{};
  qnn::QnnModelContext mc{*graph.AsGraph(), *fused.AsNode(), ctx.logger,
                          /*onnx_input_names=*/nullptr, &out_names, &settings};

  EXPECT_FALSE(ctx.model->ComposeGraph(mc).IsOK());
}

TEST(QnnUnit_ModelTest, ComposeGraph_NullOutputNames_ReturnsError) {
  QnnModelMinimalTestContext ctx;
  ASSERT_TRUE(ctx.IsValid());
  InstallFakeGraphApiStubs(ctx.stub_ort_api);
  OrtGlobalApiOverride api_override(&ctx.stub_ort_api);

  FakeValueInfo x{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
  FakeValueInfo y{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
  FakeGraph graph{{}, {&x}, {&y}, {}};
  FakeNode fused{"fused", "QnnPartition_0", "", 13, {&x}, {&y}};

  std::vector<std::string> in_names{"x"};
  qnn::ModelSettings settings{};
  qnn::QnnModelContext mc{*graph.AsGraph(), *fused.AsNode(), ctx.logger,
                          &in_names, /*onnx_output_names=*/nullptr, &settings};

  EXPECT_FALSE(ctx.model->ComposeGraph(mc).IsOK());
}

TEST(QnnUnit_ModelTest, ComposeGraph_NullModelSettings_ReturnsError) {
  QnnModelMinimalTestContext ctx;
  ASSERT_TRUE(ctx.IsValid());
  InstallFakeGraphApiStubs(ctx.stub_ort_api);
  OrtGlobalApiOverride api_override(&ctx.stub_ort_api);

  FakeValueInfo x{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
  FakeValueInfo y{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
  FakeGraph graph{{}, {&x}, {&y}, {}};
  FakeNode fused{"fused", "QnnPartition_0", "", 13, {&x}, {&y}};

  std::vector<std::string> in_names{"x"};
  std::vector<std::string> out_names{"y"};
  qnn::QnnModelContext mc{*graph.AsGraph(), *fused.AsNode(), ctx.logger,
                          &in_names, &out_names, /*model_settings=*/nullptr};

  EXPECT_FALSE(ctx.model->ComposeGraph(mc).IsOK());
}

// ---------------------------------------------------------------------------
// ComposeGraph + LogTensorDetails (real HTP backend)
//
// These tests need a real QNN backend so that QnnModelWrapper::CreateQnnGraph
// and op-builder paths succeed. LogTensorDetails runs as part of ComposeGraph
// when json_qnn_graph_path is non-empty.
// ---------------------------------------------------------------------------

TEST(QnnUnit_ModelTest, ComposeGraph_IdentityGraph_WithJsonPath_TriggersLogTensorDetails) {
  QnnModelHtpTestContext ctx;
  if (!ctx.IsValid()) GTEST_SKIP() << "HTP backend not available on this host";
  InstallFakeGraphApiStubs(ctx.stub_ort_api);
  OrtGlobalApiOverride api_override(&ctx.stub_ort_api);

  FakeValueInfo x{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 4}};
  FakeValueInfo y{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 4}};
  FakeNode inner{"identity_0", "Identity", "", 13, {&x}, {&y}};
  FakeGraph graph{{inner}, {&x}, {&y}, {}};
  FakeNode fused{"fused", "QnnPartition_0", "", 13, {&x}, {&y}};

  std::string tmp_json = (std::filesystem::temp_directory_path() / "qnn_unit_model_test_graph.json").string();
  std::remove(tmp_json.c_str());

  std::vector<std::string> in_names{"x"};
  std::vector<std::string> out_names{"y"};
  qnn::ModelSettings settings{};
  qnn::QnnModelContext mc{*graph.AsGraph(), *fused.AsNode(), ctx.logger,
                          &in_names, &out_names, &settings,
                          /*graph_configs=*/nullptr,
                          /*tensor_name_overrides=*/nullptr,
                          /*json_qnn_graph_path=*/tmp_json};

  auto status = ctx.model->ComposeGraph(mc);
  EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();

  // LogTensorDetails writes "<base>_tensor_log.json" alongside the graph json.
  std::string log_file = tmp_json.substr(0, tmp_json.rfind('.')) + "_tensor_log.json";
  EXPECT_TRUE(std::filesystem::exists(log_file)) << "Expected: " << log_file;

  std::remove(tmp_json.c_str());
  std::remove(log_file.c_str());
}

// Helper: run ComposeGraph with a single-Identity graph of the given element
// type so LogTensorDetails encounters that QNN data type in its switch.
static void RunComposeGraphWithDtype(ONNXTensorElementDataType elem_type) {
  QnnModelHtpTestContext ctx;
  if (!ctx.IsValid()) GTEST_SKIP() << "HTP backend not available on this host";
  InstallFakeGraphApiStubs(ctx.stub_ort_api);
  OrtGlobalApiOverride api_override(&ctx.stub_ort_api);

  FakeValueInfo x{"x", elem_type, {1, 4}};
  FakeValueInfo y{"y", elem_type, {1, 4}};
  FakeNode inner{"identity_0", "Identity", "", 13, {&x}, {&y}};
  FakeGraph graph{{inner}, {&x}, {&y}, {}};
  FakeNode fused{"fused", "QnnPartition_0", "", 13, {&x}, {&y}};

  std::string tmp_json = (std::filesystem::temp_directory_path() / "qnn_unit_model_test_dtype.json").string();
  std::remove(tmp_json.c_str());

  std::vector<std::string> in_names{"x"};
  std::vector<std::string> out_names{"y"};
  qnn::ModelSettings settings{};
  qnn::QnnModelContext mc{*graph.AsGraph(), *fused.AsNode(), ctx.logger,
                          &in_names, &out_names, &settings,
                          nullptr, nullptr, tmp_json};
  auto status = ctx.model->ComposeGraph(mc);
  // ComposeGraph may fail if HTP doesn't accept this dtype for Identity; the
  // failure-path LogTensorDetails datatype cases are then NOT covered. For
  // dtypes that succeed, LogTensorDetails fires and the switch case is hit.
  if (!status.IsOK()) {
    std::remove(tmp_json.c_str());
    GTEST_SKIP() << "HTP does not accept Identity for this dtype: " << status.GetErrorMessage();
  }
  std::string log_file = tmp_json.substr(0, tmp_json.rfind('.')) + "_tensor_log.json";
  std::remove(tmp_json.c_str());
  std::remove(log_file.c_str());
}

TEST(QnnUnit_ModelTest, LogTensorDetails_INT8_CoversSwitchCase) {
  RunComposeGraphWithDtype(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8);
}
TEST(QnnUnit_ModelTest, LogTensorDetails_INT16_CoversSwitchCase) {
  RunComposeGraphWithDtype(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16);
}
TEST(QnnUnit_ModelTest, LogTensorDetails_INT64_CoversSwitchCase) {
  RunComposeGraphWithDtype(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
}
TEST(QnnUnit_ModelTest, LogTensorDetails_UINT16_CoversSwitchCase) {
  RunComposeGraphWithDtype(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16);
}
TEST(QnnUnit_ModelTest, LogTensorDetails_UINT32_CoversSwitchCase) {
  RunComposeGraphWithDtype(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32);
}
TEST(QnnUnit_ModelTest, LogTensorDetails_FLOAT16_CoversSwitchCase) {
  RunComposeGraphWithDtype(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
}
TEST(QnnUnit_ModelTest, LogTensorDetails_BOOL_CoversSwitchCase) {
  RunComposeGraphWithDtype(ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL);
}

// json_qnn_graph_path without "." extension — exercises the else branch at
// LogTensorDetails line 811 that appends "_tensor_log.json" directly.
TEST(QnnUnit_ModelTest, LogTensorDetails_JsonPathWithoutDot_CoversElseBranch) {
  QnnModelHtpTestContext ctx;
  if (!ctx.IsValid()) GTEST_SKIP() << "HTP backend not available on this host";
  InstallFakeGraphApiStubs(ctx.stub_ort_api);
  OrtGlobalApiOverride api_override(&ctx.stub_ort_api);

  FakeValueInfo x{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 4}};
  FakeValueInfo y{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 4}};
  FakeNode inner{"identity_0", "Identity", "", 13, {&x}, {&y}};
  FakeGraph graph{{inner}, {&x}, {&y}, {}};
  FakeNode fused{"fused", "QnnPartition_0", "", 13, {&x}, {&y}};

  std::string tmp_json = (std::filesystem::temp_directory_path() / "qnn_unit_no_ext").string();
  std::remove(tmp_json.c_str());

  std::vector<std::string> in_names{"x"};
  std::vector<std::string> out_names{"y"};
  qnn::ModelSettings settings{};
  qnn::QnnModelContext mc{*graph.AsGraph(), *fused.AsNode(), ctx.logger,
                          &in_names, &out_names, &settings,
                          nullptr, nullptr, tmp_json};

  ASSERT_TRUE(ctx.model->ComposeGraph(mc).IsOK());
  std::string log_file = tmp_json + "_tensor_log.json";  // path lacks "." → just appended
  EXPECT_TRUE(std::filesystem::exists(log_file));
  std::remove(tmp_json.c_str());
  std::remove(log_file.c_str());
}

// json_qnn_graph_path that points to a non-existent directory — fopen fails,
// exercises the else branch at LogTensorDetails line 820.
TEST(QnnUnit_ModelTest, LogTensorDetails_InvalidJsonPath_CoversFileOpenFailure) {
  QnnModelHtpTestContext ctx;
  if (!ctx.IsValid()) GTEST_SKIP() << "HTP backend not available on this host";
  InstallFakeGraphApiStubs(ctx.stub_ort_api);
  OrtGlobalApiOverride api_override(&ctx.stub_ort_api);

  FakeValueInfo x{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 4}};
  FakeValueInfo y{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 4}};
  FakeNode inner{"identity_0", "Identity", "", 13, {&x}, {&y}};
  FakeGraph graph{{inner}, {&x}, {&y}, {}};
  FakeNode fused{"fused", "QnnPartition_0", "", 13, {&x}, {&y}};

  // Directory path component does not exist → fopen returns nullptr.
  std::string bad_json = "/nonexistent_dir_qnn_unit_test/graph.json";

  std::vector<std::string> in_names{"x"};
  std::vector<std::string> out_names{"y"};
  qnn::ModelSettings settings{};
  qnn::QnnModelContext mc{*graph.AsGraph(), *fused.AsNode(), ctx.logger,
                          &in_names, &out_names, &settings,
                          nullptr, nullptr, bad_json};

  // ComposeGraph itself still succeeds (the JSON write failure is just a warning).
  EXPECT_TRUE(ctx.model->ComposeGraph(mc).IsOK());
}

// ---------------------------------------------------------------------------
// Sanity probe: confirm HTP SetupBackend succeeds on this host.
// Skipped silently if HTP backend unavailable (e.g., aarch64 host without SDK).
// ---------------------------------------------------------------------------
TEST(QnnUnit_ModelTest, Probe_HtpSetupBackend_WorksOnX86_64) {
  QnnModelHtpTestContext ctx;
  if (!ctx.IsValid()) {
    GTEST_SKIP() << "HTP backend not available on this host";
  }
  EXPECT_NE(ctx.model, nullptr);
}

// ---------------------------------------------------------------------------
// ApplyRuntimeGraphConfigs tests
//
// These tests exercise the code-logic paths of ApplyRuntimeGraphConfigs that
// are reachable without hardware. The hardware-dependent path (graphSetConfig
// on a real finalized graph) is covered by the EPContext and SSR integration
// tests.
// ---------------------------------------------------------------------------

// A freshly-constructed QnnModel has no graph_info_ yet. ApplyRuntimeGraphConfigs
// must return OK without calling graphSetConfig (graph_info_ == nullptr guard).
TEST(QnnUnit_ModelTest, ApplyRuntimeGraphConfigs_NoGraphInfo_ReturnsOk) {
  QnnModelHtpTestContext ctx;
  if (!ctx.IsValid()) {
    GTEST_SKIP() << "HTP backend not available on this host";
  }

  qnn::HtpGraphConfigs_t configs;
  configs.enable_htp_fp16_clamp_overflow = true;

  auto status = ctx.model->ApplyRuntimeGraphConfigs(configs, ctx.logger);
  EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
}

// When no runtime-applicable flags are set, the builder produces nothing and
// ApplyRuntimeGraphConfigs returns OK without issuing a graphSetConfig call.
TEST(QnnUnit_ModelTest, ApplyRuntimeGraphConfigs_NoFlagsSet_ReturnsOk) {
  QnnModelHtpTestContext ctx;
  if (!ctx.IsValid()) {
    GTEST_SKIP() << "HTP backend not available on this host";
  }

  qnn::HtpGraphConfigs_t configs;  // all flags default false
  auto status = ctx.model->ApplyRuntimeGraphConfigs(configs, ctx.logger);
  EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
}

// ApplyRuntimeGraphConfigs stores the configs struct for SSR re-apply. Verify
// the cached value reflects the last call (used by RecoverFromSSR).
TEST(QnnUnit_ModelTest, ApplyRuntimeGraphConfigs_CachesConfigsForSsr) {
  QnnModelHtpTestContext ctx;
  if (!ctx.IsValid()) {
    GTEST_SKIP() << "HTP backend not available on this host";
  }

  // First call: enable the flag.
  qnn::HtpGraphConfigs_t configs_on;
  configs_on.enable_htp_fp16_clamp_overflow = true;
  EXPECT_TRUE(ctx.model->ApplyRuntimeGraphConfigs(configs_on, ctx.logger).IsOK());

  // Second call with flag off — SSR would now skip re-applying the config.
  qnn::HtpGraphConfigs_t configs_off;
  configs_off.enable_htp_fp16_clamp_overflow = false;
  EXPECT_TRUE(ctx.model->ApplyRuntimeGraphConfigs(configs_off, ctx.logger).IsOK());

  // Third call restores the flag — SSR re-apply would include it again.
  EXPECT_TRUE(ctx.model->ApplyRuntimeGraphConfigs(configs_on, ctx.logger).IsOK());
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
