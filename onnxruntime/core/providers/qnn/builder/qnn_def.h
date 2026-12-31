// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <climits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "QnnInterface.h"

#include "core/providers/qnn/runtime/interfaces/backend_types.h"
#include "core/providers/qnn/runtime/interfaces/graph_emitter_interface.h"
#include "core/providers/qnn/builder/qnn_quant_params_wrapper.h"
#include "core/providers/qnn/ort_api.h"

namespace onnxruntime {
namespace qnn {

#if QNN_API_VERSION_MAJOR > 2 || \
    (QNN_API_VERSION_MAJOR == 2 && (QNN_API_VERSION_MINOR >= 29))
#define QNN_SYSTEM_PROFILE_API_ENABLED
#endif

// HTP spill-fill metadata and multi-context group registration are available from QNN API 2.21
// (QAIRT 2.28). Keep this forward-compatible with future major API versions.
#if QNN_API_VERSION_MAJOR > 2 || \
    (QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 21)
#define QNN_HTP_SPILL_FILL_BUFFER_AVAILABLE
#endif

#if QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 37
#define QNN_SYSTEM_DLC_API_ENABLED
#endif  // QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 37

// HTP MatMul LUT is enabled on Windows and Linux x86_64.
// QNN_SDK_VERSION_MAJOR/MINOR are injected by CMake from the SDK version.
#if (defined(_WIN32) || (defined(__linux__) && defined(__x86_64__))) && \
    defined(QNN_SDK_VERSION_MAJOR) && defined(QNN_SDK_VERSION_MINOR) && \
    (QNN_SDK_VERSION_MAJOR > 2 || (QNN_SDK_VERSION_MAJOR == 2 && QNN_SDK_VERSION_MINOR >= 51))
#define ORT_QNN_HTP_MATMUL_LUT_SUPPORTED 1
#else
#define ORT_QNN_HTP_MATMUL_LUT_SUPPORTED 0
#endif

// Enable HTP context initialization acceleration on QAIRT SDK 2.47+ builds.
#if defined(QNN_SDK_VERSION_MAJOR) && defined(QNN_SDK_VERSION_MINOR) && \
    (QNN_SDK_VERSION_MAJOR > 2 || (QNN_SDK_VERSION_MAJOR == 2 && QNN_SDK_VERSION_MINOR >= 47))
#define QNN_HTP_CONTEXT_INIT_ACCELERATION_AVAILABLE
#endif

// HTP Graph Splitting (Graph Program Executor) requires QAIRT SDK 2.49+.
#if defined(QNN_SDK_VERSION_MAJOR) && defined(QNN_SDK_VERSION_MINOR) && \
    (QNN_SDK_VERSION_MAJOR > 2 || (QNN_SDK_VERSION_MAJOR == 2 && QNN_SDK_VERSION_MINOR >= 49))
#define QNN_HTP_GRAPH_SPLITTING_AVAILABLE
#endif

// HTP graph predication requires QNN API 2.38+ (QAIRT 2.49+).
#if QNN_API_VERSION_MAJOR > 2 || \
    (QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 38)
#define QNN_HTP_PREDICATION_AVAILABLE
#endif

// QNN_HTP_CONTEXT_CONFIG_OPTION_GRAPH_SPLITTING_NUM_PREPARE_THREADS is available from QAIRT SDK 2.51+.
#if defined(QNN_SDK_VERSION_MAJOR) && defined(QNN_SDK_VERSION_MINOR) && \
    (QNN_SDK_VERSION_MAJOR > 2 || (QNN_SDK_VERSION_MAJOR == 2 && QNN_SDK_VERSION_MINOR >= 51))
#define QNN_HTP_GRAPH_SPLITTING_NUM_THREADS_AVAILABLE
#endif

// QNN_HTP_GRAPH_CONFIG_OPTION_FP16_CLAMP_OVERFLOW is available from QNN API 2.38
// (QAIRT 2.49).
#if QNN_API_VERSION_MAJOR > 2 || \
    (QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 38)
#define QNN_HTP_FP16_CLAMP_OVERFLOW_AVAILABLE
#endif

// QNN_GROUP_QUERY_ATTENTION_AVAILABLE is available from QNN API 2.37
// (QAIRT 2.48).
#if QNN_API_VERSION_MAJOR > 2 || \
    (QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 37)
#define QNN_GROUP_QUERY_ATTENTION_AVAILABLE
#endif

// The extended GroupQueryAttention op spec supports 14 inputs from QNN API 2.42
// (QAIRT 2.53). Backend validation determines support for the resulting configuration.
#if QNN_API_VERSION_MAJOR > 2 || \
    (QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 42)
#define QNN_EXTENDED_GROUP_QUERY_ATTENTION_AVAILABLE
#endif

// QNN_HTP_GROUP_QUERY_ATTENTION_AVAILABLE is available from QNN API 2.38
// (QAIRT 2.49).
#if QNN_API_VERSION_MAJOR > 2 || \
    (QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 38)
#define QNN_HTP_GROUP_QUERY_ATTENTION_AVAILABLE
#endif

// QNN_HTP_CONTEXT_CONFIG_OPTION_REUSED_IO_LIMIT is available from QAIRT 2.45
// (QNN API 2.34).
#if QNN_API_VERSION_MAJOR > 2 || \
    (QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 34)
#define QNN_HTP_REUSED_IO_LIMIT_AVAILABLE
#endif

#if defined(_WIN32) && QNN_ARCH_ARM64
#if QNN_API_VERSION_MAJOR > 2 || ((QNN_API_VERSION_MAJOR) == 2 && (QNN_API_VERSION_MINOR >= 32))
#define QNN_FILE_MAPPED_WEIGHTS_AVAILABLE
#endif
#endif

// HTP native BQ support starts from QAIRT 2.51 (QNN API 2.40).
#if QNN_API_VERSION_MAJOR > 2 || (QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 40)
#define QNN_HTP_NATIVE_BQ_AVAILABLE
#endif  // QNN_API_VERSION_MAJOR > 2 || (QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 40)

// Cross device prepare is only available on WoS starting from QAIRT 2.51 (or QNN API 2.40).
#if defined(_WIN32) && QNN_ARCH_ARM64
#if QNN_API_VERSION_MAJOR > 2 || (QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 40)
#define QNN_HTP_CROSS_DEVICE_PREPARE_AVAILABLE
#endif  // QNN_API_VERSION_MAJOR > 2 || (QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 40)
#endif  // defined(_WIN32) && QNN_ARCH_ARM64

// QNN only support subset of POSIX of dlopen/dlsym/dladdr/dlerror/dlclose
// except the following flags for dlopen, others should be done only
// when we really need them
// DL_NOW is MUST
// DL_LOCAL is enabled if not specified
enum class DlOpenFlag : int {
  DL_NOW = 0x0001,
  DL_LOCAL = 0x0002,
  DL_GLOBAL = 0x0004,
};

// specify this address to distinguish from NULL pointer
#define DL_DEFAULT (void*)(0x4)

enum class ProfilingLevel : uint8_t {
  OFF = 0,
  BASIC,
  DETAILED,
  OPTRACE,
  INVALID
};

enum class ProfilingMethodType : uint8_t {
  UNKNOWN = 0,
  EXECUTE,
  FINALIZE,
  EXECUTE_ASYNC,
  CREATE_FROM_BINARY,
  DEINIT,
  CONTEXT_CREATE,
  COMPOSE_GRAPHS,
  EXECUTE_IPS,
  GRAPH_COMPONENT,
  LIB_LOAD,
  APPLY_BINARY_SECTION,
  CONTEXT_FINALIZE
};

// Defines performance modes available for HTP backend.
enum class HtpPerformanceMode : uint8_t {
  kHtpDefault = 0,
  kHtpSustainedHighPerformance,
  kHtpBurst,
  kHtpHighPerformance,
  kHtpPowerSaver,
  kHtpLowPowerSaver,
  kHtpHighPowerSaver,
  kHtpLowBalanced,
  kHtpBalanced,
  kHtpExtremePowerSaver,
};

// pre_run_perf_mode and post_run_perf_mode takes precedence over default_perf_mode. If pre_run_perf_mode is set,
// it will be used for performance setting in OnRunStart().
// If post_run_perf_mode is set, it will be used for performance setting in OnRunDone().
// If default_perf_mode is set and pre_run_perf_mode or post_run_perf_mode is not set,
// default_perf_mode will be used for performance setting in both OnRunStart() and OnRunDone().
// rpc_control_latency and rpc_polling_time will be set beforehand in OnRunStart() as it depends on the performance mode set in OnRunStart().
typedef struct PerThreadHtpPowerConfigs {
  std::optional<HtpPerformanceMode> pre_run_perf_mode;
  std::optional<HtpPerformanceMode> post_run_perf_mode;
  std::optional<uint32_t> rpc_control_latency;
  std::optional<uint32_t> rpc_polling_time;
  std::optional<HtpPerformanceMode> default_perf_mode;

  uint32_t power_config_id = 0;
} PerThreadHtpPowerConfigs_t;

enum class ContextPriority : uint8_t {
  LOW = 0,
  NORMAL_LOW,
  NORMAL,
  NORMAL_HIGH,
  HIGH,
  HIGH_PLUS,
  CRITICAL,
  CRITICAL_PLUS,
  UNDEFINED
};

// Defines the graph optimization strategy used by the HTP backend.
enum class HtpGraphFinalizationOptimizationMode : uint8_t {
  kDefault = 0,
  kMode1 = 1,  // Faster preparation time, less optimal graph
  kMode2 = 2,  // Longer preparation time, more optimal graph
  kMode3 = 3,  // Longest preparation time, most likely even more optimal graph.
};

// Define graph configs used by HTP backend.
typedef struct HtpGraphConfigs {
  int32_t vtcm_size_in_mb = 0;
  HtpGraphFinalizationOptimizationMode htp_graph_finalization_opt_mode = HtpGraphFinalizationOptimizationMode::kDefault;
  bool enable_htp_fp16_precision = false;
  bool enable_htp_monolithic_lstm = false;
  bool enable_htp_fp16_clamp_overflow = false;  // Intentionally undocumented; for internal/diagnostic use only.
  bool enable_htp_matmul_lut = ORT_QNN_HTP_MATMUL_LUT_SUPPORTED;
  uint32_t htp_num_cores = 0;
  bool enable_htp_predication = false;
  bool disable_htp_advanced_activation_fusion = false;
} HtpGraphConfigs_t;

enum class QnnAllocatorType : uint8_t {
  NONE = 0,
  HTP_SHARED,
  DX12_SHARED,
};

bool IsHtpSharedMemoryAllocator(QnnAllocatorType allocator_type);

bool IsDx12SharedMemoryAllocator(QnnAllocatorType allocator_type);

std::string_view QnnAllocatorTypeToString(QnnAllocatorType allocator_type);

// latency values are in microseconds
constexpr const int kSleepMinLatency = 40;
constexpr const int kSleepLowLatency = 100;
constexpr const int kSleepMediumLatency = 1000;
constexpr const int kSleepHighLatency = 2000;
constexpr const int kSleepHigherLatency = 65535;

// constexpr config values
constexpr const int kDcvsDisable = 0;
constexpr const int kDcvsEnable = 1;
constexpr const uint32_t kDisableRpcPolling = 0;
constexpr const uint32_t kDisableRpcControlLatency = 0;
constexpr const uint32_t kMaxRpcPolling = 9999;

// Sustained high performance mode timer timeout duration in microseconds
constexpr const uint64_t kDefaultTimerTimeoutUs = 300000;

struct OnnxTensorInfo {
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(OnnxTensorInfo);
  OnnxTensorInfo(size_t index, int32_t data_type, std::vector<int64_t>&& shape) : index_(index), data_type_(data_type), shape_(std::move(shape)) {}
  size_t index_;
  const int32_t data_type_;  // Uses TensorProto::DataType
  const std::vector<int64_t> shape_;
};

// A declared graph input that no node consumes; ORT leaves these out of fused nodes.
struct UnconsumedGraphInput {
  std::string name;
  ONNXTensorElementDataType data_type;
  std::vector<int64_t> shape;
};

// Graph I/O as declared by the ONNX model.
struct OnnxGraphIo {
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
  std::vector<UnconsumedGraphInput> unconsumed_inputs;
};

// Book-keeping for graph input or output tensors.
struct GraphInputOutputInfo {
  std::vector<std::string> names;
  std::unordered_map<std::string, size_t> indices;
  std::unordered_map<std::string, OnnxTensorInfo> tensors;

  void Clear() {
    names.clear();
    indices.clear();
    tensors.clear();
  }
};

size_t memscpy(void* dst, size_t dst_size, const void* src, size_t copy_size);

void SetQnnTensorType(Qnn_Tensor_t& qnn_tensor, Qnn_TensorType_t tensor_type);
void SetQnnTensorName(Qnn_Tensor_t& qnn_tensor, const char* name);
void SetQnnTensorDataFormat(Qnn_Tensor_t& qnn_tensor, Qnn_TensorDataFormat_t data_format);
void SetQnnTensorDataType(Qnn_Tensor_t& qnn_tensor, Qnn_DataType_t data_type);
void SetQnnTensorDim(Qnn_Tensor_t& qnn_tensor, const std::vector<uint32_t>& dimensions);
void SetQnnTensorMemType(Qnn_Tensor_t& qnn_tensor, Qnn_TensorMemType_t mem_type);
void SetQnnTensorClientBuf(Qnn_Tensor_t& qnn_tensor, const std::vector<uint8_t>& client_buf);
void SetQnnTensorClientBuf(Qnn_Tensor_t& qnn_tensor, void* buf_data, uint32_t buf_size);
void SetQnnTensorClientBufSize(Qnn_Tensor_t& qnn_tensor, uint32_t client_buf_size);
void SetQnnTensorClientBufData(Qnn_Tensor_t& qnn_tensor, void* client_buf_data);
void SetQnnTensorMemHandle(Qnn_Tensor_t& qnn_tensor, Qnn_MemHandle_t mem_handle);
void SetQnnTensorQParams(Qnn_Tensor_t& qnn_tensor, const Qnn_QuantizeParams_t& quantize_params);
void SetQnnTensorIsDynamicDimensions(Qnn_Tensor_t& qnn_tensor,
                                     gsl::span<const uint8_t> is_dynamic_dimensions);
bool CreateTensorInQnnGraph(const QNN_INTERFACE_VER_TYPE& qnn_interface,
                            const Qnn_GraphHandle_t& graph,
                            const std::string& node_name,
                            const std::string& tensor_name,
                            Qnn_Tensor_t& qnn_tensor,
                            std::unordered_map<std::string, uint32_t>& tensors_created_table,
                            std::string& error_msg);

// IGraphEmitter overload — routes through the abstract emitter interface.
bool CreateTensorInQnnGraph(IGraphEmitter& emitter,
                            const std::string& node_name,
                            const std::string& tensor_name,
                            Qnn_Tensor_t& qnn_tensor,
                            std::unordered_map<std::string, uint32_t>& tensors_created_table,
                            std::string& error_msg);

uint32_t GetQnnTensorID(const Qnn_Tensor_t& qnn_tensor);
void SetQnnTensorID(Qnn_Tensor_t& qnn_tensor, uint32_t id);
Qnn_TensorType_t GetQnnTensorType(const Qnn_Tensor_t& qnn_tensor);
const char* GetQnnTensorName(const Qnn_Tensor_t& qnn_tensor);
Qnn_TensorDataFormat_t GetQnnTensorDataFormat(const Qnn_Tensor_t& qnn_tensor);
Qnn_DataType_t GetQnnTensorDataType(const Qnn_Tensor_t& qnn_tensor);
Qnn_TensorMemType_t GetQnnTensorMemType(const Qnn_Tensor_t& qnn_tensor);
uint32_t GetQnnTensorRank(const Qnn_Tensor_t& qnn_tensor);
uint32_t* GetQnnTensorDims(const Qnn_Tensor_t& qnn_tensor);
uint32_t CalcQnnTensorNumElems(const Qnn_Tensor_t& qnn_tensor);
const Qnn_ClientBuffer_t& GetQnnTensorClientBuf(const Qnn_Tensor_t& qnn_tensor);
Qnn_MemHandle_t GetQnnTensorMemHandle(const Qnn_Tensor_t& qnn_tensor);
const Qnn_QuantizeParams_t& GetQnnTensorQParams(const Qnn_Tensor_t& qnn_tensor);
uint8_t* GetQnnTensorIsDynamicDimensions(const Qnn_Tensor_t& qnn_tensor);

/**
 * Compares two sets of quantization parameters. Sets the parameters `scale_diff` and `offset_diff`
 * to the absolute differences. Returns an error status if the quantization parameters are not
 * of the same type, or if the type is not supported.
 *
 * \param qparam0 The first set of quantization parameters.
 * \param qparam1 The second set of quantization parameters.
 * \param scale_diff Set to the absolute value of the difference in scale value.
 * \param offset_diff Set to the absolute value of the difference in offset value.
 * \return Status indicating success.
 */
Ort::Status CompareQnnQuantParams(const Qnn_QuantizeParams_t& qparam0, const Qnn_QuantizeParams_t& qparam1,
                                  float& max_scale_diff, int32_t& max_offset_diff);

// TODO: split out separate files for Wrappers
class QnnTensorWrapper {
 public:
  // FLOAT_32 workaround for QnnIr rejecting UNDEFINED on null tensors
  static QnnTensorWrapper MakeNull(const std::string& name) {
    return QnnTensorWrapper(name, QNN_TENSOR_TYPE_NULL, QNN_DATATYPE_FLOAT_32,
                            QnnQuantParamsWrapper(), std::vector<uint32_t>{0});
  }

  QnnTensorWrapper(const std::string& name,
                   Qnn_TensorType_t tensor_type,
                   Qnn_DataType_t data_type,
                   QnnQuantParamsWrapper&& quantize_params,
                   std::vector<uint32_t>&& shape,
                   std::vector<uint8_t>&& client_buf = {},
                   Qnn_TensorMemType_t mem_type = QNN_TENSORMEMTYPE_RAW) : tensor_name_(name),
                                                                           dimensions_(std::move(shape)),
                                                                           client_buf_(std::move(client_buf)),
                                                                           quant_params_(std::move(quantize_params)) {
    if (data_type == QNN_DATATYPE_INT_64) {
      // QNN doesn't support int64_t, so we cast to int32_t.
      if (tensor_type == QNN_TENSOR_TYPE_NATIVE) {
        data_type = QNN_DATATYPE_INT_32;
      }
      if (client_buf_.size()) {
        const size_t num_elems = client_buf_.size() / sizeof(int64_t);
        std::vector<uint8_t> cast_data;
        cast_data.resize(num_elems * sizeof(int32_t));
        gsl::span<int64_t> origin_values{reinterpret_cast<int64_t*>(client_buf_.data()), num_elems};
        gsl::span<int32_t> new_values(reinterpret_cast<int32_t*>(cast_data.data()), num_elems);
        for (size_t i = 0; i < num_elems; i++) {
          new_values[i] = static_cast<int32_t>(origin_values[i]);
        }
        data_type = QNN_DATATYPE_INT_32;
        client_buf_ = std::move(cast_data);
      }
    } else if (data_type == QNN_DATATYPE_FLOAT_64) {
      // QNN doesn't support double, so we cast to float.
      if (tensor_type == QNN_TENSOR_TYPE_NATIVE) {
        data_type = QNN_DATATYPE_FLOAT_32;
      }
      if (client_buf_.size()) {
        const size_t num_elems = client_buf_.size() / sizeof(double);
        std::vector<uint8_t> cast_data;
        cast_data.resize(num_elems * sizeof(float));
        gsl::span<double> origin_values{reinterpret_cast<double*>(client_buf_.data()), num_elems};
        gsl::span<float> new_values(reinterpret_cast<float*>(cast_data.data()), num_elems);
        for (size_t i = 0; i < num_elems; i++) {
          new_values[i] = static_cast<float>(origin_values[i]);
        }
        data_type = QNN_DATATYPE_FLOAT_32;
        client_buf_ = std::move(cast_data);
      }
    }

    SetQnnTensorType(qnn_tensor_, tensor_type);
    SetQnnTensorName(qnn_tensor_, tensor_name_.c_str());
    SetQnnTensorDataType(qnn_tensor_, data_type);
    SetQnnTensorDim(qnn_tensor_, dimensions_);
    SetQnnTensorMemType(qnn_tensor_, mem_type);
    if (QNN_TENSOR_TYPE_STATIC == tensor_type) {
      SetQnnTensorClientBuf(qnn_tensor_, client_buf_);
    }

    SetQnnTensorQParams(qnn_tensor_, quant_params_.Get());
  }

  // Initialize graph inputs/outputs from a raw Qnn_Tensor_t when deserializing a cached context.
  // Possible return errors due to:
  //   - Unexpected Qnn_TensorType_t: only APP_READ and APP_WRITE are supported.
  //   - Unexpected quantization encoding.
  Ort::Status Init(const Qnn_Tensor_t& qnn_tensor) {
    const Qnn_TensorType_t tensor_type = GetQnnTensorType(qnn_tensor);
    RETURN_IF(tensor_type != QNN_TENSOR_TYPE_APP_READ && tensor_type != QNN_TENSOR_TYPE_APP_WRITE,
              "QnnTensorWrapper::Init(const Qnn_Tensor_t&) only supports APP_READ and APP_WRITE graph inputs/outputs");

    const char* tensor_name = GetQnnTensorName(qnn_tensor);
    RETURN_IF(tensor_name == nullptr, "Cached context tensor name is null");
    tensor_name_ = tensor_name;
    client_buf_.clear();

    qnn_tensor_ = qnn_tensor;
    SetQnnTensorName(qnn_tensor_, tensor_name_.c_str());

    const Qnn_QuantizeParams_t& src_quantize_param = GetQnnTensorQParams(qnn_tensor);
    if (src_quantize_param.encodingDefinition == QNN_DEFINITION_DEFINED) {
      RETURN_IF(src_quantize_param.quantizationEncoding == QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION ||
                    src_quantize_param.quantizationEncoding == QNN_QUANTIZATION_ENCODING_BLOCK ||
                    src_quantize_param.quantizationEncoding == QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK,
                "Block-quantized graph inputs and outputs are not supported when deserializing cached contexts");
    }
    RETURN_IF_ERROR(quant_params_.Init(src_quantize_param));
    SetQnnTensorQParams(qnn_tensor_, quant_params_.Get());

    uint32_t shape_rank = GetQnnTensorRank(qnn_tensor);
    uint32_t* shape_data = GetQnnTensorDims(qnn_tensor);
    constexpr uint32_t kMaxCachedContextTensorRank = 32;
    RETURN_IF(shape_rank > kMaxCachedContextTensorRank,
              "Cached context tensor rank exceeds the supported limit");
    RETURN_IF(shape_rank > 0 && shape_data == nullptr,
              "Cached context tensor dimensions are null");
    dimensions_.assign(shape_data, shape_data + shape_rank);
    SetQnnTensorDim(qnn_tensor_, dimensions_);

    // QnnModel::SetupTensors uses QnnTensorHasDynamicShape to reject dynamic graph I/O.
    // Own these flags so that check remains valid after the cached-context parser storage is released.
    uint8_t* is_dynamic_dimensions = GetQnnTensorIsDynamicDimensions(qnn_tensor);
    if (is_dynamic_dimensions != nullptr) {
      is_dynamic_dimensions_.assign(is_dynamic_dimensions, is_dynamic_dimensions + shape_rank);
    } else {
      is_dynamic_dimensions_.clear();
    }
    SetQnnTensorIsDynamicDimensions(qnn_tensor_, is_dynamic_dimensions_);

    SetQnnTensorMemType(qnn_tensor_, GetQnnTensorMemType(qnn_tensor));

    return Ort::Status();
  }

  QnnTensorWrapper() = default;

  ORT_DISALLOW_COPY_AND_ASSIGNMENT(QnnTensorWrapper);

  QnnTensorWrapper(QnnTensorWrapper&& other) noexcept {
    SwapOther(std::move(other));
  }

  QnnTensorWrapper& operator=(QnnTensorWrapper&& other) noexcept {
    if (this != &other) {
      SwapOther(std::move(other));
    }

    return *this;
  }

  ~QnnTensorWrapper() = default;

  const Qnn_Tensor_t& GetQnnTensor() const {
    return qnn_tensor_;
  }

  Qnn_Tensor_t& GetQnnTensor() {
    return qnn_tensor_;
  }

  const QnnQuantParamsWrapper& GetQnnQuantParams() const {
    return quant_params_;
  }

  QnnQuantParamsWrapper& GetQnnQuantParams() {
    return quant_params_;
  }

  const std::string& GetName() const { return tensor_name_; }

  const std::string& GetResolvedTensorName() const {
    return tensor_name_override_.empty() ? tensor_name_ : tensor_name_override_;
  }

  void SetResolvedTensorName(const std::string& resolved_name) {
    if (resolved_name.empty() || tensor_name_override_ == resolved_name) {
      return;
    }
    tensor_name_override_ = resolved_name;
    SetQnnTensorName(qnn_tensor_, tensor_name_override_.c_str());
  }

  Qnn_TensorType_t GetTensorType() const { return GetQnnTensorType(qnn_tensor_); }
  Qnn_DataType_t GetTensorDataType() const { return GetQnnTensorDataType(qnn_tensor_); }
  uint32_t GetTensorRank() const { return static_cast<uint32_t>(dimensions_.size()); }
  const std::vector<uint32_t>& GetTensorDims() const { return dimensions_; }

  bool CreateQnnGraphTensor(const QNN_INTERFACE_VER_TYPE& qnn_interface,
                            const Qnn_GraphHandle_t& graph,
                            const std::string& node_name,
                            std::unordered_map<std::string, uint32_t>& tensors_created_table,
                            std::string& error_msg) {
    return CreateTensorInQnnGraph(qnn_interface, graph, node_name, GetResolvedTensorName(),
                                  qnn_tensor_, tensors_created_table, error_msg);
  }

  // IGraphEmitter overload.
  bool CreateQnnGraphTensor(IGraphEmitter& emitter,
                            const std::string& node_name,
                            std::unordered_map<std::string, uint32_t>& tensors_created_table,
                            std::string& error_msg) {
    return CreateTensorInQnnGraph(emitter, node_name, GetResolvedTensorName(),
                                  qnn_tensor_, tensors_created_table, error_msg);
  }

 private:
  void SwapOther(QnnTensorWrapper&& other) noexcept {
    std::swap(tensor_name_, other.tensor_name_);
    std::swap(tensor_name_override_, other.tensor_name_override_);
    std::swap(dimensions_, other.dimensions_);
    std::swap(is_dynamic_dimensions_, other.is_dynamic_dimensions_);
    std::swap(client_buf_, other.client_buf_);
    std::swap(quant_params_, other.quant_params_);
    std::swap(qnn_tensor_, other.qnn_tensor_);
    SetQnnTensorName(qnn_tensor_, GetResolvedTensorName().c_str());
    SetQnnTensorDim(qnn_tensor_, dimensions_);
    SetQnnTensorIsDynamicDimensions(qnn_tensor_, is_dynamic_dimensions_);
    SetQnnTensorClientBuf(qnn_tensor_, client_buf_);
    SetQnnTensorQParams(qnn_tensor_, quant_params_.Get());
  }

  std::string tensor_name_;           // The tensor's actual name used inside QNN graph
  std::string tensor_name_override_;  // Optional override to original ONNX tensor name
  std::vector<uint32_t> dimensions_;
  std::vector<uint8_t> is_dynamic_dimensions_;
  std::vector<uint8_t> client_buf_;
  Qnn_Tensor_t qnn_tensor_ = QNN_TENSOR_INIT;
  QnnQuantParamsWrapper quant_params_;
};

class QnnParamWrapper {
 public:
  QnnParamWrapper(size_t node_index,
                  const std::string& node_name,
                  const std::string& name,
                  Qnn_Scalar_t scalarParam) : name_(name), shape_({}), param_data_({}) {
    qnn_param_.paramType = QNN_PARAMTYPE_SCALAR;
    qnn_param_.name = name_.c_str();
    std::stringstream ss;
    ss << node_name << "_" << node_index << "_" << name;
    tensor_name_ = ss.str();
    qnn_param_.scalarParam = scalarParam;
    if (scalarParam.dataType == QNN_DATATYPE_STRING && scalarParam.stringValue != nullptr) {
      string_value_ = scalarParam.stringValue;
      qnn_param_.scalarParam.stringValue = string_value_.c_str();
    }
  }

  QnnParamWrapper(size_t node_index,
                  const std::string& node_name,
                  const std::string& name,
                  Qnn_DataType_t data_type,
                  std::vector<uint32_t>&& shape,
                  std::vector<uint8_t>&& param_data) : name_(name), shape_(std::move(shape)), param_data_(std::move(param_data)) {
    qnn_param_.paramType = QNN_PARAMTYPE_TENSOR;
    qnn_param_.name = name_.c_str();
    std::stringstream ss;
    ss << node_name << "_" << node_index << "_" << name;
    tensor_name_ = ss.str();
    qnn_param_.tensorParam = QNN_TENSOR_INIT;
    SetQnnTensorType(qnn_param_.tensorParam, QNN_TENSOR_TYPE_STATIC);
    SetQnnTensorName(qnn_param_.tensorParam, tensor_name_.c_str());
    SetQnnTensorDataType(qnn_param_.tensorParam, data_type);
    SetQnnTensorDim(qnn_param_.tensorParam, shape_);
    SetQnnTensorMemType(qnn_param_.tensorParam, QNN_TENSORMEMTYPE_RAW);
    SetQnnTensorClientBuf(qnn_param_.tensorParam, param_data_);
  }

  QnnParamWrapper(size_t node_index,
                  const std::string& node_name,
                  const std::string& name,
                  std::vector<uint32_t>&& shape,
                  std::vector<uint32_t>&& param_data,
                  bool is_signed = false) : name_(name), shape_(std::move(shape)) {
    param_data_.resize(param_data.size() * sizeof(uint32_t));
    std::memcpy(param_data_.data(), const_cast<void*>(static_cast<const void*>(param_data.data())), param_data_.size());
    qnn_param_.paramType = QNN_PARAMTYPE_TENSOR;
    qnn_param_.name = name_.c_str();
    std::stringstream ss;
    ss << node_name << "_" << node_index << "_" << name;
    tensor_name_ = ss.str();
    qnn_param_.tensorParam = QNN_TENSOR_INIT;
    SetQnnTensorType(qnn_param_.tensorParam, QNN_TENSOR_TYPE_STATIC);
    SetQnnTensorName(qnn_param_.tensorParam, tensor_name_.c_str());
    SetQnnTensorDataType(qnn_param_.tensorParam, is_signed ? QNN_DATATYPE_INT_32 : QNN_DATATYPE_UINT_32);
    SetQnnTensorDim(qnn_param_.tensorParam, shape_);
    SetQnnTensorMemType(qnn_param_.tensorParam, QNN_TENSORMEMTYPE_RAW);
    SetQnnTensorClientBuf(qnn_param_.tensorParam, param_data_);
  }

  ORT_DISALLOW_COPY_AND_ASSIGNMENT(QnnParamWrapper);
  QnnParamWrapper(QnnParamWrapper&& other) noexcept {
    std::swap(name_, other.name_);
    std::swap(tensor_name_, other.tensor_name_);
    std::swap(shape_, other.shape_);
    std::swap(param_data_, other.param_data_);
    std::swap(string_value_, other.string_value_);
    std::swap(qnn_param_, other.qnn_param_);
    qnn_param_.name = name_.c_str();
    if (qnn_param_.paramType == QNN_PARAMTYPE_TENSOR) {
      SetQnnTensorName(qnn_param_.tensorParam, tensor_name_.c_str());
      SetQnnTensorDim(qnn_param_.tensorParam, shape_);
      SetQnnTensorClientBuf(qnn_param_.tensorParam, param_data_);
    } else if (qnn_param_.scalarParam.dataType == QNN_DATATYPE_STRING &&
               qnn_param_.scalarParam.stringValue != nullptr) {
      qnn_param_.scalarParam.stringValue = string_value_.c_str();
    }
  }

  ~QnnParamWrapper() = default;

  const std::string& GetName() const {
    return name_;
  }

  const std::string& GetParamTensorName() const {
    return tensor_name_;
  }

  const Qnn_Param_t& GetQnnParam() const {
    return qnn_param_;
  }

  Qnn_Param_t& GetQnnParam() {
    return qnn_param_;
  }

  bool CreateQnnGraphParam(const QNN_INTERFACE_VER_TYPE& qnn_interface,
                           const Qnn_GraphHandle_t& graph,
                           const std::string& node_name,
                           std::unordered_map<std::string, uint32_t>& tensors_created_table,
                           std::string& error_msg);

  // IGraphEmitter overload.
  bool CreateQnnGraphParam(IGraphEmitter& emitter,
                           const std::string& node_name,
                           std::unordered_map<std::string, uint32_t>& tensors_created_table,
                           std::string& error_msg);

 private:
  std::string name_;
  std::string tensor_name_;
  std::vector<uint32_t> shape_;
  std::vector<uint8_t> param_data_;
  std::string string_value_;
  Qnn_Param_t qnn_param_ = QNN_PARAM_INIT;
};

template <typename T>
QnnParamWrapper createQnnParamWrapper(size_t node_index,
                                      const std::string& node_name,
                                      const std::string& name,
                                      std::vector<uint32_t>&& shape,
                                      std::vector<T>&& param_data) {
  Qnn_DataType_t qnn_data_type = QNN_DATATYPE_UNDEFINED;
  if (std::is_same<T, float>::value) {
    qnn_data_type = QNN_DATATYPE_FLOAT_32;
  } else if (std::is_same<T, uint32_t>::value) {
    qnn_data_type = QNN_DATATYPE_UINT_32;
  } else if (std::is_same<T, int32_t>::value) {
    qnn_data_type = QNN_DATATYPE_INT_32;
  } else if (std::is_same<T, int64_t>::value) {
    qnn_data_type = QNN_DATATYPE_INT_64;
  } else if (std::is_same<T, bool>::value) {
    qnn_data_type = QNN_DATATYPE_BOOL_8;
  }
  std::vector<uint8_t> new_param_data;
  new_param_data.resize(param_data.size() * sizeof(T));
  std::memcpy(new_param_data.data(), param_data.data(), new_param_data.size());
  return QnnParamWrapper(node_index, node_name, name, qnn_data_type, std::move(shape), std::move(new_param_data));
}

class QnnOpConfigWrapper {
 public:
  QnnOpConfigWrapper(const std::string& name,
                     const std::string& package_name,
                     const std::string& type_name,
                     std::vector<Qnn_Tensor_t>&& inputs,
                     std::vector<Qnn_Tensor_t>&& outputs,
                     std::vector<Qnn_Param_t>&& params) : name_(name),
                                                          package_name_(package_name),
                                                          type_name_(type_name),
                                                          inputs_(std::move(inputs)),
                                                          outputs_(std::move(outputs)),
                                                          params_(std::move(params)) {
    SetNames(name_.c_str(), package_name_.c_str(), type_name_.c_str());
    SetNums(static_cast<uint32_t>(inputs_.size()),
            static_cast<uint32_t>(outputs_.size()),
            static_cast<uint32_t>(params_.size()));
    SetData(inputs_.data(), outputs_.data(), params_.data());
  }

  ORT_DISALLOW_COPY_AND_ASSIGNMENT(QnnOpConfigWrapper);

  QnnOpConfigWrapper(QnnOpConfigWrapper&& other) noexcept {
    std::swap(this->op_config_, other.op_config_);
    std::swap(name_, other.name_);
    std::swap(package_name_, other.package_name_);
    std::swap(type_name_, other.type_name_);
    std::swap(inputs_, other.inputs_);
    std::swap(outputs_, other.outputs_);
    std::swap(params_, other.params_);
    SetNames(name_.c_str(), package_name_.c_str(), type_name_.c_str());
    SetData(inputs_.data(), outputs_.data(), params_.data());
  }

  ~QnnOpConfigWrapper() = default;

  const Qnn_OpConfig_t& GetQnnOpConfig() { return op_config_; }

  void SetNames(const char* op_name,
                const char* package_name,
                const char* type_name);
  void SetNums(uint32_t num_inputs,
               uint32_t num_outputs,
               uint32_t num_params);
  void SetData(Qnn_Tensor_t* input_tensors,
               Qnn_Tensor_t* output_tensors,
               Qnn_Param_t* params);

  const std::string& GetOpName() const { return name_; }
  const std::string& GetPackageName() const { return package_name_; }
  const std::string& GetTypeName() const { return type_name_; }
  uint32_t GetInputsNum() const { return static_cast<uint32_t>(inputs_.size()); }
  uint32_t GetOutputsNum() const { return static_cast<uint32_t>(outputs_.size()); }
  uint32_t GetParamsNum() const { return static_cast<uint32_t>(params_.size()); }
  const Qnn_Tensor_t* GetInputTensors() const { return inputs_.data(); }
  const Qnn_Tensor_t* GetOutputTensors() const { return outputs_.data(); }
  const Qnn_Param_t* GetParams() const { return params_.data(); }

  bool QnnGraphOpValidation(const QNN_INTERFACE_VER_TYPE& qnn_interface,
                            const Qnn_BackendHandle_t& backend_handle,
                            std::string& error_msg);

  // IGraphEmitter overload.
  bool QnnGraphOpValidation(IGraphEmitter& emitter,
                            std::string& error_msg);

  bool CreateQnnGraphOp(const QNN_INTERFACE_VER_TYPE& qnn_interface,
                        const Qnn_GraphHandle_t& graph,
                        std::string& error_msg);

  // IGraphEmitter overload.
  bool CreateQnnGraphOp(IGraphEmitter& emitter,
                        std::string& error_msg);

 private:
  std::string name_;
  std::string package_name_;
  std::string type_name_;
  std::vector<Qnn_Tensor_t> inputs_;
  std::vector<Qnn_Tensor_t> outputs_;
  std::vector<Qnn_Param_t> params_;
  Qnn_OpConfig_t op_config_ = QNN_OPCONFIG_INIT;
};

class QnnOpProperty {
 public:
  QnnOpProperty(const std::string& node_name,
                const std::string& package_name,
                const std::string& node_type,
                std::vector<std::string>&& input_names,
                std::vector<std::string>&& outputs_names,
                std::vector<std::string>&& param_tensor_names) : qnn_node_name_(node_name),
                                                                 package_name_(package_name),
                                                                 qnn_node_type_(node_type),
                                                                 input_names_(std::move(input_names)),
                                                                 output_names_(std::move(outputs_names)),
                                                                 param_tensor_names_(std::move(param_tensor_names)) {}

  const std::string& GetNodeName() const { return qnn_node_name_; }
  const std::string& GetPackageName() const { return package_name_; }
  const std::string& GetNodeType() const { return qnn_node_type_; }
  const std::vector<std::string>& GetInputNames() const { return input_names_; }
  const std::vector<std::string>& GetOutputNames() const { return output_names_; }
  const std::vector<std::string>& GetParamTensorNames() const { return param_tensor_names_; }

  QnnOpProperty(QnnOpProperty&& other) noexcept {
    std::swap(qnn_node_name_, other.qnn_node_name_);
    std::swap(package_name_, other.package_name_);
    std::swap(qnn_node_type_, other.qnn_node_type_);
    std::swap(input_names_, other.input_names_);
    std::swap(output_names_, other.output_names_);
    std::swap(param_tensor_names_, other.param_tensor_names_);
  }
  ORT_DISALLOW_COPY_AND_ASSIGNMENT(QnnOpProperty);

 private:
  std::string qnn_node_name_;
  std::string package_name_;
  std::string qnn_node_type_;
  std::vector<std::string> input_names_;
  std::vector<std::string> output_names_;
  std::vector<std::string> param_tensor_names_;
};

class GraphInfo {
 public:
  GraphInfo(Qnn_GraphHandle_t graph,
            const std::string& name,
            Qnn_ContextHandle_t graph_context,
            std::vector<QnnTensorWrapper>&& input_tensors,
            std::vector<QnnTensorWrapper>&& output_tensors) : graph_name_(name),
                                                              graph_(graph),
                                                              graph_context_(graph_context),
                                                              input_tensors_(std::move(input_tensors)),
                                                              output_tensors_(std::move(output_tensors)) {
  }

  size_t NumInputTensors() const { return input_tensors_.size(); }
  size_t NumOutputTensors() const { return output_tensors_.size(); }
  const std::string& Name() const { return graph_name_; }
  const std::vector<QnnTensorWrapper>& InputTensors() const { return input_tensors_; }
  const std::vector<QnnTensorWrapper>& OutputTensors() const { return output_tensors_; }
  Qnn_GraphHandle_t Graph() const { return graph_; }
  Qnn_ContextHandle_t GraphContext() const { return graph_context_; }

  // Update graph and context handles in-place (used during SSR recovery).
  void ResetHandles(Qnn_GraphHandle_t graph, Qnn_ContextHandle_t context) {
    graph_ = graph;
    graph_context_ = context;
  }

  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(GraphInfo);

 private:
  std::string graph_name_;
  Qnn_GraphHandle_t graph_;
  // QNN context that holds the QNN graph referenced by `graph_`
  Qnn_ContextHandle_t graph_context_;
  std::vector<QnnTensorWrapper> input_tensors_;
  std::vector<QnnTensorWrapper> output_tensors_;
};

typedef GraphInfo* GraphInfoPtr_t;

typedef struct GraphConfigInfo {
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(GraphConfigInfo);
  const char* graphName;
  const QnnGraph_Config_t** graphConfigs;
} GraphConfigInfo_t;

const std::vector<size_t> nchw2hwcn_perm{2, 3, 1, 0};
const std::vector<size_t> nchw2hwcn_perm_3d{2, 3, 4, 1, 0};
const std::vector<size_t> cnhw2hwcn_perm{2, 3, 0, 1};
const std::vector<size_t> cnhw2hwcn_perm_3d{2, 3, 4, 0, 1};

}  // namespace qnn
}  // namespace onnxruntime
