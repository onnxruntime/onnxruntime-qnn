// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/qnn/builder/onnx_ctx_model_helper.h"

#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>

#include "core/providers/qnn/builder/ep_context_io_dispatch.h"
#include "core/providers/qnn/builder/qnn_utils.h"
#include "core/providers/qnn/builder/qnn_model.h"
#include "core/providers/qnn/common/qnn_graph_utils.h"
#include "core/providers/qnn/ort_api.h"
#include "core/providers/qnn/shared_context.h"

namespace onnxruntime {
namespace qnn {

bool IsQnnEpContextSource(const std::string& source) {
  const std::string lowercase_source = qnn::utils::GetLowercaseString(source);
  return lowercase_source == "qnnexecutionprovider" ||
         lowercase_source == "qnn" || lowercase_source == "qairtexport";
}

bool IsQnnEpContextNode(const OrtNode* node, const char* op_type) {
  if (op_type == nullptr || EPCONTEXT_OP != op_type) {
    return false;
  }

  return IsQnnEpContextSource(OrtNodeAttrHelper(*node).Get(SOURCE, ""));
}

bool GraphHasEpContextNode(const OrtGraph* graph, const OrtApi& ort_api, const std::string& ep_context_type) {
  size_t num_nodes = 0;
  RETURN_DEFAULT_IF_API_FAIL(ort_api.Graph_GetNumNodes(graph, &num_nodes), ort_api, false);

  std::vector<const OrtNode*> nodes(num_nodes);
  RETURN_DEFAULT_IF_API_FAIL(ort_api.Graph_GetNodes(graph, nodes.data(), nodes.size()), ort_api, false);

  for (const OrtNode* node : nodes) {
    const char* op_type = nullptr;
    RETURN_DEFAULT_IF_API_FAIL(ort_api.Node_GetOperatorType(node, &op_type), ort_api, false);

    if (IsQnnEpContextNode(node, op_type)) {
      OrtNodeAttrHelper node_helper(*node);
      std::string ep_context_type_of_node = qnn::utils::GetLowercaseString(node_helper.Get(EP_CONTEXT_TYPE, EP_CONTEXT_TYPE_BIN));
      if (ep_context_type == ep_context_type_of_node) {
        return true;
      }
    }
  }

  return false;
}

bool GraphHasDlcContextNode(const OrtGraph* graph, const OrtApi& ort_api) {
  return GraphHasEpContextNode(graph, ort_api, EP_CONTEXT_TYPE_DLC);
}

bool IsOrtGraphHasCtxNode(const OrtGraph** graphs, size_t count, const OrtApi& ort_api,
                          const std::string& ep_context_type) {
  for (size_t graph_idx = 0; graph_idx < count; ++graph_idx) {
    if (GraphHasEpContextNode(graphs[graph_idx], ort_api, ep_context_type)) {
      return true;
    }
  }
  return false;
}

bool IsOrtGraphHasDlcCtxNode(const OrtGraph** graphs, size_t count, const OrtApi& ort_api) {
  return IsOrtGraphHasCtxNode(graphs, count, ort_api, EP_CONTEXT_TYPE_DLC);
}

Ort::Status GetEpContextDlcPath(const OrtGraph** graphs, size_t count, const OrtApi& ort_api,
                                std::string& dlc_path) {
  for (size_t graph_idx = 0; graph_idx < count; ++graph_idx) {
    if (GraphHasEpContextNode(graphs[graph_idx], ort_api, EP_CONTEXT_TYPE_DLC)) {
      size_t num_nodes = 0;
      ORT_CXX_RETURN_ON_API_FAIL(ort_api.Graph_GetNumNodes(graphs[graph_idx], &num_nodes));

      std::vector<const OrtNode*> nodes(num_nodes);
      ORT_CXX_RETURN_ON_API_FAIL(ort_api.Graph_GetNodes(graphs[graph_idx], nodes.data(), nodes.size()));

      for (const OrtNode* node : nodes) {
        const char* op_type = nullptr;
        ORT_CXX_RETURN_ON_API_FAIL(ort_api.Node_GetOperatorType(node, &op_type));

        if (op_type != nullptr && std::string(op_type) == EPCONTEXT_OP) {
          OrtNodeAttrHelper node_helper(*node);
          dlc_path = node_helper.Get(EP_DLC_CONTEXT, "");
          if (dlc_path != "") {
            return Ort::Status();
          }
        }
      }
    }
  }
  return MAKE_EP_FAIL("Failed to extract dlc_path from EP_CONTEXT node");
}

Ort::Status ResolveEpContextBinaryPath(const std::filesystem::path& model_directory,
                                       const std::filesystem::path& relative_context_path,
                                       std::filesystem::path& resolved_context_path) {
  RETURN_IF(relative_context_path.empty(), "The EPContext binary path must not be empty.");
  RETURN_IF(relative_context_path.has_root_path(),
            "The EPContext binary path must be relative to the model directory.");

  const std::filesystem::path normalized_relative_path = relative_context_path.lexically_normal();
  for (const auto& component : normalized_relative_path) {
    RETURN_IF(component == "..", "The EPContext binary path must not point outside the model directory.");
  }

  std::error_code error_code;
  // A model loaded from a buffer or a filename without a parent directory uses the current directory.
  const std::filesystem::path model_directory_path =
      model_directory.empty() ? std::filesystem::path(".") : model_directory;
  const std::filesystem::path canonical_model_directory =
      std::filesystem::weakly_canonical(model_directory_path, error_code);
  RETURN_IF(error_code, ("Failed to resolve the EPContext model directory: " + error_code.message()).c_str());

  const std::filesystem::path candidate_path =
      std::filesystem::weakly_canonical(canonical_model_directory / normalized_relative_path, error_code);
  RETURN_IF(error_code, ("Failed to resolve the EPContext binary path: " + error_code.message()).c_str());

  const std::filesystem::path path_relative_to_model = candidate_path.lexically_relative(canonical_model_directory);
  RETURN_IF(path_relative_to_model.empty() || path_relative_to_model.has_root_path(),
            "The EPContext binary path must remain inside the model directory.");
  for (const auto& component : path_relative_to_model) {
    RETURN_IF(component == "..", "The EPContext binary path must remain inside the model directory.");
  }

  resolved_context_path = candidate_path;
  return Ort::Status();
}

Ort::Status ResolveEpContextDlcPath(const std::filesystem::path& model_directory,
                                    const std::filesystem::path& relative_dlc_path,
                                    std::filesystem::path& resolved_dlc_path) {
  return ResolveEpContextBinaryPath(model_directory, relative_dlc_path, resolved_dlc_path);
}

Ort::Status GetMainContextNode(const OrtGraph** graphs,
                               size_t count,
                               const OrtApi& ort_api,
                               std::vector<int>& main_context_pos) {
  for (size_t graph_idx = 0; graph_idx < count; ++graph_idx) {
    size_t num_nodes = 0;
    ORT_CXX_RETURN_ON_API_FAIL(ort_api.Graph_GetNumNodes(graphs[graph_idx], &num_nodes));
    RETURN_IF(num_nodes != 1, "OrtGraph should have only one EPContext node.");

    std::vector<const OrtNode*> nodes(num_nodes);
    ORT_CXX_RETURN_ON_API_FAIL(ort_api.Graph_GetNodes(graphs[graph_idx], nodes.data(), nodes.size()));

    const OrtNode* ep_context_node = nodes[0];

    const char* op_type = nullptr;
    ORT_CXX_RETURN_ON_API_FAIL(ort_api.Node_GetOperatorType(ep_context_node, &op_type));
    RETURN_IF(op_type != EPCONTEXT_OP, "EPContext node should be EPContext type.");

    OrtNodeAttrHelper node_helper(*ep_context_node);
    int64_t is_main_context = node_helper.Get(MAIN_CONTEXT, static_cast<int64_t>(0));
    if (is_main_context == 1) {
      main_context_pos.push_back(static_cast<int>(graph_idx));
    }
  }

  RETURN_IF(main_context_pos.size() < 1, "Failed to find the EPContext node with main_context=1.");
  return Ort::Status();
}

std::unordered_map<std::string, std::string> ParseIoNameOverrides(const OrtNode* ep_context_node) {
  std::unordered_map<std::string, std::string> overrides;
  if (ep_context_node == nullptr) {
    return overrides;
  }
  OrtNodeAttrHelper node_helper(*ep_context_node);
  const std::string encoded = node_helper.Get(IO_NAME_OVERRIDES, std::string{});
  // Decode "internal=external;" pairs.
  size_t pos = 0;
  while (pos < encoded.size()) {
    size_t sep = encoded.find(';', pos);
    if (sep == std::string::npos) {
      sep = encoded.size();
    }
    const std::string pair = encoded.substr(pos, sep - pos);
    pos = sep + 1;
    if (pair.empty()) {
      continue;
    }
    size_t eq = pair.find('=');
    if (eq == std::string::npos) {
      continue;
    }
    std::string internal = pair.substr(0, eq);
    std::string external = pair.substr(eq + 1);
    if (!internal.empty() && !external.empty()) {
      overrides.emplace(std::move(internal), std::move(external));
    }
  }
  return overrides;
}

Ort::Status GetEpContextFromMainNode(const OrtNode* main_context_node,
                                     const OrtApi& ort_api,
                                     const std::basic_string<ORTCHAR_T>& ctx_onnx_model_path,
                                     QnnBackendManager* qnn_backend_manager,
                                     QnnModelLookupTable& qnn_models,
                                     int64_t max_spill_fill_size,
                                     const qnn::EpContextIoDispatch& io_dispatch,
                                     const Ort::Logger* logger) {
  const char* op_type = nullptr;
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.Node_GetOperatorType(main_context_node, &op_type));
  RETURN_IF(op_type != EPCONTEXT_OP, "EPContext node should be EPContext type.");

  const char* main_context_node_name = nullptr;
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.Node_GetName(main_context_node, &main_context_node_name));

  OrtNodeAttrHelper node_helper(*main_context_node);
  bool is_embed_mode = node_helper.Get(EMBED_MODE, true);
  bool is_multi_soc_ep_context = node_helper.Get(IS_MULTI_SOC_EP_CONTEXT, false);
  if (is_embed_mode) {
    const std::string& context_binary = node_helper.Get(EP_CACHE_CONTEXT, "");
    return qnn_backend_manager->LoadCachedQnnContextFromBuffer(const_cast<char*>(context_binary.c_str()),
                                                               static_cast<uint64_t>(context_binary.length()),
                                                               "",
                                                               main_context_node_name,
                                                               qnn_models,
                                                               max_spill_fill_size,
                                                               io_dispatch,
                                                               is_multi_soc_ep_context);
  }

  const std::filesystem::path folder_path = std::filesystem::path(ctx_onnx_model_path).parent_path();
  std::string external_qnn_ctx_binary_file_name = node_helper.Get(EP_CACHE_CONTEXT, "");
  RETURN_IF(external_qnn_ctx_binary_file_name.empty(), "The file path in ep_cache_context should not be empty.");
  std::filesystem::path context_binary_path;
  RETURN_IF_ERROR(ResolveEpContextBinaryPath(folder_path, external_qnn_ctx_binary_file_name, context_binary_path));
  std::string context_binary_path_str = context_binary_path.string();

  // Read callback takes priority over file mapping: if it produces data, we return
  // the decrypted buffer immediately so QNN is never handed the on-disk ciphertext
  // via the file-mapping path below.
  if (io_dispatch.HasReadCallback()) {
    qnn::EpContextBuffer decrypted;
    RETURN_IF_ERROR(io_dispatch.Read(external_qnn_ctx_binary_file_name, decrypted));
    // Keep the callback allocation alive through context creation and graph metadata use.
    return qnn_backend_manager->LoadCachedQnnContextFromBuffer(decrypted.data(),
                                                               static_cast<uint64_t>(decrypted.size()),
                                                               context_binary_path_str,
                                                               main_context_node_name,
                                                               qnn_models,
                                                               max_spill_fill_size,
                                                               io_dispatch,
                                                               is_multi_soc_ep_context);
  }

  if (!std::filesystem::is_regular_file(context_binary_path)) {
    return Ort::Status("The file path in ep_cache_context does not exist or is not accessible.", ORT_INVALID_GRAPH);
  }

#ifdef QNN_FILE_MAPPED_WEIGHTS_AVAILABLE
  if (qnn_backend_manager->FileMappingIsEnabled()) {
    return qnn_backend_manager->LoadCachedQnnContextFromBuffer(nullptr,
                                                               0,
                                                               context_binary_path_str,
                                                               main_context_node_name,
                                                               qnn_models,
                                                               max_spill_fill_size,
                                                               io_dispatch,
                                                               is_multi_soc_ep_context);
  }
#endif

  size_t buffer_size{0};
  std::ifstream cache_file(context_binary_path.string().c_str(), std::ifstream::binary);
  RETURN_IF(!cache_file || !cache_file.good(), "Failed to open cache file.");

  cache_file.seekg(0, cache_file.end);
  buffer_size = static_cast<size_t>(cache_file.tellg());
  RETURN_IF(0 == buffer_size, "Empty cache file encountered.");

  cache_file.seekg(0, cache_file.beg);
  std::unique_ptr<char[]> buffer = std::make_unique<char[]>(buffer_size);
  RETURN_IF(nullptr == buffer, "Failed to allocate memory for cache file.");
  // Load file into buffer
  const auto& read_result = cache_file.read(buffer.get(), buffer_size);
  RETURN_IF(!read_result, "Failed to read contents from cached context file.");
  cache_file.close();
  // If this file was actually written by an encrypting write callback, a missing read callback
  // here means QNN is about to parse ciphertext and fail with an opaque error.
  ORT_CXX_LOG_PTR(logger, ORT_LOGGING_LEVEL_VERBOSE,
                  ("No EPContext read callback registered; reading '" + context_binary_path_str +
                   "' directly from disk.")
                      .c_str());
  return qnn_backend_manager->LoadCachedQnnContextFromBuffer(buffer.get(),
                                                             static_cast<uint64_t>(buffer_size),
                                                             context_binary_path_str,
                                                             main_context_node_name,
                                                             qnn_models,
                                                             max_spill_fill_size,
                                                             io_dispatch,
                                                             is_multi_soc_ep_context);
}

Ort::Status TryGetMaxSpillFillSize(const OrtGraph** graphs,
                                   const OrtApi& ort_api,
                                   uint32_t total_context_size,
                                   int64_t& max_spill_fill_size,
                                   std::vector<int>& main_context_pos_list) {
  max_spill_fill_size = 0;
  int max_size_index = 0;
  for (uint32_t idx = 0; idx < total_context_size; ++idx) {
    // 'graphs' contains ALL EPContext subgraphs, not just main contexts. Indirect through
    // 'main_context_pos_list' to pick out the main-context graph at this iteration.
    // Using 'idx' directly would read non-main (or unrelated) graphs when main contexts
    // are at non-consecutive positions, producing a wrong max spill-fill size.
    int graph_idx = main_context_pos_list[idx];
    size_t num_nodes = 0;
    ORT_CXX_RETURN_ON_API_FAIL(ort_api.Graph_GetNumNodes(graphs[graph_idx], &num_nodes));
    RETURN_IF(num_nodes != 1, "OrtGraph should have only one EPContext node.");

    std::vector<const OrtNode*> nodes(num_nodes);
    ORT_CXX_RETURN_ON_API_FAIL(ort_api.Graph_GetNodes(graphs[graph_idx], nodes.data(), nodes.size()));

    const OrtNode* ep_context_node = nodes[0];

    OrtNodeAttrHelper node_helper(*ep_context_node);
    int64_t max_size = node_helper.Get(MAX_SIZE, static_cast<int64_t>(0));
    if (max_size > max_spill_fill_size) {
      max_spill_fill_size = max_size;
      max_size_index = idx;
    }
  }

  if (0 != max_size_index) {
    int tmp_index = main_context_pos_list[0];
    main_context_pos_list[0] = main_context_pos_list[max_size_index];
    main_context_pos_list[max_size_index] = tmp_index;
  }

  return Ort::Status();
}

Ort::Status LoadQnnCtxFromOnnxGraph(const OrtGraph* graph,
                                    const OrtApi& ort_api,
                                    const std::basic_string<ORTCHAR_T>& ctx_onnx_model_path,
                                    QnnBackendManager* qnn_backend_manager,
                                    QnnModelLookupTable& qnn_models,
                                    const Ort::Logger& logger,
                                    int64_t max_spill_fill_size,
                                    const qnn::EpContextIoDispatch& io_dispatch) {
  size_t num_nodes = 0;
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.Graph_GetNumNodes(graph, &num_nodes));
  RETURN_IF(num_nodes != 1, "OrtGraph should have only one EPContext node.");

  std::vector<const OrtNode*> nodes(num_nodes);
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.Graph_GetNodes(graph, nodes.data(), nodes.size()));

  const OrtNode* ep_context_node = nodes[0];
  Ort::Status load_status = GetEpContextFromMainNode(ep_context_node,
                                                     ort_api,
                                                     ctx_onnx_model_path,
                                                     qnn_backend_manager,
                                                     qnn_models,
                                                     max_spill_fill_size,
                                                     io_dispatch,
                                                     &logger);

  // This is the protocol with customer that status with INVALID_GRAPH will be generated if failed to load context model
  if (!load_status.IsOK()) {
    const std::string message = "Failed to load from EpContext model. " + load_status.GetErrorMessage();
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_ERROR, message.c_str());
    return Ort::Status(message.c_str(), ORT_INVALID_GRAPH);
  }

  return Ort::Status();
}

Ort::Status CreateEPContextNodes(const OrtNode** fused_nodes,
                                 size_t count,
                                 OrtNode** ep_context_nodes,
                                 const OrtApi& ort_api,
                                 const OrtModelEditorApi& model_editor_api,
                                 unsigned char* buffer,
                                 uint64_t buffer_size,
                                 const std::string& sdk_build_version,
                                 const QnnModelLookupTable& qnn_models,
                                 const std::basic_string<ORTCHAR_T>& context_model_path,
                                 bool qnn_context_embed_mode,
                                 uint64_t max_spill_fill_buffer_size,
                                 const Ort::Logger& logger,
                                 bool share_ep_contexts,
                                 bool stop_share_ep_contexts,
                                 const std::unordered_map<std::string, std::string>& tensor_name_overrides,
                                 bool enable_multi_soc_ep_context,
                                 const qnn::EpContextIoDispatch& io_dispatch) {
  // Still need more work to support multiple partition, it's out of EP's scope.
  // Already have code to make sure it's single partition before this method get invoked.
  for (size_t idx = 0; idx < count; ++idx) {
    const OrtNode* fused_node = fused_nodes[idx];

    const char* fused_node_name = nullptr;
    ORT_CXX_RETURN_ON_API_FAIL(ort_api.Node_GetName(fused_node, &fused_node_name));
    const std::string graph_name(fused_node_name);

    auto qnn_model_kv = qnn_models.find(graph_name);
    RETURN_IF(qnn_model_kv == qnn_models.end(), (graph_name + " not exist in QnnModel table.").c_str());

    auto qnn_model = qnn_model_kv->second.get();
    std::vector<const char*> input_names;
    std::vector<const char*> output_names;
    for (const std::string& input_name : qnn_model->GetInputNames()) {
      input_names.push_back(input_name.c_str());
    }
    for (const std::string& output_name : qnn_model->GetOutputNames()) {
      output_names.push_back(output_name.c_str());
    }

    std::vector<OrtOpAttr*> attributes;
    OrtOpAttr* attr;

    // Only dump the context buffer once since all QNN graphs are in one single context
    if (0 == idx) {
      if (qnn_context_embed_mode) {
        attr = nullptr;
        std::string cache_payload(buffer, buffer + buffer_size);
        ORT_CXX_RETURN_ON_API_FAIL(ort_api.CreateOpAttr(EP_CACHE_CONTEXT.c_str(),
                                                        cache_payload.c_str(),
                                                        static_cast<int>(cache_payload.length()),
                                                        ORT_OP_ATTR_STRING,
                                                        &attr));
        attributes.push_back(attr);
      } else {
        std::basic_string<ORTCHAR_T> context_bin_path;
        std::string context_cache_name;
        auto pos = context_model_path.find_last_of(ORT_TSTR("."));
        if (pos != std::string::npos) {
          context_bin_path = context_model_path.substr(0, pos);
        } else {
          context_bin_path = context_model_path;
        }

        if (context_bin_path.empty()) {
          // Context bin path is empty, so just use the graph name (e.g., "QNNExecutionProvider_QNN_13728744673520368385_2_0").
          // This happens if both the input model and output model are stored in buffers (i.e., there are no paths).
          context_bin_path = FILEPATH_TO_STRING(std::filesystem::path(graph_name));
        }

        context_bin_path = context_bin_path + ORT_TSTR("_qnn.bin");
        context_cache_name = std::filesystem::path(context_bin_path).filename().string();

        // If generate ctx.onnx with share_ep_context enabled, all ctx.onnx should point to the same ctx.bin
        if (share_ep_contexts) {
          auto shared_ctx_bin_name = SharedContext::GetInstance().GetSharedCtxBinFileName();
          if (shared_ctx_bin_name.empty()) {
            SharedContext::GetInstance().SetSharedCtxBinFileName(context_cache_name);
          } else {
            context_cache_name = shared_ctx_bin_name;
            auto model_folder_path = std::filesystem::path(context_bin_path).parent_path();
            context_bin_path = FILEPATH_TO_STRING(model_folder_path / context_cache_name);
          }
        }

        // Write the ctx.bin file for the case: 1. no share_ep_context enabled, write for every session
        // 2. share_ep_context enabled, only write for the last session which has stop_share_ep_contexts enabled
        if (!share_ep_contexts || (share_ep_contexts && stop_share_ep_contexts)) {
          if (io_dispatch.HasWriteCallback()) {
            RETURN_IF_ERROR(io_dispatch.Write(context_cache_name,
                                              reinterpret_cast<const void*>(buffer),
                                              buffer_size,
                                              logger));
          } else {
            std::ofstream of_stream(context_bin_path.c_str(), std::ofstream::binary);
            if (!of_stream) {
              const std::string message = "Failed to open context cache file.";
              ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_ERROR, message.c_str());
              return MAKE_EP_FAIL(message.c_str());
            }
            of_stream.write(reinterpret_cast<char*>(buffer), buffer_size);
            if (!of_stream) {
              const std::string message = "Failed to write context cache file.";
              ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_ERROR, message.c_str());
              return MAKE_EP_FAIL(message.c_str());
            }
          }
        }

        attr = nullptr;
        ORT_CXX_RETURN_ON_API_FAIL(ort_api.CreateOpAttr(EP_CACHE_CONTEXT.c_str(),
                                                        context_cache_name.c_str(),
                                                        static_cast<int>(context_cache_name.length()),
                                                        ORT_OP_ATTR_STRING,
                                                        &attr));
        attributes.push_back(attr);

        if (share_ep_contexts && stop_share_ep_contexts) {
          SharedContext::GetInstance().ResetSharedCtxBinFileName();
        }

        attr = nullptr;
        int64_t max_size = static_cast<int64_t>(max_spill_fill_buffer_size);
        ORT_CXX_RETURN_ON_API_FAIL(ort_api.CreateOpAttr(MAX_SIZE.c_str(), &max_size, 1, ORT_OP_ATTR_INT, &attr));
        attributes.push_back(attr);
      }
    } else {
      attr = nullptr;
      int64_t is_main_context = static_cast<int64_t>(0);
      ORT_CXX_RETURN_ON_API_FAIL(ort_api.CreateOpAttr(MAIN_CONTEXT.c_str(),
                                                      &is_main_context,
                                                      1,
                                                      ORT_OP_ATTR_INT,
                                                      &attr));
      attributes.push_back(attr);
    }

    attr = nullptr;
    int64_t embed_mode = qnn_context_embed_mode ? static_cast<int64_t>(1) : static_cast<int64_t>(0);
    ORT_CXX_RETURN_ON_API_FAIL(ort_api.CreateOpAttr(EMBED_MODE.c_str(), &embed_mode, 1, ORT_OP_ATTR_INT, &attr));
    attributes.push_back(attr);

    attr = nullptr;
    ORT_CXX_RETURN_ON_API_FAIL(ort_api.CreateOpAttr(EP_SDK_VER.c_str(),
                                                    sdk_build_version.c_str(),
                                                    static_cast<int>(sdk_build_version.length()),
                                                    ORT_OP_ATTR_STRING,
                                                    &attr));
    attributes.push_back(attr);

    attr = nullptr;
    ORT_CXX_RETURN_ON_API_FAIL(ort_api.CreateOpAttr(PARTITION_NAME.c_str(),
                                                    graph_name.c_str(),
                                                    static_cast<int>(graph_name.length()),
                                                    ORT_OP_ATTR_STRING,
                                                    &attr));
    attributes.push_back(attr);

    attr = nullptr;
    int64_t is_multi_soc_ep_context = enable_multi_soc_ep_context ? static_cast<int64_t>(1) : static_cast<int64_t>(0);
    ORT_CXX_RETURN_ON_API_FAIL(ort_api.CreateOpAttr(IS_MULTI_SOC_EP_CONTEXT.c_str(),
                                                    &is_multi_soc_ep_context,
                                                    1,
                                                    ORT_OP_ATTR_INT,
                                                    &attr));
    attributes.push_back(attr);

    attr = nullptr;
    ORT_CXX_RETURN_ON_API_FAIL(ort_api.CreateOpAttr(SOURCE.c_str(),
                                                    kQnnEpContextSource,
                                                    static_cast<int>(sizeof(kQnnEpContextSource) - 1),
                                                    ORT_OP_ATTR_STRING,
                                                    &attr));
    attributes.push_back(attr);

    // Persist the offload_graph_io_quantization tensor-name overrides so the cached-context load
    // path can resolve graph I/O by name rather than by position (position is unreliable when QNN
    // reorders graph outputs). Skipped when the map is empty (offload disabled) so non-offload
    // context models are byte-for-byte unaffected.
    if (!tensor_name_overrides.empty()) {
      std::string encoded;
      for (const auto& [internal, external] : tensor_name_overrides) {
        encoded += internal;
        encoded += '=';
        encoded += external;
        encoded += ';';
      }
      attr = nullptr;
      ORT_CXX_RETURN_ON_API_FAIL(ort_api.CreateOpAttr(IO_NAME_OVERRIDES.c_str(),
                                                      encoded.c_str(),
                                                      static_cast<int>(encoded.length()),
                                                      ORT_OP_ATTR_STRING,
                                                      &attr));
      attributes.push_back(attr);
    }

    // Persist the frozen I/O contract and compile signature for AOT loading without native inference.
    if (const shape::ShapeContract* contract = qnn_model->GetShapeContract()) {
      std::string encoded;
      try {
        encoded = shape::SerializeContract(*contract);
      } catch (const std::exception& e) {
        return MAKE_EP_FAIL((std::string("[shape artifact] could not serialize shape contract: ") + e.what()).c_str());
      }
      attr = nullptr;
      ORT_CXX_RETURN_ON_API_FAIL(ort_api.CreateOpAttr(SHAPE_CONTRACT.c_str(),
                                                      encoded.c_str(),
                                                      static_cast<int>(encoded.length()),
                                                      ORT_OP_ATTR_STRING,
                                                      &attr));
      attributes.push_back(attr);
    }

    ORT_CXX_RETURN_ON_API_FAIL(model_editor_api.CreateNode(EPCONTEXT_OP.c_str(),
                                                           kMSDomain,
                                                           graph_name.c_str(),
                                                           input_names.data(),
                                                           input_names.size(),
                                                           output_names.data(),
                                                           output_names.size(),
                                                           attributes.data(),
                                                           attributes.size(),
                                                           &ep_context_nodes[idx]));
  }

  return Ort::Status();
}

}  // namespace qnn
}  // namespace onnxruntime
