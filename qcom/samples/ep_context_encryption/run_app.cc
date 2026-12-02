// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// run_app — "Run" stage of the compiled-model-encryption example.
//
// Loads a compiled EPContext model (from prepare_app) and registers a read
// callback (ORT 1.28 EPContext API) that decrypts the cipher file and hands
// the plaintext back to the QNN EP, which runs inference. ARM64 only.
//
// This is an EXAMPLE: ReadCb below just XORs the bytes, to keep the callback
// mechanism obvious. Replace ReadCb with your own decryption (matching
// whatever WriteCb in prepare_app.cc used) to use this for real.
//
// Usage:
//   run_app <ctx_model.onnx> <cipher.bin> [xor_key_hex] [input.raw answer_run.raw]
//           [--source-mode read|map|map-overlap]
//
//   ctx_model.onnx     the EPContext wrapper model prepare_app wrote
//   cipher.bin         the encrypted _qnn.bin prepare_app produced
//   xor_key_hex        optional 1-byte key in hex (default 5a); must match prepare
//   input.raw          optional float32 input (same one passed to prepare_app)
//   answer_run.raw     where to write the decrypted-model output (float32)
//   source-mode        read (default), synchronous map, or map with background unmap
//
// This app only verifies the decrypt+load+run path; it does not check the
// output against prepare_app's answer. Use encryption_test.py compare for that.
//
// Exit 0 on success.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "enc_common.h"

#if ORT_API_VERSION >= 28

namespace {

enum class SourceMode { Read,
                        Map,
                        MapOverlap };

const char* SourceModeName(SourceMode mode) {
  switch (mode) {
    case SourceMode::Read:
      return "read";
    case SourceMode::Map:
      return "map";
    case SourceMode::MapOverlap:
      return "map-overlap";
  }
  return "read";
}

#if defined(_WIN32)

struct HandleCloser {
  void operator()(void* handle) const noexcept { CloseHandle(handle); }
};

struct ViewUnmapper {
  void operator()(void* view) const noexcept {
    if (!UnmapViewOfFile(view)) {
      std::fprintf(stderr, "[run] source unmap failed (Windows error %lu)\n", GetLastError());
    }
  }
};

// Only the read-only view survives Open(). Handles close on every exit. Moving
// this owner into the worker transfers source lifetime without retaining state.
class MappedSource {
 public:
  bool Open(const std::filesystem::path& path, DWORD& error) {
    const HANDLE raw_file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                                        nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (raw_file == INVALID_HANDLE_VALUE) {
      error = GetLastError();
      return false;
    }
    std::unique_ptr<void, HandleCloser> file(raw_file);
    LARGE_INTEGER length;
    if (!GetFileSizeEx(file.get(), &length)) {
      error = GetLastError();
      return false;
    }
    if (length.QuadPart <= 0) {
      error = ERROR_FILE_INVALID;
      return false;
    }
    if (static_cast<uint64_t>(length.QuadPart) > std::numeric_limits<size_t>::max()) {
      error = ERROR_FILE_TOO_LARGE;
      return false;
    }
    std::unique_ptr<void, HandleCloser> mapping(
        CreateFileMappingW(file.get(), nullptr, PAGE_READONLY, 0, 0, nullptr));
    if (!mapping) {
      error = GetLastError();
      return false;
    }
    view_.reset(MapViewOfFile(mapping.get(), FILE_MAP_READ, 0, 0, 0));
    if (!view_) {
      error = GetLastError();
      return false;
    }
    size_ = static_cast<size_t>(length.QuadPart);
    return true;
  }

  const uint8_t* Data() const { return static_cast<const uint8_t*>(view_.get()); }
  size_t Size() const { return size_; }
  void Reset() noexcept { view_.reset(); }

 private:
  std::unique_ptr<void, ViewUnmapper> view_;
  size_t size_ = 0;
};

#endif  // _WIN32

struct ReadState {
  uint8_t key = encapp::kDefaultKey;
  std::filesystem::path cipher_path;
  SourceMode source_mode = SourceMode::Read;
  int call_count = 0;
  size_t bytes_returned = 0;
  std::mutex mutex;
  std::future<void> cleanup;

  // The caller holds mutex. Repeated callbacks consume the previous task before
  // reusing the single future; the worker never needs this mutex or state.
  void WaitForCleanupLocked() noexcept {
    if (cleanup.valid()) {
      try {
        cleanup.get();
      } catch (const std::exception& e) {
        std::fprintf(stderr, "[run] source cleanup failed: %s\n", e.what());
      } catch (...) {
        std::fprintf(stderr, "[run] source cleanup failed: unknown exception\n");
      }
    }
  }

  void WaitForCleanup() {
    std::lock_guard<std::mutex> lock(mutex);
    WaitForCleanupLocked();
  }

  ~ReadState() { WaitForCleanup(); }
};

// Replace this decoder with the cipher matching prepare_app's WriteCb. Finish
// all source reads, output writes and authentication checks before returning.
// XOR has equal input/output sizes and also supports the read path's in-place
// buffer. A real cipher may require a different plaintext allocation/length.
void Decode(const uint8_t* source, size_t source_size, uint8_t* output, uint8_t key) {
  for (size_t i = 0; i < source_size; ++i) output[i] = source[i] ^ key;
}

// Standard OrtReadNamedBufferFunc: name identifies data, while this application
// chooses cipher_path in every mode. Only complete plaintext crosses this API.
OrtStatus* ORT_API_CALL ReadCb(void* state, const char* file_name, OrtAllocator* allocator,
                               void** buffer, size_t* data_size) noexcept {
  if (buffer != nullptr) *buffer = nullptr;
  if (data_size != nullptr) *data_size = 0;
  const OrtApi& c_api = Ort::GetApi();
  if (state == nullptr || allocator == nullptr || buffer == nullptr || data_size == nullptr) {
    return c_api.CreateStatus(ORT_INVALID_ARGUMENT, "run_app: invalid read callback arguments");
  }

  try {
    auto& s = *static_cast<ReadState*>(state);
    std::lock_guard<std::mutex> lock(s.mutex);
    s.WaitForCleanupLocked();
    ++s.call_count;

    SourceMode actual_mode = SourceMode::Read;
    const uint8_t* source = nullptr;
    size_t source_size = 0;
#if defined(_WIN32)
    MappedSource mapped;
    if (s.source_mode != SourceMode::Read) {
      DWORD error = ERROR_SUCCESS;
      if (mapped.Open(s.cipher_path, error)) {
        source = mapped.Data();
        source_size = mapped.Size();
        actual_mode = s.source_mode;
      } else {
        std::fprintf(stderr, "[run] %s source mapping failed (Windows error %lu); using read fallback\n",
                     SourceModeName(s.source_mode), error);
      }
    }
#else
    if (s.source_mode != SourceMode::Read) {
      std::fprintf(stderr, "[run] %s source mapping is unavailable on this platform; using read fallback\n",
                   SourceModeName(s.source_mode));
    }
#endif

    std::ifstream in;
    if (source == nullptr) {
      in.open(s.cipher_path, std::ios::binary | std::ios::ate);
      if (!in.good()) return c_api.CreateStatus(ORT_FAIL, "run_app: cannot open cipher file");
      const std::streamoff length = in.tellg();
      if (length <= 0) return c_api.CreateStatus(ORT_FAIL, "run_app: cipher file empty or size unavailable");
      if (static_cast<uint64_t>(length) > std::numeric_limits<size_t>::max() ||
          length > std::numeric_limits<std::streamsize>::max()) {
        return c_api.CreateStatus(ORT_FAIL, "run_app: cipher file too large to read");
      }
      source_size = static_cast<size_t>(length);
      in.seekg(0);
    }

    // XOR output length equals source length. Adjust this for your cipher's
    // format; source and output ownership/lengths must remain independent.
    const size_t output_size = source_size;
    auto free_output = [allocator](void* mem) { allocator->Free(allocator, mem); };
    std::unique_ptr<void, decltype(free_output)> output(allocator->Alloc(allocator, output_size), free_output);
    if (!output) return c_api.CreateStatus(ORT_FAIL, "run_app: allocator failed");
    if (source == nullptr) {
      in.read(static_cast<char*>(output.get()), static_cast<std::streamsize>(source_size));
      if (!in) return c_api.CreateStatus(ORT_FAIL, "run_app: cipher read failed");
      source = static_cast<const uint8_t*>(output.get());
    }
    Decode(source, source_size, static_cast<uint8_t*>(output.get()), s.key);

#if defined(_WIN32)
    if (actual_mode == SourceMode::MapOverlap) {
      try {
        s.cleanup = std::async(std::launch::async, [owner = std::move(mapped)]() mutable { owner.Reset(); });
      } catch (...) {
        // If launch fails, the moved capture (or local owner) unmaps via RAII.
        // The plaintext is already complete, so no decoder retry is needed.
        std::fprintf(stderr, "[run] cleanup worker unavailable; source cleanup completed synchronously\n");
        actual_mode = SourceMode::Map;
      }
    } else {
      mapped.Reset();
    }
#endif

    s.bytes_returned = output_size;
    std::fprintf(stderr, "[run] read callback fired for \"%s\": decrypted %zu bytes (source-mode=%s)\n",
                 file_name ? file_name : "<null>", output_size, SourceModeName(actual_mode));
    *data_size = output_size;
    *buffer = output.release();
    return nullptr;
  } catch (const std::exception& e) {
    return c_api.CreateStatus(ORT_FAIL, e.what());
  } catch (...) {
    return c_api.CreateStatus(ORT_FAIL, "run_app: unknown read callback exception");
  }
}

// Declare before all options/sessions/state that use the plugin. This guard
// unloads it after their destruction, including every early return/unwind.
class QnnLibraryGuard {
 public:
  explicit QnnLibraryGuard(Ort::Env& env) : env_(env) {
#if defined(_WIN32)
    env_.RegisterExecutionProviderLibrary(encapp::QnnEpName(), ORT_TSTR("onnxruntime_providers_qnn.dll"));
#else
    env_.RegisterExecutionProviderLibrary(encapp::QnnEpName(), ORT_TSTR("libonnxruntime_providers_qnn.so"));
#endif
  }

  ~QnnLibraryGuard() {
    try {
      env_.UnregisterExecutionProviderLibrary(encapp::QnnEpName());
    } catch (const std::exception& e) {
      std::fprintf(stderr, "[run] provider unregister failed: %s\n", e.what());
    } catch (...) {
      std::fprintf(stderr, "[run] provider unregister failed: unknown exception\n");
    }
  }

 private:
  Ort::Env& env_;
};

uint8_t ParseKey(const char* arg) {
  if (arg == nullptr) return encapp::kDefaultKey;
  const char* p = arg;
  if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) p += 2;
  return static_cast<uint8_t>(std::strtoul(p, nullptr, 16) & 0xFF);
}

// Byte size of one element of the given tensor type (numeric types only).
size_t ElemSize(ONNXTensorElementDataType t) {
  switch (t) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
      return 1;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
      return 2;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
      return 4;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
      return 8;
    default:
      return 0;
  }
}

}  // namespace

int main(int argc, char** argv) {
  SourceMode source_mode = SourceMode::Read;
  bool has_source_mode = false;
  std::vector<char*> positional{argv[0]};
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--source-mode") == 0) {
      if (has_source_mode || ++i == argc) {
        std::fprintf(stderr, "[error] --source-mode requires one value and may appear only once.\n");
        return 2;
      }
      has_source_mode = true;
      if (std::strcmp(argv[i], "read") == 0) {
        source_mode = SourceMode::Read;
      } else if (std::strcmp(argv[i], "map") == 0) {
        source_mode = SourceMode::Map;
      } else if (std::strcmp(argv[i], "map-overlap") == 0) {
        source_mode = SourceMode::MapOverlap;
      } else {
        std::fprintf(stderr, "[error] source mode must be read, map, or map-overlap.\n");
        return 2;
      }
    } else {
      positional.push_back(argv[i]);
    }
  }
  argc = static_cast<int>(positional.size());
  argv = positional.data();
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: %s <ctx_model.onnx> <cipher.bin> [xor_key_hex] [input.raw answer_run.raw] "
                 "[--source-mode read|map|map-overlap]\n",
                 argv[0]);
    return 2;
  }
  const std::filesystem::path ctx_model(argv[1]);
  const char* cipher_path = argv[2];
  const uint8_t key = ParseKey(argc >= 4 ? argv[3] : nullptr);
  // Optional real-input / answer-output pair. Both or neither.
  const char* input_raw = (argc >= 6) ? argv[4] : nullptr;
  const char* answer_raw = (argc >= 6) ? argv[5] : nullptr;
  if ((argc == 5) || (argc > 6)) {
    std::fprintf(stderr,
                 "[error] input.raw and answer_run.raw must be given together (got %d arg(s)).\n",
                 argc - 1);
    return 2;
  }

  // Fail fast if the loaded runtime doesn't support ORT_API_VERSION — must run
  // before Ort::GetApi(), which would otherwise dereference null on <1.28.
  if (!encapp::EnsureRuntimeApiAvailable()) return 1;

  const OrtApi& c_api = Ort::GetApi();

  try {
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "run_app");
    QnnLibraryGuard library(env);

    // Everything touching the QNN EP plugin library (SessionOptions, Session,
    // and every Ort::Value from it) must be destroyed before
    // the library guard unloads it — hence this
    // nested scope, which closes before the guard.
    int rs_call_count = 0;
    size_t rs_bytes_returned = 0;
    size_t num_outputs_returned = 0;
    {
      ReadState rs;  // Must outlive all options/sessions that reference it.
      rs.key = key;
      rs.cipher_path = cipher_path;
      rs.source_mode = source_mode;
      Ort::SessionOptions session_options;
      std::unordered_map<std::string, std::string> ep_options;
      ep_options["backend_type"] = "htp";
      const bool has_htp = encapp::AppendQnnEp(env, session_options, ep_options);

      // Fail fast if there's no real HTP device — run_app only works on ARM64.
      if (!has_htp) {
        std::fprintf(stderr,
                     "[error] no HTP (NPU) device available — run_app requires real QNN HTP "
                     "hardware and only runs on ARM64. This host reports a compile-only CPU "
                     "device (expected on x86_64); use prepare_app there instead.\n");
        return 1;
      }

      auto* set_fn =
          Ort::Experimental::Get_OrtApi_SessionOptions_SetEpContextDataReadFunc_SinceV28_Fn(&c_api);
      if (set_fn == nullptr) {
        std::fprintf(stderr,
                     "[error] SetEpContextDataReadFunc_SinceV28 not available — "
                     "ORT runtime is older than 1.28.\n");
        return 1;
      }
      if (auto* st = set_fn(session_options, ReadCb, &rs)) {
        Ort::ThrowOnError(st);
      }

      using Clock = std::chrono::steady_clock;
      std::fprintf(stderr, "[run] requested source mode: %s\n", SourceModeName(source_mode));
      const auto init_begin = Clock::now();
      Ort::Session session(env, ctx_model.c_str(), session_options);
      const auto session_complete = Clock::now();
      rs.WaitForCleanup();
      const auto init_complete = Clock::now();
      std::fprintf(stdout,
                   "[run] initialization: session=%.3f ms, total=%.3f ms (includes source cleanup)\n",
                   std::chrono::duration<double, std::milli>(session_complete - init_begin).count(),
                   std::chrono::duration<double, std::milli>(init_complete - init_begin).count());

      if (rs.call_count == 0) {
        std::fprintf(stderr,
                     "[error] read callback never fired — the model may not have an "
                     "external _qnn.bin, or file mapping bypassed the callback.\n");
        return 1;
      }

      // With input.raw/answer_run.raw: run on that input and dump the output
      // for a separate tool to compare. Without: run on zeroed inputs (only
      // checks decrypt+load+run works).
      if (input_raw != nullptr) {
        std::vector<float> actual;
        if (!encapp::RunWithFloatInput(session, input_raw, actual)) {
          return 1;
        }
        if (!encapp::WriteFloatRaw(answer_raw, actual)) {
          return 1;
        }

        rs_call_count = rs.call_count;
        rs_bytes_returned = rs.bytes_returned;
        num_outputs_returned = 1;

        std::fprintf(stdout,
                     "[run] OK: read callback fired %d time(s), decrypted %zu bytes "
                     "(key=0x%02x)\n",
                     rs_call_count, rs_bytes_returned, key);

        const size_t show = actual.size() < 5 ? actual.size() : 5;
        std::fprintf(stdout, "[run] first %zu output value(s):", show);
        for (size_t i = 0; i < show; ++i) std::fprintf(stdout, " %g", actual[i]);
        std::fprintf(stdout, "\n");
        std::fprintf(stdout, "[run] answer written: %zu float value(s) -> \"%s\"\n",
                     actual.size(), answer_raw);
      } else {
        // No answer to write — just prove the decrypted context binary loads
        // and runs.
        Ort::AllocatorWithDefaultOptions allocator;
        const size_t num_inputs = session.GetInputCount();
        const size_t num_outputs = session.GetOutputCount();

        std::vector<std::string> input_name_storage;
        std::vector<Ort::Value> input_values;
        for (size_t i = 0; i < num_inputs; ++i) {
          Ort::AllocatedStringPtr name = session.GetInputNameAllocated(i, allocator);
          input_name_storage.emplace_back(name.get());

          Ort::TypeInfo ti = session.GetInputTypeInfo(i);
          auto tsi = ti.GetTensorTypeAndShapeInfo();
          std::vector<int64_t> shape = tsi.GetShape();
          size_t count = 1;
          for (auto& d : shape) {
            if (d < 0) d = 1;  // pin dynamic dims to 1
            count *= static_cast<size_t>(d);
          }
          const auto elem_type = tsi.GetElementType();

          Ort::Value v = Ort::Value::CreateTensor(allocator, shape.data(), shape.size(), elem_type);
          void* raw = v.GetTensorMutableRawData();
          const size_t total_bytes = count * ElemSize(elem_type);
          if (raw != nullptr && total_bytes > 0) std::memset(raw, 0, total_bytes);
          input_values.emplace_back(std::move(v));
        }
        std::vector<const char*> input_names;
        for (const auto& n : input_name_storage) input_names.push_back(n.c_str());

        std::vector<std::string> output_name_storage;
        for (size_t i = 0; i < num_outputs; ++i) {
          Ort::AllocatedStringPtr name = session.GetOutputNameAllocated(i, allocator);
          output_name_storage.emplace_back(name.get());
        }
        std::vector<const char*> output_names;
        for (const auto& n : output_name_storage) output_names.push_back(n.c_str());

        std::vector<Ort::Value> outputs =
            session.Run(Ort::RunOptions{nullptr},
                        input_names.data(), input_values.data(), input_values.size(),
                        output_names.data(), output_names.size());

        rs_call_count = rs.call_count;
        rs_bytes_returned = rs.bytes_returned;
        num_outputs_returned = outputs.size();

        std::fprintf(stdout,
                     "[run] OK: read callback fired %d time(s), decrypted %zu bytes; "
                     "inference produced %zu output tensor(s) (key=0x%02x)\n",
                     rs_call_count, rs_bytes_returned, num_outputs_returned, key);
        std::fprintf(stdout,
                     "[run] NOTE: ran with zeroed inputs — no answer file written. Pass "
                     "input.raw + answer_run.raw to dump output for comparison.\n");
      }
      // session, outputs, input_values, session_options are destroyed here,
      // while the QNN EP library is still loaded.
    }

    return 0;
  } catch (const Ort::Exception& e) {
    std::fprintf(stderr, "[error] Ort exception: %s\n", e.what());
    return 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[error] exception: %s\n", e.what());
    return 1;
  }
}

#else  // ORT_API_VERSION < 28

int main(int, char**) {
  std::fprintf(stderr,
               "[error] run_app requires ORT_API_VERSION >= 28 (ONNX Runtime 1.28+); "
               "this build was compiled against API version %d.\n",
               static_cast<int>(ORT_API_VERSION));
  return 1;
}

#endif  // ORT_API_VERSION >= 28
