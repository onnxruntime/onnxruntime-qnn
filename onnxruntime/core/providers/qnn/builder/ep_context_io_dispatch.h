// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <string>
#include <memory>

#include "core/providers/qnn/ort_api.h"
#include "core/providers/qnn/ort_api_runtime_capabilities.h"

namespace onnxruntime {
namespace qnn {

// Owns default-allocator output without copying; the allocator is owned by ORT.
class EpContextBuffer {
  using OwnedBufferPtr = std::unique_ptr<void, Ort::detail::AllocatedFree>;

 public:
  char* data() const noexcept { return static_cast<char*>(data_.get()); }

  size_t size() const noexcept { return data_ ? size_ : 0; }

  void Adopt(void* data, size_t size, OrtAllocator* allocator) noexcept {
    data_ = OwnedBufferPtr(data, Ort::detail::AllocatedFree(allocator));
    size_ = size;
  }

 private:
  OwnedBufferPtr data_{nullptr, Ort::detail::AllocatedFree(nullptr)};
  size_t size_ = 0;
};

// Owns the App-provided EPContext read/write callbacks resolved from a session options object.
// Constructed once per session by QnnEp; not thread-safe (callers must serialize concurrent
// Read/Write calls).
//
// On pre-v28 ORT, or when the runtime is older than v28, this is a no-op stub;
// HasReadCallback()/HasWriteCallback() always return false. Callers can use this class
// unconditionally without macro guards.
//
// Scope: only the routed EPContext binary ("_qnn.bin"/EP_CACHE_CONTEXT, and multi-SoC's
// context-binary-list buffers) is covered. The QNN IR-serializer ".dlc" (IR serializer backend,
// Genie's DlcConfig_create) is read/written directly against disk and is not encrypted here.
class EpContextIoDispatch {
 public:
  // Creates a dispatch without application callbacks.
  // Session-bound callers must use the constructor below and supply the runtime-negotiated
  // capabilities explicitly.
  EpContextIoDispatch() noexcept;

  // Resolves the callbacks from `session_options`. Never throws.
  //
  // `runtime_capabilities` is negotiated with the loaded runtime by QnnEpFactory. The EPContext
  // encryption APIs require ORT API v28; calling them against an older runtime reads past the
  // end of that runtime's OrtApi struct instead of cleanly throwing. This constructor asks the
  // shared named capability before touching Ort::Experimental::EpContextConfig, so feature code
  // does not duplicate a raw API-version guard. There is intentionally no default value: a
  // session-bound caller must supply the factory's negotiated capabilities.
  //
  // The source is the encrypted external context file mapped read-only by the provider.
  // A source callback borrows those bytes; a legacy read callback receives only the name.
  // Both callbacks return independent plaintext allocated with the ORT allocator.
  //
  // The optional logger must outlive this dispatch. It receives callback-resolution
  // warnings and the source failure reason before a legacy fallback.
  explicit EpContextIoDispatch(const OrtSessionOptions& session_options,
                               const OrtApiRuntimeCapabilities& runtime_capabilities,
                               const Ort::Logger* logger = nullptr) noexcept;
  ~EpContextIoDispatch() = default;

  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(EpContextIoDispatch);

  bool HasReadCallback() const noexcept;
  bool HasWriteCallback() const noexcept;
  bool HasSourceReadCallback() const noexcept;

  // Precondition: HasReadCallback(). Adopts valid successful output without copying.
  // Automatically maps a source-aware binding's validated external path when supported.
  // Source failure releases the view before one legacy read. Only valid success replaces out.
  // On callback error or exception, the callback cleans up its own failed output.
  // validated_external_path uses the existing context loader's path representation.
  Ort::Status Read(const std::string& file_name, EpContextBuffer& out,
                   const std::string& validated_external_path = "") const;

  // Precondition: HasWriteCallback(). Logs INFO with byte count on success.
  Ort::Status Write(const std::string& name,
                    const void* buffer,
                    size_t buffer_size,
                    const Ort::Logger& logger) const;

 private:
#if ORT_API_HAS_EPCONTEXT_ENCRYPTION
  Ort::Experimental::EpContextConfig config_;
  OrtReadNamedBufferFunc read_fn_ = nullptr;
  void* read_state_ = nullptr;
  OrtWriteNamedBufferFunc write_fn_ = nullptr;
  void* write_state_ = nullptr;
#endif
  const Ort::Logger* logger_ = nullptr;
};

}  // namespace qnn
}  // namespace onnxruntime
