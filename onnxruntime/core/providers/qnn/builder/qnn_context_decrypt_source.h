// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include "onnxruntime_experimental_c_api.h"

#if defined(QNN_EP_DECRYPT_SOURCE_IMPLEMENTATION) && defined(_WIN32)
#define QNN_EP_DECRYPT_SOURCE_EXPORT __declspec(dllexport)
#else
#define QNN_EP_DECRYPT_SOURCE_EXPORT
#endif

// Private Windows binding, not an ORT public API. The app supplies both decoders.
// Register the provider before calling these helpers. ORT does not own callback state.
// A binding may be shared by sessions; retain it, the app state and the provider module
// until all referencing options and sessions are released. Release it before unloading the provider.
struct QnnEpDecryptSourceBinding;

using QnnEpDecryptFromSourceFunc =
    OrtStatus*(ORT_API_CALL*)(void* app_state, const char* name,
                              const void* ciphertext, size_t ciphertext_bytes,
                              OrtAllocator* allocator, void** plaintext,
                              size_t* plaintext_bytes);

// Register the returned bridge and binding with the existing ORT named-buffer read callback.
// That API supplies only a name; this binding also lets the EP pass mapped source bytes.
// With mapping support and a validated external path, the EP automatically maps the
// encrypted file read-only and calls decrypt_from_source. Otherwise it calls legacy_read.
// Any source mapping, decoder or output-validation failure releases the source view
// before one legacy_read call with the original name and app_state.
// Successful output is an independent allocation from allocator, never source or a subrange;
// EpContextBuffer owns it after Read(). Ciphertext and plaintext sizes may differ.
// The decoder must finish all source reads, including workers, before returning or throwing.
// The app cleans up its output on error or exception; the EP must not free a stale pointer.
// On success with invalid output (null or zero size), the EP frees any returned allocation.
extern "C" QNN_EP_DECRYPT_SOURCE_EXPORT OrtStatus* ORT_API_CALL QnnEpCreateDecryptSourceBinding(
    OrtReadNamedBufferFunc legacy_read, QnnEpDecryptFromSourceFunc decrypt_from_source,
    void* app_state, QnnEpDecryptSourceBinding** binding,
    OrtReadNamedBufferFunc* read_bridge) noexcept;

// Release the binding after all referencing options and sessions have been released.
extern "C" QNN_EP_DECRYPT_SOURCE_EXPORT void ORT_API_CALL QnnEpReleaseDecryptSourceBinding(
    QnnEpDecryptSourceBinding* binding) noexcept;

#undef QNN_EP_DECRYPT_SOURCE_EXPORT
