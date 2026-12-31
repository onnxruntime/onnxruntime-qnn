// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

#include "core/providers/qnn/ort_api.h"

namespace onnxruntime {
namespace qnn {

// Qualcomm's PCI vendor ID. This identifies QNN memory devices and is distinct
// from QnnEpFactory::vendor_id_, which is the ACPI "QCOM" code.
inline constexpr uint32_t kQualcommPciVendorId = 0x5143;

// ORT API version of the first ORT release whose core knows the name "QnnShared" (and normalizes the deprecated
// "QnnHtpShared" to it in CreateMemoryInfo and CreateMemoryInfo_V2).
// TODO: confirm once the upstream "QnnShared" name ships: must equal ORT_API_VERSION of the first ORT release
// containing it.
inline constexpr uint32_t kQnnSharedMemoryInfoNameMinApiVersion = 33;

// Name this EP creates the QNN shared memory info with. It is "QnnHtpShared" while the EP still supports ORT runtimes
// older than kQnnSharedMemoryInfoNameMinApiVersion, because that is the only name their legacy CreateMemoryInfo API
// maps to this memory device; newer runtimes report it as "QnnShared" anyway. Once the EP's minimum supported ORT API
// version (QNN_EP_MIN_ORT_API_VERSION) reaches kQnnSharedMemoryInfoNameMinApiVersion, the EP uses "QnnShared".
const char* QnnSharedMemoryInfoName() noexcept;

// Creates the QNN shared memory info: CPU-addressable, HOST_ACCESSIBLE memory that QNN binds by mem handle.
// It is not HTP-specific: the HTP (RPCMEM) and DX12 shared-memory allocators and host-allocation imports all use this
// exact definition so ORT treats their tensors as the same memory device (and as CPU-compatible, so no copy is
// inserted).
// See QnnSharedMemoryInfoName() for the name it is created with.
inline OrtStatus* CreateQnnSharedMemoryInfo(const OrtApi& ort_api, OrtMemoryInfo** memory_info) {
  return ort_api.CreateMemoryInfo_V2(QnnSharedMemoryInfoName(),
                                     OrtMemoryInfoDeviceType_CPU,
                                     kQualcommPciVendorId,
                                     /*device_id*/ 0,
                                     OrtDeviceMemoryType_HOST_ACCESSIBLE,
                                     /*alignment*/ 0,
                                     OrtDeviceAllocator,
                                     memory_info);
}

// QNN shared-memory allocators expose CPU-addressable memory with the
// Qualcomm vendor ID and HOST_ACCESSIBLE memory type. ORT still treats this
// as a distinct memory device, so it needs an EP data transfer to stage
// tensors between the default CPU allocator and QNN shared memory.
class QnnHostAccessibleDataTransfer final : public OrtDataTransferImpl {
 public:
  QnnHostAccessibleDataTransfer(const OrtApi& ort_api_in, const OrtEpApi& ep_api_in);

 private:
  static bool IsQnnHostAccessibleMemory(const QnnHostAccessibleDataTransfer& impl,
                                        const OrtMemoryDevice* memory_device) noexcept;
  static bool IsDefaultCpuMemory(const QnnHostAccessibleDataTransfer& impl,
                                 const OrtMemoryDevice* memory_device) noexcept;
  static bool ORT_API_CALL CanCopyImpl(const OrtDataTransferImpl* this_ptr,
                                       const OrtMemoryDevice* src_memory_device,
                                       const OrtMemoryDevice* dst_memory_device) noexcept;
  static OrtStatus* ORT_API_CALL CopyTensorsImpl(OrtDataTransferImpl* this_ptr,
                                                 const OrtValue** src_tensors,
                                                 OrtValue** dst_tensors,
                                                 OrtSyncStream** streams,
                                                 size_t num_tensors) noexcept;
  static void ORT_API_CALL ReleaseImpl(OrtDataTransferImpl* this_ptr) noexcept;

  const OrtApi& ort_api;
  const OrtEpApi& ep_api;
};

}  // namespace qnn
}  // namespace onnxruntime
