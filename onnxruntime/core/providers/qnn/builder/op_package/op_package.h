// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <string>
#include <string_view>

namespace onnxruntime {
namespace qnn {

// Description of a UDO (user-defined op) package to register with the QNN backend.
// Defined in its own tiny header so consumers (including unit tests) do not have to pull
// in qnn_backend_manager.h and its transitive QNN-EP-private "common" headers, which
// redefine ORT types (SafeIntExceptionHandler, NodeHashSet, ...) and conflict with the
// public ORT headers a test binary already includes.
struct OpPackage {
  std::string op_type;
  std::string path;
  std::string interface;
  std::string target;

  // Compares the configured values literally. Paths are not normalized: the loader, not the EP, resolves them, so
  // differently spelled paths are treated as different packages.
  bool operator==(const OpPackage& other) const {
    return op_type == other.op_type && path == other.path && interface == other.interface && target == other.target;
  }
  bool operator!=(const OpPackage& other) const { return !(*this == other); }

  // QNN package name used in op configs: the interface symbol without its "InterfaceProvider" suffix.
  std::string PackageName() const {
    constexpr std::string_view suffix = "InterfaceProvider";
    std::string_view name = interface;
    if (name.size() >= suffix.size() && name.substr(name.size() - suffix.size()) == suffix) {
      name.remove_suffix(suffix.size());
    }
    return std::string(name);
  }
};

}  // namespace qnn
}  // namespace onnxruntime
