# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Load production RPCMEM code against synthetic FastRPC shared libraries."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]

# Replace the ORT service boundary with dlopen/dlsym. The RPCMEM declarations,
# loader, symbol requirements, and public library API come from production code.
ORT_SHIM = r"""
#pragma once
#include <cstddef>
#include <dlfcn.h>
#include <stdexcept>
#include <string>

using ORTCHAR_T = char;
#define ORT_TSTR(value) value
#define ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(Type) \
    Type(const Type&) = delete; \
    Type& operator=(const Type&) = delete; \
    Type(Type&&) = delete; \
    Type& operator=(Type&&) = delete
#define ORT_CXX_API_THROW(message, code) throw std::runtime_error(message)
#define ORT_CXX_LOG(...) ((void)0)
#define RETURN_IF_ERROR(expression) \
    do { auto status = (expression); if (!status.IsOK()) return status; } while (0)

namespace Ort {
class Status {
 public:
    Status() = default;
    explicit Status(const char* message) : message_(message) {}
    bool IsOK() const { return message_.empty(); }
    const std::string& GetErrorMessage() const { return message_; }
 private:
    std::string message_;
};
}

namespace onnxruntime {
inline Ort::Status OrtLoadDynamicLibrary(const std::string& path, bool global, void** handle) {
    *handle = dlopen(path.c_str(), RTLD_NOW | (global ? RTLD_GLOBAL : RTLD_LOCAL));
    return *handle ? Ort::Status() : Ort::Status(dlerror());
}
inline Ort::Status OrtUnloadDynamicLibrary(void* handle) {
    return dlclose(handle) == 0 ? Ort::Status() : Ort::Status(dlerror());
}
inline Ort::Status OrtGetSymbolFromLibrary(void* handle, const std::string& name, void** symbol) {
    dlerror();
    *symbol = dlsym(handle, name.c_str());
    const char* error = dlerror();
    return error ? Ort::Status(error) : Ort::Status();
}
}
"""

FASTRPC_SOURCE = r"""
#include <cstddef>
#include <cstdint>
#include <cstdlib>

extern "C" {
#ifndef MISSING_ALLOC
void* rpcmem_alloc(int, uint32_t, int size) { return std::malloc(size); }
#endif
#ifndef MISSING_FREE
void rpcmem_free(void* buffer) { std::free(buffer); }
#endif
#ifndef MISSING_TO_FD
int rpcmem_to_fd(void* buffer) { return buffer ? 7 : -1; }
#endif
#ifdef WITH_REGISTER2
void remote_register_buf_attr2(void*, size_t, int, int) {}
#endif
#ifdef WITH_REGISTER1
void remote_register_buf_attr(void*, int, int, int) {}
#endif
}
"""

HARNESS_SOURCE = r"""
#include "core/providers/qnn/rpcmem_library.h"
#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
    try {
        onnxruntime::qnn::RpcMemLibrary library;
        const auto& api = library.Api();
        void* buffer = api.alloc(25, 1, 16);
        if (!buffer) return 2;
        std::memset(buffer, 0x5a, 16);
        const int fd = api.to_fd(buffer);
        api.free(buffer);
        if (fd != 7) return 3;
        const bool expect_registration = argc > 1 && std::strcmp(argv[1], "registered") == 0;
        if ((api.register_buf != nullptr) != expect_registration) return 4;
        std::puts("RPCMEM allocation, fd lookup, and free succeeded");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
"""


@unittest.skipUnless(sys.platform == "linux" and shutil.which("g++"), "Requires Linux and g++")
class RpcMemLibraryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workspace = tempfile.TemporaryDirectory(prefix="qnn-rpcmem-test-")
        cls.addClassCleanup(cls.workspace.cleanup)
        cls.root = Path(cls.workspace.name)
        include = cls.root / "include/core/providers/qnn"
        include.mkdir(parents=True)
        (include / "ort_api.h").write_text(ORT_SHIM)
        harness = cls.root / "main.cc"
        harness.write_text(HARNESS_SOURCE)
        cls.library_source = cls.root / "fastrpc.cc"
        cls.library_source.write_text(FASTRPC_SOURCE)
        cls.executable = cls.root / "rpcmem_test"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-I",
                str(cls.root / "include"),
                "-I",
                str(ROOT / "onnxruntime"),
                str(ROOT / "onnxruntime/core/providers/qnn/rpcmem_library.cc"),
                str(harness),
                "-ldl",
                "-o",
                str(cls.executable),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def run_with_symbols(self, *defines, registration=False):
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            subprocess.run(
                [
                    "g++",
                    "-shared",
                    "-fPIC",
                    *[f"-D{define}" for define in defines],
                    str(self.library_source),
                    "-o",
                    str(Path(directory) / "libcdsprpc.so"),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            )
            environment = dict(os.environ, LD_LIBRARY_PATH=directory)
            return subprocess.run(
                [str(self.executable), "registered" if registration else "optional"],
                env=environment,
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )

    def test_modern_registration_api_remains_available(self):
        result = self.run_with_symbols("WITH_REGISTER2", registration=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_legacy_library_supports_shared_allocations(self):
        result = self.run_with_symbols("WITH_REGISTER1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_minimal_allocation_api_is_sufficient(self):
        result = self.run_with_symbols()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_required_allocation_symbols_are_enforced(self):
        for define, symbol in [
            ("MISSING_ALLOC", "rpcmem_alloc"),
            ("MISSING_FREE", "rpcmem_free"),
            ("MISSING_TO_FD", "rpcmem_to_fd"),
        ]:
            with self.subTest(symbol=symbol):
                result = self.run_with_symbols("WITH_REGISTER2", define)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"Failed to get symbol {symbol}.", result.stderr)


if __name__ == "__main__":
    unittest.main()
