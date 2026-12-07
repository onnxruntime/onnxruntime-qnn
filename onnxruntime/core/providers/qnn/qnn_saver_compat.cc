// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include <cstdint>
#include <dlfcn.h>

// QAIRT 2.53.0's Linux Saver references these PAL functions without linking their implementation.
namespace pal {
namespace dynamicloading {

__attribute__((visibility("default"))) void* dlOpen(const char* filename, int flags) {
  // PAL flags have different values from POSIX flags.
  constexpr int dl_now = 0x1;
  constexpr int dl_local = 0x2;
  constexpr int dl_global = 0x4;
  constexpr int dl_noload = 0x8;
  int native_flags = 0;
  if (flags & dl_now) native_flags |= RTLD_NOW;
  if (flags & dl_local) native_flags |= RTLD_LOCAL;
  if (flags & dl_global) native_flags |= RTLD_GLOBAL;
  if (flags & dl_noload) native_flags |= RTLD_NOLOAD;
  return ::dlopen(filename, native_flags);
}

__attribute__((visibility("default"))) void* dlSym(void* handle, const char* symbol) {
  // PAL's DL_DEFAULT sentinel is 0x4; POSIX uses RTLD_DEFAULT.
  if (handle == reinterpret_cast<void*>(static_cast<uintptr_t>(0x4))) {
    handle = RTLD_DEFAULT;
  }
  return ::dlsym(handle, symbol);
}

__attribute__((visibility("default"))) int dlClose(void* handle) {
  return handle ? ::dlclose(handle) : 0;
}

__attribute__((visibility("default"))) char* dlError() {
  return ::dlerror();
}

}  // namespace dynamicloading
}  // namespace pal
