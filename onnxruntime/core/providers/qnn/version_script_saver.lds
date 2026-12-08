# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

VERS_1.0 {
  global:
    CreateEpFactories;
    ReleaseEpFactory;
    extern "C++" {
      "pal::dynamicloading::dlOpen(char const*, int)";
      "pal::dynamicloading::dlSym(void*, char const*)";
      "pal::dynamicloading::dlClose(void*)";
      "pal::dynamicloading::dlError()";
    };
  local:
    *;
};
