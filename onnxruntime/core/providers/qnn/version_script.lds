#_init and _fini should be local
VERS_1.0 {
  global:
    CreateEpFactories;
    ReleaseEpFactory;
    # Optional PAL adapters are compiled only for Linux/QAIRT 2.53.
    extern "C++" {
      pal::dynamicloading::dlOpen*;
      pal::dynamicloading::dlSym*;
      pal::dynamicloading::dlClose*;
      pal::dynamicloading::dlError*;
    };

  # Hide everything else.
  local:
    *;
};
