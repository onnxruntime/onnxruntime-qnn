#_init and _fini should be local
VERS_1.0 {
  global:
    CreateEpFactories;
    ReleaseEpFactory;
    _ZN3pal14dynamicloading6dlOpenEPKci;
    _ZN3pal14dynamicloading5dlSymEPvPKc;
    _ZN3pal14dynamicloading7dlCloseEPv;
    _ZN3pal14dynamicloading7dlErrorEv;

  # Hide everything else.
  local:
    *;
};
