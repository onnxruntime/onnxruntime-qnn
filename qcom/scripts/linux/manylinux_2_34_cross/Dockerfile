FROM docker-registry.qualcomm.com/library/ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

ARG BUILD_USER
ARG BUILD_UID
ARG BUILD_GID

RUN apt-get update && apt-get install -y \
    build-essential ninja-build git wget curl patchelf \
    python3.10 python3.10-dev python3.10-venv \
    lsb-release software-properties-common gnupg ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# LLVM snapshot signing key fingerprint: 6084F3CF814B57C1CF12EFD515CF4D18AF4F7421
RUN wget -qO /etc/apt/trusted.gpg.d/apt.llvm.org.asc https://apt.llvm.org/llvm-snapshot.gpg.key \
    && echo "deb http://apt.llvm.org/jammy/ llvm-toolchain-jammy-20 main" \
       > /etc/apt/sources.list.d/llvm-20.list \
    && apt-get update && apt-get install -y lld-20 clang-20 llvm-20 \
    && rm -rf /var/lib/apt/lists/*

ENV ORT_LLVM_ROOT=/usr/lib/llvm-20/bin
ENV ORT_BUILD_PYTHON=python3.10

RUN groupadd -g $BUILD_GID $BUILD_USER && useradd -m -u $BUILD_UID -g $BUILD_USER $BUILD_USER

ARG ORT_NIGHTLY_BUILD=0
ENV ORT_NIGHTLY_BUILD=$ORT_NIGHTLY_BUILD

ARG ORT_VERSION_SUFFIX=
ENV ORT_VERSION_SUFFIX=$ORT_VERSION_SUFFIX
