# node for shared Jetson-class boards: llama.cpp (CUDA) and the node in one image, nothing on the host.
# Built on the board by scripts/deploy_node_docker.sh from a context holding llama.cpp/ (the Spark's
# third_party/llama.cpp without build/ and .git, so every device runs the campaign's commit) and this file.
#
#   docker build --network host --build-arg BASE=nvcr.io/nvidia/l4t-jetpack:r36.4.0 --build-arg CUDA_ARCH=87 -t slm-bench-node:<commit> .
#
# Jetson Thor (JetPack 7) takes the standard arm64 CUDA image instead, e.g. BASE=nvcr.io/nvidia/cuda:13.2.1-devel-ubuntu24.04
# and CUDA_ARCH=110. Its Ubuntu 24.04 Python refuses system-wide pip installs unless told otherwise (PEP 668).
#
# The host keeps ~/slm-bench as plain data: models/ and logs/ are mounted, and slmbench/ read-only so new
# code reaches the node on its next restart.
ARG BASE=nvcr.io/nvidia/l4t-jetpack:r36.4.0
FROM ${BASE} AS build
ARG CUDA_ARCH=87
# a slow resolver: retry fetches rather than fail a half-hour build
RUN echo 'Acquire::Retries "8";' > /etc/apt/apt.conf.d/80-retries \
    && apt-get update && apt-get install -y --no-install-recommends build-essential cmake git \
    && rm -rf /var/lib/apt/lists/*
COPY llama.cpp /src/llama.cpp
# libcuda comes from the host's driver, mounted by the NVIDIA runtime only when a container runs: link the
# toolkit's stub (soname libcuda.so.1) so the binaries name it, and the real one is found at run time. Executables
# linking a library that needs libcuda.so.1 look for that file name, so give the stub it (build stage only)
RUN STUBS=$(dirname "$(find /usr/local/cuda/ -path '*stubs/libcuda.so' | head -1)") \
    && ln -sf libcuda.so "$STUBS/libcuda.so.1" \
    && cmake -S /src/llama.cpp -B /src/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH} \
        -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
        "-DCMAKE_SHARED_LINKER_FLAGS=-L$STUBS -Wl,--no-as-needed -lcuda -Wl,--as-needed" \
        "-DCMAKE_EXE_LINKER_FLAGS=-L$STUBS -Wl,-rpath-link,$STUBS" \
    && cmake --build /src/build -j"$(nproc)" --target llama-server llama-bench

FROM ${BASE}
RUN echo 'Acquire::Retries "8";' > /etc/apt/apt.conf.d/80-retries \
    && apt-get update && apt-get install -y --no-install-recommends python3-pip curl \
    && rm -rf /var/lib/apt/lists/* \
    && PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install --no-cache-dir fastapi "uvicorn[standard]" httpx psutil pydantic
COPY --from=build /src/build/bin /work/third_party/llama.cpp/build/bin
ENV LD_LIBRARY_PATH=/work/third_party/llama.cpp/build/bin${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
WORKDIR /work
CMD ["python3", "-m", "slmbench.node"]
