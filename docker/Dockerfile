# flito-server for RTX 30, 40 and 50. Weights are not included: see compose.yaml.
#   docker build -t flito:latest -f docker/Dockerfile .
FROM nvidia/cuda:13.3.0-devel-ubuntu24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential g++-14 cmake ninja-build zlib1g-dev libjpeg-turbo8-dev \
 && rm -rf /var/lib/apt/lists/*
ENV CC=gcc-14 CXX=g++-14 CUDAHOSTCXX=g++-14
WORKDIR /src
COPY . .
# GGML_NATIVE=OFF: the image also runs on other CPUs than the one it was built on (AVX2 is needed)
RUN cmake -S . -B /build -G Ninja -DFLITO_GGML_CUDA=OFF -DGGML_NATIVE=OFF && ninja -C /build flito-server flito-cli flito-quantize

FROM nvidia/cuda:13.3.0-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 libstdc++6 python3 python3-numpy && rm -rf /var/lib/apt/lists/*
COPY --from=build /build/flito-server /build/flito /build/flito-quantize /usr/local/bin/
COPY tools/*.py /opt/flito/tools/
RUN ln -s /opt/flito/tools/get_models.py /usr/local/bin/get-models && chmod +x /opt/flito/tools/get_models.py
COPY NOTICE /
COPY ui /ui
# CUDA's libraries compile some kernels for new cards on first use, which takes seconds: mount a volume here to keep them
ENV CUDA_CACHE_PATH=/cache
EXPOSE 8098
HEALTHCHECK --interval=10s --timeout=3s --start-period=5s CMD curl -fsS http://127.0.0.1:8098/v1/health
ENTRYPOINT ["flito-server", "--host", "0.0.0.0", "--ui", "/ui"]
CMD ["--models", "/models"]
