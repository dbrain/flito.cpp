# flito-server for the RTX 3060 (sm_86). Weights are not included: mount a GGUF and pass --model.
#   docker build -t flito:latest -f docker/Dockerfile .
FROM nvidia/cuda:13.3.0-devel-ubuntu24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential g++-14 cmake ninja-build zlib1g-dev libjpeg-turbo8-dev \
 && rm -rf /var/lib/apt/lists/*
ENV CC=gcc-14 CXX=g++-14 CUDAHOSTCXX=g++-14
WORKDIR /src
COPY . .
RUN cmake -S . -B /build -G Ninja && ninja -C /build flito-server flito-cli

FROM nvidia/cuda:13.3.0-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 libstdc++6 && rm -rf /var/lib/apt/lists/*
COPY --from=build /build/flito-server /build/flito /usr/local/bin/
COPY NOTICE /
COPY ui /ui
EXPOSE 8098
HEALTHCHECK --interval=10s --timeout=3s --start-period=5s CMD curl -fsS http://127.0.0.1:8098/v1/health
ENTRYPOINT ["flito-server", "--host", "0.0.0.0", "--ui", "/ui"]
