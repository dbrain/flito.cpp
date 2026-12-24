#include "gpu.hpp"
#include <nvml.h>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>

static void nvml_check(nvmlReturn_t r, const char * what) {
    if (r != NVML_SUCCESS) throw std::runtime_error(std::string(what) + ": " + nvmlErrorString(r));
}

bool gpu_likes_half_sums() {
    static const bool yes = [] {
        if (const char * e = getenv("FLITO_HALF_SUMS")) return atoi(e) != 0;
        int device = 0, major = 0, minor = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
        CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
        return major * 10 + minor >= 89;
    }();
    return yes;
}

VramMeter::VramMeter() {
    setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 0); // number cards as NVML does; read by the first CUDA call
    nvml_check(nvmlInit_v2(), "nvmlInit");
    const char * v = getenv("CUDA_VISIBLE_DEVICES");
    std::string id = v ? std::string(v).substr(0, std::string(v).find(',')) : "0";
    nvmlDevice_t d;
    if (id.rfind("GPU-", 0) == 0) nvml_check(nvmlDeviceGetHandleByUUID(id.c_str(), &d), "nvmlDeviceGetHandleByUUID");
    else nvml_check(nvmlDeviceGetHandleByIndex_v2(atoi(id.c_str()), &d), "nvmlDeviceGetHandleByIndex");
    device_ = d;
    thread_ = std::thread([this] {
        while (!stop_) {
            long long u = sample(), p = peak_;
            while (u > p && !peak_.compare_exchange_weak(p, u)) {}
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });
}
VramMeter::~VramMeter() { stop_ = true; thread_.join(); nvmlShutdown(); }

long long VramMeter::sample() const {
    nvmlProcessInfo_t p[64];
    unsigned n = 64;
    if (nvmlDeviceGetComputeRunningProcesses((nvmlDevice_t) device_, &n, p) != NVML_SUCCESS) return -1;
    for (unsigned i = 0; i < n; i++) if (p[i].pid == (unsigned) getpid()) return (long long) p[i].usedGpuMemory;
    return -1;
}
double VramMeter::free_gib() const {
    nvmlMemory_t m;
    nvml_check(nvmlDeviceGetMemoryInfo((nvmlDevice_t) device_, &m), "nvmlDeviceGetMemoryInfo");
    return m.free / 1073741824.0;
}

Stage::~Stage() {
    cudaDeviceSynchronize();
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_).count();
    printf("  [%-12s] %8.1f ms   peak %.2f GiB   after %.2f GiB\n", name_, s * 1e3, m_.peak_gib(), m_.now_gib());
}
