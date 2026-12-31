#include "gpu.hpp"
#include <nvml.h>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <vector>

static void nvml_check(nvmlReturn_t r, const char * what) {
    if (r != NVML_SUCCESS) throw std::runtime_error(std::string(what) + ": " + nvmlErrorString(r));
}

bool gpu_likes_half_sums(int device) {
    static const std::vector<bool> yes = [] {
        int n = 0, major = 0, minor = 0;
        CUDA_CHECK(cudaGetDeviceCount(&n));
        std::vector<bool> v(n);
        const char * e = getenv("FLITO_HALF_SUMS");
        for (int d = 0; d < n; d++) {
            CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d));
            CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, d));
            v[d] = e ? atoi(e) != 0 : major * 10 + minor >= 89;
        }
        return v;
    }();
    return yes.at(device);
}
bool gpu_likes_half_sums() {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    return gpu_likes_half_sums(device);
}

VramMeter::VramMeter(std::string id) {
    setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 0); // number cards as NVML does; read by the first CUDA call
    nvml_check(nvmlInit_v2(), "nvmlInit");
    const char * v = getenv("CUDA_VISIBLE_DEVICES");
    if (id.empty()) id = v ? std::string(v).substr(0, std::string(v).find(',')) : "0";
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

std::string VramMeter::uuid() const {
    char s[NVML_DEVICE_UUID_V2_BUFFER_SIZE];
    nvml_check(nvmlDeviceGetUUID((nvmlDevice_t) device_, s, sizeof s), "nvmlDeviceGetUUID");
    return s;
}
double VramMeter::speed() const {
    unsigned cores = 0, mhz = 0;
    if (nvmlDeviceGetNumGpuCores((nvmlDevice_t) device_, &cores) != NVML_SUCCESS || nvmlDeviceGetMaxClockInfo((nvmlDevice_t) device_, NVML_CLOCK_SM, &mhz) != NVML_SUCCESS) return 0;
    return (double) cores * mhz;
}

Stage::~Stage() {
    cudaDeviceSynchronize();
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_).count();
    printf("  %s[%-12s] %8.1f ms   peak %.2f GiB   after %.2f GiB\n", m_.label.c_str(), name_, s * 1e3, m_.peak_gib(), m_.now_gib());
}
