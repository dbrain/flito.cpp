// Device memory that counts itself, and a stage timer with peak VRAM.
#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <thread>

inline void cuda_check(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
#define CUDA_CHECK(x) cuda_check((x), #x)

// Memory from the driver's pool costs nearly nothing to get and to give back. Both happen in the order of the default stream,
// which waits for the other streams and they for it, so an array may go out of scope while the GPU still works on it.
// Streams made with cudaStreamNonBlocking are outside that order: what they touch must not come from the pool.
inline cudaMemPool_t gpu_pool() { cudaMemPool_t p; CUDA_CHECK(cudaDeviceGetDefaultMemPool(&p, 0)); return p; }
inline void keep_gpu_pool() { unsigned long long all = ~0ull; CUDA_CHECK(cudaMemPoolSetAttribute(gpu_pool(), cudaMemPoolAttrReleaseThreshold, &all)); }
inline void trim_gpu_pool() { CUDA_CHECK(cudaStreamSynchronize(nullptr)); CUDA_CHECK(cudaMemPoolTrimTo(gpu_pool(), 0)); }

// RTX 40 and later: tensor cores are nearly twice as fast when they add up in half precision. FLITO_HALF_SUMS=0 turns their use off.
bool gpu_likes_half_sums(int device);
bool gpu_likes_half_sums(); // the calling thread's card

template <class T, bool Pooled = true> struct DeviceArray {
    T *    p = nullptr;
    size_t n = 0;

    DeviceArray() = default;
    explicit DeviceArray(size_t count) : n(count) { if (n) CUDA_CHECK(Pooled ? cudaMallocAsync(&p, n * sizeof(T), nullptr) : cudaMalloc(&p, n * sizeof(T))); }
    DeviceArray(DeviceArray && o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
    DeviceArray & operator=(DeviceArray && o) noexcept { std::swap(p, o.p); std::swap(n, o.n); return *this; }
    ~DeviceArray() { reset(); }
    void reset() { if (p) { if (Pooled) cudaFreeAsync(p, nullptr); else cudaFree(p); } p = nullptr; n = 0; }
    operator T *() const { return p; }
    void upload(const T * src)   { CUDA_CHECK(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice)); }
    void download(T * dst) const { CUDA_CHECK(cudaMemcpy(dst, p, n * sizeof(T), cudaMemcpyDeviceToHost)); }
};

// Samples this process's memory on the card through NVML every millisecond, CUDA context included. NVML reports host
// process ids, so a container needs --pid=host; without it the numbers stay 0.
// NVML indexes cards by itself, so the card is looked up by UUID or index: 'id', or else the first in CUDA_VISIBLE_DEVICES.
class VramMeter {
public:
    explicit VramMeter(std::string id = "");
    ~VramMeter();
    void   reset_peak() { peak_ = std::max(0ll, sample()); } // 0 before the first CUDA call
    double peak_gib() const { return peak_ / 1073741824.0; }
    double now_gib()  const { return std::max(0ll, sample()) / 1073741824.0; }
    double free_gib() const;
    std::string uuid() const;
    double speed() const; // cores times clock, to compare cards by; 0 if unknown
    std::string label;    // in front of what Stage prints
private:
    long long sample() const; // -1 if this process is not on the card
    void * device_ = nullptr;
    std::atomic<long long> peak_ { 0 };
    std::atomic<bool> stop_ { false };
    std::thread thread_;
};

// Prints seconds and peak VRAM of a scope.
class Stage {
public:
    Stage(VramMeter & m, const char * name) : m_(m), name_(name), t_(std::chrono::steady_clock::now()) { m_.reset_peak(); }
    ~Stage();
private:
    VramMeter & m_;
    const char * name_;
    std::chrono::steady_clock::time_point t_;
};
