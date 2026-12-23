// One component's weights on the GPU, without ggml. Repeated blocks can be streamed from pinned RAM through a few slots:
// while one block computes, the next is uploaded, so a network needs the memory of a few blocks instead of all of them.
#pragma once
#include "gpu.hpp"
#include "weights.hpp"
#include <initializer_list>
#include <vector>

class GpuWeights {
public:
    // blocks: name of the repeated part ("blocks" for blocks.0. ...), "" for none. It is run through 'passes' times.
    // slots: blocks on the GPU at a time, 0 for the usual two; with as many as there are blocks each is uploaded once.
    // The upload starts right away and does not block, so weights can be loaded while another network still computes.
    GpuWeights(const Weights & file, const std::string & component, const std::string & blocks = "", int passes = 1, int slots = 0);
    ~GpuWeights();
    GpuWeights(const GpuWeights &) = delete;

    void enter(int block); // before the first use of a block's weights; blocks must come in order
    void leave(int block); // after the last

    cudaStream_t stream() const { return compute_; } // work on this one may use the weights once their upload is done

    void release_blocks(); // frees the slots; only the tensors outside the blocks stay usable

    struct Tensor { const void * p; ggml_type type; const int64_t * ne; bool arranged; };
    // Full name inside the component. Throws if missing, not loaded now, or not of shape ne.
    Tensor get(const std::string & name, std::initializer_list<int64_t> ne = {}) const;
    bool   has(const std::string & name) const;
    const float * f32(const std::string & name, std::initializer_list<int64_t> ne = {}) const; // same, and must be F32
private:
    struct Slot { DeviceArray<char, false> data; cudaEvent_t uploaded = nullptr, done = nullptr; int block = -1; };
    struct Range { const char * begin = nullptr; const char * end = nullptr; };
    void upload(int use);

    const Weights & file_;
    std::string prefix_, block_name_;
    std::unordered_map<std::string, ggml_tensor *> host_;
    std::vector<Range> ranges_;               // host bytes of each block
    std::unordered_map<std::string, size_t> resident_at_;
    DeviceArray<char, false> resident_;
    std::vector<Slot> slots_;
    cudaStream_t compute_ = nullptr, copy_ = nullptr;
    int uses_ = 0, used_ = 0;                 // blocks to run in total, blocks run so far
};
