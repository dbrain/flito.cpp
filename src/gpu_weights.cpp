#include "gpu_weights.hpp"
#include <algorithm>
#include <cstdlib>

// One computing, one uploading; a third made no difference. FLITO_SLOTS overrides it, for measuring what streaming costs.
static int slot_count() { const char * e = getenv("FLITO_SLOTS"); return e ? std::max(2, atoi(e)) : 2; }

static size_t aligned(size_t n) { return (n + 255) / 256 * 256; }

GpuWeights::GpuWeights(const Weights & file, const std::string & component, const std::string & blocks, int passes, int slots)
    : file_(file), prefix_(component), block_name_(blocks.empty() ? "" : blocks + "."), host_(file.tensors(component)) {
    CUDA_CHECK(cudaStreamCreate(&compute_));
    CUDA_CHECK(cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking)); // uploads do not hold up other work
    size_t total = 0;
    std::vector<std::pair<std::string, ggml_tensor *>> rest;
    std::vector<size_t> bytes;
    for (auto & [name, t] : host_) {
        if (!block_name_.empty() && name.rfind(block_name_, 0) == 0) {
            const size_t b = std::stoul(name.substr(block_name_.size()));
            if (ranges_.size() <= b) { ranges_.resize(b + 1); bytes.resize(b + 1); }
            Range & r = ranges_[b];
            const char * p = (const char *) t->data, * e = p + ggml_nbytes(t);
            r.begin = r.begin ? std::min(r.begin, p) : p;
            r.end = std::max(r.end, e);
            bytes[b] += ggml_nbytes(t);
        } else {
            rest.push_back({ name, t });
            resident_at_[name] = total;
            total += aligned(ggml_nbytes(t));
        }
    }
    size_t largest = 0;
    for (size_t b = 0; b < ranges_.size(); b++) {
        const size_t n = ranges_[b].end - ranges_[b].begin;
        if (n > bytes[b] + bytes[b] / 8 + 65536) throw std::runtime_error("GGUF: the tensors of " + prefix_ + "." + block_name_ + std::to_string(b) + " are not stored together");
        largest = std::max(largest, n);
    }
    resident_ = DeviceArray<char, false>(total);
    for (auto & [name, t] : rest)
        CUDA_CHECK(cudaMemcpyAsync(resident_ + resident_at_[name], t->data, ggml_nbytes(t), cudaMemcpyHostToDevice, copy_));
    cudaEvent_t e;
    CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventRecord(e, copy_));
    CUDA_CHECK(cudaStreamWaitEvent(compute_, e, 0));
    CUDA_CHECK(cudaEventDestroy(e)); // released once it has completed

    uses_ = (int) ranges_.size() * passes;
    slots_.resize(std::min<size_t>(slots ? std::max(slots, 2) : slot_count(), ranges_.size()));
    for (Slot & s : slots_) {
        s.data = DeviceArray<char, false>(aligned(largest));
        CUDA_CHECK(cudaEventCreateWithFlags(&s.uploaded, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming));
    }
    for (int i = 0; i < (int) slots_.size(); i++) upload(i);
}

GpuWeights::~GpuWeights() {
    release_blocks();
    cudaStreamDestroy(copy_);
    cudaStreamDestroy(compute_);
}
void GpuWeights::release_blocks() {
    cudaStreamSynchronize(copy_);
    cudaStreamSynchronize(compute_);
    for (Slot & s : slots_) { cudaEventDestroy(s.uploaded); cudaEventDestroy(s.done); }
    slots_.clear();
}

void GpuWeights::upload(int use) {
    if (use >= uses_) return;
    const int block = use % (int) ranges_.size();
    Slot & s = slots_[use % slots_.size()];
    if (s.block == block) return; // everything fits
    if (s.block >= 0) CUDA_CHECK(cudaStreamWaitEvent(copy_, s.done, 0));
    CUDA_CHECK(cudaMemcpyAsync(s.data, ranges_[block].begin, ranges_[block].end - ranges_[block].begin, cudaMemcpyHostToDevice, copy_));
    CUDA_CHECK(cudaEventRecord(s.uploaded, copy_));
    s.block = block;
}
void GpuWeights::enter(int block) {
    Slot & s = slots_[used_ % slots_.size()];
    if (s.block != block) throw std::runtime_error("weight streaming: blocks used out of order");
    CUDA_CHECK(cudaStreamWaitEvent(compute_, s.uploaded, 0));
}
void GpuWeights::leave(int) {
    CUDA_CHECK(cudaEventRecord(slots_[used_ % slots_.size()].done, compute_));
    upload(used_ + (int) slots_.size());
    used_++;
}

bool GpuWeights::has(const std::string & name) const { return host_.count(name) != 0; }
GpuWeights::Tensor GpuWeights::get(const std::string & name, std::initializer_list<int64_t> ne) const {
    auto it = host_.find(name);
    if (it == host_.end()) throw std::runtime_error("missing tensor " + prefix_ + "." + name);
    const ggml_tensor * t = it->second;
    int i = 0;
    for (int64_t d : ne) if (t->ne[i++] != d) throw std::runtime_error("unexpected shape of " + prefix_ + "." + name);
    auto r = resident_at_.find(name);
    if (r != resident_at_.end()) return { resident_.p + r->second, t->type, t->ne, file_.arranged(t) };
    const int block = std::stoi(name.substr(block_name_.size()));
    if (slots_.empty()) throw std::runtime_error(prefix_ + "." + name + ": the blocks were released");
    const Slot & s = slots_[used_ % slots_.size()];
    if (s.block != block) throw std::runtime_error(prefix_ + "." + name + " is not on the GPU now");
    return { s.data.p + ((const char *) t->data - ranges_[block].begin), t->type, t->ne, file_.arranged(t) };
}
const float * GpuWeights::f32(const std::string & name, std::initializer_list<int64_t> ne) const {
    const Tensor t = get(name, ne);
    if (t.type != GGML_TYPE_F32) throw std::runtime_error(prefix_ + "." + name + " must be F32");
    return (const float *) t.p;
}
