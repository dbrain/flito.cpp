#include "gpu_weights.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <thread>

// One computing, one uploading; a third made no difference. FLITO_SLOTS overrides it, for measuring what streaming costs.
static int slot_count() { const char * e = getenv("FLITO_SLOTS"); return e ? std::max(2, atoi(e)) : 2; }

static size_t aligned(size_t n) { return (n + 255) / 256 * 256; }

namespace keep {

using Clock = std::chrono::steady_clock;

struct Held {
    int card;
    const Weights * file;
    std::string component;
    Stage stage;
    DeviceArray<char, false> data;     // the tensors outside the blocks, then the blocks
    std::vector<size_t> block_at;
    std::vector<cudaEvent_t> uploaded; // of each block, and at the end of the rest
    cudaStream_t copy = nullptr;
    std::shared_ptr<std::atomic<bool>> gone = std::make_shared<std::atomic<bool>>(false);
    ~Held() {
        cudaSetDevice(card); // any thread may be the last to let go
        if (copy) { cudaStreamSynchronize(copy); cudaStreamDestroy(copy); }
        for (cudaEvent_t e : uploaded) cudaEventDestroy(e);
        data.reset();
        *gone = true;
    }
};

namespace {

struct State {
    std::mutex m;
    Stage most = NONE;
    double spare = 0;
    std::function<double()> free_gib;
    std::vector<std::shared_ptr<Held>> held;
    Clock::time_point without[ALL + 1] {}; // until when a stage is done without
    size_t limit = 0;                      // of all that is held, until then
    Clock::time_point limited {};
    size_t bytes() const { size_t n = 0; for (auto & h : held) n += h->data.n; return n; }
};
State & state(int card) { static State * s = new State[CARDS]; return s[card]; } // never destroyed: CUDA may be gone before it
int this_card() { int d; CUDA_CHECK(cudaGetDevice(&d)); return d; }

struct Known { const char * component, * blocks; };
constexpr Known DRAWING[] = { { "text", "blocks" }, { "moss", "layers" }, { "refine", "" }, { "vae", "" } };
constexpr Known OTHERS[]  = { { "enc", "encoder.layer" }, { "adapt", "" }, { "dit", "transformer_blocks" }, { "mvox", "blocks" }, { "vox", "blocks" }, { "occ", "" },
                              { "mesh", "blocks" }, { "gs", "blocks" }, { "vit", "blocks" }, { "dpt", "" }, { "text", "blocks" }, { "rig", "" }, { "rig_joints", "" }, { "motion", "" } };

bool  is_drawing(const Weights & file) { return file.has("moss"); }
Stage stage_of(const Weights & file, const std::string & component) { return !is_drawing(file) ? ALL : component == "text" ? TEXT : DRAW; }
bool  may_stay(const State & s, Stage stage) { return stage <= s.most && Clock::now() >= s.without[stage]; }

// The last stage's largest network
auto least_worth(State & s, Stage after, bool idle) {
    auto worst = s.held.end();
    for (auto i = s.held.begin(); i != s.held.end(); ++i)
        if ((*i)->stage > after && (!idle || i->use_count() == 1) && (worst == s.held.end() || (*i)->stage > (*worst)->stage || ((*i)->stage == (*worst)->stage && (*i)->data.n > (*worst)->data.n))) worst = i;
    return worst;
}
bool give_up_one(State & s, Stage after) { // if nobody computes with it now
    const auto i = least_worth(s, after, true);
    if (i == s.held.end()) return false;
    s.held.erase(i);
    return true;
}
using Going = std::vector<std::shared_ptr<std::atomic<bool>>>;
void wait_for(const Going & going) { // a network that computes with them finishes first
    for (auto & g : going) while (!*g) std::this_thread::sleep_for(std::chrono::milliseconds(2));
}

} // namespace

Stage parse(const std::string & n) {
    for (Stage s : { NONE, TEXT, DRAW, ALL }) if (n == name(s)) return s;
    throw std::runtime_error("cannot keep '" + n + "': none, text, draw or all");
}
const char * name(Stage s) { return s == NONE ? "none" : s == TEXT ? "text" : s == DRAW ? "draw" : "all"; }

void configure(int card, Stage most, double spare, std::function<double()> free_gib) {
    State & s = state(card);
    std::lock_guard<std::mutex> l(s.m);
    s.most = most; s.spare = spare; s.free_gib = std::move(free_gib);
}
void load(const Weights & file) {
    auto each = [&](const Known & k) {
        {
            State & s = state(this_card());
            std::lock_guard<std::mutex> l(s.m);
            if (!file.has(k.component) || !may_stay(s, stage_of(file, k.component))) return;
        }
        GpuWeights(file, k.component, k.blocks);
    };
    if (is_drawing(file)) for (const Known & k : DRAWING) each(k);
    else                  for (const Known & k : OTHERS)  each(k);
}
void release(int card, Stage most, int seconds) {
    State & s = state(card);
    Going going;
    {
        std::lock_guard<std::mutex> l(s.m);
        for (int i = most + 1; i <= ALL; i++) s.without[i] = std::max(s.without[i], Clock::now() + std::chrono::seconds(seconds));
        for (auto i = s.held.begin(); i != s.held.end();) {
            if ((*i)->stage > most) { going.push_back((*i)->gone); i = s.held.erase(i); } else ++i;
        }
    }
    wait_for(going);
}
void limit(int card, size_t bytes, int seconds) {
    State & s = state(card);
    Going going;
    {
        std::lock_guard<std::mutex> l(s.m);
        s.limit = bytes;
        s.limited = Clock::now() + std::chrono::seconds(seconds);
        while (s.bytes() > bytes) {
            const auto i = least_worth(s, NONE, false);
            going.push_back((*i)->gone);
            s.held.erase(i);
        }
    }
    wait_for(going);
}
void make_room(int card) {
    State & s = state(card);
    std::lock_guard<std::mutex> l(s.m);
    while (s.free_gib && !s.held.empty() && s.free_gib() < s.spare && give_up_one(s, NONE)) {}
}
void make_room(int card, double gib, int seconds) {
    for (Stage s : { DRAW, TEXT, NONE }) {
        if (state(card).free_gib && state(card).free_gib() >= gib) return;
        release(card, s, seconds);
    }
}
size_t bytes(int card) {
    State & s = state(card);
    std::lock_guard<std::mutex> l(s.m);
    return s.bytes();
}
Stage stage(int card) {
    State & s = state(card);
    std::lock_guard<std::mutex> l(s.m);
    Stage r = NONE;
    for (auto & h : s.held) r = std::max(r, h->stage);
    return r;
}

// What is there already, or room for 'bytes' if that much may stay, or null
static std::shared_ptr<Held> acquire(const Weights & file, const std::string & component, size_t bytes, bool & is_new) {
    const int card = this_card();
    State & s = state(card);
    std::lock_guard<std::mutex> l(s.m);
    is_new = false;
    if (s.most == NONE) return nullptr;
    for (auto & h : s.held) if (h->file == &file && h->component == component) return h;
    const Stage stage = stage_of(file, component);
    if (!may_stay(s, stage)) return nullptr;
    const double needed = bytes / 1073741824.0 + s.spare;
    while (Clock::now() < s.limited && s.bytes() + bytes > s.limit) if (!give_up_one(s, stage)) return nullptr;
    while (s.free_gib() < needed) if (!give_up_one(s, stage)) return nullptr;
    auto h = std::make_shared<Held>();
    h->card = card; h->file = &file; h->component = component; h->stage = stage;
    if (cudaMalloc(&h->data.p, bytes) != cudaSuccess) { h->data.p = nullptr; return nullptr; } // somebody else was quicker
    h->data.n = bytes;
    s.held.push_back(h);
    is_new = true;
    return h;
}

} // namespace keep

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
    uses_ = (int) ranges_.size() * passes;
    size_t everything = total;
    for (const Range & r : ranges_) everything += aligned(r.end - r.begin);
    bool is_new;
    if ((held_ = keep::acquire(file, component, everything, is_new))) {
        if (is_new) try {
            keep::Held & h = *held_;
            CUDA_CHECK(cudaStreamCreateWithFlags(&h.copy, cudaStreamNonBlocking));
            auto copy = [&](size_t at, const void * from, size_t n) { CUDA_CHECK(cudaMemcpyAsync(h.data + at, from, n, cudaMemcpyHostToDevice, h.copy)); };
            auto done = [&] {
                cudaEvent_t e;
                CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
                CUDA_CHECK(cudaEventRecord(e, h.copy));
                return e;
            };
            for (auto & [name, t] : rest) copy(resident_at_[name], t->data, ggml_nbytes(t));
            const cudaEvent_t rest_done = done();
            size_t at = total;
            for (const Range & r : ranges_) {
                copy(at, r.begin, r.end - r.begin);
                h.block_at.push_back(at);
                h.uploaded.push_back(done());
                at += aligned(r.end - r.begin);
            }
            h.uploaded.push_back(rest_done);
        } catch (...) { const int card = held_->card; held_.reset(); keep::release(card, keep::NONE); throw; }
        wait(held_->uploaded.back());
        return;
    }
    resident_ = DeviceArray<char, false>(total);
    for (auto & [name, t] : rest)
        CUDA_CHECK(cudaMemcpyAsync(resident_ + resident_at_[name], t->data, ggml_nbytes(t), cudaMemcpyHostToDevice, copy_));
    cudaEvent_t e;
    CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventRecord(e, copy_));
    CUDA_CHECK(cudaStreamWaitEvent(compute_, e, 0));
    CUDA_CHECK(cudaEventDestroy(e)); // released once it has completed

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
    if (held_) return wait(held_->uploaded[block]);
    Slot & s = slots_[used_ % slots_.size()];
    if (s.block != block) throw std::runtime_error("weight streaming: blocks used out of order");
    CUDA_CHECK(cudaStreamWaitEvent(compute_, s.uploaded, 0));
}
void GpuWeights::leave(int) {
    if (held_) return;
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
    if (r != resident_at_.end()) return { (held_ ? held_->data.p : resident_.p) + r->second, t->type, t->ne, file_.arranged(t) };
    const int block = std::stoi(name.substr(block_name_.size()));
    if (held_) return { held_->data.p + held_->block_at[block] + ((const char *) t->data - ranges_[block].begin), t->type, t->ne, file_.arranged(t) };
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
