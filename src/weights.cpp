#include "weights.hpp"
#include "ggml-alloc.h"
#include "gpu.hpp"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

static bool is_generator_matrix(const ggml_tensor * t) {
    return !strncmp(t->name, "dit.transformer_blocks.", 23) && t->type == GGML_TYPE_F16 && ggml_n_dims(t) == 2;
}
static bool is_occupancy_conv(const ggml_tensor * t) { return !strncmp(t->name, "occ.", 4) && ggml_n_dims(t) == 4; }

Weights::Weights(const std::string & path) {
    gguf_init_params p = { /*no_alloc=*/ false, &ctx_ };
    gguf_ = gguf_init_from_file(path.c_str(), p);
    if (!gguf_) throw std::runtime_error("cannot read GGUF " + path);
    if (gguf_find_key(gguf_, "flito.arranged") >= 0)
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_); t; t = ggml_get_next_tensor(ctx_, t))
            if (is_generator_matrix(t) || is_occupancy_conv(t)) arranged_.insert(t);
}
Weights::~Weights() {
    unpin();
    gguf_free(gguf_);
    ggml_free(ctx_);
}
void Weights::unpin() { if (pinned_) cudaHostUnregister(pinned_); pinned_ = nullptr; }
void Weights::pin() {
    if (pinned_) return;
    char * lo = nullptr, * hi = nullptr;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx_); t; t = ggml_get_next_tensor(ctx_, t)) {
        char * p = (char *) t->data;
        lo = lo ? std::min(lo, p) : p;
        hi = std::max(hi, p + ggml_nbytes(t));
    }
    CUDA_CHECK(cudaGetDevice(&pinner_));
    CUDA_CHECK(cudaHostRegister(lo, hi - lo, cudaHostRegisterPortable));
    pinned_ = lo;
}
// d: [rows][cols] -> [cols][rows]
template <class T> static void transpose(T * d, int64_t rows, int64_t cols, std::vector<char> & buffer) {
    buffer.resize(rows * cols * sizeof(T));
    T * copy = (T *) buffer.data();
    memcpy(copy, d, buffer.size());
    for (int64_t c0 = 0; c0 < cols; c0 += 64) for (int64_t r0 = 0; r0 < rows; r0 += 64)
        for (int64_t c = c0; c < std::min(c0 + 64, cols); c++) for (int64_t r = r0; r < std::min(r0 + 64, rows); r++) d[c * rows + r] = copy[r * cols + c];
}
// d: [out][in][27] -> [27][in][out]
template <class T> static void by_tap(T * d, int64_t out, int64_t in, std::vector<char> & buffer) {
    buffer.resize(out * in * 27 * sizeof(T));
    T * copy = (T *) buffer.data();
    memcpy(copy, d, buffer.size());
    for (int64_t i = 0; i < in; i++) for (int64_t o = 0; o < out; o++) for (int64_t t = 0; t < 27; t++) d[(t * in + i) * out + o] = copy[(o * in + i) * 27 + t];
}
void Weights::arrange(bool generator) {
    struct Job { ggml_tensor * t; int64_t out, rows, cols; };
    std::vector<Job> todo;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx_); t; t = ggml_get_next_tensor(ctx_, t)) {
        if (is_generator_matrix(t) && arranged(t) != generator)
            todo.push_back(generator ? Job { t, 0, t->ne[1], t->ne[0] } : Job { t, 0, t->ne[0], t->ne[1] });
        if (is_occupancy_conv(t) && !arranged(t)) {
            const std::string n = t->name;
            const ggml_tensor * bias = ggml_get_tensor(ctx_, (n.substr(0, n.size() - 6) + "bias").c_str());
            if (!bias || t->ne[3] % bias->ne[0]) throw std::runtime_error("unexpected shape of " + n);
            todo.push_back({ t, bias->ne[0], 0, 0 });
        }
    }
    for (const Job & j : todo) if (!arranged_.insert(j.t).second) arranged_.erase(j.t);
    std::atomic<size_t> next { 0 };
    std::vector<std::thread> threads;
    for (unsigned i = 0; i < std::clamp(std::thread::hardware_concurrency(), 1u, 16u); i++) threads.emplace_back([&] {
        std::vector<char> buffer;
        for (size_t k; (k = next++) < todo.size();) {
            ggml_tensor * t = todo[k].t;
            if (!todo[k].out) transpose((uint16_t *) t->data, todo[k].rows, todo[k].cols, buffer);
            else if (t->type == GGML_TYPE_F16) by_tap((uint16_t *) t->data, todo[k].out, t->ne[3] / todo[k].out, buffer);
            else                               by_tap((float *) t->data, todo[k].out, t->ne[3] / todo[k].out, buffer);
        }
    });
    for (std::thread & t : threads) t.join();
}
bool Weights::has(const std::string & prefix) const {
    for (ggml_tensor * t = ggml_get_first_tensor(ctx_); t; t = ggml_get_next_tensor(ctx_, t)) if (std::string(t->name).rfind(prefix + ".", 0) == 0) return true;
    return false;
}
std::unordered_map<std::string, ggml_tensor *> Weights::tensors(const std::string & prefix) const {
    const std::string start = prefix + ".";
    std::unordered_map<std::string, ggml_tensor *> m;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx_); t; t = ggml_get_next_tensor(ctx_, t))
        if (std::string(t->name).rfind(start, 0) == 0) m[t->name + start.size()] = t;
    if (m.empty()) throw std::runtime_error("no '" + prefix + "' tensors in this GGUF");
    return m;
}

int64_t Weights::key(const std::string & k, gguf_type t) const {
    int64_t id = gguf_find_key(gguf_, k.c_str());
    if (id < 0 || gguf_get_kv_type(gguf_, id) != t) throw std::runtime_error("GGUF key missing or of another type: " + k);
    return id;
}
int   Weights::i32(const std::string & k) const { return gguf_get_val_i32(gguf_, key(k, GGUF_TYPE_INT32)); }
std::string Weights::text(const std::string & k) const { return gguf_get_val_str(gguf_, key(k, GGUF_TYPE_STRING)); }
std::vector<std::string> Weights::strings(const std::string & k) const {
    const int64_t id = key(k, GGUF_TYPE_ARRAY);
    if (gguf_get_arr_type(gguf_, id) != GGUF_TYPE_STRING) throw std::runtime_error("GGUF: " + k + " is not a list of strings");
    std::vector<std::string> v;
    for (size_t i = 0; i < gguf_get_arr_n(gguf_, id); i++) v.push_back(gguf_get_arr_str(gguf_, id, i));
    return v;
}
float Weights::f32(const std::string & k) const { return gguf_get_val_f32(gguf_, key(k, GGUF_TYPE_FLOAT32)); }

std::unique_ptr<Component> Weights::load(const std::string & prefix, ggml_backend_t backend) const {
    std::unique_ptr<Component> c(new Component);
    c->prefix_ = prefix;
    const std::unordered_map<std::string, ggml_tensor *> host = tensors(prefix);
    c->ctx_ = ggml_init({ ggml_tensor_overhead() * (host.size() + 1), nullptr, /*no_alloc=*/ true });
    for (auto & [name, src] : host) {
        ggml_tensor * t = ggml_dup_tensor(c->ctx_, src);
        ggml_set_name(t, src->name);
        c->map_[name] = t;
    }
    c->buffer_ = ggml_backend_alloc_ctx_tensors(c->ctx_, backend);
    if (!c->buffer_) throw std::runtime_error("not enough VRAM for component '" + prefix + "'");
    ggml_backend_buffer_set_usage(c->buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (auto & [name, src] : host) ggml_backend_tensor_set(c->map_[name], src->data, 0, ggml_nbytes(src));
    return c;
}

Component::~Component() { ggml_backend_buffer_free(buffer_); ggml_free(ctx_); }
size_t Component::bytes() const { return ggml_backend_buffer_get_size(buffer_); }
ggml_tensor * Component::find(const std::string & name) const {
    auto it = map_.find(name);
    return it == map_.end() ? nullptr : it->second;
}
ggml_tensor * Component::get(const std::string & name) const {
    ggml_tensor * t = find(name);
    if (!t) throw std::runtime_error("missing tensor " + prefix_ + "." + name);
    return t;
}
