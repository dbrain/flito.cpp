#include "graph.hpp"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <string>

static constexpr int64_t EXACT_TILE_BYTES = 256ll << 20;
static constexpr size_t  MAX_NODES = 16384;

// FLITO_PROFILE=1: time per kind of node. Every node is waited for, so the sum is a little more than a normal run.
struct Profile {
    std::map<std::string, std::pair<double, int>> ms;
    std::chrono::steady_clock::time_point t;
    static bool on_node(ggml_tensor * n, bool ask, void * user) {
        Profile & p = *(Profile *) user;
        const auto now = std::chrono::steady_clock::now();
        if (ask) { p.t = now; return true; }
        std::string key = ggml_op_desc(n);
        if (n->op == GGML_OP_MUL_MAT) key += " " + std::to_string(n->src[0]->ne[0]) + "x" + std::to_string(n->src[0]->ne[1]) + " " + ggml_type_name(n->src[0]->type);
        auto & e = p.ms[key];
        e.first += std::chrono::duration<double, std::milli>(now - p.t).count();
        e.second++;
        return true;
    }
    void print() const {
        std::vector<std::pair<double, std::string>> v;
        double sum = 0;
        for (auto & [k, e] : ms) { v.push_back({ e.first, k + " x" + std::to_string(e.second) }); sum += e.first; }
        std::sort(v.rbegin(), v.rend());
        printf("  profile: %.0f ms\n", sum);
        for (auto & [m, k] : v) if (m > sum * 0.005) printf("    %8.1f ms  %s\n", m, k.c_str());
    }
};

Graph::Graph(ggml_backend_t backend, const Component & component, Attn a) : w(&component), attn(a), backend_(backend) {
    ctx = ggml_init({ ggml_tensor_overhead() * MAX_NODES + ggml_graph_overhead_custom(MAX_NODES, false), nullptr, /*no_alloc=*/ true });
}
Graph::~Graph() {
    if (sched_) ggml_backend_sched_free(sched_);
    if (cpu_) ggml_backend_free(cpu_);
    ggml_free(ctx);
}

ggml_tensor * Graph::linear(const std::string & n, ggml_tensor * x) {
    x = ggml_mul_mat(ctx, w->get(n + ".weight"), x);
    ggml_tensor * b = w->find(n + ".bias");
    return b ? ggml_add_inplace(ctx, x, b) : x;
}
ggml_tensor * Graph::layer_norm(const std::string & n, ggml_tensor * x, float eps) {
    x = ggml_mul(ctx, ggml_norm(ctx, x, eps), w->get(n + ".weight"));
    return ggml_add_inplace(ctx, x, w->get(n + ".bias"));
}
ggml_tensor * Graph::rms_norm(const std::string & n, ggml_tensor * x, float eps) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w->get(n + ".weight"));
}
ggml_tensor * Graph::swiglu(const std::string & n, ggml_tensor * x) {
    return linear(n + ".proj_out", ggml_swiglu(ctx, linear(n + ".proj_in", x)));
}
ggml_tensor * Graph::output_head(const std::string & n, ggml_tensor * x) {
    x = swiglu(n + ".mlp", layer_norm(n + ".norm_in", x, 1e-6f));
    return linear(n + ".proj_out", layer_norm(n + ".norm_out", x, 1e-6f));
}

ggml_tensor * Graph::attention(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * mask) {
    const int64_t dim = q->ne[0], d = dim / heads, nq = q->ne[1], nk = k->ne[1], batch = q->ne[3];
    const float scale = 1.0f / std::sqrt((float) d);
    auto split = [&](ggml_tensor * x) { // [d, n, heads, batch]
        return ggml_permute(ctx, ggml_reshape_4d(ctx, x, d, heads, x->ne[1], batch), 0, 2, 1, 3);
    };
    q = split(q); k = split(k); v = split(v);
    if (attn == Attn::flash) {
        // ggml has no CUDA kernel for heads of 32. Zeros appended to q, k and v change neither the scores nor the
        // first d outputs, so pad to a size it has and cut the result.
        // 40 is faster than 64 on the 3060, takes a third less memory, and gives the same result.
        const int pad = (int) std::max<int64_t>(0, 40 - d);
        auto widen = [&](ggml_tensor * x) { return pad ? ggml_pad(ctx, ggml_cont(ctx, x), pad, 0, 0, 0) : x; };
        k = ggml_cast(ctx, widen(k), GGML_TYPE_F16);
        v = ggml_cast(ctx, widen(v), GGML_TYPE_F16);
        ggml_tensor * r = ggml_flash_attn_ext(ctx, widen(q), k, v, mask, scale, 0.0f, 0.0f); // [d + pad, heads, nq, batch]
        ggml_prec_set_acc(r, GGML_PREC_F32);
        if (pad) r = ggml_cont(ctx, ggml_view_4d(ctx, r, d, heads, nq, batch, r->nb[1], r->nb[2], r->nb[3], 0));
        return ggml_reshape_4d(ctx, r, dim, nq, 1, batch);
    }
    k = ggml_cont(ctx, k);
    v = ggml_cont(ctx, ggml_transpose(ctx, v)); // [nk, d, heads, batch]
    const int64_t tile = std::max<int64_t>(1, EXACT_TILE_BYTES / (4 * nk * heads * batch));
    ggml_tensor * out = nullptr;
    for (int64_t i = 0; i < nq; i += tile) {
        const int64_t n = std::min(tile, nq - i);
        ggml_tensor * qi = ggml_cont(ctx, ggml_view_4d(ctx, q, d, n, heads, batch, q->nb[1], q->nb[2], q->nb[3], i * q->nb[1]));
        ggml_tensor * s = ggml_mul_mat(ctx, k, qi); // [nk, n, heads, batch]
        ggml_prec_set_acc(s, GGML_PREC_F32);
        ggml_tensor * m = !mask ? nullptr : n == nq ? mask :
            ggml_cont(ctx, ggml_view_4d(ctx, mask, nk, n, 1, batch, mask->nb[1], mask->nb[2], mask->nb[3], i * mask->nb[1]));
        s = ggml_soft_max_ext(ctx, s, m, scale, 0.0f);
        s = ggml_mul_mat(ctx, v, s); // [d, n, heads, batch]
        ggml_prec_set_acc(s, GGML_PREC_F32);
        s = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_permute(ctx, s, 0, 2, 1, 3)), dim, n, 1, batch);
        out = out ? ggml_concat(ctx, out, s, 1) : s;
    }
    return out;
}

void Graph::build(const std::vector<ggml_tensor *> & outputs) {
    graph_ = ggml_new_graph_custom(ctx, MAX_NODES, false);
    for (ggml_tensor * t : outputs) { ggml_set_output(t); ggml_build_forward_expand(graph_, t); }
    // ggml_backend_sched, not a bare gallocr: in the Pixal3D port gallocr reused a live buffer under flash attention.
    cpu_ = ggml_backend_cpu_init();
    ggml_backend_t backends[2] = { backend_, cpu_ };
    sched_ = ggml_backend_sched_new(backends, nullptr, 2, MAX_NODES, false, false);
    for (auto & in : inputs_) ggml_backend_sched_set_tensor_backend(sched_, in.t, backend_);
    if (!ggml_backend_sched_alloc_graph(sched_, graph_)) throw std::runtime_error("not enough VRAM for a graph's buffers");
    if (ggml_backend_sched_get_n_splits(sched_) != 1) throw std::runtime_error("part of a graph fell back to the CPU");
}
void Graph::run() {
    for (auto & in : inputs_) ggml_backend_tensor_set(in.t, in.data.data(), 0, in.data.size());
    static const bool profile = getenv("FLITO_PROFILE") != nullptr;
    Profile p;
    if (profile) ggml_backend_sched_set_eval_callback(sched_, Profile::on_node, &p);
    if (ggml_backend_sched_graph_compute(sched_, graph_) != GGML_STATUS_SUCCESS) throw std::runtime_error("graph compute failed");
    if (profile) p.print();
}
std::vector<float> Graph::read(ggml_tensor * t) const {
    std::vector<float> v(ggml_nelements(t));
    GGML_ASSERT(t->type == GGML_TYPE_F32);
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    return v;
}
DeviceArray<float> Graph::take(ggml_tensor * t) const {
    GGML_ASSERT(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t));
    DeviceArray<float> out(ggml_nelements(t));
    CUDA_CHECK(cudaMemcpy(out, t->data, out.n * sizeof(float), cudaMemcpyDeviceToDevice));
    return out;
}
