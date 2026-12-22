// Small layer over ggml: named layers of one component, attention, and running the result on the GPU.
#pragma once
#include "gpu.hpp"
#include "weights.hpp"
#include <array>
#include <vector>

enum class Attn { flash, exact }; // exact: float32 softmax attention, tiled. Slow, for checking.

class Graph {
public:
    ggml_context * ctx;
    const Component * w; // component the layer names below refer to; may be switched while building
    Attn attn;
    int64_t heads = 1;

    Graph(ggml_backend_t backend, const Component & component, Attn attn);
    ~Graph();
    Graph(const Graph &) = delete;

    // Inputs keep a host copy: ggml may reuse their memory during a run, so every run uploads them again.
    template <class T> ggml_tensor * input(ggml_type type, std::array<int64_t, 4> ne, const std::vector<T> & v) {
        ggml_tensor * t = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_input(t);
        inputs_.push_back({ t, {} });
        set(t, v);
        return t;
    }
    template <class T> void set(ggml_tensor * t, const std::vector<T> & v) {
        GGML_ASSERT(ggml_nbytes(t) == v.size() * sizeof(T));
        for (auto & in : inputs_) if (in.t == t) { in.data.assign((const char *) v.data(), (const char *) (v.data() + v.size())); return; }
        GGML_ABORT("not an input");
    }

    ggml_tensor * linear(const std::string & name, ggml_tensor * x); // bias if the component has one
    ggml_tensor * layer_norm(const std::string & name, ggml_tensor * x, float eps);
    ggml_tensor * rms_norm(const std::string & name, ggml_tensor * x, float eps);
    ggml_tensor * swiglu(const std::string & name, ggml_tensor * x);      // packed: proj_in gives [gate, up]
    ggml_tensor * output_head(const std::string & name, ggml_tensor * x); // LayerNorm, SwiGLU, LayerNorm, Linear

    // q [dim, nq, 1, batch], k and v [dim, nk, 1, batch]; mask [nk, nq, 1, batch] F16 or null -> [dim, nq, 1, batch]
    ggml_tensor * attention(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * mask);

    void build(const std::vector<ggml_tensor *> & outputs); // once, after the last layer
    void run();
    std::vector<float> read(ggml_tensor * output) const;
    DeviceArray<float> take(ggml_tensor * output) const;

private:
    struct Input { ggml_tensor * t; std::vector<char> data; };
    std::vector<Input> inputs_;
    ggml_backend_t backend_, cpu_ = nullptr;
    ggml_backend_sched_t sched_ = nullptr;
    ggml_cgraph * graph_ = nullptr;
};
