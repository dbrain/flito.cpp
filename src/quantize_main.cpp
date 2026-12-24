// flito-quantize: MOSS-Image in F16 or BF16 -> Q4_K, as stable-diffusion.cpp does it. What refines the text and embeds the input stays F16;
// tools/convert_moss.py makes the former Q8_0.
#include "ggml.h"
#include "gguf.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static bool shrinks(const ggml_tensor * t) {
    for (const char * keep : { "text_embedder.", "time_embedding.", "video_embedder." }) if (strstr(t->name, keep)) return false;
    return ggml_n_dims(t) == 2 && t->ne[0] % ggml_blck_size(GGML_TYPE_Q4_K) == 0 && (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16);
}

int main(int argc, char ** argv) try {
    if (argc != 3) throw std::runtime_error("usage: flito-quantize MOSS-F16.gguf OUT.gguf");
    ggml_context * raw = nullptr;
    const std::unique_ptr<gguf_context, void (*)(gguf_context *)> in(gguf_init_from_file(argv[1], { true, &raw }), gguf_free);
    if (!in) throw std::runtime_error(std::string("cannot read ") + argv[1]);
    const std::unique_ptr<ggml_context, void (*)(ggml_context *)> tensors(raw, ggml_free);
    const std::unique_ptr<gguf_context, void (*)(gguf_context *)> out(gguf_init_empty(), gguf_free);
    gguf_set_kv(out.get(), in.get());
    const int64_t count = gguf_get_n_tensors(in.get());
    for (int64_t i = 0; i < count; i++) {
        ggml_tensor * t = ggml_get_tensor(tensors.get(), gguf_get_tensor_name(in.get(), i));
        gguf_add_tensor(out.get(), t);
        if (shrinks(t)) gguf_set_tensor_type(out.get(), t->name, GGML_TYPE_Q4_K);
    }
    std::ifstream from(argv[1], std::ios::binary);
    std::ofstream to(argv[2], std::ios::binary);
    std::vector<char> head(gguf_get_meta_size(out.get()));
    gguf_get_meta_data(out.get(), head.data());
    to.write(head.data(), (long) head.size());
    std::vector<char> data, small;
    std::vector<float> values;
    for (int64_t i = 0; i < count; i++) {
        const ggml_tensor * t = ggml_get_tensor(tensors.get(), gguf_get_tensor_name(in.get(), i));
        const int64_t cols = t->ne[0], rows = ggml_nrows(t);
        data.resize(ggml_nbytes(t));
        from.seekg((long) (gguf_get_data_offset(in.get()) + gguf_get_tensor_offset(in.get(), i)));
        from.read(data.data(), (long) data.size());
        if (shrinks(t)) {
            values.resize((size_t) ggml_nelements(t));
            const size_t row = ggml_row_size(GGML_TYPE_Q4_K, cols);
            small.resize(row * rows);
            ggml_quantize_init(GGML_TYPE_Q4_K);
            const std::vector<float> even((size_t) cols, 1.0f); // as stable-diffusion.cpp does; without any, ggml rounds differently
#pragma omp parallel for schedule(dynamic, 16)
            for (int64_t r = 0; r < rows; r++) {
                float * v = values.data() + r * cols;
                if (t->type == GGML_TYPE_F16) ggml_fp16_to_fp32_row((const ggml_fp16_t *) data.data() + r * cols, v, cols);
                else ggml_bf16_to_fp32_row((const ggml_bf16_t *) data.data() + r * cols, v, cols);
                ggml_quantize_chunk(GGML_TYPE_Q4_K, v, small.data() + r * row, 0, 1, cols, even.data());
            }
            data.swap(small);
        }
        const size_t at = (size_t) to.tellp(), want = head.size() + gguf_get_tensor_offset(out.get(), i);
        if (at != want) throw std::runtime_error("unexpected layout");
        to.write(data.data(), (long) data.size());
        const std::vector<char> pad((32 - data.size() % 32) % 32);
        to.write(pad.data(), (long) pad.size());
    }
    if (!to || !from) throw std::runtime_error("reading or writing failed");
    return 0;
} catch (const std::exception & e) { fprintf(stderr, "error: %s\n", e.what()); return 2; }
