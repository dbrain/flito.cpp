// One GGUF held in host RAM. Components ("mesh", "dit", ...) are copied to the GPU one at a time and dropped again.
#pragma once
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

class Component {
public:
    ~Component();
    ggml_tensor * get(const std::string & name) const;  // without the component prefix; throws if missing
    ggml_tensor * find(const std::string & name) const; // nullptr if missing
    size_t bytes() const;
private:
    friend class Weights;
    std::string prefix_;
    ggml_context * ctx_ = nullptr;
    ggml_backend_buffer_t buffer_ = nullptr;
    std::unordered_map<std::string, ggml_tensor *> map_;
};

class Weights {
public:
    explicit Weights(const std::string & path);
    ~Weights();
    std::unique_ptr<Component> load(const std::string & prefix, ggml_backend_t backend) const;
    std::unordered_map<std::string, ggml_tensor *> tensors(const std::string & prefix) const; // in host memory
    bool has(const std::string & prefix) const; // any tensors called prefix.something?
    void unpin();
    // Reorders weights in place the way the CUDA code reads them fastest, if the converter has not done it already. Call it
    // before anything uses them.
    //  - the generator's matrices column by column; row by row if not 'generator', for the ggml version of it.
    //  - the occupancy decoder's convolutions as [27 taps][in][out].
    void arrange(bool generator = true);
    bool arranged(const ggml_tensor * t) const { return arranged_.count(t) != 0; }
    bool pinned() const { return pinned_ != nullptr; }
    int  pinned_by() const { return pinned_ ? pinner_ : -1; }
    // Page-locks the file's data: uploads then run at full speed and beside the GPU's work. That holds for all cards, but only
    // until the one that was the thread's current card is reset.
    void pin();
    int   i32(const std::string & key) const;
    float f32(const std::string & key) const;
    std::string text(const std::string & key) const;
    std::vector<std::string> strings(const std::string & key) const;
private:
    int64_t key(const std::string & k, gguf_type t) const;
    gguf_context * gguf_ = nullptr;
    ggml_context * ctx_ = nullptr;
    void * pinned_ = nullptr;
    int pinner_ = 0;
    std::unordered_set<const ggml_tensor *> arranged_;
};
