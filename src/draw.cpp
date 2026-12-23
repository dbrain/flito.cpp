#include "draw.hpp"

std::vector<int> prompt_tokens(const Tokenizer & t, const std::string & prompt) {
    std::vector<int> r { t.special("<|im_start|>") };
    auto add = [&](const std::string & text) { const std::vector<int> v = t.encode(text); r.insert(r.end(), v.begin(), v.end()); };
    add("user\n");
    add(prompt);
    r.push_back(t.special("<|im_end|>"));
    add("\n");
    r.push_back(t.special("<|im_start|>"));
    add("assistant\n");
    r.push_back(t.special("<think>"));
    add("\n");
    return r;
}
