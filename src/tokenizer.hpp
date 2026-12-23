// Qwen3.5's byte-level BPE. Text is expected in Unicode's composed form (NFC), which is what keyboards produce.
#pragma once
#include "weights.hpp"
#include <cstdint>

class Tokenizer {
public:
    explicit Tokenizer(const Weights & file);
    std::vector<int> encode(const std::string & text) const; // names of special tokens are taken as plain text
    int special(const std::string & name) const;
private:
    void word(const std::string & bytes, std::vector<int> & out) const;
    std::unordered_map<std::string, int> ids_, ranks_; // ranks_: "left right" -> how early the pair is merged
};
