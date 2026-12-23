#include "tokenizer.hpp"
#include <algorithm>
#include <climits>
#include <stdexcept>
#include "unicode_classes.inc"

namespace {
template <size_t N> bool in(const uint32_t (&ranges)[N][2], uint32_t c) {
    const auto r = std::upper_bound(ranges, ranges + N, c, [](uint32_t v, const uint32_t (&x)[2]) { return v < x[0]; });
    return r != ranges && c <= (*(r - 1))[1];
}
bool letter(uint32_t c) { return in(LETTERS, c); }
bool number(uint32_t c) { return in(NUMBERS, c); }
bool space(uint32_t c) {
    return (c >= 9 && c <= 13) || c == 32 || c == 0x85 || c == 0xa0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}
bool newline(uint32_t c) { return c == '\r' || c == '\n'; }

struct Char { uint32_t c; size_t at; }; // code point and where its bytes start
std::vector<Char> read_utf8(const std::string & s) {
    std::vector<Char> r;
    for (size_t i = 0; i < s.size();) {
        const unsigned char b = s[i];
        const int n = b < 0x80 ? 1 : b >> 5 == 6 ? 2 : b >> 4 == 14 ? 3 : b >> 3 == 30 ? 4 : 0;
        if (!n || i + n > s.size()) throw std::runtime_error("the text is not valid UTF-8");
        uint32_t c = n == 1 ? b : b & (0x7f >> n);
        for (int k = 1; k < n; k++) {
            if ((s[i + k] & 0xc0) != 0x80) throw std::runtime_error("the text is not valid UTF-8");
            c = c << 6 | (s[i + k] & 0x3f);
        }
        r.push_back({ c, i });
        i += n;
    }
    return r;
}
// How many characters from i on form one word:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
size_t word_length(const std::vector<Char> & t, size_t i) {
    const size_t n = t.size();
    auto at = [&](size_t k) { return k < n ? t[k].c : 0u; };
    auto lower = [&](size_t k) { const uint32_t c = at(k); return c >= 'A' && c <= 'Z' ? c + 32 : c; };
    const uint32_t c = t[i].c;
    if (c == '\'') {
        const uint32_t a = lower(i + 1), b = lower(i + 2);
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
    }
    if (letter(c) || (!newline(c) && !number(c) && i + 1 < n && letter(at(i + 1)))) {
        size_t k = i + 1;
        while (k < n && letter(t[k].c)) k++;
        return k - i;
    }
    if (number(c)) return 1;
    auto other = [&](size_t k) { return k < n && !space(t[k].c) && !letter(t[k].c) && !number(t[k].c); };
    size_t k = c == ' ' ? i + 1 : i;
    if (other(k)) {
        while (other(k)) k++;
        while (k < n && newline(t[k].c)) k++;
        return k - i;
    }
    size_t end = i, last = 0; // of the white space, and after its last line break
    for (; end < n && space(t[end].c); end++) if (newline(t[end].c)) last = end + 1;
    if (last) return last - i;
    return end == n || end - i == 1 ? end - i : end - i - 1;
}
// Every byte has a printable character that stands for it in the vocabulary
std::string printable(unsigned char b) {
    static const std::vector<std::string> table = [] {
        std::vector<std::string> v;
        int next = 256;
        for (int i = 0; i < 256; i++) {
            const int c = (i >= '!' && i <= '~') || (i >= 0xa1 && i <= 0xac) || i >= 0xae ? i : next++;
            v.push_back(c < 0x80 ? std::string(1, (char) c) : std::string { (char) (0xc0 | c >> 6), (char) (0x80 | (c & 0x3f)) });
        }
        return v;
    }();
    return table[b];
}
} // namespace

Tokenizer::Tokenizer(const Weights & file) {
    const std::vector<std::string> pieces = file.strings("vocab.pieces"), merges = file.strings("vocab.merges");
    ids_.reserve(pieces.size()); ranks_.reserve(merges.size());
    for (size_t i = 0; i < pieces.size(); i++) ids_.emplace(pieces[i], (int) i);
    for (size_t i = 0; i < merges.size(); i++) ranks_.emplace(merges[i], (int) i);
}
int Tokenizer::special(const std::string & name) const {
    const auto i = ids_.find(name);
    if (i == ids_.end()) throw std::runtime_error("the vocabulary lacks " + name);
    return i->second;
}
void Tokenizer::word(const std::string & bytes, std::vector<int> & out) const {
    std::vector<std::string> parts;
    for (unsigned char b : bytes) parts.push_back(printable(b));
    while (parts.size() > 1) {
        int best = INT_MAX;
        size_t where = 0;
        for (size_t i = 0; i + 1 < parts.size(); i++) {
            const auto r = ranks_.find(parts[i] + " " + parts[i + 1]);
            if (r != ranks_.end() && r->second < best) { best = r->second; where = i; }
        }
        if (best == INT_MAX) break;
        parts[where] += parts[where + 1];
        parts.erase(parts.begin() + where + 1);
    }
    for (const std::string & p : parts) out.push_back(special(p));
}
std::vector<int> Tokenizer::encode(const std::string & text) const {
    const std::vector<Char> t = read_utf8(text);
    std::vector<int> out;
    for (size_t i = 0; i < t.size();) {
        const size_t n = word_length(t, i), end = i + n < t.size() ? t[i + n].at : text.size();
        word(text.substr(t[i].at, end - t[i].at), out);
        i += n;
    }
    return out;
}
