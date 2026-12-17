// C++17 prefix recurrence for the fixed 165-channel, width-16 line study.
// All pointer lengths are element counts. No file I/O, caches or mutable global state.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <thread>

namespace {
using std::size_t;
constexpr size_t K = 165, W = 16, MaxFrames = 256;
constexpr double neg = -std::numeric_limits<double>::infinity();
using Symbol = std::uint8_t;
using Context = std::uint32_t;
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

struct State {
    std::array<Symbol, MaxFrames> text{};
    size_t len = 0;
    double blank = neg, ink = neg;
};

inline double add(double a, double b) {
    if (a < b) std::swap(a, b);
    if (b == neg) return a;
    return a + std::log1p(std::exp(b - a));
}

struct Prior {
    const Context *keys;
    const double *terms;
    size_t count;

    const double *lookup(const State &s) const {
        Context key = 0;
        for (size_t i = s.len - std::min<size_t>(3, s.len); i < s.len; ++i)
            key = (key << 8) | s.text[i];
        while (key) {
            auto it = std::lower_bound(keys, keys + count, key);
            if (it != keys + count && *it == key) return terms + (it - keys) * (K - 1);
            key &= key > 65535 ? 65535u : key > 255 ? 255u : 0u;
        }
        return terms;
    }
};

struct Option {
    size_t from;
    Symbol append;
    double score;
};

void decode(const double *frames, size_t steps, const Prior *lm,
            Symbol *ids, std::uint16_t *lengths, double *scores) {
    std::array<State, W> beam{}, next{};
    std::array<Option, K * W> pool;
    size_t n = 1;
    beam[0].blank = 0.;
    for (size_t t = 0; t < steps; ++t, frames += K) {
        // Stay from a blank or a repeat. An arriving extension can add to the latter.
        std::array<double, W> blanks, inks;
        for (size_t i = 0; i < n; ++i) {
            const auto &s = beam[i];
            blanks[i] = add(s.blank, s.ink) + frames[0];
            inks[i] = s.len ? s.ink + frames[s.text[s.len - 1]] : neg;
        }
        size_t count = 0;
        for (size_t i = 0; i < n; ++i) {
            const auto &s = beam[i];
            const auto *weights = lm ? lm->lookup(s) : nullptr;
            const auto total = add(s.blank, s.ink);
            const size_t last = s.len ? s.text[s.len - 1] : 0;
            // An extension is unique unless it is already a live prefix.
            std::array<size_t, K> existing{};
            for (size_t j = 0; j < n; ++j) {
                const auto &child = beam[j];
                if (child.len == s.len + 1 &&
                    std::equal(s.text.begin(), s.text.begin() + s.len, child.text.begin()))
                    existing[child.text[s.len]] = j + 1;
            }
            for (size_t c = 1; c < K; ++c) {
                double value = (c == last ? s.blank : total) + frames[c];
                if (value == neg) continue;
                if (weights) value += weights[c - 1];
                if (existing[c]) {
                    auto &prior = inks[existing[c] - 1];
                    prior = add(prior, value);
                } else {
                    pool[count++] = {i, static_cast<Symbol>(c), value};
                }
            }
        }
        for (size_t i = 0; i < n; ++i) {
            const auto value = add(blanks[i], inks[i]);
            if (value != neg) pool[count++] = {i, 0, value};
        }
        auto precedes = [&](const Option &a, const Option &b) {
            if (a.score != b.score) return a.score > b.score;
            const auto &x = beam[a.from], &y = beam[b.from];
            const auto m = x.len + bool(a.append), k = y.len + bool(b.append);
            if (m != k) return m < k;
            for (size_t j = 0; j < m; ++j) {
                Symbol l = j < x.len ? x.text[j] : a.append;
                Symbol r = j < y.len ? y.text[j] : b.append;
                if (l != r) return l < r;
            }
            return false;
        };
        n = std::min(W, count);
        std::partial_sort(pool.begin(), pool.begin()+n, pool.begin()+count, precedes);
        for (size_t i = 0; i < n; ++i) {
            const auto &a = pool[i];
            auto &s = next[i];
            s = beam[a.from];
            if (a.append) s.text[s.len++] = a.append;
            s.blank = a.append ? neg : blanks[a.from];
            s.ink = a.append ? a.score : inks[a.from];
        }
        beam.swap(next);
    }
    for (size_t i = 0; i < W; ++i) {
        lengths[i] = i < n ? static_cast<std::uint16_t>(beam[i].len) : 0;
        scores[i] = i < n ? add(beam[i].blank, beam[i].ink) : neg;
        if (i < n) std::copy_n(beam[i].text.begin(), beam[i].len, ids + i * steps);
    }
}
}  // namespace

extern "C" int prefix16(const double *x, size_t nx, size_t rows, size_t steps,
                        const Context *keys, size_t histories, const double *terms, size_t nt,
                        Symbol *ids, size_t ni, std::uint16_t *lengths, size_t nl,
                        double *scores, size_t ns, size_t threads) noexcept {
    if (!x || !keys || !terms || !ids || !lengths || !scores ||
        !rows || rows > 128 || !steps || steps > MaxFrames ||
        !histories || histories > 500000 || (threads != 1 && threads != 4) ||
        nx != rows * steps * K || nt != histories * (K - 1) ||
        nl != rows * 2 * W || ns != nl || ni != nl * steps) return 1;
    if (*keys) return 2;
    for (size_t i = 1; i < histories; ++i) {
        if (keys[i] <= keys[i-1] || keys[i] > 0xffffffu) return 2;
        for (auto key = keys[i]; key; key >>= 8)
            if (!(key & 255u) || (key & 255u) >= K) return 2;
    }
    for (size_t j = 0; j < nt; ++j)
        if (!std::isfinite(terms[j]) || std::abs(terms[j]) > 1e40) return 2;
    for (size_t i = 0; i < rows * steps; ++i) {
        bool live = false;
        for (size_t j = 0; j < K; ++j) {
            const auto v = x[i*K+j];
            if (v == neg) continue;
            if (!std::isfinite(v) || std::abs(v) > 1e40) return 3;
            live = true;
        }
        if (!live) return 3;
    }
    const Prior lm{keys, terms, histories};
    auto run = [&](size_t rank) {
        for (size_t i = rank; i < rows; i += threads) {
            const auto *input = x + i * steps * K;
            for (size_t pass = 0; pass < 2; ++pass) {
                size_t offset = (2*i + pass) * W;
                decode(input, steps, pass ? &lm : nullptr, ids + offset*steps,
                       lengths + offset, scores + offset);
            }
        }
    };
    std::array<std::thread, 3> workers;
    int status = 0;
    try {
        for (size_t i = 1; i < threads; ++i) workers[i-1] = std::thread(run, i);
        run(0);
    } catch (...) {
        status = 4;
    }
    for (auto &thread : workers) if (thread.joinable()) thread.join();
    return status;
}
