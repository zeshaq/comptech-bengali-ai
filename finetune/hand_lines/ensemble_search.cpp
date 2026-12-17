// Exact top-16 CTC search for one log probability ensemble with a fixed suffix prior.
// Python owns an immutable, prevalidated table of keys, weights and block maxima.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>

namespace {
using std::size_t;
using Symbol = std::uint8_t;
using Key = std::uint32_t;
using Count = std::uint64_t;
constexpr size_t Channels = 165, Labels = Channels - 1, Width = 16, MaxFrames = 384;
constexpr size_t Block = 16, Blocks = (Labels + Block - 1) / Block;
constexpr double neg = -std::numeric_limits<double>::infinity();
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

inline double add(double a, double b) {
    if (a < b) std::swap(a, b);
    if (b == neg) return a;
    return a + std::log1p(std::exp(b - a));
}

struct Prior {
    const Key *keys;
    size_t count;
    const double *weights, *maxima;

    size_t lookup(Key history) const {
        while (history) {
            const auto found = std::lower_bound(keys, keys+count, history);
            if (found != keys+count && *found == history) return found-keys;
            history &= history > 65535 ? 65535u : history > 255 ? 255u : 0u;
        }
        return 0;
    }
};

struct State {
    Symbol text[MaxFrames];
    size_t len, row;
    Key history;
    double blank, ink, total;

    Symbol last() const { return len ? text[len-1] : 0; }
    double extend(Symbol c, const double *frame, const double *weight) const {
        return ((c == last() ? blank : total) + frame[c]) + weight[c-1];
    }
};

struct Candidate {
    double score;
    size_t parent;
    Symbol append;
};

struct Better {
    const State *beam;
    bool operator()(const Candidate &a, const Candidate &b) const {
        if (a.score != b.score) return a.score > b.score;
        const auto &x = beam[a.parent], &y = beam[b.parent];
        const auto m = x.len + bool(a.append), n = y.len + bool(b.append);
        if (m != n) return m < n;
        const size_t common = std::min(x.len, y.len);
        const int d = std::memcmp(x.text, y.text, common);
        if (d) return d < 0;  // memcmp compares unsigned bytes.
        if (common == m) return false;
        const auto l = a.append ? a.append : x.text[common];
        const auto r = b.append ? b.append : y.text[common];
        return l < r;
    }
};

// A heap of distinct prefixes. The worst of 16 is a lower bound on the
// final cutoff. Comparing scores alone is safe only for *strict* inequalities.
struct Shortlist {
    Candidate data[Width];
    size_t kept = 0;
    Better better;
    explicit Shortlist(const State *s) : better{s} {}
    double floor() const { return kept == Width ? data[0].score : neg; }
    void include(const Candidate &c) {
        if (kept < Width) {
            data[kept++] = c;
            if (kept == Width) std::make_heap(data, data+kept, better);
        } else if (better(c, data[0])) {
            std::pop_heap(data, data+Width, better);
            data[Width-1] = c;
            std::push_heap(data, data+Width, better);
        }
    }
    void rank() {
        if (kept == Width) std::sort_heap(data, data+kept, better);
        else std::sort(data, data+kept, better);
    }
};

template<bool Bounded>
void decode(const double *x, size_t steps, const Prior &lm, size_t output_width,
            Symbol *ids, std::uint16_t *lengths, double *scores, Count *counts) {
    State first[Width]{}, second[Width]{};
    State *beam = first, *next = second;
    size_t n = 1;
    beam[0].ink = neg;
    for (size_t t = 0; t < steps; ++t, x += Channels) {
        bool merged[Width][Channels]{};
        double blank[Width], ink[Width];
        Shortlist top(beam);
        counts[0] += n * Labels;
        for (size_t j = 0; j < n; ++j) {
            const State &child = beam[j];
            const Symbol c = child.last();
            blank[j] = child.total + x[0];
            ink[j] = c ? child.ink + x[c] : neg;
            // An incoming extension to a live child MUST be merged before
            // testing any bound, even when its own score is below cutoff.
            for (size_t i = 0; i < n; ++i) {
                const State &s = beam[i];
                if (child.len != s.len + 1 || std::memcmp(s.text, child.text, s.len)) continue;
                const double a = s.extend(c, x, lm.weights + s.row * Labels);
                ink[j] = add(ink[j], a);
                merged[i][c] = true;
                ++counts[1];
                break;
            }
            const double total = add(blank[j], ink[j]);
            if (total != neg) top.include({total, j, 0});
        }

        double peak[Blocks], best = neg;
        if constexpr (Bounded) for (size_t k = 0; k < Blocks; ++k) {
            const size_t a = 1 + k*Block, end = std::min(a+Block, Channels);
            peak[k] = *std::max_element(x+a, x+end);
            best = std::max(best, peak[k]);
        }
        for (size_t i = 0; i < n; ++i) {
            const State &s = beam[i];
            const double *weight = lm.weights + s.row*Labels;
            const double *upper = lm.maxima + s.row*(Blocks+1);
            // The source mass is total or blank <= total. Use the same
            // two rounded additions as State::extend, with monotone operands.
            if (Bounded && (s.total + best) + upper[Blocks] < top.floor()) {
                counts[2] += Labels;
                continue;
            }
            for (size_t k = 0; k < Blocks; ++k) {
                const size_t a = 1 + k*Block, end = std::min(a+Block, Channels);
                if (Bounded && (s.total + peak[k]) + upper[k] < top.floor()) {
                    counts[3] += end-a;
                    continue;
                }
                for (size_t c = a; c < end; ++c) {
                    const auto sym = static_cast<Symbol>(c);
                    const double v = s.extend(sym, x, weight);
                    if (v >= top.floor() && v != neg && !merged[i][c])
                        top.include({v, i, sym});
                }
            }
        }
        top.rank();
        n = top.kept;
        for (size_t j = 0; j < n; ++j) {
            const auto &option = top.data[j];
            const size_t i = option.parent;
            const State &s = beam[i];
            State &out = next[j];
            std::memcpy(out.text, s.text, s.len);
            out.len = s.len;
            out.total = option.score;
            if (option.append) {
                out.text[out.len++] = option.append;
                out.history = ((s.history << 8) | option.append) & 0xffffffu;
                out.row = lm.lookup(out.history);
                out.blank = neg;
                out.ink = option.score;
            } else {
                out.history = s.history;
                out.row = s.row;
                out.blank = blank[i];
                out.ink = ink[i];
            }
        }
        std::swap(beam, next);
    }
    for (size_t i = 0; i < output_width; ++i) {
        lengths[i] = i < n ? static_cast<std::uint16_t>(beam[i].len) : 0;
        scores[i] = i < n ? beam[i].total : neg;
        if (i < n) std::memcpy(ids + i*steps, beam[i].text, beam[i].len);
    }
}
}  // namespace

extern "C" int ensemble16(const double *x, size_t nx, size_t rows, size_t steps,
                          const Key *keys, size_t histories, const double *weights, size_t nw,
                          const double *maxima, size_t nm, Symbol *ids, size_t ni,
                          std::uint16_t *lengths, size_t nl, double *scores, size_t ns,
                          Count *counts, size_t nc, size_t threads, size_t bounded) noexcept {
    if (!x || !keys || !weights || !maxima || !ids || !lengths || !scores || !counts ||
        bounded > 1 || !rows || rows > 32 || !steps || steps > MaxFrames ||
        !histories || histories > 500000 || (threads != 1 && threads != 4) ||
        nx != rows*steps*Channels || nw != histories*Labels || nm != histories*(Blocks+1) ||
        (nl != rows && nl != rows*Width) || ni != nl*steps || ns != nl || nc != rows*4) return 1;
    if (keys[0]) return 2;
    for (size_t i = 0; i < rows*steps; ++i) {
        bool live = false;
        for (size_t j = 0; j < Channels; ++j) {
            const auto v = x[i*Channels+j];
            if (v == neg) continue;
            if (!std::isfinite(v) || std::abs(v) > 1e40) return 3;
            live = true;
        }
        if (!live) return 3;
    }
    const Prior lm{keys, histories, weights, maxima};
    const size_t rank_count = nl/rows;
    const auto kernel = bounded ? &decode<true> : &decode<false>;
    auto run = [&](size_t rank) {
        for (size_t i = rank; i < rows; i += threads) {
            std::fill_n(counts+4*i, 4, 0);
            kernel(x+i*steps*Channels, steps, lm, rank_count, ids+i*rank_count*steps,
                   lengths+i*rank_count, scores+i*rank_count, counts+4*i);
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
    for (auto &worker : workers) if (worker.joinable()) worker.join();
    return status;
}
