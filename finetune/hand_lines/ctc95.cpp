// Sum all CTC alignments of a fixed list of collapsed paths. No beam or prior.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>
#include <vector>

namespace {
using std::size_t;
using Symbol = std::uint8_t;
constexpr size_t Channels = 165, Streams = 4, MaxFrames = 256, MaxPaths = 64;
constexpr double neg = -std::numeric_limits<double>::infinity();
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

double add(double a, double b) {
    if (a < b) std::swap(a, b);
    if (b == neg) return a;
    return a + std::log1p(std::exp(b - a));
}

struct Node {
    size_t parent;
    Symbol label;
    bool repeat;
};

struct Targets {
    std::vector<Node> nodes{{0, 0, false}};  // Empty prefix.
    size_t terminal[MaxPaths];

    // Adjacent paths in lexical order can reuse their common prefix.
    // New nodes always follow their parents. Preserve the caller's column order.
    bool build(const Symbol *ids, size_t count, size_t frames) {
        size_t order[MaxPaths], prefix[MaxFrames+1]{};
        std::iota(order, order+count, size_t{0});
        std::sort(order, order+count, [&](size_t i, size_t j) {
            return std::memcmp(ids+i*frames, ids+j*frames, frames) < 0;
        });
        const Symbol *last = nullptr;
        for (size_t i = 0; i < count; ++i) {
            const auto path = ids + order[i]*frames;
            size_t common = 0;
            if (last) {
                while (common < frames && path[common] == last[common]) ++common;
                if (common == frames) return false;  // Duplicate.
            }
            size_t len = 0, repeats = 0;
            while (len < frames && path[len]) {
                if (path[len] >= Channels) return false;
                const bool repeated = len && path[len] == path[len-1];
                repeats += repeated;
                if (len >= common) {
                    prefix[len+1] = nodes.size();
                    nodes.push_back({prefix[len], path[len], repeated});
                }
                ++len;
            }
            if (len+repeats > frames ||
                !std::all_of(path+len, path+frames, [](Symbol x) { return x == 0; })) return false;
            terminal[order[i]] = prefix[len];
            last = path;
        }
        return true;
    }
};

struct Mass {
    double blank = neg, ink = neg, total = neg;
};

void forward(const double *x, size_t frames, const Targets &paths, size_t count,
             Mass *state, double *out) {
    std::fill_n(state, paths.nodes.size(), Mass{});
    state[0].blank = state[0].total = 0;
    for (size_t t = 0; t < frames; ++t, x += Channels) {
        // Descending updates leave the parent's preceding-frame mass intact.
        for (size_t j = paths.nodes.size()-1; j > 0; --j) {
            const auto &node = paths.nodes[j];
            const auto &parent = state[node.parent];
            auto &q = state[j];
            q.blank = q.total + x[0];
            q.ink = add(q.ink, node.repeat ? parent.blank : parent.total) + x[node.label];
            q.total = add(q.blank, q.ink);
        }
        state[0].blank = state[0].total += x[0];
    }
    for (size_t j = 0; j < count; ++j) out[j] = state[paths.terminal[j]].total;
}

bool normalized(const double *x) {
    long double sum = 0;
    for (size_t i = 0; i < Channels; ++i) {
        if (!std::isfinite(x[i]) || x[i] > 1e-12 || x[i] < -1e12) return false;
        sum += std::exp(x[i]);
    }
    return std::abs(sum - 1) <= 1e-10L;
}
}  // namespace

extern "C" int ctc95(const double *x, size_t nx, size_t frames, const Symbol *ids, size_t ni,
                     size_t count, double *out, size_t no, size_t threads) noexcept {
    if (!x || !ids || !out || !frames || frames > MaxFrames || !count || count > MaxPaths ||
        (threads != 1 && threads != Streams) || nx != Streams*frames*Channels ||
        ni != count*frames || no != Streams*count) return 1;
    for (size_t i = 0; i < nx; i += Channels) if (!normalized(x+i)) return 2;

    std::array<std::thread, Streams-1> workers;
    int status = 0;
    try {
        Targets targets;
        if (!targets.build(ids, count, frames)) return 3;
        std::vector<Mass> workspace(threads*targets.nodes.size());
        auto run = [&](size_t rank) {
            for (size_t i = rank; i < Streams; i += threads) {
                forward(x+i*frames*Channels, frames, targets, count,
                        workspace.data()+rank*targets.nodes.size(), out+i*count);
            }
        };
        try {
            for (size_t i = 1; i < threads; ++i) workers[i-1] = std::thread(run, i);
            run(0);
        } catch (...) {
            status = 4;
        }
        for (auto &worker : workers) if (worker.joinable()) worker.join();
    } catch (...) {
        return 5;
    }
    return status;
}
