// Peer queue transport for Wave. C310 SIMT/MTE primitives adapted from
// DeepEP's LL implementation (Copyright (c) 2026 DeepSeek, MIT, see ../LICENSE.DeepSeek).
#pragma once

#include "../common/mega_moe_panel_schedule.hpp"
#include <simt_api/device_functions.h>
#include <simt_api/common_functions.h>

namespace MegaMoePanel {
namespace routing {

constexpr uint32_t Threads = 512;
constexpr uint32_t Owners = Window::MatrixCores;
constexpr uint32_t Buckets = (Window::MaxExperts + Owners - 1U) / Owners;
constexpr uint32_t IndexBits = 14U;
constexpr uint32_t Mask = (1U << IndexBits) - 1U;
static_assert(Window::Rows * Window::MaxRoutes - 1U <= Mask);
static_assert(Window::MaxExperts * sizeof(uint32_t) <= Window::CountPage);
static_assert(Window::MaxExperts * Window::Rows * sizeof(uint64_t) <= Window::RecordPage);

// One epoch and row count per local expert, also published for empty experts.
constexpr uint32_t Reports = Window::Statistics + 8192;
static_assert(Reports + MaxLocal * sizeof(uint64_t) <= Protocol);

// The final prefix entry also carries the traversal for this expert.
// The 17-bit total includes 65536. A stride starting at the mean is
// at most 1033: one of the primes 1031 and 1033 must be coprime to n.
constexpr uint32_t TotalBits = 17U, ModeShift = 28U;
constexpr uint32_t TotalMask = (1U << TotalBits) - 1U;
// Mode 0 uses prefix search, 1..11 encode log2(width) + 1,
// and 12/13 identify one row from each even/odd source.
constexpr uint32_t EvenSources = 12U;
static_assert(Window::Rows <= 1024U && Window::Peers * Window::Rows <= TotalMask);

__simt_callee__ __aicore__ inline uint32_t traversal(uint32_t n, uint32_t votes, uint32_t width)
{
    const uint32_t live = votes & 255U;
    if (!live) return 0;
    uint32_t step = live == 1U ? 1U : (n + live - 1U) / live;
    while (step > 1U) {
        uint32_t a = n, b = step;
        while (b) {
            const uint32_t rest = a % b;
            a = b;
            b = rest;
        }
        if (a == 1U) break;
        ++step;
    }
    // Encode only patterns proved by every rank. Other distributions
    // keep the same permutation and resolve the owner by upper bound.
    uint32_t mode = 0;
    if (!(votes & 0xff00U) && width && !(width & (width - 1U))) {
        for (; width; width >>= 1U) ++mode;
    } else if (!(votes & 0xff0000U)) {
        mode = EvenSources;
    } else if (!(votes >> 24U)) {
        mode = EvenSources + 1U;
    }
    return n | (step << TotalBits) | (mode << ModeShift);
}

// A small batch fits a count, a flat slot and the complete FP32 gate
// into one store. The high tag bit distinguishes a live empty list from
// a retired head. A consumer always clears its slot before bank reuse.
constexpr uint32_t CountBits = 7U;
constexpr uint32_t HeadMask = ~((1U << (IndexBits + CountBits)) - 1U);
static_assert(Window::MaxHeadRows < (1U << CountBits));

constexpr __aicore__ __attribute__((always_inline)) uint32_t headTag(uint32_t epoch)
{
    return 0x80000000U | (epoch << (IndexBits + CountBits));
}

constexpr __aicore__ __attribute__((always_inline)) uint32_t headOffset(uint32_t epoch)
{
    return Window::Heads + (epoch & 1U) * Window::HeadPage;
}

// Split one expert evenly into M256 panels. Interior cuts align to M16.
constexpr __aicore__ __attribute__((always_inline)) uint32_t cut(uint32_t n, uint32_t panels, uint32_t index)
{
    if (!index) return 0;
    if (index == panels) return n;
    const uint32_t units = (n + 15U) >> 4;
    return ((units * index + panels - 1U) / panels) << 4;
}

constexpr __aicore__ __attribute__((always_inline)) Panel describe(uint32_t expert, uint32_t n, uint32_t count,
                                                                  uint32_t index)
{
    const uint32_t first = cut(n, count, index);
    const uint32_t rows = cut(n, count, index + 1U) - first;
    return (first << 16) | (index + 1U == count ? LastPanel : 0U) | (rows << 7) | expert;
}

// Both directory and row tickets carry the generation. Consumers erase
// used entries before releasing the bank, including across a tag wrap.
constexpr __aicore__ __attribute__((always_inline)) uint32_t ticket(uint32_t epoch)
{
    return 0x80000000U | ((epoch << IndexBits) & 0x7fffffffU);
}

// A source owns one list per local expert. Group the first sixteen entries
// of those lists together. Each page has space for world * local lists.
constexpr __aicore__ __attribute__((always_inline)) uint32_t address(uint32_t peer, uint32_t expert,
                                                                     uint32_t ordinal, uint32_t local)
{
    return (peer * Window::Rows + (ordinal & ~15U)) * local + expert * 16U + (ordinal & 15U);
}

__aicore__ inline __gm__ uint64_t* list(__gm__ uint8_t* base, uint32_t epoch)
{
    return reinterpret_cast<__gm__ uint64_t*>(base + Window::Records + (epoch & 1U) * Window::RecordPage);
}

// Partition the global expert IDs across publishers. The segment for one
// publisher may cross rank boundaries or cover part of a large local shard.
template <bool Short>
__simt_vf__ __aicore__ __launch_bounds__(Threads) void exchange(__gm__ int32_t* ids, __gm__ uint32_t* gates,
                                                                __gm__ uint64_t* peers, __gm__ uint8_t* window,
                                                                __gm__ uint32_t* prefix, __gm__ Panel* panels,
                                                                __gm__ int32_t* counts, __gm__ uint32_t* total,
                                                                uint32_t items, uint32_t rank, uint32_t core,
                                                                uint32_t epoch, uint32_t local, uint32_t world)
{
    // An odd pitch avoids bank aliasing for adjacent buckets.
    constexpr uint32_t ShortPitch = Packed ? Window::VectorCores + 1U : Window::MaxHeadRows + 2U;
    constexpr uint32_t Pitch = Short ? ShortPitch : Window::Rows + 1U;
    constexpr uint32_t MaxBuckets = Buckets;
    static_assert(MaxBuckets <= Threads && MaxBuckets * Owners >= Window::MaxExperts);
    const uint32_t experts = world * local;
    // Use half of the AIV0 lanes when their queues can hold every list
    // and one SIMT pass sees all slots. Other lanes can start expanding B.
    const bool group = Short && items <= Threads && experts <= (Owners / 2) * Buckets && local <= Owners / 2;
    const uint32_t writers = group ? Owners / 2 : Owners;
    const uint32_t span = (experts + writers - 1U) / writers;
    const uint32_t base = core * span;
    const uint32_t left = base < experts ? experts - base : 0U;
    const uint32_t buckets = left < span ? left : span;
    if (!buckets && core >= local) return;

    alignas(32) __ubuf__ uint32_t length[MaxBuckets];
    alignas(32) __ubuf__ uint32_t queue[MaxBuckets * Pitch];
    alignas(32) __ubuf__ uint64_t destinations[MaxBuckets];
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid / 32U, lane = tid % 32U;
    const uint32_t page = Window::Directory + (epoch & 1U) * Window::CountPage;
    const uint32_t generation = ticket(epoch);
    if (tid < buckets) {
        destinations[tid] = peers[(base + tid) / local];
        length[tid] = 0;
    }
    asc_syncthreads();
    for (uint32_t flat = tid; flat < items; flat += Threads) {
        const uint32_t bucket = static_cast<uint32_t>(ids[flat]) - base;
        if (bucket < buckets) {
            // The routing contract permits at most one visit per token per expert.
            const uint32_t i = asc_atomic_add(length + bucket, 1U);
            queue[Pitch * bucket + i] = flat;
        }
    }
    asc_syncthreads();

    // Post every count (including zero) before the receiving warp can poll.
    // Each independent row ticket binds the weight and token slot atomically.
    if (tid < buckets) {
        auto* target = reinterpret_cast<__gm__ uint8_t*>(destinations[tid]);
        const uint32_t index = rank * local + (base + tid) % local;
        if constexpr (Short) {
            const uint32_t n = length[tid];
            uint64_t head = headTag(epoch) | (n << IndexBits);
            if (n) {
                const uint32_t flat = queue[Pitch * tid];
                head |= (static_cast<uint64_t>(gates[flat]) << 32) | flat;
            }
            auto* dst = reinterpret_cast<__gm__ uint64_t*>(target + headOffset(epoch));
            asc_stcg(dst + index, head);
        } else {
            auto* dst = reinterpret_cast<__gm__ uint32_t*>(target + page);
            asc_stcg(dst + index, generation | length[tid]);
        }
    }
    if (core < local) asc_syncthreads();
    for (uint32_t id = warp; id < buckets; id += Threads / 32U) {
        auto* target = reinterpret_cast<__gm__ uint8_t*>(destinations[id]);
        auto* records = reinterpret_cast<__gm__ uint64_t*>(target + Window::Records + (epoch & 1U) * Window::RecordPage);
        const uint32_t expert = (base + id) % local;
        for (uint32_t i = lane + uint32_t(Short); i < length[id]; i += 32U) {
            const uint32_t flat = queue[Pitch * id + i];
            const uint64_t value = (static_cast<uint64_t>(gates[flat]) << 32) | generation | flat;
            asc_stcg(records + address(rank, expert, i, local), value);
        }
    }
    if (core >= local || warp != Threads / 32U - 1U) return;

    auto* reports = reinterpret_cast<__gm__ uint64_t*>(window + Reports);
    auto* incoming = reinterpret_cast<__gm__ volatile uint32_t*>(window + page);
    const uint32_t stride = (world + 7U) & ~7U;
    for (uint32_t expert = core; expert < local; expert += Owners) {
        uint32_t sum = 0, votes = 0, width = 0;
        for (uint32_t first = 0; first < world; first += 32U) {
            const uint32_t i = first + lane;
            uint32_t row = 0;
            // Inactive lanes contribute zero to the scan and never touch a peer.
            if (i < world) {
                const uint32_t index = i * local + expert;
                if constexpr (Short) {
                    auto* head = reinterpret_cast<__gm__ volatile uint64_t*>(window + headOffset(epoch)) + index;
                    do {
                        row = static_cast<uint32_t>(*head);
                    } while ((row & HeadMask) != headTag(epoch));
                    row = (row & ~HeadMask) >> IndexBits;
                    if (!row) *head = 0;  // The puller retires nonempty heads.
                } else {
                    auto* count = incoming + index;
                    do {
                        row = *count;
                    } while ((row & ~Mask) != generation);
                    *count = 0;
                    row &= Mask;
                }
            }
            if (!first) width = asc_shfl(row, 0);
            // Four independent byte sums: active sources and violations
            // of the uniform, even-only and odd-only patterns respectively.
            const uint32_t vote = uint32_t(row != 0) | (uint32_t(row != width) << 8U) |
                                  (uint32_t(row != 1U - (i & 1U)) << 16U) | (uint32_t(row != (i & 1U)) << 24U);
            votes += asc_reduce_add(i < world ? vote : 0U);
#pragma unroll
            for (uint32_t offset = 1; offset < 32U; offset <<= 1) {
                const uint32_t prev = asc_shfl_up(row, offset);
                if (lane >= offset) row += prev;
            }
            row += sum;
            if (i + 1U < world) asc_stcg(prefix + expert * stride + i, row);
            sum = asc_shfl(row, 31);
        }
        if (!lane) {
            asc_stcg(prefix + expert * stride + world - 1U, traversal(sum, votes, width));
            if (counts) counts[expert] = static_cast<int32_t>(sum);
        }
        asc_threadfence();
        if (!lane) asc_stcg(reports + expert, (static_cast<uint64_t>(epoch) << 32) | sum);
    }
    if (core) return;

    // All local reports owned by core zero are ready before it starts to
    // wait on the other cores. Carry the panel count across groups of 32.
    uint32_t written = 0;
    auto* ready = reinterpret_cast<__gm__ volatile uint64_t*>(reports);
    for (uint32_t first = 0; first < local; first += 32U) {
        const uint32_t expert = first + lane;
        uint32_t n = 0;
        if (expert < local) {
            uint64_t report;
            do {
                report = ready[expert];
            } while (static_cast<uint32_t>(report >> 32) != epoch);
            n = static_cast<uint32_t>(report);
        }
        const uint32_t count = (n + 255U) >> 8;
        uint32_t end = count;
#pragma unroll
        for (uint32_t offset = 1; offset < 32U; offset <<= 1) {
            const uint32_t prev = asc_shfl_up(end, offset);
            if (lane >= offset) end += prev;
        }
        for (uint32_t j = 0; j < count; ++j) {
            auto* panel = panels + written + (end - count) + j;
            asc_stcg(panel, describe(expert, n, count, j));
        }
        written += asc_shfl(end, 31);
    }
    asc_threadfence();
    if (!lane) asc_stcg(total, written + 1U);
}

}  // namespace routing

template <bool Short, bool Trace>
__aicore__ inline void publish(const Flow& f, Clock<Trace>& clock)
{
    const auto& a = f.a;
    clock.start(Metadata);
    // Leave the first shared G1 consumers available while receivers poll counts.
    const uint32_t shift = Packed && f.sharedN() && a.bs <= 256U ? f.upCols() / 2U : 0U;
    const uint32_t owner = (f.core + routing::Owners - shift) & (routing::Owners - 1U);
    asc_vf_call<routing::exchange<Short>>(
        dim3(routing::Threads, 1, 1), a.ids, reinterpret_cast<__gm__ uint32_t*>(a.gates), a.peers, a.window,
        f.prefix(0), f.panels(), a.counts, f.total(), a.bs * f.routesN(), a.rank, owner, f.epoch, f.locals(), a.world);
    fence<PIPE_V, PIPE_S>(0);
    clock.stop(Metadata);
}

struct Puller : PullLayout {
    uint32_t stages = 0, firstWave = 0, reported = 0;
    bool singles = false;
    bool done = false;
    uint32_t blocks = 0, block = 0, preview = 0, stage = 0;
    uint32_t expert = 0, cursor = 0, limit = 0;
    uint32_t total = 0, mode = 0, pos = 0, delta = 0;

    template <typename T>
    __aicore__ static inline __ubuf__ T* ub(uint32_t offset)
    {
        return reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(offset));
    }

    __aicore__ inline void init(const Flow& f)
    {
        // The existing two 2-row slots hold four single rows. Reserve
        // one data and scale stripe per event. No pairing while in this mode.
        singles = !Packed && f.a.clamp < 0.0F && f.a.bs > 64U && f.a.bs <= 128U && f.a.world == 64U && f.width() == 7168U;
        stages = singles ? 4U : slots(f.width(), Packed);
        firstWave = (routing::Owners + f.upCols() - 1U) / f.upCols();
        // Prime the address cache while sub0 is still counting routes.
        const uint32_t bytes = f.a.world * sizeof(uint64_t);
        asc_copy_gm2ub_align(ub<uint8_t>(Bases), reinterpret_cast<__gm__ uint8_t*>(f.a.peers), 1, bytes, 0, 0, false,
                             asc_load_l2_cache_mode::NOTALLOC_KEEP, bytes, Window::Peers * sizeof(uint64_t));
        for (uint32_t i = 0; i < 8; ++i) ub<uint32_t>(Delta)[i] = i == 0;
        fence<PIPE_S, PIPE_MTE3>(2);
        for (uint32_t i = 0; i < stages; ++i) signal<PIPE_MTE3, PIPE_MTE2>(i);
    }

    // Cache the page with the prefixes to keep scalar GM loads out of
    // the issue loop. Only extreme expert skew requires another page.
    __aicore__ inline void readPage(const Flow& f)
    {
        const uint32_t base = block - block % Page;
        const uint32_t left = blocks - base;
        const uint32_t bytes = ((left < Page ? left : Page) * sizeof(Panel) + 31U) & ~31U;
        asc_copy_gm2ub_align(ub<uint8_t>(Directory), reinterpret_cast<__gm__ uint8_t*>(f.panels() + base), 1, bytes, 0,
                             0, false, asc_load_l2_cache_mode::NOTALLOC_KEEP, bytes, bytes);
    }

    // A report publishes one complete prefix. Only use consecutive
    // reports from this epoch. Each row still requires its own ticket.
    __aicore__ inline bool acquire(const Flow& f)
    {
        const uint32_t encoded = asc_load_dev(f.total());
        uint32_t experts = f.locals();
        if (encoded) {
            blocks = panelCount(encoded);
            done = block == blocks;
        } else {
            if (block >= firstWave) return false;
            auto* reports = reinterpret_cast<__gm__ uint64_t*>(f.a.window + routing::Reports);
            experts = reported;
            while (experts < f.locals() && preview < firstWave) {
                const uint64_t report = asc_load_dev(reports + experts);
                if (static_cast<uint32_t>(report >> 32) != f.epoch) break;
                const uint32_t n = static_cast<uint32_t>(report), count = (n + 255U) >> 8;
                for (uint32_t j = 0; j < count && preview < firstWave; ++j)
                    ub<volatile Panel>(Directory)[preview++] = routing::describe(experts, n, count, j);
                ++experts;
            }
            reported = experts;
            if (preview == block) return false;
        }
        asc_sync_data_barrier(DSB_DDR);
        if (!done) {
            fence<PIPE_S, PIPE_MTE2>(2);
            const uint32_t bytes = experts * ((f.a.world + 7U) & ~7U) * sizeof(uint32_t);
            asc_copy_gm2ub_align(ub<uint32_t>(Ends), f.prefix(0), 1, bytes, 0, 0, false,
                                 asc_load_l2_cache_mode::NOTALLOC_KEEP, bytes, bytes);
            if (encoded) readPage(f);
        }
        // Also order the address-table prefetch when the rank receives no rows.
        fence<PIPE_MTE2, PIPE_S>(2);
        return true;
    }

    __aicore__ inline uint32_t openPanel(const Flow& f)
    {
        if (block && block % Page == 0) {
            fence<PIPE_S, PIPE_MTE2>(2);
            readPage(f);
            fence<PIPE_MTE2, PIPE_S>(2);
        }
        const Panel panel = ub<volatile Panel>(Directory)[block % Page];
        expert = panelExpert(panel);
        const uint32_t pitch = (f.a.world + 7U) & ~7U;
        const uint32_t plan = ub<volatile uint32_t>(Ends)[expert * pitch + f.a.world - 1U];
        total = plan & routing::TotalMask;
        mode = plan >> routing::ModeShift;
        const uint32_t stride = (plan & ((1U << routing::ModeShift) - 1U)) >> routing::TotalBits;
        // One owner advances by a whole core group. Only initialization
        // needs division. The inner loop wraps with a single subtraction.
        pos = ((panelFirst(panel) + f.core) * stride) % total;
        delta = (routing::Owners * stride) % total;
        return panelRows(panel);
    }

    __aicore__ inline uint32_t advance(uint32_t index) const
    {
        const uint32_t next = index + delta;
        return next < total ? next : next - total;
    }

    __aicore__ inline uint32_t locate(const Flow& f, uint32_t& begin, uint32_t& end) const
    {
        if (mode >= routing::EvenSources) {
            begin = pos;
            end = pos + 1U;
            return 2U * pos + (mode & 1U);
        }
        if (mode) {
            const uint32_t shift = mode - 1U;
            const uint32_t peer = pos >> shift;
            begin = peer << shift;
            end = begin + (1U << shift);
            return peer;
        }
        const uint32_t world = f.a.world;
        auto* p = ub<volatile uint32_t>(Ends) + expert * ((world + 7U) & ~7U);
        uint32_t i = 0;
#pragma unroll
        for (uint32_t step = Window::Peers / 2U; step; step >>= 1U) {
            if (i + step < world && p[i + step - 1U] <= pos) i += step;
        }
        begin = i ? p[i - 1U] : 0U;
        end = i + 1U < world ? p[i] : total;
        return i;
    }

    __aicore__ inline void transfer(const Flow& f, uint32_t peer, uint32_t token, uint32_t n, uint32_t pitch)
    {
        const uint32_t Width = f.inputBytes(), SF = f.width() / 32U;
        const uint32_t sfStride = (SF + 31U) & ~31U;
        auto* input = reinterpret_cast<__gm__ uint8_t*>(ub<volatile uint64_t>(Bases)[peer]) + Window::Input;
        auto* data = ub<uint8_t>(Data) + Width * (singles ? stage : 2U * stage);
        auto* scale = ub<uint8_t>(Scale) + sfStride * (singles ? stage : 2U * stage);
        constexpr auto load = asc_load_l2_cache_mode::NOTALLOC_KEEP;
        constexpr auto store = static_cast<asc_store_l2_cache_mode>(12);  // shared, write-through
        waitFlag<PIPE_MTE3, PIPE_MTE2>(stage);
        asc_copy_gm2ub_align(data, input + token * Width, n, Width, 0, 0, false, load, pitch * Width, Width);
        asc_copy_gm2ub_align(scale, input + Window::Rows * Width + token * SF, n, SF, 0, 0, false, load, pitch * SF,
                             sfStride);
        fence<PIPE_MTE2, PIPE_MTE3>(stage);
        const uint32_t rowStep = n == 2 ? routing::Owners : 1U;
        asc_copy_ub2gm_align(f.input(false, true, block) + cursor * Width, data, n, Width, store,
                             rowStep * Width, Width);
        asc_copy_ub2gm_align(f.scales(false, true, block) + cursor * SF, scale, n, SF, store,
                             rowStep * SF, sfStride);
        signal<PIPE_MTE3, PIPE_MTE2>(stage);
        stage = (stage + 1U) & (stages - 1U);
    }

    __aicore__ inline void save(const Flow& f, uint32_t row, uint32_t peer, uint64_t record)
    {
        const uint32_t flat = static_cast<uint32_t>(record) & routing::Mask;
        auto* weights = reinterpret_cast<__gm__ uint32_t*>(f.weights(block));
        asc_store_dev(weights + row, static_cast<uint32_t>(record >> 32));
        asc_store_dev(f.returnTag(block, row), (peer << 16) | flat);
    }

    __aicore__ inline bool issue(const Flow& f)
    {
        uint32_t begin, end;
        const uint32_t peer = locate(f, begin, end);
        const uint32_t ordinal = pos - begin;
        auto* table = routing::list(f.a.window, f.epoch);
        const bool headsLive = Window::useHeads(f.a.bs, !Packed && f.a.clamp < 0.0F);
        const bool head = headsLive && !ordinal;
        auto* heads = reinterpret_cast<__gm__ uint64_t*>(f.a.window + routing::headOffset(f.epoch));
        auto* ptr = head ? heads + peer * f.locals() + expert
                         : table + routing::address(peer, expert, ordinal, f.locals());
        const uint32_t tag = routing::ticket(f.epoch);
        uint64_t a = asc_load_dev(ptr);
        if (head ? (static_cast<uint32_t>(a) & routing::HeadMask) != routing::headTag(f.epoch)
                 : (static_cast<uint32_t>(a) & ~routing::Mask) != tag) return false;
        uint32_t token = (static_cast<uint32_t>(a) & routing::Mask) / f.routesN();

        // On the first wave a second ready ticket from this owner can
        // share a strided DMA. Never stall on it or pair across sources.
        uint32_t n = 1, pitch = 1;
        uint32_t next = advance(pos);
        __gm__ uint64_t* other = nullptr;
        uint64_t b = 0;
        if (!singles && block < firstWave && !head && cursor + routing::Owners < limit && next >= begin && next < end &&
            !(headsLive && next == begin)) {
            other = table + routing::address(peer, expert, next - begin, f.locals());
            b = asc_load_dev(other);
            const uint32_t second = (static_cast<uint32_t>(b) & routing::Mask) / f.routesN();
            const uint32_t distance = second < token ? token - second : second - token;
            if ((static_cast<uint32_t>(b) & ~routing::Mask) == tag && distance && distance <= 128U) {
                if (second < token) {
                    const uint64_t tmp = a;
                    a = b;
                    b = tmp;
                    token = second;
                }
                n = 2;
                pitch = distance;
            }
        }
        transfer(f, peer, token, n, pitch);
        save(f, cursor, peer, a);
        asc_store_dev(ptr, uint64_t{0});
        if (n == 2) {
            save(f, cursor + routing::Owners, peer, b);
            asc_store_dev(other, uint64_t{0});
            next = advance(next);
        }
        cursor += n * routing::Owners;
        pos = next;
        return true;
    }

    __aicore__ inline void release(const Flow& f)
    {
        // Scalar stores retire here. Queue the progress increment on MTE3
        // itself, ordered after both payloads but off the scalar critical path.
        asc_sync_data_barrier(DSB_DDR);
        asc_sync_pipe(PIPE_MTE3);
        asc_set_atomic_add_int32();
        asc_copy_ub2gm_align(f.line(Pulled, block), ub<uint32_t>(Delta), 1, 32,
                             asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, 32, 32);
        asc_set_atomic_none();
        done = ++block == blocks;
    }

    template <bool Trace>
    __aicore__ inline bool step(const Flow& f, Clock<Trace>& clock)
    {
        if (done) return false;
        if (cursor >= limit) {
            if (!blocks && block >= preview && !acquire(f)) return false;
            if (done) return true;
            limit = openPanel(f);
            cursor = f.core;
            if (cursor >= limit) {
                done = ++block == blocks;
                return true;
            }
            clock.start(Pull, block, 1U + (limit - cursor - 1U) / routing::Owners);
        }
        const uint32_t before = cursor;
        // Bound a turn by one panel. A missing ticket yields to FIX and
        // return traffic without consuming the ticket or advancing the row.
        while (cursor < limit && issue(f)) {}
        if (cursor < limit) return cursor != before;
        release(f);
        clock.stop(Pull);
        return true;
    }

    __aicore__ inline void finish(const Flow&)
    {
        for (uint32_t i = 0; i < stages; ++i) waitFlag<PIPE_MTE3, PIPE_MTE2>(i);
        fence<PIPE_MTE3, PIPE_S>(2);
    }
};

}  // namespace MegaMoePanel
