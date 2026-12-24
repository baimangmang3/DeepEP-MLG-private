// Shared AIC/AIV schedule for registered W4 panels.
// Projection tiling follows the DeepEP feat/ep64-ll-optimization study.
// See ../LICENSE.DeepSeek for the DeepSeek MIT notice for adapted C310 primitives.
#pragma once
#include "mega_moe_panel_buffers.hpp"
#include "../../common/ascend_timer_v2.hpp"
#include <c_api/asc_simd.h>

namespace MegaMoePanel {
constexpr bool Packed = DEEPEP_PANEL_FP4;
constexpr uint32_t MaxLocal = Window::MaxLocal;
// Each expert contributes at most one partial M256 panel. Bound the
// number of full panels by both the EP fan-in and the expert directory.
constexpr uint32_t Capacity = Window::Rows * Window::MaxExperts / 256U + Window::MaxLocal;
constexpr uint32_t Protocol = Window::Statistics + (128U << 10);
constexpr uint32_t Lines = Protocol + 8192;
// Four 128-byte sectors per completion group. Place stages that are
// 32 panels apart into distinct quarters of a sector, keeping the common
// case (up to 32 live panels) free of unrelated atomic updates.
constexpr uint32_t SharedSlots = 4U * Capacity;
constexpr uint32_t ProgressSlots = SharedSlots + 12;
constexpr uint32_t ProgressStripes = (ProgressSlots + 511U) / 512U;
constexpr uint32_t ProgressBytes = ProgressStripes * 128U * 512U;
static_assert(Lines + ProgressBytes <= Window::Results);
// Keep two independent progress directories, one for each result bank.
constexpr uint32_t Alternate = Window::Records + 2 * Window::RecordPage;
constexpr uint32_t AlternateLines = Alternate + (Lines - Protocol);
static_assert(!(Alternate & 511U));
static_assert(AlternateLines + ProgressBytes <= Window::Heads);

__aicore__ inline uint32_t panelCount(uint32_t encoded)
{
    return encoded - 1U;
}

struct Args {
    uint32_t bs, rank;
    float clamp;
    __gm__ uint64_t* peers;
    __gm__ uint8_t *window, *scratch, *x, *sx, *w1, *w2, *sw1, *sw2;
    __gm__ int16_t *s1, *s2, *ss1, *ss2;
    __gm__ int32_t *ids, *counts;
    __gm__ float* gates;
    __gm__ bfloat16_t* y;
    uint64_t channels;
    __gm__ int64_t* timer;
    uint32_t h, i, k, experts, shared, world;
};

// Persistent owner words live outside the banked total and issue words.
// AIC takes its generation from its own AIV0, which retires after event 7.
__aicore__ inline __gm__ uint32_t* lifetime(const Args& a, uint32_t owner)
{
    return reinterpret_cast<__gm__ uint32_t*>(a.window + Protocol) + (40U + owner) * 16U;
}
static_assert(Protocol + (40U + 64U) * 64U <= Lines);

struct Tile {
    uint32_t block, column, expert, rows;
    bool shared, up, firstPanel, lastPanel;
};
enum Stage : uint32_t { Pulled, Up, Upper, Down, SharedUp, SharedUpper, SharedDown };

template<pipe_t Pipe>
__aicore__ inline void arrive(uint32_t sub, uint32_t id)
{
    asc_sync_intra_arrive(Pipe, (sub << 4U) | id);
}
template<pipe_t Pipe>
__aicore__ inline void take(uint32_t sub, uint32_t id)
{
    if ASCEND_IS_AIC {
        asc_sync_intra_wait(Pipe, (sub << 4U) | id);
    } else {
        asc_sync_intra_wait(Pipe, id);
    }
}
template<pipe_t From, pipe_t To>
__aicore__ inline void signal(uint32_t id)
{
    asc_sync_notify(From, To, static_cast<event_t>(id));
}
template<pipe_t From, pipe_t To>
__aicore__ inline void waitFlag(uint32_t id)
{
    asc_sync_wait(From, To, static_cast<event_t>(id));
}
template<pipe_t From, pipe_t To>
__aicore__ inline void fence(uint32_t id)
{
    signal<From, To>(id);
    waitFlag<From, To>(id);
}

// The input and result banks are registered with transport. Private GM stores
// one contiguous record per panel; no tensor is recycled while a peer reads it.
struct Flow {
    const Args& a;
    uint32_t core, epoch;
    static constexpr uint32_t Packing = Packed ? 2U : 1U;
    __aicore__ inline uint32_t width() const { return a.h; }
    __aicore__ inline uint32_t inner() const { return a.i; }
    __aicore__ inline uint32_t routesN() const { return a.k; }
    __aicore__ inline uint32_t locals() const { return a.experts; }
    __aicore__ inline uint32_t sharedN() const { return a.shared; }
    __aicore__ inline uint32_t upCols() const { return inner() / 128U; }
    __aicore__ inline uint32_t downCols() const { return width() / 256U; }
    __aicore__ inline uint32_t inputBytes() const { return width() / Packing; }
    __aicore__ inline uint32_t activationPitch() const { return inputBytes() + width() / 32U; }
    __aicore__ inline uint32_t midPitch() const { return inner() / Packing + inner() / 32U; }
    __aicore__ inline uint32_t panelBytes() const
    {
        return 256U * (activationPitch() + midPitch() + 2U * width() + 8U);
    }
    __aicore__ inline __gm__ uint8_t* sharedBase(uint32_t block) const
    {
        return a.scratch + (512U << 10) + block * 256U * (inner() + inner() / 32U + 2U * width());
    }
    __aicore__ inline __gm__ uint8_t* routedBase(uint32_t block) const
    {
        return a.scratch + (32U << 20) + static_cast<uint64_t>(block) * panelBytes();
    }
    __aicore__ inline __gm__ uint8_t* input(bool shared, bool up, uint32_t block) const
    {
        if (shared) return up ? a.x + block * 256U * width() : sharedBase(block);
        return routedBase(block) + (up ? 0U : 256U * activationPitch());
    }
    __aicore__ inline __gm__ uint8_t* scales(bool shared, bool up, uint32_t block) const
    {
        if (shared) return up ? a.sx + block * 256U * (width() / 32U) : sharedBase(block) + 256U * inner();
        return routedBase(block) + 256U * (up ? inputBytes() : activationPitch() + inner() / Packing);
    }
    __aicore__ inline __gm__ bfloat16_t* output(bool shared, uint32_t block) const
    {
        auto* addr = shared ? sharedBase(block) + 256U * (inner() + inner() / 32U)
                            : routedBase(block) + 256U * (activationPitch() + midPitch());
        return reinterpret_cast<__gm__ bfloat16_t*>(addr);
    }
    __aicore__ inline __gm__ float* weights(uint32_t block) const
    {
        return reinterpret_cast<__gm__ float*>(routedBase(block) + panelBytes() - 2048);
    }
    __aicore__ inline __gm__ uint32_t* routes(uint32_t block) const
    {
        return reinterpret_cast<__gm__ uint32_t*>(routedBase(block) + panelBytes() - 1024);
    }
    // A long routed wave has eight rows or fewer per owner.
    // Group four consecutive panels of that owner's tags in one sector.
    // The sparse/skew overflow keeps the original per-panel storage.
    static constexpr uint32_t StripeStep = 7U;
    static constexpr uint32_t BookOffset = 64U << 10, BookPanels = 64U;
    static constexpr uint32_t PrefixOffset = 52U << 10;
    static_assert(Capacity * sizeof(Panel) <= PrefixOffset);
    static_assert(PrefixOffset + 2U * Window::MaxExperts * sizeof(uint32_t) <= BookOffset);
    static_assert(BookOffset + BookPanels * 1024U <= (512U << 10));
    __aicore__ inline bool booked(uint32_t block) const
    {
        return !Packed && a.bs * routesN() > 3U * 256U * locals() && block < BookPanels;
    }
    __aicore__ inline __gm__ uint32_t* returnTag(uint32_t block, uint32_t row) const
    {
        if (!booked(block)) return routes(block) + row;
        // Undo Sender's rotation. The rank-dependent phase is constant
        // within this rank, so it need not be part of the address.
        const uint32_t slot = (row - StripeStep * block) & 31U;
        auto* book = reinterpret_cast<__gm__ uint32_t*>(a.scratch + BookOffset);
        return book + (block >> 2U) * 1024U + slot * 32U + (block & 3U) * 8U + (row >> 5U);
    }
    __aicore__ inline __gm__ Panel* panels() const
    {
        return reinterpret_cast<__gm__ Panel*>(a.scratch);
    }
    __aicore__ inline __gm__ uint32_t* prefix(uint32_t expert) const
    {
        return reinterpret_cast<__gm__ uint32_t*>(a.scratch + PrefixOffset) + expert * ((a.world + 7U) & ~7U);
    }
    __aicore__ inline __gm__ uint32_t* total() const
    {
        return reinterpret_cast<__gm__ uint32_t*>(a.window + ((epoch & 1U) ? Protocol : Alternate));
    }
    __aicore__ inline __gm__ uint32_t* issued() const
    {
        return total() + 16 * (1 + core);
    }
    __aicore__ inline __gm__ uint32_t* counter(uint32_t slot) const
    {
        const uint32_t group = (slot & 127U) + ((slot >> 9) << 7);
        const uint32_t quarter = (slot >> 7) & 3U;
        const uint32_t arena = (epoch & 1U) ? Lines : AlternateLines;
        return reinterpret_cast<__gm__ uint32_t*>(a.window + arena + 512U * group + 32U * quarter);
    }
    __aicore__ inline __gm__ uint32_t* first(uint32_t phase, uint32_t block) const
    {
        const uint32_t slot = phase < SharedUp ? 4 * block + phase : SharedSlots + 3 * block + phase - SharedUp;
        return counter(slot);
    }
    __aicore__ inline __gm__ uint32_t* line(uint32_t phase, uint32_t block) const
    {
        return first(phase, block) + 32U * (core & 3U);
    }
    __aicore__ inline void mark(uint32_t phase, uint32_t block, uint32_t amount = 1) const
    {
        asc_atomic_add(line(phase, block), amount);
    }
    __aicore__ inline bool ready(uint32_t phase, uint32_t block, uint32_t expect) const
    {
        auto* p = first(phase, block);
        const uint32_t a = asc_load_dev(p), b = asc_load_dev(p + 32);
        const uint32_t c = asc_load_dev(p + 64), d = asc_load_dev(p + 96);
        return (a + b) + (c + d) >= expect;
    }
    __aicore__ static inline void backoff()
    {
        const auto start = asc_get_system_cycle();
        while (asc_get_system_cycle() - start < 64U) {}
    }
    __aicore__ inline void wait(uint32_t phase, uint32_t block, uint32_t expect) const
    {
        while (!ready(phase, block, expect)) backoff();
        asc_sync_data_barrier(DSB_DDR);
    }
};

// Each locality domain owns half the columns. The cursors count issued
// columns in that domain, even when a particular core skips the final tile.
struct Schedule {
    uint32_t head = 0, up = 0, down = 0, tail = 0;
    uint32_t encoded = 0;
    bool done = false;

    __aicore__ inline bool tryNext(const Flow& f, Tile& out)
    {
        const uint32_t groups = f.sharedN() * ((f.a.bs + 255U) >> 8);
        const uint32_t u = f.upCols() / 2U, d = f.downCols() / 2U;
        const uint32_t sharedUp = u * groups;
        for (;;) {
            uint32_t base, count, origin, step = 16;
            bool shared, first;
            if (head < sharedUp) {
                shared = first = true;
                count = sharedUp;
                base = head;
                head += step;
                origin = 0;
            } else {
                if (!encoded) {
                    encoded = asc_load_dev(f.total());
                    if (!encoded) return false;
                    asc_sync_data_barrier(DSB_DDR);
                }
                const uint32_t blocks = panelCount(encoded);
                const uint32_t upEnd = blocks * u, downEnd = blocks * d;
                // Rotate the final down tasks onto lanes with one fewer
                // up tile. Split only when two turns and the shared tail
                // fit those lanes. All three consumers use this iterator.
                const uint32_t light = step - upEnd % step;
                const uint32_t rest = downEnd % step;
                const bool shortTail = !Packed && groups == 1U && d <= light &&
                                       rest > light && rest <= 2U * light;
                // Cover the next G2 turn, then keep two G1 panels ahead.
                const uint32_t last = down + step < downEnd ? down + step : downEnd;
                const uint32_t required = (last + d - 1U) / d;
                // Advance only the final MLG up turn. All three consumers derive
                // this order from the same sealed count, never a local ready bit.
                const bool finishUp = !Packed && f.a.clamp < 0.0F && f.a.bs > 64U && f.a.bs <= 128U &&
                                      up + step >= upEnd && up < u * (required + 3U);
                if (up < upEnd && (down >= downEnd || up < u * (required + 2U) || finishUp)) {
                    first = true;
                    shared = false;
                    count = upEnd;
                    base = up;
                    up += step;
                    origin = sharedUp;
                } else if (down < downEnd) {
                    shared = first = false;
                    count = downEnd;
                    base = down;
                    if (shortTail && down + step >= downEnd) step = light;
                    down += step;
                    origin = sharedUp + upEnd;
                } else if (tail < groups * d) {
                    first = false;
                    shared = true;
                    base = tail;
                    tail += step;
                    origin = sharedUp + upEnd + (shortTail ? 0 : downEnd);
                    count = groups * d;
                } else {
                    done = true;
                    return false;
                }
            }
            const uint32_t lane = (f.core - origin) & 15U;
            const uint32_t i = lane + base;
            if (lane >= step || i >= count) continue;
            const uint32_t width = first ? u : d;
            const uint32_t m = i / width;
            const uint32_t n = (f.core >> 4) * width + i % width;
            if (shared) {
                const uint32_t left = f.a.bs - m * 256U;
                out = {m, n, 0, left < 256U ? left : 256U, true, first, !m, m + 1U == groups};
            } else {
                const Panel panel = asc_load_dev(f.panels() + m);
                out = {m, n, panelExpert(panel), panelRows(panel), false, first,
                       panelFirst(panel) == 0, (panel & LastPanel) != 0};
            }
            return true;
        }
    }

    __aicore__ inline bool next(const Flow& f, Tile& out)
    {
        while (!done) {
            if (tryNext(f, out)) return true;
        }
        return false;
    }
};

enum Event : uint32_t { Metadata, Pull, Push, Finalize, Reduce, SharedG1, SharedG2, G1, G2, WaitG1, WaitG2,
                        Expand, Activate, Lifetime, EventCount };

// The public timer uses an AIC, AIV0, AIV1 triplet per matrix core.
// Keep one interval list per event. The normal launch eliminates all writes.
template<bool Trace>
struct Clock {
    __gm__ int64_t* data;
    uint32_t lane;
    uint32_t slots[EventCount]{};
    int64_t begin[EventCount]{};
    uint32_t panel[EventCount]{};

    __aicore__ inline void start(uint32_t event, uint32_t block = 0, uint32_t column = 0)
    {
        if constexpr (Trace) {
            panel[event] = block;
            begin[event] = asc_get_system_cycle();
        }
    }
    __aicore__ inline void stop(uint32_t event)
    {
        if constexpr (Trace) {
            using namespace AscendTimer;
            const auto end = static_cast<int64_t>(asc_get_system_cycle());
            constexpr uint32_t types[] = {0, AIV_DISPATCH_ISSUE, AIV_COMBINE_ISSUE, AIV_COMBINE_WAIT, 0,
                AIC_SHARED_GMM1, AIC_SHARED_GMM2, AIC_GMM1_ISSUE, AIC_GMM2_ISSUE, AIC_GMM1_WAIT,
                AIC_GMM2_WAIT, AIV_GMM1_PROLOGUE, AIV_SWIGLU_ISSUE, 0};
            uint32_t slot = KERNEL_TIMING;
            if (event == Metadata) slot = AIV_ROUTE_MASK;
            else if (event == Reduce) slot = AIV_UNPERMUTE;
            else if (event != Lifetime) {
                if (slots[event] == MAX_DYNAMIC_ITER) return;
                const uint32_t type = types[event];
                slot = FIXED_TIMING_COUNT + type * MAX_DYNAMIC_ITER + slots[event]++;
                asc_store_dev(data + N_TIMING_COUNTER + lane * DYNAMIC_ITER_PER_CORE_ALIGN + type,
                              static_cast<int64_t>(slots[event]));
            }
            auto* p = data + lane * N_TIMING_COUNTER_PER_CORE_ALIGN + 2 * slot;
            asc_store_dev(p, begin[event]);
            asc_store_dev(p + 1, end);
            asc_store_dev(data + WAVE_ID_OFFSET + lane * WAVE_ID_PER_CORE_ALIGN + slot,
                          static_cast<int64_t>(panel[event]));
        }
    }
};
}  // namespace MegaMoePanel
