// Byte offsets relative to the registered start of one W4 view.
#pragma once
#include <cstdint>

namespace MegaMoePanel {
#if defined(__CCE_AICORE__) || defined(__NPU_DEVICE__)
#define MEGAMOE_WINDOW_FN __host__ __aicore__ static constexpr
#else
#define MEGAMOE_WINDOW_FN static constexpr
#endif

struct Window {
    static constexpr uint32_t Rows = 1024;
    // Fixed storage bounds. The number of ranks and the expert pitch come
    // from the plan; output assignment still uses both AIVs on 32 cores.
    static constexpr uint32_t Peers = 64;
    static constexpr uint32_t MatrixCores = 32;
    static constexpr uint32_t VectorCores = 2 * MatrixCores;
    static constexpr uint32_t MaxExperts = 1024;
    static constexpr uint32_t MaxLocal = 128;
    static constexpr uint32_t MaxWidth = 8192;
    static constexpr uint32_t MaxRoutes = 16;
    static constexpr uint32_t RoutePitch = Rows * sizeof(uint64_t);
    static constexpr uint32_t Directory = 128 * 1024;
    static constexpr uint32_t CountPage = MaxExperts * sizeof(uint32_t);
    static constexpr uint32_t Records = Directory + 2 * CountPage;
    static constexpr uint32_t RecordPage = RoutePitch * MaxExperts;
    static constexpr uint32_t Input = 24 << 20;
    // One 64-bit ticket per (source, expert) for a short launch. Keep both
    // generations in the gap after the panel counters, outside the row lists.
    static constexpr uint32_t HeadPage = MaxExperts * sizeof(uint64_t);
    static constexpr uint32_t Heads = Input - 2 * HeadPage;
    static constexpr uint32_t Ready = 34 << 20;
    static constexpr uint32_t Statistics = 35 << 20;
    static constexpr uint32_t Results = 38 << 20;

    MEGAMOE_WINDOW_FN bool singleOwner(uint32_t bs) { return bs <= VectorCores; }

    // A head ticket stores the source's count in seven bits. Token
    // ownership in reduce() is independent of the dispatch record format.
    static constexpr uint32_t MaxHeadRows = 127U;
    MEGAMOE_WINDOW_FN bool useHeads(uint32_t bs, bool softA8)
    {
        return singleOwner(bs) || (softA8 && bs <= MaxHeadRows);
    }

    MEGAMOE_WINDOW_FN bool validGroup(int64_t world, int64_t local)
    {
        return world >= 2 && world <= Peers && (world <= 8 || world % 8 == 0) &&
               local >= 1 && local <= MaxLocal && world * local <= MaxExperts;
    }
    MEGAMOE_WINDOW_FN bool fits(int64_t h, int64_t k, int64_t shared = 0)
    {
        return h >= 1024 && h <= MaxWidth && h % 512 == 0 && k >= 1 && k <= MaxRoutes &&
               (shared == 0 || shared == 1) && (k + shared) * h * 2 <= (208 << 10);
    }
    MEGAMOE_WINDOW_FN uint32_t bankBytes(uint32_t h, uint32_t k) { return Rows * h * k * 2U; }
    MEGAMOE_WINDOW_FN uint32_t bytes(uint32_t h, uint32_t k) { return Results + 2U * bankBytes(h, k); }

    static_assert(Records + 2 * RecordPage <= Input);
    static_assert(Input + Rows * (MaxWidth + MaxWidth / 32) <= Ready);
    static_assert(Ready + 2 * Rows * 32 <= Statistics);
};
#undef MEGAMOE_WINDOW_FN
}  // namespace MegaMoePanel
