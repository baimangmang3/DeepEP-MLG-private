// Host validation of the actual tiling, workspace and slice geometry.
// Compile with C++17 and the same CANN headers as the host extension.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "../../csrc/kernels/mega_moe/quantized/common/mega_moe_workspace.hpp"
#include "../../csrc/kernels/mega_moe/quantized/common/mega_moe_schedule_policy.hpp"
#include "../../csrc/kernels/mega_moe/quantized/common/mega_moe_wave_schedule.hpp"
using namespace MegaMoeOptimizedImpl;

static void check(const MegaMoeOptimizedTilingData& t, const std::vector<uint32_t>& counts)
{
    const WorkspaceInfo ws(nullptr, &t);
    const uint32_t span = t.mGroupsPerWave * 256;
    assert(ws.waveSlots >= 3);
    assert(uintptr_t(ws.dispatchRevScalePtr) == uint64_t(ws.waveSlots) * span * t.h);
    uint64_t rows = 0, groups = 0;
    for (const auto c : counts) {
        rows += c;
        groups += (c + 255U) / 256U;
    }
    assert(rows <= t.maxOutputSize);
    const uint64_t waves = (groups + t.mGroupsPerWave - 1) / t.mGroupsPerWave;
    const uint64_t releases = waves > ws.waveSlots ? waves - ws.waveSlots : 0;
    assert(uintptr_t(ws.waveReleased) + waves * 4 * INT_CACHELINE <=
           uintptr_t(ws.flagActivationToGmm2Ptr) + ws.flagResetElementCount * 4);
    ExpertTokenPosition p{};
    uint64_t w = 0;
    while (p.expertIdx < counts.size()) {
        // A final empty pass can follow a full wave. It must not wait on
        // an unpublished release from the final generation.
        const bool wait = w >= ws.waveSlots && w - ws.waveSlots < releases;
        assert(wait == (w < waves && w >= ws.waveSlots));
        ExpertWaveRange range{p, p, uint32_t(counts.size())};
        uint32_t used = 0;
        uint64_t first = p.globalTokenIndex;
        while (HasWaveCapacity(p, counts.size(), used, t.mGroupsPerWave)) {
            const auto slice = TakeNextExpertSliceInWave<256>(counts[p.expertIdx], t.mGroupsPerWave, used, p);
            const auto start = (w % ws.waveSlots) * span + slice.globalRowStart - first;
            assert(start + slice.rowCount <= (w % ws.waveSlots + 1) * span);
        }
        range.end = p;
        uint64_t prefix = first - range.begin.tokenIndexInExpert, consumed = 0;
        for (auto e = range.begin.expertIdx; e < p.expertIdx + (p.tokenIndexInExpert != 0); ++e) {
            auto slice = GetExpertSliceInWave(range, e, counts[e], prefix);
            assert(slice.globalRowStart == first + consumed);
            consumed += slice.rowCount;
            prefix += counts[e];
        }
        assert(consumed == p.globalTokenIndex - first);
        assert(used != 0 || (w == waves && !wait));
        w += used != 0;
    }
    assert(p.globalTokenIndex == rows && w == waves);
}
int main()
{
    uint32_t seed = 1234567;
    for (unsigned ep : {32U, 64U}) {
        MegaMoeOptimizedTilingData t{};
        t.epWorldSize = ep;
        t.moeExpertPerRank = 576 / ep;
        t.topK = 8;
        t.sharedExpertNum = 1;
        t.aicNum = 32;
        t.h = 7168;
        t.hiddenDim = 6144;
        t.topkWeightsPrefetch = 1;
        t.numMaxTokensPerRank = 2048;
        t.maxOutputSize = t.numMaxTokensPerRank * ep * t.topK;
        t.groupedMatmulMode = GROUPED_MATMUL_MODE_A8W4;
        for (unsigned bs : {1U, 96U, 1024U, 1025U, 2048U}) {
            t.bs = bs;
            t.mGroupsPerWave = CalcWaveMGroupsPerWave(true,bs,t.hiddenDim,t.h,32);
            const WorkspaceInfo ws(nullptr, &t);
            printf("EP%u BS%u groups=%u slots=%u payloadRows=%u bytes=%lld\n",
                   ep,bs,t.mGroupsPerWave,ws.waveSlots,ws.waveSlots*t.mGroupsPerWave*256,
                   static_cast<long long>(ws.workspaceSize));
            std::vector<uint32_t> counts(t.moeExpertPerRank);
            check(t,counts);
            for (uint32_t j=0; j<t.topK; ++j) counts[j] = ep * bs;
            check(t,counts);
            if (bs == 2048) {
                --counts[7];
                ++counts[8];
                check(t,counts);
            }
            for (uint32_t i=0;i<2000;++i) {
                uint32_t left = ep * bs * t.topK;
                for (auto& c : counts) {
                    seed = 1664525U * seed + 1013904223U;
                    c = seed % (ep * bs + 1);
                    if (seed % 5 == 0) c = 0;
                    if (c > left) c = left;
                    left -= c;
                }
                check(t,counts);
            }
        }
        t.panelPipeline = 1; assert(PayloadWaveSlots(t) == 0);
        t.panelPipeline = 0; t.sharedExpertNum = 0; assert(PayloadWaveSlots(t) == 0);
        t.sharedExpertNum = 1; t.topkWeightsPrefetch = 0; assert(PayloadWaveSlots(t) == 0);
    }
}
