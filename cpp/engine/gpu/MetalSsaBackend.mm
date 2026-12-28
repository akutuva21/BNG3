// Apple Metal backend for the batched direct-SSA kernel.
//
// One compute thread runs one trajectory. The MSL kernel below is the
// reference implementation of the algorithm: the CUDA backend ports it
// statement for statement, including the PCG32 seeding and draw order.
//
// The two accelerators do NOT produce identical trajectories for a given seed,
// and that is a property of floating point rather than of either port. Both
// toolchains contract fused multiply-adds independently, and reaction
// selection accumulates `cum += propensity(r)` in reaction order, so a single
// differing contraction changes which reaction fires and the trajectories
// diverge from that point on. `logf` may also lower to a different library
// than the shading-language `log`.
//
// What IS shared is the seeded state and the draw ORDER. Cross-backend
// agreement is therefore a statistical question, validated against a
// closed-form reference -- never a bit-identity comparison.

#include "engine/gpu/GpuSsaBackend.hpp"

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>

namespace bng::engine {

static const char* kMetalSsaShaderSource = R"(#include <metal_stdlib>
using namespace metal;

struct PCG32 {
    ulong state;
    ulong inc;
    inline void init(ulong initstate, ulong initseq) {
        state = 0ULL;
        inc = (initseq << 1ULL) | 1ULL;
        step();
        state += initstate;
        step();
    }
    inline void step() {
        state = state * 6364136223846793005ULL + inc;
    }
    inline uint next_u32() {
        ulong oldstate = state;
        step();
        ulong xorshifted = ((oldstate >> 18u) ^ oldstate) >> 27u;
        uint rot = (uint)(oldstate >> 59u);
        return ((uint)xorshifted >> rot) | ((uint)xorshifted << ((-rot) & 31u));
    }
    inline float next_float01() {
        uint v = next_u32();
        return ((float)(v >> 8) + 1.0f) / 16777218.0f;
    }
};

struct SimParams {
    uint numSpecies;
    uint numReactions;
    uint numObservables;
    uint numOutputPoints;
    uint batchSize;
    uint maxSimSteps;
    float tStart;
    float tEnd;
    ulong baseSeed;
    uint hasFunctional;
    uint maxSimStepsSpecified;
};

struct BlockMeta {
    float sum;
    float minPos;
};

constant uint kL1Shift = 3u;
constant uint kL1Size = 8u;
constant uint kL2Shift = 3u;
constant uint kL2Size = 8u;
constant float kFltMax = 3.402823466e+38f;
constant uint kDefaultGpuMaxSimSteps = 50000000u;

struct BatchVmInstr {
    uchar op;
    uchar pad0;
    ushort pad1;
    uint index;
    float value;
};

struct FastRxn {
    float rateConstant;
    float off0;
    float off1;
    uint r0;
    uint r1;
    uint d0sOrOff; // if nDelta <= 2: d0 species; if nDelta == 255: offset into netDeltas
    uint d1sOrCnt; // if nDelta == 2: d1 species; if nDelta == 255: count in netDeltas
    char d0v;
    char d1v;
    uchar flags;
    uchar nDelta;
};

struct NetDelta {
    uint species;
    int delta;
};

struct RxnObsDelta {
    uint obsIdx;
    int delta;
};

struct FastFuncSpec {
    float c0;
    float c1;
    float c2;
    float argOff;
    uint argIdx;
    uchar kind;    // 0=VM, 1=c0/(c1+x), 2=c0*x/(c1+x), 3=c0+c1*x^2/(c2+x^2)
    uchar argKind; // 0=obs, 1=species
    ushort pad;
};

inline float eval_ma_prop_local(
    uint r,
    constant FastRxn* rxns,
    constant uint* reactantOffsets,
    constant uint* reactantSpecies,
    constant float* reactantStoichOffsets,
    thread const int* ly)
{
    const FastRxn rx = rxns[r];
    const uchar mode = rx.flags >> 2u;
    if (mode == 2u) return rx.rateConstant * (float)ly[rx.r0];
    if (mode == 3u) return rx.rateConstant * (float)ly[rx.r0] * (float)ly[rx.r1];
    if (mode == 4u) {
        int p0 = ly[rx.r0];
        return (p0 > 1) ? (rx.rateConstant * (float)p0 * (float)(p0 - 1)) : 0.0f;
    }
    if (mode == 1u) return rx.rateConstant;
    float prop = rx.rateConstant;
    if ((rx.flags & 1u) != 0u) {
        uint rStart = reactantOffsets[r];
        uint rEnd = reactantOffsets[r + 1];
        for (uint i = rStart; i < rEnd; ++i) {
            if ((float)ly[reactantSpecies[i]] <= reactantStoichOffsets[i]) return 0.0f;
        }
        return prop;
    }
    uint rStart = reactantOffsets[r];
    uint rEnd = reactantOffsets[r + 1];
    for (uint i = rStart; i < rEnd; ++i) {
        int pop = ly[reactantSpecies[i]];
        prop *= max(0.0f, (float)pop - reactantStoichOffsets[i]);
    }
    return prop;
}

inline float eval_ma_prop_dev(
    uint r,
    constant FastRxn* rxns,
    constant uint* reactantOffsets,
    constant uint* reactantSpecies,
    constant float* reactantStoichOffsets,
    device const int* y)
{
    const FastRxn rx = rxns[r];
    const uchar mode = rx.flags >> 2u;
    if (mode == 2u) return rx.rateConstant * (float)y[rx.r0];
    if (mode == 3u) return rx.rateConstant * (float)y[rx.r0] * (float)y[rx.r1];
    if (mode == 4u) {
        int p0 = y[rx.r0];
        return (p0 > 1) ? (rx.rateConstant * (float)p0 * (float)(p0 - 1)) : 0.0f;
    }
    if (mode == 1u) return rx.rateConstant;
    float prop = rx.rateConstant;
    if ((rx.flags & 1u) != 0u) {
        uint rStart = reactantOffsets[r];
        uint rEnd = reactantOffsets[r + 1];
        for (uint i = rStart; i < rEnd; ++i) {
            if ((float)y[reactantSpecies[i]] <= reactantStoichOffsets[i]) return 0.0f;
        }
        return prop;
    }
    uint rStart = reactantOffsets[r];
    uint rEnd = reactantOffsets[r + 1];
    for (uint i = rStart; i < rEnd; ++i) {
        int pop = y[reactantSpecies[i]];
        prop *= max(0.0f, (float)pop - reactantStoichOffsets[i]);
    }
    return prop;
}

inline void recompute_l1_buf(uint b1, uint numReactions, device const float* props, device BlockMeta* l1Blocks) {
    const uint start = b1 << kL1Shift;
    if (start + 8u <= numReactions) {
        const float p0 = props[start];
        const float p1 = props[start + 1u];
        const float p2 = props[start + 2u];
        const float p3 = props[start + 3u];
        const float p4 = props[start + 4u];
        const float p5 = props[start + 5u];
        const float p6 = props[start + 6u];
        const float p7 = props[start + 7u];
        const float sum = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
        const float m01 = min((p0 > 0.0f) ? p0 : kFltMax, (p1 > 0.0f) ? p1 : kFltMax);
        const float m23 = min((p2 > 0.0f) ? p2 : kFltMax, (p3 > 0.0f) ? p3 : kFltMax);
        const float m45 = min((p4 > 0.0f) ? p4 : kFltMax, (p5 > 0.0f) ? p5 : kFltMax);
        const float m67 = min((p6 > 0.0f) ? p6 : kFltMax, (p7 > 0.0f) ? p7 : kFltMax);
        l1Blocks[b1] = BlockMeta{sum, min(min(m01, m23), min(m45, m67))};
    } else {
        float sum = 0.0f;
        float minP = kFltMax;
        for (uint r = start; r < numReactions; ++r) {
            float p = props[r];
            sum += p;
            if (p > 0.0f && p < minP) minP = p;
        }
        l1Blocks[b1] = BlockMeta{sum, minP};
    }
}

inline void recompute_l2_buf(uint b2, uint numL1, device const BlockMeta* l1Blocks, device BlockMeta* l2Blocks) {
    const uint start = b2 << kL2Shift;
    const uint end = min(start + kL2Size, numL1);
    float sum = 0.0f;
    float minP = kFltMax;
    for (uint b1 = start; b1 < end; ++b1) {
        const BlockMeta bm = l1Blocks[b1];
        sum += bm.sum;
        minP = min(minP, bm.minPos);
    }
    l2Blocks[b2] = BlockMeta{sum, minP};
}

inline uint select_from_2level(
    float target,
    uint numReactions,
    uint numL1,
    uint numL2,
    device const float* props,
    device const BlockMeta* l1Blocks,
    device const BlockMeta* l2Blocks)
{
    float cum = 0.0f;
    uint selL2 = 0u;
    if (numL2 > 1u) {
        selL2 = numL2;
        uint lastPosL2 = numL2;
        for (uint b2 = 0; b2 < numL2; ++b2) {
            float bs = l2Blocks[b2].sum;
            if (bs > 0.0f) {
                lastPosL2 = b2;
                float nxt = cum + bs;
                if (nxt >= target) { selL2 = b2; break; }
                cum = nxt;
            }
        }
        if (selL2 == numL2) selL2 = lastPosL2;
    }
    if (selL2 >= numL2) return numReactions;
    const uint b1Start = selL2 << kL2Shift;
    const uint b1End = min(b1Start + kL2Size, numL1);
    uint selL1 = numL1;
    uint lastPosL1 = numL1;
    for (uint b1 = b1Start; b1 < b1End; ++b1) {
        float bs = l1Blocks[b1].sum;
        if (bs > 0.0f) {
            lastPosL1 = b1;
            float nxt = cum + bs;
            if (nxt >= target) { selL1 = b1; break; }
            cum = nxt;
        }
    }
    if (selL1 == numL1) selL1 = lastPosL1;
    if (selL1 >= numL1) return numReactions;
    const uint rStart = selL1 << kL1Shift;
    const uint rEnd = min(rStart + kL1Size, numReactions);
    uint lastPos = numReactions;
    for (uint r = rStart; r < rEnd; ++r) {
        float p = props[r];
        if (p > 0.0f) {
            lastPos = r;
            cum += p;
            if (cum >= target) return r;
        }
    }
    return lastPos;
}

inline void aggregate_l2(
    uint numL2,
    device const BlockMeta* l2Blocks,
    thread float& totalPropensity,
    thread float& minPosProp)
{
    if (numL2 == 0u) {
        totalPropensity = 0.0f;
        minPosProp = kFltMax;
        return;
    }
    if (numL2 == 1u) {
        const BlockMeta bm = l2Blocks[0];
        totalPropensity = bm.sum;
        minPosProp = bm.minPos;
        return;
    }
    float tot_hi = 0.0f;
    float tot_lo = 0.0f;
    float mPos = kFltMax;
    for (uint b2 = 0; b2 < numL2; ++b2) {
        const BlockMeta bm = l2Blocks[b2];
        if (bm.sum > 0.0f) {
            mPos = min(mPos, bm.minPos);
            float s1 = tot_hi + bm.sum;
            float v1 = s1 - tot_hi;
            float e1 = (tot_hi - (s1 - v1)) + (bm.sum - v1) + tot_lo;
            tot_hi = s1 + e1;
            tot_lo = e1 - (tot_hi - s1);
        }
    }
    totalPropensity = tot_hi + tot_lo;
    minPosProp = mPos;
}

inline float eval_fast_func_val(const FastFuncSpec ff, float x, thread bool& ok) {
    float res = 0.0f;
    if (ff.kind == 1u) {
        float den = ff.c1 + x;
        if (den == 0.0f) { ok = false; return 0.0f; }
        res = ff.c0 / den;
    } else if (ff.kind == 2u) {
        float den = ff.c1 + x;
        if (den == 0.0f) { ok = false; return 0.0f; }
        res = (ff.c0 * x) / den;
    } else if (ff.kind == 3u) {
        float x2 = x * x;
        float den = ff.c2 + x2;
        if (den == 0.0f) { ok = false; return 0.0f; }
        res = ff.c0 + (ff.c1 * x2) / den;
    } else if (ff.kind == 4u) {
        // Sat(kcat, Km): if(Km + x != 0, kcat * (x / (Km + x)), 0)
        float den = ff.c1 + x;
        if (den == 0.0f) return 0.0f;
        res = ff.c0 * (x / den);
    } else if (ff.kind == 5u) {
        // Hill(Vmax, Kh, n=2) with Kh > 0: x <= 0 ? 0 : Vmax * x^2 / (Kh^2 + x^2)
        if (x <= 0.0f) return 0.0f;
        float x2 = x * x;
        res = (ff.c0 * x2) / (ff.c1 + x2);
    } else if (ff.kind == 6u) {
        // General Hill(Vmax, Kh, n) with Kh > 0, n != 0: c0=Vmax, c1=n, c2=log(Kh)
        if (x <= 0.0f) return 0.0f;
        float z = ff.c1 * (log(x) - ff.c2);
        if (z >= 0.0f) {
            res = ff.c0 / (1.0f + exp(-z));
        } else {
            float ez = exp(z);
            res = (ff.c0 * ez) / (1.0f + ez);
        }
    }
    if (!isfinite(res)) { ok = false; return 0.0f; }
    return max(0.0f, res);
}

inline bool apply_delta_local(uint s, int d, thread int* ly) {
    int cur = ly[s];
    if (d > 0) {
        if (cur > 2147483647 - d) return false;
        ly[s] = cur + d;
    } else {
        int nxt = cur + d;
        ly[s] = (nxt > 0) ? nxt : 0;
    }
    return true;
}

inline bool fire_rxn_local(const FastRxn selRx, constant NetDelta* netDeltas, thread int* ly) {
    if (selRx.nDelta <= 2u) {
        for (uint k = 0u; k < (uint)selRx.nDelta; ++k) {
            const uint sp = (k == 0u) ? selRx.d0sOrOff : selRx.d1sOrCnt;
            const int dv = (k == 0u) ? (int)selRx.d0v : (int)selRx.d1v;
            if (!apply_delta_local(sp, dv, ly)) return false;
        }
        return true;
    }
    const uint dStart = selRx.d0sOrOff;
    const uint dEnd = dStart + selRx.d1sOrCnt;
    for (uint i = dStart; i < dEnd; ++i) {
        const NetDelta nd = netDeltas[i];
        if (!apply_delta_local(nd.species, nd.delta, ly)) return false;
    }
    return true;
}

inline bool apply_delta_dev(uint s, int d, device int* y) {
    int cur = y[s];
    if (d > 0) {
        if (cur > 2147483647 - d) return false;
        y[s] = cur + d;
    } else {
        int nxt = cur + d;
        y[s] = (nxt > 0) ? nxt : 0;
    }
    return true;
}

inline bool fire_rxn_dev(const FastRxn selRx, constant NetDelta* netDeltas, device int* y) {
    if (selRx.nDelta == 2u) {
        if (!apply_delta_dev(selRx.d0sOrOff, (int)selRx.d0v, y)) return false;
        return apply_delta_dev(selRx.d1sOrCnt, (int)selRx.d1v, y);
    }
    if (selRx.nDelta == 1u) {
        return apply_delta_dev(selRx.d0sOrOff, (int)selRx.d0v, y);
    }
    if (selRx.nDelta == 0u) return true;
    const uint dStart = selRx.d0sOrOff;
    const uint dEnd = dStart + selRx.d1sOrCnt;
    for (uint i = dStart; i < dEnd; ++i) {
        const NetDelta nd = netDeltas[i];
        if (!apply_delta_dev(nd.species, nd.delta, y)) return false;
    }
    return true;
}

inline void record_step_local(
    uint timeIdx, uint nS, ulong stride, uint trajId,
    thread const int* ly, device int* trajectorySpecies)
{
    const ulong stepBase = (ulong)timeIdx * (ulong)nS;
    for (uint s = 0; s < nS; ++s) {
        trajectorySpecies[(stepBase + (ulong)s) * stride + (ulong)trajId] = ly[s];
    }
}

inline void record_step_dev(
    uint timeIdx, uint nS, ulong stride, uint trajId,
    device const int* y, device int* trajectorySpecies)
{
    const ulong stepBase = (ulong)timeIdx * (ulong)nS;
    for (uint s = 0; s < nS; ++s) {
        trajectorySpecies[(stepBase + (ulong)s) * stride + (ulong)trajId] = y[s];
    }
}

// ============================================================================
// Kernel 1: Small register-resident mass-action (S <= 16, M <= 16, !functional)
// ============================================================================
kernel void metal_ssa_small_ma(
    constant SimParams& params [[buffer(0)]],
    constant FastRxn* rxns [[buffer(1)]],
    constant NetDelta* netDeltas [[buffer(2)]],
    constant uint* depOffsets [[buffer(3)]],
    constant uint* depRxns [[buffer(4)]],
    constant uint* reactantOffsets [[buffer(5)]],
    constant uint* reactantSpecies [[buffer(6)]],
    constant float* reactantStoichOffsets [[buffer(7)]],
    constant float* outputTimes [[buffer(8)]],
    constant int* initialSpecies [[buffer(9)]],
    device int* trajectoryStates [[buffer(10)]],
    device uint* trajectoryEventCounts [[buffer(11)]],
    device int* trajectorySpecies [[buffer(12)]],
    device uint* errorFlags [[buffer(13)]],
    uint trajId [[thread_position_in_grid]])
{
    if (trajId >= params.batchSize) return;
    const uint nS = params.numSpecies;
    const uint nR = params.numReactions;
    const uint nOut = params.numOutputPoints;
    const ulong stride = (ulong)params.batchSize;

    int ly[8];
    float lp[8];
    for (uint s = 0; s < nS; ++s) ly[s] = initialSpecies[s];

    PCG32 rng;
    rng.init(123456789ULL + params.baseSeed, (ulong)trajId);

    const float duration = params.tEnd;
    const float stepDt = (nOut > 1u) ? (duration / (float)(nOut - 1u)) : duration;
    const float timeTol = min(16.0f * 1.1920929e-7f * duration, 1e-3f * stepDt);

    float t_hi = 0.0f;
    float t_lo = 0.0f;
    uint nextOutputTime = 0u;
    float nextOutT = (nOut > 0u) ? outputTimes[0] : kFltMax;
    uint ssaStepCount = 0u;
    uint stagnantTimeSteps = 0u;
    uint stagnantProgressWindows = 0u;
    float lastProgressT = 0.0f;
    const bool hasExplicitStepCap =
        (params.maxSimStepsSpecified != 0u || params.maxSimSteps > 0u);



    while (nextOutputTime < nOut && nextOutT <= timeTol) {
        record_step_local(nextOutputTime++, nS, stride, trajId, ly, trajectorySpecies);
        nextOutT = (nextOutputTime < nOut) ? outputTimes[nextOutputTime] : kFltMax;
    }

    if (!(hasExplicitStepCap && params.maxSimSteps == 0u) && duration > 0.0f) {
        for (uint r = 0; r < nR; ++r) {
            lp[r] = eval_ma_prop_local(r, rxns, reactantOffsets, reactantSpecies, reactantStoichOffsets, ly);
        }
        while ((t_hi + t_lo) < duration) {
            if (hasExplicitStepCap && ssaStepCount >= params.maxSimSteps) break;
            if (!hasExplicitStepCap && ssaStepCount >= kDefaultGpuMaxSimSteps) {
                errorFlags[trajId] = 5u;
                trajectoryEventCounts[trajId] = ssaStepCount;
                return;
            }

            float totalPropensity = 0.0f;
            float minPosProp = kFltMax;
            for (uint r = 0; r < nR; ++r) {
                float p = lp[r];
                totalPropensity += p;
                if (p > 0.0f && p < minPosProp) minPosProp = p;
            }
            if (!isfinite(totalPropensity) ||
                (minPosProp < kFltMax && totalPropensity > minPosProp * 1e5f)) {
                errorFlags[trajId] = 2u;
                trajectoryEventCounts[trajId] = ssaStepCount;
                return;
            }
            if (totalPropensity <= 0.0f) break;

            float r1 = rng.next_float01();
            float tau = -log(r1) / totalPropensity;
            if (!isfinite(tau) || tau < 0.0f) {
                errorFlags[trajId] = 2u;
                trajectoryEventCounts[trajId] = ssaStepCount;
                return;
            }

            float next_s = t_hi + tau;
            float next_v = next_s - t_hi;
            float next_e = (t_hi - (next_s - next_v)) + (tau - next_v) + t_lo;
            float next_hi = next_s + next_e;
            float next_lo = next_e - (next_hi - next_s);
            float eventTime = next_hi + next_lo;
            if (eventTime > duration) break;

            if (next_hi == t_hi && next_lo == t_lo) {
                if (++stagnantTimeSteps >= 1024u) {
                    errorFlags[trajId] = 5u;
                    trajectoryEventCounts[trajId] = ssaStepCount;
                    return;
                }
            } else {
                stagnantTimeSteps = 0u;
            }
            if (!hasExplicitStepCap && ssaStepCount > 0u && (ssaStepCount & 0xFFFFu) == 0u) {
                float progress = eventTime - lastProgressT;
                lastProgressT = eventTime;
                if (progress <= 0.0f || (duration > 0.0f && progress < duration * 1e-10f)) {
                    if (++stagnantProgressWindows >= 8u) {
                        errorFlags[trajId] = 5u;
                        trajectoryEventCounts[trajId] = ssaStepCount;
                        return;
                    }
                } else {
                    stagnantProgressWindows = 0u;
                }
            }

            if (nextOutT < eventTime - timeTol) {
                do {
                    record_step_local(nextOutputTime++, nS, stride, trajId, ly, trajectorySpecies);
                    nextOutT = (nextOutputTime < nOut) ? outputTimes[nextOutputTime] : kFltMax;
                } while (nextOutT < eventTime - timeTol);
            }
            t_hi = next_hi; t_lo = next_lo;

            float target = rng.next_float01() * totalPropensity;
            float cum = 0.0f;
            uint selected = nR;
            uint lastPos = nR;
            for (uint r = 0; r < nR; ++r) {
                float p = lp[r];
                if (p > 0.0f) {
                    lastPos = r;
                    cum += p;
                    if (cum >= target) { selected = r; break; }
                }
            }
            if (selected == nR) selected = lastPos;
            if (selected >= nR) break;

            if (!fire_rxn_local(rxns[selected], netDeltas, ly)) {
                errorFlags[trajId] = 3u;
                trajectoryEventCounts[trajId] = ssaStepCount;
                return;
            }
            ++ssaStepCount;

            if (nextOutT <= eventTime + timeTol) {
                do {
                    record_step_local(nextOutputTime++, nS, stride, trajId, ly, trajectorySpecies);
                    nextOutT = (nextOutputTime < nOut) ? outputTimes[nextOutputTime] : kFltMax;
                } while (nextOutT <= eventTime + timeTol);
            }

            const uint depStart = depOffsets[selected];
            const uint depEnd = depOffsets[selected + 1];
            for (uint i = depStart; i < depEnd; ++i) {
                const uint q = depRxns[i];
                lp[q] = eval_ma_prop_local(q, rxns, reactantOffsets, reactantSpecies, reactantStoichOffsets, ly);
            }
        }
    }

    while (nextOutputTime < nOut) {
        record_step_local(nextOutputTime++, nS, stride, trajId, ly, trajectorySpecies);
    }
    device int* yOut = trajectoryStates + ((ulong)trajId * (ulong)nS);
    for (uint s = 0; s < nS; ++s) yOut[s] = ly[s];
    trajectoryEventCounts[trajId] = ssaStepCount;
}

// ============================================================================
// Kernel 2: Medium register-state mass-action (S <= 64, M > 16, !functional)
// ============================================================================
kernel void metal_ssa_med_ma(
    constant SimParams& params [[buffer(0)]],
    constant FastRxn* rxns [[buffer(1)]],
    constant NetDelta* netDeltas [[buffer(2)]],
    constant uint* depOffsets [[buffer(3)]],
    constant uint* depRxns [[buffer(4)]],
    constant uint* reactantOffsets [[buffer(5)]],
    constant uint* reactantSpecies [[buffer(6)]],
    constant float* reactantStoichOffsets [[buffer(7)]],
    constant float* outputTimes [[buffer(8)]],
    constant int* initialSpecies [[buffer(9)]],
    device int* trajectoryStates [[buffer(10)]],
    device float* trajectoryProps [[buffer(11)]],
    device BlockMeta* trajectoryL1 [[buffer(12)]],
    device BlockMeta* trajectoryL2 [[buffer(13)]],
    device uint* trajectoryEventCounts [[buffer(14)]],
    device int* trajectorySpecies [[buffer(15)]],
    device uint* errorFlags [[buffer(16)]],
    uint trajId [[thread_position_in_grid]])
{
    if (trajId >= params.batchSize) return;
    const uint nS = params.numSpecies;
    const uint nR = params.numReactions;
    const uint nOut = params.numOutputPoints;
    const uint numL1 = (nR + kL1Size - 1u) >> kL1Shift;
    const uint numL2 = (numL1 + kL2Size - 1u) >> kL2Shift;
    const ulong stride = (ulong)params.batchSize;

    device float* props = trajectoryProps + ((ulong)trajId * (ulong)nR);
    device BlockMeta* l1Blocks = trajectoryL1 + ((ulong)trajId * (ulong)numL1);
    device BlockMeta* l2Blocks = trajectoryL2 + ((ulong)trajId * (ulong)numL2);

    int ly[64];
    for (uint s = 0; s < nS; ++s) ly[s] = initialSpecies[s];

    PCG32 rng;
    rng.init(123456789ULL + params.baseSeed, (ulong)trajId);

    const float duration = params.tEnd;
    const float stepDt = (nOut > 1u) ? (duration / (float)(nOut - 1u)) : duration;
    const float timeTol = min(16.0f * 1.1920929e-7f * duration, 1e-3f * stepDt);

    float t_hi = 0.0f;
    float t_lo = 0.0f;
    uint nextOutputTime = 0u;
    float nextOutT = (nOut > 0u) ? outputTimes[0] : kFltMax;
    uint ssaStepCount = 0u;
    uint stagnantTimeSteps = 0u;
    uint stagnantProgressWindows = 0u;
    float lastProgressT = 0.0f;
    const bool hasExplicitStepCap =
        (params.maxSimStepsSpecified != 0u || params.maxSimSteps > 0u);



    while (nextOutputTime < nOut && nextOutT <= timeTol) {
        record_step_local(nextOutputTime++, nS, stride, trajId, ly, trajectorySpecies);
        nextOutT = (nextOutputTime < nOut) ? outputTimes[nextOutputTime] : kFltMax;
    }

    if (!(hasExplicitStepCap && params.maxSimSteps == 0u) && duration > 0.0f) {
        for (uint b1 = 0; b1 < numL1; ++b1) {
            const uint rStart = b1 << kL1Shift;
            const uint rEnd = min(rStart + kL1Size, nR);
            float bSum = 0.0f;
            float bMin = kFltMax;
            for (uint r = rStart; r < rEnd; ++r) {
                float p = eval_ma_prop_local(r, rxns, reactantOffsets, reactantSpecies, reactantStoichOffsets, ly);
                props[r] = p;
                if (p > 0.0f) { bSum += p; bMin = min(bMin, p); }
            }
            l1Blocks[b1] = BlockMeta{bSum, bMin};
        }
        for (uint b2 = 0; b2 < numL2; ++b2) recompute_l2_buf(b2, numL1, l1Blocks, l2Blocks);

        while ((t_hi + t_lo) < duration) {
            if (hasExplicitStepCap && ssaStepCount >= params.maxSimSteps) break;
            if (!hasExplicitStepCap && ssaStepCount >= kDefaultGpuMaxSimSteps) {
                errorFlags[trajId] = 5u;
                trajectoryEventCounts[trajId] = ssaStepCount;
                return;
            }

            float totalPropensity = 0.0f;
            float minPosProp = kFltMax;
            aggregate_l2(numL2, l2Blocks, totalPropensity, minPosProp);
            if (!isfinite(totalPropensity) ||
                (minPosProp < kFltMax && totalPropensity > minPosProp * 1e5f)) {
                errorFlags[trajId] = 2u;
                trajectoryEventCounts[trajId] = ssaStepCount;
                return;
            }
            if (totalPropensity <= 0.0f) break;

            float r1 = rng.next_float01();
            float tau = -log(r1) / totalPropensity;
            if (!isfinite(tau) || tau < 0.0f) {
                errorFlags[trajId] = 2u;
                trajectoryEventCounts[trajId] = ssaStepCount;
                return;
            }

            float next_s = t_hi + tau;
            float next_v = next_s - t_hi;
            float next_e = (t_hi - (next_s - next_v)) + (tau - next_v) + t_lo;
            float next_hi = next_s + next_e;
            float next_lo = next_e - (next_hi - next_s);
            float eventTime = next_hi + next_lo;
            if (eventTime > duration) break;

            if (next_hi == t_hi && next_lo == t_lo) {
                if (++stagnantTimeSteps >= 1024u) {
                    errorFlags[trajId] = 5u;
                    trajectoryEventCounts[trajId] = ssaStepCount;
                    return;
                }
            } else {
                stagnantTimeSteps = 0u;
            }
            if (!hasExplicitStepCap && ssaStepCount > 0u && (ssaStepCount & 0xFFFFu) == 0u) {
                float progress = eventTime - lastProgressT;
                lastProgressT = eventTime;
                if (progress <= 0.0f || (duration > 0.0f && progress < duration * 1e-10f)) {
                    if (++stagnantProgressWindows >= 8u) {
                        errorFlags[trajId] = 5u;
                        trajectoryEventCounts[trajId] = ssaStepCount;
                        return;
                    }
                } else {
                    stagnantProgressWindows = 0u;
                }
            }

            if (nextOutT < eventTime - timeTol) {
                do {
                    record_step_local(nextOutputTime++, nS, stride, trajId, ly, trajectorySpecies);
                    nextOutT = (nextOutputTime < nOut) ? outputTimes[nextOutputTime] : kFltMax;
                } while (nextOutT < eventTime - timeTol);
            }
            t_hi = next_hi; t_lo = next_lo;

            float target = rng.next_float01() * totalPropensity;
            uint selected = select_from_2level(target, nR, numL1, numL2, props, l1Blocks, l2Blocks);
            if (selected >= nR) break;

            if (!fire_rxn_local(rxns[selected], netDeltas, ly)) {
                errorFlags[trajId] = 3u;
                trajectoryEventCounts[trajId] = ssaStepCount;
                return;
            }
            ++ssaStepCount;

            if (nextOutT <= eventTime + timeTol) {
                do {
                    record_step_local(nextOutputTime++, nS, stride, trajId, ly, trajectorySpecies);
                    nextOutT = (nextOutputTime < nOut) ? outputTimes[nextOutputTime] : kFltMax;
                } while (nextOutT <= eventTime + timeTol);
            }

            const uint depStart = depOffsets[selected];
            const uint depEnd = depOffsets[selected + 1];
            uint prevL1 = 0xFFFFFFFFu;
            uint prevL2 = 0xFFFFFFFFu;
            for (uint i = depStart; i < depEnd; ++i) {
                const uint q = depRxns[i];
                float np = eval_ma_prop_local(q, rxns, reactantOffsets, reactantSpecies, reactantStoichOffsets, ly);
                if (np == props[q]) continue;
                props[q] = np;
                const uint b1 = q >> kL1Shift;
                if (b1 != prevL1) {
                    if (prevL1 != 0xFFFFFFFFu) {
                        recompute_l1_buf(prevL1, nR, props, l1Blocks);
                        const uint b2 = prevL1 >> kL2Shift;
                        if (b2 != prevL2) {
                            if (prevL2 != 0xFFFFFFFFu) recompute_l2_buf(prevL2, numL1, l1Blocks, l2Blocks);
                            prevL2 = b2;
                        }
                    }
                    prevL1 = b1;
                }
            }
            if (prevL1 != 0xFFFFFFFFu) {
                recompute_l1_buf(prevL1, nR, props, l1Blocks);
                const uint b2 = prevL1 >> kL2Shift;
                if (prevL2 != 0xFFFFFFFFu && b2 != prevL2) {
                    recompute_l2_buf(prevL2, numL1, l1Blocks, l2Blocks);
                }
                recompute_l2_buf(b2, numL1, l1Blocks, l2Blocks);
            }
        }
    }

    while (nextOutputTime < nOut) {
        record_step_local(nextOutputTime++, nS, stride, trajId, ly, trajectorySpecies);
    }
    device int* yOut = trajectoryStates + ((ulong)trajId * (ulong)nS);
    for (uint s = 0; s < nS; ++s) yOut[s] = ly[s];
    trajectoryEventCounts[trajId] = ssaStepCount;
}

// ============================================================================
// Kernel 3: Large mass-action (S > 64, !functional) — 0 thread-private arrays!
// ============================================================================
kernel void metal_ssa_large_ma(
    constant SimParams& params [[buffer(0)]],
    constant FastRxn* rxns [[buffer(1)]],
    constant NetDelta* netDeltas [[buffer(2)]],
    constant uint* depOffsets [[buffer(3)]],
    constant uint* depRxns [[buffer(4)]],
    constant uint* reactantOffsets [[buffer(5)]],
    constant uint* reactantSpecies [[buffer(6)]],
    constant float* reactantStoichOffsets [[buffer(7)]],
    constant float* outputTimes [[buffer(8)]],
    constant int* initialSpecies [[buffer(9)]],
    device int* trajectoryStates [[buffer(10)]],
    device float* trajectoryProps [[buffer(11)]],
    device BlockMeta* trajectoryL1 [[buffer(12)]],
    device BlockMeta* trajectoryL2 [[buffer(13)]],
    device uint* trajectoryEventCounts [[buffer(14)]],
    device int* trajectorySpecies [[buffer(15)]],
    device uint* errorFlags [[buffer(16)]],
    uint trajId [[thread_position_in_grid]])
{
    if (trajId >= params.batchSize) return;
    const uint nS = params.numSpecies;
    const uint nR = params.numReactions;
    const uint nOut = params.numOutputPoints;
    const uint numL1 = (nR + kL1Size - 1u) >> kL1Shift;
    const uint numL2 = (numL1 + kL2Size - 1u) >> kL2Shift;
    const ulong stride = (ulong)params.batchSize;

    device int* y = trajectoryStates + ((ulong)trajId * (ulong)nS);
    device float* props = trajectoryProps + ((ulong)trajId * (ulong)nR);
    device BlockMeta* l1Blocks = trajectoryL1 + ((ulong)trajId * (ulong)numL1);
    device BlockMeta* l2Blocks = trajectoryL2 + ((ulong)trajId * (ulong)numL2);

    for (uint s = 0; s < nS; ++s) y[s] = initialSpecies[s];

    PCG32 rng;
    rng.init(123456789ULL + params.baseSeed, (ulong)trajId);

    const float duration = params.tEnd;
    const float stepDt = (nOut > 1u) ? (duration / (float)(nOut - 1u)) : duration;
    const float timeTol = min(16.0f * 1.1920929e-7f * duration, 1e-3f * stepDt);

    float t_hi = 0.0f;
    float t_lo = 0.0f;
    uint nextOutputTime = 0u;
    float nextOutT = (nOut > 0u) ? outputTimes[0] : kFltMax;
    uint ssaStepCount = 0u;
    uint stagnantTimeSteps = 0u;
    uint stagnantProgressWindows = 0u;
    float lastProgressT = 0.0f;
    const bool hasExplicitStepCap =
        (params.maxSimStepsSpecified != 0u || params.maxSimSteps > 0u);



    while (nextOutputTime < nOut && nextOutT <= timeTol) {
        record_step_dev(nextOutputTime++, nS, stride, trajId, y, trajectorySpecies);
        nextOutT = (nextOutputTime < nOut) ? outputTimes[nextOutputTime] : kFltMax;
    }

    if (!(hasExplicitStepCap && params.maxSimSteps == 0u) && duration > 0.0f) {
        for (uint b1 = 0; b1 < numL1; ++b1) {
            const uint rStart = b1 << kL1Shift;
            const uint rEnd = min(rStart + kL1Size, nR);
            float bSum = 0.0f;
            float bMin = kFltMax;
            for (uint r = rStart; r < rEnd; ++r) {
                float p = eval_ma_prop_dev(r, rxns, reactantOffsets, reactantSpecies, reactantStoichOffsets, y);
                props[r] = p;
                if (p > 0.0f) { bSum += p; bMin = min(bMin, p); }
            }
            l1Blocks[b1] = BlockMeta{bSum, bMin};
        }
        for (uint b2 = 0; b2 < numL2; ++b2) recompute_l2_buf(b2, numL1, l1Blocks, l2Blocks);

        while ((t_hi + t_lo) < duration) {
            if (hasExplicitStepCap && ssaStepCount >= params.maxSimSteps) break;
            if (!hasExplicitStepCap && ssaStepCount >= kDefaultGpuMaxSimSteps) {
                errorFlags[trajId] = 5u;
                trajectoryEventCounts[trajId] = ssaStepCount;
                return;
            }

            float totalPropensity = 0.0f;
            float minPosProp = kFltMax;
            aggregate_l2(numL2, l2Blocks, totalPropensity, minPosProp);
            if (!isfinite(totalPropensity) ||
                (minPosProp < kFltMax && totalPropensity > minPosProp * 1e5f)) {
                errorFlags[trajId] = 2u;
                trajectoryEventCounts[trajId] = ssaStepCount;
                return;
            }
            if (totalPropensity <= 0.0f) break;

            float r1 = rng.next_float01();
            float tau = -log(r1) / totalPropensity;
            if (!isfinite(tau) || tau < 0.0f) {
                errorFlags[trajId] = 2u;
                trajectoryEventCounts[trajId] = ssaStepCount;
                return;
            }

            float next_s = t_hi + tau;
            float next_v = next_s - t_hi;
            float next_e = (t_hi - (next_s - next_v)) + (tau - next_v) + t_lo;
            float next_hi = next_s + next_e;
            float next_lo = next_e - (next_hi - next_s);
            float eventTime = next_hi + next_lo;
            if (eventTime > duration) break;

            if (next_hi == t_hi && next_lo == t_lo) {
                if (++stagnantTimeSteps >= 1024u) {
                    errorFlags[trajId] = 5u;
                    trajectoryEventCounts[trajId] = ssaStepCount;
                    return;
                }
            } else {
                stagnantTimeSteps = 0u;
            }
            if (!hasExplicitStepCap && ssaStepCount > 0u && (ssaStepCount & 0xFFFFu) == 0u) {
                float progress = eventTime - lastProgressT;
                lastProgressT = eventTime;
                if (progress <= 0.0f || (duration > 0.0f && progress < duration * 1e-10f)) {
                    if (++stagnantProgressWindows >= 8u) {
                        errorFlags[trajId] = 5u;
                        trajectoryEventCounts[trajId] = ssaStepCount;
                        return;
                    }
                } else {
                    stagnantProgressWindows = 0u;
                }
            }

            if (nextOutT < eventTime - timeTol) {
                do {
                    record_step_dev(nextOutputTime++, nS, stride, trajId, y, trajectorySpecies);
                    nextOutT = (nextOutputTime < nOut) ? outputTimes[nextOutputTime] : kFltMax;
                } while (nextOutT < eventTime - timeTol);
            }
            t_hi = next_hi; t_lo = next_lo;

            float target = rng.next_float01() * totalPropensity;
            uint selected = select_from_2level(target, nR, numL1, numL2, props, l1Blocks, l2Blocks);
            if (selected >= nR) break;

            if (!fire_rxn_dev(rxns[selected], netDeltas, y)) {
                errorFlags[trajId] = 3u;
                trajectoryEventCounts[trajId] = ssaStepCount;
                return;
            }
            ++ssaStepCount;

            if (nextOutT <= eventTime + timeTol) {
                do {
                    record_step_dev(nextOutputTime++, nS, stride, trajId, y, trajectorySpecies);
                    nextOutT = (nextOutputTime < nOut) ? outputTimes[nextOutputTime] : kFltMax;
                } while (nextOutT <= eventTime + timeTol);
            }

            const uint depStart = depOffsets[selected];
            const uint depEnd = depOffsets[selected + 1];
            uint prevL1 = 0xFFFFFFFFu;
            uint prevL2 = 0xFFFFFFFFu;
            for (uint i = depStart; i < depEnd; ++i) {
                const uint q = depRxns[i];
                float np = eval_ma_prop_dev(q, rxns, reactantOffsets, reactantSpecies, reactantStoichOffsets, y);
                if (np == props[q]) continue;
                props[q] = np;
                const uint b1 = q >> kL1Shift;
                if (b1 != prevL1) {
                    if (prevL1 != 0xFFFFFFFFu) {
                        recompute_l1_buf(prevL1, nR, props, l1Blocks);
                        const uint b2 = prevL1 >> kL2Shift;
                        if (b2 != prevL2) {
                            if (prevL2 != 0xFFFFFFFFu) recompute_l2_buf(prevL2, numL1, l1Blocks, l2Blocks);
                            prevL2 = b2;
                        }
                    }
                    prevL1 = b1;
                }
            }
            if (prevL1 != 0xFFFFFFFFu) {
                recompute_l1_buf(prevL1, nR, props, l1Blocks);
                const uint b2 = prevL1 >> kL2Shift;
                if (prevL2 != 0xFFFFFFFFu && b2 != prevL2) {
                    recompute_l2_buf(prevL2, numL1, l1Blocks, l2Blocks);
                }
                recompute_l2_buf(b2, numL1, l1Blocks, l2Blocks);
            }
        }
    }

    while (nextOutputTime < nOut) {
        record_step_dev(nextOutputTime++, nS, stride, trajId, y, trajectorySpecies);
    }
    trajectoryEventCounts[trajId] = ssaStepCount;
}

// ============================================================================
// Pure-MSL functional VM & observable helpers (zero lambdas/templates for Metal 2.0+)
// ============================================================================
inline float eval_vm_local(
    uint vmOffset, uint vmLen,
    constant BatchVmInstr* vmCode,
    thread const int* ly, thread const float* obsCache,
    thread bool& ok, thread bool& precisionOk)
{
    float stack[32];
    uint top = 0u;
    uint pc = 0u;
    while (pc < vmLen) {
        const BatchVmInstr ins = vmCode[vmOffset + pc++];
        switch (ins.op) {
            case 0u: stack[top++] = ins.value; break;
            case 1u: stack[top++] = obsCache[ins.index]; break;
            case 2u: { float b = stack[--top]; stack[top - 1u] += b; break; }
            case 3u: { float b = stack[--top]; stack[top - 1u] -= b; break; }
            case 4u: { float b = stack[--top]; stack[top - 1u] *= b; break; }
            case 5u: {
                float b = stack[--top];
                if (b == 0.0f) { ok = false; return 0.0f; }
                stack[top - 1u] /= b;
                break;
            }
            case 6u: {
                float b = stack[--top];
                float a = stack[top - 1u];
                if (a < 0.0f) {
                    float rb = rint(b);
                    if (b == rb) {
                        float mag = pow(-a, b);
                        bool isOdd = (fabs(rb) < 16777216.0f) && ((((long)rb) & 1L) != 0L);
                        stack[top - 1u] = isOdd ? -mag : mag;
                    } else {
                        stack[top - 1u] = pow(a, b);
                    }
                } else {
                    stack[top - 1u] = pow(a, b);
                }
                break;
            }
            case 7u: stack[top - 1u] = -stack[top - 1u]; break;
            case 8u: stack[top - 1u] = exp(stack[top - 1u]); break;
            case 9u: stack[top - 1u] = log(stack[top - 1u]); break;
            case 10u: stack[top - 1u] = sqrt(stack[top - 1u]); break;
            case 11u: stack[top - 1u] = sin(stack[top - 1u]); break;
            case 12u: stack[top - 1u] = cos(stack[top - 1u]); break;
            case 13u: stack[top - 1u] = tan(stack[top - 1u]); break;
            case 14u: stack[top - 1u] = fabs(stack[top - 1u]); break;
            case 15u: {
                float b = stack[--top]; float a = stack[top - 1u];
                if (!isfinite(a) || !isfinite(b)) { ok = false; return 0.0f; }
                stack[top - 1u] = min(a, b);
                break;
            }
            case 16u: {
                float b = stack[--top]; float a = stack[top - 1u];
                if (!isfinite(a) || !isfinite(b)) { ok = false; return 0.0f; }
                stack[top - 1u] = max(a, b);
                break;
            }
            case 17u: { float b = stack[--top]; stack[top - 1u] = (stack[top - 1u] < b) ? 1.0f : 0.0f; break; }
            case 18u: { float b = stack[--top]; stack[top - 1u] = (stack[top - 1u] <= b) ? 1.0f : 0.0f; break; }
            case 19u: { float b = stack[--top]; stack[top - 1u] = (stack[top - 1u] > b) ? 1.0f : 0.0f; break; }
            case 20u: { float b = stack[--top]; stack[top - 1u] = (stack[top - 1u] >= b) ? 1.0f : 0.0f; break; }
            case 21u: { float b = stack[--top]; stack[top - 1u] = (stack[top - 1u] == b) ? 1.0f : 0.0f; break; }
            case 22u: { float b = stack[--top]; stack[top - 1u] = (stack[top - 1u] != b) ? 1.0f : 0.0f; break; }
            case 23u: {
                float cond = stack[--top];
                if (cond == 0.0f || isnan(cond)) pc = ins.index;
                break;
            }
            case 24u: pc = ins.index; break;
            case 25u: {
                int pop = ly[ins.index];
                if (pop > 16777216 || pop < -16777216) { precisionOk = false; return 0.0f; }
                stack[top++] = max(0.0f, (float)pop - ins.value);
                break;
            }
            case 26u: { float a = stack[top - 1u]; stack[top - 1u] = a * a; break; }
            case 27u: { float a = stack[top - 1u]; stack[top - 1u] = a * a * a; break; }
            default: ok = false; return 0.0f;
        }
    }
    if (top != 1u || !isfinite(stack[0])) { ok = false; return 0.0f; }
    return max(0.0f, stack[0]);
}

inline float eval_vm_dev(
    uint vmOffset, uint vmLen,
    constant BatchVmInstr* vmCode,
    device const int* y, device const float* devObs,
    thread bool& ok, thread bool& precisionOk)
{
    float stack[32];
    uint top = 0u;
    uint pc = 0u;
    while (pc < vmLen) {
        const BatchVmInstr ins = vmCode[vmOffset + pc++];
        switch (ins.op) {
            case 0u: stack[top++] = ins.value; break;
            case 1u: stack[top++] = devObs[ins.index]; break;
            case 2u: { float b = stack[--top]; stack[top - 1u] += b; break; }
            case 3u: { float b = stack[--top]; stack[top - 1u] -= b; break; }
            case 4u: { float b = stack[--top]; stack[top - 1u] *= b; break; }
            case 5u: {
                float b = stack[--top];
                if (b == 0.0f) { ok = false; return 0.0f; }
                stack[top - 1u] /= b;
                break;
            }
            case 6u: {
                float b = stack[--top];
                float a = stack[top - 1u];
                if (a < 0.0f) {
                    float rb = rint(b);
                    if (b == rb) {
                        float mag = pow(-a, b);
                        bool isOdd = (fabs(rb) < 16777216.0f) && ((((long)rb) & 1L) != 0L);
                        stack[top - 1u] = isOdd ? -mag : mag;
                    } else {
                        stack[top - 1u] = pow(a, b);
                    }
                } else {
                    stack[top - 1u] = pow(a, b);
                }
                break;
            }
            case 7u: stack[top - 1u] = -stack[top - 1u]; break;
            case 8u: stack[top - 1u] = exp(stack[top - 1u]); break;
            case 9u: stack[top - 1u] = log(stack[top - 1u]); break;
            case 10u: stack[top - 1u] = sqrt(stack[top - 1u]); break;
            case 11u: stack[top - 1u] = sin(stack[top - 1u]); break;
            case 12u: stack[top - 1u] = cos(stack[top - 1u]); break;
            case 13u: stack[top - 1u] = tan(stack[top - 1u]); break;
            case 14u: stack[top - 1u] = fabs(stack[top - 1u]); break;
            case 15u: {
                float b = stack[--top]; float a = stack[top - 1u];
                if (!isfinite(a) || !isfinite(b)) { ok = false; return 0.0f; }
                stack[top - 1u] = min(a, b);
                break;
            }
            case 16u: {
                float b = stack[--top]; float a = stack[top - 1u];
                if (!isfinite(a) || !isfinite(b)) { ok = false; return 0.0f; }
                stack[top - 1u] = max(a, b);
                break;
            }
            case 17u: { float b = stack[--top]; stack[top - 1u] = (stack[top - 1u] < b) ? 1.0f : 0.0f; break; }
            case 18u: { float b = stack[--top]; stack[top - 1u] = (stack[top - 1u] <= b) ? 1.0f : 0.0f; break; }
            case 19u: { float b = stack[--top]; stack[top - 1u] = (stack[top - 1u] > b) ? 1.0f : 0.0f; break; }
            case 20u: { float b = stack[--top]; stack[top - 1u] = (stack[top - 1u] >= b) ? 1.0f : 0.0f; break; }
            case 21u: { float b = stack[--top]; stack[top - 1u] = (stack[top - 1u] == b) ? 1.0f : 0.0f; break; }
            case 22u: { float b = stack[--top]; stack[top - 1u] = (stack[top - 1u] != b) ? 1.0f : 0.0f; break; }
            case 23u: {
                float cond = stack[--top];
                if (cond == 0.0f || isnan(cond)) pc = ins.index;
                break;
            }
            case 24u: pc = ins.index; break;
            case 25u: {
                int pop = y[ins.index];
                if (pop > 16777216 || pop < -16777216) { precisionOk = false; return 0.0f; }
                stack[top++] = max(0.0f, (float)pop - ins.value);
                break;
            }
            case 26u: { float a = stack[top - 1u]; stack[top - 1u] = a * a; break; }
            case 27u: { float a = stack[top - 1u]; stack[top - 1u] = a * a * a; break; }
            default: ok = false; return 0.0f;
        }
    }
    if (top != 1u || !isfinite(stack[0])) { ok = false; return 0.0f; }
    return max(0.0f, stack[0]);
}

inline float eval_func_prop_local(
    uint r,
    constant FastRxn* rxns,
    constant FastFuncSpec* fastFuncs,
    constant uint* rxnVmOffsets,
    constant uint* rxnVmLens,
    constant BatchVmInstr* vmCode,
    constant uint* reactantOffsets,
    constant uint* reactantSpecies,
    constant float* reactantStoichOffsets,
    thread const int* ly, thread const float* obsCache,
    thread bool& ok, thread bool& precisionOk)
{
    const FastRxn rx = rxns[r];
    float prop = rx.rateConstant;
    if ((rx.flags & 2u) != 0u) {
        const FastFuncSpec ff = fastFuncs[r];
        if (ff.kind != 0u) {
            float x = 0.0f;
            if (ff.argKind == 0u) {
                x = obsCache[ff.argIdx];
            } else {
                int pop = ly[ff.argIdx];
                if (pop > 16777216 || pop < -16777216) { precisionOk = false; return 0.0f; }
                x = max(0.0f, (float)pop - ff.argOff);
            }
            prop = eval_fast_func_val(ff, x, ok);
            if (!ok) return 0.0f;
        } else {
            prop = eval_vm_local(rxnVmOffsets[r], rxnVmLens[r], vmCode, ly, obsCache, ok, precisionOk);
            if (!ok || !precisionOk) return 0.0f;
        }
    }
    const uchar mode = rx.flags >> 2u;
    if (mode == 2u) return prop * (float)ly[rx.r0];
    if (mode == 3u) return prop * (float)ly[rx.r0] * (float)ly[rx.r1];
    if (mode == 4u) {
        int p0 = ly[rx.r0];
        return (p0 > 1) ? (prop * (float)p0 * (float)(p0 - 1)) : 0.0f;
    }
    if (mode == 1u) return prop;
    if ((rx.flags & 1u) != 0u) {
        uint rStart = reactantOffsets[r];
        uint rEnd = reactantOffsets[r + 1];
        for (uint i = rStart; i < rEnd; ++i) {
            if ((float)ly[reactantSpecies[i]] <= reactantStoichOffsets[i]) return 0.0f;
        }
        return prop;
    }
    uint rStart = reactantOffsets[r];
    uint rEnd = reactantOffsets[r + 1];
    for (uint i = rStart; i < rEnd; ++i) {
        int pop = ly[reactantSpecies[i]];
        prop *= max(0.0f, (float)pop - reactantStoichOffsets[i]);
    }
    return prop;
}

inline float eval_func_prop_dev(
    uint r,
    constant FastRxn* rxns,
    constant FastFuncSpec* fastFuncs,
    constant uint* rxnVmOffsets,
    constant uint* rxnVmLens,
    constant BatchVmInstr* vmCode,
    constant uint* reactantOffsets,
    constant uint* reactantSpecies,
    constant float* reactantStoichOffsets,
    device const int* y, device const float* devObs,
    thread bool& ok, thread bool& precisionOk)
{
    const FastRxn rx = rxns[r];
    float prop = rx.rateConstant;
    if ((rx.flags & 2u) != 0u) {
        const FastFuncSpec ff = fastFuncs[r];
        if (ff.kind != 0u) {
            float x = 0.0f;
            if (ff.argKind == 0u) {
                x = devObs[ff.argIdx];
            } else {
                int pop = y[ff.argIdx];
                if (pop > 16777216 || pop < -16777216) { precisionOk = false; return 0.0f; }
                x = max(0.0f, (float)pop - ff.argOff);
            }
            prop = eval_fast_func_val(ff, x, ok);
            if (!ok) return 0.0f;
        } else {
            prop = eval_vm_dev(rxnVmOffsets[r], rxnVmLens[r], vmCode, y, devObs, ok, precisionOk);
            if (!ok || !precisionOk) return 0.0f;
        }
    }
    const uchar mode = rx.flags >> 2u;
    if (mode == 2u) return prop * (float)y[rx.r0];
    if (mode == 3u) return prop * (float)y[rx.r0] * (float)y[rx.r1];
    if (mode == 4u) {
        int p0 = y[rx.r0];
        return (p0 > 1) ? (prop * (float)p0 * (float)(p0 - 1)) : 0.0f;
    }
    if (mode == 1u) return prop;
    if ((rx.flags & 1u) != 0u) {
        uint rStart = reactantOffsets[r];
        uint rEnd = reactantOffsets[r + 1];
        for (uint i = rStart; i < rEnd; ++i) {
            if ((float)y[reactantSpecies[i]] <= reactantStoichOffsets[i]) return 0.0f;
        }
        return prop;
    }
    uint rStart = reactantOffsets[r];
    uint rEnd = reactantOffsets[r + 1];
    for (uint i = rStart; i < rEnd; ++i) {
        int pop = y[reactantSpecies[i]];
        prop *= max(0.0f, (float)pop - reactantStoichOffsets[i]);
    }
    return prop;
}

inline bool init_obs_local(
    uint nO,
    constant uint* obsOffsets,
    constant uint* obsSpecies,
    constant float* obsWeights,
    thread const int* ly,
    thread float* obsCache)
{
    for (uint g = 0; g < nO; ++g) {
        float sum_hi = 0.0f;
        float sum_lo = 0.0f;
        uint start = obsOffsets[g];
        uint end = obsOffsets[g + 1];
        for (uint i = start; i < end; ++i) {
            int pop = ly[obsSpecies[i]];
            if (pop > 16777216 || pop < -16777216) return false;
            float term = obsWeights[i] * (float)pop;
            float s1 = sum_hi + term;
            float v1 = s1 - sum_hi;
            float e1 = (sum_hi - (s1 - v1)) + (term - v1) + sum_lo;
            sum_hi = s1 + e1;
            sum_lo = e1 - (sum_hi - s1);
        }
        if (!isfinite(sum_hi) || fabs(sum_hi) > 16777216.0f ||
            (fabs(sum_hi) == 16777216.0f && sum_lo != 0.0f)) {
            return false;
        }
        obsCache[g] = sum_hi + sum_lo;
    }
    return true;
}

inline bool init_obs_dev(
    uint nO,
    constant uint* obsOffsets,
    constant uint* obsSpecies,
    constant float* obsWeights,
    device const int* y,
    device float* devObs)
{
    for (uint g = 0; g < nO; ++g) {
        float sum_hi = 0.0f;
        float sum_lo = 0.0f;
        uint start = obsOffsets[g];
        uint end = obsOffsets[g + 1];
        for (uint i = start; i < end; ++i) {
            int pop = y[obsSpecies[i]];
            if (pop > 16777216 || pop < -16777216) return false;
            float term = obsWeights[i] * (float)pop;
            float s1 = sum_hi + term;
            float v1 = s1 - sum_hi;
            float e1 = (sum_hi - (s1 - v1)) + (term - v1) + sum_lo;
            sum_hi = s1 + e1;
            sum_lo = e1 - (sum_hi - s1);
        }
        if (!isfinite(sum_hi) || fabs(sum_hi) > 16777216.0f ||
            (fabs(sum_hi) == 16777216.0f && sum_lo != 0.0f)) {
            return false;
        }
        devObs[g] = sum_hi + sum_lo;
    }
    return true;
}

// ============================================================================
// Kernel 4a: Register-resident functional kernel (S <= 64, O <= 64)
// ============================================================================
kernel void metal_ssa_func_reg(
    constant SimParams& params [[buffer(0)]],
    constant FastRxn* rxns [[buffer(1)]],
    constant NetDelta* netDeltas [[buffer(2)]],
    constant uint* depOffsets [[buffer(3)]],
    constant uint* depRxns [[buffer(4)]],
    constant uint* rxnObsDeltaOffsets [[buffer(5)]],
    constant RxnObsDelta* rxnObsDeltas [[buffer(6)]],
    constant uint* reactantOffsets [[buffer(7)]],
    constant uint* reactantSpecies [[buffer(8)]],
    constant float* reactantStoichOffsets [[buffer(9)]],
    constant uint* obsOffsets [[buffer(10)]],
    constant uint* obsSpecies [[buffer(11)]],
    constant float* obsWeights [[buffer(12)]],
    constant float* outputTimes [[buffer(13)]],
    constant int* initialSpecies [[buffer(14)]],
    device int* trajectoryStates [[buffer(15)]],
    device float* trajectoryProps [[buffer(16)]],
    device BlockMeta* trajectoryL1 [[buffer(17)]],
    device BlockMeta* trajectoryL2 [[buffer(18)]],
    device float* trajectoryDevObs [[buffer(19)]],
    device uint* trajectoryEventCounts [[buffer(20)]],
    device int* trajectorySpecies [[buffer(21)]],
    constant uint* rxnVmOffsets [[buffer(22)]],
    constant uint* rxnVmLens [[buffer(23)]],
    constant BatchVmInstr* vmCode [[buffer(24)]],
    constant FastFuncSpec* fastFuncs [[buffer(25)]],
    device uint* errorFlags [[buffer(26)]],
    uint trajId [[thread_position_in_grid]])
{
    if (trajId >= params.batchSize) return;
    (void)trajectoryDevObs;
    const uint nS = params.numSpecies;
    const uint nR = params.numReactions;
    const uint nO = params.numObservables;
    const uint nOut = params.numOutputPoints;
    const uint numL1 = (nR + kL1Size - 1u) >> kL1Shift;
    const uint numL2 = (numL1 + kL2Size - 1u) >> kL2Shift;
    const ulong stride = (ulong)params.batchSize;

    device float* props = trajectoryProps + ((ulong)trajId * (ulong)nR);
    device BlockMeta* l1Blocks = trajectoryL1 + ((ulong)trajId * (ulong)numL1);
    device BlockMeta* l2Blocks = trajectoryL2 + ((ulong)trajId * (ulong)numL2);

    int ly[64];
    float obsCache[64];
    for (uint s = 0; s < nS; ++s) ly[s] = initialSpecies[s];



    PCG32 rng;
    rng.init(123456789ULL + params.baseSeed, (ulong)trajId);

    const float duration = params.tEnd;
    const float stepDt = (nOut > 1u) ? (duration / (float)(nOut - 1u)) : duration;
    const float timeTol = min(16.0f * 1.1920929e-7f * duration, 1e-3f * stepDt);

    float t_hi = 0.0f;
    float t_lo = 0.0f;
    uint nextOutputTime = 0u;
    float nextOutT = (nOut > 0u) ? outputTimes[0] : kFltMax;
    uint ssaStepCount = 0u;
    uint stagnantTimeSteps = 0u;
    uint stagnantProgressWindows = 0u;
    float lastProgressT = 0.0f;
    const bool hasExplicitStepCap =
        (params.maxSimStepsSpecified != 0u || params.maxSimSteps > 0u);



    while (nextOutputTime < nOut && nextOutT <= timeTol) {
        record_step_local(nextOutputTime++, nS, stride, trajId, ly, trajectorySpecies);
        nextOutT = (nextOutputTime < nOut) ? outputTimes[nextOutputTime] : kFltMax;
    }

    if (!(hasExplicitStepCap && params.maxSimSteps == 0u) && duration > 0.0f) {
        if (!init_obs_local(nO, obsOffsets, obsSpecies, obsWeights, ly, obsCache)) { errorFlags[trajId] = 4u; trajectoryEventCounts[trajId] = 0u; return; }
        bool ok = true;
        bool precisionOk = true;
        for (uint b1 = 0; b1 < numL1; ++b1) {
            const uint rStart = b1 << kL1Shift;
            const uint rEnd = min(rStart + kL1Size, nR);
            float bSum = 0.0f;
            float bMin = kFltMax;
            for (uint r = rStart; r < rEnd; ++r) {
                float p = eval_func_prop_local(
                    r, rxns, fastFuncs, rxnVmOffsets, rxnVmLens, vmCode,
                    reactantOffsets, reactantSpecies, reactantStoichOffsets, ly, obsCache, ok, precisionOk);
                if (!precisionOk) { errorFlags[trajId] = 4u; trajectoryEventCounts[trajId] = 0u; return; }
                if (!ok) { errorFlags[trajId] = 1u; trajectoryEventCounts[trajId] = 0u; return; }
                props[r] = p;
                if (p > 0.0f) { bSum += p; bMin = min(bMin, p); }
            }
            l1Blocks[b1] = BlockMeta{bSum, bMin};
        }
        for (uint b2 = 0; b2 < numL2; ++b2) recompute_l2_buf(b2, numL1, l1Blocks, l2Blocks);

        while ((t_hi + t_lo) < duration) {
            if (hasExplicitStepCap && ssaStepCount >= params.maxSimSteps) break;
            if (!hasExplicitStepCap && ssaStepCount >= kDefaultGpuMaxSimSteps) {
                errorFlags[trajId] = 5u; trajectoryEventCounts[trajId] = ssaStepCount; return;
            }
            float totalPropensity = 0.0f;
            float minPosProp = kFltMax;
            aggregate_l2(numL2, l2Blocks, totalPropensity, minPosProp);
            if (!isfinite(totalPropensity) ||
                (minPosProp < kFltMax && totalPropensity > minPosProp * 1e5f)) {
                errorFlags[trajId] = 2u; trajectoryEventCounts[trajId] = ssaStepCount; return;
            }
            if (totalPropensity <= 0.0f) break;

            float r1 = rng.next_float01();
            float tau = -log(r1) / totalPropensity;
            if (!isfinite(tau) || tau < 0.0f) {
                errorFlags[trajId] = 2u; trajectoryEventCounts[trajId] = ssaStepCount; return;
            }
            float next_s = t_hi + tau;
            float next_v = next_s - t_hi;
            float next_e = (t_hi - (next_s - next_v)) + (tau - next_v) + t_lo;
            float next_hi = next_s + next_e;
            float next_lo = next_e - (next_hi - next_s);
            float eventTime = next_hi + next_lo;
            if (eventTime > duration) break;

            if (next_hi == t_hi && next_lo == t_lo) {
                if (++stagnantTimeSteps >= 1024u) {
                    errorFlags[trajId] = 5u; trajectoryEventCounts[trajId] = ssaStepCount; return;
                }
            } else {
                stagnantTimeSteps = 0u;
            }
            if (!hasExplicitStepCap && ssaStepCount > 0u && (ssaStepCount & 0xFFFFu) == 0u) {
                float progress = eventTime - lastProgressT;
                lastProgressT = eventTime;
                if (progress <= 0.0f || (duration > 0.0f && progress < duration * 1e-10f)) {
                    if (++stagnantProgressWindows >= 8u) {
                        errorFlags[trajId] = 5u; trajectoryEventCounts[trajId] = ssaStepCount; return;
                    }
                } else {
                    stagnantProgressWindows = 0u;
                }
            }
            if (nextOutT < eventTime - timeTol) {
                do {
                    record_step_local(nextOutputTime++, nS, stride, trajId, ly, trajectorySpecies);
                    nextOutT = (nextOutputTime < nOut) ? outputTimes[nextOutputTime] : kFltMax;
                } while (nextOutT < eventTime - timeTol);
            }
            t_hi = next_hi; t_lo = next_lo;

            float target = rng.next_float01() * totalPropensity;
            uint selected = select_from_2level(target, nR, numL1, numL2, props, l1Blocks, l2Blocks);
            if (selected >= nR) break;

            if (!fire_rxn_local(rxns[selected], netDeltas, ly)) {
                errorFlags[trajId] = 3u;
                trajectoryEventCounts[trajId] = ssaStepCount;
                return;
            }
            ++ssaStepCount;
            if (nextOutT <= eventTime + timeTol) {
                do {
                    record_step_local(nextOutputTime++, nS, stride, trajId, ly, trajectorySpecies);
                    nextOutT = (nextOutputTime < nOut) ? outputTimes[nextOutputTime] : kFltMax;
                } while (nextOutT <= eventTime + timeTol);
            }

            if ((params.hasFunctional & 2u) != 0u) {
                const uint oStart = rxnObsDeltaOffsets[selected];
                const uint oEnd = rxnObsDeltaOffsets[selected + 1];
                for (uint i = oStart; i < oEnd; ++i) {
                    const RxnObsDelta od = rxnObsDeltas[i];
                    int cur = (int)obsCache[od.obsIdx];
                    if ((od.delta > 0 && cur > 16777216 - od.delta) ||
                        (od.delta < 0 && cur < -16777216 - od.delta)) {
                        errorFlags[trajId] = 4u; trajectoryEventCounts[trajId] = ssaStepCount; return;
                    }
                    obsCache[od.obsIdx] = (float)(cur + od.delta);
                }
            } else {
                if (!init_obs_local(nO, obsOffsets, obsSpecies, obsWeights, ly, obsCache)) {
                    errorFlags[trajId] = 4u; trajectoryEventCounts[trajId] = ssaStepCount; return;
                }
            }

            const uint depStart = depOffsets[selected];
            const uint depEnd = depOffsets[selected + 1];
            uint prevL1 = 0xFFFFFFFFu;
            uint prevL2 = 0xFFFFFFFFu;
            for (uint i = depStart; i < depEnd; ++i) {
                const uint q = depRxns[i];
                float np = eval_func_prop_local(
                    q, rxns, fastFuncs, rxnVmOffsets, rxnVmLens, vmCode,
                    reactantOffsets, reactantSpecies, reactantStoichOffsets, ly, obsCache, ok, precisionOk);
                if (!precisionOk) { errorFlags[trajId] = 4u; trajectoryEventCounts[trajId] = ssaStepCount; return; }
                if (!ok) { errorFlags[trajId] = 1u; trajectoryEventCounts[trajId] = ssaStepCount; return; }
                if (np == props[q]) continue;
                props[q] = np;
                const uint b1 = q >> kL1Shift;
                if (b1 != prevL1) {
                    if (prevL1 != 0xFFFFFFFFu) {
                        recompute_l1_buf(prevL1, nR, props, l1Blocks);
                        const uint b2 = prevL1 >> kL2Shift;
                        if (b2 != prevL2) {
                            if (prevL2 != 0xFFFFFFFFu) recompute_l2_buf(prevL2, numL1, l1Blocks, l2Blocks);
                            prevL2 = b2;
                        }
                    }
                    prevL1 = b1;
                }
            }
            if (prevL1 != 0xFFFFFFFFu) {
                recompute_l1_buf(prevL1, nR, props, l1Blocks);
                const uint b2 = prevL1 >> kL2Shift;
                if (prevL2 != 0xFFFFFFFFu && b2 != prevL2) {
                    recompute_l2_buf(prevL2, numL1, l1Blocks, l2Blocks);
                }
                recompute_l2_buf(b2, numL1, l1Blocks, l2Blocks);
            }
        }
    }

    while (nextOutputTime < nOut) record_step_local(nextOutputTime++, nS, stride, trajId, ly, trajectorySpecies);
    device int* yOut = trajectoryStates + ((ulong)trajId * (ulong)nS);
    for (uint s = 0; s < nS; ++s) yOut[s] = ly[s];
    trajectoryEventCounts[trajId] = ssaStepCount;
}

// ============================================================================
// Kernel 4b: Large functional kernel (S > 64 || O > 64) — 0 local y/obs arrays!
// ============================================================================
kernel void metal_ssa_func_large(
    constant SimParams& params [[buffer(0)]],
    constant FastRxn* rxns [[buffer(1)]],
    constant NetDelta* netDeltas [[buffer(2)]],
    constant uint* depOffsets [[buffer(3)]],
    constant uint* depRxns [[buffer(4)]],
    constant uint* rxnObsDeltaOffsets [[buffer(5)]],
    constant RxnObsDelta* rxnObsDeltas [[buffer(6)]],
    constant uint* reactantOffsets [[buffer(7)]],
    constant uint* reactantSpecies [[buffer(8)]],
    constant float* reactantStoichOffsets [[buffer(9)]],
    constant uint* obsOffsets [[buffer(10)]],
    constant uint* obsSpecies [[buffer(11)]],
    constant float* obsWeights [[buffer(12)]],
    constant float* outputTimes [[buffer(13)]],
    constant int* initialSpecies [[buffer(14)]],
    device int* trajectoryStates [[buffer(15)]],
    device float* trajectoryProps [[buffer(16)]],
    device BlockMeta* trajectoryL1 [[buffer(17)]],
    device BlockMeta* trajectoryL2 [[buffer(18)]],
    device float* trajectoryDevObs [[buffer(19)]],
    device uint* trajectoryEventCounts [[buffer(20)]],
    device int* trajectorySpecies [[buffer(21)]],
    constant uint* rxnVmOffsets [[buffer(22)]],
    constant uint* rxnVmLens [[buffer(23)]],
    constant BatchVmInstr* vmCode [[buffer(24)]],
    constant FastFuncSpec* fastFuncs [[buffer(25)]],
    device uint* errorFlags [[buffer(26)]],
    uint trajId [[thread_position_in_grid]])
{
    if (trajId >= params.batchSize) return;
    const uint nS = params.numSpecies;
    const uint nR = params.numReactions;
    const uint nO = params.numObservables;
    const uint nOut = params.numOutputPoints;
    const uint numL1 = (nR + kL1Size - 1u) >> kL1Shift;
    const uint numL2 = (numL1 + kL2Size - 1u) >> kL2Shift;
    const ulong stride = (ulong)params.batchSize;

    device int* y = trajectoryStates + ((ulong)trajId * (ulong)nS);
    device float* props = trajectoryProps + ((ulong)trajId * (ulong)nR);
    device BlockMeta* l1Blocks = trajectoryL1 + ((ulong)trajId * (ulong)numL1);
    device BlockMeta* l2Blocks = trajectoryL2 + ((ulong)trajId * (ulong)numL2);
    device float* devObs = trajectoryDevObs + ((ulong)trajId * (ulong)nO);

    for (uint s = 0; s < nS; ++s) y[s] = initialSpecies[s];



    PCG32 rng;
    rng.init(123456789ULL + params.baseSeed, (ulong)trajId);

    const float duration = params.tEnd;
    const float stepDt = (nOut > 1u) ? (duration / (float)(nOut - 1u)) : duration;
    const float timeTol = min(16.0f * 1.1920929e-7f * duration, 1e-3f * stepDt);

    float t_hi = 0.0f;
    float t_lo = 0.0f;
    uint nextOutputTime = 0u;
    float nextOutT = (nOut > 0u) ? outputTimes[0] : kFltMax;
    uint ssaStepCount = 0u;
    uint stagnantTimeSteps = 0u;
    uint stagnantProgressWindows = 0u;
    float lastProgressT = 0.0f;
    const bool hasExplicitStepCap =
        (params.maxSimStepsSpecified != 0u || params.maxSimSteps > 0u);



    while (nextOutputTime < nOut && nextOutT <= timeTol) {
        record_step_dev(nextOutputTime++, nS, stride, trajId, y, trajectorySpecies);
        nextOutT = (nextOutputTime < nOut) ? outputTimes[nextOutputTime] : kFltMax;
    }

    if (!(hasExplicitStepCap && params.maxSimSteps == 0u) && duration > 0.0f) {
        if (!init_obs_dev(nO, obsOffsets, obsSpecies, obsWeights, y, devObs)) { errorFlags[trajId] = 4u; trajectoryEventCounts[trajId] = 0u; return; }
        bool ok = true;
        bool precisionOk = true;
        for (uint b1 = 0; b1 < numL1; ++b1) {
            const uint rStart = b1 << kL1Shift;
            const uint rEnd = min(rStart + kL1Size, nR);
            float bSum = 0.0f;
            float bMin = kFltMax;
            for (uint r = rStart; r < rEnd; ++r) {
                float p = eval_func_prop_dev(
                    r, rxns, fastFuncs, rxnVmOffsets, rxnVmLens, vmCode,
                    reactantOffsets, reactantSpecies, reactantStoichOffsets, y, devObs, ok, precisionOk);
                if (!precisionOk) { errorFlags[trajId] = 4u; trajectoryEventCounts[trajId] = 0u; return; }
                if (!ok) { errorFlags[trajId] = 1u; trajectoryEventCounts[trajId] = 0u; return; }
                props[r] = p;
                if (p > 0.0f) { bSum += p; bMin = min(bMin, p); }
            }
            l1Blocks[b1] = BlockMeta{bSum, bMin};
        }
        for (uint b2 = 0; b2 < numL2; ++b2) recompute_l2_buf(b2, numL1, l1Blocks, l2Blocks);

        while ((t_hi + t_lo) < duration) {
            if (hasExplicitStepCap && ssaStepCount >= params.maxSimSteps) break;
            if (!hasExplicitStepCap && ssaStepCount >= kDefaultGpuMaxSimSteps) {
                errorFlags[trajId] = 5u; trajectoryEventCounts[trajId] = ssaStepCount; return;
            }
            float totalPropensity = 0.0f;
            float minPosProp = kFltMax;
            aggregate_l2(numL2, l2Blocks, totalPropensity, minPosProp);
            if (!isfinite(totalPropensity) ||
                (minPosProp < kFltMax && totalPropensity > minPosProp * 1e5f)) {
                errorFlags[trajId] = 2u; trajectoryEventCounts[trajId] = ssaStepCount; return;
            }
            if (totalPropensity <= 0.0f) break;

            float r1 = rng.next_float01();
            float tau = -log(r1) / totalPropensity;
            if (!isfinite(tau) || tau < 0.0f) {
                errorFlags[trajId] = 2u; trajectoryEventCounts[trajId] = ssaStepCount; return;
            }
            float next_s = t_hi + tau;
            float next_v = next_s - t_hi;
            float next_e = (t_hi - (next_s - next_v)) + (tau - next_v) + t_lo;
            float next_hi = next_s + next_e;
            float next_lo = next_e - (next_hi - next_s);
            float eventTime = next_hi + next_lo;
            if (eventTime > duration) break;

            if (next_hi == t_hi && next_lo == t_lo) {
                if (++stagnantTimeSteps >= 1024u) {
                    errorFlags[trajId] = 5u; trajectoryEventCounts[trajId] = ssaStepCount; return;
                }
            } else {
                stagnantTimeSteps = 0u;
            }
            if (!hasExplicitStepCap && ssaStepCount > 0u && (ssaStepCount & 0xFFFFu) == 0u) {
                float progress = eventTime - lastProgressT;
                lastProgressT = eventTime;
                if (progress <= 0.0f || (duration > 0.0f && progress < duration * 1e-10f)) {
                    if (++stagnantProgressWindows >= 8u) {
                        errorFlags[trajId] = 5u; trajectoryEventCounts[trajId] = ssaStepCount; return;
                    }
                } else {
                    stagnantProgressWindows = 0u;
                }
            }
            if (nextOutT < eventTime - timeTol) {
                do {
                    record_step_dev(nextOutputTime++, nS, stride, trajId, y, trajectorySpecies);
                    nextOutT = (nextOutputTime < nOut) ? outputTimes[nextOutputTime] : kFltMax;
                } while (nextOutT < eventTime - timeTol);
            }
            t_hi = next_hi; t_lo = next_lo;

            float target = rng.next_float01() * totalPropensity;
            uint selected = select_from_2level(target, nR, numL1, numL2, props, l1Blocks, l2Blocks);
            if (selected >= nR) break;

            if (!fire_rxn_dev(rxns[selected], netDeltas, y)) {
                errorFlags[trajId] = 3u;
                trajectoryEventCounts[trajId] = ssaStepCount;
                return;
            }
            ++ssaStepCount;
            if (nextOutT <= eventTime + timeTol) {
                do {
                    record_step_dev(nextOutputTime++, nS, stride, trajId, y, trajectorySpecies);
                    nextOutT = (nextOutputTime < nOut) ? outputTimes[nextOutputTime] : kFltMax;
                } while (nextOutT <= eventTime + timeTol);
            }

            if ((params.hasFunctional & 2u) != 0u) {
                const uint oStart = rxnObsDeltaOffsets[selected];
                const uint oEnd = rxnObsDeltaOffsets[selected + 1];
                for (uint i = oStart; i < oEnd; ++i) {
                    const RxnObsDelta od = rxnObsDeltas[i];
                    int cur = (int)devObs[od.obsIdx];
                    if ((od.delta > 0 && cur > 16777216 - od.delta) ||
                        (od.delta < 0 && cur < -16777216 - od.delta)) {
                        errorFlags[trajId] = 4u; trajectoryEventCounts[trajId] = ssaStepCount; return;
                    }
                    devObs[od.obsIdx] = (float)(cur + od.delta);
                }
            } else {
                if (!init_obs_dev(nO, obsOffsets, obsSpecies, obsWeights, y, devObs)) {
                    errorFlags[trajId] = 4u; trajectoryEventCounts[trajId] = ssaStepCount; return;
                }
            }

            const uint depStart = depOffsets[selected];
            const uint depEnd = depOffsets[selected + 1];
            uint prevL1 = 0xFFFFFFFFu;
            uint prevL2 = 0xFFFFFFFFu;
            for (uint i = depStart; i < depEnd; ++i) {
                const uint q = depRxns[i];
                float np = eval_func_prop_dev(
                    q, rxns, fastFuncs, rxnVmOffsets, rxnVmLens, vmCode,
                    reactantOffsets, reactantSpecies, reactantStoichOffsets, y, devObs, ok, precisionOk);
                if (!precisionOk) { errorFlags[trajId] = 4u; trajectoryEventCounts[trajId] = ssaStepCount; return; }
                if (!ok) { errorFlags[trajId] = 1u; trajectoryEventCounts[trajId] = ssaStepCount; return; }
                if (np == props[q]) continue;
                props[q] = np;
                const uint b1 = q >> kL1Shift;
                if (b1 != prevL1) {
                    if (prevL1 != 0xFFFFFFFFu) {
                        recompute_l1_buf(prevL1, nR, props, l1Blocks);
                        const uint b2 = prevL1 >> kL2Shift;
                        if (b2 != prevL2) {
                            if (prevL2 != 0xFFFFFFFFu) recompute_l2_buf(prevL2, numL1, l1Blocks, l2Blocks);
                            prevL2 = b2;
                        }
                    }
                    prevL1 = b1;
                }
            }
            if (prevL1 != 0xFFFFFFFFu) {
                recompute_l1_buf(prevL1, nR, props, l1Blocks);
                const uint b2 = prevL1 >> kL2Shift;
                if (prevL2 != 0xFFFFFFFFu && b2 != prevL2) {
                    recompute_l2_buf(prevL2, numL1, l1Blocks, l2Blocks);
                }
                recompute_l2_buf(b2, numL1, l1Blocks, l2Blocks);
            }
        }
    }

    while (nextOutputTime < nOut) record_step_dev(nextOutputTime++, nS, stride, trajId, y, trajectorySpecies);
    trajectoryEventCounts[trajId] = ssaStepCount;
}
)";

namespace {

std::size_t checkedBufferBytes(std::size_t count, std::size_t itemSize) {
    if (count != 0 && itemSize > std::numeric_limits<std::size_t>::max() / count)
        throw std::runtime_error("Metal backend: batch output buffer size overflow");
    return count * itemSize;
}

template <typename T>
class ObjCOwned {
public:
    ObjCOwned() noexcept = default;
    explicit ObjCOwned(T obj) noexcept : obj_(obj) {}
    ~ObjCOwned() { reset(); }

    ObjCOwned(const ObjCOwned&) = delete;
    ObjCOwned& operator=(const ObjCOwned&) = delete;

    ObjCOwned(ObjCOwned&& other) noexcept : obj_(other.obj_) {
        other.obj_ = nil;
    }
    ObjCOwned& operator=(ObjCOwned&& other) noexcept {
        if (this != &other) {
            reset();
            obj_ = other.obj_;
            other.obj_ = nil;
        }
        return *this;
    }

    void reset(T obj = nil) noexcept {
#if !__has_feature(objc_arc)
        if (obj_ != nil) {
            [obj_ release];
        }
#endif
        obj_ = obj;
    }

    T get() const noexcept { return obj_; }
    explicit operator bool() const noexcept { return obj_ != nil; }

private:
    T obj_ = nil;
};

struct SharedMetalRuntime {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> commandQueue = nil;
    id<MTLComputePipelineState> psoSmallMa = nil;
    id<MTLComputePipelineState> psoMedMa = nil;
    id<MTLComputePipelineState> psoLargeMa = nil;
    id<MTLComputePipelineState> psoFuncReg = nil;
    id<MTLComputePipelineState> psoFuncLarge = nil;
};

SharedMetalRuntime& getSharedMetalRuntime() {
    static std::mutex mu;
    static SharedMetalRuntime rt;
    std::lock_guard<std::mutex> lock(mu);
    if (rt.device == nil) {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (!dev) {
                throw std::runtime_error("Metal backend: no Metal device available on this system.");
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (!q) {
                throw std::runtime_error("Metal backend: failed to create command queue.");
            }
            NSError* error = nil;
            NSString* srcStr = [NSString stringWithUTF8String:kMetalSsaShaderSource];
            ObjCOwned<MTLCompileOptions*> compileOpts([[MTLCompileOptions alloc] init]);
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
            if (@available(macOS 15.0, *)) {
                compileOpts.get().mathMode = MTLMathModeSafe;
            } else
#endif
            {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                compileOpts.get().fastMathEnabled = NO;
#pragma clang diagnostic pop
            }
            ObjCOwned<id<MTLLibrary>> library(
                [dev newLibraryWithSource:srcStr options:compileOpts.get() error:&error]);
            if (!library) {
                std::string errStr = error ? [[error localizedDescription] UTF8String] : "Unknown error";
                throw std::runtime_error("Metal backend: shader compile error: " + errStr);
            }
            auto makePso = [&](NSString* name) -> id<MTLComputePipelineState> {
                ObjCOwned<id<MTLFunction>> fn([library.get() newFunctionWithName:name]);
                if (!fn) {
                    throw std::runtime_error("Metal backend: kernel entry point not found: " + std::string([name UTF8String]));
                }
                id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn.get() error:&error];
                if (!pso) {
                    std::string errStr = error ? [[error localizedDescription] UTF8String] : "Unknown error";
                    throw std::runtime_error("Metal backend: pipeline state error: " + errStr);
                }
                return pso;
            };
            rt.device = dev;
            rt.commandQueue = q;
            rt.psoSmallMa = makePso(@"metal_ssa_small_ma");
            rt.psoMedMa = makePso(@"metal_ssa_med_ma");
            rt.psoLargeMa = makePso(@"metal_ssa_large_ma");
            rt.psoFuncReg = makePso(@"metal_ssa_func_reg");
            rt.psoFuncLarge = makePso(@"metal_ssa_func_large");
        }
    }
    return rt;
}

struct HostFastRxn {
    float rateConstant = 0.0f;
    float off0 = 0.0f;
    float off1 = 0.0f;
    uint32_t r0 = 0u;
    uint32_t r1 = 0u;
    uint32_t d0sOrOff = 0u;
    uint32_t d1sOrCnt = 0u;
    int8_t d0v = 0;
    int8_t d1v = 0;
    uint8_t flags = 0u;
    uint8_t nDelta = 0u;
};
static_assert(sizeof(HostFastRxn) == 32);

struct HostNetDelta {
    uint32_t species = 0u;
    int32_t delta = 0;
};
static_assert(sizeof(HostNetDelta) == 8);

struct HostBlockMeta {
    float sum = 0.0f;
    float minPos = 0.0f;
};
static_assert(sizeof(HostBlockMeta) == 8);

struct HostRxnObsDelta {
    uint32_t obsIdx = 0u;
    int32_t delta = 0;
};
static_assert(sizeof(HostRxnObsDelta) == 8);

struct HostFastFuncSpec {
    float c0 = 0.0f;
    float c1 = 0.0f;
    float c2 = 0.0f;
    float argOff = 0.0f;
    uint32_t argIdx = 0u;
    uint8_t kind = 0u;
    uint8_t argKind = 0u;
    uint16_t pad = 0u;
};
static_assert(sizeof(HostFastFuncSpec) == 24);

struct MetalSimulatorImpl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> commandQueue = nil;
    id<MTLComputePipelineState> psoSmallMa = nil;
    id<MTLComputePipelineState> psoMedMa = nil;
    id<MTLComputePipelineState> psoLargeMa = nil;
    id<MTLComputePipelineState> psoFuncReg = nil;
    id<MTLComputePipelineState> psoFuncLarge = nil;

    // GPU buffers holding the network structure
    ObjCOwned<id<MTLBuffer>> bufFastRxns;
    ObjCOwned<id<MTLBuffer>> bufNetDeltas;
    ObjCOwned<id<MTLBuffer>> bufDepOffsets;
    ObjCOwned<id<MTLBuffer>> bufDepRxns;
    ObjCOwned<id<MTLBuffer>> bufRxnObsDeltaOffsets;
    ObjCOwned<id<MTLBuffer>> bufRxnObsDeltas;
    ObjCOwned<id<MTLBuffer>> bufRxnVmOffsets;
    ObjCOwned<id<MTLBuffer>> bufRxnVmLens;
    ObjCOwned<id<MTLBuffer>> bufVmCode;
    ObjCOwned<id<MTLBuffer>> bufFastFuncs;
    ObjCOwned<id<MTLBuffer>> bufReactantOffsets;
    ObjCOwned<id<MTLBuffer>> bufReactantSpecies;
    ObjCOwned<id<MTLBuffer>> bufReactantStoichOffsets;
    ObjCOwned<id<MTLBuffer>> bufObsOffsets;
    ObjCOwned<id<MTLBuffer>> bufObsSpecies;
    ObjCOwned<id<MTLBuffer>> bufObsWeights;
    ObjCOwned<id<MTLBuffer>> bufInitialSpecies;

    FlattenedReactionNetwork flatNet;
    bool exactIntObsWeights = false;
    double modelPrepTimeMs = 0.0;
    std::size_t staticMemoryBytes = 0;

    // Reusable per-batch scratch buffers (grown monotonically to avoid macOS VM page faults)
    std::mutex scratchMutex;
    ObjCOwned<id<MTLBuffer>> scParams;
    ObjCOwned<id<MTLBuffer>> scOutputTimes;   std::size_t capOutputTimes = 0;
    ObjCOwned<id<MTLBuffer>> scStates;        std::size_t capStates = 0;
    ObjCOwned<id<MTLBuffer>> scProps;         std::size_t capProps = 0;
    ObjCOwned<id<MTLBuffer>> scL1;            std::size_t capL1 = 0;
    ObjCOwned<id<MTLBuffer>> scL2;            std::size_t capL2 = 0;
    ObjCOwned<id<MTLBuffer>> scDevObs;        std::size_t capDevObs = 0;
    ObjCOwned<id<MTLBuffer>> scEventCounts;   std::size_t capEventCounts = 0;
    ObjCOwned<id<MTLBuffer>> scSpeciesHist;   std::size_t capSpeciesHist = 0;
    ObjCOwned<id<MTLBuffer>> scErrorFlags;    std::size_t capErrorFlags = 0;

    id<MTLBuffer> ensureScratch(ObjCOwned<id<MTLBuffer>>& buf, std::size_t& cap,
                                std::size_t needed, MTLResourceOptions opts) {
        const std::size_t allocBytes = std::max<std::size_t>(needed, 16u);
        if (!buf || cap < allocBytes) {
            buf.reset([device newBufferWithLength:allocBytes options:opts]);
            if (!buf) {
                throw std::runtime_error("Metal backend: failed to allocate batch buffers");
            }
            cap = allocBytes;
        }
        return buf.get();
    }

    explicit MetalSimulatorImpl(const FlattenedReactionNetwork& fn) : flatNet(fn) {
        const auto t0 = std::chrono::high_resolution_clock::now();
        auto& rt = getSharedMetalRuntime();
        device = rt.device;
        commandQueue = rt.commandQueue;
        psoSmallMa = rt.psoSmallMa;
        psoMedMa = rt.psoMedMa;
        psoLargeMa = rt.psoLargeMa;
        psoFuncReg = rt.psoFuncReg;
        psoFuncLarge = rt.psoFuncLarge;

        std::vector<HostFastRxn> fastRxns(flatNet.numReactions);
        std::vector<HostNetDelta> netDeltas;
        netDeltas.reserve(flatNet.numReactions * 3);
        std::vector<std::pair<uint32_t, int32_t>> scratchDeltas;

        // Species -> reactions depending on that species (reactants + VM species counts)
        std::vector<std::vector<uint32_t>> speciesToRxns(flatNet.numSpecies);
        // Observable -> functional reactions reading that observable
        std::vector<std::vector<uint32_t>> obsToRxns(flatNet.numObservables);
        // Species -> (observable, weight) for exact net observable delta calculation
        std::vector<std::vector<std::pair<uint32_t, double>>> speciesToObs(flatNet.numSpecies);
        for (uint32_t g = 0; g < flatNet.numObservables; ++g) {
            for (uint32_t i = flatNet.obsOffsets[g]; i < flatNet.obsOffsets[g + 1]; ++i) {
                const uint32_t s = flatNet.obsSpecies[i];
                if (s < flatNet.numSpecies) {
                    speciesToObs[s].emplace_back(g, static_cast<double>(flatNet.obsWeights[i]));
                }
            }
        }

        for (uint32_t r = 0; r < flatNet.numReactions; ++r) {
            HostFastRxn fx;
            fx.rateConstant = flatNet.rateConstants[r];
            fx.flags = (r < flatNet.reactionFlags.size()) ? flatNet.reactionFlags[r] : 0u;
            const uint32_t rStart = flatNet.reactantOffsets[r];
            const uint32_t rEnd = flatNet.reactantOffsets[r + 1];
            const uint32_t nR = rEnd - rStart;
            if (nR >= 1u) {
                fx.r0 = flatNet.reactantSpecies[rStart];
                fx.off0 = flatNet.reactantStoichOffsets[rStart];
            }
            if (nR >= 2u) {
                fx.r1 = flatNet.reactantSpecies[rStart + 1];
                fx.off1 = flatNet.reactantStoichOffsets[rStart + 1];
            }
            for (uint32_t i = rStart; i < rEnd; ++i) {
                const uint32_t s = flatNet.reactantSpecies[i];
                if (s < flatNet.numSpecies) speciesToRxns[s].push_back(r);
            }
            if ((fx.flags & kBatchRxnFlagFunctional) != 0u &&
                r < flatNet.rxnVmOffsets.size() && r < flatNet.rxnVmLens.size()) {
                const uint32_t vOff = flatNet.rxnVmOffsets[r];
                const uint32_t vLen = flatNet.rxnVmLens[r];
                for (uint32_t pc = 0; pc < vLen && (vOff + pc) < flatNet.vmCode.size(); ++pc) {
                    const auto& ins = flatNet.vmCode[vOff + pc];
                    if (ins.op == kBatchVmObservable && ins.index < flatNet.numObservables) {
                        obsToRxns[ins.index].push_back(r);
                    } else if (ins.op == kBatchVmSpeciesCount && ins.index < flatNet.numSpecies) {
                        speciesToRxns[ins.index].push_back(r);
                    }
                }
            }

            // Compute net stoichiometry deltas (pruning catalysts where consume == produce)
            scratchDeltas.clear();
            auto addDelta = [&](uint32_t s, int32_t d) {
                for (auto& kv : scratchDeltas) {
                    if (kv.first == s) {
                        kv.second += d;
                        return;
                    }
                }
                scratchDeltas.emplace_back(s, d);
            };
            for (uint32_t i = flatNet.reactChangeOffsets[r]; i < flatNet.reactChangeOffsets[r + 1]; ++i) {
                addDelta(flatNet.reactChangeSpecies[i], -1);
            }
            for (uint32_t i = flatNet.prodChangeOffsets[r]; i < flatNet.prodChangeOffsets[r + 1]; ++i) {
                addDelta(flatNet.prodChangeSpecies[i], +1);
            }
            std::vector<HostNetDelta> nonZeroDeltas;
            for (const auto& kv : scratchDeltas) {
                if (kv.second != 0) {
                    nonZeroDeltas.push_back(HostNetDelta{kv.first, kv.second});
                }
            }
            const std::size_t cnt = nonZeroDeltas.size();
            const bool fitsInline = (cnt <= 2u) &&
                std::all_of(nonZeroDeltas.begin(), nonZeroDeltas.end(),
                            [](const HostNetDelta& nd) { return nd.delta >= -127 && nd.delta <= 127; });
            if (fitsInline) {
                fx.nDelta = static_cast<uint8_t>(cnt);
                if (cnt >= 1u) {
                    fx.d0sOrOff = nonZeroDeltas[0].species;
                    fx.d0v = static_cast<int8_t>(nonZeroDeltas[0].delta);
                }
                if (cnt == 2u) {
                    fx.d1sOrCnt = nonZeroDeltas[1].species;
                    fx.d1v = static_cast<int8_t>(nonZeroDeltas[1].delta);
                }
            } else {
                fx.nDelta = 255u;
                fx.d0sOrOff = static_cast<uint32_t>(netDeltas.size());
                fx.d1sOrCnt = static_cast<uint32_t>(cnt);
                netDeltas.insert(netDeltas.end(), nonZeroDeltas.begin(), nonZeroDeltas.end());
            }
            // Encode reactant multiplicity mode for non-AbsoluteFlux reactions (both MA and functional!)
            if ((fx.flags & kBatchRxnFlagAbsoluteFlux) == 0u) {
                uint8_t mode = 0u;
                if (nR == 0u) {
                    mode = 1u;
                } else if (nR == 1u && fx.off0 == 0.0f) {
                    mode = 2u;
                } else if (nR == 2u && fx.off0 == 0.0f && fx.off1 == 0.0f) {
                    mode = 3u;
                } else if (nR == 2u && fx.r0 == fx.r1 && fx.off0 == 0.0f && fx.off1 == 1.0f) {
                    mode = 4u;
                }
                fx.flags = static_cast<uint8_t>((fx.flags & 3u) | (mode << 2u));
            }
            fastRxns[r] = fx;
        }

        // Deduplicate adjacency lists
        for (auto& vec : speciesToRxns) {
            std::sort(vec.begin(), vec.end());
            vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
        }
        for (auto& vec : obsToRxns) {
            std::sort(vec.begin(), vec.end());
            vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
        }

        // Verify whether all active observable weights are exact integers for drift-free float32 updates.
        exactIntObsWeights = flatNet.hasFunctional;
        if (exactIntObsWeights) {
            for (uint32_t g = 0; g < flatNet.numObservables; ++g) {
                if (obsToRxns[g].empty()) continue;
                for (uint32_t i = flatNet.obsOffsets[g]; i < flatNet.obsOffsets[g + 1]; ++i) {
                    const float w = flatNet.obsWeights[i];
                    if (!std::isfinite(w) || std::floor(w) != w || std::abs(w) > 16777216.0f) {
                        exactIntObsWeights = false;
                        break;
                    }
                }
                if (!exactIntObsWeights) break;
            }
        }

        // Build sorted reaction -> dependent reactions CSR & exact incremental rxnObsDelta CSR
        std::vector<uint32_t> depOffsets;
        std::vector<uint32_t> depRxns;
        std::vector<uint32_t> rxnObsDeltaOffsets;
        std::vector<HostRxnObsDelta> rxnObsDeltas;
        depOffsets.reserve(flatNet.numReactions + 1);
        depOffsets.push_back(0u);
        rxnObsDeltaOffsets.reserve(flatNet.numReactions + 1);
        rxnObsDeltaOffsets.push_back(0u);
        std::vector<uint32_t> depsScratch;
        std::vector<std::pair<uint32_t, double>> obsDeltaScratch;

        for (uint32_t r = 0; r < flatNet.numReactions; ++r) {
            depsScratch.clear();
            obsDeltaScratch.clear();
            std::vector<HostNetDelta> rxnDeltas;
            if (fastRxns[r].nDelta <= 2u) {
                if (fastRxns[r].nDelta >= 1u) rxnDeltas.push_back(HostNetDelta{fastRxns[r].d0sOrOff, fastRxns[r].d0v});
                if (fastRxns[r].nDelta == 2u) rxnDeltas.push_back(HostNetDelta{fastRxns[r].d1sOrCnt, fastRxns[r].d1v});
            } else {
                for (uint32_t i = 0; i < fastRxns[r].d1sOrCnt; ++i) {
                    rxnDeltas.push_back(netDeltas[fastRxns[r].d0sOrOff + i]);
                }
            }
            for (const auto& nd : rxnDeltas) {
                const uint32_t s = nd.species;
                const int32_t d = nd.delta;
                if (s < flatNet.numSpecies) {
                    const auto& sr = speciesToRxns[s];
                    depsScratch.insert(depsScratch.end(), sr.begin(), sr.end());
                    if (flatNet.hasFunctional) {
                        for (const auto& gw : speciesToObs[s]) {
                            const double add = gw.second * static_cast<double>(d);
                            bool found = false;
                            for (auto& od : obsDeltaScratch) {
                                if (od.first == gw.first) {
                                    od.second += add;
                                    found = true;
                                    break;
                                }
                            }
                            if (!found) obsDeltaScratch.emplace_back(gw.first, add);
                        }
                    }
                }
            }
            if (flatNet.hasFunctional) {
                for (const auto& od : obsDeltaScratch) {
                    if (od.second != 0.0 && od.first < flatNet.numObservables) {
                        const auto& orx = obsToRxns[od.first];
                        if (!orx.empty()) {
                            depsScratch.insert(depsScratch.end(), orx.begin(), orx.end());
                            if (exactIntObsWeights) {
                                rxnObsDeltas.push_back(HostRxnObsDelta{od.first, static_cast<int32_t>(std::llround(od.second))});
                            }
                        }
                    }
                }
            }
            rxnObsDeltaOffsets.push_back(static_cast<uint32_t>(rxnObsDeltas.size()));
            std::sort(depsScratch.begin(), depsScratch.end());
            depsScratch.erase(std::unique(depsScratch.begin(), depsScratch.end()), depsScratch.end());
            depRxns.insert(depRxns.end(), depsScratch.begin(), depsScratch.end());
            depOffsets.push_back(static_cast<uint32_t>(depRxns.size()));
        }

        @autoreleasepool {
            auto makeBuf = [&](const void* data, std::size_t bytes) -> ObjCOwned<id<MTLBuffer>> {
                if (bytes == 0 || data == nullptr) {
                    staticMemoryBytes += sizeof(uint32_t);
                    return ObjCOwned<id<MTLBuffer>>(
                        [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared]);
                }
                staticMemoryBytes += bytes;
                return ObjCOwned<id<MTLBuffer>>(
                    [device newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared]);
            };

            // Host-side peephole optimizer for straight-line VM programs:
            // constant folding + integer-power strength reduction (x^2 -> op 26, x^3 -> op 27).
            std::vector<uint32_t> vmOffsets(flatNet.numReactions, 0u);
            std::vector<uint32_t> vmLens(flatNet.numReactions, 0u);
            std::vector<BatchVmInstr> optVmCode;
            optVmCode.reserve(flatNet.vmCode.size());
            constexpr uint8_t kVmSquare = 26u;
            constexpr uint8_t kVmCube = 27u;

            for (uint32_t r = 0; r < flatNet.numReactions; ++r) {
                const uint32_t origOff = (r < flatNet.rxnVmOffsets.size()) ? flatNet.rxnVmOffsets[r] : 0u;
                const uint32_t origLen = (r < flatNet.rxnVmLens.size()) ? flatNet.rxnVmLens[r] : 0u;
                if (origLen == 0u || origOff + origLen > flatNet.vmCode.size()) continue;
                bool hasJump = false;
                for (uint32_t pc = 0; pc < origLen; ++pc) {
                    const uint8_t op = flatNet.vmCode[origOff + pc].op;
                    if (op == kBatchVmJumpIfZero || op == kBatchVmJump) {
                        hasJump = true;
                        break;
                    }
                }
                vmOffsets[r] = static_cast<uint32_t>(optVmCode.size());
                if (hasJump) {
                    for (uint32_t pc = 0; pc < origLen; ++pc) {
                        optVmCode.push_back(flatNet.vmCode[origOff + pc]);
                    }
                    vmLens[r] = origLen;
                    continue;
                }
                std::vector<BatchVmInstr> prog;
                prog.reserve(origLen);
                for (uint32_t pc = 0; pc < origLen; ++pc) {
                    const BatchVmInstr ins = flatNet.vmCode[origOff + pc];
                    const uint8_t op = ins.op;
                    if (op == kBatchVmPow && !prog.empty() && prog.back().op == kBatchVmConst) {
                        const float expVal = prog.back().value;
                        if (prog.size() >= 2 && prog[prog.size() - 2].op == kBatchVmConst) {
                            const float baseVal = prog[prog.size() - 2].value;
                            float res = 0.0f;
                            if (baseVal < 0.0f) {
                                float rb = std::rint(expVal);
                                if (expVal == rb) {
                                    float mag = std::pow(-baseVal, expVal);
                                    bool isOdd = (std::fabs(rb) < 16777216.0f) && ((static_cast<long long>(rb) & 1LL) != 0LL);
                                    res = isOdd ? -mag : mag;
                                } else {
                                    res = std::pow(baseVal, expVal);
                                }
                            } else {
                                res = std::pow(baseVal, expVal);
                            }
                            if (std::isfinite(res)) {
                                prog.pop_back();
                                prog.back().value = res;
                                continue;
                            }
                        } else if (expVal == 2.0f) {
                            prog.back().op = kVmSquare;
                            prog.back().index = 0u;
                            prog.back().value = 0.0f;
                            continue;
                        } else if (expVal == 3.0f) {
                            prog.back().op = kVmCube;
                            prog.back().index = 0u;
                            prog.back().value = 0.0f;
                            continue;
                        } else if (expVal == 0.5f) {
                            prog.back().op = kBatchVmSqrt;
                            prog.back().index = 0u;
                            prog.back().value = 0.0f;
                            continue;
                        }
                    }
                    if ((op == kBatchVmAdd || op == kBatchVmSub || op == kBatchVmMul || op == kBatchVmDiv) &&
                        prog.size() >= 2 &&
                        prog[prog.size() - 1].op == kBatchVmConst &&
                        prog[prog.size() - 2].op == kBatchVmConst) {
                        const float a = prog[prog.size() - 2].value;
                        const float b = prog[prog.size() - 1].value;
                        float res = 0.0f;
                        bool canFold = true;
                        if (op == kBatchVmAdd) res = a + b;
                        else if (op == kBatchVmSub) res = a - b;
                        else if (op == kBatchVmMul) res = a * b;
                        else if (op == kBatchVmDiv) {
                            if (b == 0.0f) canFold = false;
                            else res = a / b;
                        }
                        if (canFold && std::isfinite(res)) {
                            prog.pop_back();
                            prog.back().value = res;
                            continue;
                        }
                    }
                    if ((op == kBatchVmNeg || op == kBatchVmExp || op == kBatchVmLog ||
                         op == kBatchVmSqrt || op == kBatchVmAbs) &&
                        !prog.empty() && prog.back().op == kBatchVmConst) {
                        const float a = prog.back().value;
                        float res = a;
                        if (op == kBatchVmNeg) res = -a;
                        else if (op == kBatchVmExp) res = std::exp(a);
                        else if (op == kBatchVmLog) res = std::log(a);
                        else if (op == kBatchVmSqrt) res = std::sqrt(a);
                        else if (op == kBatchVmAbs) res = std::fabs(a);
                        if (std::isfinite(res)) {
                            prog.back().value = res;
                            continue;
                        }
                    }
                    prog.push_back(ins);
                }
                optVmCode.insert(optVmCode.end(), prog.begin(), prog.end());
                vmLens[r] = static_cast<uint32_t>(prog.size());
            }

            // Recognize closed-form Michaelis-Menten / Sat / Hill-2 patterns in straight-line VM code
            std::vector<HostFastFuncSpec> fastFuncs(flatNet.numReactions);
            auto isVar = [](const BatchVmInstr& ins) {
                return ins.op == kBatchVmObservable || ins.op == kBatchVmSpeciesCount;
            };
            auto sameVar = [](const BatchVmInstr& a, const BatchVmInstr& b) {
                return a.op == b.op && a.index == b.index && a.value == b.value;
            };
            for (uint32_t r = 0; r < flatNet.numReactions; ++r) {
                const uint32_t off = vmOffsets[r];
                const uint32_t len = vmLens[r];
                if (len == 0u || off + len > optVmCode.size()) continue;
                const BatchVmInstr* p = optVmCode.data() + off;
                HostFastFuncSpec ff;
                // Pattern 1a: CONST c0, CONST c1, VAR x, ADD, DIV => c0 / (c1 + x)
                if (len == 5u && p[0].op == kBatchVmConst && p[1].op == kBatchVmConst &&
                    isVar(p[2]) && p[3].op == kBatchVmAdd && p[4].op == kBatchVmDiv) {
                    ff.kind = 1u; ff.c0 = p[0].value; ff.c1 = p[1].value;
                    ff.argKind = (p[2].op == kBatchVmObservable) ? 0u : 1u;
                    ff.argIdx = p[2].index; ff.argOff = p[2].value;
                }
                // Pattern 1b: CONST c0, VAR x, CONST c1, ADD, DIV => c0 / (x + c1)
                else if (len == 5u && p[0].op == kBatchVmConst && isVar(p[1]) &&
                         p[2].op == kBatchVmConst && p[3].op == kBatchVmAdd && p[4].op == kBatchVmDiv) {
                    ff.kind = 1u; ff.c0 = p[0].value; ff.c1 = p[2].value;
                    ff.argKind = (p[1].op == kBatchVmObservable) ? 0u : 1u;
                    ff.argIdx = p[1].index; ff.argOff = p[1].value;
                }
                // Pattern 2: CONST c0, VAR x, MUL, CONST c1, VAR x, ADD, DIV => c0 * x / (c1 + x)
                else if (len == 7u && p[0].op == kBatchVmConst && isVar(p[1]) && p[2].op == kBatchVmMul &&
                         ((p[3].op == kBatchVmConst && sameVar(p[4], p[1])) ||
                          (sameVar(p[3], p[1]) && p[4].op == kBatchVmConst)) &&
                         p[5].op == kBatchVmAdd && p[6].op == kBatchVmDiv) {
                    ff.kind = 2u; ff.c0 = p[0].value;
                    ff.c1 = (p[3].op == kBatchVmConst) ? p[3].value : p[4].value;
                    ff.argKind = (p[1].op == kBatchVmObservable) ? 0u : 1u;
                    ff.argIdx = p[1].index; ff.argOff = p[1].value;
                }
                // Pattern 3a: CONST c1, VAR x, SQ, MUL, CONST c2, VAR x, SQ, ADD, DIV => c1 * x^2 / (c2 + x^2)
                else if (len == 9u && p[0].op == kBatchVmConst && isVar(p[1]) && p[2].op == kVmSquare &&
                         p[3].op == kBatchVmMul && p[4].op == kBatchVmConst &&
                         sameVar(p[5], p[1]) && p[6].op == kVmSquare &&
                         p[7].op == kBatchVmAdd && p[8].op == kBatchVmDiv) {
                    ff.kind = 3u; ff.c0 = 0.0f; ff.c1 = p[0].value; ff.c2 = p[4].value;
                    ff.argKind = (p[1].op == kBatchVmObservable) ? 0u : 1u;
                    ff.argIdx = p[1].index; ff.argOff = p[1].value;
                }
                // Pattern 3b: CONST c0, CONST c1, VAR x, SQ, MUL, CONST c2, VAR x, SQ, ADD, DIV, ADD
                else if (len == 11u && p[0].op == kBatchVmConst && p[1].op == kBatchVmConst &&
                         isVar(p[2]) && p[3].op == kVmSquare && p[4].op == kBatchVmMul &&
                         p[5].op == kBatchVmConst && sameVar(p[6], p[2]) && p[7].op == kVmSquare &&
                         p[8].op == kBatchVmAdd && p[9].op == kBatchVmDiv && p[10].op == kBatchVmAdd) {
                    ff.kind = 3u; ff.c0 = p[0].value; ff.c1 = p[1].value; ff.c2 = p[5].value;
                    ff.argKind = (p[2].op == kBatchVmObservable) ? 0u : 1u;
                    ff.argIdx = p[2].index; ff.argOff = p[2].value;
                }
                // Pattern 4: Sat(kcat, Km) 15-instruction template:
                // (CONST Km, VAR x, ADD, CONST 0, NEQ, JZ 14, CONST kcat, VAR x, CONST Km, VAR x, ADD, DIV, MUL, JMP 15, CONST 0)
                else if (len == 15u &&
                         p[0].op == kBatchVmConst && isVar(p[1]) && p[2].op == kBatchVmAdd &&
                         p[3].op == kBatchVmConst && p[3].value == 0.0f && p[4].op == kBatchVmNotEqual &&
                         p[5].op == kBatchVmJumpIfZero && p[5].index == 14u &&
                         p[6].op == kBatchVmConst && sameVar(p[7], p[1]) &&
                         p[8].op == kBatchVmConst && p[8].value == p[0].value && sameVar(p[9], p[1]) &&
                         p[10].op == kBatchVmAdd && p[11].op == kBatchVmDiv && p[12].op == kBatchVmMul &&
                         p[13].op == kBatchVmJump && p[13].index == 15u &&
                         p[14].op == kBatchVmConst && p[14].value == 0.0f) {
                    ff.kind = 4u; ff.c0 = p[6].value; ff.c1 = p[0].value;
                    ff.argKind = (p[1].op == kBatchVmObservable) ? 0u : 1u;
                    ff.argIdx = p[1].index; ff.argOff = p[1].value;
                }
                // Pattern 5/6: Hill(Vmax, Kh, n) 109-instruction template (with Kh > 0, n != 0):
                else if (len == 109u &&
                         isVar(p[0]) && p[1].op == kBatchVmConst && p[1].value == 0.0f &&
                         p[2].op == kBatchVmLessEq && p[3].op == kBatchVmJumpIfZero && p[3].index == 6u &&
                         p[4].op == kBatchVmConst && p[4].value == 0.0f &&
                         p[5].op == kBatchVmJump && p[5].index == 109u &&
                         p[6].op == kBatchVmConst && p[6].value > 0.0f &&
                         p[7].op == kBatchVmConst && p[7].value == 0.0f &&
                         p[8].op == kBatchVmGreater && p[9].op == kBatchVmJumpIfZero && p[9].index == 64u &&
                         p[10].op == kBatchVmConst && p[10].value != 0.0f &&
                         p[14].op == kBatchVmConst && p[28].op == kBatchVmConst && p[28].value == p[14].value &&
                         p[18].op == kBatchVmConst && p[18].value == p[10].value &&
                         sameVar(p[19], p[0]) && p[20].op == kBatchVmLog &&
                         p[21].op == kBatchVmConst && p[21].value == p[6].value && p[22].op == kBatchVmLog &&
                         p[23].op == kBatchVmSub && p[24].op == kBatchVmMul &&
                         p[29].op == kBatchVmConst && p[29].value == 1.0f &&
                         p[37].op == kBatchVmNeg && p[38].op == kBatchVmExp &&
                         p[39].op == kBatchVmAdd && p[40].op == kBatchVmDiv &&
                         p[41].op == kBatchVmJump && p[41].index == 109u) {
                    const float vmax = p[14].value;
                    const float kh = p[6].value;
                    const float nh = p[10].value;
                    ff.argKind = (p[0].op == kBatchVmObservable) ? 0u : 1u;
                    ff.argIdx = p[0].index; ff.argOff = p[0].value;
                    if (nh == 2.0f && kh <= 1e18f) {
                        ff.kind = 5u; ff.c0 = vmax; ff.c1 = kh * kh;
                    } else if (nh == 1.0f) {
                        ff.kind = 4u; ff.c0 = vmax; ff.c1 = kh;
                    } else {
                        ff.kind = 6u; ff.c0 = vmax; ff.c1 = nh; ff.c2 = std::log(kh);
                    }
                }
                fastFuncs[r] = ff;
            }

            bufFastRxns = makeBuf(fastRxns.data(), fastRxns.size() * sizeof(HostFastRxn));
            bufNetDeltas = makeBuf(netDeltas.data(), netDeltas.size() * sizeof(HostNetDelta));
            bufDepOffsets = makeBuf(depOffsets.data(), depOffsets.size() * sizeof(uint32_t));
            bufDepRxns = makeBuf(depRxns.data(), depRxns.size() * sizeof(uint32_t));
            bufRxnObsDeltaOffsets = makeBuf(rxnObsDeltaOffsets.data(), rxnObsDeltaOffsets.size() * sizeof(uint32_t));
            bufRxnObsDeltas = makeBuf(rxnObsDeltas.data(), rxnObsDeltas.size() * sizeof(HostRxnObsDelta));
            bufRxnVmOffsets = makeBuf(vmOffsets.data(), vmOffsets.size() * sizeof(uint32_t));
            bufRxnVmLens = makeBuf(vmLens.data(), vmLens.size() * sizeof(uint32_t));
            bufVmCode = makeBuf(optVmCode.data(), optVmCode.size() * sizeof(BatchVmInstr));
            bufFastFuncs = makeBuf(fastFuncs.data(), fastFuncs.size() * sizeof(HostFastFuncSpec));
            bufReactantOffsets = makeBuf(flatNet.reactantOffsets.data(), flatNet.reactantOffsets.size() * sizeof(uint32_t));
            bufReactantSpecies = makeBuf(flatNet.reactantSpecies.data(), flatNet.reactantSpecies.size() * sizeof(uint32_t));
            bufReactantStoichOffsets = makeBuf(flatNet.reactantStoichOffsets.data(), flatNet.reactantStoichOffsets.size() * sizeof(float));
            bufObsOffsets = makeBuf(flatNet.obsOffsets.data(), flatNet.obsOffsets.size() * sizeof(uint32_t));
            bufObsSpecies = makeBuf(flatNet.obsSpecies.data(), flatNet.obsSpecies.size() * sizeof(uint32_t));
            bufObsWeights = makeBuf(flatNet.obsWeights.data(), flatNet.obsWeights.size() * sizeof(float));
            bufInitialSpecies = makeBuf(flatNet.initialSpecies.data(), flatNet.initialSpecies.size() * sizeof(int32_t));
        }
        const auto t1 = std::chrono::high_resolution_clock::now();
        modelPrepTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
};

class MetalSsaBackend final : public GpuSsaBackend {
public:
    explicit MetalSsaBackend(const FlattenedReactionNetwork& net)
        : impl_(std::make_unique<MetalSimulatorImpl>(net)), net_(net) {}

    const char* name() const noexcept override { return "metal"; }

    BatchSsaMetrics simulate(const FlattenedReactionNetwork& net,
                             const BatchSsaOptions& options) override {
        if (&net != &net_) {
            throw std::runtime_error(
                "Metal backend: simulate() was given a different network than the "
                "one this backend was constructed with");
        }
        return run(options);
    }

private:
    BatchSsaMetrics run(const BatchSsaOptions& options);

    std::unique_ptr<MetalSimulatorImpl> impl_;
    const FlattenedReactionNetwork& net_;
};

BatchSsaMetrics MetalSsaBackend::run(const BatchSsaOptions& options) {
    if (options.batchSize == 0 || options.batchSize > UINT32_MAX) {
        throw std::runtime_error("Metal backend: batch_size must be in [1, UINT32_MAX]");
    }
    if (options.nSteps <= 0 || static_cast<uint64_t>(options.nSteps) + 1 > UINT32_MAX) {
        throw std::runtime_error("Metal backend: n_steps must be positive and within uint32 range");
    }
    if (!std::isfinite(options.tStart) || !std::isfinite(options.tEnd) ||
        options.tEnd < options.tStart) {
        throw std::runtime_error(
            "Metal backend: simulation interval must be finite with tEnd >= tStart");
    }
    if (options.maxSimSteps > UINT32_MAX) {
        throw std::runtime_error("Metal backend: max_sim_steps exceeds uint32 range");
    }

    const auto tStartTotal = std::chrono::high_resolution_clock::now();

    const double duration = options.tEnd - options.tStart;
    const float durationF32 = static_cast<float>(duration);
    if (duration > 0.0 && (!std::isfinite(durationF32) || durationF32 <= 0.0f)) {
        throw std::runtime_error(
            "Metal backend: simulation duration outside float32 normal range; falling back to CPU");
    }

    // Host pre-check: guard against extreme initial propensity dynamic range
    // exceeding float32 / 24-bit RNG selection resolution (> 1e5), and fail
    // closed to CPU when functional VM rates operate on populations > 2^24.
    {
        if (impl_->flatNet.hasFunctional) {
            constexpr int32_t kMaxExactFloat32Int = 16777216;
            for (uint32_t s = 0; s < impl_->flatNet.numSpecies; ++s) {
                if (impl_->flatNet.initialSpecies[s] > kMaxExactFloat32Int ||
                    impl_->flatNet.initialSpecies[s] < -kMaxExactFloat32Int) {
                    throw std::runtime_error(
                        "Metal backend: functional rate with species count exceeding float32 "
                        "exact integer range (2^24); falling back to CPU");
                }
            }
            for (uint32_t g = 0; g < impl_->flatNet.numObservables; ++g) {
                double obsVal = 0.0;
                for (uint32_t i = impl_->flatNet.obsOffsets[g];
                     i < impl_->flatNet.obsOffsets[g + 1]; ++i) {
                    obsVal += static_cast<double>(impl_->flatNet.obsWeights[i]) *
                              static_cast<double>(impl_->flatNet.initialSpecies[impl_->flatNet.obsSpecies[i]]);
                }
                if (!std::isfinite(obsVal) || std::abs(obsVal) > 16777216.0) {
                    throw std::runtime_error(
                        "Metal backend: functional rate with observable value exceeding float32 "
                        "exact integer range (2^24); falling back to CPU");
                }
            }
        }
        double initSumProp = 0.0;
        double initMinPosProp = std::numeric_limits<double>::infinity();
        for (uint32_t r = 0; r < impl_->flatNet.numReactions; ++r) {
            const uint8_t flags = (r < impl_->flatNet.reactionFlags.size())
                ? impl_->flatNet.reactionFlags[r] : 0u;
            if ((flags & kBatchRxnFlagFunctional) != 0u) continue;
            double prop = static_cast<double>(impl_->flatNet.rateConstants[r]);
            const uint32_t rStart = impl_->flatNet.reactantOffsets[r];
            const uint32_t rEnd = impl_->flatNet.reactantOffsets[r + 1];
            if ((flags & kBatchRxnFlagAbsoluteFlux) != 0u) {
                for (uint32_t i = rStart; i < rEnd; ++i) {
                    const double pop = static_cast<double>(
                        impl_->flatNet.initialSpecies[impl_->flatNet.reactantSpecies[i]]);
                    if (pop <= static_cast<double>(impl_->flatNet.reactantStoichOffsets[i])) {
                        prop = 0.0;
                        break;
                    }
                }
            } else {
                for (uint32_t i = rStart; i < rEnd; ++i) {
                    const double pop = static_cast<double>(
                        impl_->flatNet.initialSpecies[impl_->flatNet.reactantSpecies[i]]);
                    const double eff = std::max(
                        0.0, pop - static_cast<double>(impl_->flatNet.reactantStoichOffsets[i]));
                    prop *= eff;
                }
            }
            if (!std::isfinite(prop)) {
                throw std::runtime_error(
                    "Metal backend: initial propensity overflows float32; falling back to CPU");
            }
            if (prop > 0.0) {
                initSumProp += prop;
                if (prop < initMinPosProp) initMinPosProp = prop;
            }
        }
        if (!std::isfinite(initSumProp) ||
            (initMinPosProp < std::numeric_limits<double>::infinity() &&
             initSumProp > initMinPosProp * 1e5)) {
            throw std::runtime_error(
                "Metal backend: propensity dynamic range exceeds float32 resolution; falling back to CPU");
        }
    }

    uint64_t effectiveSeed = options.baseSeed;
    if (effectiveSeed == 0) {
        std::random_device rd;
        effectiveSeed = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
        if (effectiveSeed == 0) effectiveSeed = 1ULL;
    }

    BatchSsaMetrics metrics;
    metrics.batchSize = options.batchSize;
    metrics.modelPrepTimeMs = impl_->modelPrepTimeMs;
    metrics.observableNames = impl_->flatNet.observableNames;

    const uint32_t numPoints = static_cast<uint32_t>(options.nSteps) + 1;
    const uint32_t numSpecies = impl_->flatNet.numSpecies;
    const uint32_t numObs = impl_->flatNet.numObservables;
    const uint32_t batchSize = static_cast<uint32_t>(options.batchSize);

    // Shift GPU clock to relative elapsed time [0, duration] while keeping
    // double-precision absolute output timestamps on the host.
    std::vector<float> h_outputTimes = detail::batchOutputTimes(options);
    metrics.timePoints = h_outputTimes;
    metrics.timePointsDouble.resize(numPoints);
    std::vector<float> h_relOutputTimes(numPoints, 0.0f);
    const double stepDouble = (options.nSteps > 0)
        ? (duration / static_cast<double>(options.nSteps))
        : 0.0;
    for (uint32_t i = 0; i < numPoints; ++i) {
        const double rel = static_cast<double>(i) * stepDouble;
        metrics.timePointsDouble[i] = options.tStart + rel;
        h_relOutputTimes[i] = static_cast<float>(rel);
        if (duration > 0.0 && i > 0 && h_relOutputTimes[i] <= h_relOutputTimes[i - 1]) {
            throw std::runtime_error(
                "Metal backend: output time step underflows float32 resolution; falling back to CPU");
        }
    }

    GpuSimParams params;
    params.numSpecies = numSpecies;
    params.numReactions = impl_->flatNet.numReactions;
    params.numObservables = numObs;
    params.numOutputPoints = numPoints;
    params.batchSize = batchSize;
    params.maxSimSteps = static_cast<uint32_t>(options.maxSimSteps);
    params.tStart = 0.0f;
    params.tEnd = durationF32;
    params.baseSeed = effectiveSeed;
    params.hasFunctional = impl_->flatNet.hasFunctional
        ? (1u | (impl_->exactIntObsWeights ? 2u : 0u))
        : 0u;
    params.maxSimStepsSpecified = options.maxSimStepsSpecified ? 1u : 0u;

    const uint32_t numReactions = impl_->flatNet.numReactions;
    const bool useSmallMa = (!impl_->flatNet.hasFunctional && numSpecies <= 8u && numReactions <= 8u);
    const bool useMedMa = (!impl_->flatNet.hasFunctional && !useSmallMa && numSpecies <= 64u);
    const bool useLargeMa = (!impl_->flatNet.hasFunctional && numSpecies > 64u);
    const uint32_t numL1 = useSmallMa ? 0u : ((numReactions + 7u) >> 3u);
    const uint32_t numL2 = useSmallMa ? 0u : ((numL1 + 7u) >> 3u);

    const std::size_t stateBytes = checkedBufferBytes(batchSize, numSpecies * sizeof(int32_t));
    const std::size_t propBytes = useSmallMa ? 0u : checkedBufferBytes(batchSize, numReactions * sizeof(float));
    const std::size_t l1Bytes = useSmallMa ? 0u : checkedBufferBytes(batchSize, numL1 * sizeof(HostBlockMeta));
    const std::size_t l2Bytes = useSmallMa ? 0u : checkedBufferBytes(batchSize, numL2 * sizeof(HostBlockMeta));
    const std::size_t devObsBytes = (impl_->flatNet.hasFunctional && (numObs > 64u || numSpecies > 64u))
        ? checkedBufferBytes(batchSize, numObs * sizeof(float))
        : 0u;
    const std::size_t speciesBytes = checkedBufferBytes(
        checkedBufferBytes(batchSize, numPoints), numSpecies * sizeof(int32_t));
    const std::size_t eventBytes = batchSize * sizeof(uint32_t);
    const std::size_t errorBytes = batchSize * sizeof(uint32_t);
    const std::size_t timesBytes = numPoints * sizeof(float);

    metrics.memoryUsageBytes = impl_->staticMemoryBytes + stateBytes + propBytes + l1Bytes + l2Bytes + devObsBytes +
        speciesBytes + eventBytes + errorBytes + timesBytes;

    // Host -> Device Transfer (using reusable scratch pool to avoid per-run VM page faults)
    std::lock_guard<std::mutex> scratchLock(impl_->scratchMutex);
    const auto tStartH2D = std::chrono::high_resolution_clock::now();

    id<MTLBuffer> bufParams = nil;
    id<MTLBuffer> bufOutputTimes = nil;
    id<MTLBuffer> bufStates = nil;
    id<MTLBuffer> bufProps = nil;
    id<MTLBuffer> bufL1 = nil;
    id<MTLBuffer> bufL2 = nil;
    id<MTLBuffer> bufDevObs = nil;
    id<MTLBuffer> bufEventCounts = nil;
    id<MTLBuffer> bufSpeciesHistory = nil;
    id<MTLBuffer> bufErrorFlags = nil;

    @autoreleasepool {
        if (!impl_->scParams) {
            impl_->scParams.reset([impl_->device newBufferWithLength:sizeof(GpuSimParams) options:MTLResourceStorageModeShared]);
            if (!impl_->scParams) throw std::runtime_error("Metal backend: failed to allocate params buffer");
        }
        bufParams = impl_->scParams.get();
        std::memcpy([bufParams contents], &params, sizeof(GpuSimParams));

        bufOutputTimes = impl_->ensureScratch(impl_->scOutputTimes, impl_->capOutputTimes, timesBytes, MTLResourceStorageModeShared);
        std::memcpy([bufOutputTimes contents], h_relOutputTimes.data(), timesBytes);

        bufStates = impl_->ensureScratch(impl_->scStates, impl_->capStates, stateBytes, MTLResourceStorageModeShared);
        if (!useSmallMa) {
            bufProps = impl_->ensureScratch(impl_->scProps, impl_->capProps, propBytes, MTLResourceStorageModePrivate);
            bufL1 = impl_->ensureScratch(impl_->scL1, impl_->capL1, l1Bytes, MTLResourceStorageModePrivate);
            bufL2 = impl_->ensureScratch(impl_->scL2, impl_->capL2, l2Bytes, MTLResourceStorageModePrivate);
        }
        if (impl_->flatNet.hasFunctional) {
            bufDevObs = impl_->ensureScratch(impl_->scDevObs, impl_->capDevObs, devObsBytes, MTLResourceStorageModePrivate);
        }
        bufEventCounts = impl_->ensureScratch(impl_->scEventCounts, impl_->capEventCounts, eventBytes, MTLResourceStorageModeShared);
        bufSpeciesHistory = impl_->ensureScratch(impl_->scSpeciesHist, impl_->capSpeciesHist, speciesBytes, MTLResourceStorageModeShared);
        bufErrorFlags = impl_->ensureScratch(impl_->scErrorFlags, impl_->capErrorFlags, errorBytes, MTLResourceStorageModeShared);
    }
    std::memset([bufErrorFlags contents], 0, errorBytes);

    const auto tEndH2D = std::chrono::high_resolution_clock::now();
    metrics.hostToDeviceTransferMs =
        std::chrono::duration<double, std::milli>(tEndH2D - tStartH2D).count();

    // GPU Simulation Execution
    const auto tStartSim = std::chrono::high_resolution_clock::now();

    @autoreleasepool {
        id<MTLCommandBuffer> cmdBuf = [impl_->commandQueue commandBuffer];
        if (!cmdBuf) {
            throw std::runtime_error("Metal backend: failed to create command buffer");
        }
        id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];
        if (!enc) {
            throw std::runtime_error("Metal backend: failed to create compute encoder");
        }

        id<MTLComputePipelineState> activePso =
            (numSpecies <= 64u && numObs <= 64u) ? impl_->psoFuncReg : impl_->psoFuncLarge;
        if (useSmallMa) {
            activePso = impl_->psoSmallMa;
            [enc setComputePipelineState:activePso];
            [enc setBuffer:bufParams offset:0 atIndex:0];
            [enc setBuffer:impl_->bufFastRxns.get() offset:0 atIndex:1];
            [enc setBuffer:impl_->bufNetDeltas.get() offset:0 atIndex:2];
            [enc setBuffer:impl_->bufDepOffsets.get() offset:0 atIndex:3];
            [enc setBuffer:impl_->bufDepRxns.get() offset:0 atIndex:4];
            [enc setBuffer:impl_->bufReactantOffsets.get() offset:0 atIndex:5];
            [enc setBuffer:impl_->bufReactantSpecies.get() offset:0 atIndex:6];
            [enc setBuffer:impl_->bufReactantStoichOffsets.get() offset:0 atIndex:7];
            [enc setBuffer:bufOutputTimes offset:0 atIndex:8];
            [enc setBuffer:impl_->bufInitialSpecies.get() offset:0 atIndex:9];
            [enc setBuffer:bufStates offset:0 atIndex:10];
            [enc setBuffer:bufEventCounts offset:0 atIndex:11];
            [enc setBuffer:bufSpeciesHistory offset:0 atIndex:12];
            [enc setBuffer:bufErrorFlags offset:0 atIndex:13];
        } else if (useMedMa || useLargeMa) {
            activePso = useMedMa ? impl_->psoMedMa : impl_->psoLargeMa;
            [enc setComputePipelineState:activePso];
            [enc setBuffer:bufParams offset:0 atIndex:0];
            [enc setBuffer:impl_->bufFastRxns.get() offset:0 atIndex:1];
            [enc setBuffer:impl_->bufNetDeltas.get() offset:0 atIndex:2];
            [enc setBuffer:impl_->bufDepOffsets.get() offset:0 atIndex:3];
            [enc setBuffer:impl_->bufDepRxns.get() offset:0 atIndex:4];
            [enc setBuffer:impl_->bufReactantOffsets.get() offset:0 atIndex:5];
            [enc setBuffer:impl_->bufReactantSpecies.get() offset:0 atIndex:6];
            [enc setBuffer:impl_->bufReactantStoichOffsets.get() offset:0 atIndex:7];
            [enc setBuffer:bufOutputTimes offset:0 atIndex:8];
            [enc setBuffer:impl_->bufInitialSpecies.get() offset:0 atIndex:9];
            [enc setBuffer:bufStates offset:0 atIndex:10];
            [enc setBuffer:bufProps offset:0 atIndex:11];
            [enc setBuffer:bufL1 offset:0 atIndex:12];
            [enc setBuffer:bufL2 offset:0 atIndex:13];
            [enc setBuffer:bufEventCounts offset:0 atIndex:14];
            [enc setBuffer:bufSpeciesHistory offset:0 atIndex:15];
            [enc setBuffer:bufErrorFlags offset:0 atIndex:16];
        } else {
            activePso = (numSpecies <= 64u && numObs <= 64u) ? impl_->psoFuncReg : impl_->psoFuncLarge;
            [enc setComputePipelineState:activePso];
            [enc setBuffer:bufParams offset:0 atIndex:0];
            [enc setBuffer:impl_->bufFastRxns.get() offset:0 atIndex:1];
            [enc setBuffer:impl_->bufNetDeltas.get() offset:0 atIndex:2];
            [enc setBuffer:impl_->bufDepOffsets.get() offset:0 atIndex:3];
            [enc setBuffer:impl_->bufDepRxns.get() offset:0 atIndex:4];
            [enc setBuffer:impl_->bufRxnObsDeltaOffsets.get() offset:0 atIndex:5];
            [enc setBuffer:impl_->bufRxnObsDeltas.get() offset:0 atIndex:6];
            [enc setBuffer:impl_->bufReactantOffsets.get() offset:0 atIndex:7];
            [enc setBuffer:impl_->bufReactantSpecies.get() offset:0 atIndex:8];
            [enc setBuffer:impl_->bufReactantStoichOffsets.get() offset:0 atIndex:9];
            [enc setBuffer:impl_->bufObsOffsets.get() offset:0 atIndex:10];
            [enc setBuffer:impl_->bufObsSpecies.get() offset:0 atIndex:11];
            [enc setBuffer:impl_->bufObsWeights.get() offset:0 atIndex:12];
            [enc setBuffer:bufOutputTimes offset:0 atIndex:13];
            [enc setBuffer:impl_->bufInitialSpecies.get() offset:0 atIndex:14];
            [enc setBuffer:bufStates offset:0 atIndex:15];
            [enc setBuffer:bufProps offset:0 atIndex:16];
            [enc setBuffer:bufL1 offset:0 atIndex:17];
            [enc setBuffer:bufL2 offset:0 atIndex:18];
            [enc setBuffer:bufDevObs offset:0 atIndex:19];
            [enc setBuffer:bufEventCounts offset:0 atIndex:20];
            [enc setBuffer:bufSpeciesHistory offset:0 atIndex:21];
            [enc setBuffer:impl_->bufRxnVmOffsets.get() offset:0 atIndex:22];
            [enc setBuffer:impl_->bufRxnVmLens.get() offset:0 atIndex:23];
            [enc setBuffer:impl_->bufVmCode.get() offset:0 atIndex:24];
            [enc setBuffer:impl_->bufFastFuncs.get() offset:0 atIndex:25];
            [enc setBuffer:bufErrorFlags offset:0 atIndex:26];
        }

        MTLSize gridSize = MTLSizeMake(batchSize, 1, 1);
        const NSUInteger maxThreads = activePso.maxTotalThreadsPerThreadgroup;
        const NSUInteger simdW = activePso.threadExecutionWidth;
        const NSUInteger threadGroupSize = (simdW > 0 && simdW <= maxThreads) ? simdW : ((maxThreads < 32) ? maxThreads : 32);
        MTLSize tgSize = MTLSizeMake(threadGroupSize, 1, 1);

        [enc dispatchThreads:gridSize threadsPerThreadgroup:tgSize];
        [enc endEncoding];

        [cmdBuf commit];
        [cmdBuf waitUntilCompleted];
        if (cmdBuf.status != MTLCommandBufferStatusCompleted) {
            const std::string detail = cmdBuf.error
                ? [[cmdBuf.error localizedDescription] UTF8String]
                : "unknown command buffer error";
            throw std::runtime_error("Metal backend: command execution failed: " + detail);
        }
        const auto* errFlags = static_cast<const uint32_t*>([bufErrorFlags contents]);
        for (uint32_t b = 0; b < batchSize; ++b) {
            if (errFlags[b] == 4u) {
                throw std::runtime_error(
                    "Metal backend: runtime functional rate species/observable count exceeded "
                    "float32 exact integer range (2^24) in trajectory " +
                    std::to_string(b) + "; falling back to CPU");
            }
            if (errFlags[b] == 5u) {
                throw std::runtime_error(
                    "Metal backend: SSA time/progress stagnation or event budget exceeded in trajectory " +
                    std::to_string(b) + " (reaction rate too stiff for GPU SSA)");
            }
            if (errFlags[b] == 3u) {
                throw std::runtime_error(
                    "Metal backend: population overflowed int32 range in trajectory " +
                    std::to_string(b) + "; falling back to CPU");
            }
            if (errFlags[b] == 2u) {
                throw std::runtime_error(
                    "Metal backend: runtime propensity dynamic range exceeded float32 resolution in trajectory " +
                    std::to_string(b) + "; falling back to CPU");
            }
            if (errFlags[b] != 0u) {
                throw std::runtime_error(
                    "Metal backend: invalid/non-finite functional rate in trajectory " +
                    std::to_string(b));
            }
        }
    }

    const auto tEndSim = std::chrono::high_resolution_clock::now();
    metrics.simulationTimeMs =
        std::chrono::duration<double, std::milli>(tEndSim - tStartSim).count();

    // Device -> Host Transfer & zero-copy unified-memory moment reduction
    const auto tStartD2H = std::chrono::high_resolution_clock::now();

    metrics.trajectoryEventCounts.resize(batchSize);
    std::memcpy(metrics.trajectoryEventCounts.data(), [bufEventCounts contents], eventBytes);

    const int32_t* devStatesAoS = static_cast<const int32_t*>([bufStates contents]);
    if (stateBytes > 0) {
        metrics.finalSpecies.resize(static_cast<std::size_t>(batchSize) * numSpecies);
        std::memcpy(metrics.finalSpecies.data(), devStatesAoS, stateBytes);
    }

    const auto tEndD2H = std::chrono::high_resolution_clock::now();
    metrics.deviceToHostTransferMs =
        std::chrono::duration<double, std::milli>(tEndD2H - tStartD2H).count();

    uint64_t totalEvents = 0;
    for (uint32_t count : metrics.trajectoryEventCounts) {
        totalEvents += count;
    }
    metrics.totalEvents = totalEvents;

    metrics.observableMeans.resize(numPoints, std::vector<float>(numObs, 0.0f));
    metrics.observableStdDevs.resize(numPoints, std::vector<float>(numObs, 0.0f));

    // Zero-copy read of SoA [step][s][b] unified-memory species history with
    // exact integer-sum + centered two-pass double-precision variance, parallelized
    // across timepoints for large grids.
    const int32_t* allSpeciesSoA = static_cast<const int32_t*>([bufSpeciesHistory contents]);
    const double invBatch = 1.0 / static_cast<double>(batchSize);
    if (speciesBytes > 0) {
        metrics.meanSpecies.assign(numPoints, std::vector<double>(numSpecies, 0.0));
        metrics.stdSpecies.assign(numPoints, std::vector<double>(numSpecies, 0.0));
    }
    std::vector<std::vector<double>> exactObsMeans(numPoints, std::vector<double>(numObs, 0.0));
    std::vector<std::vector<double>> exactObsStds(numPoints, std::vector<double>(numObs, 0.0));

    const auto& obsOffsets = impl_->flatNet.obsOffsets;
    const auto& obsSpecies = impl_->flatNet.obsSpecies;
    const auto& obsWeights = impl_->flatNet.obsWeights;

    auto reduceStepRange = [&](uint32_t stepBegin, uint32_t stepEnd) {
        std::vector<double> obsBuf;
        if (numObs > 0 && speciesBytes > 0) obsBuf.resize(batchSize, 0.0);
        for (uint32_t step = stepBegin; step < stepEnd; ++step) {
            const std::size_t stepOff = static_cast<std::size_t>(step) * numSpecies;
            if (speciesBytes > 0) {
                for (uint32_t s = 0; s < numSpecies; ++s) {
                    const int32_t* col = allSpeciesSoA + (stepOff + s) * batchSize;
                    int64_t isum = 0;
                    for (uint32_t b = 0; b < batchSize; ++b) {
                        isum += static_cast<int64_t>(col[b]);
                    }
                    const double mean = static_cast<double>(isum) * invBatch;
                    double m2 = 0.0;
                    for (uint32_t b = 0; b < batchSize; ++b) {
                        const double d = static_cast<double>(col[b]) - mean;
                        m2 += d * d;
                    }
                    metrics.meanSpecies[step][s] = mean;
                    metrics.stdSpecies[step][s] = std::sqrt(std::max(0.0, m2 * invBatch));
                }
            }
            for (uint32_t g = 0; g < numObs; ++g) {
                const uint32_t oStart = obsOffsets[g];
                const uint32_t oEnd = obsOffsets[g + 1];
                double mean = 0.0;
                double stdDev = 0.0;
                if (speciesBytes > 0 && oStart < oEnd) {
                    if (oEnd - oStart == 1u) {
                        const double w = static_cast<double>(obsWeights[oStart]);
                        const uint32_t s = obsSpecies[oStart];
                        mean = w * metrics.meanSpecies[step][s];
                        stdDev = std::abs(w) * metrics.stdSpecies[step][s];
                    } else {
                        const double w0 = static_cast<double>(obsWeights[oStart]);
                        const int32_t* col0 = allSpeciesSoA + (stepOff + obsSpecies[oStart]) * batchSize;
                        for (uint32_t b = 0; b < batchSize; ++b) {
                            obsBuf[b] = w0 * static_cast<double>(col0[b]);
                        }
                        for (uint32_t i = oStart + 1u; i < oEnd; ++i) {
                            const double w = static_cast<double>(obsWeights[i]);
                            const int32_t* col = allSpeciesSoA + (stepOff + obsSpecies[i]) * batchSize;
                            for (uint32_t b = 0; b < batchSize; ++b) {
                                obsBuf[b] += w * static_cast<double>(col[b]);
                            }
                        }
                        double sum = 0.0;
                        for (uint32_t b = 0; b < batchSize; ++b) {
                            sum += obsBuf[b];
                        }
                        mean = sum * invBatch;
                        double m2 = 0.0;
                        for (uint32_t b = 0; b < batchSize; ++b) {
                            const double d = obsBuf[b] - mean;
                            m2 += d * d;
                        }
                        stdDev = std::sqrt(std::max(0.0, m2 * invBatch));
                    }
                }
                exactObsMeans[step][g] = mean;
                exactObsStds[step][g] = stdDev;
                metrics.observableMeans[step][g] = static_cast<float>(mean);
                metrics.observableStdDevs[step][g] = static_cast<float>(stdDev);
            }
        }
    };

    const std::size_t totalWork = static_cast<std::size_t>(numPoints) *
        static_cast<std::size_t>(numSpecies + numObs) * static_cast<std::size_t>(batchSize);
    const uint32_t nThreads = (totalWork >= 400000u && numPoints >= 4u)
        ? std::min<uint32_t>(numPoints, std::min<uint32_t>(6u, std::max<uint32_t>(1u, std::thread::hardware_concurrency())))
        : 1u;
    if (nThreads <= 1u) {
        reduceStepRange(0u, numPoints);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(nThreads - 1u);
        const uint32_t chunk = (numPoints + nThreads - 1u) / nThreads;
        for (uint32_t t = 1u; t < nThreads; ++t) {
            const uint32_t sb = t * chunk;
            const uint32_t se = std::min<uint32_t>(numPoints, sb + chunk);
            if (sb < se) workers.emplace_back(reduceStepRange, sb, se);
        }
        reduceStepRange(0u, std::min<uint32_t>(numPoints, chunk));
        for (auto& w : workers) w.join();
    }

    if (numObs > 0 && speciesBytes > 0 && !metrics.finalSpecies.empty()) {
        metrics.finalObservables.resize(static_cast<std::size_t>(batchSize) * numObs, 0.0f);
        for (uint32_t b = 0; b < batchSize; ++b) {
            const int32_t* spRow = devStatesAoS + static_cast<std::size_t>(b) * numSpecies;
            for (uint32_t g = 0; g < numObs; ++g) {
                double val = 0.0;
                for (uint32_t i = obsOffsets[g]; i < obsOffsets[g + 1]; ++i) {
                    val += static_cast<double>(obsWeights[i]) *
                           static_cast<double>(spRow[obsSpecies[i]]);
                }
                metrics.finalObservables[static_cast<std::size_t>(b) * numObs + g] =
                    static_cast<float>(val);
            }
        }
    }

    const auto tEndTotal = std::chrono::high_resolution_clock::now();
    metrics.totalWallTimeMs =
        std::chrono::duration<double, std::milli>(tEndTotal - tStartTotal).count();
    metrics.trajectoriesPerSecSim = (metrics.simulationTimeMs > 0.0) ? (static_cast<double>(options.batchSize) / (metrics.simulationTimeMs / 1000.0)) : 0.0;
    metrics.trajectoriesPerSecTotal = (metrics.totalWallTimeMs > 0.0) ? (static_cast<double>(options.batchSize) / (metrics.totalWallTimeMs / 1000.0)) : 0.0;
    metrics.eventsPerSecSim = (metrics.simulationTimeMs > 0.0) ? (static_cast<double>(totalEvents) / (metrics.simulationTimeMs / 1000.0)) : 0.0;
    metrics.eventsPerSecTotal = (metrics.totalWallTimeMs > 0.0) ? (static_cast<double>(totalEvents) / (metrics.totalWallTimeMs / 1000.0)) : 0.0;

    detail::fillDoubleFields(metrics);
    if (numObs > 0) {
        metrics.meanObservables = std::move(exactObsMeans);
        metrics.stdObservables = std::move(exactObsStds);
    }
    return metrics;
}

} // anonymous namespace

GpuBackendProbe probeMetalBackend() {
    GpuBackendProbe probe;
    @autoreleasepool {
        ObjCOwned<id<MTLDevice>> dev(MTLCreateSystemDefaultDevice());
        if (!dev) {
            probe.failure = "no Metal device available on this system";
        } else {
            probe.device = [[dev.get() name] UTF8String];
        }
    }
    return probe;
}

std::unique_ptr<GpuSsaBackend> makeMetalSsaBackend(const FlattenedReactionNetwork& net) {
    return std::make_unique<MetalSsaBackend>(net);
}

} // namespace bng::engine
