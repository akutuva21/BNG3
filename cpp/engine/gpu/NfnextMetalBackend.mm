#include "engine/gpu/NfnextUnaryStateKernel.hpp"
#include "engine/gpu/NfnextGraphKernel.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace bng::engine::detail {
namespace {

static const char* kNfnextUnaryStateShader = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct PCG32 {
    ulong state;
    ulong inc;
    void init(ulong initstate, ulong initseq) {
        state = 0ULL;
        inc = (initseq << 1ULL) | 1ULL;
        step();
        state += initstate;
        step();
    }
    void step() {
        state = state * 6364136223846793005ULL + inc;
    }
    uint next_u32() {
        ulong oldstate = state;
        step();
        ulong xorshifted = ((oldstate >> 18u) ^ oldstate) >> 27u;
        uint rot = (uint)(oldstate >> 59u);
        return ((uint)xorshifted >> rot) | ((uint)xorshifted << ((-rot) & 31u));
    }
    float next_float01() {
        uint v = next_u32();
        return ((float)(v >> 8) + 1.0f) / 16777218.0f;
    }
};

ulong splitmix64(ulong value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30ULL)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27ULL)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31ULL);
}

struct SimParams {
    uint numStates;
    uint numTransitions;
    uint numObservables;
    uint numOutputs;
    uint batchSize;
    uint numParticles;
    uint maxEvents;
    uint reserved;
    ulong baseSeed;
};

kernel void nfnext_unary_state_batch(
    constant SimParams& params [[buffer(0)]],
    constant uint* transitionOffsets [[buffer(1)]],
    constant int* transitionDestinations [[buffer(2)]],
    constant float* transitionRates [[buffer(3)]],
    constant uint* initialCounts [[buffer(4)]],
    constant int* observableStates [[buffer(5)]],
    constant float* sampleTimes [[buffer(6)]],
    constant float* stateExitRates [[buffer(7)]],
    device float* outputs [[buffer(8)]],
    device ulong* eventCounts [[buffer(9)]],
    device uint* errorFlags [[buffer(10)]],
    device uint* stateCountsGlobal [[buffer(11)]],
    uint trajectory [[thread_position_in_grid]])
{
    if (trajectory >= params.batchSize) return;
    const uint nStates = params.numStates;
    const bool useLocal = (nStates <= 32u);
    uint localCounts[32];
    device uint* dynCounts = stateCountsGlobal + (ulong)trajectory * (ulong)nStates;

    if (useLocal) {
        for (uint s = 0u; s < nStates; ++s) localCounts[s] = initialCounts[s];
    } else {
        for (uint s = 0u; s < nStates; ++s) dynCounts[s] = initialCounts[s];
    }

    PCG32 rng;
    const ulong key = params.baseSeed + (ulong)trajectory * 2ULL;
    rng.init(splitmix64(key), splitmix64(key + 1ULL));

    ulong events = 0ULL;
    float now = 0.0f;
    if (useLocal && nStates == 2u) {
        uint c0 = initialCounts[0];
        uint c1 = initialCounts[1];
        const float er0 = stateExitRates[0];
        const float er1 = stateExitRates[1];
        const int d0 = (transitionOffsets[0] < transitionOffsets[1] && transitionOffsets[0] + 1u == transitionOffsets[1])
            ? transitionDestinations[transitionOffsets[0]] : -2;
        const int d1 = (transitionOffsets[1] < transitionOffsets[2] && transitionOffsets[1] + 1u == transitionOffsets[2])
            ? transitionDestinations[transitionOffsets[1]] : -2;
        if (d0 >= 0 && d1 >= 0) {
            for (uint output = 0u; output < params.numOutputs; ++output) {
                const float sampleTime = sampleTimes[output];
                if (params.numParticles > 0u) {
                    for (;;) {
                        const float p0 = (float)c0 * er0;
                        const float p1 = (float)c1 * er1;
                        const float total = p0 + p1;
                        if (!(total > 0.0f)) { now = sampleTime; break; }
                        const float u1 = rng.next_float01();
                        const float wait = -log(u1) / total;
                        if (!isfinite(wait) || now + wait > sampleTime) { now = sampleTime; break; }
                        if (events >= (ulong)params.maxEvents) {
                            errorFlags[trajectory] = 1U;
                            eventCounts[trajectory] = events;
                            return;
                        }
                        now += wait;
                        const float target = rng.next_float01() * total;
                        if (p0 > 0.0f && (target <= p0 || !(p1 > 0.0f))) {
                            --c0;
                            if (d0 == 0) ++c0; else ++c1;
                        } else if (p1 > 0.0f) {
                            --c1;
                            if (d1 == 0) ++c0; else ++c1;
                        }
                        ++events;
                    }
                }
                const ulong outBase = ((ulong)trajectory * (ulong)params.numOutputs + (ulong)output) *
                                      (ulong)params.numObservables;
                for (uint observable = 0u; observable < params.numObservables; ++observable) {
                    const int targetState = observableStates[observable];
                    uint count = params.numParticles;
                    if (targetState == 0) count = c0;
                    else if (targetState == 1) count = c1;
                    outputs[outBase + (ulong)observable] = (float)count;
                }
            }
            eventCounts[trajectory] = events;
            return;
        }
    }

    float totalCache = 0.0f;
    for (uint s = 0u; s < nStates; ++s) {
        const uint c = useLocal ? localCounts[s] : dynCounts[s];
        if (c != 0u) totalCache += (float)c * stateExitRates[s];
    }
    uint stepsSinceResum = 0u;
    bool needResum = false;

    for (uint output = 0u; output < params.numOutputs; ++output) {
        const float sampleTime = sampleTimes[output];
        if (params.numParticles > 0u) {
            for (;;) {
                if (needResum || stepsSinceResum >= 256u || !(totalCache > 0.0f)) {
                    float sTot = 0.0f;
                    if (useLocal) {
                        for (uint s = 0u; s < nStates; ++s) {
                            const uint c = localCounts[s];
                            if (c != 0u) sTot += (float)c * stateExitRates[s];
                        }
                    } else {
                        for (uint s = 0u; s < nStates; ++s) {
                            const uint c = dynCounts[s];
                            if (c != 0u) sTot += (float)c * stateExitRates[s];
                        }
                    }
                    totalCache = sTot;
                    needResum = false;
                    stepsSinceResum = 0u;
                }
                const float total = totalCache;
                if (!(total > 0.0f)) {
                    now = sampleTime;
                    break;
                }
                const float u1 = rng.next_float01();
                const float wait = -log(u1) / total;
                if (!isfinite(wait) || now + wait > sampleTime) {
                    now = sampleTime;
                    break;
                }
                if (events >= (ulong)params.maxEvents) {
                    errorFlags[trajectory] = 1U;
                    eventCounts[trajectory] = events;
                    return;
                }
                now += wait;

                const float target = rng.next_float01() * total;
                float cum = 0.0f;
                uint srcState = nStates;
                uint lastActiveState = nStates;
                float srcBase = 0.0f;
                float lastActiveBase = 0.0f;
                for (uint s = 0u; s < nStates; ++s) {
                    const uint c = useLocal ? localCounts[s] : dynCounts[s];
                    if (c == 0u) continue;
                    const float er = stateExitRates[s];
                    if (!(er > 0.0f)) continue;
                    const float contrib = (float)c * er;
                    lastActiveState = s;
                    lastActiveBase = cum;
                    cum += contrib;
                    if (cum >= target) {
                        srcState = s;
                        srcBase = cum - contrib;
                        break;
                    }
                }
                if (srcState == nStates) {
                    srcState = lastActiveState;
                    srcBase = lastActiveBase;
                }
                if (srcState >= nStates) break;

                const uint cSrc = useLocal ? localCounts[srcState] : dynCounts[srcState];
                const uint begin = transitionOffsets[srcState];
                const uint end = transitionOffsets[srcState + 1u];
                int destination = -1;
                if (begin + 1u == end) {
                    destination = transitionDestinations[begin];
                } else {
                    const float subTarget = (target - srcBase) / (float)cSrc;
                    float subCum = 0.0f;
                    int lastPositive = -1;
                    for (uint i = begin; i < end; ++i) {
                        const float rate = transitionRates[i];
                        if (!(rate > 0.0f)) continue;
                        lastPositive = transitionDestinations[i];
                        subCum += rate;
                        if (subCum >= subTarget) {
                            destination = lastPositive;
                            break;
                        }
                    }
                    if (destination < 0) destination = lastPositive;
                }
                if (destination >= 0) {
                    const uint dstU = (uint)destination;
                    if (useLocal) {
                        localCounts[srcState] -= 1u;
                        localCounts[dstU] += 1u;
                    } else {
                        dynCounts[srcState] -= 1u;
                        dynCounts[dstU] += 1u;
                    }
                    const float prevTot = totalCache;
                    totalCache += (stateExitRates[dstU] - stateExitRates[srcState]);
                    if (totalCache < prevTot * 0.25f) needResum = true;
                    ++stepsSinceResum;
                }
                ++events;
            }
        }
        const ulong outBase = ((ulong)trajectory * (ulong)params.numOutputs + (ulong)output) *
                              (ulong)params.numObservables;
        for (uint observable = 0u; observable < params.numObservables; ++observable) {
            const int targetState = observableStates[observable];
            uint count = params.numParticles;
            if (targetState >= 0) {
                count = useLocal ? localCounts[(uint)targetState] : dynCounts[(uint)targetState];
            }
            outputs[outBase + (ulong)observable] = (float)count;
        }
    }
    eventCounts[trajectory] = events;
}
)METAL";

struct SimParams {
    std::uint32_t numStates;
    std::uint32_t numTransitions;
    std::uint32_t numObservables;
    std::uint32_t numOutputs;
    std::uint32_t batchSize;
    std::uint32_t numParticles;
    std::uint32_t maxEvents;
    std::uint32_t reserved;
    std::uint64_t baseSeed;
};
static_assert(sizeof(SimParams) == 40);

std::size_t checkedBytes(std::size_t count, std::size_t itemSize) {
    if (count != 0 && itemSize > std::numeric_limits<std::size_t>::max() / count)
        throw std::runtime_error("NFnext Metal backend: device buffer size overflow");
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

ObjCOwned<MTLCompileOptions*> makeSafeCompileOptions() {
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
    return compileOpts;
}

ObjCOwned<id<MTLBuffer>> makeBuffer(id<MTLDevice> device, const void* data,
                                    std::size_t bytes) {
    const std::size_t allocated = bytes == 0 ? sizeof(std::uint32_t) : bytes;
    if (bytes == 0 || data == nullptr)
        return ObjCOwned<id<MTLBuffer>>(
            [device newBufferWithLength:allocated options:MTLResourceStorageModeShared]);
    return ObjCOwned<id<MTLBuffer>>(
        [device newBufferWithBytes:data length:allocated options:MTLResourceStorageModeShared]);
}

ObjCOwned<id<MTLBuffer>> makePrivateBuffer(id<MTLDevice> device, std::size_t bytes) {
    const std::size_t allocated = bytes == 0 ? sizeof(std::uint32_t) : bytes;
    return ObjCOwned<id<MTLBuffer>>(
        [device newBufferWithLength:allocated options:MTLResourceStorageModePrivate]);
}

struct MetalRuntimeCache {
    struct GraphScratchPool {
        ObjCOwned<id<MTLBuffer>> bufs[10];
        std::size_t sizes[10]{0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    };

    std::mutex mu;
    ObjCOwned<id<MTLDevice>> device;
    ObjCOwned<id<MTLCommandQueue>> queue;
    ObjCOwned<id<MTLComputePipelineState>> unaryPipeline;
    ObjCOwned<id<MTLComputePipelineState>> graphPipeline;
    ObjCOwned<id<MTLComputePipelineState>> graphStaticPipeline;
    ObjCOwned<id<MTLComputePipelineState>> graphDiffCompPipeline;
    ObjCOwned<id<MTLComputePipelineState>> graphMonomerPipeline;
    ObjCOwned<id<MTLComputePipelineState>> graphMonomerLutPipeline;
    bool hasPooledScratch{false};
    GraphScratchPool pooledScratch;

    GraphScratchPool acquireScratch() {
        std::lock_guard<std::mutex> lock(mu);
        if (hasPooledScratch) {
            hasPooledScratch = false;
            return std::move(pooledScratch);
        }
        return GraphScratchPool{};
    }

    void releaseScratch(GraphScratchPool&& pool) {
        std::lock_guard<std::mutex> lock(mu);
        if (!hasPooledScratch) {
            pooledScratch = std::move(pool);
            hasPooledScratch = true;
        }
    }

    void ensureDeviceLocked() {
        if (!device) {
            device.reset(MTLCreateSystemDefaultDevice());
            if (!device) throw std::runtime_error("NFnext Metal backend: no Metal device available");
        }
        if (!queue) {
            queue.reset([device.get() newCommandQueue]);
            if (!queue) throw std::runtime_error("NFnext Metal backend: failed to create command queue");
        }
    }

    ObjCOwned<id<MTLLibrary>> compileLibraryLocked(const char* shaderSource, const char* label) {
        NSError* error = nil;
        NSString* source = [NSString stringWithUTF8String:shaderSource];
        ObjCOwned<MTLCompileOptions*> compileOpts = makeSafeCompileOptions();
        ObjCOwned<id<MTLLibrary>> library(
            [device.get() newLibraryWithSource:source options:compileOpts.get() error:&error]);
        if (!library) {
            const std::string detail = error ? [[error localizedDescription] UTF8String] : "unknown shader compiler error";
            throw std::runtime_error(std::string(label) + ": shader compile failed: " + detail);
        }
        return library;
    }

    id<MTLComputePipelineState> makePipelineFromLibraryLocked(id<MTLLibrary> library,
                                                              NSString* fnName,
                                                              const char* label) {
        NSError* error = nil;
        ObjCOwned<id<MTLFunction>> function([library newFunctionWithName:fnName]);
        if (!function) throw std::runtime_error(std::string(label) + ": kernel entry point is missing");
        id<MTLComputePipelineState> pipe =
            [device.get() newComputePipelineStateWithFunction:function.get() error:&error];
        if (!pipe) {
            const std::string detail = error ? [[error localizedDescription] UTF8String] : "unknown pipeline error";
            throw std::runtime_error(std::string(label) + ": pipeline creation failed: " + detail);
        }
        return pipe;
    }

    void getUnary(id<MTLDevice>& outDev, id<MTLCommandQueue>& outQueue,
                  id<MTLComputePipelineState>& outPipe) {
        std::lock_guard<std::mutex> lock(mu);
        ensureDeviceLocked();
        if (!unaryPipeline) {
            auto lib = compileLibraryLocked(kNfnextUnaryStateShader, "NFnext Metal backend");
            unaryPipeline.reset(makePipelineFromLibraryLocked(
                lib.get(), @"nfnext_unary_state_batch", "NFnext Metal backend"));
        }
        outDev = device.get();
        outQueue = queue.get();
        outPipe = unaryPipeline.get();
    }

    void getGraph(id<MTLDevice>& outDev, id<MTLCommandQueue>& outQueue,
                  id<MTLComputePipelineState>& outPipe, const char* graphShader,
                  int kernelKind) {
        std::lock_guard<std::mutex> lock(mu);
        ensureDeviceLocked();
        if (!graphPipeline || !graphStaticPipeline || !graphDiffCompPipeline ||
            !graphMonomerPipeline || !graphMonomerLutPipeline) {
            auto lib = compileLibraryLocked(graphShader, "NFnext Metal graph backend");
            if (!graphPipeline) {
                graphPipeline.reset(makePipelineFromLibraryLocked(
                    lib.get(), @"nfnext_graph_batch", "NFnext Metal graph backend"));
            }
            if (!graphStaticPipeline) {
                graphStaticPipeline.reset(makePipelineFromLibraryLocked(
                    lib.get(), @"nfnext_graph_static_fast", "NFnext Metal graph backend"));
            }
            if (!graphDiffCompPipeline) {
                graphDiffCompPipeline.reset(makePipelineFromLibraryLocked(
                    lib.get(), @"nfnext_graph_diffcomp", "NFnext Metal graph backend"));
            }
            if (!graphMonomerPipeline) {
                graphMonomerPipeline.reset(makePipelineFromLibraryLocked(
                    lib.get(), @"nfnext_graph_monomer_counts", "NFnext Metal graph backend"));
            }
            if (!graphMonomerLutPipeline) {
                graphMonomerLutPipeline.reset(makePipelineFromLibraryLocked(
                    lib.get(), @"nfnext_graph_monomer_lut", "NFnext Metal graph backend"));
            }
        }
        outDev = device.get();
        outQueue = queue.get();
        if (kernelKind == 1) outPipe = graphStaticPipeline.get();
        else if (kernelKind == 2) outPipe = graphDiffCompPipeline.get();
        else if (kernelKind == 3) outPipe = graphMonomerPipeline.get();
        else if (kernelKind == 4) outPipe = graphMonomerLutPipeline.get();
        else outPipe = graphPipeline.get();
    }
};

MetalRuntimeCache& metalRuntimeCache() {
    static MetalRuntimeCache cache;
    return cache;
}

} // namespace

NfnextMetalOutput simulateNfnextUnaryStateMetal(
    const NfnextUnaryStatePlan& plan, const NfnextGpuRequest& request) {
    const auto wallStart = std::chrono::steady_clock::now();
    if (request.sampleTimes.size() > std::numeric_limits<std::uint32_t>::max() ||
        plan.observableNames.size() > std::numeric_limits<std::uint32_t>::max() ||
        plan.transitionRates.size() > std::numeric_limits<std::uint32_t>::max() ||
        plan.initialStates.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("NFnext Metal backend: model dimensions exceed kernel index capacity");
    }
    const auto batchSize = static_cast<std::uint32_t>(request.batchSize);
    const auto particleCount = static_cast<std::uint32_t>(plan.initialStates.size());
    const auto outputCount = static_cast<std::uint32_t>(request.sampleTimes.size());
    const auto observableCount = static_cast<std::uint32_t>(plan.observableNames.size());
    const auto numStates = static_cast<std::uint32_t>(plan.transitionOffsets.size() - 1);
    const std::size_t outputValues = checkedBytes(
        checkedBytes(request.batchSize, request.sampleTimes.size()),
        plan.observableNames.size());
    const std::size_t timeBytes = checkedBytes(request.sampleTimes.size(), sizeof(float));
    const std::size_t outputBytes = checkedBytes(outputValues, sizeof(float));
    const std::size_t eventBytes = checkedBytes(request.batchSize, sizeof(std::uint64_t));
    const std::size_t flagBytes = checkedBytes(request.batchSize, sizeof(std::uint32_t));

    std::vector<std::uint32_t> initialCounts(numStates, 0u);
    for (const std::int32_t s : plan.initialStates) {
        if (s >= 0 && static_cast<std::uint32_t>(s) < numStates) {
            ++initialCounts[static_cast<std::size_t>(s)];
        }
    }
    std::vector<float> stateExitRates(numStates, 0.0f);
    for (std::uint32_t s = 0; s < numStates; ++s) {
        float sum = 0.0f;
        for (std::uint32_t i = plan.transitionOffsets[s]; i < plan.transitionOffsets[s + 1]; ++i) {
            if (plan.transitionRates[i] > 0.0f) sum += plan.transitionRates[i];
        }
        stateExitRates[s] = sum;
    }

    std::vector<float> sampleTimes;
    sampleTimes.reserve(request.sampleTimes.size());
    for (const double time : request.sampleTimes) sampleTimes.push_back(static_cast<float>(time));

    SimParams params{};
    params.numStates = numStates;
    params.numTransitions = static_cast<std::uint32_t>(plan.transitionRates.size());
    params.numObservables = observableCount;
    params.numOutputs = outputCount;
    params.batchSize = batchSize;
    params.numParticles = particleCount;
    params.maxEvents = static_cast<std::uint32_t>(request.maxEvents);
    params.baseSeed = request.seed;

    @autoreleasepool {
        id<MTLDevice> device = nil;
        id<MTLCommandQueue> queue = nil;
        id<MTLComputePipelineState> pipeline = nil;
        metalRuntimeCache().getUnary(device, queue, pipeline);

        const std::size_t dynStateBytes = (numStates > 32u)
            ? checkedBytes(checkedBytes(request.batchSize, numStates), sizeof(std::uint32_t))
            : sizeof(std::uint32_t);
        auto paramsBuffer = makeBuffer(device, &params, sizeof(params));
        auto offsetsBuffer = makeBuffer(device, plan.transitionOffsets.data(),
                                        checkedBytes(plan.transitionOffsets.size(), sizeof(std::uint32_t)));
        auto destinationsBuffer = makeBuffer(device, plan.transitionDestinations.data(),
                                             checkedBytes(plan.transitionDestinations.size(), sizeof(std::int32_t)));
        auto ratesBuffer = makeBuffer(device, plan.transitionRates.data(),
                                      checkedBytes(plan.transitionRates.size(), sizeof(float)));
        auto initCountsBuffer = makeBuffer(device, initialCounts.data(),
                                           checkedBytes(initialCounts.size(), sizeof(std::uint32_t)));
        auto observableStatesBuffer = makeBuffer(device, plan.observableStates.data(),
                                                 checkedBytes(plan.observableStates.size(), sizeof(std::int32_t)));
        auto timesBuffer = makeBuffer(device, sampleTimes.data(), timeBytes);
        auto exitRatesBuffer = makeBuffer(device, stateExitRates.data(),
                                          checkedBytes(stateExitRates.size(), sizeof(float)));
        auto outputBuffer = makeBuffer(device, nullptr, outputBytes);
        auto eventsBuffer = makeBuffer(device, nullptr, eventBytes);
        auto flagsBuffer = makeBuffer(device, nullptr, flagBytes);
        auto dynCountsBuffer = makePrivateBuffer(device, dynStateBytes);
        if (!paramsBuffer || !offsetsBuffer || !destinationsBuffer || !ratesBuffer ||
            !initCountsBuffer || !observableStatesBuffer || !timesBuffer || !exitRatesBuffer ||
            !outputBuffer || !eventsBuffer || !flagsBuffer || !dynCountsBuffer) {
            throw std::runtime_error("NFnext Metal backend: failed to allocate device buffers");
        }
        std::memset([flagsBuffer.get() contents], 0, flagBytes);
        const auto setupEnd = std::chrono::steady_clock::now();

        const auto dispatchStart = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> command = [queue commandBuffer];
        if (!command) throw std::runtime_error("NFnext Metal backend: failed to create command buffer");
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) throw std::runtime_error("NFnext Metal backend: failed to create compute encoder");
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:paramsBuffer.get() offset:0 atIndex:0];
        [encoder setBuffer:offsetsBuffer.get() offset:0 atIndex:1];
        [encoder setBuffer:destinationsBuffer.get() offset:0 atIndex:2];
        [encoder setBuffer:ratesBuffer.get() offset:0 atIndex:3];
        [encoder setBuffer:initCountsBuffer.get() offset:0 atIndex:4];
        [encoder setBuffer:observableStatesBuffer.get() offset:0 atIndex:5];
        [encoder setBuffer:timesBuffer.get() offset:0 atIndex:6];
        [encoder setBuffer:exitRatesBuffer.get() offset:0 atIndex:7];
        [encoder setBuffer:outputBuffer.get() offset:0 atIndex:8];
        [encoder setBuffer:eventsBuffer.get() offset:0 atIndex:9];
        [encoder setBuffer:flagsBuffer.get() offset:0 atIndex:10];
        [encoder setBuffer:dynCountsBuffer.get() offset:0 atIndex:11];
        const MTLSize grid = MTLSizeMake(batchSize, 1, 1);
        const NSUInteger groupWidth = std::min<NSUInteger>(32u, std::max<NSUInteger>(1, batchSize));
        [encoder dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(groupWidth, 1, 1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        const auto dispatchEnd = std::chrono::steady_clock::now();
        if (command.status != MTLCommandBufferStatusCompleted) {
            const std::string detail = command.error ? [[command.error localizedDescription] UTF8String] : "unknown command error";
            throw std::runtime_error("NFnext Metal backend: command failed: " + detail);
        }

        const auto* flags = static_cast<const std::uint32_t*>([flagsBuffer.get() contents]);
        for (std::size_t trajectory = 0; trajectory < request.batchSize; ++trajectory) {
            if (flags[trajectory] != 0)
                throw std::runtime_error("NFnext Metal backend: max_events exceeded in trajectory " +
                                         std::to_string(trajectory));
        }

        NfnextMetalOutput output;
        output.device = [[device name] UTF8String];
        output.observables.resize(outputValues);
        if (outputBytes != 0)
            std::memcpy(output.observables.data(), [outputBuffer.get() contents], outputBytes);
        output.eventCounts.resize(request.batchSize);
        std::memcpy(output.eventCounts.data(), [eventsBuffer.get() contents], eventBytes);
        output.dispatchWaitTimeMs = std::chrono::duration<double, std::milli>(
            dispatchEnd - dispatchStart).count();
        output.setupTimeMs = std::chrono::duration<double, std::milli>(
            setupEnd - wallStart).count();
        output.deviceMemoryBytes =
            sizeof(params) +
            checkedBytes(plan.transitionOffsets.size(), sizeof(std::uint32_t)) +
            checkedBytes(plan.transitionDestinations.size(), sizeof(std::int32_t)) +
            checkedBytes(plan.transitionRates.size(), sizeof(float)) +
            checkedBytes(initialCounts.size(), sizeof(std::uint32_t)) +
            checkedBytes(plan.observableStates.size(), sizeof(std::int32_t)) +
            checkedBytes(stateExitRates.size(), sizeof(float)) +
            timeBytes + outputBytes + eventBytes + flagBytes + dynStateBytes;
        output.wallTimeMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - wallStart).count();
        return output;
    }
}

namespace {

static const char* kNfnextGraphShader = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct PCG32 {
    ulong state;
    ulong inc;
    void init(ulong initstate, ulong initseq) {
        state = 0ULL;
        inc = (initseq << 1ULL) | 1ULL;
        step();
        state += initstate;
        step();
    }
    void step() {
        state = state * 6364136223846793005ULL + inc;
    }
    uint next_u32() {
        ulong oldstate = state;
        step();
        ulong xorshifted = ((oldstate >> 18u) ^ oldstate) >> 27u;
        uint rot = (uint)(oldstate >> 59u);
        return ((uint)xorshifted >> rot) | ((uint)xorshifted << ((-rot) & 31u));
    }
    float next_float01() {
        uint v = next_u32();
        return ((float)(v >> 8) + 1.0f) / 16777218.0f;
    }
    uint next_bounded(uint bound) {
        if (bound <= 1u) return 0u;
        return next_u32() % bound;
    }
};

ulong splitmix64(ulong value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30ULL)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27ULL)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31ULL);
}

struct GraphSimParams {
    uint numTypes;
    uint maxSites;
    uint totalCapacity;
    uint totalMatchListSlots;
    uint numMatchLists;
    uint numRules;
    uint numObservables;
    uint numOutputs;
    uint batchSize;
    uint maxEvents;
    ulong baseSeed;
    ulong dynamicObsMask;
    uint hasDynamicRules;
    uint pad0;
};

struct GpuSiteConstraint {
    ushort site;
    uchar kind;
    uchar pad;
    int state;
};

struct CompiledMatchList {
    int anchorType;
    int partnerType;
    uint node0ConstraintOffset;
    uint node0ConstraintCount;
    uint node1ConstraintOffset;
    uint node1ConstraintCount;
    ushort bondSite0;
    ushort bondSite1;
    uint listOffset;
    uint listCapacity;
    uchar n0FreeMask;
    uchar n0BoundMask;
    uchar n1FreeMask;
    uchar n1BoundMask;
    ulong n0StateMask64;
    ulong n0StateVal64;
    ulong n1StateMask64;
    ulong n1StateVal64;
};

struct GpuRuleAction {
    uchar kind;
    uchar pad;
    ushort targetNode;
    ushort site;
    ushort partnerNode;
    ushort partnerSite;
    ushort reserved;
    int value;
};

struct GpuRuleFilter {
    uint termOffset;
    uint termCount;
    ushort reactantNode;
    uchar include;
    uchar pad;
};

struct GpuGraphRule {
    uint matchList0;
    uint matchList1;
    uint actionOffset;
    uint actionCount;
    uint vmOffset;
    uint vmLen;
    float rate;
    uchar isTwoComponent;
    uchar isInterchangeable;
    uchar isDynamicRate;
    uchar hasLocalObservable;
    uint createdCount;
    uint filterOffset;
    ushort filterCount;
    uchar isTotalRate;
    uchar pad0;
};

struct GpuVmInstr {
    uchar op;
    uchar pad0;
    ushort pad1;
    uint index;
    float value;
};

struct GpuObsPatternNode {
    int molType;
    uint constraintOffset;
    uint constraintCount;
};

struct GpuObsPatternBond {
    ushort firstNode;
    ushort firstSite;
    ushort secondNode;
    ushort secondSite;
};

struct GpuObsTermDef {
    uint nodeOffset;
    uint nodeCount;
    uint bondOffset;
    uint bondCount;
    uint weight;
    uint pad;
};

struct GpuObsDef {
    uint termOffset;
    uint termCount;
    uchar isSpecies;
    uchar pad0;
    ushort pad1;
};

inline uint siteStateDirtyBit(uint site) {
    return (site < 8u) ? (1u << site) : 0xFFFFFFFFu;
}

inline uint siteBondDirtyBit(uint site) {
    return (site < 8u) ? (1u << (8u + site)) : 0xFFFFFFFFu;
}

bool nodeMatchesConstraints(
    uint pBase,
    uint maxSites,
    bool packedStates,
    int mol,
    uint cOff,
    uint cCnt,
    constant GpuSiteConstraint* constraints,
    device const uchar* molBoundMask,
    device const ulong* molStatePacked,
    device const int* siteState,
    device const int* siteBondPacked)
{
    const uint sBase = (pBase + (uint)mol) * maxSites;
    const ulong st64 = packedStates ? molStatePacked[pBase + (uint)mol] : 0ULL;
    const uchar bm = molBoundMask[pBase + (uint)mol];
    for (uint i = 0; i < cCnt; ++i) {
        const GpuSiteConstraint c = constraints[cOff + i];
        if (c.kind == 0u) {
            const int st = packedStates
                ? (int)((st64 >> ((uint)c.site * 8u)) & 0xFFULL)
                : siteState[sBase + (uint)c.site];
            if (st != c.state) return false;
        } else if (c.kind == 1u) {
            if ((bm & (uchar)(1u << (uint)c.site)) != 0u) return false;
        } else if (c.kind == 2u) {
            if ((bm & (uchar)(1u << (uint)c.site)) == 0u) return false;
        }
    }
    return true;
}

inline bool particleMatchesList(
    uint pBase,
    uint maxSites,
    bool packedStates,
    int mol,
    CompiledMatchList ml,
    constant GpuSiteConstraint* constraints,
    constant ushort* slotType,
    device const char* alive,
    device const uchar* molBoundMask,
    device const ulong* molStatePacked,
    device const int* siteState,
    device const int* siteBondPacked)
{
    if (packedStates) {
        const uchar bm0 = molBoundMask[pBase + (uint)mol];
        if ((bm0 & ml.n0FreeMask) != 0u) return false;
        if ((bm0 & ml.n0BoundMask) != ml.n0BoundMask) return false;
        if (ml.n0StateMask64 != 0ULL) {
            if ((molStatePacked[pBase + (uint)mol] & ml.n0StateMask64) != ml.n0StateVal64) {
                return false;
            }
        }
        if (ml.partnerType < 0) return true;
        if ((bm0 & (uchar)(1u << (uint)ml.bondSite0)) == 0u) return false;
        const int bp = siteBondPacked[(pBase + (uint)mol) * maxSites + (uint)ml.bondSite0];
        if (bp < 0) return false;
        const int partner = bp >> 3;
        if (partner == mol || (bp & 7) != (int)ml.bondSite1) return false;
        if (alive[pBase + (uint)partner] == 0) return false;
        if ((int)slotType[(uint)partner] != ml.partnerType) return false;
        const uchar bm1 = molBoundMask[pBase + (uint)partner];
        if ((bm1 & ml.n1FreeMask) != 0u) return false;
        if ((bm1 & ml.n1BoundMask) != ml.n1BoundMask) return false;
        if (ml.n1StateMask64 != 0ULL) {
            if ((molStatePacked[pBase + (uint)partner] & ml.n1StateMask64) != ml.n1StateVal64) {
                return false;
            }
        }
        return true;
    }
    if (!nodeMatchesConstraints(pBase, maxSites, false, mol,
                                ml.node0ConstraintOffset, ml.node0ConstraintCount,
                                constraints, molBoundMask, molStatePacked, siteState, siteBondPacked)) {
        return false;
    }
    if (ml.partnerType < 0) return true;
    if ((molBoundMask[pBase + (uint)mol] & (uchar)(1u << (uint)ml.bondSite0)) == 0u) return false;
    const int bp = siteBondPacked[(pBase + (uint)mol) * maxSites + (uint)ml.bondSite0];
    if (bp < 0) return false;
    const int partner = bp >> 3;
    if (partner == mol || (bp & 7) != (int)ml.bondSite1) return false;
    if (alive[pBase + (uint)partner] == 0) return false;
    if ((int)slotType[(uint)partner] != ml.partnerType) return false;
    return nodeMatchesConstraints(pBase, maxSites, false, partner,
                                  ml.node1ConstraintOffset, ml.node1ConstraintCount,
                                  constraints, molBoundMask, molStatePacked, siteState, siteBondPacked);
}

inline bool updateMatchListForMol(
    uint traj,
    constant GraphSimParams& params,
    uint mlIdx,
    CompiledMatchList ml,
    uint typeOffset,
    int mol,
    bool shouldContain,
    device int* mlItems,
    device int* mlPos,
    device uint* mlCounts)
{
    const uint localIdx = (uint)mol - typeOffset;
    const uint mlBase = traj * params.totalMatchListSlots + ml.listOffset;
    const uint cntIdx = mlIdx * params.batchSize + traj;
    const int pos = mlPos[mlBase + localIdx];
    if (shouldContain) {
        if (pos < 0) {
            const uint n = mlCounts[cntIdx];
            mlItems[mlBase + n] = mol;
            mlPos[mlBase + localIdx] = (int)n;
            mlCounts[cntIdx] = n + 1u;
            return true;
        }
    } else {
        if (pos >= 0) {
            const uint lastIdx = mlCounts[cntIdx] - 1u;
            const int lastMol = mlItems[mlBase + lastIdx];
            mlItems[mlBase + (uint)pos] = lastMol;
            const uint lastLocal = (uint)lastMol - typeOffset;
            mlPos[mlBase + lastLocal] = pos;
            mlPos[mlBase + localIdx] = -1;
            mlCounts[cntIdx] = lastIdx;
            return true;
        }
    }
    return false;
}

void refreshMolecule(
    uint traj,
    uint pBase,
    bool packedStates,
    int mol,
    int slotTypeVal,
    uint dirtyMask,
    constant GraphSimParams& params,
    constant uint* typeOffsets,
    constant uint* typeMlOffsets,
    constant uint* typeMlIndices,
    constant uint* mlAnchorSiteMask,
    constant GpuSiteConstraint* constraints,
    constant CompiledMatchList* matchLists,
    constant ushort* slotType,
    device const char* alive,
    device const uchar* molBoundMask,
    device const ulong* molStatePacked,
    device int* siteStateOrMask,
    device const int* siteBondPacked,
    device int* mlItems,
    device int* mlPos,
    device uint* mlCounts)
{
    const uint mlBegin = typeMlOffsets[(uint)slotTypeVal];
    const uint mlEnd = typeMlOffsets[(uint)slotTypeVal + 1u];
    if (mlBegin >= mlEnd) return;
    const uint typeOffset = typeOffsets[(uint)slotTypeVal];
    device uint* molInMlMask = (device uint*)siteStateOrMask;
    if (alive[pBase + (uint)mol] == 0) {
        if (packedStates) {
            const uint oldMask = molInMlMask[pBase + (uint)mol];
            molInMlMask[pBase + (uint)mol] = 0u;
            for (uint k = mlBegin; k < mlEnd; ++k) {
                const uint localK = k - mlBegin;
                if (localK < 32u && ((oldMask & (1u << localK)) == 0u)) continue;
                const uint mlIdx = typeMlIndices[k];
                updateMatchListForMol(
                    traj, params, mlIdx, matchLists[mlIdx], typeOffset, mol, false,
                    mlItems, mlPos, mlCounts);
            }
        } else {
            for (uint k = mlBegin; k < mlEnd; ++k) {
                const uint mlIdx = typeMlIndices[k];
                updateMatchListForMol(
                    traj, params, mlIdx, matchLists[mlIdx], typeOffset, mol, false,
                    mlItems, mlPos, mlCounts);
            }
        }
        return;
    }
    if (packedStates) {
        const uchar bm0 = molBoundMask[pBase + (uint)mol];
        const ulong st0 = molStatePacked[pBase + (uint)mol];
        const uint oldMask = molInMlMask[pBase + (uint)mol];
        uint curMask = oldMask;
        for (uint k = mlBegin; k < mlEnd; ++k) {
            const uint mlIdx = typeMlIndices[k];
            if ((mlAnchorSiteMask[mlIdx] & dirtyMask) == 0u) continue;
            const CompiledMatchList ml = matchLists[mlIdx];
            bool ok = true;
            if ((bm0 & ml.n0FreeMask) != 0u || (bm0 & ml.n0BoundMask) != ml.n0BoundMask) {
                ok = false;
            } else if (ml.n0StateMask64 != 0ULL && (st0 & ml.n0StateMask64) != ml.n0StateVal64) {
                ok = false;
            } else if (ml.partnerType >= 0) {
                if ((bm0 & (uchar)(1u << (uint)ml.bondSite0)) == 0u) {
                    ok = false;
                } else {
                    const int bp = siteBondPacked[(pBase + (uint)mol) * params.maxSites + (uint)ml.bondSite0];
                    if (bp < 0) {
                        ok = false;
                    } else {
                        const int partner = bp >> 3;
                        if (partner == mol || (bp & 7) != (int)ml.bondSite1 ||
                            alive[pBase + (uint)partner] == 0 ||
                            (int)slotType[(uint)partner] != ml.partnerType) {
                            ok = false;
                        } else {
                            const uchar bm1 = molBoundMask[pBase + (uint)partner];
                            if ((bm1 & ml.n1FreeMask) != 0u || (bm1 & ml.n1BoundMask) != ml.n1BoundMask) {
                                ok = false;
                            } else if (ml.n1StateMask64 != 0ULL &&
                                       (molStatePacked[pBase + (uint)partner] & ml.n1StateMask64) != ml.n1StateVal64) {
                                ok = false;
                            }
                        }
                    }
                }
            }
            const uint localK = k - mlBegin;
            if (localK < 32u) {
                const uint bit = 1u << localK;
                const bool wasIn = (curMask & bit) != 0u;
                if (ok != wasIn) {
                    updateMatchListForMol(
                        traj, params, mlIdx, ml, typeOffset, mol, ok,
                        mlItems, mlPos, mlCounts);
                    if (ok) curMask |= bit;
                    else curMask &= ~bit;
                }
            } else {
                updateMatchListForMol(
                    traj, params, mlIdx, ml, typeOffset, mol, ok,
                    mlItems, mlPos, mlCounts);
            }
        }
        if (curMask != oldMask) {
            molInMlMask[pBase + (uint)mol] = curMask;
        }
        return;
    }
    for (uint k = mlBegin; k < mlEnd; ++k) {
        const uint mlIdx = typeMlIndices[k];
        if ((mlAnchorSiteMask[mlIdx] & dirtyMask) == 0u) continue;
        const CompiledMatchList ml = matchLists[mlIdx];
        const bool ok = particleMatchesList(
            pBase, params.maxSites, false, mol, ml, constraints,
            slotType, alive, molBoundMask, molStatePacked, siteStateOrMask, siteBondPacked);
        updateMatchListForMol(
            traj, params, mlIdx, ml, typeOffset, mol, ok,
            mlItems, mlPos, mlCounts);
    }
}

bool matchObsTermFromRoot(
    uint pBase,
    uint maxSites,
    bool packedStates,
    int rootMol,
    GpuObsTermDef term,
    constant GpuObsPatternNode* obsNodes,
    constant GpuObsPatternBond* obsBonds,
    constant GpuSiteConstraint* constraints,
    constant uint* typeSiteCounts,
    constant ushort* slotType,
    device const char* alive,
    device const uchar* molBoundMask,
    device const ulong* molStatePacked,
    device const int* siteState,
    device const int* siteBondPacked,
    bool requireWholeComplex)
{
    const GpuObsPatternNode n0 = obsNodes[term.nodeOffset];
    if (alive[pBase + (uint)rootMol] == 0) return false;
    if ((int)slotType[(uint)rootMol] != n0.molType) return false;
    if (!nodeMatchesConstraints(pBase, maxSites, packedStates, rootMol,
                                n0.constraintOffset, n0.constraintCount,
                                constraints, molBoundMask, molStatePacked, siteState, siteBondPacked)) {
        return false;
    }
    if (term.nodeCount == 0u || term.nodeCount > 4u) return false;
    int assigned[4];
    for (uint i = 0; i < 4; ++i) assigned[i] = -1;
    assigned[0] = rootMol;

    // Resolve remaining nodes deterministically via pattern bonds.
    for (uint pass = 0; pass < term.nodeCount; ++pass) {
        bool progressed = false;
        for (uint bi = 0; bi < term.bondCount; ++bi) {
            const GpuObsPatternBond b = obsBonds[term.bondOffset + bi];
            if (b.firstNode >= term.nodeCount || b.secondNode >= term.nodeCount) return false;
            int a = assigned[b.firstNode];
            int c = assigned[b.secondNode];
            if (a >= 0 && c < 0) {
                if ((molBoundMask[pBase + (uint)a] & (uchar)(1u << (uint)b.firstSite)) == 0u) return false;
                const int bp = siteBondPacked[(pBase + (uint)a) * maxSites + (uint)b.firstSite];
                if (bp < 0 || (bp & 7) != (int)b.secondSite) return false;
                assigned[b.secondNode] = bp >> 3;
                progressed = true;
            } else if (c >= 0 && a < 0) {
                if ((molBoundMask[pBase + (uint)c] & (uchar)(1u << (uint)b.secondSite)) == 0u) return false;
                const int bp = siteBondPacked[(pBase + (uint)c) * maxSites + (uint)b.secondSite];
                if (bp < 0 || (bp & 7) != (int)b.firstSite) return false;
                assigned[b.firstNode] = bp >> 3;
                progressed = true;
            }
        }
        if (!progressed) break;
    }

    // Validate all nodes assigned, distinct, alive, and satisfy constraints.
    for (uint ni = 0; ni < term.nodeCount; ++ni) {
        const int m = assigned[ni];
        if (m < 0 || alive[pBase + (uint)m] == 0) return false;
        for (uint nj = 0; nj < ni; ++nj) {
            if (assigned[nj] == m) return false;
        }
        const GpuObsPatternNode nd = obsNodes[term.nodeOffset + ni];
        if ((int)slotType[(uint)m] != nd.molType) return false;
        if (!nodeMatchesConstraints(pBase, maxSites, packedStates, m,
                                    nd.constraintOffset, nd.constraintCount,
                                    constraints, molBoundMask, molStatePacked, siteState, siteBondPacked)) {
            return false;
        }
    }
    // Validate all pattern bonds.
    for (uint bi = 0; bi < term.bondCount; ++bi) {
        const GpuObsPatternBond b = obsBonds[term.bondOffset + bi];
        const int a = assigned[b.firstNode];
        const int c = assigned[b.secondNode];
        if ((molBoundMask[pBase + (uint)a] & (uchar)(1u << (uint)b.firstSite)) == 0u) return false;
        const int bp = siteBondPacked[(pBase + (uint)a) * maxSites + (uint)b.firstSite];
        if (bp != ((c << 3) | (int)b.secondSite)) return false;
    }
    if (requireWholeComplex) {
        for (uint ni = 1; ni < term.nodeCount; ++ni) {
            if (obsNodes[term.nodeOffset + ni].molType == n0.molType &&
                assigned[ni] < rootMol) {
                return false;
            }
        }
        for (uint ni = 0; ni < term.nodeCount; ++ni) {
            const int m = assigned[ni];
            uint bm = (uint)molBoundMask[pBase + (uint)m];
            while (bm != 0u) {
                const uint s = ctz(bm);
                bm &= (bm - 1u);
                const int bp = siteBondPacked[(pBase + (uint)m) * maxSites + s];
                if (bp < 0) continue;
                const int p = bp >> 3;
                bool inSet = false;
                for (uint nj = 0; nj < term.nodeCount; ++nj) {
                    if (assigned[nj] == p) { inSet = true; break; }
                }
                if (!inSet) return false;
            }
        }
    }
    return true;
}

bool areInSameComplex(
    uint pBase,
    uint maxSites,
    uint totalCapacity,
    int mA,
    int mB,
    int ignoreMolA,
    int ignoreSiteA,
    int ignoreMolB,
    int ignoreSiteB,
    device const char* alive,
    device const uchar* molBoundMask,
    device const int* siteBondPacked,
    device int* bfsQ,
    device uint* bfsMark,
    thread uint& bfsEpoch,
    thread bool& overflow)
{
    if (mA == mB) return true;
    if (mA < 0 || mB < 0) return false;
    uint bmA = (uint)molBoundMask[pBase + (uint)mA];
    if (mA == ignoreMolA && ignoreSiteA >= 0) bmA &= ~(1u << (uint)ignoreSiteA);
    if (mA == ignoreMolB && ignoreSiteB >= 0) bmA &= ~(1u << (uint)ignoreSiteB);
    if (bmA == 0u) return false;
    uint bmB = (uint)molBoundMask[pBase + (uint)mB];
    if (mB == ignoreMolA && ignoreSiteA >= 0) bmB &= ~(1u << (uint)ignoreSiteA);
    if (mB == ignoreMolB && ignoreSiteB >= 0) bmB &= ~(1u << (uint)ignoreSiteB);
    if (bmB == 0u) return false;

    // 1-hop fast check on A's bound sites
    {
        uint rem = bmA;
        const uint baseA = (pBase + (uint)mA) * maxSites;
        while (rem != 0u) {
            const uint s = ctz(rem);
            rem &= (rem - 1u);
            const int bp = siteBondPacked[baseA + s];
            if (bp >= 0 && (bp >> 3) == mB) return true;
        }
    }
    if (bfsEpoch >= 0xFFFFFFFDu) {
        for (uint zi = 0u; zi < totalCapacity; ++zi) bfsMark[zi] = 0u;
        bfsEpoch = 0u;
    }
    const uint epA = ++bfsEpoch;
    const uint epB = ++bfsEpoch;
    uint headA = 0u, tailA = 0u;
    uint headB = totalCapacity, tailB = totalCapacity;
    bfsMark[(uint)mA] = epA;
    bfsQ[tailA++] = mA;
    bfsMark[(uint)mB] = epB;
    bfsQ[--tailB] = mB;
    while (headA < tailA && headB > tailB) {
        const bool expandA = (tailA - headA) <= (headB - tailB);
        const int cur = expandA ? bfsQ[headA++] : bfsQ[--headB];
        const uint myEp = expandA ? epA : epB;
        const uint otherEp = expandA ? epB : epA;
        uint bm = (uint)molBoundMask[pBase + (uint)cur];
        if (cur == ignoreMolA && ignoreSiteA >= 0) bm &= ~(1u << (uint)ignoreSiteA);
        if (cur == ignoreMolB && ignoreSiteB >= 0) bm &= ~(1u << (uint)ignoreSiteB);
        const uint curBase = (pBase + (uint)cur) * maxSites;
        while (bm != 0u) {
            const uint s = ctz(bm);
            bm &= (bm - 1u);
            const int bp = siteBondPacked[curBase + s];
            if (bp < 0) continue;
            const int p = bp >> 3;
            if (alive[pBase + (uint)p] == 0) continue;
            const uint pm = bfsMark[(uint)p];
            if (pm == otherEp) return true;
            if (pm != myEp) {
                if (tailA >= tailB) {
                    overflow = true;
                    return false;
                }
                bfsMark[(uint)p] = myEp;
                if (expandA) bfsQ[tailA++] = p;
                else bfsQ[--tailB] = p;
            }
        }
    }
    return false;
}

float evalObservable(
    uint trajectory,
    uint pBase,
    bool packedStates,
    uint obsIdx,
    constant GraphSimParams& params,
    constant uint* typeOffsets,
    device const uint* typeHighWater,
    device const uint* typeLiveCount,
    constant uint* typeSiteCounts,
    constant uint* obsDirectMl,
    constant uint* obsDirectWeight,
    device const uint* mlCounts,
    constant GpuSiteConstraint* constraints,
    constant GpuObsPatternNode* obsNodes,
    constant GpuObsPatternBond* obsBonds,
    constant GpuObsTermDef* obsTerms,
    constant GpuObsDef* observables,
    constant ushort* slotType,
    device const char* alive,
    device const uchar* molBoundMask,
    device const ulong* molStatePacked,
    device const int* siteState,
    device const int* siteBondPacked,
    device int* bfsQ,
    device uint* bfsMark,
    thread uint& bfsEpoch,
    thread bool& bfsOverflow)
{
    const uint directMl = obsDirectMl[obsIdx];
    if (directMl != 0xFFFFFFFFu) {
        if ((directMl & 0x80000000u) != 0u) {
            const uint t = directMl & 0x7FFFFFFFu;
            return (float)(typeLiveCount[t * params.batchSize + trajectory] * obsDirectWeight[obsIdx]);
        }
        return (float)(mlCounts[directMl * params.batchSize + trajectory] * obsDirectWeight[obsIdx]);
    }
    const GpuObsDef obs = observables[obsIdx];
    uint total = 0u;
    if (obs.isSpecies == 0u) {
        for (uint ti = 0; ti < obs.termCount; ++ti) {
            const GpuObsTermDef term = obsTerms[obs.termOffset + ti];
            const GpuObsPatternNode n0 = obsNodes[term.nodeOffset];
            const uint t0 = (uint)n0.molType;
            const uint start = typeOffsets[t0];
            const uint end = start + typeHighWater[t0 * params.batchSize + trajectory];
            uint matches = 0u;
            if (packedStates && term.nodeCount == 1u && term.bondCount == 0u) {
                uchar fMask = 0u;
                uchar bMask = 0u;
                ulong sMask64 = 0ULL;
                ulong sVal64 = 0ULL;
                for (uint ci = 0u; ci < n0.constraintCount; ++ci) {
                    const GpuSiteConstraint c = constraints[n0.constraintOffset + ci];
                    if (c.kind == 0u) {
                        sMask64 |= (0xFFULL << ((uint)c.site * 8u));
                        sVal64 |= (((ulong)(c.state & 0xFF)) << ((uint)c.site * 8u));
                    } else if (c.kind == 1u) {
                        fMask |= (uchar)(1u << (uint)c.site);
                    } else if (c.kind == 2u) {
                        bMask |= (uchar)(1u << (uint)c.site);
                    }
                }
                for (uint m = start; m < end; ++m) {
                    if (alive[pBase + m] == 0) continue;
                    const uchar bm = molBoundMask[pBase + m];
                    if ((bm & fMask) != 0u || (bm & bMask) != bMask) continue;
                    if (sMask64 != 0ULL && (molStatePacked[pBase + m] & sMask64) != sVal64) continue;
                    ++matches;
                }
            } else {
                const bool needBond = (term.bondCount > 0u);
                for (uint m = start; m < end; ++m) {
                    if (needBond && molBoundMask[pBase + m] == 0u) continue;
                    if (matchObsTermFromRoot(pBase, params.maxSites, packedStates, (int)m, term,
                                             obsNodes, obsBonds, constraints, typeSiteCounts,
                                             slotType, alive, molBoundMask, molStatePacked, siteState, siteBondPacked,
                                             false)) {
                        ++matches;
                    }
                }
            }
            total += matches * term.weight;
        }
    } else if (obs.termCount > 0u) {
        if (++bfsEpoch == 0u) {
            for (uint zi = 0u; zi < params.totalCapacity; ++zi) bfsMark[zi] = 0u;
            bfsEpoch = 1u;
        }
        for (uint t = 0u; t < params.numTypes; ++t) {
            const uint tStart = typeOffsets[t];
            const uint tEnd = tStart + typeHighWater[t * params.batchSize + trajectory];
            for (uint m = tStart; m < tEnd; ++m) {
                if (alive[pBase + m] == 0 || bfsMark[m] == bfsEpoch) continue;
                uint head = 0u, tail = 0u;
                bfsMark[m] = bfsEpoch;
                bfsQ[tail++] = (int)m;
                if (molBoundMask[pBase + m] != 0u) {
                    while (head < tail) {
                        const int cur = bfsQ[head++];
                        uint bm = (uint)molBoundMask[pBase + (uint)cur];
                        const uint curBase = (pBase + (uint)cur) * params.maxSites;
                        while (bm != 0u) {
                            const uint s = ctz(bm);
                            bm &= (bm - 1u);
                            const int bp = siteBondPacked[curBase + s];
                            if (bp < 0) continue;
                            const int p = bp >> 3;
                            if (alive[pBase + (uint)p] == 0) continue;
                            if (bfsMark[(uint)p] != bfsEpoch) {
                                if (tail >= params.totalCapacity) {
                                    bfsOverflow = true;
                                    return 0.0f;
                                }
                                bfsMark[(uint)p] = bfsEpoch;
                                bfsQ[tail++] = p;
                            }
                        }
                    }
                }
                uint ti = 0u;
                while (ti < obs.termCount) {
                    const uint groupId = obsTerms[obs.termOffset + ti].pad;
                    bool groupMatched = false;
                    while (ti < obs.termCount && obsTerms[obs.termOffset + ti].pad == groupId) {
                        if (!groupMatched) {
                            const GpuObsTermDef term = obsTerms[obs.termOffset + ti];
                            if (term.nodeCount <= tail) {
                                for (uint ci = 0u; ci < tail; ++ci) {
                                    if (matchObsTermFromRoot(pBase, params.maxSites, packedStates, bfsQ[ci], term,
                                                             obsNodes, obsBonds, constraints, typeSiteCounts,
                                                             slotType, alive, molBoundMask, molStatePacked, siteState, siteBondPacked,
                                                             false)) {
                                        groupMatched = true;
                                        break;
                                    }
                                }
                            }
                        }
                        ++ti;
                    }
                    if (groupMatched) ++total;
                }
            }
        }
    }
    return (float)total;
}

float evalVm(
    uint vmOffset,
    uint vmLen,
    constant GpuVmInstr* vmCode,
    device const uint* obsValuesBits,
    uint batchSize,
    uint trajectory,
    thread bool& ok)
{
    float stack[32];
    uint top = 0u;
    uint pc = 0u;
    while (pc < vmLen) {
        const GpuVmInstr ins = vmCode[vmOffset + pc++];
        const uchar op = ins.op;
        if (op == 0u) {
            if (top >= 32u) { ok = false; return 0.0f; }
            stack[top++] = ins.value;
        } else if (op == 1u) {
            if (top >= 32u || ins.index >= 64u) { ok = false; return 0.0f; }
            stack[top++] = as_type<float>(obsValuesBits[ins.index * batchSize + trajectory]);
        } else if (op == 2u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = stack[--top]; stack[top - 1u] += b;
        } else if (op == 3u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = stack[--top]; stack[top - 1u] -= b;
        } else if (op == 4u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = stack[--top]; stack[top - 1u] *= b;
        } else if (op == 5u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = stack[--top];
            if (b == 0.0f) { ok = false; return 0.0f; }
            stack[top - 1u] /= b;
        } else if (op == 6u) {
            if (top < 2u) { ok = false; return 0.0f; }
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
        } else if (op == 7u) {
            if (top < 1u) { ok = false; return 0.0f; }
            stack[top - 1u] = -stack[top - 1u];
        } else if (op == 8u) {
            if (top < 1u) { ok = false; return 0.0f; }
            stack[top - 1u] = exp(stack[top - 1u]);
        } else if (op == 9u) {
            if (top < 1u) { ok = false; return 0.0f; }
            stack[top - 1u] = log(stack[top - 1u]);
        } else if (op == 10u) {
            if (top < 1u) { ok = false; return 0.0f; }
            stack[top - 1u] = sqrt(stack[top - 1u]);
        } else if (op == 11u) {
            if (top < 1u) { ok = false; return 0.0f; }
            stack[top - 1u] = sin(stack[top - 1u]);
        } else if (op == 12u) {
            if (top < 1u) { ok = false; return 0.0f; }
            stack[top - 1u] = cos(stack[top - 1u]);
        } else if (op == 13u) {
            if (top < 1u) { ok = false; return 0.0f; }
            stack[top - 1u] = tan(stack[top - 1u]);
        } else if (op == 14u) {
            if (top < 1u) { ok = false; return 0.0f; }
            stack[top - 1u] = fabs(stack[top - 1u]);
        } else if (op == 15u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = stack[--top];
            float a = stack[top - 1u];
            if (!isfinite(a) || !isfinite(b)) { ok = false; return 0.0f; }
            stack[top - 1u] = min(a, b);
        } else if (op == 16u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = stack[--top];
            float a = stack[top - 1u];
            if (!isfinite(a) || !isfinite(b)) { ok = false; return 0.0f; }
            stack[top - 1u] = max(a, b);
        } else if (op == 17u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = stack[--top]; stack[top - 1u] = (stack[top - 1u] < b) ? 1.0f : 0.0f;
        } else if (op == 18u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = stack[--top]; stack[top - 1u] = (stack[top - 1u] <= b) ? 1.0f : 0.0f;
        } else if (op == 19u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = stack[--top]; stack[top - 1u] = (stack[top - 1u] > b) ? 1.0f : 0.0f;
        } else if (op == 20u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = stack[--top]; stack[top - 1u] = (stack[top - 1u] >= b) ? 1.0f : 0.0f;
        } else if (op == 21u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = stack[--top]; stack[top - 1u] = (stack[top - 1u] == b) ? 1.0f : 0.0f;
        } else if (op == 22u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = stack[--top]; stack[top - 1u] = (stack[top - 1u] != b) ? 1.0f : 0.0f;
        } else if (op == 23u) {
            if (top < 1u) { ok = false; return 0.0f; }
            float cond = stack[--top];
            if (cond == 0.0f || isnan(cond)) pc = ins.index;
        } else if (op == 24u) {
            pc = ins.index;
        } else if (op == 25u) {
            if (top < 1u) { ok = false; return 0.0f; }
            float a = stack[top - 1u];
            stack[top - 1u] = a * a;
        } else if (op == 26u) {
            if (top < 1u) { ok = false; return 0.0f; }
            float a = stack[top - 1u];
            stack[top - 1u] = a * a * a;
        }
    }
    if (top != 1u || !isfinite(stack[0]) || stack[0] < 0.0f) {
        ok = false;
        return 0.0f;
    }
    return stack[0];
}

inline void addExtraTouched(device int* touchedBuf, device uint* touchedMark,
                            thread uint& touchedEpoch, thread bool& touchedEpochReady,
                            uint totalCapacity, thread uint& touchedCount,
                            int n0, int n1, int mol, thread bool& overflow) {
    if (mol < 0 || mol == n0 || mol == n1 || (uint)mol >= totalCapacity) return;
    if (!touchedEpochReady) {
        if (++touchedEpoch == 0u) {
            for (uint zi = 0u; zi < totalCapacity; ++zi) touchedMark[zi] = 0u;
            touchedEpoch = 1u;
        }
        touchedEpochReady = true;
    }
    if (touchedMark[(uint)mol] == touchedEpoch) return;
    touchedMark[(uint)mol] = touchedEpoch;
    if (touchedCount < totalCapacity) {
        touchedBuf[touchedCount++] = mol;
    } else {
        overflow = true;
    }
}

inline float computeStaticRuleProp(
    uint trajectory,
    uint batchSize,
    GpuGraphRule rule,
    device const uint* mlCounts)
{
    const uint c0 = mlCounts[rule.matchList0 * batchSize + trajectory];
    if (c0 == 0u) return 0.0f;
    float countF = 0.0f;
    if (rule.isTwoComponent == 0u) {
        countF = (float)c0;
    } else if (rule.isInterchangeable != 0u) {
        if (c0 <= 1u) return 0.0f;
        countF = 0.5f * (float)c0 * (float)(c0 - 1u);
    } else {
        const uint c1 = mlCounts[rule.matchList1 * batchSize + trajectory];
        if (c1 == 0u) return 0.0f;
        countF = (float)c0 * (float)c1;
    }
    if ((rule.pad0 & 0x04u) != 0u) {
        countF *= 0.5f;
    }
    if (!(countF > 0.0f)) return 0.0f;
    return (rule.isTotalRate != 0u) ? rule.rate : (rule.rate * countF);
}

kernel void nfnext_graph_batch(
    constant GraphSimParams& params [[buffer(0)]],
    constant uint* typeMeta [[buffer(1)]],
    device int* scratchQueue [[buffer(2)]],
    device uint* scratchMark [[buffer(3)]],
    constant char* initAlive [[buffer(4)]],
    constant ushort* slotType [[buffer(5)]],
    constant ulong* initMolStatePacked [[buffer(6)]],
    constant int* initSiteState [[buffer(7)]],
    constant int* initSiteBondPacked [[buffer(8)]],
    constant GpuSiteConstraint* constraints [[buffer(9)]],
    constant CompiledMatchList* matchLists [[buffer(10)]],
    constant GpuRuleAction* actions [[buffer(11)]],
    constant GpuGraphRule* rules [[buffer(12)]],
    constant GpuVmInstr* vmCode [[buffer(13)]],
    constant GpuObsPatternNode* obsNodes [[buffer(14)]],
    constant GpuObsPatternBond* obsBonds [[buffer(15)]],
    constant GpuObsTermDef* obsTerms [[buffer(16)]],
    constant GpuObsDef* observables [[buffer(17)]],
    constant float* sampleTimes [[buffer(18)]],
    device char* alive [[buffer(19)]],
    device uchar* molBoundMask [[buffer(20)]],
    device ulong* molStatePacked [[buffer(21)]],
    device int* siteState [[buffer(22)]],
    device int* siteBondPacked [[buffer(23)]],
    device int* mlItems [[buffer(24)]],
    device int* mlPos [[buffer(25)]],
    device uint* mlCounts [[buffer(26)]],
    device float* outputs [[buffer(27)]],
    device ulong* eventCounts [[buffer(28)]],
    device uint* errorFlags [[buffer(29)]],
    constant GpuRuleFilter* ruleFilters [[buffer(30)]],
    uint trajectory [[thread_position_in_grid]])
{
    if (trajectory >= params.batchSize) return;

    constant uint* typeOffsets = typeMeta;
    constant uint* typeCaps = typeMeta + params.numTypes;
    constant uint* typeSiteCounts = typeMeta + params.numTypes * 2u;
    constant uint* typeMlOffsets = typeMeta + params.numTypes * 3u;
    constant uint* typeMlIndices = typeMlOffsets + (params.numTypes + 1u);
    constant uint* obsDirectMl = typeMlIndices + params.numMatchLists;
    constant uint* obsDirectWeight = obsDirectMl + params.numObservables;
    constant uint* mlAnchorSiteMask = obsDirectWeight + params.numObservables;
    constant uint* typeHasPartnerMl = mlAnchorSiteMask + params.numMatchLists;
    constant uint* mlDepRuleOffsets = typeHasPartnerMl + params.numTypes;
    constant uint* mlDepRuleIndices = mlDepRuleOffsets + (params.numMatchLists + 1u);
    constant uint* ruleLutObsIdx = mlDepRuleIndices + mlDepRuleOffsets[params.numMatchLists];
    constant uint* ruleLutOffset = ruleLutObsIdx + params.numRules;
    constant uint* ruleLutLen = ruleLutOffset + params.numRules;
    constant float* rateLut = (constant float*)initSiteState;
    device uint* molInMlMask = (device uint*)siteState;

    const uint batchSize = params.batchSize;
    const bool packedStates = ((params.pad0 & 0x02u) != 0u);
    const bool initHasNoBonds = ((params.pad0 & 0x04u) != 0u);
    const uint pBase = trajectory * params.totalCapacity;
    const uint sBase = pBase * params.maxSites;
    device int* bfsQ = scratchQueue + pBase * 2u;
    device int* touchedBuf = bfsQ + params.totalCapacity;
    device uint* bfsMark = scratchMark + pBase * 2u;
    device uint* touchedMark = bfsMark + params.totalCapacity;
    device uint* typeHighWater = scratchMark + batchSize * params.totalCapacity * 2u;
    device uint* typeLiveCount = typeHighWater + params.numTypes * batchSize;
    device int* typeFreeHead = (device int*)(typeLiveCount + params.numTypes * batchSize);
    device uint* rulePropsBits = (device uint*)(typeFreeHead + params.numTypes * batchSize);
    device uint* obsValuesBits = rulePropsBits + params.numRules * batchSize;
    uint bfsEpoch = 0u;
    uint touchedEpoch = 0u;

    const uint mlBaseAll = trajectory * params.totalMatchListSlots;
    for (uint mlIdx = 0; mlIdx < params.numMatchLists; ++mlIdx) {
        mlCounts[mlIdx * batchSize + trajectory] = 0u;
    }
    for (uint t = 0u; t < params.numTypes; ++t) {
        const uint start = typeOffsets[t];
        const uint cap = typeCaps[t];
        const uint sc = typeSiteCounts[t];
        uint hw = 0u;
        while (hw < cap && initAlive[start + hw] != 0) {
            ++hw;
        }
        typeHighWater[t * batchSize + trajectory] = hw;
        typeLiveCount[t * batchSize + trajectory] = hw;
        typeFreeHead[t * batchSize + trajectory] = -1;
        for (uint k = 0u; k < hw; ++k) {
            const uint m = start + k;
            alive[pBase + m] = 1;
            bfsMark[m] = 0u;
            touchedMark[m] = 0u;
            if (packedStates) {
                molStatePacked[pBase + m] = initMolStatePacked[m];
                molInMlMask[pBase + m] = 0u;
            } else {
                for (uint s = 0u; s < params.maxSites; ++s) {
                    const uint idx = m * params.maxSites + s;
                    siteState[sBase + idx] = initSiteState[idx];
                }
            }
            if (initHasNoBonds) {
                molBoundMask[pBase + m] = 0u;
            } else {
                uchar bm = 0u;
                for (uint s = 0u; s < sc; ++s) {
                    const uint idx = m * params.maxSites + s;
                    const int bp = initSiteBondPacked[idx];
                    if (bp >= 0) {
                        siteBondPacked[sBase + idx] = bp;
                        bm |= (uchar)(1u << s);
                    }
                }
                molBoundMask[pBase + m] = bm;
            }
        }
        const uint mlBegin = typeMlOffsets[t];
        const uint mlEnd = typeMlOffsets[t + 1u];
        for (uint ki = mlBegin; ki < mlEnd; ++ki) {
            const uint localK = ki - mlBegin;
            const uint mlIdx = typeMlIndices[ki];
            const CompiledMatchList ml = matchLists[mlIdx];
            const uint mlBase = mlBaseAll + ml.listOffset;
            if (initHasNoBonds && packedStates) {
                if (ml.partnerType >= 0 || ml.n0BoundMask != 0u) {
                    for (uint k = 0u; k < hw; ++k) {
                        mlPos[mlBase + k] = -1;
                    }
                } else {
                    uint cnt = 0u;
                    const ulong sm = ml.n0StateMask64;
                    const ulong sv = ml.n0StateVal64;
                    const uint bit = (localK < 32u) ? (1u << localK) : 0u;
                    for (uint k = 0u; k < hw; ++k) {
                        const uint m = start + k;
                        if (sm == 0ULL || (initMolStatePacked[m] & sm) == sv) {
                            mlItems[mlBase + cnt] = (int)m;
                            mlPos[mlBase + k] = (int)cnt;
                            if (bit != 0u) molInMlMask[pBase + m] |= bit;
                            ++cnt;
                        } else {
                            mlPos[mlBase + k] = -1;
                        }
                    }
                    mlCounts[mlIdx * batchSize + trajectory] = cnt;
                }
            } else {
                for (uint k = 0u; k < hw; ++k) {
                    mlPos[mlBase + k] = -1;
                }
            }
        }
    }
    if (!(initHasNoBonds && packedStates)) {
        for (uint t = 0u; t < params.numTypes; ++t) {
            const uint start = typeOffsets[t];
            const uint hw = typeHighWater[t * batchSize + trajectory];
            for (uint m = start; m < start + hw; ++m) {
                if (alive[pBase + m] == 0) continue;
                refreshMolecule(trajectory, pBase, packedStates, (int)m, (int)t, 0xFFFFFFFFu,
                                params, typeOffsets,
                                typeMlOffsets, typeMlIndices, mlAnchorSiteMask,
                                constraints, matchLists, slotType, alive, molBoundMask,
                                molStatePacked, siteState, siteBondPacked,
                                mlItems, mlPos, mlCounts);
            }
        }
    }

    PCG32 rng;
    const ulong key = params.baseSeed + (ulong)trajectory * 2ULL;
    rng.init(splitmix64(key), splitmix64(key + 1ULL));

    const bool hasDynamicRules = (params.hasDynamicRules != 0u);
    ulong events = 0ULL;
    ulong nullEvents = 0ULL;
    const ulong maxNullEvents = max((ulong)params.maxEvents * 8ULL, 64ULL);
    float t_hi = 0.0f;
    float t_lo = 0.0f;
    uint stagnantTimeSteps = 0u;

    for (uint outIdx = 0; outIdx < params.numOutputs; ++outIdx) {
        const float targetTime = sampleTimes[outIdx];
        for (;;) {
            if ((t_hi + t_lo) >= targetTime) {
                t_hi = targetTime;
                t_lo = 0.0f;
                break;
            }
            float total = 0.0f;
            if (!hasDynamicRules) {
                for (uint r = 0; r < params.numRules; ++r) {
                    total += computeStaticRuleProp(trajectory, batchSize, rules[r], mlCounts);
                }
            } else {
                ulong mask = params.dynamicObsMask;
                while (mask != 0ULL) {
                    const uint oi = (uint)ctz(mask);
                    mask &= (mask - 1ULL);
                    if (oi >= params.numObservables) break;
                    bool bfsOverflow = false;
                    const float obsVal = evalObservable(
                        trajectory, pBase, packedStates, oi, params, typeOffsets, typeHighWater,
                        typeLiveCount, typeSiteCounts, obsDirectMl, obsDirectWeight, mlCounts,
                        constraints, obsNodes, obsBonds, obsTerms,
                        observables, slotType, alive, molBoundMask, molStatePacked, siteState,
                        siteBondPacked, bfsQ, bfsMark, bfsEpoch, bfsOverflow);
                    if (bfsOverflow) {
                        errorFlags[trajectory] = 4u;
                        eventCounts[trajectory] = events;
                        return;
                    }
                    obsValuesBits[oi * batchSize + trajectory] = as_type<uint>(obsVal);
                }
                for (uint r = 0; r < params.numRules; ++r) {
                    const GpuGraphRule rule = rules[r];
                    const uint c0 = mlCounts[rule.matchList0 * batchSize + trajectory];
                    float countF = 0.0f;
                    if (rule.isTwoComponent == 0u) {
                        countF = (float)c0;
                    } else if (rule.isInterchangeable != 0u) {
                        countF = (c0 > 1u) ? (0.5f * (float)c0 * (float)(c0 - 1u)) : 0.0f;
                    } else {
                        const uint c1 = mlCounts[rule.matchList1 * batchSize + trajectory];
                        countF = (float)c0 * (float)c1;
                    }
                    if ((rule.pad0 & 0x04u) != 0u) {
                        countF *= 0.5f;
                    }
                    if (!(countF > 0.0f)) {
                        rulePropsBits[r * batchSize + trajectory] = 0u;
                        continue;
                    }
                    float rate = rule.rate;
                    if (rule.isDynamicRate != 0u) {
                        bool usedLut = false;
                        if (packedStates) {
                            const uint lLen = ruleLutLen[r];
                            if (lLen > 0u) {
                                const uint oIdx = ruleLutObsIdx[r];
                                const float ovF = (oIdx == 0xFFFFFFFFu)
                                    ? 0.0f
                                    : as_type<float>(obsValuesBits[oIdx * batchSize + trajectory]);
                                if (ovF >= 0.0f && ovF < (float)lLen) {
                                    const uint ovU = (uint)ovF;
                                    if ((float)ovU == ovF) {
                                        rate = rateLut[ruleLutOffset[r] + ovU];
                                        if (rate < 0.0f) {
                                            errorFlags[trajectory] = 3u;
                                            eventCounts[trajectory] = events;
                                            return;
                                        }
                                        usedLut = true;
                                    }
                                }
                            }
                        }
                        if (!usedLut) {
                            bool ok = true;
                            rate = evalVm(rule.vmOffset, rule.vmLen, vmCode,
                                          obsValuesBits, batchSize, trajectory, ok);
                            if (!ok) {
                                errorFlags[trajectory] = 3u;
                                eventCounts[trajectory] = events;
                                return;
                            }
                        }
                    }
                    const float prop = (rule.isTotalRate != 0u) ? rate : (rate * countF);
                    rulePropsBits[r * batchSize + trajectory] = as_type<uint>(prop);
                    total += prop;
                }
            }
            if (!(total > 0.0f)) {
                t_hi = targetTime;
                t_lo = 0.0f;
                break;
            }
            const float u1 = rng.next_float01();
            const float dt = -log(u1) / total;
            if (isnan(dt) || dt < 0.0f) {
                errorFlags[trajectory] = 5u;
                eventCounts[trajectory] = events;
                return;
            }
            // Compensated double-float (Knuth TwoSum) clock avoids spurious float32
            // time+dt==time stagnation on stiff models while still failing closed if
            // the compensated clock cannot advance across 1024 consecutive events.
            const float next_s = t_hi + dt;
            const float next_v = next_s - t_hi;
            const float next_e = (t_hi - (next_s - next_v)) + (dt - next_v) + t_lo;
            const float next_hi = next_s + next_e;
            const float next_lo = next_e - (next_hi - next_s);
            const float nextTime = next_hi + next_lo;
            if (nextTime > targetTime) {
                t_hi = targetTime;
                t_lo = 0.0f;
                break;
            }
            if (!isfinite(nextTime)) {
                errorFlags[trajectory] = 5u;
                eventCounts[trajectory] = events;
                return;
            }
            if (next_hi == t_hi && next_lo == t_lo) {
                if (++stagnantTimeSteps >= 1024u) {
                    errorFlags[trajectory] = 5u;
                    eventCounts[trajectory] = events;
                    return;
                }
            } else {
                stagnantTimeSteps = 0u;
            }
            t_hi = next_hi;
            t_lo = next_lo;
            if (events >= (ulong)params.maxEvents) {
                errorFlags[trajectory] = 1u;
                eventCounts[trajectory] = events;
                return;
            }

            const float pick = rng.next_float01() * total;
            float cum = 0.0f;
            uint selectedRule = params.numRules;
            uint lastPositive = params.numRules;
            for (uint r = 0; r < params.numRules; ++r) {
                const float prop = hasDynamicRules
                    ? as_type<float>(rulePropsBits[r * batchSize + trajectory])
                    : computeStaticRuleProp(trajectory, batchSize, rules[r], mlCounts);
                if (!(prop > 0.0f)) continue;
                lastPositive = r;
                cum += prop;
                if (cum >= pick) { selectedRule = r; break; }
            }
            if (selectedRule == params.numRules) selectedRule = lastPositive;
            if (selectedRule >= params.numRules) {
                if (++nullEvents >= maxNullEvents) {
                    errorFlags[trajectory] = 1u;
                    eventCounts[trajectory] = events;
                    return;
                }
                continue;
            }
            const GpuGraphRule rule = rules[selectedRule];
            const CompiledMatchList ml0 = matchLists[rule.matchList0];
            const uint c0 = mlCounts[rule.matchList0 * batchSize + trajectory];
            if (c0 == 0u) {
                if (++nullEvents >= maxNullEvents) {
                    errorFlags[trajectory] = 1u;
                    eventCounts[trajectory] = events;
                    return;
                }
                continue;
            }
            const int m0 = mlItems[mlBaseAll + ml0.listOffset + rng.next_bounded(c0)];

            int nodes[4];
            for (uint i = 0; i < 4; ++i) nodes[i] = -1;
            nodes[0] = m0;
            if (rule.isTwoComponent != 0u) {
                const CompiledMatchList ml1 = matchLists[rule.matchList1];
                const uint c1 = mlCounts[rule.matchList1 * batchSize + trajectory];
                if (c1 == 0u) {
                    if (++nullEvents >= maxNullEvents) {
                        errorFlags[trajectory] = 1u;
                        eventCounts[trajectory] = events;
                        return;
                    }
                    continue;
                }
                int m1 = mlItems[mlBaseAll + ml1.listOffset + rng.next_bounded(c1)];
                if (m1 == m0) {
                    if (rule.isInterchangeable != 0u && c1 > 1u) {
                        const uint idx0 = (uint)mlPos[mlBaseAll + ml0.listOffset + ((uint)m0 - typeOffsets[(uint)ml0.anchorType])];
                        uint idx1 = rng.next_bounded(c1 - 1u);
                        if (idx1 >= idx0) ++idx1;
                        m1 = mlItems[mlBaseAll + ml1.listOffset + idx1];
                    } else {
                        // Exact Gillespie thinning null event for identical-particle collision.
                        if (++nullEvents >= maxNullEvents) {
                            errorFlags[trajectory] = 1u;
                            eventCounts[trajectory] = events;
                            return;
                        }
                        continue;
                    }
                }
                nodes[1] = m1;
            } else if (ml0.partnerType >= 0) {
                const int bp = siteBondPacked[(pBase + (uint)m0) * params.maxSites + (uint)ml0.bondSite0];
                nodes[1] = (bp >= 0) ? (bp >> 3) : -1;
            }

            // Enforce reactant DifferentComplex ('+') molecularity via exact Gillespie thinning.
            if ((rule.pad0 & 0x01u) != 0u && rule.isTwoComponent != 0u) {
                bool bfsOverflow = false;
                const bool same = areInSameComplex(
                    pBase, params.maxSites, params.totalCapacity, nodes[0], nodes[1],
                    -1, -1, -1, -1,
                    alive, molBoundMask, siteBondPacked,
                    bfsQ, bfsMark, bfsEpoch, bfsOverflow);
                if (bfsOverflow) {
                    errorFlags[trajectory] = 4u;
                    eventCounts[trajectory] = events;
                    return;
                }
                if (same) {
                    if (++nullEvents >= maxNullEvents) {
                        errorFlags[trajectory] = 1u;
                        eventCounts[trajectory] = events;
                        return;
                    }
                    continue;
                }
            }
            // Enforce product DifferentComplex ('+') molecularity on unbind (forbids ring opening).
            if ((rule.pad0 & 0x02u) != 0u && ml0.partnerType >= 0) {
                bool bfsOverflow = false;
                const bool stillSame = areInSameComplex(
                    pBase, params.maxSites, params.totalCapacity, nodes[0], nodes[1],
                    nodes[0], (int)ml0.bondSite0, nodes[1], (int)ml0.bondSite1,
                    alive, molBoundMask, siteBondPacked,
                    bfsQ, bfsMark, bfsEpoch, bfsOverflow);
                if (bfsOverflow) {
                    errorFlags[trajectory] = 4u;
                    eventCounts[trajectory] = events;
                    return;
                }
                if (stillSame) {
                    if (++nullEvents >= maxNullEvents) {
                        errorFlags[trajectory] = 1u;
                        eventCounts[trajectory] = events;
                        return;
                    }
                    continue;
                }
            }

            if (rule.filterCount > 0u) {
                bool filterPassed = true;
                for (uint fi = 0u; fi < (uint)rule.filterCount; ++fi) {
                    const GpuRuleFilter filt = ruleFilters[rule.filterOffset + fi];
                    const int root = nodes[filt.reactantNode];
                    if (root < 0) { filterPassed = false; break; }
                    if (++bfsEpoch == 0u) {
                        for (uint zi = 0u; zi < params.totalCapacity; ++zi) bfsMark[zi] = 0u;
                        bfsEpoch = 1u;
                    }
                    uint compHead = 0u, compTail = 0u;
                    bfsMark[(uint)root] = bfsEpoch;
                    bfsQ[compTail++] = root;
                    while (compHead < compTail) {
                        const int cur = bfsQ[compHead++];
                        uint bm = (uint)molBoundMask[pBase + (uint)cur];
                        const uint curBase = (pBase + (uint)cur) * params.maxSites;
                        while (bm != 0u) {
                            const uint s = ctz(bm);
                            bm &= (bm - 1u);
                            const int bp = siteBondPacked[curBase + s];
                            if (bp < 0) continue;
                            const int p = bp >> 3;
                            if (alive[pBase + (uint)p] == 0) continue;
                            if (bfsMark[(uint)p] != bfsEpoch) {
                                if (compTail >= params.totalCapacity) {
                                    errorFlags[trajectory] = 4u;
                                    eventCounts[trajectory] = events;
                                    return;
                                }
                                bfsMark[(uint)p] = bfsEpoch;
                                bfsQ[compTail++] = p;
                            }
                        }
                    }
                    bool anyMatched = false;
                    for (uint ti = 0u; ti < filt.termCount; ++ti) {
                        const GpuObsTermDef term = obsTerms[filt.termOffset + ti];
                        for (uint ci = 0u; ci < compTail; ++ci) {
                            if (matchObsTermFromRoot(pBase, params.maxSites, packedStates, bfsQ[ci], term,
                                                     obsNodes, obsBonds, constraints, typeSiteCounts,
                                                     slotType, alive, molBoundMask, molStatePacked, siteState, siteBondPacked,
                                                     false)) {
                                anyMatched = true;
                                break;
                            }
                        }
                        if (anyMatched) break;
                    }
                    if ((filt.include != 0u && !anyMatched) || (filt.include == 0u && anyMatched)) {
                        filterPassed = false;
                        break;
                    }
                }
                if (!filterPassed) {
                    if (++nullEvents >= maxNullEvents) {
                        errorFlags[trajectory] = 1u;
                        eventCounts[trajectory] = events;
                        return;
                    }
                    continue;
                }
            }

            if ((rule.pad0 & 0x08u) != 0u) {
                bool dedupRejected = false;
                for (uint ai = 0u; ai < rule.actionCount && !dedupRejected; ++ai) {
                    const GpuRuleAction act = actions[rule.actionOffset + ai];
                    if (act.kind != 5u) continue;
                    const int root = nodes[act.targetNode];
                    if (root < 0) { dedupRejected = true; break; }
                    if (++bfsEpoch == 0u) {
                        for (uint zi = 0u; zi < params.totalCapacity; ++zi) bfsMark[zi] = 0u;
                        bfsEpoch = 1u;
                    }
                    uint compHead = 0u, compTail = 0u;
                    bfsMark[(uint)root] = bfsEpoch;
                    bfsQ[compTail++] = root;
                    while (compHead < compTail) {
                        const int cur = bfsQ[compHead++];
                        uint bm = (uint)molBoundMask[pBase + (uint)cur];
                        const uint curBase = (pBase + (uint)cur) * params.maxSites;
                        while (bm != 0u) {
                            const uint s = ctz(bm);
                            bm &= (bm - 1u);
                            const int bp = siteBondPacked[curBase + s];
                            if (bp < 0) continue;
                            const int p = bp >> 3;
                            if (alive[pBase + (uint)p] == 0) continue;
                            if (bfsMark[(uint)p] != bfsEpoch) {
                                if (compTail >= params.totalCapacity) {
                                    errorFlags[trajectory] = 4u;
                                    eventCounts[trajectory] = events;
                                    return;
                                }
                                bfsMark[(uint)p] = bfsEpoch;
                                bfsQ[compTail++] = p;
                            }
                        }
                    }
                    if (rule.isTwoComponent == 0u) {
                        const uint rFirst = (uint)act.site;
                        const uint rEnd = rFirst + (uint)act.partnerSite;
                        for (uint rp = rFirst; rp < rEnd && !dedupRejected; ++rp) {
                            if (rp > selectedRule) break;
                            const CompiledMatchList mlP = matchLists[rules[rp].matchList0];
                            for (uint ci = 0u; ci < compTail; ++ci) {
                                const int p = bfsQ[ci];
                                if (rp == selectedRule && p >= m0) continue;
                                if ((int)slotType[(uint)p] != mlP.anchorType) continue;
                                const uint localIdx = (uint)p - typeOffsets[(uint)mlP.anchorType];
                                if (mlPos[mlBaseAll + mlP.listOffset + localIdx] >= 0) {
                                    dedupRejected = true;
                                    break;
                                }
                            }
                        }
                    } else {
                        const uint mlIdx = (act.targetNode == 0u) ? rule.matchList0 : rule.matchList1;
                        const int selfMol = nodes[act.targetNode];
                        const CompiledMatchList mlP = matchLists[mlIdx];
                        for (uint ci = 0u; ci < compTail; ++ci) {
                            const int p = bfsQ[ci];
                            if (p >= selfMol) continue;
                            if ((int)slotType[(uint)p] != mlP.anchorType) continue;
                            const uint localIdx = (uint)p - typeOffsets[(uint)mlP.anchorType];
                            if (mlPos[mlBaseAll + mlP.listOffset + localIdx] >= 0) {
                                dedupRejected = true;
                                break;
                            }
                        }
                    }
                }
                if (dedupRejected) {
                    if (++nullEvents >= maxNullEvents) {
                        errorFlags[trajectory] = 1u;
                        eventCounts[trajectory] = events;
                        return;
                    }
                    continue;
                }
            }

            uint extraTouchedCount = 0u;
            bool touchedEpochReady = false;
            bool touchedOverflow = false;
            bool hasLifecycleAction = false;
            uint n0Mask = 0u;
            uint n1Mask = 0u;
            if ((params.pad0 & 1u) != 0u) {
                for (uint ni = 0; ni < 2u; ++ni) {
                    const int rn = nodes[ni];
                    if (rn < 0) continue;
                    uint bm = (uint)molBoundMask[pBase + (uint)rn];
                    if (bm == 0u) continue;
                    const uint mBase = (pBase + (uint)rn) * params.maxSites;
                    while (bm != 0u) {
                        const uint s = ctz(bm);
                        bm &= (bm - 1u);
                        const int bp = siteBondPacked[mBase + s];
                        if (bp < 0) continue;
                        const int nb = bp >> 3;
                        if (nb == nodes[0] || nb == nodes[1]) continue;
                        if (typeHasPartnerMl[(uint)slotType[(uint)nb]] != 0u) {
                            addExtraTouched(touchedBuf, touchedMark, touchedEpoch, touchedEpochReady,
                                            params.totalCapacity, extraTouchedCount,
                                            nodes[0], nodes[1], nb, touchedOverflow);
                        }
                    }
                }
            }

            // Apply actions.
            if (rule.createdCount != 0u) {
            for (uint ai = 0; ai < rule.actionCount; ++ai) {
                const GpuRuleAction act = actions[rule.actionOffset + ai];
                if (act.kind == 3u) {
                    const uint t = (uint)act.value;
                    const uint start = typeOffsets[t];
                    const uint cap = typeCaps[t];
                    const uint hwIdx = t * batchSize + trajectory;
                    const uint hw = typeHighWater[hwIdx];
                    const uint liveCnt = typeLiveCount[hwIdx];
                    int slot = -1;
                    if (liveCnt < hw) {
                        if (params.maxSites >= 1u) {
                            const int fh = typeFreeHead[hwIdx];
                            if (fh >= 0) {
                                slot = fh;
                                typeFreeHead[hwIdx] = siteBondPacked[(pBase + (uint)fh) * params.maxSites];
                            }
                        }
                        if (slot < 0) {
                            for (uint cand = start; cand < start + hw; ++cand) {
                                if (alive[pBase + cand] == 0) { slot = (int)cand; break; }
                            }
                        }
                    }
                    if (slot < 0 && hw < cap) {
                        const uint newSlot = start + hw;
                        typeHighWater[hwIdx] = hw + 1u;
                        bfsMark[newSlot] = 0u;
                        touchedMark[newSlot] = 0u;
                        const uint mlBegin = typeMlOffsets[t];
                        const uint mlEnd = typeMlOffsets[t + 1u];
                        for (uint ki = mlBegin; ki < mlEnd; ++ki) {
                            const CompiledMatchList ml = matchLists[typeMlIndices[ki]];
                            mlPos[mlBaseAll + ml.listOffset + hw] = -1;
                        }
                        slot = (int)newSlot;
                    }
                    if (slot < 0) {
                        errorFlags[trajectory] = 2u;
                        eventCounts[trajectory] = events;
                        return;
                    }
                    alive[pBase + (uint)slot] = 1;
                    typeLiveCount[hwIdx] = liveCnt + 1u;
                    molBoundMask[pBase + (uint)slot] = 0u;
                    if (packedStates) {
                        molStatePacked[pBase + (uint)slot] = 0ULL;
                        molInMlMask[pBase + (uint)slot] = 0u;
                    } else {
                        for (uint s = 0; s < params.maxSites; ++s) {
                            siteState[(pBase + (uint)slot) * params.maxSites + s] = 0;
                        }
                    }
                    const int prevSlot = nodes[act.targetNode];
                    nodes[act.targetNode] = slot;
                    hasLifecycleAction = true;
                    if (act.targetNode == 0u) n0Mask = 0xFFFFFFFFu;
                    else if (act.targetNode == 1u) n1Mask = 0xFFFFFFFFu;
                    if (prevSlot >= 0 && prevSlot != slot) {
                        addExtraTouched(touchedBuf, touchedMark, touchedEpoch, touchedEpochReady,
                                        params.totalCapacity, extraTouchedCount,
                                        nodes[0], nodes[1], prevSlot, touchedOverflow);
                    }
                    if (act.targetNode >= 2u) {
                        addExtraTouched(touchedBuf, touchedMark, touchedEpoch, touchedEpochReady,
                                        params.totalCapacity, extraTouchedCount,
                                        nodes[0], nodes[1], slot, touchedOverflow);
                    }
                }
            }
            }
            for (uint ai = 0; ai < rule.actionCount; ++ai) {
                const GpuRuleAction act = actions[rule.actionOffset + ai];
                if (act.kind == 0u) {
                    const int m = nodes[act.targetNode];
                    if (packedStates) {
                        const uint sh = ((uint)act.site) * 8u;
                        const ulong mask = ~(0xFFULL << sh);
                        molStatePacked[pBase + (uint)m] =
                            (molStatePacked[pBase + (uint)m] & mask) | (((ulong)(act.value & 0xFF)) << sh);
                    } else {
                        siteState[(pBase + (uint)m) * params.maxSites + (uint)act.site] = act.value;
                    }
                    const uint sb = siteStateDirtyBit((uint)act.site);
                    if (act.targetNode == 0u) n0Mask |= sb;
                    else if (act.targetNode == 1u) n1Mask |= sb;
                } else if (act.kind == 1u) {
                    const int mA = nodes[act.targetNode];
                    const int mB = nodes[act.partnerNode];
                    const uint iA = (pBase + (uint)mA) * params.maxSites + (uint)act.site;
                    const uint iB = (pBase + (uint)mB) * params.maxSites + (uint)act.partnerSite;
                    siteBondPacked[iA] = (mB << 3) | (int)act.partnerSite;
                    siteBondPacked[iB] = (mA << 3) | (int)act.site;
                    molBoundMask[pBase + (uint)mA] |= (uchar)(1u << (uint)act.site);
                    molBoundMask[pBase + (uint)mB] |= (uchar)(1u << (uint)act.partnerSite);
                    const uint sbA = siteBondDirtyBit((uint)act.site);
                    const uint sbB = siteBondDirtyBit((uint)act.partnerSite);
                    if (act.targetNode == 0u) n0Mask |= sbA;
                    else if (act.targetNode == 1u) n1Mask |= sbA;
                    if (act.partnerNode == 0u) n0Mask |= sbB;
                    else if (act.partnerNode == 1u) n1Mask |= sbB;
                } else if (act.kind == 2u) {
                    const int mA = nodes[act.targetNode];
                    const int mB = nodes[act.partnerNode];
                    const uint iA = (pBase + (uint)mA) * params.maxSites + (uint)act.site;
                    const uint iB = (pBase + (uint)mB) * params.maxSites + (uint)act.partnerSite;
                    siteBondPacked[iA] = -1;
                    siteBondPacked[iB] = -1;
                    molBoundMask[pBase + (uint)mA] &= (uchar)(~(1u << (uint)act.site));
                    molBoundMask[pBase + (uint)mB] &= (uchar)(~(1u << (uint)act.partnerSite));
                    const uint sbA = siteBondDirtyBit((uint)act.site);
                    const uint sbB = siteBondDirtyBit((uint)act.partnerSite);
                    if (act.targetNode == 0u) n0Mask |= sbA;
                    else if (act.targetNode == 1u) n1Mask |= sbA;
                    if (act.partnerNode == 0u) n0Mask |= sbB;
                    else if (act.partnerNode == 1u) n1Mask |= sbB;
                } else if (act.kind == 4u) {
                    hasLifecycleAction = true;
                    n0Mask = 0xFFFFFFFFu;
                    n1Mask = 0xFFFFFFFFu;
                    const int m = nodes[act.targetNode];
                    uint bm = (uint)molBoundMask[pBase + (uint)m];
                    molBoundMask[pBase + (uint)m] = 0u;
                    while (bm != 0u) {
                        const uint s = ctz(bm);
                        bm &= (bm - 1u);
                        const uint iM = (pBase + (uint)m) * params.maxSites + s;
                        const int bp = siteBondPacked[iM];
                        siteBondPacked[iM] = -1;
                        if (bp >= 0) {
                            const int p = bp >> 3;
                            const uint ps = (uint)(bp & 7);
                            const uint iP = (pBase + (uint)p) * params.maxSites + ps;
                            siteBondPacked[iP] = -1;
                            molBoundMask[pBase + (uint)p] &= (uchar)(~(1u << ps));
                            addExtraTouched(touchedBuf, touchedMark, touchedEpoch, touchedEpochReady,
                                            params.totalCapacity, extraTouchedCount,
                                            nodes[0], nodes[1], p, touchedOverflow);
                            uint pBm = (uint)molBoundMask[pBase + (uint)p];
                            while (pBm != 0u) {
                                const uint ps2 = ctz(pBm);
                                pBm &= (pBm - 1u);
                                const int bp2 = siteBondPacked[(pBase + (uint)p) * params.maxSites + ps2];
                                if (bp2 >= 0) {
                                    const int p2 = bp2 >> 3;
                                    if (p2 != m) {
                                        addExtraTouched(touchedBuf, touchedMark, touchedEpoch, touchedEpochReady,
                                                        params.totalCapacity, extraTouchedCount,
                                                        nodes[0], nodes[1], p2, touchedOverflow);
                                    }
                                }
                            }
                        }
                    }
                    if (alive[pBase + (uint)m] != 0) {
                        alive[pBase + (uint)m] = 0;
                        const uint mt = (uint)slotType[(uint)m];
                        const uint tIdx = mt * batchSize + trajectory;
                        typeLiveCount[tIdx] -= 1u;
                        if (params.maxSites >= 1u) {
                            siteBondPacked[(pBase + (uint)m) * params.maxSites] = typeFreeHead[tIdx];
                            typeFreeHead[tIdx] = m;
                        }
                    }
                } else if (act.kind == 5u) {
                    hasLifecycleAction = true;
                    n0Mask = 0xFFFFFFFFu;
                    n1Mask = 0xFFFFFFFFu;
                    uint dqh = 0u, dqt = 0u;
                    const int root = nodes[act.targetNode];
                    if (root >= 0 && alive[pBase + (uint)root] != 0) {
                        bfsQ[dqt++] = root;
                        alive[pBase + (uint)root] = 0;
                        typeLiveCount[(uint)slotType[(uint)root] * batchSize + trajectory] -= 1u;
                        addExtraTouched(touchedBuf, touchedMark, touchedEpoch, touchedEpochReady,
                                        params.totalCapacity, extraTouchedCount,
                                        nodes[0], nodes[1], root, touchedOverflow);
                        while (dqh < dqt) {
                            const int cur = bfsQ[dqh++];
                            uint bm = (uint)molBoundMask[pBase + (uint)cur];
                            molBoundMask[pBase + (uint)cur] = 0u;
                            while (bm != 0u) {
                                const uint s = ctz(bm);
                                bm &= (bm - 1u);
                                const uint iM = (pBase + (uint)cur) * params.maxSites + s;
                                const int bp = siteBondPacked[iM];
                                siteBondPacked[iM] = -1;
                                if (bp >= 0) {
                                    const int p = bp >> 3;
                                    const uint ps = (uint)(bp & 7);
                                    const uint iP = (pBase + (uint)p) * params.maxSites + ps;
                                    siteBondPacked[iP] = -1;
                                    molBoundMask[pBase + (uint)p] &= (uchar)(~(1u << ps));
                                    if (alive[pBase + (uint)p] != 0) {
                                        if (dqt >= params.totalCapacity) {
                                            errorFlags[trajectory] = 4u;
                                            eventCounts[trajectory] = events;
                                            return;
                                        }
                                        alive[pBase + (uint)p] = 0;
                                        typeLiveCount[(uint)slotType[(uint)p] * batchSize + trajectory] -= 1u;
                                        bfsQ[dqt++] = p;
                                        addExtraTouched(touchedBuf, touchedMark, touchedEpoch, touchedEpochReady,
                                                        params.totalCapacity, extraTouchedCount,
                                                        nodes[0], nodes[1], p, touchedOverflow);
                                    }
                                }
                            }
                            if (params.maxSites >= 1u) {
                                const uint mt = (uint)slotType[(uint)cur];
                                const uint tIdx = mt * batchSize + trajectory;
                                siteBondPacked[(pBase + (uint)cur) * params.maxSites] = typeFreeHead[tIdx];
                                typeFreeHead[tIdx] = cur;
                            }
                        }
                    }
                }
            }
            if (touchedOverflow) {
                errorFlags[trajectory] = 4u;
                eventCounts[trajectory] = events;
                return;
            }
            if (n1Mask != 0u) n0Mask |= 0x40000000u;
            if (n0Mask != 0u) n1Mask |= 0x40000000u;
            const uint otherMask = hasLifecycleAction ? 0xFFFFFFFFu : 0x40000000u;
            const uint totalRefresh = 2u + extraTouchedCount;
            for (uint ti = 0; ti < totalRefresh; ++ti) {
                const int m = (ti == 0u) ? nodes[0] : ((ti == 1u) ? nodes[1] : touchedBuf[ti - 2u]);
                if (m < 0) continue;
                const uint dMask = (ti == 0u) ? n0Mask : ((ti == 1u) ? n1Mask : otherMask);
                if (dMask == 0u) continue;
                const int st = (int)slotType[(uint)m];
                refreshMolecule(trajectory, pBase, packedStates, m, st, dMask, params, typeOffsets,
                                typeMlOffsets, typeMlIndices, mlAnchorSiteMask,
                                constraints, matchLists, slotType, alive, molBoundMask,
                                molStatePacked, siteState, siteBondPacked,
                                mlItems, mlPos, mlCounts);
            }
            ++events;
        }

        for (uint oi = 0; oi < params.numObservables; ++oi) {
            bool bfsOverflow = false;
            const float val = evalObservable(
                trajectory, pBase, packedStates, oi, params, typeOffsets, typeHighWater,
                typeLiveCount, typeSiteCounts, obsDirectMl, obsDirectWeight, mlCounts,
                constraints, obsNodes, obsBonds, obsTerms,
                observables, slotType, alive, molBoundMask, molStatePacked, siteState,
                siteBondPacked, bfsQ, bfsMark, bfsEpoch, bfsOverflow);
            if (bfsOverflow) {
                errorFlags[trajectory] = 4u;
                eventCounts[trajectory] = events;
                return;
            }
            outputs[(trajectory * params.numOutputs + outIdx) * params.numObservables + oi] = val;
        }
    }
    eventCounts[trajectory] = events;
}

inline bool particleMatchesListStaticHoisted(
    uint pBase,
    uint maxSites,
    int mol,
    uchar bm0,
    ulong st0,
    CompiledMatchList ml,
    constant ushort* slotType,
    device const uchar* molBoundMask,
    device const ulong* molStatePacked,
    device const int* siteBondPacked)
{
    if ((bm0 & ml.n0FreeMask) != 0u) return false;
    if ((bm0 & ml.n0BoundMask) != ml.n0BoundMask) return false;
    if (ml.n0StateMask64 != 0ULL) {
        if ((st0 & ml.n0StateMask64) != ml.n0StateVal64) return false;
    }
    if (ml.partnerType < 0) return true;
    if ((bm0 & (uchar)(1u << (uint)ml.bondSite0)) == 0u) return false;
    const int bp = siteBondPacked[(pBase + (uint)mol) * maxSites + (uint)ml.bondSite0];
    if (bp < 0) return false;
    const int partner = bp >> 3;
    if (partner == mol || (bp & 7) != (int)ml.bondSite1) return false;
    if ((int)slotType[(uint)partner] != ml.partnerType) return false;
    const uchar bm1 = molBoundMask[pBase + (uint)partner];
    if ((bm1 & ml.n1FreeMask) != 0u) return false;
    if ((bm1 & ml.n1BoundMask) != ml.n1BoundMask) return false;
    if (ml.n1StateMask64 != 0ULL) {
        if ((molStatePacked[pBase + (uint)partner] & ml.n1StateMask64) != ml.n1StateVal64) return false;
    }
    return true;
}

inline void addMatchListU16(
    uint traj,
    constant GraphSimParams& params,
    uint mlIdx,
    uint listOffset,
    uint typeOffset,
    int mol,
    device ushort* mlItems,
    device ushort* mlPos,
    device uint* mlCounts)
{
    const uint localIdx = (uint)mol - typeOffset;
    const uint mlBase = traj * params.totalMatchListSlots + listOffset;
    const uint cntIdx = mlIdx * params.batchSize + traj;
    const uint n = mlCounts[cntIdx];
    mlItems[mlBase + n] = (ushort)mol;
    mlPos[mlBase + localIdx] = (ushort)n;
    mlCounts[cntIdx] = n + 1u;
}

inline void removeMatchListU16(
    uint traj,
    constant GraphSimParams& params,
    uint mlIdx,
    uint listOffset,
    uint typeOffset,
    int mol,
    device ushort* mlItems,
    device ushort* mlPos,
    device uint* mlCounts)
{
    const uint localIdx = (uint)mol - typeOffset;
    const uint mlBase = traj * params.totalMatchListSlots + listOffset;
    const uint cntIdx = mlIdx * params.batchSize + traj;
    const uint pos = (uint)mlPos[mlBase + localIdx];
    const uint lastIdx = mlCounts[cntIdx] - 1u;
    const ushort lastMol = mlItems[mlBase + lastIdx];
    mlItems[mlBase + pos] = lastMol;
    const uint lastLocal = (uint)lastMol - typeOffset;
    mlPos[mlBase + lastLocal] = (ushort)pos;
    mlPos[mlBase + localIdx] = 0xFFFFu;
    mlCounts[cntIdx] = lastIdx;
}

inline bool updateMatchListU16(
    uint traj,
    constant GraphSimParams& params,
    uint mlIdx,
    CompiledMatchList ml,
    uint typeOffset,
    int mol,
    bool shouldContain,
    device ushort* mlItems,
    device ushort* mlPos,
    device uint* mlCounts)
{
    const uint localIdx = (uint)mol - typeOffset;
    const uint mlBase = traj * params.totalMatchListSlots + ml.listOffset;
    const uint cntIdx = mlIdx * params.batchSize + traj;
    const ushort pos = mlPos[mlBase + localIdx];
    if (shouldContain) {
        if (pos == 0xFFFFu) {
            const uint n = mlCounts[cntIdx];
            mlItems[mlBase + n] = (ushort)mol;
            mlPos[mlBase + localIdx] = (ushort)n;
            mlCounts[cntIdx] = n + 1u;
            return true;
        }
    } else {
        if (pos != 0xFFFFu) {
            const uint lastIdx = mlCounts[cntIdx] - 1u;
            const ushort lastMol = mlItems[mlBase + lastIdx];
            mlItems[mlBase + (uint)pos] = lastMol;
            const uint lastLocal = (uint)lastMol - typeOffset;
            mlPos[mlBase + lastLocal] = pos;
            mlPos[mlBase + localIdx] = 0xFFFFu;
            mlCounts[cntIdx] = lastIdx;
            return true;
        }
    }
    return false;
}

inline float computeStaticRulePropTg(
    uint tid,
    uint tgStride,
    GpuGraphRule rule,
    threadgroup const ushort* tgMlCounts)
{
    const uint c0 = (uint)tgMlCounts[rule.matchList0 * tgStride + tid];
    if (c0 == 0u) return 0.0f;
    float countF = 0.0f;
    if (rule.isTwoComponent == 0u) {
        countF = (float)c0;
    } else if (rule.isInterchangeable != 0u) {
        if (c0 <= 1u) return 0.0f;
        countF = 0.5f * (float)c0 * (float)(c0 - 1u);
    } else {
        const uint c1 = (uint)tgMlCounts[rule.matchList1 * tgStride + tid];
        if (c1 == 0u) return 0.0f;
        countF = (float)c0 * (float)c1;
    }
    if ((rule.pad0 & 0x04u) != 0u) countF *= 0.5f;
    if (!(countF > 0.0f)) return 0.0f;
    return (rule.isTotalRate != 0u) ? rule.rate : (rule.rate * countF);
}

inline void addMatchListU16Tg(
    uint traj,
    uint tid,
    uint tgStride,
    constant GraphSimParams& params,
    uint mlIdx,
    uint listOffset,
    uint typeOffset,
    int mol,
    device ushort* mlItems,
    device ushort* mlPos,
    threadgroup ushort* tgMlCounts)
{
    const uint localIdx = (uint)mol - typeOffset;
    const uint mlBase = traj * params.totalMatchListSlots + listOffset;
    const uint cntIdx = mlIdx * tgStride + tid;
    const uint n = (uint)tgMlCounts[cntIdx];
    mlItems[mlBase + n] = (ushort)mol;
    mlPos[mlBase + localIdx] = (ushort)n;
    tgMlCounts[cntIdx] = (ushort)(n + 1u);
}

inline void removeMatchListU16Tg(
    uint traj,
    uint tid,
    uint tgStride,
    constant GraphSimParams& params,
    uint mlIdx,
    uint listOffset,
    uint typeOffset,
    int mol,
    device ushort* mlItems,
    device ushort* mlPos,
    threadgroup ushort* tgMlCounts)
{
    const uint localIdx = (uint)mol - typeOffset;
    const uint mlBase = traj * params.totalMatchListSlots + listOffset;
    const uint cntIdx = mlIdx * tgStride + tid;
    const uint pos = (uint)mlPos[mlBase + localIdx];
    const uint lastIdx = (uint)tgMlCounts[cntIdx] - 1u;
    const ushort lastMol = mlItems[mlBase + lastIdx];
    mlItems[mlBase + pos] = lastMol;
    const uint lastLocal = (uint)lastMol - typeOffset;
    mlPos[mlBase + lastLocal] = (ushort)pos;
    mlPos[mlBase + localIdx] = 0xFFFFu;
    tgMlCounts[cntIdx] = (ushort)lastIdx;
}

inline bool updateMatchListU16Tg(
    uint traj,
    uint tid,
    uint tgStride,
    constant GraphSimParams& params,
    uint mlIdx,
    CompiledMatchList ml,
    uint typeOffset,
    int mol,
    bool shouldContain,
    device ushort* mlItems,
    device ushort* mlPos,
    threadgroup ushort* tgMlCounts)
{
    const uint localIdx = (uint)mol - typeOffset;
    const uint mlBase = traj * params.totalMatchListSlots + ml.listOffset;
    const uint cntIdx = mlIdx * tgStride + tid;
    const ushort pos = mlPos[mlBase + localIdx];
    if (shouldContain) {
        if (pos == 0xFFFFu) {
            const uint n = (uint)tgMlCounts[cntIdx];
            mlItems[mlBase + n] = (ushort)mol;
            mlPos[mlBase + localIdx] = (ushort)n;
            tgMlCounts[cntIdx] = (ushort)(n + 1u);
            return true;
        }
    } else {
        if (pos != 0xFFFFu) {
            const uint lastIdx = (uint)tgMlCounts[cntIdx] - 1u;
            const ushort lastMol = mlItems[mlBase + lastIdx];
            mlItems[mlBase + (uint)pos] = lastMol;
            const uint lastLocal = (uint)lastMol - typeOffset;
            mlPos[mlBase + lastLocal] = pos;
            mlPos[mlBase + localIdx] = 0xFFFFu;
            tgMlCounts[cntIdx] = (ushort)lastIdx;
            return true;
        }
    }
    return false;
}

kernel void nfnext_graph_static_fast(
    constant GraphSimParams& params [[buffer(0)]],
    constant uint* typeMeta [[buffer(1)]],
    device int* scratchQueue [[buffer(2)]],
    device uint* scratchMark [[buffer(3)]],
    constant char* initAlive [[buffer(4)]],
    constant ushort* slotType [[buffer(5)]],
    constant ulong* initMolStatePacked [[buffer(6)]],
    constant int* initSiteState [[buffer(7)]],
    constant int* initSiteBondPacked [[buffer(8)]],
    constant GpuSiteConstraint* constraints [[buffer(9)]],
    constant CompiledMatchList* matchLists [[buffer(10)]],
    constant GpuRuleAction* actions [[buffer(11)]],
    constant GpuGraphRule* rules [[buffer(12)]],
    constant GpuVmInstr* vmCode [[buffer(13)]],
    constant GpuObsPatternNode* obsNodes [[buffer(14)]],
    constant GpuObsPatternBond* obsBonds [[buffer(15)]],
    constant GpuObsTermDef* obsTerms [[buffer(16)]],
    constant GpuObsDef* observables [[buffer(17)]],
    constant float* sampleTimes [[buffer(18)]],
    device char* alive [[buffer(19)]],
    device uchar* molBoundMask [[buffer(20)]],
    device ulong* molStatePacked [[buffer(21)]],
    device uint* molInMlMask [[buffer(22)]],
    device int* siteBondPacked [[buffer(23)]],
    device ushort* mlItems [[buffer(24)]],
    device ushort* mlPos [[buffer(25)]],
    device uint* mlCounts [[buffer(26)]],
    device float* outputs [[buffer(27)]],
    device ulong* eventCounts [[buffer(28)]],
    device uint* errorFlags [[buffer(29)]],
    constant GpuRuleFilter* ruleFilters [[buffer(30)]],
    threadgroup uchar* tgMem [[threadgroup(0)]],
    uint trajectory [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]])
{
    if (trajectory >= params.batchSize) return;
    const bool useTg = ((params.pad0 & 0x08u) != 0u);
    const uint tgStride = tgSize;
    threadgroup float* tgRuleProps = (threadgroup float*)tgMem;
    threadgroup ushort* tgMlCounts = (threadgroup ushort*)(tgRuleProps + params.numRules * tgStride);

    constant uint* typeOffsets = typeMeta;
    constant uint* typeCaps = typeMeta + params.numTypes;
    constant uint* typeSiteCounts = typeMeta + params.numTypes * 2u;
    constant uint* typeMlOffsets = typeMeta + params.numTypes * 3u;
    constant uint* typeMlIndices = typeMlOffsets + (params.numTypes + 1u);
    constant uint* obsDirectMl = typeMlIndices + params.numMatchLists;
    constant uint* obsDirectWeight = obsDirectMl + params.numObservables;
    constant uint* mlAnchorSiteMask = obsDirectWeight + params.numObservables;
    constant uint* typeHasPartnerMl = mlAnchorSiteMask + params.numMatchLists;
    constant uint* mlDepRuleOffsets = typeHasPartnerMl + params.numTypes;
    constant uint* mlDepRuleIndices = mlDepRuleOffsets + (params.numMatchLists + 1u);
    constant uint* typeDirtyMlMask = mlDepRuleIndices + mlDepRuleOffsets[params.numMatchLists] + params.numRules * 3u;

    const uint batchSize = params.batchSize;
    const bool initHasNoBonds = ((params.pad0 & 0x04u) != 0u);
    const uint pBase = trajectory * params.totalCapacity;
    const uint sBase = pBase * params.maxSites;
    device int* bfsQ = scratchQueue + pBase * 2u;
    device int* touchedBuf = bfsQ + params.totalCapacity;
    device uint* bfsMark = scratchMark + pBase * 2u;
    device uint* touchedMark = bfsMark + params.totalCapacity;
    device uint* typeHighWater = scratchMark + batchSize * params.totalCapacity * 2u;
    device uint* typeLiveCount = typeHighWater + params.numTypes * batchSize;
    device uint* rulePropsBits = typeLiveCount + params.numTypes * batchSize;
    uint bfsEpoch = 0u;
    uint touchedEpoch = 0u;

    const uint mlBaseAll = trajectory * params.totalMatchListSlots;
    for (uint mlIdx = 0u; mlIdx < params.numMatchLists; ++mlIdx) {
        if (useTg) tgMlCounts[mlIdx * tgStride + tid] = 0u;
        else mlCounts[mlIdx * batchSize + trajectory] = 0u;
    }
    for (uint t = 0u; t < params.numTypes; ++t) {
        const uint start = typeOffsets[t];
        const uint cap = typeCaps[t];
        const uint sc = typeSiteCounts[t];
        uint hw = 0u;
        while (hw < cap && initAlive[start + hw] != 0) ++hw;
        typeHighWater[t * batchSize + trajectory] = hw;
        typeLiveCount[t * batchSize + trajectory] = hw;
        for (uint k = 0u; k < hw; ++k) {
            const uint m = start + k;
            alive[pBase + m] = 1;
            bfsMark[m] = 0u;
            touchedMark[m] = 0u;
            molInMlMask[pBase + m] = 0u;
            molStatePacked[pBase + m] = initMolStatePacked[m];
            if (initHasNoBonds) {
                molBoundMask[pBase + m] = 0u;
            } else {
                uchar bm = 0u;
                for (uint s = 0u; s < sc; ++s) {
                    const uint idx = m * params.maxSites + s;
                    const int bp = initSiteBondPacked[idx];
                    if (bp >= 0) {
                        siteBondPacked[sBase + idx] = bp;
                        bm |= (uchar)(1u << s);
                    }
                }
                molBoundMask[pBase + m] = bm;
            }
        }
        const uint mlBegin = typeMlOffsets[t];
        const uint mlEnd = typeMlOffsets[t + 1u];
        for (uint ki = mlBegin; ki < mlEnd; ++ki) {
            const uint localK = ki - mlBegin;
            const uint mlIdx = typeMlIndices[ki];
            const CompiledMatchList ml = matchLists[mlIdx];
            const uint mlBase = mlBaseAll + ml.listOffset;
            if (initHasNoBonds) {
                if (ml.partnerType >= 0 || ml.n0BoundMask != 0u) {
                    for (uint k = 0u; k < hw; ++k) mlPos[mlBase + k] = 0xFFFFu;
                } else {
                    uint cnt = 0u;
                    const ulong sm = ml.n0StateMask64;
                    const ulong sv = ml.n0StateVal64;
                    const uint bit = (localK < 32u) ? (1u << localK) : 0u;
                    for (uint k = 0u; k < hw; ++k) {
                        const uint m = start + k;
                        if (sm == 0ULL || (initMolStatePacked[m] & sm) == sv) {
                            mlItems[mlBase + cnt] = (ushort)m;
                            mlPos[mlBase + k] = (ushort)cnt;
                            if (bit != 0u) molInMlMask[pBase + m] |= bit;
                            ++cnt;
                        } else {
                            mlPos[mlBase + k] = 0xFFFFu;
                        }
                    }
                    if (useTg) tgMlCounts[mlIdx * tgStride + tid] = (ushort)cnt;
                    else mlCounts[mlIdx * batchSize + trajectory] = cnt;
                }
            } else {
                for (uint k = 0u; k < hw; ++k) mlPos[mlBase + k] = 0xFFFFu;
            }
        }
    }
    if (!initHasNoBonds) {
        for (uint t = 0u; t < params.numTypes; ++t) {
            const uint start = typeOffsets[t];
            const uint hw = typeHighWater[t * batchSize + trajectory];
            const uint mlBegin = typeMlOffsets[t];
            const uint mlEnd = typeMlOffsets[t + 1u];
            for (uint m = start; m < start + hw; ++m) {
                const uchar bm0 = molBoundMask[pBase + m];
                const ulong st0 = molStatePacked[pBase + m];
                uint maskVal = 0u;
                for (uint ki = mlBegin; ki < mlEnd; ++ki) {
                    const uint localK = ki - mlBegin;
                    const uint mlIdx = typeMlIndices[ki];
                    const CompiledMatchList ml = matchLists[mlIdx];
                    const bool ok = particleMatchesListStaticHoisted(
                        pBase, params.maxSites, (int)m, bm0, st0, ml, slotType,
                        molBoundMask, molStatePacked, siteBondPacked);
                    if (ok) {
                        if (useTg) {
                            addMatchListU16Tg(trajectory, tid, tgStride, params, mlIdx, ml.listOffset, start, (int)m,
                                              mlItems, mlPos, tgMlCounts);
                        } else {
                            addMatchListU16(trajectory, params, mlIdx, ml.listOffset, start, (int)m,
                                            mlItems, mlPos, mlCounts);
                        }
                        if (localK < 32u) maskVal |= (1u << localK);
                    }
                }
                molInMlMask[pBase + m] = maskVal;
            }
        }
    }

    PCG32 rng;
    const ulong key = params.baseSeed + (ulong)trajectory * 2ULL;
    rng.init(splitmix64(key), splitmix64(key + 1ULL));

    // Initialize incremental rule propensities for models with >8 rules.
    const bool useIncProps = (params.numRules > 8u);
    float totalProp = 0.0f;
    if (useIncProps) {
        for (uint r = 0u; r < params.numRules; ++r) {
            const float rp = useTg
                ? computeStaticRulePropTg(tid, tgStride, rules[r], tgMlCounts)
                : computeStaticRuleProp(trajectory, batchSize, rules[r], mlCounts);
            if (useTg) tgRuleProps[r * tgStride + tid] = rp;
            else rulePropsBits[r * batchSize + trajectory] = as_type<uint>(rp);
            totalProp += rp;
        }
    }
    bool needResum = false;
    uint propUpdatesSinceResum = 0u;

    ulong events = 0ULL;
    ulong nullEvents = 0ULL;
    const ulong maxNullEvents = max((ulong)params.maxEvents * 8ULL, 64ULL);
    float t_hi = 0.0f;
    float t_lo = 0.0f;
    uint stagnantTimeSteps = 0u;

    for (uint outIdx = 0u; outIdx < params.numOutputs; ++outIdx) {
        const float targetTime = sampleTimes[outIdx];
        for (;;) {
            if ((t_hi + t_lo) >= targetTime) {
                t_hi = targetTime;
                t_lo = 0.0f;
                break;
            }
            float total = 0.0f;
            if (useIncProps) {
                if (needResum || propUpdatesSinceResum >= 256u || !(totalProp > 0.0f)) {
                    float s = 0.0f;
                    for (uint r = 0u; r < params.numRules; ++r) {
                        s += useTg
                            ? tgRuleProps[r * tgStride + tid]
                            : as_type<float>(rulePropsBits[r * batchSize + trajectory]);
                    }
                    totalProp = s;
                    needResum = false;
                    propUpdatesSinceResum = 0u;
                }
                total = totalProp;
            } else {
                for (uint r = 0u; r < params.numRules; ++r) {
                    const float rp = useTg
                        ? computeStaticRulePropTg(tid, tgStride, rules[r], tgMlCounts)
                        : computeStaticRuleProp(trajectory, batchSize, rules[r], mlCounts);
                    if (useTg) tgRuleProps[r * tgStride + tid] = rp;
                    total += rp;
                }
            }
            if (!(total > 0.0f)) {
                t_hi = targetTime;
                t_lo = 0.0f;
                break;
            }
            const float u1 = rng.next_float01();
            const float dt = -log(u1) / total;
            if (isnan(dt) || dt < 0.0f) {
                errorFlags[trajectory] = 5u;
                eventCounts[trajectory] = events;
                return;
            }
            const float next_s = t_hi + dt;
            const float next_v = next_s - t_hi;
            const float next_e = (t_hi - (next_s - next_v)) + (dt - next_v) + t_lo;
            const float next_hi = next_s + next_e;
            const float next_lo = next_e - (next_hi - next_s);
            const float nextTime = next_hi + next_lo;
            if (nextTime > targetTime) {
                t_hi = targetTime;
                t_lo = 0.0f;
                break;
            }
            if (!isfinite(nextTime)) {
                errorFlags[trajectory] = 5u;
                eventCounts[trajectory] = events;
                return;
            }
            if (next_hi == t_hi && next_lo == t_lo) {
                if (++stagnantTimeSteps >= 1024u) {
                    errorFlags[trajectory] = 5u;
                    eventCounts[trajectory] = events;
                    return;
                }
            } else {
                stagnantTimeSteps = 0u;
            }
            t_hi = next_hi;
            t_lo = next_lo;
            if (events >= (ulong)params.maxEvents) {
                errorFlags[trajectory] = 1u;
                eventCounts[trajectory] = events;
                return;
            }

            const float pick = rng.next_float01() * total;
            float cum = 0.0f;
            uint selectedRule = params.numRules;
            uint lastPositive = params.numRules;
            for (uint r = 0u; r < params.numRules; ++r) {
                const float prop = useTg
                    ? tgRuleProps[r * tgStride + tid]
                    : (useIncProps ? as_type<float>(rulePropsBits[r * batchSize + trajectory])
                                   : computeStaticRuleProp(trajectory, batchSize, rules[r], mlCounts));
                if (!(prop > 0.0f)) continue;
                lastPositive = r;
                cum += prop;
                if (cum >= pick) { selectedRule = r; break; }
            }
            if (selectedRule == params.numRules) selectedRule = lastPositive;
            if (selectedRule >= params.numRules) {
                if (++nullEvents >= maxNullEvents) {
                    errorFlags[trajectory] = 1u;
                    eventCounts[trajectory] = events;
                    return;
                }
                continue;
            }

            const GpuGraphRule rule = rules[selectedRule];
            const CompiledMatchList ml0 = matchLists[rule.matchList0];
            const uint c0 = useTg
                ? (uint)tgMlCounts[rule.matchList0 * tgStride + tid]
                : mlCounts[rule.matchList0 * batchSize + trajectory];
            if (c0 == 0u) {
                if (++nullEvents >= maxNullEvents) {
                    errorFlags[trajectory] = 1u;
                    eventCounts[trajectory] = events;
                    return;
                }
                continue;
            }
            const int m0 = (int)mlItems[mlBaseAll + ml0.listOffset + rng.next_bounded(c0)];
            int m1 = -1;
            if (rule.isTwoComponent != 0u) {
                const CompiledMatchList ml1 = matchLists[rule.matchList1];
                const uint c1 = useTg
                    ? (uint)tgMlCounts[rule.matchList1 * tgStride + tid]
                    : mlCounts[rule.matchList1 * batchSize + trajectory];
                if (c1 == 0u) {
                    if (++nullEvents >= maxNullEvents) {
                        errorFlags[trajectory] = 1u;
                        eventCounts[trajectory] = events;
                        return;
                    }
                    continue;
                }
                m1 = (int)mlItems[mlBaseAll + ml1.listOffset + rng.next_bounded(c1)];
                if (m1 == m0) {
                    if (rule.isInterchangeable != 0u && c1 > 1u) {
                        const uint idx0 = (uint)mlPos[mlBaseAll + ml0.listOffset + ((uint)m0 - typeOffsets[(uint)ml0.anchorType])];
                        uint idx1 = rng.next_bounded(c1 - 1u);
                        if (idx1 >= idx0) ++idx1;
                        m1 = (int)mlItems[mlBaseAll + ml1.listOffset + idx1];
                    } else {
                        if (++nullEvents >= maxNullEvents) {
                            errorFlags[trajectory] = 1u;
                            eventCounts[trajectory] = events;
                            return;
                        }
                        continue;
                    }
                }
            } else if (ml0.partnerType >= 0) {
                const int bp = siteBondPacked[(pBase + (uint)m0) * params.maxSites + (uint)ml0.bondSite0];
                m1 = (bp >= 0) ? (bp >> 3) : -1;
            }

            uint extraTouchedCount = 0u;
            bool touchedEpochReady = false;
            bool touchedOverflow = false;
            if ((params.pad0 & 1u) != 0u) {
                for (uint ni = 0u; ni < 2u; ++ni) {
                    const int rn = (ni == 0u) ? m0 : m1;
                    if (rn < 0) continue;
                    uint bm = (uint)molBoundMask[pBase + (uint)rn];
                    if (bm == 0u) continue;
                    const uint mBase = (pBase + (uint)rn) * params.maxSites;
                    while (bm != 0u) {
                        const uint s = ctz(bm);
                        bm &= (bm - 1u);
                        const int bp = siteBondPacked[mBase + s];
                        if (bp < 0) continue;
                        const int nb = bp >> 3;
                        if (nb == m0 || nb == m1) continue;
                        if (typeHasPartnerMl[(uint)slotType[(uint)nb]] != 0u) {
                            addExtraTouched(touchedBuf, touchedMark, touchedEpoch, touchedEpochReady,
                                            params.totalCapacity, extraTouchedCount,
                                            m0, m1, nb, touchedOverflow);
                        }
                    }
                }
            }

            uint n0Mask = 0u;
            uint n1Mask = 0u;
            for (uint ai = 0u; ai < rule.actionCount; ++ai) {
                const GpuRuleAction act = actions[rule.actionOffset + ai];
                if (act.kind == 0u) {
                    const int m = (act.targetNode == 0u) ? m0 : m1;
                    const uint sh = ((uint)act.site) * 8u;
                    const ulong mask = ~(0xFFULL << sh);
                    molStatePacked[pBase + (uint)m] =
                        (molStatePacked[pBase + (uint)m] & mask) | (((ulong)(act.value & 0xFF)) << sh);
                    const uint sb = siteStateDirtyBit((uint)act.site);
                    if (act.targetNode == 0u) n0Mask |= sb;
                    else n1Mask |= sb;
                } else if (act.kind == 1u) {
                    const int mA = (act.targetNode == 0u) ? m0 : m1;
                    const int mB = (act.partnerNode == 0u) ? m0 : m1;
                    const uint iA = (pBase + (uint)mA) * params.maxSites + (uint)act.site;
                    const uint iB = (pBase + (uint)mB) * params.maxSites + (uint)act.partnerSite;
                    siteBondPacked[iA] = (mB << 3) | (int)act.partnerSite;
                    siteBondPacked[iB] = (mA << 3) | (int)act.site;
                    molBoundMask[pBase + (uint)mA] |= (uchar)(1u << (uint)act.site);
                    molBoundMask[pBase + (uint)mB] |= (uchar)(1u << (uint)act.partnerSite);
                    const uint sbA = siteBondDirtyBit((uint)act.site);
                    const uint sbB = siteBondDirtyBit((uint)act.partnerSite);
                    if (act.targetNode == 0u) n0Mask |= sbA;
                    else n1Mask |= sbA;
                    if (act.partnerNode == 0u) n0Mask |= sbB;
                    else n1Mask |= sbB;
                } else if (act.kind == 2u) {
                    const int mA = (act.targetNode == 0u) ? m0 : m1;
                    const int mB = (act.partnerNode == 0u) ? m0 : m1;
                    molBoundMask[pBase + (uint)mA] &= (uchar)(~(1u << (uint)act.site));
                    molBoundMask[pBase + (uint)mB] &= (uchar)(~(1u << (uint)act.partnerSite));
                    const uint sbA = siteBondDirtyBit((uint)act.site);
                    const uint sbB = siteBondDirtyBit((uint)act.partnerSite);
                    if (act.targetNode == 0u) n0Mask |= sbA;
                    else n1Mask |= sbA;
                    if (act.partnerNode == 0u) n0Mask |= sbB;
                    else n1Mask |= sbB;
                }
            }
            if (touchedOverflow) {
                errorFlags[trajectory] = 4u;
                eventCounts[trajectory] = events;
                return;
            }
            if (n1Mask != 0u) n0Mask |= 0x40000000u;
            if (n0Mask != 0u) n1Mask |= 0x40000000u;
            ulong dirtyMlMask = 0ULL;
            const float prevTotalProp = totalProp;
            const uint totalRefresh = 2u + extraTouchedCount;
            for (uint ti = 0u; ti < totalRefresh; ++ti) {
                const int m = (ti == 0u) ? m0 : ((ti == 1u) ? m1 : touchedBuf[ti - 2u]);
                if (m < 0) continue;
                const uint dMask = (ti == 0u) ? n0Mask : ((ti == 1u) ? n1Mask : 0x40000000u);
                if (dMask == 0u) continue;
                const uint st = (uint)slotType[(uint)m];
                const uint mlBegin = typeMlOffsets[st];
                const uint mlEnd = typeMlOffsets[st + 1u];
                const uint mlCount = mlEnd - mlBegin;
                const uint typeOffset = typeOffsets[st];
                const uchar bm0 = molBoundMask[pBase + (uint)m];
                const ulong st0 = molStatePacked[pBase + (uint)m];
                const uint oldMask = molInMlMask[pBase + (uint)m];
                uint curMask = oldMask;
                if (mlCount <= 32u) {
                    const uint dBase = st * 17u;
                    uint checkMask = 0u;
                    uint dm = dMask & 0xFFFFu;
                    while (dm != 0u) {
                        const uint b = ctz(dm);
                        dm &= (dm - 1u);
                        checkMask |= typeDirtyMlMask[dBase + b];
                    }
                    if ((dMask & 0x40000000u) != 0u) {
                        checkMask |= typeDirtyMlMask[dBase + 16u];
                    }
                    while (checkMask != 0u) {
                        const uint localK = ctz(checkMask);
                        checkMask &= (checkMask - 1u);
                        const uint mlIdx = typeMlIndices[mlBegin + localK];
                        const CompiledMatchList ml = matchLists[mlIdx];
                        const bool ok = particleMatchesListStaticHoisted(
                            pBase, params.maxSites, m, bm0, st0, ml, slotType,
                            molBoundMask, molStatePacked, siteBondPacked);
                        const uint bit = 1u << localK;
                        const bool wasIn = (curMask & bit) != 0u;
                        if (ok != wasIn) {
                            if (ok) {
                                if (useTg) addMatchListU16Tg(trajectory, tid, tgStride, params, mlIdx, ml.listOffset, typeOffset, m, mlItems, mlPos, tgMlCounts);
                                else addMatchListU16(trajectory, params, mlIdx, ml.listOffset, typeOffset, m, mlItems, mlPos, mlCounts);
                                curMask |= bit;
                            } else {
                                if (useTg) removeMatchListU16Tg(trajectory, tid, tgStride, params, mlIdx, ml.listOffset, typeOffset, m, mlItems, mlPos, tgMlCounts);
                                else removeMatchListU16(trajectory, params, mlIdx, ml.listOffset, typeOffset, m, mlItems, mlPos, mlCounts);
                                curMask &= ~bit;
                            }
                            if (useIncProps) {
                                if (mlIdx < 64u) {
                                    dirtyMlMask |= (1ULL << mlIdx);
                                } else {
                                    const uint dBeg = mlDepRuleOffsets[mlIdx];
                                    const uint dEnd = mlDepRuleOffsets[mlIdx + 1u];
                                    for (uint di = dBeg; di < dEnd; ++di) {
                                        const uint r = mlDepRuleIndices[di];
                                        const float oldP = useTg
                                            ? tgRuleProps[r * tgStride + tid]
                                            : as_type<float>(rulePropsBits[r * batchSize + trajectory]);
                                        const float newP = useTg
                                            ? computeStaticRulePropTg(tid, tgStride, rules[r], tgMlCounts)
                                            : computeStaticRuleProp(trajectory, batchSize, rules[r], mlCounts);
                                        if (newP != oldP) {
                                            if (useTg) tgRuleProps[r * tgStride + tid] = newP;
                                            else rulePropsBits[r * batchSize + trajectory] = as_type<uint>(newP);
                                            totalProp += (newP - oldP);
                                            ++propUpdatesSinceResum;
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for (uint k = mlBegin; k < mlEnd; ++k) {
                        const uint mlIdx = typeMlIndices[k];
                        if ((mlAnchorSiteMask[mlIdx] & dMask) == 0u) continue;
                        const CompiledMatchList ml = matchLists[mlIdx];
                        const bool ok = particleMatchesListStaticHoisted(
                            pBase, params.maxSites, m, bm0, st0, ml, slotType,
                            molBoundMask, molStatePacked, siteBondPacked);
                        const uint localK = k - mlBegin;
                        bool changed = false;
                        if (localK < 32u) {
                            const uint bit = 1u << localK;
                            const bool wasIn = (curMask & bit) != 0u;
                            if (ok != wasIn) {
                                if (ok) {
                                    if (useTg) addMatchListU16Tg(trajectory, tid, tgStride, params, mlIdx, ml.listOffset, typeOffset, m, mlItems, mlPos, tgMlCounts);
                                    else addMatchListU16(trajectory, params, mlIdx, ml.listOffset, typeOffset, m, mlItems, mlPos, mlCounts);
                                    curMask |= bit;
                                } else {
                                    if (useTg) removeMatchListU16Tg(trajectory, tid, tgStride, params, mlIdx, ml.listOffset, typeOffset, m, mlItems, mlPos, tgMlCounts);
                                    else removeMatchListU16(trajectory, params, mlIdx, ml.listOffset, typeOffset, m, mlItems, mlPos, mlCounts);
                                    curMask &= ~bit;
                                }
                                changed = true;
                            }
                        } else {
                            changed = useTg
                                ? updateMatchListU16Tg(trajectory, tid, tgStride, params, mlIdx, ml, typeOffset, m, ok, mlItems, mlPos, tgMlCounts)
                                : updateMatchListU16(trajectory, params, mlIdx, ml, typeOffset, m, ok, mlItems, mlPos, mlCounts);
                        }
                        if (changed && useIncProps) {
                            if (mlIdx < 64u) {
                                dirtyMlMask |= (1ULL << mlIdx);
                            } else {
                                const uint dBeg = mlDepRuleOffsets[mlIdx];
                                const uint dEnd = mlDepRuleOffsets[mlIdx + 1u];
                                for (uint di = dBeg; di < dEnd; ++di) {
                                    const uint r = mlDepRuleIndices[di];
                                    const float oldP = useTg
                                        ? tgRuleProps[r * tgStride + tid]
                                        : as_type<float>(rulePropsBits[r * batchSize + trajectory]);
                                    const float newP = useTg
                                        ? computeStaticRulePropTg(tid, tgStride, rules[r], tgMlCounts)
                                        : computeStaticRuleProp(trajectory, batchSize, rules[r], mlCounts);
                                    if (newP != oldP) {
                                        if (useTg) tgRuleProps[r * tgStride + tid] = newP;
                                        else rulePropsBits[r * batchSize + trajectory] = as_type<uint>(newP);
                                        totalProp += (newP - oldP);
                                        ++propUpdatesSinceResum;
                                    }
                                }
                            }
                        }
                    }
                }
                if (curMask != oldMask) {
                    molInMlMask[pBase + (uint)m] = curMask;
                }
            }
            if (useIncProps) {
                while (dirtyMlMask != 0ULL) {
                    const uint mlIdx = (uint)ctz(dirtyMlMask);
                    dirtyMlMask &= (dirtyMlMask - 1ULL);
                    const uint dBeg = mlDepRuleOffsets[mlIdx];
                    const uint dEnd = mlDepRuleOffsets[mlIdx + 1u];
                    for (uint di = dBeg; di < dEnd; ++di) {
                        const uint r = mlDepRuleIndices[di];
                        const float oldP = useTg
                            ? tgRuleProps[r * tgStride + tid]
                            : as_type<float>(rulePropsBits[r * batchSize + trajectory]);
                        const float newP = useTg
                            ? computeStaticRulePropTg(tid, tgStride, rules[r], tgMlCounts)
                            : computeStaticRuleProp(trajectory, batchSize, rules[r], mlCounts);
                        if (newP != oldP) {
                            if (useTg) tgRuleProps[r * tgStride + tid] = newP;
                            else rulePropsBits[r * batchSize + trajectory] = as_type<uint>(newP);
                            totalProp += (newP - oldP);
                            ++propUpdatesSinceResum;
                        }
                    }
                }
                if (totalProp < prevTotalProp * 0.25f) {
                    needResum = true;
                }
            }
            ++events;
        }

        if (useTg) {
            for (uint mlIdx = 0u; mlIdx < params.numMatchLists; ++mlIdx) {
                mlCounts[mlIdx * batchSize + trajectory] = (uint)tgMlCounts[mlIdx * tgStride + tid];
            }
        }
        for (uint oi = 0u; oi < params.numObservables; ++oi) {
            bool bfsOverflow = false;
            const float val = evalObservable(
                trajectory, pBase, true, oi, params, typeOffsets, typeHighWater,
                typeLiveCount, typeSiteCounts, obsDirectMl, obsDirectWeight, mlCounts,
                constraints, obsNodes, obsBonds, obsTerms,
                observables, slotType, alive, molBoundMask, molStatePacked, (device const int*)molInMlMask,
                siteBondPacked, bfsQ, bfsMark, bfsEpoch, bfsOverflow);
            if (bfsOverflow) {
                errorFlags[trajectory] = 4u;
                eventCounts[trajectory] = events;
                return;
            }
            outputs[(trajectory * params.numOutputs + outIdx) * params.numObservables + oi] = val;
        }
    }
    eventCounts[trajectory] = events;
}

kernel void nfnext_graph_diffcomp(
    constant GraphSimParams& params [[buffer(0)]],
    constant uint* typeMeta [[buffer(1)]],
    device int* scratchQueue [[buffer(2)]],
    device uint* scratchMark [[buffer(3)]],
    constant char* initAlive [[buffer(4)]],
    constant ushort* slotType [[buffer(5)]],
    constant ulong* initMolStatePacked [[buffer(6)]],
    constant int* initSiteState [[buffer(7)]],
    constant int* initSiteBondPacked [[buffer(8)]],
    constant GpuSiteConstraint* constraints [[buffer(9)]],
    constant CompiledMatchList* matchLists [[buffer(10)]],
    constant GpuRuleAction* actions [[buffer(11)]],
    constant GpuGraphRule* rules [[buffer(12)]],
    constant GpuVmInstr* vmCode [[buffer(13)]],
    constant GpuObsPatternNode* obsNodes [[buffer(14)]],
    constant GpuObsPatternBond* obsBonds [[buffer(15)]],
    constant GpuObsTermDef* obsTerms [[buffer(16)]],
    constant GpuObsDef* observables [[buffer(17)]],
    constant float* sampleTimes [[buffer(18)]],
    device char* alive [[buffer(19)]],
    device uchar* molBoundMask [[buffer(20)]],
    device ulong* molStatePacked [[buffer(21)]],
    device uint* molInMlMask [[buffer(22)]],
    device int* siteBondPacked [[buffer(23)]],
    device ushort* mlItems [[buffer(24)]],
    device ushort* mlPos [[buffer(25)]],
    device uint* mlCounts [[buffer(26)]],
    device float* outputs [[buffer(27)]],
    device ulong* eventCounts [[buffer(28)]],
    device uint* errorFlags [[buffer(29)]],
    constant GpuRuleFilter* ruleFilters [[buffer(30)]],
    threadgroup uchar* tgMem [[threadgroup(0)]],
    uint trajectory [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]])
{
    if (trajectory >= params.batchSize) return;
    const bool useTg = ((params.pad0 & 0x08u) != 0u);
    const uint tgStride = tgSize;
    threadgroup float* tgRuleProps = (threadgroup float*)tgMem;
    threadgroup ushort* tgMlCounts = (threadgroup ushort*)(tgRuleProps + params.numRules * tgStride);

    constant uint* typeOffsets = typeMeta;
    constant uint* typeCaps = typeMeta + params.numTypes;
    constant uint* typeSiteCounts = typeMeta + params.numTypes * 2u;
    constant uint* typeMlOffsets = typeMeta + params.numTypes * 3u;
    constant uint* typeMlIndices = typeMlOffsets + (params.numTypes + 1u);
    constant uint* obsDirectMl = typeMlIndices + params.numMatchLists;
    constant uint* obsDirectWeight = obsDirectMl + params.numObservables;
    constant uint* mlAnchorSiteMask = obsDirectWeight + params.numObservables;
    constant uint* typeHasPartnerMl = mlAnchorSiteMask + params.numMatchLists;
    constant uint* mlDepRuleOffsets = typeHasPartnerMl + params.numTypes;
    constant uint* mlDepRuleIndices = mlDepRuleOffsets + (params.numMatchLists + 1u);
    constant uint* typeDirtyMlMask = mlDepRuleIndices + mlDepRuleOffsets[params.numMatchLists] + params.numRules * 3u;

    const uint batchSize = params.batchSize;
    const bool initHasNoBonds = ((params.pad0 & 0x04u) != 0u);
    const uint pBase = trajectory * params.totalCapacity;
    const uint sBase = pBase * params.maxSites;
    device int* bfsQ = scratchQueue + pBase * 4u;
    device int* touchedBuf = bfsQ + params.totalCapacity;
    device ushort* cBfsQ = (device ushort*)bfsQ;
    device ushort* complexId = (device ushort*)(touchedBuf + params.totalCapacity);
    device ushort* complexSize = complexId + params.totalCapacity;
    device ushort* freeCidStack = complexSize + params.totalCapacity;
    uint freeCidTop = 0u;
    device uint* bfsMark = scratchMark + pBase * 2u;
    device uint* touchedMark = bfsMark + params.totalCapacity;
    device uint* typeHighWater = scratchMark + batchSize * params.totalCapacity * 2u;
    device uint* typeLiveCount = typeHighWater + params.numTypes * batchSize;
    device uint* rulePropsBits = typeLiveCount + params.numTypes * batchSize;
    uint bfsEpoch = 0u;
    uint touchedEpoch = 0u;

    const uint mlBaseAll = trajectory * params.totalMatchListSlots;
    for (uint mlIdx = 0u; mlIdx < params.numMatchLists; ++mlIdx) {
        if (useTg) tgMlCounts[mlIdx * tgStride + tid] = 0u;
        else mlCounts[mlIdx * batchSize + trajectory] = 0u;
    }
    for (uint t = 0u; t < params.numTypes; ++t) {
        const uint start = typeOffsets[t];
        const uint cap = typeCaps[t];
        const uint sc = typeSiteCounts[t];
        uint hw = 0u;
        while (hw < cap && initAlive[start + hw] != 0) ++hw;
        typeHighWater[t * batchSize + trajectory] = hw;
        typeLiveCount[t * batchSize + trajectory] = hw;
        for (uint k = 0u; k < hw; ++k) {
            const uint m = start + k;
            alive[pBase + m] = 1;
            bfsMark[m] = 0u;
            touchedMark[m] = 0u;
            molInMlMask[pBase + m] = 0u;
            molStatePacked[pBase + m] = initMolStatePacked[m];
            if (initHasNoBonds) {
                molBoundMask[pBase + m] = 0u;
                complexId[m] = (ushort)m;
                complexSize[m] = 1u;
            } else {
                uchar bm = 0u;
                for (uint s = 0u; s < sc; ++s) {
                    const uint idx = m * params.maxSites + s;
                    const int bp = initSiteBondPacked[idx];
                    if (bp >= 0) {
                        siteBondPacked[sBase + idx] = bp;
                        bm |= (uchar)(1u << s);
                    }
                }
                molBoundMask[pBase + m] = bm;
            }
        }
        const uint mlBegin = typeMlOffsets[t];
        const uint mlEnd = typeMlOffsets[t + 1u];
        for (uint ki = mlBegin; ki < mlEnd; ++ki) {
            const uint localK = ki - mlBegin;
            const uint mlIdx = typeMlIndices[ki];
            const CompiledMatchList ml = matchLists[mlIdx];
            const uint mlBase = mlBaseAll + ml.listOffset;
            if (initHasNoBonds) {
                if (ml.partnerType >= 0 || ml.n0BoundMask != 0u) {
                    for (uint k = 0u; k < hw; ++k) mlPos[mlBase + k] = 0xFFFFu;
                } else {
                    uint cnt = 0u;
                    const ulong sm = ml.n0StateMask64;
                    const ulong sv = ml.n0StateVal64;
                    const uint bit = (localK < 32u) ? (1u << localK) : 0u;
                    for (uint k = 0u; k < hw; ++k) {
                        const uint m = start + k;
                        if (sm == 0ULL || (initMolStatePacked[m] & sm) == sv) {
                            mlItems[mlBase + cnt] = (ushort)m;
                            mlPos[mlBase + k] = (ushort)cnt;
                            if (bit != 0u) molInMlMask[pBase + m] |= bit;
                            ++cnt;
                        } else {
                            mlPos[mlBase + k] = 0xFFFFu;
                        }
                    }
                    if (useTg) tgMlCounts[mlIdx * tgStride + tid] = (ushort)cnt;
                    else mlCounts[mlIdx * batchSize + trajectory] = cnt;
                }
            } else {
                for (uint k = 0u; k < hw; ++k) mlPos[mlBase + k] = 0xFFFFu;
            }
        }
    }
    if (!initHasNoBonds) {
        for (uint t = 0u; t < params.numTypes; ++t) {
            const uint start = typeOffsets[t];
            const uint hw = typeHighWater[t * batchSize + trajectory];
            const uint mlBegin = typeMlOffsets[t];
            const uint mlEnd = typeMlOffsets[t + 1u];
            for (uint m = start; m < start + hw; ++m) {
                const uchar bm0 = molBoundMask[pBase + m];
                const ulong st0 = molStatePacked[pBase + m];
                uint maskVal = 0u;
                for (uint ki = mlBegin; ki < mlEnd; ++ki) {
                    const uint localK = ki - mlBegin;
                    const uint mlIdx = typeMlIndices[ki];
                    const CompiledMatchList ml = matchLists[mlIdx];
                    const bool ok = particleMatchesListStaticHoisted(
                        pBase, params.maxSites, (int)m, bm0, st0, ml, slotType,
                        molBoundMask, molStatePacked, siteBondPacked);
                    if (ok) {
                        if (useTg) {
                            addMatchListU16Tg(trajectory, tid, tgStride, params, mlIdx, ml.listOffset, start, (int)m,
                                              mlItems, mlPos, tgMlCounts);
                        } else {
                            addMatchListU16(trajectory, params, mlIdx, ml.listOffset, start, (int)m,
                                            mlItems, mlPos, mlCounts);
                        }
                        if (localK < 32u) maskVal |= (1u << localK);
                    }
                }
                molInMlMask[pBase + m] = maskVal;
            }
        }
        if (++bfsEpoch == 0u) {
            for (uint zi = 0u; zi < params.totalCapacity; ++zi) bfsMark[zi] = 0u;
            bfsEpoch = 1u;
        }
        for (uint t = 0u; t < params.numTypes; ++t) {
            const uint start = typeOffsets[t];
            const uint hw = typeHighWater[t * batchSize + trajectory];
            for (uint m = start; m < start + hw; ++m) {
                if (bfsMark[m] == bfsEpoch) continue;
                const ushort cid = (ushort)m;
                uint qh = 0u, qt = 0u;
                bfsMark[m] = bfsEpoch;
                cBfsQ[qt++] = cid;
                complexId[m] = cid;
                while (qh < qt) {
                    const uint cur = (uint)cBfsQ[qh++];
                    uint bm = (uint)molBoundMask[pBase + cur];
                    const uint curBase = (pBase + cur) * params.maxSites;
                    while (bm != 0u) {
                        const uint s = ctz(bm);
                        bm &= (bm - 1u);
                        const int bp = siteBondPacked[curBase + s];
                        if (bp < 0) continue;
                        const uint p = (uint)(bp >> 3);
                        if (bfsMark[p] != bfsEpoch) {
                            bfsMark[p] = bfsEpoch;
                            cBfsQ[qt++] = (ushort)p;
                            complexId[p] = cid;
                            freeCidStack[freeCidTop++] = (ushort)p;
                        }
                    }
                }
                complexSize[(uint)cid] = (ushort)qt;
            }
        }
    }

    PCG32 rng;
    const ulong key = params.baseSeed + (ulong)trajectory * 2ULL;
    rng.init(splitmix64(key), splitmix64(key + 1ULL));

    ulong events = 0ULL;
    ulong nullEvents = 0ULL;
    const ulong maxNullEvents = max((ulong)params.maxEvents * 8ULL, 64ULL);
    float t_hi = 0.0f;
    float t_lo = 0.0f;
    uint stagnantTimeSteps = 0u;
    bool propsDirty = true;
    float total = 0.0f;

    for (uint outIdx = 0u; outIdx < params.numOutputs; ++outIdx) {
        const float targetTime = sampleTimes[outIdx];
        for (;;) {
            if ((t_hi + t_lo) >= targetTime) {
                t_hi = targetTime;
                t_lo = 0.0f;
                break;
            }
            if (propsDirty) {
                total = 0.0f;
                for (uint r = 0u; r < params.numRules; ++r) {
                    const float rp = useTg
                        ? computeStaticRulePropTg(tid, tgStride, rules[r], tgMlCounts)
                        : computeStaticRuleProp(trajectory, batchSize, rules[r], mlCounts);
                    if (useTg) tgRuleProps[r * tgStride + tid] = rp;
                    else rulePropsBits[r * batchSize + trajectory] = as_type<uint>(rp);
                    total += rp;
                }
                propsDirty = false;
            }
            if (!(total > 0.0f)) {
                t_hi = targetTime;
                t_lo = 0.0f;
                break;
            }
            const float u1 = rng.next_float01();
            const float dt = -log(u1) / total;
            if (isnan(dt) || dt < 0.0f) {
                errorFlags[trajectory] = 5u;
                eventCounts[trajectory] = events;
                return;
            }
            const float next_s = t_hi + dt;
            const float next_v = next_s - t_hi;
            const float next_e = (t_hi - (next_s - next_v)) + (dt - next_v) + t_lo;
            const float next_hi = next_s + next_e;
            const float next_lo = next_e - (next_hi - next_s);
            const float nextTime = next_hi + next_lo;
            if (nextTime > targetTime) {
                t_hi = targetTime;
                t_lo = 0.0f;
                break;
            }
            if (!isfinite(nextTime)) {
                errorFlags[trajectory] = 5u;
                eventCounts[trajectory] = events;
                return;
            }
            if (next_hi == t_hi && next_lo == t_lo) {
                if (++stagnantTimeSteps >= 1024u) {
                    errorFlags[trajectory] = 5u;
                    eventCounts[trajectory] = events;
                    return;
                }
            } else {
                stagnantTimeSteps = 0u;
            }
            t_hi = next_hi;
            t_lo = next_lo;
            if (events >= (ulong)params.maxEvents) {
                errorFlags[trajectory] = 1u;
                eventCounts[trajectory] = events;
                return;
            }

            const float pick = rng.next_float01() * total;
            float cum = 0.0f;
            uint selectedRule = params.numRules;
            uint lastPositive = params.numRules;
            for (uint r = 0u; r < params.numRules; ++r) {
                const float prop = useTg
                    ? tgRuleProps[r * tgStride + tid]
                    : as_type<float>(rulePropsBits[r * batchSize + trajectory]);
                if (!(prop > 0.0f)) continue;
                lastPositive = r;
                cum += prop;
                if (cum >= pick) { selectedRule = r; break; }
            }
            if (selectedRule == params.numRules) selectedRule = lastPositive;
            if (selectedRule >= params.numRules) {
                if (++nullEvents >= maxNullEvents) {
                    errorFlags[trajectory] = 1u;
                    eventCounts[trajectory] = events;
                    return;
                }
                continue;
            }

            const GpuGraphRule rule = rules[selectedRule];
            const CompiledMatchList ml0 = matchLists[rule.matchList0];
            const uint c0 = useTg
                ? (uint)tgMlCounts[rule.matchList0 * tgStride + tid]
                : mlCounts[rule.matchList0 * batchSize + trajectory];
            if (c0 == 0u) {
                if (++nullEvents >= maxNullEvents) {
                    errorFlags[trajectory] = 1u;
                    eventCounts[trajectory] = events;
                    return;
                }
                continue;
            }
            const int m0 = (int)mlItems[mlBaseAll + ml0.listOffset + rng.next_bounded(c0)];
            int m1 = -1;
            if (rule.isTwoComponent != 0u) {
                const CompiledMatchList ml1 = matchLists[rule.matchList1];
                const uint c1 = useTg
                    ? (uint)tgMlCounts[rule.matchList1 * tgStride + tid]
                    : mlCounts[rule.matchList1 * batchSize + trajectory];
                if (c1 == 0u) {
                    if (++nullEvents >= maxNullEvents) {
                        errorFlags[trajectory] = 1u;
                        eventCounts[trajectory] = events;
                        return;
                    }
                    continue;
                }
                m1 = (int)mlItems[mlBaseAll + ml1.listOffset + rng.next_bounded(c1)];
                if (m1 == m0) {
                    if (rule.isInterchangeable != 0u && c1 > 1u) {
                        const uint idx0 = (uint)mlPos[mlBaseAll + ml0.listOffset + ((uint)m0 - typeOffsets[(uint)ml0.anchorType])];
                        uint idx1 = rng.next_bounded(c1 - 1u);
                        if (idx1 >= idx0) ++idx1;
                        m1 = (int)mlItems[mlBaseAll + ml1.listOffset + idx1];
                    } else {
                        if (++nullEvents >= maxNullEvents) {
                            errorFlags[trajectory] = 1u;
                            eventCounts[trajectory] = events;
                            return;
                        }
                        continue;
                    }
                }
            } else if (ml0.partnerType >= 0) {
                const int bp = siteBondPacked[(pBase + (uint)m0) * params.maxSites + (uint)ml0.bondSite0];
                m1 = (bp >= 0) ? (bp >> 3) : -1;
            }

            if ((rule.pad0 & 0x01u) != 0u && rule.isTwoComponent != 0u) {
                if (complexId[(uint)m0] == complexId[(uint)m1]) {
                    if (++nullEvents >= maxNullEvents) {
                        errorFlags[trajectory] = 1u;
                        eventCounts[trajectory] = events;
                        return;
                    }
                    continue;
                }
            }
            uint preSplitMode = 0u;
            uint preSplitLen = 0u;
            int preSplitLeaf = -1;
            if ((rule.pad0 & 0x02u) != 0u && ml0.partnerType >= 0) {
                const uint bmA = (uint)molBoundMask[pBase + (uint)m0] & ~(1u << (uint)ml0.bondSite0);
                const uint bmB = (uint)molBoundMask[pBase + (uint)m1] & ~(1u << (uint)ml0.bondSite1);
                if (bmA == 0u) {
                    preSplitMode = 1u;
                    preSplitLeaf = m0;
                } else if (bmB == 0u) {
                    preSplitMode = 1u;
                    preSplitLeaf = m1;
                } else {
                    bool stillSame = false;
                    {
                        uint rem = bmA;
                        const uint baseA = (pBase + (uint)m0) * params.maxSites;
                        while (rem != 0u) {
                            const uint s = ctz(rem);
                            rem &= (rem - 1u);
                            const int bp = siteBondPacked[baseA + s];
                            if (bp >= 0 && (bp >> 3) == m1) { stillSame = true; break; }
                        }
                    }
                    if (!stillSame) {
                        if (bfsEpoch >= 0xFFFFFFFDu) {
                            for (uint zi = 0u; zi < params.totalCapacity; ++zi) bfsMark[zi] = 0u;
                            bfsEpoch = 0u;
                        }
                        const uint epA = ++bfsEpoch;
                        const uint epB = ++bfsEpoch;
                        uint headA = 0u, tailA = 0u;
                        uint headB = params.totalCapacity, tailB = params.totalCapacity;
                        bfsMark[(uint)m0] = epA;
                        cBfsQ[tailA++] = (ushort)m0;
                        bfsMark[(uint)m1] = epB;
                        cBfsQ[--tailB] = (ushort)m1;
                        while (headA < tailA && headB > tailB) {
                            const bool expandA = (tailA - headA) <= (headB - tailB);
                            const uint cur = (uint)(expandA ? cBfsQ[headA++] : cBfsQ[--headB]);
                            const uint myEp = expandA ? epA : epB;
                            const uint otherEp = expandA ? epB : epA;
                            uint bm = (uint)molBoundMask[pBase + cur];
                            if ((int)cur == m0) bm &= ~(1u << (uint)ml0.bondSite0);
                            if ((int)cur == m1) bm &= ~(1u << (uint)ml0.bondSite1);
                            const uint curBase = (pBase + cur) * params.maxSites;
                            while (bm != 0u) {
                                const uint s = ctz(bm);
                                bm &= (bm - 1u);
                                const int bp = siteBondPacked[curBase + s];
                                if (bp < 0) continue;
                                const uint p = (uint)(bp >> 3);
                                const uint pm = bfsMark[p];
                                if (pm == otherEp) { stillSame = true; break; }
                                if (pm != myEp) {
                                    if (tailA >= tailB) {
                                        errorFlags[trajectory] = 4u;
                                        eventCounts[trajectory] = events;
                                        return;
                                    }
                                    bfsMark[p] = myEp;
                                    if (expandA) cBfsQ[tailA++] = (ushort)p;
                                    else cBfsQ[--tailB] = (ushort)p;
                                }
                            }
                            if (stillSame) break;
                        }
                        if (!stillSame) {
                            if (headA == tailA) {
                                preSplitMode = 3u;
                                preSplitLen = tailA;
                            } else {
                                preSplitMode = 4u;
                                preSplitLen = params.totalCapacity - tailB;
                            }
                        }
                    }
                    if (stillSame) {
                        if (++nullEvents >= maxNullEvents) {
                            errorFlags[trajectory] = 1u;
                            eventCounts[trajectory] = events;
                            return;
                        }
                        continue;
                    }
                }
            }

            uint extraTouchedCount = 0u;
            bool touchedEpochReady = false;
            bool touchedOverflow = false;
            if ((params.pad0 & 1u) != 0u) {
                for (uint ni = 0u; ni < 2u; ++ni) {
                    const int rn = (ni == 0u) ? m0 : m1;
                    if (rn < 0) continue;
                    uint bm = (uint)molBoundMask[pBase + (uint)rn];
                    if (bm == 0u) continue;
                    const uint mBase = (pBase + (uint)rn) * params.maxSites;
                    while (bm != 0u) {
                        const uint s = ctz(bm);
                        bm &= (bm - 1u);
                        const int bp = siteBondPacked[mBase + s];
                        if (bp < 0) continue;
                        const int nb = bp >> 3;
                        if (nb == m0 || nb == m1) continue;
                        if (typeHasPartnerMl[(uint)slotType[(uint)nb]] != 0u) {
                            addExtraTouched(touchedBuf, touchedMark, touchedEpoch, touchedEpochReady,
                                            params.totalCapacity, extraTouchedCount,
                                            m0, m1, nb, touchedOverflow);
                        }
                    }
                }
            }

            uint n0Mask = 0u;
            uint n1Mask = 0u;
            for (uint ai = 0u; ai < rule.actionCount; ++ai) {
                const GpuRuleAction act = actions[rule.actionOffset + ai];
                if (act.kind == 0u) {
                    const int m = (act.targetNode == 0u) ? m0 : m1;
                    const uint sh = ((uint)act.site) * 8u;
                    const ulong mask = ~(0xFFULL << sh);
                    molStatePacked[pBase + (uint)m] =
                        (molStatePacked[pBase + (uint)m] & mask) | (((ulong)(act.value & 0xFF)) << sh);
                    const uint sb = siteStateDirtyBit((uint)act.site);
                    if (act.targetNode == 0u) n0Mask |= sb;
                    else n1Mask |= sb;
                } else if (act.kind == 1u) {
                    const int mA = (act.targetNode == 0u) ? m0 : m1;
                    const int mB = (act.partnerNode == 0u) ? m0 : m1;
                    const ushort cidA = complexId[(uint)mA];
                    const ushort cidB = complexId[(uint)mB];
                    if (cidA != cidB) {
                        const uint szA = (uint)complexSize[(uint)cidA];
                        const uint szB = (uint)complexSize[(uint)cidB];
                        const bool aSmaller = (szA <= szB);
                        const uint smallRoot = (uint)(aSmaller ? mA : mB);
                        const ushort smallCid = aSmaller ? cidA : cidB;
                        const ushort largeCid = aSmaller ? cidB : cidA;
                        const uint smallSz = aSmaller ? szA : szB;
                        if (smallSz == 1u) {
                            complexId[smallRoot] = largeCid;
                        } else {
                            if (++bfsEpoch == 0u) {
                                for (uint zi = 0u; zi < params.totalCapacity; ++zi) bfsMark[zi] = 0u;
                                bfsEpoch = 1u;
                            }
                            uint qh = 0u, qt = 0u;
                            bfsMark[smallRoot] = bfsEpoch;
                            cBfsQ[qt++] = (ushort)smallRoot;
                            complexId[smallRoot] = largeCid;
                            while (qh < qt) {
                                const uint cur = (uint)cBfsQ[qh++];
                                uint bm = (uint)molBoundMask[pBase + cur];
                                const uint curBase = (pBase + cur) * params.maxSites;
                                while (bm != 0u) {
                                    const uint s = ctz(bm);
                                    bm &= (bm - 1u);
                                    const int bp = siteBondPacked[curBase + s];
                                    if (bp < 0) continue;
                                    const uint p = (uint)(bp >> 3);
                                    if (bfsMark[p] != bfsEpoch) {
                                        bfsMark[p] = bfsEpoch;
                                        cBfsQ[qt++] = (ushort)p;
                                        complexId[p] = largeCid;
                                    }
                                }
                            }
                        }
                        complexSize[(uint)largeCid] = (ushort)(szA + szB);
                        complexSize[(uint)smallCid] = 0u;
                        freeCidStack[freeCidTop++] = smallCid;
                    }
                    const uint iA = (pBase + (uint)mA) * params.maxSites + (uint)act.site;
                    const uint iB = (pBase + (uint)mB) * params.maxSites + (uint)act.partnerSite;
                    siteBondPacked[iA] = (mB << 3) | (int)act.partnerSite;
                    siteBondPacked[iB] = (mA << 3) | (int)act.site;
                    molBoundMask[pBase + (uint)mA] |= (uchar)(1u << (uint)act.site);
                    molBoundMask[pBase + (uint)mB] |= (uchar)(1u << (uint)act.partnerSite);
                    const uint sbA = siteBondDirtyBit((uint)act.site);
                    const uint sbB = siteBondDirtyBit((uint)act.partnerSite);
                    if (act.targetNode == 0u) n0Mask |= sbA;
                    else n1Mask |= sbA;
                    if (act.partnerNode == 0u) n0Mask |= sbB;
                    else n1Mask |= sbB;
                } else if (act.kind == 2u) {
                    const int mA = (act.targetNode == 0u) ? m0 : m1;
                    const int mB = (act.partnerNode == 0u) ? m0 : m1;
                    molBoundMask[pBase + (uint)mA] &= (uchar)(~(1u << (uint)act.site));
                    molBoundMask[pBase + (uint)mB] &= (uchar)(~(1u << (uint)act.partnerSite));
                    const ushort oldCid = complexId[(uint)mA];
                    uint mode = 0u;
                    uint slen = 0u;
                    int leafMol = -1;
                    if (preSplitMode != 0u && ((mA == m0 && mB == m1) || (mA == m1 && mB == m0))) {
                        mode = preSplitMode;
                        slen = preSplitLen;
                        leafMol = preSplitLeaf;
                        preSplitMode = 0u;
                    } else {
                        const uint bmA2 = (uint)molBoundMask[pBase + (uint)mA];
                        const uint bmB2 = (uint)molBoundMask[pBase + (uint)mB];
                        if (bmA2 == 0u) {
                            mode = 1u;
                            leafMol = mA;
                        } else if (bmB2 == 0u) {
                            mode = 1u;
                            leafMol = mB;
                        } else {
                            bool stillSame2 = false;
                            if (bfsEpoch >= 0xFFFFFFFDu) {
                                for (uint zi = 0u; zi < params.totalCapacity; ++zi) bfsMark[zi] = 0u;
                                bfsEpoch = 0u;
                            }
                            const uint epA = ++bfsEpoch;
                            const uint epB = ++bfsEpoch;
                            uint headA = 0u, tailA = 0u;
                            uint headB = params.totalCapacity, tailB = params.totalCapacity;
                            bfsMark[(uint)mA] = epA;
                            cBfsQ[tailA++] = (ushort)mA;
                            bfsMark[(uint)mB] = epB;
                            cBfsQ[--tailB] = (ushort)mB;
                            while (headA < tailA && headB > tailB) {
                                const bool expandA = (tailA - headA) <= (headB - tailB);
                                const uint cur = (uint)(expandA ? cBfsQ[headA++] : cBfsQ[--headB]);
                                const uint myEp = expandA ? epA : epB;
                                const uint otherEp = expandA ? epB : epA;
                                uint bm = (uint)molBoundMask[pBase + cur];
                                const uint curBase = (pBase + cur) * params.maxSites;
                                while (bm != 0u) {
                                    const uint s = ctz(bm);
                                    bm &= (bm - 1u);
                                    const int bp = siteBondPacked[curBase + s];
                                    if (bp < 0) continue;
                                    const uint p = (uint)(bp >> 3);
                                    const uint pm = bfsMark[p];
                                    if (pm == otherEp) { stillSame2 = true; break; }
                                    if (pm != myEp) {
                                        if (tailA >= tailB) {
                                            errorFlags[trajectory] = 4u;
                                            eventCounts[trajectory] = events;
                                            return;
                                        }
                                        bfsMark[p] = myEp;
                                        if (expandA) cBfsQ[tailA++] = (ushort)p;
                                        else cBfsQ[--tailB] = (ushort)p;
                                    }
                                }
                                if (stillSame2) break;
                            }
                            if (!stillSame2) {
                                if (headA == tailA) {
                                    mode = 3u;
                                    slen = tailA;
                                } else {
                                    mode = 4u;
                                    slen = params.totalCapacity - tailB;
                                }
                            }
                        }
                    }
                    if (mode == 1u) {
                        const ushort newCid = freeCidStack[--freeCidTop];
                        complexId[(uint)leafMol] = newCid;
                        complexSize[(uint)newCid] = 1u;
                        complexSize[(uint)oldCid] -= 1u;
                    } else if (mode == 3u) {
                        const ushort newCid = freeCidStack[--freeCidTop];
                        for (uint ci = 0u; ci < slen; ++ci) complexId[(uint)cBfsQ[ci]] = newCid;
                        complexSize[(uint)newCid] = (ushort)slen;
                        complexSize[(uint)oldCid] -= (ushort)slen;
                    } else if (mode == 4u) {
                        const ushort newCid = freeCidStack[--freeCidTop];
                        const uint startB = params.totalCapacity - slen;
                        for (uint ci = startB; ci < params.totalCapacity; ++ci) complexId[(uint)cBfsQ[ci]] = newCid;
                        complexSize[(uint)newCid] = (ushort)slen;
                        complexSize[(uint)oldCid] -= (ushort)slen;
                    }
                    const uint sbA = siteBondDirtyBit((uint)act.site);
                    const uint sbB = siteBondDirtyBit((uint)act.partnerSite);
                    if (act.targetNode == 0u) n0Mask |= sbA;
                    else n1Mask |= sbA;
                    if (act.partnerNode == 0u) n0Mask |= sbB;
                    else n1Mask |= sbB;
                }
            }
            if (touchedOverflow) {
                errorFlags[trajectory] = 4u;
                eventCounts[trajectory] = events;
                return;
            }
            if (n1Mask != 0u) n0Mask |= 0x40000000u;
            if (n0Mask != 0u) n1Mask |= 0x40000000u;
            const uint totalRefresh = 2u + extraTouchedCount;
            for (uint ti = 0u; ti < totalRefresh; ++ti) {
                const int m = (ti == 0u) ? m0 : ((ti == 1u) ? m1 : touchedBuf[ti - 2u]);
                if (m < 0) continue;
                const uint dMask = (ti == 0u) ? n0Mask : ((ti == 1u) ? n1Mask : 0x40000000u);
                if (dMask == 0u) continue;
                const uint st = (uint)slotType[(uint)m];
                const uint mlBegin = typeMlOffsets[st];
                const uint mlEnd = typeMlOffsets[st + 1u];
                const uint mlCount = mlEnd - mlBegin;
                const uint typeOffset = typeOffsets[st];
                const uchar bm0 = molBoundMask[pBase + (uint)m];
                const ulong st0 = molStatePacked[pBase + (uint)m];
                const uint oldMask = molInMlMask[pBase + (uint)m];
                uint curMask = oldMask;
                if (mlCount <= 32u) {
                    const uint dBase = st * 17u;
                    uint checkMask = 0u;
                    uint dm = dMask & 0xFFFFu;
                    while (dm != 0u) {
                        const uint b = ctz(dm);
                        dm &= (dm - 1u);
                        checkMask |= typeDirtyMlMask[dBase + b];
                    }
                    if ((dMask & 0x40000000u) != 0u) {
                        checkMask |= typeDirtyMlMask[dBase + 16u];
                    }
                    while (checkMask != 0u) {
                        const uint localK = ctz(checkMask);
                        checkMask &= (checkMask - 1u);
                        const uint mlIdx = typeMlIndices[mlBegin + localK];
                        const CompiledMatchList ml = matchLists[mlIdx];
                        const bool ok = particleMatchesListStaticHoisted(
                            pBase, params.maxSites, m, bm0, st0, ml, slotType,
                            molBoundMask, molStatePacked, siteBondPacked);
                        const uint bit = 1u << localK;
                        const bool wasIn = (curMask & bit) != 0u;
                        if (ok != wasIn) {
                            if (ok) {
                                if (useTg) addMatchListU16Tg(trajectory, tid, tgStride, params, mlIdx, ml.listOffset, typeOffset, m, mlItems, mlPos, tgMlCounts);
                                else addMatchListU16(trajectory, params, mlIdx, ml.listOffset, typeOffset, m, mlItems, mlPos, mlCounts);
                                curMask |= bit;
                            } else {
                                if (useTg) removeMatchListU16Tg(trajectory, tid, tgStride, params, mlIdx, ml.listOffset, typeOffset, m, mlItems, mlPos, tgMlCounts);
                                else removeMatchListU16(trajectory, params, mlIdx, ml.listOffset, typeOffset, m, mlItems, mlPos, mlCounts);
                                curMask &= ~bit;
                            }
                            propsDirty = true;
                        }
                    }
                } else {
                    for (uint k = mlBegin; k < mlEnd; ++k) {
                        const uint mlIdx = typeMlIndices[k];
                        if ((mlAnchorSiteMask[mlIdx] & dMask) == 0u) continue;
                        const CompiledMatchList ml = matchLists[mlIdx];
                        const bool ok = particleMatchesListStaticHoisted(
                            pBase, params.maxSites, m, bm0, st0, ml, slotType,
                            molBoundMask, molStatePacked, siteBondPacked);
                        const uint localK = k - mlBegin;
                        if (localK < 32u) {
                            const uint bit = 1u << localK;
                            const bool wasIn = (curMask & bit) != 0u;
                            if (ok != wasIn) {
                                if (ok) {
                                    if (useTg) addMatchListU16Tg(trajectory, tid, tgStride, params, mlIdx, ml.listOffset, typeOffset, m, mlItems, mlPos, tgMlCounts);
                                    else addMatchListU16(trajectory, params, mlIdx, ml.listOffset, typeOffset, m, mlItems, mlPos, mlCounts);
                                    curMask |= bit;
                                } else {
                                    if (useTg) removeMatchListU16Tg(trajectory, tid, tgStride, params, mlIdx, ml.listOffset, typeOffset, m, mlItems, mlPos, tgMlCounts);
                                    else removeMatchListU16(trajectory, params, mlIdx, ml.listOffset, typeOffset, m, mlItems, mlPos, mlCounts);
                                    curMask &= ~bit;
                                }
                                propsDirty = true;
                            }
                        } else {
                            if (useTg
                                ? updateMatchListU16Tg(trajectory, tid, tgStride, params, mlIdx, ml, typeOffset, m, ok, mlItems, mlPos, tgMlCounts)
                                : updateMatchListU16(trajectory, params, mlIdx, ml, typeOffset, m, ok, mlItems, mlPos, mlCounts)) {
                                propsDirty = true;
                            }
                        }
                    }
                }
                if (curMask != oldMask) {
                    molInMlMask[pBase + (uint)m] = curMask;
                }
            }
            ++events;
        }

        if (useTg) {
            for (uint mlIdx = 0u; mlIdx < params.numMatchLists; ++mlIdx) {
                mlCounts[mlIdx * batchSize + trajectory] = (uint)tgMlCounts[mlIdx * tgStride + tid];
            }
        }
        for (uint oi = 0u; oi < params.numObservables; ++oi) {
            bool bfsOverflow = false;
            const float val = evalObservable(
                trajectory, pBase, true, oi, params, typeOffsets, typeHighWater,
                typeLiveCount, typeSiteCounts, obsDirectMl, obsDirectWeight, mlCounts,
                constraints, obsNodes, obsBonds, obsTerms,
                observables, slotType, alive, molBoundMask, molStatePacked, (device const int*)molInMlMask,
                siteBondPacked, bfsQ, bfsMark, bfsEpoch, bfsOverflow);
            if (bfsOverflow) {
                errorFlags[trajectory] = 4u;
                eventCounts[trajectory] = events;
                return;
            }
            outputs[(trajectory * params.numOutputs + outIdx) * params.numObservables + oi] = val;
        }
    }
    eventCounts[trajectory] = events;
}

struct MonomerParams {
    uint numSpecies;
    uint numTypes;
    uint numRules;
    uint numObservables;
    uint numOutputs;
    uint batchSize;
    uint maxEvents;
    uint hasDynamicRules;
    ulong baseSeed;
};

struct MonomerRuleDef {
    ushort sp0;
    ushort sp1;
    uint vmOffset;
    uint vmLen;
    float rate;
    uchar isTwoComponent;
    uchar isInterchangeable;
    uchar isDynamicRate;
    uchar flags; // bit0: isTotalRate, bit1: halfSymmetry
    uchar deltaCount;
    uchar typeDeltaCount;
    ushort lutObsIdx;
    uint dynSpMask;
    uint lutOffset;
    uint lutLen;
    short deltaSp[4];
    short deltaVal[4];
    short deltaType[2];
    short deltaTypeVal[2];
};

struct MonomerObsTerm {
    ushort sp;
    ushort weight;
};

inline float evalVmMonomer(
    uint vmOffset,
    uint vmLen,
    constant GpuVmInstr* vmCode,
    constant uint* obsTermOffsets,
    constant MonomerObsTerm* obsTerms,
    threadgroup const uint* tgCounts,
    threadgroup float* tgStack,
    uint tid,
    thread bool& ok)
{
    uint top = 0u;
    uint pc = 0u;
    while (pc < vmLen) {
        const GpuVmInstr ins = vmCode[vmOffset + pc++];
        const uchar op = ins.op;
        if (op == 0u) {
            if (top >= 16u) { ok = false; return 0.0f; }
            tgStack[(top++) * 32u + tid] = ins.value;
        } else if (op == 1u) {
            if (top >= 16u) { ok = false; return 0.0f; }
            const uint beg = obsTermOffsets[ins.index];
            const uint end = obsTermOffsets[ins.index + 1u];
            uint acc = 0u;
            for (uint i = beg; i < end; ++i) {
                const MonomerObsTerm mt = obsTerms[i];
                acc += tgCounts[(uint)mt.sp * 32u + tid] * (uint)mt.weight;
            }
            tgStack[(top++) * 32u + tid] = (float)acc;
        } else if (op == 2u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = tgStack[(--top) * 32u + tid];
            tgStack[(top - 1u) * 32u + tid] += b;
        } else if (op == 3u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = tgStack[(--top) * 32u + tid];
            tgStack[(top - 1u) * 32u + tid] -= b;
        } else if (op == 4u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = tgStack[(--top) * 32u + tid];
            tgStack[(top - 1u) * 32u + tid] *= b;
        } else if (op == 5u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = tgStack[(--top) * 32u + tid];
            if (b == 0.0f) { ok = false; return 0.0f; }
            tgStack[(top - 1u) * 32u + tid] /= b;
        } else if (op == 6u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = tgStack[(--top) * 32u + tid];
            float a = tgStack[(top - 1u) * 32u + tid];
            if (a < 0.0f) {
                float rb = rint(b);
                if (b == rb) {
                    float mag = pow(-a, b);
                    bool isOdd = (fabs(rb) < 16777216.0f) && ((((long)rb) & 1L) != 0L);
                    tgStack[(top - 1u) * 32u + tid] = isOdd ? -mag : mag;
                } else {
                    tgStack[(top - 1u) * 32u + tid] = pow(a, b);
                }
            } else {
                tgStack[(top - 1u) * 32u + tid] = pow(a, b);
            }
        } else if (op == 7u) {
            if (top < 1u) { ok = false; return 0.0f; }
            tgStack[(top - 1u) * 32u + tid] = -tgStack[(top - 1u) * 32u + tid];
        } else if (op == 8u) {
            if (top < 1u) { ok = false; return 0.0f; }
            tgStack[(top - 1u) * 32u + tid] = exp(tgStack[(top - 1u) * 32u + tid]);
        } else if (op == 9u) {
            if (top < 1u) { ok = false; return 0.0f; }
            tgStack[(top - 1u) * 32u + tid] = log(tgStack[(top - 1u) * 32u + tid]);
        } else if (op == 10u) {
            if (top < 1u) { ok = false; return 0.0f; }
            tgStack[(top - 1u) * 32u + tid] = sqrt(tgStack[(top - 1u) * 32u + tid]);
        } else if (op == 11u) {
            if (top < 1u) { ok = false; return 0.0f; }
            tgStack[(top - 1u) * 32u + tid] = sin(tgStack[(top - 1u) * 32u + tid]);
        } else if (op == 12u) {
            if (top < 1u) { ok = false; return 0.0f; }
            tgStack[(top - 1u) * 32u + tid] = cos(tgStack[(top - 1u) * 32u + tid]);
        } else if (op == 13u) {
            if (top < 1u) { ok = false; return 0.0f; }
            tgStack[(top - 1u) * 32u + tid] = tan(tgStack[(top - 1u) * 32u + tid]);
        } else if (op == 14u) {
            if (top < 1u) { ok = false; return 0.0f; }
            tgStack[(top - 1u) * 32u + tid] = fabs(tgStack[(top - 1u) * 32u + tid]);
        } else if (op == 15u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = tgStack[(--top) * 32u + tid]; float a = tgStack[(top - 1u) * 32u + tid];
            if (!isfinite(a) || !isfinite(b)) { ok = false; return 0.0f; }
            tgStack[(top - 1u) * 32u + tid] = min(a, b);
        } else if (op == 16u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = tgStack[(--top) * 32u + tid]; float a = tgStack[(top - 1u) * 32u + tid];
            if (!isfinite(a) || !isfinite(b)) { ok = false; return 0.0f; }
            tgStack[(top - 1u) * 32u + tid] = max(a, b);
        } else if (op == 17u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = tgStack[(--top) * 32u + tid];
            tgStack[(top - 1u) * 32u + tid] = (tgStack[(top - 1u) * 32u + tid] < b) ? 1.0f : 0.0f;
        } else if (op == 18u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = tgStack[(--top) * 32u + tid];
            tgStack[(top - 1u) * 32u + tid] = (tgStack[(top - 1u) * 32u + tid] <= b) ? 1.0f : 0.0f;
        } else if (op == 19u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = tgStack[(--top) * 32u + tid];
            tgStack[(top - 1u) * 32u + tid] = (tgStack[(top - 1u) * 32u + tid] > b) ? 1.0f : 0.0f;
        } else if (op == 20u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = tgStack[(--top) * 32u + tid];
            tgStack[(top - 1u) * 32u + tid] = (tgStack[(top - 1u) * 32u + tid] >= b) ? 1.0f : 0.0f;
        } else if (op == 21u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = tgStack[(--top) * 32u + tid];
            tgStack[(top - 1u) * 32u + tid] = (tgStack[(top - 1u) * 32u + tid] == b) ? 1.0f : 0.0f;
        } else if (op == 22u) {
            if (top < 2u) { ok = false; return 0.0f; }
            float b = tgStack[(--top) * 32u + tid];
            tgStack[(top - 1u) * 32u + tid] = (tgStack[(top - 1u) * 32u + tid] != b) ? 1.0f : 0.0f;
        } else if (op == 23u) {
            if (top < 1u) { ok = false; return 0.0f; }
            float cond = tgStack[(--top) * 32u + tid];
            if (cond == 0.0f || isnan(cond)) pc = ins.index;
        } else if (op == 24u) {
            pc = ins.index;
        } else if (op == 25u) {
            if (top < 1u) { ok = false; return 0.0f; }
            float a = tgStack[(top - 1u) * 32u + tid];
            tgStack[(top - 1u) * 32u + tid] = a * a;
        } else if (op == 26u) {
            if (top < 1u) { ok = false; return 0.0f; }
            float a = tgStack[(top - 1u) * 32u + tid];
            tgStack[(top - 1u) * 32u + tid] = a * a * a;
        }
    }
    const float res = tgStack[tid];
    if (top != 1u || !isfinite(res) || res < 0.0f) {
        ok = false;
        return 0.0f;
    }
    return res;
}

kernel void nfnext_graph_monomer_counts(
    constant MonomerParams& params [[buffer(0)]],
    constant uint* initCounts [[buffer(1)]],
    constant uint* initTypeCounts [[buffer(2)]],
    constant uint* typeCaps [[buffer(3)]],
    constant MonomerRuleDef* rules [[buffer(4)]],
    constant GpuVmInstr* vmCode [[buffer(5)]],
    constant uint* obsTermOffsets [[buffer(6)]],
    constant MonomerObsTerm* obsTerms [[buffer(7)]],
    constant float* sampleTimes [[buffer(8)]],
    device float* outputs [[buffer(9)]],
    device ulong* eventCounts [[buffer(10)]],
    device uint* errorFlags [[buffer(11)]],
    constant float* rateLut [[buffer(12)]],
    uint trajectory [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (trajectory >= params.batchSize) return;
    // Zero-bank-conflict SoA threadgroup SRAM: bank == tid for all 32 SIMD lanes.
    threadgroup uint tgCounts[32u * 32u];
    threadgroup uint tgTypeLive[16u * 32u];
    threadgroup float tgCachedRate[16u * 32u];
    threadgroup float tgProps[16u * 32u];
    threadgroup float tgStack[16u * 32u];

    for (uint s = 0u; s < params.numSpecies; ++s) tgCounts[s * 32u + tid] = initCounts[s];
    for (uint t = 0u; t < params.numTypes; ++t) tgTypeLive[t * 32u + tid] = initTypeCounts[t];
    for (uint r = 0u; r < params.numRules; ++r) tgCachedRate[r * 32u + tid] = -1.0f;

    PCG32 rng;
    const ulong key = params.baseSeed + (ulong)trajectory * 2ULL;
    rng.init(splitmix64(key), splitmix64(key + 1ULL));

    ulong events = 0ULL;
    float t_hi = 0.0f;
    float t_lo = 0.0f;
    uint stagnantTimeSteps = 0u;
    uint changedSpMask = 0xFFFFFFFFu;

    for (uint outIdx = 0u; outIdx < params.numOutputs; ++outIdx) {
        const float targetTime = sampleTimes[outIdx];
        for (;;) {
            if ((t_hi + t_lo) >= targetTime) {
                t_hi = targetTime;
                t_lo = 0.0f;
                break;
            }
            float total = 0.0f;
            for (uint r = 0u; r < params.numRules; ++r) {
                const MonomerRuleDef rule = rules[r];
                const uint c0 = tgCounts[(uint)rule.sp0 * 32u + tid];
                float countF = 0.0f;
                if (rule.isTwoComponent == 0u) {
                    countF = (float)c0;
                } else if (rule.isInterchangeable != 0u) {
                    countF = (c0 > 1u) ? (0.5f * (float)c0 * (float)(c0 - 1u)) : 0.0f;
                } else {
                    countF = (float)c0 * (float)tgCounts[(uint)rule.sp1 * 32u + tid];
                }
                if ((rule.flags & 0x02u) != 0u) countF *= 0.5f;
                if (!(countF > 0.0f)) {
                    if (rule.isDynamicRate != 0u && (changedSpMask & rule.dynSpMask) != 0u) {
                        tgCachedRate[r * 32u + tid] = -1.0f;
                    }
                    tgProps[r * 32u + tid] = 0.0f;
                    continue;
                }
                float rate = rule.rate;
                if (rule.isDynamicRate != 0u) {
                    if (rule.lutLen > 0u) {
                        uint ov = 0u;
                        if (rule.lutObsIdx != 0xFFFFu) {
                            const uint beg = obsTermOffsets[(uint)rule.lutObsIdx];
                            const uint end = obsTermOffsets[(uint)rule.lutObsIdx + 1u];
                            for (uint i = beg; i < end; ++i) {
                                const MonomerObsTerm mt = obsTerms[i];
                                ov += tgCounts[(uint)mt.sp * 32u + tid] * (uint)mt.weight;
                            }
                        }
                        if (ov < rule.lutLen) {
                            rate = rateLut[rule.lutOffset + ov];
                            if (rate < 0.0f) {
                                errorFlags[trajectory] = 3u;
                                eventCounts[trajectory] = events;
                                return;
                            }
                        } else {
                            bool ok = true;
                            rate = evalVmMonomer(rule.vmOffset, rule.vmLen, vmCode,
                                                 obsTermOffsets, obsTerms, tgCounts, tgStack, tid, ok);
                            if (!ok) {
                                errorFlags[trajectory] = 3u;
                                eventCounts[trajectory] = events;
                                return;
                            }
                        }
                    } else {
                        const float cr = tgCachedRate[r * 32u + tid];
                        if (cr < 0.0f || (changedSpMask & rule.dynSpMask) != 0u) {
                            bool ok = true;
                            rate = evalVmMonomer(rule.vmOffset, rule.vmLen, vmCode,
                                                 obsTermOffsets, obsTerms, tgCounts, tgStack, tid, ok);
                            if (!ok) {
                                errorFlags[trajectory] = 3u;
                                eventCounts[trajectory] = events;
                                return;
                            }
                            tgCachedRate[r * 32u + tid] = rate;
                        } else {
                            rate = cr;
                        }
                    }
                }
                const float prop = ((rule.flags & 0x01u) != 0u) ? rate : (rate * countF);
                tgProps[r * 32u + tid] = prop;
                total += prop;
            }
            changedSpMask = 0u;
            if (!(total > 0.0f)) {
                t_hi = targetTime;
                t_lo = 0.0f;
                break;
            }
            const float u1 = rng.next_float01();
            const float dt = -log(u1) / total;
            if (isnan(dt) || dt < 0.0f) {
                errorFlags[trajectory] = 5u;
                eventCounts[trajectory] = events;
                return;
            }
            const float next_s = t_hi + dt;
            const float next_v = next_s - t_hi;
            const float next_e = (t_hi - (next_s - next_v)) + (dt - next_v) + t_lo;
            const float next_hi = next_s + next_e;
            const float next_lo = next_e - (next_hi - next_s);
            const float nextTime = next_hi + next_lo;
            if (nextTime > targetTime) {
                t_hi = targetTime;
                t_lo = 0.0f;
                break;
            }
            if (!isfinite(nextTime)) {
                errorFlags[trajectory] = 5u;
                eventCounts[trajectory] = events;
                return;
            }
            if (next_hi == t_hi && next_lo == t_lo) {
                if (++stagnantTimeSteps >= 1024u) {
                    errorFlags[trajectory] = 5u;
                    eventCounts[trajectory] = events;
                    return;
                }
            } else {
                stagnantTimeSteps = 0u;
            }
            t_hi = next_hi;
            t_lo = next_lo;
            if (events >= (ulong)params.maxEvents) {
                errorFlags[trajectory] = 1u;
                eventCounts[trajectory] = events;
                return;
            }

            const float pick = rng.next_float01() * total;
            float cum = 0.0f;
            uint selectedRule = params.numRules;
            uint lastPositive = params.numRules;
            for (uint r = 0u; r < params.numRules; ++r) {
                const float prop = tgProps[r * 32u + tid];
                if (!(prop > 0.0f)) continue;
                lastPositive = r;
                cum += prop;
                if (cum >= pick) { selectedRule = r; break; }
            }
            if (selectedRule == params.numRules) selectedRule = lastPositive;
            if (selectedRule >= params.numRules) continue;

            const MonomerRuleDef rule = rules[selectedRule];
            for (uint ti = 0u; ti < (uint)rule.typeDeltaCount; ++ti) {
                const uint t = (uint)rule.deltaType[ti];
                const int dv = (int)rule.deltaTypeVal[ti];
                if (dv > 0 && tgTypeLive[t * 32u + tid] + (uint)dv > typeCaps[t]) {
                    errorFlags[trajectory] = 2u;
                    eventCounts[trajectory] = events;
                    return;
                }
            }
            for (uint ti = 0u; ti < (uint)rule.typeDeltaCount; ++ti) {
                const uint t = (uint)rule.deltaType[ti];
                tgTypeLive[t * 32u + tid] = (uint)((int)tgTypeLive[t * 32u + tid] + (int)rule.deltaTypeVal[ti]);
            }
            for (uint di = 0u; di < (uint)rule.deltaCount; ++di) {
                const uint sp = (uint)rule.deltaSp[di];
                tgCounts[sp * 32u + tid] = (uint)((int)tgCounts[sp * 32u + tid] + (int)rule.deltaVal[di]);
                changedSpMask |= (1u << sp);
            }
            ++events;
        }
        const ulong outBase = ((ulong)trajectory * (ulong)params.numOutputs + (ulong)outIdx) *
                              (ulong)params.numObservables;
        for (uint oi = 0u; oi < params.numObservables; ++oi) {
            const uint beg = obsTermOffsets[oi];
            const uint end = obsTermOffsets[oi + 1u];
            uint acc = 0u;
            for (uint i = beg; i < end; ++i) {
                const MonomerObsTerm mt = obsTerms[i];
                acc += tgCounts[(uint)mt.sp * 32u + tid] * (uint)mt.weight;
            }
            outputs[outBase + (ulong)oi] = (float)acc;
        }
    }
    eventCounts[trajectory] = events;
}

kernel void nfnext_graph_monomer_lut(
    constant MonomerParams& params [[buffer(0)]],
    constant uint* initCounts [[buffer(1)]],
    constant uint* initTypeCounts [[buffer(2)]],
    constant uint* typeCaps [[buffer(3)]],
    constant MonomerRuleDef* rules [[buffer(4)]],
    constant GpuVmInstr* vmCode [[buffer(5)]],
    constant uint* obsTermOffsets [[buffer(6)]],
    constant MonomerObsTerm* obsTerms [[buffer(7)]],
    constant float* sampleTimes [[buffer(8)]],
    device float* outputs [[buffer(9)]],
    device ulong* eventCounts [[buffer(10)]],
    device uint* errorFlags [[buffer(11)]],
    constant float* rateLut [[buffer(12)]],
    uint trajectory [[thread_position_in_grid]])
{
    if (trajectory >= params.batchSize) return;
    uint counts[8];
    uint typeLive[8];
    for (uint s = 0u; s < 8u; ++s) counts[s] = (s < params.numSpecies) ? initCounts[s] : 0u;
    for (uint t = 0u; t < 8u; ++t) typeLive[t] = (t < params.numTypes) ? initTypeCounts[t] : 0u;

    PCG32 rng;
    const ulong key = params.baseSeed + (ulong)trajectory * 2ULL;
    rng.init(splitmix64(key), splitmix64(key + 1ULL));

    ulong events = 0ULL;
    float t_hi = 0.0f;
    float t_lo = 0.0f;
    uint stagnantTimeSteps = 0u;

    for (uint outIdx = 0u; outIdx < params.numOutputs; ++outIdx) {
        const float targetTime = sampleTimes[outIdx];
        for (;;) {
            if ((t_hi + t_lo) >= targetTime) {
                t_hi = targetTime;
                t_lo = 0.0f;
                break;
            }
            float props[8];
            float total = 0.0f;
            for (uint r = 0u; r < params.numRules; ++r) {
                const MonomerRuleDef rule = rules[r];
                const uint c0 = counts[rule.sp0];
                float countF = 0.0f;
                if (rule.isTwoComponent == 0u) {
                    countF = (float)c0;
                } else if (rule.isInterchangeable != 0u) {
                    countF = (c0 > 1u) ? (0.5f * (float)c0 * (float)(c0 - 1u)) : 0.0f;
                } else {
                    countF = (float)c0 * (float)counts[rule.sp1];
                }
                if ((rule.flags & 0x02u) != 0u) countF *= 0.5f;
                if (!(countF > 0.0f)) {
                    props[r] = 0.0f;
                    continue;
                }
                float rate = rule.rate;
                if (rule.isDynamicRate != 0u) {
                    uint ov = 0u;
                    if (rule.lutObsIdx != 0xFFFFu) {
                        const uint beg = obsTermOffsets[(uint)rule.lutObsIdx];
                        const uint end = obsTermOffsets[(uint)rule.lutObsIdx + 1u];
                        for (uint i = beg; i < end; ++i) {
                            const MonomerObsTerm mt = obsTerms[i];
                            ov += counts[mt.sp] * (uint)mt.weight;
                        }
                    }
                    rate = rateLut[rule.lutOffset + ov];
                    if (rate < 0.0f) {
                        errorFlags[trajectory] = 3u;
                        eventCounts[trajectory] = events;
                        return;
                    }
                }
                const float prop = ((rule.flags & 0x01u) != 0u) ? rate : (rate * countF);
                props[r] = prop;
                total += prop;
            }
            if (!(total > 0.0f)) {
                t_hi = targetTime;
                t_lo = 0.0f;
                break;
            }
            const float u1 = rng.next_float01();
            const float dt = -log(u1) / total;
            if (isnan(dt) || dt < 0.0f) {
                errorFlags[trajectory] = 5u;
                eventCounts[trajectory] = events;
                return;
            }
            const float next_s = t_hi + dt;
            const float next_v = next_s - t_hi;
            const float next_e = (t_hi - (next_s - next_v)) + (dt - next_v) + t_lo;
            const float next_hi = next_s + next_e;
            const float next_lo = next_e - (next_hi - next_s);
            const float nextTime = next_hi + next_lo;
            if (nextTime > targetTime) {
                t_hi = targetTime;
                t_lo = 0.0f;
                break;
            }
            if (!isfinite(nextTime)) {
                errorFlags[trajectory] = 5u;
                eventCounts[trajectory] = events;
                return;
            }
            if (next_hi == t_hi && next_lo == t_lo) {
                if (++stagnantTimeSteps >= 1024u) {
                    errorFlags[trajectory] = 5u;
                    eventCounts[trajectory] = events;
                    return;
                }
            } else {
                stagnantTimeSteps = 0u;
            }
            t_hi = next_hi;
            t_lo = next_lo;
            if (events >= (ulong)params.maxEvents) {
                errorFlags[trajectory] = 1u;
                eventCounts[trajectory] = events;
                return;
            }

            const float pick = rng.next_float01() * total;
            float cum = 0.0f;
            uint selectedRule = params.numRules;
            uint lastPositive = params.numRules;
            for (uint r = 0u; r < params.numRules; ++r) {
                const float prop = props[r];
                if (!(prop > 0.0f)) continue;
                lastPositive = r;
                cum += prop;
                if (cum >= pick) { selectedRule = r; break; }
            }
            if (selectedRule == params.numRules) selectedRule = lastPositive;
            if (selectedRule >= params.numRules) continue;

            const MonomerRuleDef rule = rules[selectedRule];
            for (uint ti = 0u; ti < (uint)rule.typeDeltaCount; ++ti) {
                const uint t = (uint)rule.deltaType[ti];
                const int dv = (int)rule.deltaTypeVal[ti];
                if (dv > 0 && typeLive[t] + (uint)dv > typeCaps[t]) {
                    errorFlags[trajectory] = 2u;
                    eventCounts[trajectory] = events;
                    return;
                }
            }
            for (uint ti = 0u; ti < (uint)rule.typeDeltaCount; ++ti) {
                const uint t = (uint)rule.deltaType[ti];
                typeLive[t] = (uint)((int)typeLive[t] + (int)rule.deltaTypeVal[ti]);
            }
            for (uint di = 0u; di < (uint)rule.deltaCount; ++di) {
                const uint sp = (uint)rule.deltaSp[di];
                counts[sp] = (uint)((int)counts[sp] + (int)rule.deltaVal[di]);
            }
            ++events;
        }
        const ulong outBase = ((ulong)trajectory * (ulong)params.numOutputs + (ulong)outIdx) *
                              (ulong)params.numObservables;
        for (uint oi = 0u; oi < params.numObservables; ++oi) {
            const uint beg = obsTermOffsets[oi];
            const uint end = obsTermOffsets[oi + 1u];
            uint acc = 0u;
            for (uint i = beg; i < end; ++i) {
                const MonomerObsTerm mt = obsTerms[i];
                acc += counts[mt.sp] * (uint)mt.weight;
            }
            outputs[outBase + (ulong)oi] = (float)acc;
        }
    }
    eventCounts[trajectory] = events;
}
)METAL";

struct MonomerParamsHost {
    std::uint32_t numSpecies;
    std::uint32_t numTypes;
    std::uint32_t numRules;
    std::uint32_t numObservables;
    std::uint32_t numOutputs;
    std::uint32_t batchSize;
    std::uint32_t maxEvents;
    std::uint32_t hasDynamicRules;
    std::uint64_t baseSeed;
};
static_assert(sizeof(MonomerParamsHost) == 40);

struct MonomerRuleDefHost {
    std::uint16_t sp0{0};
    std::uint16_t sp1{0};
    std::uint32_t vmOffset{0};
    std::uint32_t vmLen{0};
    float rate{0.0f};
    std::uint8_t isTwoComponent{0};
    std::uint8_t isInterchangeable{0};
    std::uint8_t isDynamicRate{0};
    std::uint8_t flags{0};
    std::uint8_t deltaCount{0};
    std::uint8_t typeDeltaCount{0};
    std::uint16_t lutObsIdx{0xFFFFu};
    std::uint32_t dynSpMask{0};
    std::uint32_t lutOffset{0};
    std::uint32_t lutLen{0};
    std::int16_t deltaSp[4]{0, 0, 0, 0};
    std::int16_t deltaVal[4]{0, 0, 0, 0};
    std::int16_t deltaType[2]{0, 0};
    std::int16_t deltaTypeVal[2]{0, 0};
};
static_assert(sizeof(MonomerRuleDefHost) == 60);

float evalVmHost1D(const GpuVmInstr* code, std::uint32_t len, float obsVal) {
    float stack[32];
    std::uint32_t top = 0u;
    std::uint32_t pc = 0u;
    std::uint32_t steps = 0u;
    while (pc < len) {
        if (++steps > 4096u) return -1.0f;
        const GpuVmInstr ins = code[pc++];
        switch (ins.op) {
            case 0u: if (top >= 32u) return -1.0f; stack[top++] = ins.value; break;
            case 1u: if (top >= 32u) return -1.0f; stack[top++] = obsVal; break;
            case 2u: if (top < 2u) return -1.0f; { float b = stack[--top]; stack[top - 1u] += b; } break;
            case 3u: if (top < 2u) return -1.0f; { float b = stack[--top]; stack[top - 1u] -= b; } break;
            case 4u: if (top < 2u) return -1.0f; { float b = stack[--top]; stack[top - 1u] *= b; } break;
            case 5u: if (top < 2u) return -1.0f; { float b = stack[--top]; if (b == 0.0f) return -1.0f; stack[top - 1u] /= b; } break;
            case 6u:
                if (top < 2u) return -1.0f;
                {
                    float b = stack[--top];
                    float a = stack[top - 1u];
                    if (a < 0.0f) {
                        float rb = std::rint(b);
                        if (b == rb) {
                            float mag = std::pow(-a, b);
                            bool isOdd = (std::fabs(rb) < 16777216.0f) && ((static_cast<long long>(rb) & 1LL) != 0LL);
                            stack[top - 1u] = isOdd ? -mag : mag;
                        } else {
                            stack[top - 1u] = std::pow(a, b);
                        }
                    } else {
                        stack[top - 1u] = std::pow(a, b);
                    }
                }
                break;
            case 7u: if (top < 1u) return -1.0f; stack[top - 1u] = -stack[top - 1u]; break;
            case 8u: if (top < 1u) return -1.0f; stack[top - 1u] = std::exp(stack[top - 1u]); break;
            case 9u: if (top < 1u) return -1.0f; stack[top - 1u] = std::log(stack[top - 1u]); break;
            case 10u: if (top < 1u) return -1.0f; stack[top - 1u] = std::sqrt(stack[top - 1u]); break;
            case 11u: if (top < 1u) return -1.0f; stack[top - 1u] = std::sin(stack[top - 1u]); break;
            case 12u: if (top < 1u) return -1.0f; stack[top - 1u] = std::cos(stack[top - 1u]); break;
            case 13u: if (top < 1u) return -1.0f; stack[top - 1u] = std::tan(stack[top - 1u]); break;
            case 14u: if (top < 1u) return -1.0f; stack[top - 1u] = std::fabs(stack[top - 1u]); break;
            case 15u:
                if (top < 2u) return -1.0f;
                { float b = stack[--top]; float a = stack[top - 1u]; if (!std::isfinite(a) || !std::isfinite(b)) return -1.0f; stack[top - 1u] = std::min(a, b); }
                break;
            case 16u:
                if (top < 2u) return -1.0f;
                { float b = stack[--top]; float a = stack[top - 1u]; if (!std::isfinite(a) || !std::isfinite(b)) return -1.0f; stack[top - 1u] = std::max(a, b); }
                break;
            case 17u: if (top < 2u) return -1.0f; { float b = stack[--top]; stack[top - 1u] = (stack[top - 1u] < b) ? 1.0f : 0.0f; } break;
            case 18u: if (top < 2u) return -1.0f; { float b = stack[--top]; stack[top - 1u] = (stack[top - 1u] <= b) ? 1.0f : 0.0f; } break;
            case 19u: if (top < 2u) return -1.0f; { float b = stack[--top]; stack[top - 1u] = (stack[top - 1u] > b) ? 1.0f : 0.0f; } break;
            case 20u: if (top < 2u) return -1.0f; { float b = stack[--top]; stack[top - 1u] = (stack[top - 1u] >= b) ? 1.0f : 0.0f; } break;
            case 21u: if (top < 2u) return -1.0f; { float b = stack[--top]; stack[top - 1u] = (stack[top - 1u] == b) ? 1.0f : 0.0f; } break;
            case 22u: if (top < 2u) return -1.0f; { float b = stack[--top]; stack[top - 1u] = (stack[top - 1u] != b) ? 1.0f : 0.0f; } break;
            case 23u: if (top < 1u) return -1.0f; { float c = stack[--top]; if (c == 0.0f || std::isnan(c)) pc = ins.index; } break;
            case 24u: pc = ins.index; break;
            case 25u: if (top < 1u) return -1.0f; { float a = stack[top - 1u]; stack[top - 1u] = a * a; } break;
            case 26u: if (top < 1u) return -1.0f; { float a = stack[top - 1u]; stack[top - 1u] = a * a * a; } break;
            default: return -1.0f;
        }
    }
    if (top != 1u || !std::isfinite(stack[0]) || stack[0] < 0.0f) return -1.0f;
    return stack[0];
}

struct MonomerObsTermHost {
    std::uint16_t sp{0};
    std::uint16_t weight{0};
};
static_assert(sizeof(MonomerObsTermHost) == 4);

struct CompiledMatchListHost {
    std::int32_t anchorType{0};
    std::int32_t partnerType{-1};
    std::uint32_t node0ConstraintOffset{0};
    std::uint32_t node0ConstraintCount{0};
    std::uint32_t node1ConstraintOffset{0};
    std::uint32_t node1ConstraintCount{0};
    std::uint16_t bondSite0{0};
    std::uint16_t bondSite1{0};
    std::uint32_t listOffset{0};
    std::uint32_t listCapacity{0};
    std::uint8_t n0FreeMask{0};
    std::uint8_t n0BoundMask{0};
    std::uint8_t n1FreeMask{0};
    std::uint8_t n1BoundMask{0};
    std::uint64_t n0StateMask64{0};
    std::uint64_t n0StateVal64{0};
    std::uint64_t n1StateMask64{0};
    std::uint64_t n1StateVal64{0};
};
static_assert(sizeof(CompiledMatchListHost) == 72);

struct GraphSimParams {
    std::uint32_t numTypes;
    std::uint32_t maxSites;
    std::uint32_t totalCapacity;
    std::uint32_t totalMatchListSlots;
    std::uint32_t numMatchLists;
    std::uint32_t numRules;
    std::uint32_t numObservables;
    std::uint32_t numOutputs;
    std::uint32_t batchSize;
    std::uint32_t maxEvents;
    std::uint64_t baseSeed;
    std::uint64_t dynamicObsMask;
    std::uint32_t hasDynamicRules;
    std::uint32_t pad0;
};
static_assert(sizeof(GraphSimParams) == 64);

bool constraintsEquivalent(const std::vector<GpuSiteConstraint>& all,
                           std::uint32_t offA, std::uint32_t cntA,
                           std::uint32_t offB, std::uint32_t cntB) {
    if (cntA != cntB) return false;
    if (cntA == 0) return true;
    auto keyOf = [](const GpuSiteConstraint& c) {
        return std::tuple<std::uint16_t, std::uint8_t, std::int32_t>{c.site, c.kind, c.state};
    };
    std::vector<std::tuple<std::uint16_t, std::uint8_t, std::int32_t>> a, b;
    a.reserve(cntA);
    b.reserve(cntB);
    for (std::uint32_t i = 0; i < cntA; ++i) a.push_back(keyOf(all[offA + i]));
    for (std::uint32_t i = 0; i < cntB; ++i) b.push_back(keyOf(all[offB + i]));
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    return a == b;
}

} // namespace

NfnextDeviceOutput simulateNfnextGraphMetal(
    const NfnextGraphPlan& plan, const NfnextGpuRequest& request) {
    const auto wallStart = std::chrono::steady_clock::now();
    const auto batchSize = static_cast<std::uint32_t>(request.batchSize);
    const std::size_t totalParticleSlots = checkedBytes(request.batchSize, plan.totalCapacity);
    const std::size_t totalSiteSlots = checkedBytes(totalParticleSlots, plan.maxSites);
    const std::size_t totalMlSlots = checkedBytes(request.batchSize, plan.totalMatchListSlots);
    const std::size_t totalMlCounts = checkedBytes(request.batchSize, plan.matchLists.size());
    const std::size_t outputValues = checkedBytes(
        checkedBytes(request.batchSize, request.sampleTimes.size()),
        plan.observables.size());

    std::vector<float> sampleTimes;
    sampleTimes.reserve(request.sampleTimes.size());
    for (const double t : request.sampleTimes) sampleTimes.push_back(static_cast<float>(t));

    // Precompute dynamic-rule observable dependency bitmask + host VM constant folding.
    std::vector<GpuGraphRule> optRules = plan.rules;
    std::vector<GpuVmInstr> optVmCode = plan.vmCode;
    std::uint32_t hasDynamicRules = 0u;
    std::uint64_t dynamicObsMask = 0ULL;

    auto optimizeStraightLineVm = [&](const GpuVmInstr* src, std::uint32_t len,
                                      std::vector<GpuVmInstr>& out) -> bool {
        for (std::uint32_t pc = 0; pc < len; ++pc) {
            if (src[pc].op == 23u || src[pc].op == 24u) return false;
        }
        struct SymItem {
            bool isConst{false};
            float val{0.0f};
            std::vector<GpuVmInstr> code;
        };
        std::vector<SymItem> st;
        st.reserve(16);
        auto makeConst = [](float v) {
            SymItem it;
            it.isConst = true;
            it.val = v;
            it.code.push_back(GpuVmInstr{0u, 0u, 0u, 0u, v});
            return it;
        };
        for (std::uint32_t pc = 0; pc < len; ++pc) {
            const GpuVmInstr ins = src[pc];
            const std::uint8_t op = ins.op;
            if (op == 0u) {
                st.push_back(makeConst(ins.value));
            } else if (op == 1u) {
                SymItem it;
                it.code.push_back(ins);
                st.push_back(std::move(it));
            } else if (op == 7u || (op >= 8u && op <= 14u)) {
                if (st.empty()) return false;
                auto a = std::move(st.back()); st.pop_back();
                if (a.isConst) {
                    float res = 0.0f;
                    switch (op) {
                        case 7u: res = -a.val; break;
                        case 8u: res = std::exp(a.val); break;
                        case 9u: res = std::log(a.val); break;
                        case 10u: res = std::sqrt(a.val); break;
                        case 11u: res = std::sin(a.val); break;
                        case 12u: res = std::cos(a.val); break;
                        case 13u: res = std::tan(a.val); break;
                        case 14u: res = std::fabs(a.val); break;
                        default: return false;
                    }
                    if (!std::isfinite(res)) return false;
                    st.push_back(makeConst(res));
                } else {
                    a.isConst = false;
                    a.code.push_back(ins);
                    st.push_back(std::move(a));
                }
            } else if ((op >= 2u && op <= 6u) || (op >= 15u && op <= 22u)) {
                if (st.size() < 2u) return false;
                auto b = std::move(st.back()); st.pop_back();
                auto a = std::move(st.back()); st.pop_back();
                if (a.isConst && b.isConst) {
                    float res = 0.0f;
                    if (op == 5u && b.val == 0.0f) return false;
                    switch (op) {
                        case 2u: res = a.val + b.val; break;
                        case 3u: res = a.val - b.val; break;
                        case 4u: res = a.val * b.val; break;
                        case 5u: res = a.val / b.val; break;
                        case 6u:
                            if (a.val < 0.0f) {
                                float rb = std::rint(b.val);
                                if (b.val == rb) {
                                    float mag = std::pow(-a.val, b.val);
                                    bool isOdd = (std::fabs(rb) < 16777216.0f) && ((static_cast<long long>(rb) & 1LL) != 0LL);
                                    res = isOdd ? -mag : mag;
                                } else {
                                    res = std::pow(a.val, b.val);
                                }
                            } else {
                                res = std::pow(a.val, b.val);
                            }
                            break;
                        case 15u: res = std::min(a.val, b.val); break;
                        case 16u: res = std::max(a.val, b.val); break;
                        case 17u: res = (a.val < b.val) ? 1.0f : 0.0f; break;
                        case 18u: res = (a.val <= b.val) ? 1.0f : 0.0f; break;
                        case 19u: res = (a.val > b.val) ? 1.0f : 0.0f; break;
                        case 20u: res = (a.val >= b.val) ? 1.0f : 0.0f; break;
                        case 21u: res = (a.val == b.val) ? 1.0f : 0.0f; break;
                        case 22u: res = (a.val != b.val) ? 1.0f : 0.0f; break;
                        default: return false;
                    }
                    if (!std::isfinite(res)) return false;
                    st.push_back(makeConst(res));
                } else if (op == 6u && b.isConst && (b.val == 2.0f || b.val == 3.0f)) {
                    a.isConst = false;
                    a.code.push_back(GpuVmInstr{static_cast<std::uint8_t>(b.val == 2.0f ? 25u : 26u), 0u, 0u, 0u, 0.0f});
                    st.push_back(std::move(a));
                } else {
                    a.isConst = false;
                    a.code.insert(a.code.end(), b.code.begin(), b.code.end());
                    a.code.push_back(ins);
                    st.push_back(std::move(a));
                }
            } else {
                return false;
            }
        }
        if (st.size() != 1u) return false;
        out = std::move(st[0].code);
        return true;
    };

    for (auto& rule : optRules) {
        if (rule.isDynamicRate != 0u) {
            hasDynamicRules = 1u;
            std::vector<GpuVmInstr> folded;
            if (rule.vmLen > 0u &&
                optimizeStraightLineVm(plan.vmCode.data() + rule.vmOffset, rule.vmLen, folded) &&
                folded.size() < rule.vmLen) {
                rule.vmOffset = static_cast<std::uint32_t>(optVmCode.size());
                rule.vmLen = static_cast<std::uint32_t>(folded.size());
                optVmCode.insert(optVmCode.end(), folded.begin(), folded.end());
            }
            for (std::uint32_t pc = 0; pc < rule.vmLen; ++pc) {
                const auto& ins = optVmCode[rule.vmOffset + pc];
                if (ins.op == 1u && ins.index < 64u) {
                    dynamicObsMask |= (1ULL << ins.index);
                }
            }
        }
    }

    GraphSimParams params{};
    params.numTypes = plan.numTypes;
    params.maxSites = plan.maxSites;
    params.totalCapacity = plan.totalCapacity;
    params.totalMatchListSlots = plan.totalMatchListSlots;
    params.numMatchLists = static_cast<std::uint32_t>(plan.matchLists.size());
    params.numRules = static_cast<std::uint32_t>(plan.rules.size());
    params.numObservables = static_cast<std::uint32_t>(plan.observables.size());
    params.numOutputs = static_cast<std::uint32_t>(request.sampleTimes.size());
    params.batchSize = batchSize;
    params.maxEvents = static_cast<std::uint32_t>(request.maxEvents);
    params.baseSeed = request.seed;
    params.dynamicObsMask = dynamicObsMask;
    params.hasDynamicRules = hasDynamicRules;
    params.pad0 = 0u;

    // Precompute CSR per-type match list indices and O(1) match-list-backed observables.
    std::vector<std::uint32_t> typeMlCounts(plan.numTypes, 0u);
    for (const auto& ml : plan.matchLists) {
        if (ml.anchorType >= 0 && static_cast<std::uint32_t>(ml.anchorType) < plan.numTypes) {
            ++typeMlCounts[static_cast<std::size_t>(ml.anchorType)];
        }
    }
    std::vector<std::uint32_t> typeMlOffsets(static_cast<std::size_t>(plan.numTypes) + 1u, 0u);
    for (std::uint32_t t = 0; t < plan.numTypes; ++t) {
        typeMlOffsets[t + 1u] = typeMlOffsets[t] + typeMlCounts[t];
    }
    std::vector<std::uint32_t> typeMlIndices(plan.matchLists.size(), 0u);
    std::vector<std::uint32_t> typeMlWrite = typeMlOffsets;
    for (std::uint32_t mlIdx = 0; mlIdx < static_cast<std::uint32_t>(plan.matchLists.size()); ++mlIdx) {
        const auto& ml = plan.matchLists[mlIdx];
        if (ml.anchorType >= 0 && static_cast<std::uint32_t>(ml.anchorType) < plan.numTypes) {
            typeMlIndices[typeMlWrite[static_cast<std::size_t>(ml.anchorType)]++] = mlIdx;
        }
    }

    std::vector<std::uint32_t> obsDirectMl(plan.observables.size(), 0xFFFFFFFFu);
    std::vector<std::uint32_t> obsDirectWeight(plan.observables.size(), 0u);
    for (std::size_t oi = 0; oi < plan.observables.size(); ++oi) {
        const auto& obs = plan.observables[oi];
        if (obs.isSpecies != 0u || obs.termCount != 1u) continue;
        const auto& term = plan.obsTerms[obs.termOffset];
        if (term.nodeCount == 1u && term.bondCount == 0u) {
            const auto& n0 = plan.obsNodes[term.nodeOffset];
            if (n0.molType < 0 || static_cast<std::uint32_t>(n0.molType) >= plan.numTypes) continue;
            if (n0.constraintCount == 0u) {
                obsDirectMl[oi] = 0x80000000u | static_cast<std::uint32_t>(n0.molType);
                obsDirectWeight[oi] = term.weight;
                continue;
            }
            const std::uint32_t mlBegin = typeMlOffsets[static_cast<std::size_t>(n0.molType)];
            const std::uint32_t mlEnd = typeMlOffsets[static_cast<std::size_t>(n0.molType) + 1u];
            for (std::uint32_t k = mlBegin; k < mlEnd; ++k) {
                const std::uint32_t mlIdx = typeMlIndices[k];
                const auto& ml = plan.matchLists[mlIdx];
                if (ml.partnerType < 0 &&
                    constraintsEquivalent(plan.constraints,
                                          ml.node0ConstraintOffset, ml.node0ConstraintCount,
                                          n0.constraintOffset, n0.constraintCount)) {
                    obsDirectMl[oi] = mlIdx;
                    obsDirectWeight[oi] = term.weight;
                    break;
                }
            }
        } else if (term.nodeCount == 2u && term.bondCount == 1u) {
            const auto& n0 = plan.obsNodes[term.nodeOffset];
            const auto& n1 = plan.obsNodes[term.nodeOffset + 1u];
            const auto& b = plan.obsBonds[term.bondOffset];
            if (n0.molType < 0 || static_cast<std::uint32_t>(n0.molType) >= plan.numTypes) continue;
            std::uint16_t s0 = 0, s1 = 0;
            if (b.firstNode == 0u && b.secondNode == 1u) {
                s0 = b.firstSite; s1 = b.secondSite;
            } else if (b.firstNode == 1u && b.secondNode == 0u) {
                s0 = b.secondSite; s1 = b.firstSite;
            } else {
                continue;
            }
            const std::uint32_t mlBegin = typeMlOffsets[static_cast<std::size_t>(n0.molType)];
            const std::uint32_t mlEnd = typeMlOffsets[static_cast<std::size_t>(n0.molType) + 1u];
            for (std::uint32_t k = mlBegin; k < mlEnd; ++k) {
                const std::uint32_t mlIdx = typeMlIndices[k];
                const auto& ml = plan.matchLists[mlIdx];
                if (ml.partnerType == n1.molType &&
                    ml.bondSite0 == s0 && ml.bondSite1 == s1 &&
                    constraintsEquivalent(plan.constraints,
                                          ml.node0ConstraintOffset, ml.node0ConstraintCount,
                                          n0.constraintOffset, n0.constraintCount) &&
                    constraintsEquivalent(plan.constraints,
                                          ml.node1ConstraintOffset, ml.node1ConstraintCount,
                                          n1.constraintOffset, n1.constraintCount)) {
                    obsDirectMl[oi] = mlIdx;
                    obsDirectWeight[oi] = term.weight;
                    break;
                }
            }
        }
    }

    bool packedStatesOk = (plan.maxSites <= 8u && plan.numTypes <= 65535u);
    if (packedStatesOk) {
        for (const std::int32_t st : plan.initSiteState) {
            if (st < 0 || st > 255) { packedStatesOk = false; break; }
        }
    }
    if (packedStatesOk) {
        for (const auto& c : plan.constraints) {
            if (c.site >= 8u || (c.kind == 0u && (c.state < 0 || c.state > 255))) {
                packedStatesOk = false;
                break;
            }
        }
    }
    if (packedStatesOk) {
        for (const auto& a : plan.actions) {
            if (a.kind == 0u && (a.site >= 8u || a.value < 0 || a.value > 255)) {
                packedStatesOk = false;
                break;
            }
        }
    }

    std::vector<std::uint16_t> slotTypeHost(plan.totalCapacity, 0u);
    for (std::uint32_t t = 0; t < plan.numTypes; ++t) {
        const std::uint32_t start = plan.typeOffsets[t];
        const std::uint32_t cap = plan.typeCapacities[t];
        for (std::uint32_t k = 0; k < cap && start + k < plan.totalCapacity; ++k) {
            slotTypeHost[start + k] = static_cast<std::uint16_t>(t);
        }
    }

    std::vector<std::uint64_t> initMolStatePackedHost(plan.totalCapacity, 0ULL);
    if (packedStatesOk) {
        for (std::uint32_t m = 0; m < plan.totalCapacity; ++m) {
            std::uint64_t packed = 0ULL;
            for (std::uint32_t s = 0; s < plan.maxSites; ++s) {
                const std::int32_t st = plan.initSiteState[static_cast<std::size_t>(m) * plan.maxSites + s];
                packed |= (static_cast<std::uint64_t>(st & 0xFF) << (s * 8u));
            }
            initMolStatePackedHost[m] = packed;
        }
    }

    bool initHasNoBonds = true;
    std::vector<std::int32_t> initSiteBondPackedHost(
        static_cast<std::size_t>(plan.totalCapacity) * plan.maxSites, -1);
    for (std::size_t i = 0; i < initSiteBondPackedHost.size(); ++i) {
        const std::int32_t bm = plan.initSiteBondMol[i];
        const std::int32_t bs = plan.initSiteBondSite[i];
        if (bm >= 0 && bs >= 0) {
            initHasNoBonds = false;
            initSiteBondPackedHost[i] = (bm << 3) | (bs & 7);
        }
    }

    std::vector<CompiledMatchListHost> compiledMatchLists(plan.matchLists.size());
    std::vector<std::uint32_t> mlAnchorSiteMask(plan.matchLists.size(), 0x80000000u);
    std::vector<std::uint32_t> typeHasPartnerMl(plan.numTypes, 0u);
    std::uint32_t anyTypeHasPartnerMl = 0u;
    for (std::size_t mlIdx = 0; mlIdx < plan.matchLists.size(); ++mlIdx) {
        const auto& ml = plan.matchLists[mlIdx];
        auto& cml = compiledMatchLists[mlIdx];
        cml.anchorType = ml.anchorType;
        cml.partnerType = ml.partnerType;
        cml.node0ConstraintOffset = ml.node0ConstraintOffset;
        cml.node0ConstraintCount = ml.node0ConstraintCount;
        cml.node1ConstraintOffset = ml.node1ConstraintOffset;
        cml.node1ConstraintCount = ml.node1ConstraintCount;
        cml.bondSite0 = ml.bondSite0;
        cml.bondSite1 = ml.bondSite1;
        cml.listOffset = ml.listOffset;
        cml.listCapacity = ml.listCapacity;

        std::uint32_t mask = 0x80000000u; // bit 31: create/destroy life bit
        for (std::uint32_t ci = 0; ci < ml.node0ConstraintCount; ++ci) {
            const auto& c = plan.constraints[ml.node0ConstraintOffset + ci];
            if (c.site < 8u) {
                if (c.kind == 0u) {
                    mask |= (1u << c.site);
                    if (packedStatesOk) {
                        cml.n0StateMask64 |= (0xFFULL << (c.site * 8u));
                        cml.n0StateVal64 |= (static_cast<std::uint64_t>(c.state & 0xFF) << (c.site * 8u));
                    }
                } else if (c.kind == 1u) {
                    mask |= (1u << (8u + c.site));
                    cml.n0FreeMask |= static_cast<std::uint8_t>(1u << c.site);
                } else if (c.kind == 2u) {
                    mask |= (1u << (8u + c.site));
                    cml.n0BoundMask |= static_cast<std::uint8_t>(1u << c.site);
                }
            } else {
                mask = 0xFFFFFFFFu;
            }
        }
        if (ml.partnerType >= 0) {
            mask |= 0x40000000u; // bit 30: partner-inspecting 2-node match list
            if (ml.anchorType >= 0 && static_cast<std::uint32_t>(ml.anchorType) < plan.numTypes) {
                typeHasPartnerMl[static_cast<std::size_t>(ml.anchorType)] = 1u;
                anyTypeHasPartnerMl = 1u;
            }
            if (ml.bondSite0 < 8u) mask |= (1u << (8u + ml.bondSite0));
            else mask = 0xFFFFFFFFu;
            for (std::uint32_t ci = 0; ci < ml.node1ConstraintCount; ++ci) {
                const auto& c = plan.constraints[ml.node1ConstraintOffset + ci];
                if (c.site < 8u) {
                    if (c.kind == 0u && packedStatesOk) {
                        cml.n1StateMask64 |= (0xFFULL << (c.site * 8u));
                        cml.n1StateVal64 |= (static_cast<std::uint64_t>(c.state & 0xFF) << (c.site * 8u));
                    } else if (c.kind == 1u) {
                        cml.n1FreeMask |= static_cast<std::uint8_t>(1u << c.site);
                    } else if (c.kind == 2u) {
                        cml.n1BoundMask |= static_cast<std::uint8_t>(1u << c.site);
                    }
                }
            }
        }
        mlAnchorSiteMask[mlIdx] = mask;
    }
    params.pad0 = (anyTypeHasPartnerMl ? 0x01u : 0u) |
                  (packedStatesOk ? 0x02u : 0u) |
                  (initHasNoBonds ? 0x04u : 0u);

    // Try exact bond-free monomer species-count fast path (up to 32 reachable species, 16 types, 16 rules).
    bool monomerEligible = initHasNoBonds && packedStatesOk && plan.ruleFilters.empty() &&
                           plan.numTypes <= 16u && optRules.size() <= 16u && !optRules.empty();
    if (monomerEligible) {
        for (const auto& ml : compiledMatchLists) {
            if (ml.partnerType >= 0 || ml.n0BoundMask != 0u) { monomerEligible = false; break; }
        }
    }
    if (monomerEligible) {
        for (const auto& r : optRules) {
            if ((r.pad0 & 0x0Bu) != 0u || r.filterCount != 0u) { monomerEligible = false; break; }
        }
    }
    if (monomerEligible) {
        for (const auto& a : plan.actions) {
            if (a.kind == 1u || a.kind == 2u || a.kind == 5u) { monomerEligible = false; break; }
        }
    }
    if (monomerEligible) {
        for (const auto& obs : plan.observables) {
            if (obs.isSpecies != 0u) { monomerEligible = false; break; }
            for (std::uint32_t ti = 0; ti < obs.termCount; ++ti) {
                const auto& term = plan.obsTerms[obs.termOffset + ti];
                if (term.nodeCount != 1u || term.bondCount != 0u) { monomerEligible = false; break; }
            }
            if (!monomerEligible) break;
        }
    }

    if (monomerEligible) {
        // Discover all reachable (molType, packedState64) monomer species.
        std::vector<std::pair<std::uint32_t, std::uint64_t>> speciesKeys;
        auto findOrAddSpecies = [&](std::uint32_t mt, std::uint64_t st) -> int {
            for (std::size_t i = 0; i < speciesKeys.size(); ++i) {
                if (speciesKeys[i].first == mt && speciesKeys[i].second == st) return static_cast<int>(i);
            }
            if (speciesKeys.size() >= 32u) return -1;
            speciesKeys.emplace_back(mt, st);
            return static_cast<int>(speciesKeys.size() - 1u);
        };
        std::vector<std::uint32_t> initCounts;
        std::vector<std::uint32_t> initTypeCounts(plan.numTypes, 0u);
        for (std::uint32_t t = 0; t < plan.numTypes && monomerEligible; ++t) {
            const std::uint32_t start = plan.typeOffsets[t];
            const std::uint32_t cap = plan.typeCapacities[t];
            for (std::uint32_t k = 0; k < cap; ++k) {
                const std::uint32_t m = start + k;
                if (plan.initAlive[m] == 0) break;
                const int sp = findOrAddSpecies(t, initMolStatePackedHost[m]);
                if (sp < 0) { monomerEligible = false; break; }
                if (static_cast<std::size_t>(sp) >= initCounts.size()) initCounts.resize(static_cast<std::size_t>(sp) + 1u, 0u);
                ++initCounts[static_cast<std::size_t>(sp)];
                ++initTypeCounts[t];
            }
        }
        auto mlMatchesSpecies = [&](std::uint32_t mlIdx, std::size_t spIdx) -> bool {
            const auto& ml = compiledMatchLists[mlIdx];
            const auto [mt, st] = speciesKeys[spIdx];
            if (static_cast<std::int32_t>(mt) != ml.anchorType) return false;
            return (st & ml.n0StateMask64) == ml.n0StateVal64;
        };
        // Fixed-point closure over rule actions.
        bool changed = true;
        while (monomerEligible && changed) {
            changed = false;
            const std::size_t curN = speciesKeys.size();
            for (const auto& r : optRules) {
                std::vector<int> m0s, m1s;
                for (std::size_t sp = 0; sp < curN; ++sp) {
                    if (mlMatchesSpecies(r.matchList0, sp)) m0s.push_back(static_cast<int>(sp));
                    if (r.isTwoComponent != 0u && mlMatchesSpecies(r.matchList1, sp)) m1s.push_back(static_cast<int>(sp));
                }
                if (m0s.size() > 1u || m1s.size() > 1u) { monomerEligible = false; break; }
                if (m0s.empty() || (r.isTwoComponent != 0u && m1s.empty())) continue;
                int nodeMt[4] = {-1, -1, -1, -1};
                std::uint64_t nodeSt[4] = {0, 0, 0, 0};
                nodeMt[0] = static_cast<int>(speciesKeys[static_cast<std::size_t>(m0s[0])].first);
                nodeSt[0] = speciesKeys[static_cast<std::size_t>(m0s[0])].second;
                if (r.isTwoComponent != 0u) {
                    nodeMt[1] = static_cast<int>(speciesKeys[static_cast<std::size_t>(m1s[0])].first);
                    nodeSt[1] = speciesKeys[static_cast<std::size_t>(m1s[0])].second;
                }
                for (std::uint32_t ai = 0; ai < r.actionCount; ++ai) {
                    const auto& act = plan.actions[r.actionOffset + ai];
                    if (act.kind == 3u) {
                        if (act.targetNode >= 4u) { monomerEligible = false; break; }
                        nodeMt[act.targetNode] = act.value;
                        nodeSt[act.targetNode] = 0ULL;
                    }
                }
                for (std::uint32_t ai = 0; ai < r.actionCount && monomerEligible; ++ai) {
                    const auto& act = plan.actions[r.actionOffset + ai];
                    if (act.kind == 0u) {
                        if (act.targetNode >= 4u || nodeMt[act.targetNode] < 0) { monomerEligible = false; break; }
                        const std::uint32_t sh = static_cast<std::uint32_t>(act.site) * 8u;
                        nodeSt[act.targetNode] = (nodeSt[act.targetNode] & ~(0xFFULL << sh)) |
                                                 (static_cast<std::uint64_t>(act.value & 0xFF) << sh);
                    } else if (act.kind == 4u) {
                        if (act.targetNode >= 4u) { monomerEligible = false; break; }
                        nodeMt[act.targetNode] = -1;
                    }
                }
                for (int ni = 0; ni < 4 && monomerEligible; ++ni) {
                    if (nodeMt[ni] >= 0) {
                        const std::size_t before = speciesKeys.size();
                        if (findOrAddSpecies(static_cast<std::uint32_t>(nodeMt[ni]), nodeSt[ni]) < 0) {
                            monomerEligible = false;
                            break;
                        }
                        if (speciesKeys.size() > before) changed = true;
                    }
                }
            }
        }

        if (monomerEligible && !speciesKeys.empty()) {
            initCounts.resize(speciesKeys.size(), 0u);
            // Build observable term lists over species.
            std::vector<std::uint32_t> obsTermOffsets(plan.observables.size() + 1u, 0u);
            std::vector<MonomerObsTermHost> obsTermsHost;
            std::vector<std::uint32_t> obsSpMasks(plan.observables.size(), 0u);
            for (std::size_t oi = 0; oi < plan.observables.size(); ++oi) {
                obsTermOffsets[oi] = static_cast<std::uint32_t>(obsTermsHost.size());
                std::vector<std::uint32_t> wBySp(speciesKeys.size(), 0u);
                const auto& obs = plan.observables[oi];
                for (std::uint32_t ti = 0; ti < obs.termCount; ++ti) {
                    const auto& term = plan.obsTerms[obs.termOffset + ti];
                    const auto& n0 = plan.obsNodes[term.nodeOffset];
                    std::uint64_t sm = 0ULL, sv = 0ULL;
                    bool impossible = false;
                    for (std::uint32_t ci = 0; ci < n0.constraintCount; ++ci) {
                        const auto& c = plan.constraints[n0.constraintOffset + ci];
                        if (c.kind == 2u) { impossible = true; break; }
                        if (c.kind == 0u) {
                            sm |= (0xFFULL << (c.site * 8u));
                            sv |= (static_cast<std::uint64_t>(c.state & 0xFF) << (c.site * 8u));
                        }
                    }
                    if (impossible) continue;
                    for (std::size_t sp = 0; sp < speciesKeys.size(); ++sp) {
                        if (static_cast<std::int32_t>(speciesKeys[sp].first) == n0.molType &&
                            (speciesKeys[sp].second & sm) == sv) {
                            wBySp[sp] += term.weight;
                        }
                    }
                }
                for (std::size_t sp = 0; sp < speciesKeys.size(); ++sp) {
                    if (wBySp[sp] > 0u) {
                        if (wBySp[sp] > 65535u) { monomerEligible = false; break; }
                        obsTermsHost.push_back({static_cast<std::uint16_t>(sp), static_cast<std::uint16_t>(wBySp[sp])});
                        obsSpMasks[oi] |= (1u << sp);
                    }
                }
            }
            obsTermOffsets[plan.observables.size()] = static_cast<std::uint32_t>(obsTermsHost.size());

            // Build MonomerRuleDefHost list + 1D host-precomputed rate LUTs for single-observable dynamic rules.
            std::vector<float> rateLutHost;
            std::vector<MonomerRuleDefHost> mRules;
            mRules.reserve(optRules.size());
            bool allDynCoveredByLut = (speciesKeys.size() <= 8u && plan.numTypes <= 8u && optRules.size() <= 8u);
            for (const auto& r : optRules) {
                std::vector<int> m0s, m1s;
                for (std::size_t sp = 0; sp < speciesKeys.size(); ++sp) {
                    if (mlMatchesSpecies(r.matchList0, sp)) m0s.push_back(static_cast<int>(sp));
                    if (r.isTwoComponent != 0u && mlMatchesSpecies(r.matchList1, sp)) m1s.push_back(static_cast<int>(sp));
                }
                if (m0s.size() > 1u || m1s.size() > 1u) { monomerEligible = false; break; }
                if (m0s.empty() || (r.isTwoComponent != 0u && m1s.empty())) continue; // permanently zero rule
                if (r.isTwoComponent != 0u && r.isInterchangeable == 0u && m0s[0] == m1s[0]) {
                    monomerEligible = false;
                    break;
                }
                MonomerRuleDefHost mr{};
                mr.sp0 = static_cast<std::uint16_t>(m0s[0]);
                mr.sp1 = (r.isTwoComponent != 0u) ? static_cast<std::uint16_t>(m1s[0]) : 0u;
                mr.vmOffset = r.vmOffset;
                mr.vmLen = r.vmLen;
                mr.rate = r.rate;
                mr.isTwoComponent = r.isTwoComponent;
                mr.isInterchangeable = r.isInterchangeable;
                mr.isDynamicRate = r.isDynamicRate;
                mr.flags = (r.isTotalRate != 0u ? 0x01u : 0u) | ((r.pad0 & 0x04u) != 0u ? 0x02u : 0u);
                if (r.isDynamicRate != 0u) {
                    std::uint32_t mask = 0u;
                    int singleObs = -1;
                    bool multiObs = false;
                    for (std::uint32_t pc = 0; pc < r.vmLen; ++pc) {
                        const auto& ins = optVmCode[r.vmOffset + pc];
                        if (ins.op == 1u && ins.index < obsSpMasks.size()) {
                            mask |= obsSpMasks[ins.index];
                            if (singleObs < 0) singleObs = static_cast<int>(ins.index);
                            else if (singleObs != static_cast<int>(ins.index)) multiObs = true;
                        }
                    }
                    mr.dynSpMask = mask;
                    if (!multiObs) {
                        std::uint64_t maxVal = 0;
                        if (singleObs >= 0) {
                            const std::uint32_t beg = obsTermOffsets[static_cast<std::size_t>(singleObs)];
                            const std::uint32_t end = obsTermOffsets[static_cast<std::size_t>(singleObs) + 1u];
                            std::vector<std::uint64_t> maxByType(plan.numTypes, 0ULL);
                            for (std::uint32_t i = beg; i < end; ++i) {
                                const auto& mt = obsTermsHost[i];
                                const std::uint32_t t = speciesKeys[mt.sp].first;
                                maxByType[t] = std::max<std::uint64_t>(maxByType[t], mt.weight);
                            }
                            for (std::uint32_t t = 0; t < plan.numTypes; ++t) {
                                maxVal += maxByType[t] * static_cast<std::uint64_t>(plan.typeCapacities[t]);
                            }
                        }
                        constexpr std::uint64_t kMaxLutLen = 32768ULL;
                        const std::uint32_t lutLen = static_cast<std::uint32_t>(std::min<std::uint64_t>(maxVal + 1ULL, kMaxLutLen));
                        const bool coversAll = (maxVal + 1ULL <= kMaxLutLen);
                        mr.lutObsIdx = (singleObs >= 0) ? static_cast<std::uint16_t>(singleObs) : 0xFFFFu;
                        mr.lutOffset = static_cast<std::uint32_t>(rateLutHost.size());
                        mr.lutLen = lutLen;
                        rateLutHost.reserve(rateLutHost.size() + lutLen);
                        for (std::uint32_t v = 0; v < lutLen; ++v) {
                            rateLutHost.push_back(evalVmHost1D(optVmCode.data() + r.vmOffset, r.vmLen, static_cast<float>(v)));
                        }
                        if (!coversAll) allDynCoveredByLut = false;
                    } else {
                        allDynCoveredByLut = false;
                    }
                }
                // Compute net species & type deltas by simulating actions on the reactant tuple.
                int spDelta[32] = {0};
                int tDelta[16] = {0};
                int nodeMt[4] = {-1, -1, -1, -1};
                std::uint64_t nodeSt[4] = {0, 0, 0, 0};
                bool nodeReactant[4] = {false, false, false, false};
                nodeMt[0] = static_cast<int>(speciesKeys[mr.sp0].first);
                nodeSt[0] = speciesKeys[mr.sp0].second;
                nodeReactant[0] = true;
                --spDelta[mr.sp0];
                --tDelta[speciesKeys[mr.sp0].first];
                if (r.isTwoComponent != 0u) {
                    nodeMt[1] = static_cast<int>(speciesKeys[mr.sp1].first);
                    nodeSt[1] = speciesKeys[mr.sp1].second;
                    nodeReactant[1] = true;
                    --spDelta[mr.sp1];
                    --tDelta[speciesKeys[mr.sp1].first];
                }
                for (std::uint32_t ai = 0; ai < r.actionCount; ++ai) {
                    const auto& act = plan.actions[r.actionOffset + ai];
                    if (act.kind == 3u) {
                        // If overwriting a reactant slot (prevSlot), that reactant survives untouched!
                        if (nodeReactant[act.targetNode] && nodeMt[act.targetNode] >= 0) {
                            const int prevSp = findOrAddSpecies(static_cast<std::uint32_t>(nodeMt[act.targetNode]), nodeSt[act.targetNode]);
                            ++spDelta[prevSp];
                            ++tDelta[nodeMt[act.targetNode]];
                        }
                        nodeMt[act.targetNode] = act.value;
                        nodeSt[act.targetNode] = 0ULL;
                        nodeReactant[act.targetNode] = false;
                    }
                }
                for (std::uint32_t ai = 0; ai < r.actionCount; ++ai) {
                    const auto& act = plan.actions[r.actionOffset + ai];
                    if (act.kind == 0u) {
                        const std::uint32_t sh = static_cast<std::uint32_t>(act.site) * 8u;
                        nodeSt[act.targetNode] = (nodeSt[act.targetNode] & ~(0xFFULL << sh)) |
                                                 (static_cast<std::uint64_t>(act.value & 0xFF) << sh);
                    } else if (act.kind == 4u) {
                        nodeMt[act.targetNode] = -1;
                    }
                }
                for (int ni = 0; ni < 4; ++ni) {
                    if (nodeMt[ni] >= 0) {
                        const int prodSp = findOrAddSpecies(static_cast<std::uint32_t>(nodeMt[ni]), nodeSt[ni]);
                        if (prodSp < 0) { monomerEligible = false; break; }
                        ++spDelta[prodSp];
                        ++tDelta[nodeMt[ni]];
                    }
                }
                if (!monomerEligible) break;
                std::uint8_t dc = 0u, tdc = 0u;
                for (std::size_t sp = 0; sp < speciesKeys.size(); ++sp) {
                    if (spDelta[sp] != 0) {
                        if (dc >= 4u) { monomerEligible = false; break; }
                        mr.deltaSp[dc] = static_cast<std::int16_t>(sp);
                        mr.deltaVal[dc] = static_cast<std::int16_t>(spDelta[sp]);
                        ++dc;
                    }
                }
                for (std::uint32_t t = 0; t < plan.numTypes; ++t) {
                    if (tDelta[t] != 0) {
                        if (tdc >= 2u) { monomerEligible = false; break; }
                        mr.deltaType[tdc] = static_cast<std::int16_t>(t);
                        mr.deltaTypeVal[tdc] = static_cast<std::int16_t>(tDelta[t]);
                        ++tdc;
                    }
                }
                if (!monomerEligible) break;
                mr.deltaCount = dc;
                mr.typeDeltaCount = tdc;
                mRules.push_back(mr);
            }

            if (monomerEligible) {
                MonomerParamsHost mParams{};
                mParams.numSpecies = static_cast<std::uint32_t>(speciesKeys.size());
                mParams.numTypes = plan.numTypes;
                mParams.numRules = static_cast<std::uint32_t>(mRules.size());
                mParams.numObservables = static_cast<std::uint32_t>(plan.observables.size());
                mParams.numOutputs = static_cast<std::uint32_t>(request.sampleTimes.size());
                mParams.batchSize = batchSize;
                mParams.maxEvents = static_cast<std::uint32_t>(request.maxEvents);
                mParams.hasDynamicRules = hasDynamicRules;
                mParams.baseSeed = request.seed;

                @autoreleasepool {
                    id<MTLDevice> device = nil;
                    id<MTLCommandQueue> queue = nil;
                    id<MTLComputePipelineState> pipeline = nil;
                    const int monKind = allDynCoveredByLut ? 4 : 3;
                    metalRuntimeCache().getGraph(device, queue, pipeline, kNfnextGraphShader, monKind);

                    const auto flagBytes = checkedBytes(request.batchSize, sizeof(std::uint32_t));
                    const auto eventBytes = checkedBytes(request.batchSize, sizeof(std::uint64_t));
                    const auto outputBytes = checkedBytes(outputValues, sizeof(float));

                    ObjCOwned<id<MTLBuffer>> mBufs[13] = {
                        makeBuffer(device, &mParams, sizeof(mParams)),
                        makeBuffer(device, initCounts.data(), checkedBytes(initCounts.size(), sizeof(std::uint32_t))),
                        makeBuffer(device, initTypeCounts.data(), checkedBytes(initTypeCounts.size(), sizeof(std::uint32_t))),
                        makeBuffer(device, plan.typeCapacities.data(), checkedBytes(plan.typeCapacities.size(), sizeof(std::uint32_t))),
                        makeBuffer(device, mRules.data(), checkedBytes(mRules.size(), sizeof(MonomerRuleDefHost))),
                        makeBuffer(device, optVmCode.data(), checkedBytes(optVmCode.size(), sizeof(GpuVmInstr))),
                        makeBuffer(device, obsTermOffsets.data(), checkedBytes(obsTermOffsets.size(), sizeof(std::uint32_t))),
                        makeBuffer(device, obsTermsHost.data(), checkedBytes(obsTermsHost.size(), sizeof(MonomerObsTermHost))),
                        makeBuffer(device, sampleTimes.data(), checkedBytes(sampleTimes.size(), sizeof(float))),
                        makeBuffer(device, nullptr, outputBytes),
                        makeBuffer(device, nullptr, eventBytes),
                        makeBuffer(device, nullptr, flagBytes),
                        makeBuffer(device, rateLutHost.data(), checkedBytes(rateLutHost.size(), sizeof(float))),
                    };
                    std::size_t totalBytes = 0;
                    for (int i = 0; i < 13; ++i) {
                        if (!mBufs[i]) {
                            throw std::runtime_error("NFnext Metal graph backend: failed to allocate monomer buffer " + std::to_string(i));
                        }
                        totalBytes += [mBufs[i].get() length];
                    }
                    std::memset([mBufs[11].get() contents], 0, flagBytes);
                    const auto setupEnd = std::chrono::steady_clock::now();

                    const auto dispatchStart = std::chrono::steady_clock::now();
                    id<MTLCommandBuffer> command = [queue commandBuffer];
                    if (!command) throw std::runtime_error("NFnext Metal graph backend: failed to create command buffer");
                    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
                    if (!encoder) throw std::runtime_error("NFnext Metal graph backend: failed to create compute encoder");
                    [encoder setComputePipelineState:pipeline];
                    for (NSUInteger i = 0; i < 13; ++i) {
                        [encoder setBuffer:mBufs[i].get() offset:0 atIndex:i];
                    }
                    const MTLSize grid = MTLSizeMake(batchSize, 1, 1);
                    const NSUInteger groupWidth = std::min<NSUInteger>(32u, std::max<NSUInteger>(1, batchSize));
                    [encoder dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(groupWidth, 1, 1)];
                    [encoder endEncoding];
                    [command commit];
                    [command waitUntilCompleted];
                    const auto dispatchEnd = std::chrono::steady_clock::now();
                    if (command.status != MTLCommandBufferStatusCompleted) {
                        const std::string detail = command.error ? [[command.error localizedDescription] UTF8String] : "unknown command error";
                        throw std::runtime_error("NFnext Metal graph backend: command failed: " + detail);
                    }
                    const auto* flags = static_cast<const std::uint32_t*>([mBufs[11].get() contents]);
                    for (std::size_t t = 0; t < request.batchSize; ++t) {
                        if (flags[t] == 1u)
                            throw std::runtime_error("NFnext Metal graph backend: max_events exceeded in trajectory " + std::to_string(t));
                        if (flags[t] == 2u)
                            throw std::runtime_error("NFnext Metal graph backend: particle capacity exceeded in trajectory " + std::to_string(t));
                        if (flags[t] == 3u)
                            throw std::runtime_error("NFnext Metal graph backend: invalid dynamic rate in trajectory " + std::to_string(t));
                        if (flags[t] == 5u)
                            throw std::runtime_error("NFnext Metal graph backend: event clock cannot advance in trajectory " + std::to_string(t));
                    }
                    NfnextDeviceOutput output;
                    output.device = [[device name] UTF8String];
                    output.observables.resize(outputValues);
                    if (outputBytes != 0) std::memcpy(output.observables.data(), [mBufs[9].get() contents], outputBytes);
                    output.eventCounts.resize(request.batchSize);
                    std::memcpy(output.eventCounts.data(), [mBufs[10].get() contents], eventBytes);
                    output.dispatchWaitTimeMs = std::chrono::duration<double, std::milli>(dispatchEnd - dispatchStart).count();
                    output.setupTimeMs = std::chrono::duration<double, std::milli>(setupEnd - wallStart).count();
                    output.deviceMemoryBytes = totalBytes;
                    output.wallTimeMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wallStart).count();
                    return output;
                }
            }
        }
    }

    // Static DifferentComplex elimination theorem:
    // 1. Monomer proof: if either reactant of a 2-component bind has all bondable sites constrained free.
    // 2. Leaf-unbind proof: if either endpoint of a 2-node unbind has no other bondable (non-free) sites.
    // 3. Simple-tree type-contact-graph proof: if the connected component of the type-level site-bond
    //    multigraph is a simple tree (0 self-loops, 0 parallel edges, 0 cycles), every particle complex
    //    contains at most one molecule per type, so every edge is a bridge and '+' is always satisfied.
    if (packedStatesOk && plan.numTypes > 0u) {
        std::vector<std::uint8_t> bondableMask(plan.numTypes, 0u);
        std::vector<std::tuple<std::uint32_t, std::uint16_t, std::uint32_t, std::uint16_t>> siteEdges;
        auto addSiteEdge = [&](std::uint32_t tA, std::uint16_t sA, std::uint32_t tB, std::uint16_t sB) {
            if (tA < plan.numTypes && sA < 8u) bondableMask[tA] |= static_cast<std::uint8_t>(1u << sA);
            if (tB < plan.numTypes && sB < 8u) bondableMask[tB] |= static_cast<std::uint8_t>(1u << sB);
            if (tA > tB || (tA == tB && sA > sB)) {
                std::swap(tA, tB);
                std::swap(sA, sB);
            }
            const auto key = std::make_tuple(tA, sA, tB, sB);
            if (std::find(siteEdges.begin(), siteEdges.end(), key) == siteEdges.end()) {
                siteEdges.push_back(key);
            }
        };
        bool bondGraphExact = true;
        if (!initHasNoBonds) {
            for (std::uint32_t m = 0; m < plan.totalCapacity; ++m) {
                if (plan.initAlive[m] == 0) continue;
                const std::uint32_t tA = slotTypeHost[m];
                for (std::uint32_t s = 0; s < plan.maxSites; ++s) {
                    const int bp = initSiteBondPackedHost[static_cast<std::size_t>(m) * plan.maxSites + s];
                    if (bp >= 0) {
                        const std::uint32_t mB = static_cast<std::uint32_t>(bp >> 3);
                        const std::uint16_t sB = static_cast<std::uint16_t>(bp & 7);
                        if (mB < plan.totalCapacity) {
                            addSiteEdge(tA, static_cast<std::uint16_t>(s), slotTypeHost[mB], sB);
                        }
                    }
                }
            }
        }
        for (const auto& r : optRules) {
            int nodeTypes[4] = {-1, -1, -1, -1};
            const auto& ml0 = compiledMatchLists[r.matchList0];
            nodeTypes[0] = ml0.anchorType;
            if (r.isTwoComponent != 0u) {
                nodeTypes[1] = compiledMatchLists[r.matchList1].anchorType;
            } else if (ml0.partnerType >= 0) {
                nodeTypes[1] = ml0.partnerType;
            }
            for (std::uint32_t ai = 0; ai < r.actionCount; ++ai) {
                const auto& act = plan.actions[r.actionOffset + ai];
                if (act.kind == 3u && act.targetNode < 4u) nodeTypes[act.targetNode] = act.value;
            }
            for (std::uint32_t ai = 0; ai < r.actionCount; ++ai) {
                const auto& act = plan.actions[r.actionOffset + ai];
                if (act.kind == 1u) {
                    if (act.targetNode < 4u && act.partnerNode < 4u &&
                        nodeTypes[act.targetNode] >= 0 && nodeTypes[act.partnerNode] >= 0) {
                        addSiteEdge(static_cast<std::uint32_t>(nodeTypes[act.targetNode]), act.site,
                                    static_cast<std::uint32_t>(nodeTypes[act.partnerNode]), act.partnerSite);
                    } else {
                        bondGraphExact = false;
                    }
                }
            }
        }
        if (bondGraphExact) {
            // Check which type connected components are simple trees.
            std::vector<std::vector<std::uint32_t>> adj(plan.numTypes);
            std::vector<bool> typeHasSelfLoopOrMulti(plan.numTypes, false);
            for (const auto& [tA, sA, tB, sB] : siteEdges) {
                if (tA >= plan.numTypes || tB >= plan.numTypes) continue;
                if (tA == tB) {
                    typeHasSelfLoopOrMulti[tA] = true;
                } else {
                    if (std::find(adj[tA].begin(), adj[tA].end(), tB) != adj[tA].end()) {
                        typeHasSelfLoopOrMulti[tA] = true;
                        typeHasSelfLoopOrMulti[tB] = true;
                    } else {
                        adj[tA].push_back(tB);
                        adj[tB].push_back(tA);
                    }
                }
            }
            std::vector<bool> typeInSimpleTree(plan.numTypes, false);
            std::vector<bool> visited(plan.numTypes, false);
            for (std::uint32_t t = 0; t < plan.numTypes; ++t) {
                if (visited[t]) continue;
                std::vector<std::uint32_t> comp;
                std::size_t qh = 0;
                visited[t] = true;
                comp.push_back(t);
                bool bad = false;
                std::size_t degSum = 0;
                while (qh < comp.size()) {
                    const std::uint32_t u = comp[qh++];
                    if (typeHasSelfLoopOrMulti[u]) bad = true;
                    degSum += adj[u].size();
                    for (const std::uint32_t v : adj[u]) {
                        if (!visited[v]) {
                            visited[v] = true;
                            comp.push_back(v);
                        }
                    }
                }
                const std::size_t numEdges = degSum / 2u;
                if (!bad && numEdges + 1u == comp.size()) {
                    for (const std::uint32_t u : comp) typeInSimpleTree[u] = true;
                }
            }

            for (auto& r : optRules) {
                const auto& ml0 = compiledMatchLists[r.matchList0];
                if ((r.pad0 & 0x01u) != 0u && r.isTwoComponent != 0u) {
                    const auto& ml1 = compiledMatchLists[r.matchList1];
                    const bool m0Monomer = (ml0.partnerType < 0 && ml0.anchorType >= 0 &&
                        static_cast<std::uint32_t>(ml0.anchorType) < plan.numTypes &&
                        (bondableMask[static_cast<std::size_t>(ml0.anchorType)] & ~ml0.n0FreeMask) == 0u);
                    const bool m1Monomer = (ml1.partnerType < 0 && ml1.anchorType >= 0 &&
                        static_cast<std::uint32_t>(ml1.anchorType) < plan.numTypes &&
                        (bondableMask[static_cast<std::size_t>(ml1.anchorType)] & ~ml1.n0FreeMask) == 0u);
                    bool simpleTreeBind = false;
                    if (ml0.partnerType < 0 && ml1.partnerType < 0 &&
                        ml0.anchorType >= 0 && ml1.anchorType >= 0 &&
                        ml0.anchorType != ml1.anchorType &&
                        static_cast<std::uint32_t>(ml0.anchorType) < plan.numTypes &&
                        static_cast<std::uint32_t>(ml1.anchorType) < plan.numTypes &&
                        typeInSimpleTree[static_cast<std::size_t>(ml0.anchorType)] &&
                        typeInSimpleTree[static_cast<std::size_t>(ml1.anchorType)]) {
                        for (std::uint32_t ai = 0; ai < r.actionCount; ++ai) {
                            const auto& act = plan.actions[r.actionOffset + ai];
                            if (act.kind == 1u &&
                                ((act.targetNode == 0u && act.partnerNode == 1u &&
                                  act.site < 8u && act.partnerSite < 8u &&
                                  (ml0.n0FreeMask & (1u << act.site)) != 0u &&
                                  (ml1.n0FreeMask & (1u << act.partnerSite)) != 0u) ||
                                 (act.targetNode == 1u && act.partnerNode == 0u &&
                                  act.site < 8u && act.partnerSite < 8u &&
                                  (ml1.n0FreeMask & (1u << act.site)) != 0u &&
                                  (ml0.n0FreeMask & (1u << act.partnerSite)) != 0u))) {
                                simpleTreeBind = true;
                                break;
                            }
                        }
                    }
                    if (m0Monomer || m1Monomer || simpleTreeBind) {
                        r.pad0 &= static_cast<std::uint8_t>(~0x01u);
                    }
                }
                if ((r.pad0 & 0x02u) != 0u && ml0.partnerType >= 0) {
                    bool hasBindAction = false;
                    for (std::uint32_t ai = 0; ai < r.actionCount; ++ai) {
                        if (plan.actions[r.actionOffset + ai].kind == 1u) { hasBindAction = true; break; }
                    }
                    if (!hasBindAction && ml0.anchorType >= 0 && ml0.partnerType >= 0 &&
                        static_cast<std::uint32_t>(ml0.anchorType) < plan.numTypes &&
                        static_cast<std::uint32_t>(ml0.partnerType) < plan.numTypes &&
                        ml0.bondSite0 < 8u && ml0.bondSite1 < 8u) {
                        const std::uint8_t rem0 = static_cast<std::uint8_t>(
                            bondableMask[static_cast<std::size_t>(ml0.anchorType)] & ~(1u << ml0.bondSite0) & ~ml0.n0FreeMask);
                        const std::uint8_t rem1 = static_cast<std::uint8_t>(
                            bondableMask[static_cast<std::size_t>(ml0.partnerType)] & ~(1u << ml0.bondSite1) & ~ml0.n1FreeMask);
                        const bool simpleTreeUnbind = (ml0.anchorType != ml0.partnerType &&
                            typeInSimpleTree[static_cast<std::size_t>(ml0.anchorType)] &&
                            typeInSimpleTree[static_cast<std::size_t>(ml0.partnerType)]);
                        if (rem0 == 0u || rem1 == 0u || simpleTreeUnbind) {
                            r.pad0 &= static_cast<std::uint8_t>(~0x02u);
                        }
                    }
                }
            }
        }
    }

    bool useStaticBase = (hasDynamicRules == 0u) && packedStatesOk &&
                         plan.ruleFilters.empty() && plan.totalCapacity <= 65534u;
    bool hasDiffComplexRules = false;
    for (const auto& r : optRules) {
        if ((r.pad0 & 0x03u) != 0u) hasDiffComplexRules = true;
        if (useStaticBase && (r.createdCount != 0u || (r.pad0 & 0x08u) != 0u || r.filterCount != 0u)) {
            useStaticBase = false;
        }
    }
    if (useStaticBase) {
        for (const auto& a : plan.actions) {
            if (a.kind >= 3u) {
                useStaticBase = false;
                break;
            }
        }
    }
    const bool useStaticFast = useStaticBase && !hasDiffComplexRules;
    const bool useDiffComp = useStaticBase && hasDiffComplexRules;
    const int kernelKind = useStaticFast ? 1 : (useDiffComp ? 2 : 0);

    @autoreleasepool {
        id<MTLDevice> device = nil;
        id<MTLCommandQueue> queue = nil;
        id<MTLComputePipelineState> pipeline = nil;
        metalRuntimeCache().getGraph(device, queue, pipeline, kNfnextGraphShader, kernelKind);

        const auto flagBytes = checkedBytes(request.batchSize, sizeof(std::uint32_t));
        const auto eventBytes = checkedBytes(request.batchSize, sizeof(std::uint64_t));
        const auto outputBytes = checkedBytes(outputValues, sizeof(float));

        // Build matchList -> dependent rules CSR for O(deg) incremental propensity maintenance.
        std::vector<std::vector<std::uint32_t>> mlDepVec(plan.matchLists.size());
        for (std::uint32_t r = 0; r < static_cast<std::uint32_t>(plan.rules.size()); ++r) {
            const auto& rule = plan.rules[r];
            if (rule.matchList0 < plan.matchLists.size()) {
                mlDepVec[rule.matchList0].push_back(r);
            }
            if (rule.isTwoComponent != 0u && rule.matchList1 < plan.matchLists.size() &&
                rule.matchList1 != rule.matchList0) {
                mlDepVec[rule.matchList1].push_back(r);
            }
        }
        std::vector<std::uint32_t> mlDepRuleOffsets(plan.matchLists.size() + 1u, 0u);
        std::size_t totalDeps = 0;
        for (std::size_t i = 0; i < plan.matchLists.size(); ++i) {
            mlDepRuleOffsets[i] = static_cast<std::uint32_t>(totalDeps);
            totalDeps += mlDepVec[i].size();
        }
        mlDepRuleOffsets[plan.matchLists.size()] = static_cast<std::uint32_t>(totalDeps);
        std::vector<std::uint32_t> mlDepRuleIndices;
        mlDepRuleIndices.reserve(totalDeps);
        for (const auto& v : mlDepVec) {
            mlDepRuleIndices.insert(mlDepRuleIndices.end(), v.begin(), v.end());
        }

        // Build 1D rate LUTs for single-observable dynamic rules in nfnext_graph_batch (when packedStatesOk).
        std::vector<std::uint32_t> ruleLutObsIdx(optRules.size(), 0xFFFFFFFFu);
        std::vector<std::uint32_t> ruleLutOffset(optRules.size(), 0u);
        std::vector<std::uint32_t> ruleLutLen(optRules.size(), 0u);
        std::vector<float> generalRateLut;
        if (hasDynamicRules != 0u && packedStatesOk && kernelKind == 0) {
            constexpr std::uint32_t kGenLutMax = 4096u;
            for (std::size_t ri = 0; ri < optRules.size(); ++ri) {
                const auto& r = optRules[ri];
                if (r.isDynamicRate == 0u || r.vmLen == 0u) continue;
                int singleObs = -1;
                bool multiObs = false;
                for (std::uint32_t pc = 0; pc < r.vmLen; ++pc) {
                    const auto& ins = optVmCode[r.vmOffset + pc];
                    if (ins.op == 1u) {
                        if (singleObs < 0) singleObs = static_cast<int>(ins.index);
                        else if (singleObs != static_cast<int>(ins.index)) multiObs = true;
                    }
                }
                if (!multiObs) {
                    const std::uint32_t lLen = (singleObs < 0) ? 1u : kGenLutMax;
                    ruleLutObsIdx[ri] = (singleObs < 0) ? 0xFFFFFFFFu : static_cast<std::uint32_t>(singleObs);
                    ruleLutOffset[ri] = static_cast<std::uint32_t>(generalRateLut.size());
                    ruleLutLen[ri] = lLen;
                    generalRateLut.reserve(generalRateLut.size() + lLen);
                    for (std::uint32_t v = 0; v < lLen; ++v) {
                        generalRateLut.push_back(evalVmHost1D(optVmCode.data() + r.vmOffset, r.vmLen, static_cast<float>(v)));
                    }
                }
            }
        }

        // Precompute transposed per-type site-dirty -> local match-list bitset (17 masks/type).
        std::vector<std::uint32_t> typeDirtyMlMask(static_cast<std::size_t>(plan.numTypes) * 17u, 0u);
        for (std::uint32_t t = 0u; t < plan.numTypes; ++t) {
            const std::uint32_t mlBegin = typeMlOffsets[t];
            const std::uint32_t mlEnd = typeMlOffsets[t + 1u];
            const std::uint32_t mlCount = mlEnd - mlBegin;
            if (mlCount > 32u) continue;
            for (std::uint32_t localK = 0u; localK < mlCount; ++localK) {
                const std::uint32_t mlIdx = typeMlIndices[mlBegin + localK];
                const std::uint32_t mask = mlAnchorSiteMask[mlIdx];
                const std::uint32_t bit = 1u << localK;
                for (std::uint32_t b = 0u; b < 16u; ++b) {
                    if ((mask & (1u << b)) != 0u) {
                        typeDirtyMlMask[static_cast<std::size_t>(t) * 17u + b] |= bit;
                    }
                }
                if ((mask & 0x40000000u) != 0u) {
                    typeDirtyMlMask[static_cast<std::size_t>(t) * 17u + 16u] |= bit;
                }
            }
        }

        std::vector<std::uint32_t> typeMeta;
        typeMeta.reserve(static_cast<std::size_t>(plan.numTypes) * 22u + 2u +
                         plan.matchLists.size() * 3u + plan.observables.size() * 2u +
                         mlDepRuleIndices.size() + optRules.size() * 3u);
        typeMeta.insert(typeMeta.end(), plan.typeOffsets.begin(), plan.typeOffsets.end());
        typeMeta.insert(typeMeta.end(), plan.typeCapacities.begin(), plan.typeCapacities.end());
        typeMeta.insert(typeMeta.end(), plan.typeSiteCounts.begin(), plan.typeSiteCounts.end());
        typeMeta.insert(typeMeta.end(), typeMlOffsets.begin(), typeMlOffsets.end());
        typeMeta.insert(typeMeta.end(), typeMlIndices.begin(), typeMlIndices.end());
        typeMeta.insert(typeMeta.end(), obsDirectMl.begin(), obsDirectMl.end());
        typeMeta.insert(typeMeta.end(), obsDirectWeight.begin(), obsDirectWeight.end());
        typeMeta.insert(typeMeta.end(), mlAnchorSiteMask.begin(), mlAnchorSiteMask.end());
        typeMeta.insert(typeMeta.end(), typeHasPartnerMl.begin(), typeHasPartnerMl.end());
        typeMeta.insert(typeMeta.end(), mlDepRuleOffsets.begin(), mlDepRuleOffsets.end());
        typeMeta.insert(typeMeta.end(), mlDepRuleIndices.begin(), mlDepRuleIndices.end());
        typeMeta.insert(typeMeta.end(), ruleLutObsIdx.begin(), ruleLutObsIdx.end());
        typeMeta.insert(typeMeta.end(), ruleLutOffset.begin(), ruleLutOffset.end());
        typeMeta.insert(typeMeta.end(), ruleLutLen.begin(), ruleLutLen.end());
        typeMeta.insert(typeMeta.end(), typeDirtyMlMask.begin(), typeDirtyMlMask.end());

        const NSUInteger groupWidth = std::min<NSUInteger>(32u, std::max<NSUInteger>(1, batchSize));
        const std::size_t rawTgBytes =
            (optRules.size() * sizeof(float) + plan.matchLists.size() * sizeof(std::uint16_t)) *
            static_cast<std::size_t>(groupWidth);
        const std::size_t tgBytes = (rawTgBytes + 15u) & ~std::size_t(15u);
        const bool useTg = (useStaticFast || useDiffComp) && tgBytes > 0u &&
                           tgBytes <= 16384u && tgBytes <= static_cast<std::size_t>([device maxThreadgroupMemoryLength]);
        if (useTg) {
            params.pad0 |= 0x08u;
        }

        const std::size_t scratchSlots = checkedBytes(totalParticleSlots, useDiffComp ? 4u : 2u);
        const std::size_t markScratchSlots = checkedBytes(totalParticleSlots, 2u);
        const std::size_t perTypeFields = (kernelKind == 0) ? 3u : 2u;
        std::size_t markTotalUints = markScratchSlots +
            checkedBytes(request.batchSize, static_cast<std::size_t>(plan.numTypes) * perTypeFields) +
            checkedBytes(request.batchSize, plan.rules.size());
        if (hasDynamicRules != 0u) {
            markTotalUints += checkedBytes(request.batchSize, plan.observables.size());
        }

        const std::size_t buf22Bytes = (useStaticFast || useDiffComp || packedStatesOk)
            ? checkedBytes(totalParticleSlots, sizeof(std::uint32_t))
            : checkedBytes(totalSiteSlots, sizeof(std::int32_t));
        const std::size_t packedStateBytes = packedStatesOk
            ? checkedBytes(totalParticleSlots, sizeof(std::uint64_t))
            : sizeof(std::uint64_t);
        const std::size_t mlElemBytes = (useStaticFast || useDiffComp) ? sizeof(std::uint16_t) : sizeof(std::int32_t);

        struct ScratchGuard {
            MetalRuntimeCache::GraphScratchPool pool;
            ~ScratchGuard() { metalRuntimeCache().releaseScratch(std::move(pool)); }
        } scratchGuard{metalRuntimeCache().acquireScratch()};

        const std::size_t privReq[10] = {
            checkedBytes(scratchSlots, sizeof(std::int32_t)),        // 0 -> bind 2
            checkedBytes(markTotalUints, sizeof(std::uint32_t)),     // 1 -> bind 3
            checkedBytes(totalParticleSlots, sizeof(std::int8_t)),   // 2 -> bind 19
            checkedBytes(totalParticleSlots, sizeof(std::uint8_t)),  // 3 -> bind 20
            packedStateBytes,                                        // 4 -> bind 21
            buf22Bytes,                                              // 5 -> bind 22
            checkedBytes(totalSiteSlots, sizeof(std::int32_t)),      // 6 -> bind 23
            checkedBytes(totalMlSlots, mlElemBytes),                 // 7 -> bind 24
            checkedBytes(totalMlSlots, mlElemBytes),                 // 8 -> bind 25
            checkedBytes(totalMlCounts, sizeof(std::uint32_t)),      // 9 -> bind 26
        };
        for (int pi = 0; pi < 10; ++pi) {
            const std::size_t need = privReq[pi] == 0 ? sizeof(std::uint32_t) : privReq[pi];
            if (!scratchGuard.pool.bufs[pi] || scratchGuard.pool.sizes[pi] < need) {
                scratchGuard.pool.bufs[pi] = makePrivateBuffer(device, need);
                if (!scratchGuard.pool.bufs[pi]) {
                    throw std::runtime_error("NFnext Metal graph backend: failed to allocate pooled device buffer " + std::to_string(pi));
                }
                scratchGuard.pool.sizes[pi] = need;
            }
        }

        ObjCOwned<id<MTLBuffer>> ownedShared[21] = {
            makeBuffer(device, &params, sizeof(params)),                                                             // 0 -> bind 0
            makeBuffer(device, typeMeta.data(), checkedBytes(typeMeta.size(), sizeof(std::uint32_t))),               // 1 -> bind 1
            makeBuffer(device, plan.initAlive.data(), checkedBytes(plan.initAlive.size(), sizeof(std::int8_t))),     // 2 -> bind 4
            makeBuffer(device, slotTypeHost.data(), checkedBytes(slotTypeHost.size(), sizeof(std::uint16_t))),       // 3 -> bind 5
            makeBuffer(device, initMolStatePackedHost.data(), checkedBytes(initMolStatePackedHost.size(), sizeof(std::uint64_t))), // 4 -> bind 6
            makeBuffer(device, packedStatesOk ? (generalRateLut.empty() ? nullptr : static_cast<const void*>(generalRateLut.data())) : static_cast<const void*>(plan.initSiteState.data()),
                       packedStatesOk ? checkedBytes(generalRateLut.size(), sizeof(float)) : checkedBytes(plan.initSiteState.size(), sizeof(std::int32_t))), // 5 -> bind 7
            makeBuffer(device, initSiteBondPackedHost.data(), initHasNoBonds ? sizeof(std::int32_t) : checkedBytes(initSiteBondPackedHost.size(), sizeof(std::int32_t))), // 6 -> bind 8
            makeBuffer(device, plan.constraints.data(), checkedBytes(plan.constraints.size(), sizeof(GpuSiteConstraint))), // 7 -> bind 9
            makeBuffer(device, compiledMatchLists.data(), checkedBytes(compiledMatchLists.size(), sizeof(CompiledMatchListHost))), // 8 -> bind 10
            makeBuffer(device, plan.actions.data(), checkedBytes(plan.actions.size(), sizeof(GpuRuleAction))),       // 9 -> bind 11
            makeBuffer(device, optRules.data(), checkedBytes(optRules.size(), sizeof(GpuGraphRule))),                // 10 -> bind 12
            makeBuffer(device, optVmCode.data(), checkedBytes(optVmCode.size(), sizeof(GpuVmInstr))),                // 11 -> bind 13
            makeBuffer(device, plan.obsNodes.data(), checkedBytes(plan.obsNodes.size(), sizeof(GpuObsPatternNode))), // 12 -> bind 14
            makeBuffer(device, plan.obsBonds.data(), checkedBytes(plan.obsBonds.size(), sizeof(GpuObsPatternBond))), // 13 -> bind 15
            makeBuffer(device, plan.obsTerms.data(), checkedBytes(plan.obsTerms.size(), sizeof(GpuObsTermDef))),     // 14 -> bind 16
            makeBuffer(device, plan.observables.data(), checkedBytes(plan.observables.size(), sizeof(GpuObsDef))),   // 15 -> bind 17
            makeBuffer(device, sampleTimes.data(), checkedBytes(sampleTimes.size(), sizeof(float))),                 // 16 -> bind 18
            makeBuffer(device, nullptr, outputBytes),                                                                // 17 -> bind 27
            makeBuffer(device, nullptr, eventBytes),                                                                 // 18 -> bind 28
            makeBuffer(device, nullptr, flagBytes),                                                                  // 19 -> bind 29
            makeBuffer(device, plan.ruleFilters.data(), checkedBytes(plan.ruleFilters.size(), sizeof(GpuRuleFilter))), // 20 -> bind 30
        };
        id<MTLBuffer> boundBufs[31] = {
            ownedShared[0].get(), ownedShared[1].get(),
            scratchGuard.pool.bufs[0].get(), scratchGuard.pool.bufs[1].get(),
            ownedShared[2].get(), ownedShared[3].get(), ownedShared[4].get(), ownedShared[5].get(),
            ownedShared[6].get(), ownedShared[7].get(), ownedShared[8].get(), ownedShared[9].get(),
            ownedShared[10].get(), ownedShared[11].get(), ownedShared[12].get(), ownedShared[13].get(),
            ownedShared[14].get(), ownedShared[15].get(), ownedShared[16].get(),
            scratchGuard.pool.bufs[2].get(), scratchGuard.pool.bufs[3].get(),
            scratchGuard.pool.bufs[4].get(), scratchGuard.pool.bufs[5].get(),
            scratchGuard.pool.bufs[6].get(), scratchGuard.pool.bufs[7].get(),
            scratchGuard.pool.bufs[8].get(), scratchGuard.pool.bufs[9].get(),
            ownedShared[17].get(), ownedShared[18].get(), ownedShared[19].get(), ownedShared[20].get(),
        };
        std::size_t totalBytes = 0;
        for (int i = 0; i < 21; ++i) {
            if (!ownedShared[i]) {
                throw std::runtime_error("NFnext Metal graph backend: failed to allocate shared device buffer " + std::to_string(i));
            }
            totalBytes += [ownedShared[i].get() length];
        }
        for (int pi = 0; pi < 10; ++pi) {
            totalBytes += (privReq[pi] == 0 ? sizeof(std::uint32_t) : privReq[pi]);
        }
        std::memset([ownedShared[19].get() contents], 0, flagBytes);
        const auto setupEnd = std::chrono::steady_clock::now();

        const auto dispatchStart = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> command = [queue commandBuffer];
        if (!command) throw std::runtime_error("NFnext Metal graph backend: failed to create command buffer");
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) throw std::runtime_error("NFnext Metal graph backend: failed to create compute encoder");
        [encoder setComputePipelineState:pipeline];
        for (NSUInteger i = 0; i < 31; ++i) {
            [encoder setBuffer:boundBufs[i] offset:0 atIndex:i];
        }
        if (useStaticFast || useDiffComp) {
            [encoder setThreadgroupMemoryLength:(useTg ? tgBytes : 16u) atIndex:0];
        }
        const MTLSize grid = MTLSizeMake(batchSize, 1, 1);
        [encoder dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(groupWidth, 1, 1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        const auto dispatchEnd = std::chrono::steady_clock::now();
        if (command.status != MTLCommandBufferStatusCompleted) {
            const std::string detail = command.error ? [[command.error localizedDescription] UTF8String] : "unknown command error";
            throw std::runtime_error("NFnext Metal graph backend: command failed: " + detail);
        }

        const auto* flags = static_cast<const std::uint32_t*>([ownedShared[19].get() contents]);
        for (std::size_t t = 0; t < request.batchSize; ++t) {
            if (flags[t] == 1u)
                throw std::runtime_error("NFnext Metal graph backend: max_events exceeded in trajectory " + std::to_string(t));
            if (flags[t] == 2u)
                throw std::runtime_error("NFnext Metal graph backend: particle capacity exceeded in trajectory " + std::to_string(t));
            if (flags[t] == 3u)
                throw std::runtime_error("NFnext Metal graph backend: invalid dynamic rate in trajectory " + std::to_string(t));
            if (flags[t] == 4u)
                throw std::runtime_error("NFnext Metal graph backend: complex size exceeded bounded BFS limit in trajectory " + std::to_string(t));
            if (flags[t] == 5u)
                throw std::runtime_error("NFnext Metal graph backend: event clock cannot advance in trajectory " + std::to_string(t));
        }

        NfnextDeviceOutput output;
        output.device = [[device name] UTF8String];
        output.observables.resize(outputValues);
        if (outputBytes != 0) std::memcpy(output.observables.data(), [ownedShared[17].get() contents], outputBytes);
        output.eventCounts.resize(request.batchSize);
        std::memcpy(output.eventCounts.data(), [ownedShared[18].get() contents], eventBytes);
        output.dispatchWaitTimeMs = std::chrono::duration<double, std::milli>(dispatchEnd - dispatchStart).count();
        output.setupTimeMs = std::chrono::duration<double, std::milli>(setupEnd - wallStart).count();
        output.deviceMemoryBytes = totalBytes;
        output.wallTimeMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wallStart).count();
        return output;
    }
}

} // namespace bng::engine::detail
