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

void scheduleForState(
    uint index,
    int state,
    float now,
    constant SimParams& params,
    constant uint* transitionOffsets,
    constant int* transitionDestinations,
    constant float* transitionRates,
    device float* nextTimes,
    device int* nextDestinations,
    device ulong* rngStates,
    device ulong* rngIncrements)
{
    PCG32 rng;
    rng.state = rngStates[index];
    rng.inc = rngIncrements[index];
    const uint begin = transitionOffsets[(uint)state];
    const uint end = transitionOffsets[(uint)state + 1];
    float total = 0.0f;
    for (uint i = begin; i < end; ++i) total += transitionRates[i];
    if (!(total > 0.0f)) {
        nextTimes[index] = INFINITY;
        nextDestinations[index] = -1;
        rngStates[index] = rng.state;
        return;
    }
    const float waitDraw = rng.next_float01();
    const float target = rng.next_float01() * total;
    const float wait = -log(waitDraw) / total;
    float cumulative = 0.0f;
    int destination = -1;
    int lastPositive = -1;
    bool found = false;
    for (uint i = begin; i < end; ++i) {
        const float rate = transitionRates[i];
        if (!(rate > 0.0f)) continue;
        lastPositive = transitionDestinations[i];
        cumulative += rate;
        if (cumulative >= target) {
            destination = transitionDestinations[i];
            found = true;
            break;
        }
    }
    if (!found) destination = lastPositive;
    nextTimes[index] = now + wait;
    nextDestinations[index] = destination;
    rngStates[index] = rng.state;
}

inline bool unaryEarlier(
    uint a,
    uint b,
    uint particleBase,
    device const float* nextTimes)
{
    const float ta = nextTimes[particleBase + a];
    const float tb = nextTimes[particleBase + b];
    return (ta < tb) || (ta == tb && a < b);
}

void unarySiftDown(
    uint i,
    uint n,
    uint particleBase,
    device uint* heap,
    device const float* nextTimes)
{
    const uint val = heap[particleBase + i];
    for (;;) {
        const uint left = 2u * i + 1u;
        if (left >= n) break;
        uint best = left;
        const uint right = left + 1u;
        if (right < n &&
            unaryEarlier(heap[particleBase + right], heap[particleBase + left], particleBase, nextTimes)) {
            best = right;
        }
        const uint bestVal = heap[particleBase + best];
        if (!unaryEarlier(bestVal, val, particleBase, nextTimes)) break;
        heap[particleBase + i] = bestVal;
        i = best;
    }
    heap[particleBase + i] = val;
}

kernel void nfnext_unary_state_batch(
    constant SimParams& params [[buffer(0)]],
    constant uint* transitionOffsets [[buffer(1)]],
    constant int* transitionDestinations [[buffer(2)]],
    constant float* transitionRates [[buffer(3)]],
    constant int* initialStates [[buffer(4)]],
    constant int* observableStates [[buffer(5)]],
    constant float* sampleTimes [[buffer(6)]],
    device int* particleStates [[buffer(7)]],
    device float* outputs [[buffer(8)]],
    device ulong* eventCounts [[buffer(9)]],
    device uint* errorFlags [[buffer(10)]],
    device float* nextTimes [[buffer(11)]],
    device int* nextDestinations [[buffer(12)]],
    device ulong* rngStates [[buffer(13)]],
    device ulong* rngIncrements [[buffer(14)]],
    device uint* eventHeap [[buffer(15)]],
    uint trajectory [[thread_position_in_grid]])
{
    if (trajectory >= params.batchSize) return;
    const uint particleBase = trajectory * params.numParticles;
    const uint nParticles = params.numParticles;
    for (uint particle = 0; particle < nParticles; ++particle) {
        const uint index = particleBase + particle;
        particleStates[index] = initialStates[particle];
        eventHeap[index] = particle;
        PCG32 rng;
        const ulong stream = (ulong)trajectory * (ulong)nParticles + (ulong)particle;
        const ulong key = params.baseSeed + stream * 2ULL;
        rng.init(splitmix64(key), splitmix64(key + 1ULL));
        rngStates[index] = rng.state;
        rngIncrements[index] = rng.inc;
        scheduleForState(index, particleStates[index], 0.0f, params,
                         transitionOffsets, transitionDestinations, transitionRates,
                         nextTimes, nextDestinations, rngStates, rngIncrements);
    }
    // Build O(N) binary min-heap keyed by (nextTime, particle) for bit-exact tie-breaking.
    if (nParticles > 1u) {
        for (int i = (int)(nParticles / 2u) - 1; i >= 0; --i) {
            unarySiftDown((uint)i, nParticles, particleBase, eventHeap, nextTimes);
        }
    }

    ulong events = 0ULL;
    for (uint output = 0; output < params.numOutputs; ++output) {
        const float sampleTime = sampleTimes[output];
        if (nParticles > 0u) {
            for (;;) {
                const uint selected = eventHeap[particleBase];
                const uint index = particleBase + selected;
                const float earliest = nextTimes[index];
                if (!isfinite(earliest) || earliest > sampleTime) break;
                if (events >= (ulong)params.maxEvents) {
                    errorFlags[trajectory] = 1U;
                    eventCounts[trajectory] = events;
                    return;
                }
                particleStates[index] = nextDestinations[index];
                ++events;
                scheduleForState(index, particleStates[index], earliest, params,
                                 transitionOffsets, transitionDestinations, transitionRates,
                                 nextTimes, nextDestinations, rngStates, rngIncrements);
                if (nParticles > 1u) {
                    unarySiftDown(0u, nParticles, particleBase, eventHeap, nextTimes);
                }
            }
        }
        for (uint observable = 0; observable < params.numObservables; ++observable) {
            uint count = 0U;
            const int targetState = observableStates[observable];
            for (uint particle = 0; particle < nParticles; ++particle) {
                const int state = particleStates[particleBase + particle];
                if (targetState < 0 || state == targetState) ++count;
            }
            outputs[((ulong)trajectory * (ulong)params.numOutputs + (ulong)output) *
                        (ulong)params.numObservables + (ulong)observable] =
                (float)count;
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
    std::mutex mu;
    ObjCOwned<id<MTLDevice>> device;
    ObjCOwned<id<MTLCommandQueue>> queue;
    ObjCOwned<id<MTLComputePipelineState>> unaryPipeline;
    ObjCOwned<id<MTLComputePipelineState>> graphPipeline;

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

    id<MTLComputePipelineState> compilePipelineLocked(const char* shaderSource,
                                                      NSString* fnName,
                                                      const char* label) {
        NSError* error = nil;
        NSString* source = [NSString stringWithUTF8String:shaderSource];
        ObjCOwned<MTLCompileOptions*> compileOpts = makeSafeCompileOptions();
        ObjCOwned<id<MTLLibrary>> library(
            [device.get() newLibraryWithSource:source options:compileOpts.get() error:&error]);
        if (!library) {
            const std::string detail = error ? [[error localizedDescription] UTF8String] : "unknown shader compiler error";
            throw std::runtime_error(std::string(label) + ": shader compile failed: " + detail);
        }
        ObjCOwned<id<MTLFunction>> function([library.get() newFunctionWithName:fnName]);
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
            unaryPipeline.reset(compilePipelineLocked(
                kNfnextUnaryStateShader, @"nfnext_unary_state_batch", "NFnext Metal backend"));
        }
        outDev = device.get();
        outQueue = queue.get();
        outPipe = unaryPipeline.get();
    }

    void getGraph(id<MTLDevice>& outDev, id<MTLCommandQueue>& outQueue,
                  id<MTLComputePipelineState>& outPipe, const char* graphShader) {
        std::lock_guard<std::mutex> lock(mu);
        ensureDeviceLocked();
        if (!graphPipeline) {
            graphPipeline.reset(compilePipelineLocked(
                graphShader, @"nfnext_graph_batch", "NFnext Metal graph backend"));
        }
        outDev = device.get();
        outQueue = queue.get();
        outPipe = graphPipeline.get();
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
    const std::size_t particleSlots = checkedBytes(request.batchSize, plan.initialStates.size());
    if (particleSlots > std::numeric_limits<std::uint32_t>::max())
        throw std::runtime_error("NFnext Metal backend: particle workspace exceeds kernel index capacity");
    const std::size_t outputValues = checkedBytes(
        checkedBytes(request.batchSize, request.sampleTimes.size()),
        plan.observableNames.size());
    const std::size_t stateBytes = checkedBytes(particleSlots, sizeof(std::int32_t));
    const std::size_t timeBytes = checkedBytes(request.sampleTimes.size(), sizeof(float));
    const std::size_t outputBytes = checkedBytes(outputValues, sizeof(float));
    const std::size_t eventBytes = checkedBytes(request.batchSize, sizeof(std::uint64_t));
    const std::size_t flagBytes = checkedBytes(request.batchSize, sizeof(std::uint32_t));

    std::vector<float> sampleTimes;
    sampleTimes.reserve(request.sampleTimes.size());
    for (const double time : request.sampleTimes) sampleTimes.push_back(static_cast<float>(time));

    SimParams params{};
    params.numStates = static_cast<std::uint32_t>(plan.transitionOffsets.size() - 1);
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

        auto paramsBuffer = makeBuffer(device, &params, sizeof(params));
        auto offsetsBuffer = makeBuffer(device, plan.transitionOffsets.data(),
                                        checkedBytes(plan.transitionOffsets.size(), sizeof(std::uint32_t)));
        auto destinationsBuffer = makeBuffer(device, plan.transitionDestinations.data(),
                                             checkedBytes(plan.transitionDestinations.size(), sizeof(std::int32_t)));
        auto ratesBuffer = makeBuffer(device, plan.transitionRates.data(),
                                      checkedBytes(plan.transitionRates.size(), sizeof(float)));
        auto initialBuffer = makeBuffer(device, plan.initialStates.data(), stateBytes / request.batchSize);
        auto observableStatesBuffer = makeBuffer(device, plan.observableStates.data(),
                                                 checkedBytes(plan.observableStates.size(), sizeof(std::int32_t)));
        auto timesBuffer = makeBuffer(device, sampleTimes.data(), timeBytes);
        auto statesBuffer = makePrivateBuffer(device, stateBytes);
        auto outputBuffer = makeBuffer(device, nullptr, outputBytes);
        auto eventsBuffer = makeBuffer(device, nullptr, eventBytes);
        auto flagsBuffer = makeBuffer(device, nullptr, flagBytes);
        auto nextTimesBuffer = makePrivateBuffer(device, checkedBytes(particleSlots, sizeof(float)));
        auto nextDestinationsBuffer = makePrivateBuffer(device, checkedBytes(particleSlots, sizeof(std::int32_t)));
        auto rngStatesBuffer = makePrivateBuffer(device, checkedBytes(particleSlots, sizeof(std::uint64_t)));
        auto rngIncrementsBuffer = makePrivateBuffer(device, checkedBytes(particleSlots, sizeof(std::uint64_t)));
        auto heapBuffer = makePrivateBuffer(device, checkedBytes(particleSlots, sizeof(std::uint32_t)));
        if (!paramsBuffer || !offsetsBuffer || !destinationsBuffer || !ratesBuffer ||
            !initialBuffer || !observableStatesBuffer || !timesBuffer || !statesBuffer ||
            !outputBuffer || !eventsBuffer || !flagsBuffer || !nextTimesBuffer ||
            !nextDestinationsBuffer || !rngStatesBuffer || !rngIncrementsBuffer || !heapBuffer) {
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
        [encoder setBuffer:initialBuffer.get() offset:0 atIndex:4];
        [encoder setBuffer:observableStatesBuffer.get() offset:0 atIndex:5];
        [encoder setBuffer:timesBuffer.get() offset:0 atIndex:6];
        [encoder setBuffer:statesBuffer.get() offset:0 atIndex:7];
        [encoder setBuffer:outputBuffer.get() offset:0 atIndex:8];
        [encoder setBuffer:eventsBuffer.get() offset:0 atIndex:9];
        [encoder setBuffer:flagsBuffer.get() offset:0 atIndex:10];
        [encoder setBuffer:nextTimesBuffer.get() offset:0 atIndex:11];
        [encoder setBuffer:nextDestinationsBuffer.get() offset:0 atIndex:12];
        [encoder setBuffer:rngStatesBuffer.get() offset:0 atIndex:13];
        [encoder setBuffer:rngIncrementsBuffer.get() offset:0 atIndex:14];
        [encoder setBuffer:heapBuffer.get() offset:0 atIndex:15];
        const MTLSize grid = MTLSizeMake(batchSize, 1, 1);
        const NSUInteger simdWidth = std::max<NSUInteger>(1, pipeline.threadExecutionWidth);
        const NSUInteger groupWidth = std::min<NSUInteger>(simdWidth, std::max<NSUInteger>(1, batchSize));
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
            checkedBytes(plan.initialStates.size(), sizeof(std::int32_t)) +
            checkedBytes(plan.observableStates.size(), sizeof(std::int32_t)) +
            timeBytes + stateBytes + outputBytes + eventBytes + flagBytes +
            checkedBytes(particleSlots, sizeof(float)) +
            checkedBytes(particleSlots, sizeof(std::int32_t)) +
            2 * checkedBytes(particleSlots, sizeof(std::uint64_t)) +
            checkedBytes(particleSlots, sizeof(std::uint32_t));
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

struct GpuMatchListDef {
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

inline uint siteDirtyBit(uint site) {
    return (site < 30u) ? (1u << site) : 0xFFFFFFFFu;
}

bool nodeMatchesConstraints(
    uint pBase,
    uint maxSites,
    int mol,
    uint cOff,
    uint cCnt,
    constant GpuSiteConstraint* constraints,
    device const int* siteState,
    device const int* siteBondMol)
{
    const uint sBase = (pBase + (uint)mol) * maxSites;
    for (uint i = 0; i < cCnt; ++i) {
        const GpuSiteConstraint c = constraints[cOff + i];
        const uint idx = sBase + (uint)c.site;
        if (c.kind == 0u) {
            if (siteState[idx] != c.state) return false;
        } else if (c.kind == 1u) {
            if (siteBondMol[idx] >= 0) return false;
        } else if (c.kind == 2u) {
            if (siteBondMol[idx] < 0) return false;
        }
    }
    return true;
}

bool particleMatchesList(
    uint pBase,
    uint maxSites,
    int mol,
    GpuMatchListDef ml,
    constant GpuSiteConstraint* constraints,
    device const char* alive,
    device const int* molType,
    device const int* siteState,
    device const int* siteBondMol,
    device const int* siteBondSite)
{
    if (!nodeMatchesConstraints(pBase, maxSites, mol,
                                ml.node0ConstraintOffset, ml.node0ConstraintCount,
                                constraints, siteState, siteBondMol)) {
        return false;
    }
    if (ml.partnerType < 0) return true;
    const uint sIdx = (pBase + (uint)mol) * maxSites + (uint)ml.bondSite0;
    const int partner = siteBondMol[sIdx];
    if (partner < 0 || partner == mol) return false;
    if (siteBondSite[sIdx] != (int)ml.bondSite1) return false;
    if (alive[pBase + (uint)partner] == 0) return false;
    if (molType[pBase + (uint)partner] != ml.partnerType) return false;
    return nodeMatchesConstraints(pBase, maxSites, partner,
                                  ml.node1ConstraintOffset, ml.node1ConstraintCount,
                                  constraints, siteState, siteBondMol);
}

void updateMatchListForMol(
    uint traj,
    constant GraphSimParams& params,
    uint mlIdx,
    GpuMatchListDef ml,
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
        }
    }
}

void refreshMolecule(
    uint traj,
    uint pBase,
    int mol,
    int slotType,
    uint dirtyMask,
    constant GraphSimParams& params,
    constant uint* typeOffsets,
    constant uint* typeMlOffsets,
    constant uint* typeMlIndices,
    constant uint* mlAnchorSiteMask,
    constant GpuSiteConstraint* constraints,
    constant GpuMatchListDef* matchLists,
    device const char* alive,
    device const int* molType,
    device const int* siteState,
    device const int* siteBondMol,
    device const int* siteBondSite,
    device int* mlItems,
    device int* mlPos,
    device uint* mlCounts)
{
    const uint mlBegin = typeMlOffsets[(uint)slotType];
    const uint mlEnd = typeMlOffsets[(uint)slotType + 1u];
    if (mlBegin >= mlEnd) return;
    const uint typeOffset = typeOffsets[(uint)slotType];
    if (alive[pBase + (uint)mol] == 0) {
        for (uint k = mlBegin; k < mlEnd; ++k) {
            const uint mlIdx = typeMlIndices[k];
            updateMatchListForMol(
                traj, params, mlIdx, matchLists[mlIdx], typeOffset, mol, false,
                mlItems, mlPos, mlCounts);
        }
        return;
    }
    for (uint k = mlBegin; k < mlEnd; ++k) {
        const uint mlIdx = typeMlIndices[k];
        if ((mlAnchorSiteMask[mlIdx] & dirtyMask) == 0u) continue;
        const GpuMatchListDef ml = matchLists[mlIdx];
        const bool ok = particleMatchesList(
            pBase, params.maxSites, mol, ml, constraints,
            alive, molType, siteState, siteBondMol, siteBondSite);
        updateMatchListForMol(
            traj, params, mlIdx, ml, typeOffset, mol, ok,
            mlItems, mlPos, mlCounts);
    }
}

int findSlotType(int mol, uint numTypes, constant uint* typeOffsets, constant uint* typeCaps) {
    const uint m = (uint)mol;
    for (uint t = 0; t < numTypes; ++t) {
        if (m >= typeOffsets[t] && m < typeOffsets[t] + typeCaps[t]) return (int)t;
    }
    return -1;
}

bool matchObsTermFromRoot(
    uint pBase,
    uint maxSites,
    int rootMol,
    GpuObsTermDef term,
    constant GpuObsPatternNode* obsNodes,
    constant GpuObsPatternBond* obsBonds,
    constant GpuSiteConstraint* constraints,
    constant uint* typeSiteCounts,
    device const char* alive,
    device const int* molType,
    device const int* siteState,
    device const int* siteBondMol,
    device const int* siteBondSite,
    bool requireWholeComplex)
{
    const GpuObsPatternNode n0 = obsNodes[term.nodeOffset];
    if (alive[pBase + (uint)rootMol] == 0) return false;
    if (molType[pBase + (uint)rootMol] != n0.molType) return false;
    if (!nodeMatchesConstraints(pBase, maxSites, rootMol,
                                n0.constraintOffset, n0.constraintCount,
                                constraints, siteState, siteBondMol)) {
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
                const uint idx = (pBase + (uint)a) * maxSites + (uint)b.firstSite;
                const int partner = siteBondMol[idx];
                if (partner < 0 || siteBondSite[idx] != (int)b.secondSite) return false;
                assigned[b.secondNode] = partner;
                progressed = true;
            } else if (c >= 0 && a < 0) {
                const uint idx = (pBase + (uint)c) * maxSites + (uint)b.secondSite;
                const int partner = siteBondMol[idx];
                if (partner < 0 || siteBondSite[idx] != (int)b.firstSite) return false;
                assigned[b.firstNode] = partner;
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
        if (molType[pBase + (uint)m] != nd.molType) return false;
        if (!nodeMatchesConstraints(pBase, maxSites, m,
                                    nd.constraintOffset, nd.constraintCount,
                                    constraints, siteState, siteBondMol)) {
            return false;
        }
    }
    // Validate all pattern bonds.
    for (uint bi = 0; bi < term.bondCount; ++bi) {
        const GpuObsPatternBond b = obsBonds[term.bondOffset + bi];
        const int a = assigned[b.firstNode];
        const int c = assigned[b.secondNode];
        const uint idx = (pBase + (uint)a) * maxSites + (uint)b.firstSite;
        if (siteBondMol[idx] != c || siteBondSite[idx] != (int)b.secondSite) return false;
    }
    if (requireWholeComplex) {
        // Every bond on every assigned molecule must stay within the assigned set,
        // and rootMol must be the smallest molecule of type n0.molType in assigned
        // so symmetric complexes are counted once.
        for (uint ni = 1; ni < term.nodeCount; ++ni) {
            if (obsNodes[term.nodeOffset + ni].molType == n0.molType &&
                assigned[ni] < rootMol) {
                return false;
            }
        }
        for (uint ni = 0; ni < term.nodeCount; ++ni) {
            const int m = assigned[ni];
            const uint sc = typeSiteCounts[(uint)molType[pBase + (uint)m]];
            for (uint s = 0; s < sc; ++s) {
                const int p = siteBondMol[(pBase + (uint)m) * maxSites + s];
                if (p < 0) continue;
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
    constant uint* typeSiteCounts,
    device const char* alive,
    device const int* molType,
    device const int* siteBondMol,
    device int* bfsQ,
    device uint* bfsMark,
    thread uint& bfsEpoch,
    thread bool& overflow)
{
    if (mA == mB) return true;
    if (mA < 0 || mB < 0) return false;
    const uint scA = typeSiteCounts[(uint)molType[pBase + (uint)mA]];
    uint degA = 0u;
    for (uint s = 0u; s < scA; ++s) {
        if ((mA == ignoreMolA && (int)s == ignoreSiteA) ||
            (mA == ignoreMolB && (int)s == ignoreSiteB)) {
            continue;
        }
        const int p = siteBondMol[(pBase + (uint)mA) * maxSites + s];
        if (p == mB) return true;
        if (p >= 0 && alive[pBase + (uint)p] != 0) ++degA;
    }
    if (degA == 0u) return false;
    const uint scB = typeSiteCounts[(uint)molType[pBase + (uint)mB]];
    uint degB = 0u;
    for (uint s = 0u; s < scB; ++s) {
        if ((mB == ignoreMolA && (int)s == ignoreSiteA) ||
            (mB == ignoreMolB && (int)s == ignoreSiteB)) {
            continue;
        }
        const int p = siteBondMol[(pBase + (uint)mB) * maxSites + s];
        if (p == mA) return true;
        if (p >= 0 && alive[pBase + (uint)p] != 0) ++degB;
    }
    if (degB == 0u) return false;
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
        const uint sc = typeSiteCounts[(uint)molType[pBase + (uint)cur]];
        for (uint s = 0u; s < sc; ++s) {
            if ((cur == ignoreMolA && (int)s == ignoreSiteA) ||
                (cur == ignoreMolB && (int)s == ignoreSiteB)) {
                continue;
            }
            const int p = siteBondMol[(pBase + (uint)cur) * maxSites + s];
            if (p < 0 || alive[pBase + (uint)p] == 0) continue;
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
    uint obsIdx,
    constant GraphSimParams& params,
    constant uint* typeOffsets,
    constant uint* typeCaps,
    device const uint* typeHighWater,
    constant uint* typeSiteCounts,
    constant uint* obsDirectMl,
    constant uint* obsDirectWeight,
    device const uint* mlCounts,
    constant GpuSiteConstraint* constraints,
    constant GpuObsPatternNode* obsNodes,
    constant GpuObsPatternBond* obsBonds,
    constant GpuObsTermDef* obsTerms,
    constant GpuObsDef* observables,
    device const char* alive,
    device const int* molType,
    device const int* siteState,
    device const int* siteBondMol,
    device const int* siteBondSite,
    device int* bfsQ,
    device uint* bfsMark,
    thread uint& bfsEpoch,
    thread bool& bfsOverflow)
{
    const uint directMl = obsDirectMl[obsIdx];
    if (directMl != 0xFFFFFFFFu) {
        return (float)(mlCounts[directMl * params.batchSize + trajectory] * obsDirectWeight[obsIdx]);
    }
    const GpuObsDef obs = observables[obsIdx];
    uint total = 0u;
    if (obs.isSpecies == 0u) {
        for (uint ti = 0; ti < obs.termCount; ++ti) {
            const GpuObsTermDef term = obsTerms[obs.termOffset + ti];
            const uint t0 = (uint)obsNodes[term.nodeOffset].molType;
            const uint start = typeOffsets[t0];
            const uint end = start + typeHighWater[t0 * params.batchSize + trajectory];
            uint matches = 0u;
            for (uint m = start; m < end; ++m) {
                if (matchObsTermFromRoot(pBase, params.maxSites, (int)m, term,
                                         obsNodes, obsBonds, constraints, typeSiteCounts,
                                         alive, molType, siteState, siteBondMol, siteBondSite,
                                         false)) {
                    ++matches;
                }
            }
            total += matches * term.weight;
        }
    } else if (obs.termCount > 0u) {
        // Species observable: visit each live connected complex exactly once (O(N))
        // using a single shared bfsEpoch across all molecules, counting each original
        // BNGL term group that has at least one substructure match in the complex.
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
                while (head < tail) {
                    const int cur = bfsQ[head++];
                    const uint sc = typeSiteCounts[(uint)molType[pBase + (uint)cur]];
                    for (uint s = 0u; s < sc; ++s) {
                        const int p = siteBondMol[(pBase + (uint)cur) * params.maxSites + s];
                        if (p < 0 || alive[pBase + (uint)p] == 0) continue;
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
                uint ti = 0u;
                while (ti < obs.termCount) {
                    const uint groupId = obsTerms[obs.termOffset + ti].pad;
                    bool groupMatched = false;
                    while (ti < obs.termCount && obsTerms[obs.termOffset + ti].pad == groupId) {
                        if (!groupMatched) {
                            const GpuObsTermDef term = obsTerms[obs.termOffset + ti];
                            for (uint ci = 0u; ci < tail; ++ci) {
                                if (matchObsTermFromRoot(pBase, params.maxSites, bfsQ[ci], term,
                                                         obsNodes, obsBonds, constraints, typeSiteCounts,
                                                         alive, molType, siteState, siteBondMol, siteBondSite,
                                                         false)) {
                                    groupMatched = true;
                                    break;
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
    constant int* initMolType [[buffer(5)]],
    constant int* initSiteState [[buffer(6)]],
    constant int* initSiteBondMol [[buffer(7)]],
    constant int* initSiteBondSite [[buffer(8)]],
    constant GpuSiteConstraint* constraints [[buffer(9)]],
    constant GpuMatchListDef* matchLists [[buffer(10)]],
    constant GpuRuleAction* actions [[buffer(11)]],
    constant GpuGraphRule* rules [[buffer(12)]],
    constant GpuVmInstr* vmCode [[buffer(13)]],
    constant GpuObsPatternNode* obsNodes [[buffer(14)]],
    constant GpuObsPatternBond* obsBonds [[buffer(15)]],
    constant GpuObsTermDef* obsTerms [[buffer(16)]],
    constant GpuObsDef* observables [[buffer(17)]],
    constant float* sampleTimes [[buffer(18)]],
    device char* alive [[buffer(19)]],
    device int* molType [[buffer(20)]],
    device int* siteState [[buffer(21)]],
    device int* siteBondMol [[buffer(22)]],
    device int* siteBondSite [[buffer(23)]],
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

    const uint batchSize = params.batchSize;
    const uint pBase = trajectory * params.totalCapacity;
    const uint sBase = pBase * params.maxSites;
    device int* bfsQ = scratchQueue + pBase * 2u;
    device int* touchedBuf = bfsQ + params.totalCapacity;
    device uint* bfsMark = scratchMark + pBase * 2u;
    device uint* touchedMark = bfsMark + params.totalCapacity;
    device uint* typeHighWater = scratchMark + batchSize * params.totalCapacity * 2u;
    device uint* typeLiveCount = typeHighWater + params.numTypes * batchSize;
    device uint* rulePropsBits = typeLiveCount + params.numTypes * batchSize;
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
        uint hw = 0u;
        while (hw < cap && initAlive[start + hw] != 0) {
            ++hw;
        }
        typeHighWater[t * batchSize + trajectory] = hw;
        typeLiveCount[t * batchSize + trajectory] = hw;
        for (uint k = 0u; k < hw; ++k) {
            const uint m = start + k;
            alive[pBase + m] = initAlive[m];
            molType[pBase + m] = initMolType[m];
            bfsMark[m] = 0u;
            touchedMark[m] = 0u;
            for (uint s = 0u; s < params.maxSites; ++s) {
                const uint idx = m * params.maxSites + s;
                siteState[sBase + idx] = initSiteState[idx];
                siteBondMol[sBase + idx] = initSiteBondMol[idx];
                siteBondSite[sBase + idx] = initSiteBondSite[idx];
            }
        }
        const uint mlBegin = typeMlOffsets[t];
        const uint mlEnd = typeMlOffsets[t + 1u];
        for (uint ki = mlBegin; ki < mlEnd; ++ki) {
            const GpuMatchListDef ml = matchLists[typeMlIndices[ki]];
            const uint mlBase = mlBaseAll + ml.listOffset;
            for (uint k = 0u; k < hw; ++k) {
                mlPos[mlBase + k] = -1;
            }
        }
    }
    for (uint t = 0u; t < params.numTypes; ++t) {
        const uint start = typeOffsets[t];
        const uint hw = typeHighWater[t * batchSize + trajectory];
        for (uint m = start; m < start + hw; ++m) {
            if (alive[pBase + m] == 0) continue;
            refreshMolecule(trajectory, pBase, (int)m, (int)t, 0xFFFFFFFFu,
                            params, typeOffsets,
                            typeMlOffsets, typeMlIndices, mlAnchorSiteMask,
                            constraints, matchLists, alive, molType, siteState,
                            siteBondMol, siteBondSite, mlItems, mlPos, mlCounts);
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
            float localProps[64];
            const bool useLocalProps = (!hasDynamicRules && params.numRules <= 64u);
            if (!hasDynamicRules) {
                for (uint r = 0; r < params.numRules; ++r) {
                    const float rp = computeStaticRuleProp(trajectory, batchSize, rules[r], mlCounts);
                    if (useLocalProps) localProps[r] = rp;
                    total += rp;
                }
            } else {
                ulong mask = params.dynamicObsMask;
                while (mask != 0ULL) {
                    const uint oi = (uint)ctz(mask);
                    mask &= (mask - 1ULL);
                    if (oi >= params.numObservables) break;
                    bool bfsOverflow = false;
                    const float obsVal = evalObservable(
                        trajectory, pBase, oi, params, typeOffsets, typeCaps, typeHighWater,
                        typeSiteCounts, obsDirectMl, obsDirectWeight, mlCounts,
                        constraints, obsNodes, obsBonds, obsTerms,
                        observables, alive, molType, siteState, siteBondMol,
                        siteBondSite, bfsQ, bfsMark, bfsEpoch, bfsOverflow);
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
                        bool ok = true;
                        rate = evalVm(rule.vmOffset, rule.vmLen, vmCode,
                                      obsValuesBits, batchSize, trajectory, ok);
                        if (!ok) {
                            errorFlags[trajectory] = 3u;
                            eventCounts[trajectory] = events;
                            return;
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
                    : (useLocalProps ? localProps[r]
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
            const GpuMatchListDef ml0 = matchLists[rule.matchList0];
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
                const GpuMatchListDef ml1 = matchLists[rule.matchList1];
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
                nodes[1] = siteBondMol[(pBase + (uint)m0) * params.maxSites + (uint)ml0.bondSite0];
            }

            // Enforce reactant DifferentComplex ('+') molecularity via exact Gillespie thinning.
            if ((rule.pad0 & 0x01u) != 0u && rule.isTwoComponent != 0u) {
                bool bfsOverflow = false;
                const bool same = areInSameComplex(
                    pBase, params.maxSites, params.totalCapacity, nodes[0], nodes[1],
                    -1, -1, -1, -1,
                    typeSiteCounts, alive, molType, siteBondMol,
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
                    typeSiteCounts, alive, molType, siteBondMol,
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
                        const uint sc = typeSiteCounts[(uint)molType[pBase + (uint)cur]];
                        for (uint s = 0u; s < sc; ++s) {
                            const int p = siteBondMol[(pBase + (uint)cur) * params.maxSites + s];
                            if (p < 0 || alive[pBase + (uint)p] == 0) continue;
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
                            if (matchObsTermFromRoot(pBase, params.maxSites, bfsQ[ci], term,
                                                     obsNodes, obsBonds, constraints, typeSiteCounts,
                                                     alive, molType, siteState, siteBondMol, siteBondSite,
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
                        const uint sc = typeSiteCounts[(uint)molType[pBase + (uint)cur]];
                        for (uint s = 0u; s < sc; ++s) {
                            const int p = siteBondMol[(pBase + (uint)cur) * params.maxSites + s];
                            if (p < 0 || alive[pBase + (uint)p] == 0) continue;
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
                            const GpuMatchListDef mlP = matchLists[rules[rp].matchList0];
                            for (uint ci = 0u; ci < compTail; ++ci) {
                                const int p = bfsQ[ci];
                                if (rp == selectedRule && p >= m0) continue;
                                if (molType[pBase + (uint)p] != mlP.anchorType) continue;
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
                        const GpuMatchListDef mlP = matchLists[mlIdx];
                        for (uint ci = 0u; ci < compTail; ++ci) {
                            const int p = bfsQ[ci];
                            if (p >= selfMol) continue;
                            if (molType[pBase + (uint)p] != mlP.anchorType) continue;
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
            // Record pre-reaction direct bond partners (excluding nodes[0]/nodes[1]) only
            // when the model has at least one 2-node partner-inspecting match list.
            if ((params.pad0 & 1u) != 0u) {
                for (uint ni = 0; ni < 2u; ++ni) {
                    const int rn = nodes[ni];
                    if (rn < 0) continue;
                    const uint sc = typeSiteCounts[(uint)molType[pBase + (uint)rn]];
                    const uint mBase = (pBase + (uint)rn) * params.maxSites;
                    for (uint s = 0; s < sc; ++s) {
                        const int nb = siteBondMol[mBase + s];
                        if (nb < 0 || nb == nodes[0] || nb == nodes[1]) continue;
                        if (typeHasPartnerMl[(uint)molType[pBase + (uint)nb]] != 0u) {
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
                    // Create molecule of type act.value in its contiguous type slice.
                    const uint t = (uint)act.value;
                    const uint start = typeOffsets[t];
                    const uint cap = typeCaps[t];
                    const uint hwIdx = t * batchSize + trajectory;
                    const uint hw = typeHighWater[hwIdx];
                    const uint liveCnt = typeLiveCount[hwIdx];
                    int slot = -1;
                    if (liveCnt < hw) {
                        for (uint cand = start; cand < start + hw; ++cand) {
                            if (alive[pBase + cand] == 0) { slot = (int)cand; break; }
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
                            const GpuMatchListDef ml = matchLists[typeMlIndices[ki]];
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
                    molType[pBase + (uint)slot] = (int)t;
                    for (uint s = 0; s < params.maxSites; ++s) {
                        const uint sIdx = (pBase + (uint)slot) * params.maxSites + s;
                        siteState[sIdx] = 0;
                        siteBondMol[sIdx] = -1;
                        siteBondSite[sIdx] = -1;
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
                    siteState[(pBase + (uint)m) * params.maxSites + (uint)act.site] = act.value;
                    const uint sb = siteDirtyBit((uint)act.site);
                    if (act.targetNode == 0u) n0Mask |= sb;
                    else if (act.targetNode == 1u) n1Mask |= sb;
                } else if (act.kind == 1u) {
                    const int mA = nodes[act.targetNode];
                    const int mB = nodes[act.partnerNode];
                    const uint iA = (pBase + (uint)mA) * params.maxSites + (uint)act.site;
                    const uint iB = (pBase + (uint)mB) * params.maxSites + (uint)act.partnerSite;
                    siteBondMol[iA] = mB;
                    siteBondSite[iA] = (int)act.partnerSite;
                    siteBondMol[iB] = mA;
                    siteBondSite[iB] = (int)act.site;
                    const uint sbA = siteDirtyBit((uint)act.site);
                    const uint sbB = siteDirtyBit((uint)act.partnerSite);
                    if (act.targetNode == 0u) n0Mask |= sbA;
                    else if (act.targetNode == 1u) n1Mask |= sbA;
                    if (act.partnerNode == 0u) n0Mask |= sbB;
                    else if (act.partnerNode == 1u) n1Mask |= sbB;
                } else if (act.kind == 2u) {
                    const int mA = nodes[act.targetNode];
                    const int mB = nodes[act.partnerNode];
                    const uint iA = (pBase + (uint)mA) * params.maxSites + (uint)act.site;
                    const uint iB = (pBase + (uint)mB) * params.maxSites + (uint)act.partnerSite;
                    siteBondMol[iA] = -1;
                    siteBondSite[iA] = -1;
                    siteBondMol[iB] = -1;
                    siteBondSite[iB] = -1;
                    const uint sbA = siteDirtyBit((uint)act.site);
                    const uint sbB = siteDirtyBit((uint)act.partnerSite);
                    if (act.targetNode == 0u) n0Mask |= sbA;
                    else if (act.targetNode == 1u) n1Mask |= sbA;
                    if (act.partnerNode == 0u) n0Mask |= sbB;
                    else if (act.partnerNode == 1u) n1Mask |= sbB;
                } else if (act.kind == 4u) {
                    hasLifecycleAction = true;
                    n0Mask = 0xFFFFFFFFu;
                    n1Mask = 0xFFFFFFFFu;
                    const int m = nodes[act.targetNode];
                    const uint sc = typeSiteCounts[(uint)molType[pBase + (uint)m]];
                    for (uint s = 0; s < sc; ++s) {
                        const uint iM = (pBase + (uint)m) * params.maxSites + s;
                        const int p = siteBondMol[iM];
                        const int ps = siteBondSite[iM];
                        if (p >= 0 && ps >= 0) {
                            const uint iP = (pBase + (uint)p) * params.maxSites + (uint)ps;
                            siteBondMol[iP] = -1;
                            siteBondSite[iP] = -1;
                            addExtraTouched(touchedBuf, touchedMark, touchedEpoch, touchedEpochReady,
                                            params.totalCapacity, extraTouchedCount,
                                            nodes[0], nodes[1], p, touchedOverflow);
                            // Also refresh 2-hop bond partners of freed partner p.
                            const uint pSc = typeSiteCounts[(uint)molType[pBase + (uint)p]];
                            for (uint ps2 = 0u; ps2 < pSc; ++ps2) {
                                const int p2 = siteBondMol[(pBase + (uint)p) * params.maxSites + ps2];
                                if (p2 >= 0 && p2 != m) {
                                    addExtraTouched(touchedBuf, touchedMark, touchedEpoch, touchedEpochReady,
                                                    params.totalCapacity, extraTouchedCount,
                                                    nodes[0], nodes[1], p2, touchedOverflow);
                                }
                            }
                        }
                        siteBondMol[iM] = -1;
                        siteBondSite[iM] = -1;
                    }
                    if (alive[pBase + (uint)m] != 0) {
                        alive[pBase + (uint)m] = 0;
                        const uint mt = (uint)molType[pBase + (uint)m];
                        typeLiveCount[mt * batchSize + trajectory] -= 1u;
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
                        typeLiveCount[(uint)molType[pBase + (uint)root] * batchSize + trajectory] -= 1u;
                        addExtraTouched(touchedBuf, touchedMark, touchedEpoch, touchedEpochReady,
                                        params.totalCapacity, extraTouchedCount,
                                        nodes[0], nodes[1], root, touchedOverflow);
                        while (dqh < dqt) {
                            const int cur = bfsQ[dqh++];
                            const uint sc = typeSiteCounts[(uint)molType[pBase + (uint)cur]];
                            for (uint s = 0; s < sc; ++s) {
                                const uint iM = (pBase + (uint)cur) * params.maxSites + s;
                                const int p = siteBondMol[iM];
                                const int ps = siteBondSite[iM];
                                siteBondMol[iM] = -1;
                                siteBondSite[iM] = -1;
                                if (p >= 0 && ps >= 0) {
                                    const uint iP = (pBase + (uint)p) * params.maxSites + (uint)ps;
                                    siteBondMol[iP] = -1;
                                    siteBondSite[iP] = -1;
                                    if (alive[pBase + (uint)p] != 0) {
                                        if (dqt >= params.totalCapacity) {
                                            errorFlags[trajectory] = 4u;
                                            eventCounts[trajectory] = events;
                                            return;
                                        }
                                        alive[pBase + (uint)p] = 0;
                                        typeLiveCount[(uint)molType[pBase + (uint)p] * batchSize + trajectory] -= 1u;
                                        bfsQ[dqt++] = p;
                                        addExtraTouched(touchedBuf, touchedMark, touchedEpoch, touchedEpochReady,
                                                        params.totalCapacity, extraTouchedCount,
                                                        nodes[0], nodes[1], p, touchedOverflow);
                                    }
                                }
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
            // Bit 30 marks all 2-node (partner-inspecting) match lists: if nodes[1] mutated,
            // refresh 2-node match lists on nodes[0] (and vice versa), while still skipping
            // unrelated 1-node match lists on the unmutated sites.
            if (n1Mask != 0u) n0Mask |= 0x40000000u;
            if (n0Mask != 0u) n1Mask |= 0x40000000u;
            const uint otherMask = hasLifecycleAction ? 0xFFFFFFFFu : 0x40000000u;
            const uint totalRefresh = 2u + extraTouchedCount;
            for (uint ti = 0; ti < totalRefresh; ++ti) {
                const int m = (ti == 0u) ? nodes[0] : ((ti == 1u) ? nodes[1] : touchedBuf[ti - 2u]);
                if (m < 0) continue;
                const uint dMask = (ti == 0u) ? n0Mask : ((ti == 1u) ? n1Mask : otherMask);
                if (dMask == 0u) continue;
                const int st = molType[pBase + (uint)m];
                if (st >= 0) {
                    refreshMolecule(trajectory, pBase, m, st, dMask, params, typeOffsets,
                                    typeMlOffsets, typeMlIndices, mlAnchorSiteMask,
                                    constraints, matchLists, alive, molType, siteState,
                                    siteBondMol, siteBondSite, mlItems, mlPos, mlCounts);
                }
            }
            ++events;
        }

        for (uint oi = 0; oi < params.numObservables; ++oi) {
            bool bfsOverflow = false;
            const float val = evalObservable(
                trajectory, pBase, oi, params, typeOffsets, typeCaps, typeHighWater,
                typeSiteCounts, obsDirectMl, obsDirectWeight, mlCounts,
                constraints, obsNodes, obsBonds, obsTerms,
                observables, alive, molType, siteState, siteBondMol,
                siteBondSite, bfsQ, bfsMark, bfsEpoch, bfsOverflow);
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
)METAL";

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

    // Precompute dynamic-rule observable dependency bitmask.
    std::uint32_t hasDynamicRules = 0u;
    std::uint64_t dynamicObsMask = 0ULL;
    for (const auto& rule : plan.rules) {
        if (rule.isDynamicRate != 0u) {
            hasDynamicRules = 1u;
            for (std::uint32_t pc = 0; pc < rule.vmLen; ++pc) {
                const auto& ins = plan.vmCode[rule.vmOffset + pc];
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

    std::vector<std::uint32_t> mlAnchorSiteMask(plan.matchLists.size(), 0x80000000u);
    std::vector<std::uint32_t> typeHasPartnerMl(plan.numTypes, 0u);
    std::uint32_t anyTypeHasPartnerMl = 0u;
    for (std::size_t mlIdx = 0; mlIdx < plan.matchLists.size(); ++mlIdx) {
        const auto& ml = plan.matchLists[mlIdx];
        std::uint32_t mask = 0x80000000u; // bit 31: create/destroy life bit
        for (std::uint32_t ci = 0; ci < ml.node0ConstraintCount; ++ci) {
            const auto site = plan.constraints[ml.node0ConstraintOffset + ci].site;
            if (site < 30u) mask |= (1u << site);
            else mask = 0xFFFFFFFFu;
        }
        if (ml.partnerType >= 0) {
            mask |= 0x40000000u; // bit 30: partner-inspecting 2-node match list
            if (ml.anchorType >= 0 && static_cast<std::uint32_t>(ml.anchorType) < plan.numTypes) {
                typeHasPartnerMl[static_cast<std::size_t>(ml.anchorType)] = 1u;
                anyTypeHasPartnerMl = 1u;
            }
            if (ml.bondSite0 < 30u) mask |= (1u << ml.bondSite0);
            else mask = 0xFFFFFFFFu;
        }
        mlAnchorSiteMask[mlIdx] = mask;
    }
    params.pad0 = anyTypeHasPartnerMl;

    @autoreleasepool {
        id<MTLDevice> device = nil;
        id<MTLCommandQueue> queue = nil;
        id<MTLComputePipelineState> pipeline = nil;
        metalRuntimeCache().getGraph(device, queue, pipeline, kNfnextGraphShader);

        const auto flagBytes = checkedBytes(request.batchSize, sizeof(std::uint32_t));
        const auto eventBytes = checkedBytes(request.batchSize, sizeof(std::uint64_t));
        const auto outputBytes = checkedBytes(outputValues, sizeof(float));

        std::vector<std::uint32_t> typeMeta;
        typeMeta.reserve(static_cast<std::size_t>(plan.numTypes) * 5u + 1u +
                         plan.matchLists.size() * 2u + plan.observables.size() * 2u);
        typeMeta.insert(typeMeta.end(), plan.typeOffsets.begin(), plan.typeOffsets.end());
        typeMeta.insert(typeMeta.end(), plan.typeCapacities.begin(), plan.typeCapacities.end());
        typeMeta.insert(typeMeta.end(), plan.typeSiteCounts.begin(), plan.typeSiteCounts.end());
        typeMeta.insert(typeMeta.end(), typeMlOffsets.begin(), typeMlOffsets.end());
        typeMeta.insert(typeMeta.end(), typeMlIndices.begin(), typeMlIndices.end());
        typeMeta.insert(typeMeta.end(), obsDirectMl.begin(), obsDirectMl.end());
        typeMeta.insert(typeMeta.end(), obsDirectWeight.begin(), obsDirectWeight.end());
        typeMeta.insert(typeMeta.end(), mlAnchorSiteMask.begin(), mlAnchorSiteMask.end());
        typeMeta.insert(typeMeta.end(), typeHasPartnerMl.begin(), typeHasPartnerMl.end());

        const std::size_t scratchSlots = checkedBytes(totalParticleSlots, 2u);
        std::size_t markTotalUints = scratchSlots + checkedBytes(request.batchSize, static_cast<std::size_t>(plan.numTypes) * 2u);
        if (hasDynamicRules != 0u) {
            markTotalUints += checkedBytes(request.batchSize, plan.rules.size());
            markTotalUints += checkedBytes(request.batchSize, plan.observables.size());
        }

        ObjCOwned<id<MTLBuffer>> allBuffers[31] = {
            makeBuffer(device, &params, sizeof(params)),
            makeBuffer(device, typeMeta.data(), checkedBytes(typeMeta.size(), sizeof(std::uint32_t))),
            makePrivateBuffer(device, checkedBytes(scratchSlots, sizeof(std::int32_t))),
            makePrivateBuffer(device, checkedBytes(markTotalUints, sizeof(std::uint32_t))),
            makeBuffer(device, plan.initAlive.data(), checkedBytes(plan.initAlive.size(), sizeof(std::int8_t))),
            makeBuffer(device, plan.initMolType.data(), checkedBytes(plan.initMolType.size(), sizeof(std::int32_t))),
            makeBuffer(device, plan.initSiteState.data(), checkedBytes(plan.initSiteState.size(), sizeof(std::int32_t))),
            makeBuffer(device, plan.initSiteBondMol.data(), checkedBytes(plan.initSiteBondMol.size(), sizeof(std::int32_t))),
            makeBuffer(device, plan.initSiteBondSite.data(), checkedBytes(plan.initSiteBondSite.size(), sizeof(std::int32_t))),
            makeBuffer(device, plan.constraints.data(), checkedBytes(plan.constraints.size(), sizeof(GpuSiteConstraint))),
            makeBuffer(device, plan.matchLists.data(), checkedBytes(plan.matchLists.size(), sizeof(GpuMatchListDef))),
            makeBuffer(device, plan.actions.data(), checkedBytes(plan.actions.size(), sizeof(GpuRuleAction))),
            makeBuffer(device, plan.rules.data(), checkedBytes(plan.rules.size(), sizeof(GpuGraphRule))),
            makeBuffer(device, plan.vmCode.data(), checkedBytes(plan.vmCode.size(), sizeof(GpuVmInstr))),
            makeBuffer(device, plan.obsNodes.data(), checkedBytes(plan.obsNodes.size(), sizeof(GpuObsPatternNode))),
            makeBuffer(device, plan.obsBonds.data(), checkedBytes(plan.obsBonds.size(), sizeof(GpuObsPatternBond))),
            makeBuffer(device, plan.obsTerms.data(), checkedBytes(plan.obsTerms.size(), sizeof(GpuObsTermDef))),
            makeBuffer(device, plan.observables.data(), checkedBytes(plan.observables.size(), sizeof(GpuObsDef))),
            makeBuffer(device, sampleTimes.data(), checkedBytes(sampleTimes.size(), sizeof(float))),
            makePrivateBuffer(device, checkedBytes(totalParticleSlots, sizeof(std::int8_t))),
            makePrivateBuffer(device, checkedBytes(totalParticleSlots, sizeof(std::int32_t))),
            makePrivateBuffer(device, checkedBytes(totalSiteSlots, sizeof(std::int32_t))),
            makePrivateBuffer(device, checkedBytes(totalSiteSlots, sizeof(std::int32_t))),
            makePrivateBuffer(device, checkedBytes(totalSiteSlots, sizeof(std::int32_t))),
            makePrivateBuffer(device, checkedBytes(totalMlSlots, sizeof(std::int32_t))),
            makePrivateBuffer(device, checkedBytes(totalMlSlots, sizeof(std::int32_t))),
            makePrivateBuffer(device, checkedBytes(totalMlCounts, sizeof(std::uint32_t))),
            makeBuffer(device, nullptr, outputBytes),
            makeBuffer(device, nullptr, eventBytes),
            makeBuffer(device, nullptr, flagBytes),
            makeBuffer(device, plan.ruleFilters.data(), checkedBytes(plan.ruleFilters.size(), sizeof(GpuRuleFilter))),
        };
        std::size_t totalBytes = 0;
        for (int i = 0; i < 31; ++i) {
            if (!allBuffers[i]) {
                throw std::runtime_error("NFnext Metal graph backend: failed to allocate device buffer " + std::to_string(i));
            }
            totalBytes += [allBuffers[i].get() length];
        }
        std::memset([allBuffers[29].get() contents], 0, flagBytes);
        const auto setupEnd = std::chrono::steady_clock::now();

        const auto dispatchStart = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> command = [queue commandBuffer];
        if (!command) throw std::runtime_error("NFnext Metal graph backend: failed to create command buffer");
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) throw std::runtime_error("NFnext Metal graph backend: failed to create compute encoder");
        [encoder setComputePipelineState:pipeline];
        for (NSUInteger i = 0; i < 31; ++i) {
            [encoder setBuffer:allBuffers[i].get() offset:0 atIndex:i];
        }
        const MTLSize grid = MTLSizeMake(batchSize, 1, 1);
        const NSUInteger simdWidth = std::max<NSUInteger>(1, pipeline.threadExecutionWidth);
        const NSUInteger groupWidth = std::min<NSUInteger>(simdWidth, std::max<NSUInteger>(1, batchSize));
        [encoder dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(groupWidth, 1, 1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        const auto dispatchEnd = std::chrono::steady_clock::now();
        if (command.status != MTLCommandBufferStatusCompleted) {
            const std::string detail = command.error ? [[command.error localizedDescription] UTF8String] : "unknown command error";
            throw std::runtime_error("NFnext Metal graph backend: command failed: " + detail);
        }

        const auto* flags = static_cast<const std::uint32_t*>([allBuffers[29].get() contents]);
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
        if (outputBytes != 0) std::memcpy(output.observables.data(), [allBuffers[27].get() contents], outputBytes);
        output.eventCounts.resize(request.batchSize);
        std::memcpy(output.eventCounts.data(), [allBuffers[28].get() contents], eventBytes);
        output.dispatchWaitTimeMs = std::chrono::duration<double, std::milli>(dispatchEnd - dispatchStart).count();
        output.setupTimeMs = std::chrono::duration<double, std::milli>(setupEnd - wallStart).count();
        output.deviceMemoryBytes = totalBytes;
        output.wallTimeMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wallStart).count();
        return output;
    }
}

} // namespace bng::engine::detail
