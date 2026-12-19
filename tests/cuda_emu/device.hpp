// CUDA's execution model on the CPU, force-included when plgpu's emitted CUDA is compiled as host C++ by
// tests/cuda_emu/runtime.hpp. It lets the same CUDA source that clang compiles to PTX run against the CPU references on
// a machine without an NVIDIA GPU.
//
// - A block's threads are fibers on one OS thread, switched only at barriers: `__syncthreads()` passes control to the
//   next thread in order, so between two barriers threads 0, 1, ..., T-1 each run their whole stretch in turn. A
//   missing barrier is then caught deterministically: a thread reading shared memory before the barrier sees what
//   earlier threads wrote and nothing from later ones. (OS threads with a std::barrier would be far slower
//   per barrier.)
// - A warp is 32 consecutive threads: `__shfl_xor_sync` writes each lane's value to an exchange slot, passes control
//   around the warp, reads its partner's slot, and passes control around again.
// - Blocks are independent, as in CUDA: they're dealt out to a few OS threads (one fiber set each), and `__shared__`
//   is `static thread_local`, so each OS thread's fibers share one block's arrays at a time. Atomics are real atomics.
// - Math has CUDA's names; precision is the host's, not the GPU's.
// What this can't show: NVIDIA's compiler, real warp scheduling and memory ordering, speed.
//
// Fibers: each starts on its own stack through makecontext (POSIX ucontext, deprecated but present on macOS), then
// switches with _setjmp / _longjmp, which skip ucontext's signal-mask system call.
#pragma once
#include <math.h>
#include <setjmp.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
#include <memory>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#define _XOPEN_SOURCE 700  // macOS declares the ucontext routines only under it; after the C++ headers, which it breaks
#include <ucontext.h>
#undef _XOPEN_SOURCE
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static thread_local
#define __launch_bounds__(...)
#define __align__(n) __attribute__((aligned(n)))
#define __CUDA_ARCH__ 800

struct uint3 {
    unsigned int x, y, z;
};
struct alignas(8) uint2 {
    unsigned int x, y;
};
struct alignas(16) uint4 {
    unsigned int x, y, z, w;
};
struct alignas(16) float4 {
    float x, y, z, w;
};
inline uint3 make_uint3(unsigned int x, unsigned int y, unsigned int z) { return {x, y, z}; }
inline uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) { return {x, y, z, w}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

inline thread_local uint3 threadIdx, blockIdx, blockDim, gridDim;  // threadIdx is set at every switch

namespace plgpu_emu {
// getcontext stores the machine context right after the ucontext_t (macOS's XOPEN layout ends in __mcontext_data),
// but the C++ headers above may already have declared ucontext_t without that member: leave room for it.
struct Context {
    ucontext_t c;
#ifdef __APPLE__
    _STRUCT_MCONTEXT room;
#endif
};
struct Fiber {
    Context context;
    jmp_buf resume;
    std::unique_ptr<char[]> stack;
};
struct Launch {
    std::vector<Fiber> fibers;
    unsigned threads = 0, current = 0;
    std::uint32_t* exchange = nullptr;  // three slots per thread: a shuffle uses one, mma.sync all
    void (*run_block)(void*) = nullptr;
    void* state = nullptr;
    const unsigned* grid = nullptr;
    unsigned first = 0, stride = 1;  // this OS thread's blocks: first, first + stride, ... (linear index)
    jmp_buf done;
    Context boot;
};
inline thread_local Launch* launch_state = nullptr;

inline void switch_to(unsigned next) {
    Launch& l = *launch_state;
    if (_setjmp(l.fibers[l.current].resume) == 0) {
        l.current = next;
        threadIdx = {next, 0, 0};
        _longjmp(l.fibers[next].resume, 1);
    }
}

// A fiber's body: every block in turn, with a barrier after each (the next block reuses the __shared__ arrays).
inline void fiber_main() {
    Launch& l = *launch_state;
    const unsigned me = l.current;
    if (_setjmp(l.fibers[me].resume) == 0) swapcontext(&l.fibers[me].context.c, &l.boot.c);  // started: park
    const unsigned blocks = l.grid[0] * l.grid[1] * l.grid[2];
    for (unsigned b = l.first; b < blocks; b += l.stride) {
        blockIdx = {b % l.grid[0], b / l.grid[0] % l.grid[1], b / (l.grid[0] * l.grid[1])};
        l.run_block(l.state);
        const unsigned t = l.current;
        switch_to(t + 1 < l.threads ? t + 1 : 0);  // __syncthreads()
    }
    const unsigned t = l.current;
    if (t + 1 < l.threads) {  // the next thread finishes too
        l.current = t + 1;
        threadIdx = {t + 1, 0, 0};
        _longjmp(l.fibers[t + 1].resume, 1);
    }
    _longjmp(l.done, 1);
}
}  // namespace plgpu_emu

inline void __syncthreads() {
    const unsigned t = plgpu_emu::launch_state->current, n = plgpu_emu::launch_state->threads;
    plgpu_emu::switch_to(t + 1 < n ? t + 1 : 0);
}

template <class T>
T __shfl_xor_sync(unsigned int, T v, int lane_mask, int = 32) {
    static_assert(sizeof(T) == 4);
    plgpu_emu::Launch& l = *plgpu_emu::launch_state;
    const unsigned t = l.current, warp = t / 32, lane = t % 32;
    const unsigned next = lane + 1 < 32 && t + 1 < l.threads ? t + 1 : warp * 32;
    l.exchange[t] = std::bit_cast<std::uint32_t>(v);
    plgpu_emu::switch_to(next);  // every lane has written
    const T r = std::bit_cast<T>(l.exchange[warp * 32 + (lane ^ static_cast<unsigned>(lane_mask))]);
    plgpu_emu::switch_to(next);  // every lane has read before any lane writes again
    return r;
}

// cuda_fp16.h: the host's IEEE binary16, which converts with round to nearest even as __float2half_rn.
struct alignas(2) __half {
    unsigned short x;
};
inline float __half2float(const __half h) { return static_cast<float>(std::bit_cast<_Float16>(h.x)); }
inline __half __float2half_rn(const float f) { return {std::bit_cast<unsigned short>(static_cast<_Float16>(f))}; }

namespace plgpu_emu {
// mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 (PTX ISA, "mma.sync"): c += a b, with a 16x8, b 8x8 and c 16x8
// spread over the warp. Lane l holds k values 2 (l % 4) and + 1 of a's rows l / 4 and l / 4 + 8 and of b's column l
// / 4.
inline void mma(float* c, unsigned a0, unsigned a1, unsigned b) {
    Launch& l = *launch_state;
    const unsigned t = l.current, warp = t / 32, lane = t % 32, next = warp * 32 + (lane + 1) % 32;
    std::uint32_t* slots = l.exchange + std::size_t(warp) * 32 * 3;
    slots[lane * 3] = a0, slots[lane * 3 + 1] = a1, slots[lane * 3 + 2] = b;
    switch_to(next);  // every lane has written
    auto half = [&](unsigned owner, unsigned slot, unsigned k) {
        const auto bits = static_cast<unsigned short>(slots[(owner * 4 + k / 2) * 3 + slot] >> (k % 2 * 16));
        return __half2float({bits});
    };
    for (unsigned e = 0; e < 4; ++e) {
        for (unsigned k = 0; k < 8; ++k) c[e] += half(lane / 4, e / 2, k) * half(lane % 4 * 2 + e % 2, 2, k);
    }
    switch_to(next);  // every lane has read
}
}  // namespace plgpu_emu

inline int atomicAdd(int* p, int v) { return std::atomic_ref<int>(*p).fetch_add(v); }
inline unsigned int atomicAdd(unsigned int* p, unsigned int v) {
    return std::atomic_ref<unsigned int>(*p).fetch_add(v);
}
inline float atomicAdd(float* p, float v) { return std::atomic_ref<float>(*p).fetch_add(v); }

inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }
inline float max(float a, float b) { return fmaxf(a, b); }
inline float min(float a, float b) { return fminf(a, b); }
inline int max(int a, int b) { return a > b ? a : b; }
inline int min(int a, int b) { return a < b ? a : b; }
inline unsigned int max(unsigned int a, unsigned int b) { return a > b ? a : b; }
inline unsigned int min(unsigned int a, unsigned int b) { return a < b ? a : b; }
inline float __int_as_float(int x) { return std::bit_cast<float>(x); }
inline float __uint_as_float(unsigned int x) { return std::bit_cast<float>(x); }
inline int __float_as_int(float x) { return std::bit_cast<int>(x); }
inline unsigned int __float_as_uint(float x) { return std::bit_cast<unsigned int>(x); }

namespace plgpu_emu {
// One OS thread's share of a launch: a fiber per CUDA thread, run over blocks first, first + stride, ...
inline void run_blocks(void (*run_block)(void*), void* state, const unsigned* grid, unsigned threads, unsigned first,
                       unsigned stride) {
    constexpr std::size_t kStack = 256 * 1024;  // per thread: emitted kernels keep tiles in per-thread arrays
    Launch l;
    l.fibers = std::vector<Fiber>(threads);
    std::vector<std::uint32_t> exchange(3 * threads);
    l.threads = threads;
    l.exchange = exchange.data();
    l.grid = grid;
    l.state = state;
    l.run_block = run_block;
    l.first = first;
    l.stride = stride;
    blockDim = {threads, 1, 1};
    gridDim = {grid[0], grid[1], grid[2]};
    launch_state = &l;
    for (unsigned t = 0; t < threads; ++t) {  // start each fiber; it parks at once
        Fiber& f = l.fibers[t];
        f.stack.reset(new char[kStack]);  // not zeroed: pages are touched only as the stack grows
        getcontext(&f.context.c);
        f.context.c.uc_stack.ss_sp = f.stack.get();
        f.context.c.uc_stack.ss_size = kStack;
        f.context.c.uc_link = nullptr;
        makecontext(&f.context.c, fiber_main, 0);
        l.current = t;
        swapcontext(&l.boot.c, &f.context.c);
    }
    if (_setjmp(l.done) == 0) {
        l.current = 0;
        threadIdx = {0, 0, 0};
        _longjmp(l.fibers[0].resume, 1);
    }
    launch_state = nullptr;
}

// cuLaunchKernel's shape: `args[i]` points at parameter i's value. Runs grid[0] x grid[1] x grid[2] blocks of
// `threads` threads.
template <class... P>
void launch(void (*kernel)(P...), void** args, const unsigned* grid, unsigned threads) {
    struct State {
        void (*kernel)(P...);
        void** args;
    } state{kernel, args};
    auto run_block = [](void* p) {
        State& s = *static_cast<State*>(p);
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            s.kernel(*static_cast<std::remove_cvref_t<P>*>(s.args[I])...);
        }(std::index_sequence_for<P...>{});
    };
    const unsigned blocks = grid[0] * grid[1] * grid[2];
    const unsigned workers = std::max(1u, std::min({blocks, std::thread::hardware_concurrency(), 8u}));
    if (workers == 1) {
        run_blocks(run_block, &state, grid, threads, 0, 1);
        return;
    }
    std::vector<std::thread> pool;
    for (unsigned w = 0; w < workers; ++w) {
        pool.emplace_back([&, w] { run_blocks(run_block, &state, grid, threads, w, workers); });
    }
    for (std::thread& t : pool) t.join();
}
}  // namespace plgpu_emu
