"""
Backward kernel of the 1D linear spline in CUDA C, compiled at run time with
NVRTC and launched through the CUDA driver API (``cuda-bindings``). Both ship
with PyTorch's CUDA wheels: nothing is compiled at install time.

Why: the backward adds two contributions per element into A*K coefficient
bins. Triton has no shared-memory atomics, so the Triton kernel adds into R
replicas in global memory. This kernel accumulates each block's
contributions in shared memory and then adds the non-zero bins to global
memory (one histogram per warp when the block covers few activations, which
removes most of the contention). Same maths and outputs as the Triton
backward (``_triton_linear_spline._bwd_kernel``); GPU time 1.45-1.9x lower on
the benchmark shapes (docs/HANDOFF.md).

Used by ``_triton_linear_spline.fused_backward`` when available, in eager
mode and in CUDA graphs. While torch.compile traces (fake tensors), the
Triton backward is used instead: driver-API launches cannot be traced. If
NVRTC or the driver API is unavailable or the compilation fails, ``backward``
returns None and the caller falls back to Triton.

Tile layout: block b handles the elements [b*TILE, (b+1)*TILE) of the
contiguous input; element i belongs to activation (i // S) % A. The block's
shared histogram covers the ``span`` activations a0, a0+1, ... (mod A) that
follow the tile's first element; elements of other activations (only when
S*span < TILE) add straight to global memory.
"""

import ctypes
import math
import os
import threading
import warnings

import torch

try:
    from cuda.bindings import driver, nvrtc
except ImportError:  # pragma: no cover - depends on the installation
    driver = nvrtc = None

TILE = 2048  # elements per block
THREADS = 256
MAX_SMEM_BYTES = 32 * 1024
PER_WARP_MAX_SPAN = 4  # per-warp histograms when a tile spans <= 4 activ.

_SOURCE = r'''
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float to_f(float v) { return v; }
__device__ __forceinline__ float to_f(__half v) { return __half2float(v); }
__device__ __forceinline__ float to_f(__nv_bfloat16 v) {
    return __bfloat162float(v);
}
__device__ __forceinline__ void store(float* p, float v) { *p = v; }
__device__ __forceinline__ void store(__half* p, float v) {
    *p = __float2half_rn(v);
}
__device__ __forceinline__ void store(__nv_bfloat16* p, float v) {
    *p = __float2bfloat16_rn(v);
}

// T: dtype of x, grad_out and grad_x; TC: dtype of the coefficients and of
// the linear weight. gc: float32 (A, K) accumulator, zero on entry.
template <typename T, typename TC>
__device__ __forceinline__ void bwd(
    const T* __restrict__ g, const T* __restrict__ x,
    const TC* __restrict__ c, const TC* __restrict__ w, T* __restrict__ gx,
    float* __restrict__ gc, long long numel, long long S, int A, int K,
    float x_min, float step, float inv_step, int tile, int span, int copies,
    int need_x, int need_c)
{
    extern __shared__ float smem[];
    const int nb = span * K;
    float* hist = smem + ((threadIdx.x >> 5) % copies) * nb;
    const long long start = (long long)blockIdx.x * tile;
    const long long end = start + tile < numel ? start + tile : numel;
    const long long blk = start / S;
    const int a0 = (int)(blk % A);
    const unsigned p0 = (unsigned)(start - blk * S);  // S < 2^31 (host)
    if (need_c) {
        for (int i = threadIdx.x; i < nb * copies; i += blockDim.x)
            smem[i] = 0.f;
        __syncthreads();
    }
    for (long long i = start + threadIdx.x; i < end; i += blockDim.x) {
        // activation of element i, relative to a0 (mod A)
        const unsigned q = (p0 + (unsigned)(i - start)) / (unsigned)S;
        const int rel = (int)(q % (unsigned)A);
        const int a = a0 + rel < A ? a0 + rel : a0 + rel - A;
        const float xv = to_f(x[i]);
        const float gv = to_f(g[i]);
        // same segment and fraction as the Triton and PyTorch versions
        const float u = (xv - x_min) * inv_step;
        const float left = fminf(fmaxf(floorf(u), 0.f), (float)(K - 2));
        const float frac = (xv - (left * step + x_min)) * inv_step;
        const int li = min(max((int)left, 0), K - 2);
        const long long idx = (long long)a * K + li;
        if (need_x) {
            float s = (to_f(c[idx + 1]) - to_f(c[idx])) * inv_step;
            if (w != nullptr) s += to_f(w[a]);
            store(gx + i, s * gv);
        }
        if (need_c) {
            const float wr = frac * gv;
            if (rel < span) {
                atomicAdd(hist + rel * K + li, gv - wr);
                atomicAdd(hist + rel * K + li + 1, wr);
            } else {
                atomicAdd(gc + idx, gv - wr);
                atomicAdd(gc + idx + 1, wr);
            }
        }
    }
    if (need_c) {
        __syncthreads();
        for (int i = threadIdx.x; i < nb; i += blockDim.x) {
            float v = 0.f;
            for (int r = 0; r < copies; ++r) v += smem[r * nb + i];
            if (v != 0.f) {  // also true for NaN
                const int rel = i / K;
                const int a = a0 + rel < A ? a0 + rel : a0 + rel - A;
                atomicAdd(gc + (long long)a * K + (i - rel * K), v);
            }
        }
    }
}

#define ENTRY(NAME, T, TC)                                                  \
extern "C" __global__ void __launch_bounds__(256) NAME(                    \
    const T* g, const T* x, const TC* c, const TC* w, T* gx, float* gc,    \
    long long numel, long long S, int A, int K, float x_min, float step,   \
    float inv_step, int tile, int span, int copies, int need_x,            \
    int need_c) {                                                          \
    bwd<T, TC>(g, x, c, w, gx, gc, numel, S, A, K, x_min, step, inv_step,  \
               tile, span, copies, need_x, need_c);                        \
}
ENTRY(bwd_f32_f32, float, float)
ENTRY(bwd_f16_f32, __half, float)
ENTRY(bwd_f16_f16, __half, __half)
ENTRY(bwd_bf16_f32, __nv_bfloat16, float)
ENTRY(bwd_bf16_bf16, __nv_bfloat16, __nv_bfloat16)
'''

_SUFFIX = {torch.float32: 'f32', torch.float16: 'f16', torch.bfloat16: 'bf16'}
_KERNELS = {}  # device index -> {name: CUfunction}, or None if unavailable
_LOCK = threading.Lock()


def _check(result, what):
    err = result[0]
    if int(err) != 0:
        raise RuntimeError(f'{what} failed: {err}')
    return result[1] if len(result) == 2 else result[1:]


def _include_dirs():
    """ Directories holding cuda_fp16.h / cuda_bf16.h. """
    dirs = []
    try:
        import nvidia.cuda_runtime
        dirs += [os.path.join(p, 'include')
                 for p in nvidia.cuda_runtime.__path__]
    except ImportError:
        pass
    for home in [os.environ.get('CUDA_HOME'), os.environ.get('CUDA_PATH'),
                 '/usr/local/cuda']:
        if home:
            dirs.append(os.path.join(home, 'include'))
    return [d for d in dirs
            if os.path.exists(os.path.join(d, 'cuda_fp16.h'))]


def _compile(device_index):
    """ Compile the kernels for one device and load them in its (primary)
    context. Returns {name: CUfunction}. """
    major, minor = torch.cuda.get_device_capability(device_index)
    prog = _check(nvrtc.nvrtcCreateProgram(_SOURCE.encode(),
                                           b'linear_spline_bwd.cu', 0, [],
                                           []), 'nvrtcCreateProgram')
    opts = [f'--gpu-architecture=sm_{major}{minor}'.encode(),
            b'--std=c++17'] + [f'-I{d}'.encode() for d in _include_dirs()]
    if int(nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]) != 0:
        size = _check(nvrtc.nvrtcGetProgramLogSize(prog), 'log size')
        log = b' ' * size
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError('NVRTC compilation failed:\n' +
                           log.decode(errors='replace'))
    size = _check(nvrtc.nvrtcGetCUBINSize(prog), 'nvrtcGetCUBINSize')
    cubin = b' ' * size
    _check(nvrtc.nvrtcGetCUBIN(prog, cubin), 'nvrtcGetCUBIN')
    nvrtc.nvrtcDestroyProgram(prog)
    with torch.cuda.device(device_index):
        torch.zeros(1, device=f'cuda:{device_index}')  # primary context
        module = _check(driver.cuModuleLoadData(cubin), 'cuModuleLoadData')
        kernels = {}
        for ts in ['f32', 'f16', 'bf16']:
            for cs in {'f32', ts}:
                name = f'bwd_{ts}_{cs}'
                kernels[name] = _check(
                    driver.cuModuleGetFunction(module, name.encode()),
                    'cuModuleGetFunction')
    kernels['_module'] = module  # keep it loaded
    return kernels


def kernels(device):
    """ {name: CUfunction} for a CUDA device, or None if unavailable. """
    index = device.index if device.index is not None else \
        torch.cuda.current_device()
    k = _KERNELS.get(index, False)
    if k is not False:
        return k
    with _LOCK:
        if index not in _KERNELS:
            try:
                if driver is None:
                    raise RuntimeError('cuda-bindings is not installed')
                _KERNELS[index] = _compile(index)
            except Exception as e:  # fall back to the Triton backward
                warnings.warn('deepsplines: CUDA backward kernel unavailable '
                              f'({e}); using the Triton backward.')
                _KERNELS[index] = None
    return _KERNELS[index]


def available(device):
    return driver is not None and kernels(device) is not None


def backward(grad_out, x, coefficients, x_min, step, linear_weight=None,
             need_x=True, need_c=True):
    """
    grad_x (x's dtype, or None) and the float32 (A, K) coefficient-gradient
    accumulator (or None), with the layout of ``triton_backward``.
    Returns None if the kernel cannot be used (caller falls back).
    """
    A, K = coefficients.shape
    S = (x.shape[1] // A) * math.prod(x.shape[2:])
    numel = x.numel()
    if S >= 2**31 or x.dtype not in _SUFFIX:
        return None
    ks = kernels(x.device)
    if ks is None:
        return None
    name = f'bwd_{_SUFFIX[x.dtype]}_{_SUFFIX.get(coefficients.dtype)}'
    if name not in ks:
        return None
    g = grad_out.contiguous()
    x = x.contiguous()
    c = coefficients.contiguous()
    gx = torch.empty_like(x) if need_x else None
    acc = (torch.zeros((A, K), device=x.device, dtype=torch.float32)
           if need_c else None)
    if numel == 0 or not (need_x or need_c):
        return gx, acc

    span = min(A, TILE // S + 2) if need_c else 0
    if span * K * 4 > MAX_SMEM_BYTES:
        span = 0  # too many bins: add to global memory directly
    copies = (THREADS // 32 if 0 < span <= PER_WARP_MAX_SPAN else 1)
    copies = max(1, min(copies, MAX_SMEM_BYTES // max(1, 4 * span * K)))
    w = linear_weight.contiguous() if linear_weight is not None else None
    args = [ctypes.c_void_p(g.data_ptr()), ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(c.data_ptr()),
            ctypes.c_void_p(w.data_ptr() if w is not None else 0),
            ctypes.c_void_p(gx.data_ptr() if gx is not None else 0),
            ctypes.c_void_p(acc.data_ptr() if acc is not None else 0),
            ctypes.c_longlong(numel), ctypes.c_longlong(S), ctypes.c_int(A),
            ctypes.c_int(K), ctypes.c_float(x_min), ctypes.c_float(step),
            ctypes.c_float(1.0 / step), ctypes.c_int(TILE),
            ctypes.c_int(span), ctypes.c_int(copies),
            ctypes.c_int(int(need_x)), ctypes.c_int(int(need_c))]
    params = (ctypes.c_void_p * len(args))(
        *[ctypes.addressof(a) for a in args])
    stream = torch.cuda.current_stream(x.device).cuda_stream
    _check(driver.cuLaunchKernel(
        ks[name], (numel + TILE - 1) // TILE, 1, 1, THREADS, 1, 1,
        4 * span * K * copies, stream, ctypes.addressof(params), 0),
        'cuLaunchKernel')
    return gx, acc
