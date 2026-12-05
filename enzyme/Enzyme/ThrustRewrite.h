#ifndef ENZYME_THRUST_REWRITE_H
#define ENZYME_THRUST_REWRITE_H

namespace llvm {
class Module;
} // namespace llvm

// Rewrites Thrust `cuda_cub` host-side algorithm wrappers in `module` (the
// combined host+device LLVM IR module) before MLIR raising when targeting
// non-CUDA/ROCm backends (CPU, XLA, TPU).
//
// Thrust's `cuda_cub` implementations invoke CUB device kernels using raw CUDA
// driver/runtime primitives (e.g. dynamic shared memory, occupancy queries,
// temporary device allocations, and multi-pass CUB kernels) that do not raise
// cleanly to non-GPU targets. This pass demangles `thrust::...::cuda_cub`
// functions in `module` and replaces the following wrappers:
//   - `reduce_n_impl`: replaces the CUB reduction wrapper with a portable
//     1D synthetic reduction kernel (`reactant$__thrust_reduce_kernel_<id>`)
//     using atomic add/fadd launched via `__mlir_cuda_caller_phase3`, plus
//     standard `cudaMalloc`/`cudaMemcpy`/`cudaFree` for the scalar output
//     (when parameter 1 is a non-byval pointer and the return type is a scalar
//     int/float; otherwise returns the initial value directly).
//   - `count`: replaces the wrapper with a stub returning `0`.
//   - `smart_sort` / `inplace_partition`: replaces the wrapper with a no-op
//     returning `void`, its first iterator argument (`arg 1`), or a null value
//     matching the return type.
//
// Note: `count`, `smart_sort`, and `inplace_partition` are stubbed so unused
// CUB kernels in the same translation unit (e.g. non-default benchmark
// variants) can be stripped by GlobalDCE before MLIR import; they are not
// semantically lowered if invoked at runtime.
void rewriteThrustForNonGpuBackends(llvm::Module &module);

#endif // ENZYME_THRUST_REWRITE_H
