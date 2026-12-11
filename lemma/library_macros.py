"""The macros of the library headers a block reduction is written with, `cuda/std/functional` and
`cub/block/block_reduce.cuh` (CCCL 3.x, `CUB_VERSION` 200802), without the names that start with an underscore
(those the reader refuses by their first letters): every `#define` in the headers they include, found by
`library_names()`, which a test runs against the headers installed (`tests/test_vllm_rmsnorm_reader.py`).

NVRTC expands these in the text; the clang that reads it has only the prelude, so a name of the text that is
one of them would be read as something else than it is compiled as. The reader refuses such a name where
either header is included (`clang.screen`).
"""
import os
import re

NAMES = frozenset((
    "CCCL_DEPRECATED", "CCCL_DEPRECATED_BECAUSE", "CCCL_DETAIL_KERNEL_ATTRIBUTES", "CCCL_ENABLE_ASSERTIONS",
    "CCCL_ENABLE_DEVICE_ASSERTIONS", "CCCL_ENABLE_HOST_ASSERTIONS", "CCCL_IGNORE_DEPRECATED_API",
    "CCCL_IGNORE_DEPRECATED_COMPILER", "CCCL_IGNORE_DEPRECATED_CPP_11", "CCCL_IGNORE_DEPRECATED_CPP_14",
    "CCCL_IGNORE_DEPRECATED_CPP_DIALECT", "CCCL_MAJOR_VERSION", "CCCL_MINOR_VERSION", "CCCL_PATCH_VERSION",
    "CCCL_VERSION", "CHAR_BIT", "CHAR_MAX", "CHAR_MIN", "CUB_CLANG_VERSION", "CUB_COMPILER_DEPRECATION",
    "CUB_COMPILER_DEPRECATION_SOFT", "CUB_COMP_DEPR_IMPL", "CUB_CPP_DIALECT", "CUB_DEBUG_ALL",
    "CUB_DEBUG_DEVICE_ASSERTIONS", "CUB_DEBUG_HOST_ASSERTIONS", "CUB_DEBUG_LOG", "CUB_DEBUG_SYNC",
    "CUB_DEFINE_DETECT_NESTED_TYPE", "CUB_DEFINE_KERNEL_GETTER", "CUB_DEFINE_SUB_POLICY_GETTER",
    "CUB_DEFINE_VECTOR_TYPE", "CUB_DETAIL_CDPv1", "CUB_DETAIL_CDPv2",
    "CUB_DETAIL_DEBUG_ENABLE_DEVICE_ASSERTIONS", "CUB_DETAIL_DEBUG_ENABLE_HOST_ASSERTIONS",
    "CUB_DETAIL_DEBUG_ENABLE_LOG", "CUB_DETAIL_DEBUG_ENABLE_SYNC", "CUB_DETAIL_DEBUG_LEVEL",
    "CUB_DETAIL_DEBUG_LEVEL_ALL", "CUB_DETAIL_DEBUG_LEVEL_DEVICE_ASSERTIONS",
    "CUB_DETAIL_DEBUG_LEVEL_HOST_ASSERTIONS", "CUB_DETAIL_DEBUG_LEVEL_HOST_ASSERTIONS_ONLY",
    "CUB_DETAIL_DEBUG_LEVEL_LOG", "CUB_DETAIL_DEBUG_LEVEL_NONE", "CUB_DETAIL_DEBUG_LEVEL_SYNC",
    "CUB_DETAIL_KERNEL_ATTRIBUTES", "CUB_DETAIL_MAGIC_NS_BEGIN", "CUB_DETAIL_MAGIC_NS_END",
    "CUB_DETAIL_RUNTIME_DEBUG_SYNC_IS_NOT_SUPPORTED", "CUB_DETAIL_RUNTIME_DEBUG_SYNC_USAGE_LOG",
    "CUB_DEVICE_COMPILER", "CUB_DEVICE_COMPILER_CLANG", "CUB_DEVICE_COMPILER_GCC",
    "CUB_DEVICE_COMPILER_MSVC", "CUB_DEVICE_COMPILER_NVCC", "CUB_DEVICE_COMPILER_UNKNOWN", "CUB_DISABLE_CDP",
    "CUB_GCC_VERSION", "CUB_HOST_COMPILER", "CUB_HOST_COMPILER_CLANG", "CUB_HOST_COMPILER_GCC",
    "CUB_HOST_COMPILER_MSVC", "CUB_HOST_COMPILER_UNKNOWN", "CUB_INCLUDE_DEVICE_CODE",
    "CUB_INCLUDE_HOST_CODE", "CUB_IS_DEVICE_CODE", "CUB_IS_HOST_CODE", "CUB_IS_INT128_ENABLED",
    "CUB_LOG_SMEM_BANKS", "CUB_LOG_WARP_THREADS", "CUB_MAJOR_VERSION", "CUB_MAX", "CUB_MAX_DEVICES",
    "CUB_MIN", "CUB_MINOR_VERSION", "CUB_MSVC_VERSION", "CUB_MSVC_VERSION_FULL", "CUB_NAMESPACE_BEGIN",
    "CUB_NAMESPACE_END", "CUB_NS_POSTFIX", "CUB_NS_PREFIX", "CUB_NS_QUALIFIER", "CUB_PATCH_NUMBER",
    "CUB_PREFER_CONFLICT_OVER_PADDING", "CUB_PREVENT_MACRO_SUBSTITUTION", "CUB_PTX_ARCH",
    "CUB_PTX_LOG_SMEM_BANKS", "CUB_PTX_LOG_WARP_THREADS", "CUB_PTX_PREFER_CONFLICT_OVER_PADDING",
    "CUB_PTX_SMEM_BANKS", "CUB_PTX_SUBSCRIPTION_FACTOR", "CUB_PTX_WARP_THREADS", "CUB_QUOTIENT_CEILING",
    "CUB_QUOTIENT_FLOOR", "CUB_RDC_ENABLED", "CUB_ROUND_DOWN_NEAREST", "CUB_ROUND_UP_NEAREST",
    "CUB_RUNTIME_ENABLED", "CUB_RUNTIME_FUNCTION", "CUB_SMEM_BANKS", "CUB_STDERR", "CUB_SUBMINOR_VERSION",
    "CUB_SUBSCRIPTION_FACTOR", "CUB_TEMP_DEVICE_CODE", "CUB_USE_COOPERATIVE_GROUPS", "CUB_VERSION",
    "CUB_WARP_THREADS", "CUB_WRAPPED_NAMESPACE", "CUDART_CB", "CUDART_DEVICE", "CUDART_INF_BF16",
    "CUDART_INF_FP16", "CUDART_MAX_NORMAL_BF16", "CUDART_MAX_NORMAL_FP16", "CUDART_MIN_DENORM_BF16",
    "CUDART_MIN_DENORM_FP16", "CUDART_NAN_BF16", "CUDART_NAN_FP16", "CUDART_NEG_ZERO_BF16",
    "CUDART_NEG_ZERO_FP16", "CUDART_ONE_BF16", "CUDART_ONE_FP16", "CUDART_VERSION", "CUDART_ZERO_BF16",
    "CUDART_ZERO_FP16", "CUDA_IPC_HANDLE_SIZE", "CU_UUID_HAS_BEEN_DEFINED", "CubDebug", "CubDebugExit",
    "EXCLUDE_FROM_RTC", "IF_DEVICE_OR_CUDACC", "INT16_C", "INT16_MAX", "INT16_MIN", "INT32_C", "INT32_MAX",
    "INT32_MIN", "INT64_C", "INT64_MAX", "INT64_MIN", "INT8_C", "INT8_MAX", "INT8_MIN", "INTMAX_C",
    "INT_FAST16_MAX", "INT_FAST16_MIN", "INT_FAST32_MAX", "INT_FAST32_MIN", "INT_FAST64_MAX",
    "INT_FAST64_MIN", "INT_FAST8_MAX", "INT_FAST8_MIN", "INT_MAX", "INT_MIN", "LIBCUDACXX_COMP_DEPR_IMPL",
    "LIBCUDACXX_DIALECT_DEPRECATION", "LLONG_MAX", "LLONG_MIN", "LONG_MAX", "LONG_MIN", "NV_ANY_TARGET",
    "NV_DISPATCH_TARGET", "NV_HAS_FEATURE_SM_100a", "NV_HAS_FEATURE_SM_101a", "NV_HAS_FEATURE_SM_90a",
    "NV_IF_ELSE_TARGET", "NV_IF_TARGET", "NV_IS_DEVICE", "NV_IS_EXACTLY_SM_100", "NV_IS_EXACTLY_SM_101",
    "NV_IS_EXACTLY_SM_120", "NV_IS_EXACTLY_SM_35", "NV_IS_EXACTLY_SM_37", "NV_IS_EXACTLY_SM_50",
    "NV_IS_EXACTLY_SM_52", "NV_IS_EXACTLY_SM_53", "NV_IS_EXACTLY_SM_60", "NV_IS_EXACTLY_SM_61",
    "NV_IS_EXACTLY_SM_62", "NV_IS_EXACTLY_SM_70", "NV_IS_EXACTLY_SM_72", "NV_IS_EXACTLY_SM_75",
    "NV_IS_EXACTLY_SM_80", "NV_IS_EXACTLY_SM_86", "NV_IS_EXACTLY_SM_87", "NV_IS_EXACTLY_SM_89",
    "NV_IS_EXACTLY_SM_90", "NV_IS_HOST", "NV_NO_TARGET", "NV_PROVIDES_SM_100", "NV_PROVIDES_SM_101",
    "NV_PROVIDES_SM_120", "NV_PROVIDES_SM_35", "NV_PROVIDES_SM_37", "NV_PROVIDES_SM_50", "NV_PROVIDES_SM_52",
    "NV_PROVIDES_SM_53", "NV_PROVIDES_SM_60", "NV_PROVIDES_SM_61", "NV_PROVIDES_SM_62", "NV_PROVIDES_SM_70",
    "NV_PROVIDES_SM_72", "NV_PROVIDES_SM_75", "NV_PROVIDES_SM_80", "NV_PROVIDES_SM_86", "NV_PROVIDES_SM_87",
    "NV_PROVIDES_SM_89", "NV_PROVIDES_SM_90", "NV_TARGET_MINIMUM_SM_INTEGER",
    "NV_TARGET_MINIMUM_SM_SELECTOR", "SCHAR_MAX", "SCHAR_MIN", "SHRT_MAX", "SHRT_MIN",
    "THRUST_CLANG_VERSION", "THRUST_COMPILER_DEPRECATION", "THRUST_COMPILER_DEPRECATION_SOFT",
    "THRUST_COMP_DEPR_IMPL", "THRUST_CPP_DIALECT", "THRUST_DETAIL_ABI_NS_BEGIN", "THRUST_DETAIL_ABI_NS_END",
    "THRUST_DEVICE_COMPILER", "THRUST_DEVICE_COMPILER_CLANG", "THRUST_DEVICE_COMPILER_GCC",
    "THRUST_DEVICE_COMPILER_IS_OMP_CAPABLE", "THRUST_DEVICE_COMPILER_MSVC", "THRUST_DEVICE_COMPILER_NVCC",
    "THRUST_DEVICE_COMPILER_UNKNOWN", "THRUST_DEVICE_SYSTEM", "THRUST_DEVICE_SYSTEM_CPP",
    "THRUST_DEVICE_SYSTEM_CUDA", "THRUST_DEVICE_SYSTEM_OMP", "THRUST_DEVICE_SYSTEM_TBB", "THRUST_FALSE",
    "THRUST_GCC_VERSION", "THRUST_HOST_COMPILER", "THRUST_HOST_COMPILER_CLANG", "THRUST_HOST_COMPILER_GCC",
    "THRUST_HOST_COMPILER_INTEL", "THRUST_HOST_COMPILER_MSVC", "THRUST_HOST_COMPILER_UNKNOWN",
    "THRUST_HOST_SYSTEM", "THRUST_HOST_SYSTEM_CPP", "THRUST_HOST_SYSTEM_OMP", "THRUST_HOST_SYSTEM_TBB",
    "THRUST_INCLUDE_DEVICE_CODE", "THRUST_INCLUDE_HOST_CODE", "THRUST_INLINE_CONSTANT",
    "THRUST_INLINE_INTEGRAL_MEMBER_CONSTANT", "THRUST_IS_DEVICE_CODE", "THRUST_IS_HOST_CODE",
    "THRUST_LEGACY_GCC", "THRUST_MAJOR_VERSION", "THRUST_MINOR_VERSION", "THRUST_MODERN_GCC",
    "THRUST_MSVC_VERSION", "THRUST_MSVC_VERSION_FULL", "THRUST_NAMESPACE_BEGIN", "THRUST_NAMESPACE_END",
    "THRUST_NODISCARD", "THRUST_NS_POSTFIX", "THRUST_NS_PREFIX", "THRUST_NS_QUALIFIER",
    "THRUST_PATCH_NUMBER", "THRUST_PREVENT_MACRO_SUBSTITUTION", "THRUST_SUBMINOR_VERSION", "THRUST_TRUE",
    "THRUST_UNKNOWN", "THRUST_UNUSED_VAR", "THRUST_VERSION", "THRUST_WRAPPED_NAMESPACE", "UCHAR_MAX",
    "UINT16_C", "UINT16_MAX", "UINT32_C", "UINT32_MAX", "UINT64_C", "UINT64_MAX", "UINT8_C", "UINT8_MAX",
    "UINTMAX_C", "UINT_FAST16_MAX", "UINT_FAST32_MAX", "UINT_FAST64_MAX", "UINT_FAST8_MAX", "UINT_MAX",
    "ULLONG_MAX", "ULONG_MAX", "USHRT_MAX", "cudaArrayColorAttachment", "cudaArrayCubemap",
    "cudaArrayDefault", "cudaArrayDeferredMapping", "cudaArrayLayered", "cudaArraySparse",
    "cudaArraySparsePropertiesSingleMipTail", "cudaArraySurfaceLoadStore", "cudaArrayTextureGather",
    "cudaCooperativeLaunchMultiDeviceNoPostSync", "cudaCooperativeLaunchMultiDeviceNoPreSync",
    "cudaCpuDeviceId", "cudaDeviceBlockingSync", "cudaDeviceLmemResizeToMax", "cudaDeviceMapHost",
    "cudaDeviceMask", "cudaDeviceScheduleAuto", "cudaDeviceScheduleBlockingSync", "cudaDeviceScheduleMask",
    "cudaDeviceScheduleSpin", "cudaDeviceScheduleYield", "cudaDeviceSyncMemops", "cudaEventBlockingSync",
    "cudaEventDefault", "cudaEventDisableTiming", "cudaEventInterprocess", "cudaEventRecord",
    "cudaEventRecordDefault", "cudaEventRecordExternal", "cudaEventRecordWithFlags", "cudaEventWaitDefault",
    "cudaEventWaitExternal", "cudaExternalMemoryDedicated", "cudaExternalSemaphoreSignalSkipNvSciBufMemSync",
    "cudaExternalSemaphoreWaitSkipNvSciBufMemSync", "cudaFreeAsync", "cudaGetDeviceProperties",
    "cudaGetDriverEntryPoint", "cudaGetDriverEntryPointByVersion", "cudaGraphInstantiateWithParams",
    "cudaGraphKernelNodePortDefault", "cudaGraphKernelNodePortLaunchCompletion",
    "cudaGraphKernelNodePortProgrammatic", "cudaGraphLaunch", "cudaGraphUpload", "cudaHostAllocDefault",
    "cudaHostAllocMapped", "cudaHostAllocPortable", "cudaHostAllocWriteCombined", "cudaHostRegisterDefault",
    "cudaHostRegisterIoMemory", "cudaHostRegisterMapped", "cudaHostRegisterPortable",
    "cudaHostRegisterReadOnly", "cudaInitDeviceFlagsAreValid", "cudaInvalidDeviceId",
    "cudaIpcMemLazyEnablePeerAccess", "cudaKernelNodeAttrID", "cudaKernelNodeAttrValue",
    "cudaKernelNodeAttributeAccessPolicyWindow", "cudaKernelNodeAttributeClusterDimension",
    "cudaKernelNodeAttributeClusterSchedulingPolicyPreference", "cudaKernelNodeAttributeCooperative",
    "cudaKernelNodeAttributeDeviceUpdatableKernelNode", "cudaKernelNodeAttributeMemSyncDomain",
    "cudaKernelNodeAttributeMemSyncDomainMap", "cudaKernelNodeAttributePreferredSharedMemoryCarveout",
    "cudaKernelNodeAttributePriority", "cudaLaunchCooperativeKernel", "cudaLaunchHostFunc",
    "cudaLaunchKernel", "cudaLaunchKernelExC", "cudaMallocAsync", "cudaMallocFromPoolAsync",
    "cudaMemAttachGlobal", "cudaMemAttachHost", "cudaMemAttachSingle", "cudaMemPoolCreateUsageHwDecompress",
    "cudaMemPrefetchAsync", "cudaMemPrefetchAsync_v2", "cudaMemcpy", "cudaMemcpy2D",
    "cudaMemcpy2DArrayToArray", "cudaMemcpy2DAsync", "cudaMemcpy2DFromArray", "cudaMemcpy2DFromArrayAsync",
    "cudaMemcpy2DToArray", "cudaMemcpy2DToArrayAsync", "cudaMemcpy3D", "cudaMemcpy3DAsync",
    "cudaMemcpy3DBatchAsync", "cudaMemcpy3DPeer", "cudaMemcpy3DPeerAsync", "cudaMemcpyArrayToArray",
    "cudaMemcpyAsync", "cudaMemcpyBatchAsync", "cudaMemcpyFromArray", "cudaMemcpyFromArrayAsync",
    "cudaMemcpyFromSymbol", "cudaMemcpyFromSymbolAsync", "cudaMemcpyToArray", "cudaMemcpyToArrayAsync",
    "cudaMemcpyToSymbol", "cudaMemcpyToSymbolAsync", "cudaMemset", "cudaMemset2D", "cudaMemset2DAsync",
    "cudaMemset3D", "cudaMemset3DAsync", "cudaMemsetAsync", "cudaNvSciSyncAttrSignal",
    "cudaNvSciSyncAttrWait", "cudaOccupancyDefault", "cudaOccupancyDisableCachingOverride",
    "cudaPeerAccessDefault", "cudaSignalExternalSemaphoresAsync", "cudaStreamAddCallback",
    "cudaStreamAttachMemAsync", "cudaStreamAttrID", "cudaStreamAttrValue",
    "cudaStreamAttributeAccessPolicyWindow", "cudaStreamAttributeMemSyncDomain",
    "cudaStreamAttributeMemSyncDomainMap", "cudaStreamAttributePriority",
    "cudaStreamAttributeSynchronizationPolicy", "cudaStreamBeginCapture", "cudaStreamBeginCaptureToGraph",
    "cudaStreamCopyAttributes", "cudaStreamDefault", "cudaStreamEndCapture", "cudaStreamFireAndForget",
    "cudaStreamGetAttribute", "cudaStreamGetCaptureInfo", "cudaStreamGetCaptureInfo_v3",
    "cudaStreamGetDevice", "cudaStreamGetFlags", "cudaStreamGetId", "cudaStreamGetPriority",
    "cudaStreamGraphFireAndForget", "cudaStreamGraphFireAndForgetAsSibling", "cudaStreamGraphTailLaunch",
    "cudaStreamIsCapturing", "cudaStreamLegacy", "cudaStreamNonBlocking", "cudaStreamPerThread",
    "cudaStreamQuery", "cudaStreamSetAttribute", "cudaStreamSynchronize", "cudaStreamTailLaunch",
    "cudaStreamUpdateCaptureDependencies", "cudaStreamUpdateCaptureDependencies_v2", "cudaStreamWaitEvent",
    "cudaSurfaceType1D", "cudaSurfaceType1DLayered", "cudaSurfaceType2D", "cudaSurfaceType2DLayered",
    "cudaSurfaceType3D", "cudaSurfaceTypeCubemap", "cudaSurfaceTypeCubemapLayered", "cudaTextureType1D",
    "cudaTextureType1DLayered", "cudaTextureType2D", "cudaTextureType2DLayered", "cudaTextureType3D",
    "cudaTextureTypeCubemap", "cudaTextureTypeCubemapLayered", "cudaWaitExternalSemaphoresAsync", "offsetof",
    "warpSize",
))

HEADERS = ("cuda/std/functional", "cub/block/block_reduce.cuh")
VERSION = 200802      # CUB_VERSION of the headers these were read from, and of the model (`Plan.assumes`)


def library_names(dirs) -> frozenset:
    """The `#define`d names without a leading underscore in the include closure of `HEADERS` in `dirs`."""
    include = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.M)
    define = re.compile(r'^\s*#\s*define\s+([A-Za-z_]\w*)', re.M)
    seen, todo, found = set(), list(HEADERS), set()
    while todo:
        header = todo.pop()
        path = next((os.path.join(d, header) for d in dirs if os.path.isfile(os.path.join(d, header))), None)
        if path is None or path in seen:
            continue
        seen.add(path)
        with open(path, errors="replace") as f:
            text = f.read()
        found |= set(define.findall(text))
        todo += include.findall(text)
    return frozenset(m for m in found if not m.startswith("_"))
