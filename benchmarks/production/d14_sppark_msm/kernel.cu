// supranational/sppark msm/pippenger.cuh @ 08033103c14ff3c742e710b9463dde42acc0f058, lines 145-223
// (`accumulate`, the Pippenger bucket-accumulation kernel), as launched by msm_t::invoke
// (pippenger.cuh lines 448-568, launch at 515-518) from mult_pippenger (lines 730-745), as in
// poc/msm-cuda/cuda/pippenger.cu (the BLS12-381 G1 MSM that sppark ships):
//   bucket_t = xyzz_t<fp_t> (ec/xyzz_t.hpp), affine_t = bucket_t::affine_t = Affine_t<fp_t>
//   (ec/affine_t.hpp), affine_h = affine_t::mem_t, bucket_h = bucket_t::mem_t,
//   fp_t = bls12_381::fp_t = mont_t<381, BLS12_381_P, BLS12_381_M0, BLS12_381_RR, BLS12_381_one,
//   BLS12_381_Px8> (ff/bls12-381.hpp, ff/mont_t.cuh): 12 x 32-bit limbs in Montgomery form,
//   scalar_t = fr_t (255 bits; only its bit length enters this kernel, through nwins).
// CUDA device build with nvcc on sm_80 or newer (__CUDA_ARCH__ >= 800, __CUDACC__, __NVCC__,
// __GNUC__ defined): LARGE_L1_CODE_CACHE = 1, ACCUMULATE_NTHREADS = 384.
//
// Shapes: npoints = 32 -> msm_t ctor: wbits = 10 (npoints <= 192), nwins = (255-1)/10+1 = 26,
//   row_sz = 1<<9 = 512 buckets per window; invoke: lg_npoints = lg2(48) = 5, batch = 1,
//   stride = 32. So digits is a 26 x 32 vec2d_t (row stride 32), histogram 26 x 512,
//   the bucket array 26 x 512 xyzz_t::mem_t (the ones / batch_addition tail of d_buckets is
//   not touched by this kernel), points 32 Affine_t::mem_t.
// Scalar kernel arguments become locals with the values invoke passes (rule 3): nwins = 26,
//   wbits = 10 (NOT const: the kernel decrements it in place, `1U<<--wbits`), sid = i&1 = 0.
//
// Upstream launch: gpu[0].launch_coop(accumulate<bucket_t, affine_h>, {gpu.sm_count(), 0},
//   d_buckets, nwins, wbits, &d_points[0], d_digits, d_hist, 0) -> cudaLaunchCooperativeKernel
//   with gridDim = sm_count, blockDim = cudaFuncAttributes.maxThreadsPerBlock = 384
//   (__launch_bounds__(384)), no dynamic shared memory (util/gpu_t.cuh lines 113-131).
//   sm_count chosen for an sm_86 part with 28 SMs (e.g. RTX 3060): 28. The grid size is
//   device-dependent upstream; 28 x 384 = 10752 < 13312 work items, so the warp-level
//   work-stealing loop (atomicAdd(&current, warp_sz)) really runs (an A100's 108 x 384 would cover
//   every item with the first, block-level atomicAdd). sm_86 >= 800 keeps LARGE_L1_CODE_CACHE = 1
//   and ACCUMULATE_NTHREADS = 384.
//
// Buffers (named after the spec, lemma/benchmarks spec.py): buckets_ -> buckets_in, the bucket
// memory, read-modify-write: buckets the kernel only sets to infinity (`inf()` zeroes ZZZ and ZZ)
// keep their old X and Y (msm_t reuses d_buckets across calls), so the old contents are the spec
// input buckets_in and `// lemma: update ret buckets_in` states that the output ret is that memory
// after the launch. points_, digits, histogram (inputs). Each field element is 12 uint32 limbs in the kernel and
// one real in the spec (spec gap, see NOTES.md); the shape lines state the spec's view.
//
// lemma: shape points_ 32 2
// lemma: shape digits 26 32
// lemma: shape histogram 26 512
// lemma: shape buckets_in 26 512 4
// lemma: shape ret 26 512 4
// lemma: update ret buckets_in
// lemma: launch accumulate grid 28 block 384
//
// Every change against upstream is listed in NOTES.md.

// Port scaffolding (NOTES.md, NVRTC): no host headers; uint32_t is a typedef (size_t is built in). NVRTC
// spells the inline assembly keywords asm and volatile; pippenger.cuh's `# define asm __asm__ __volatile__`
// (below, upstream) needs the GCC spellings, so the two macros rename them.
typedef unsigned int uint32_t;
#define __asm__ asm
#define __volatile__ volatile
#include <cooperative_groups.h>

// --- msm/pippenger.cuh lines 18-25 (__GNUC__ is defined)
# define WARP_SZ 32
# define asm __asm__ __volatile__

// --- ff/bls12-381.hpp lines 9-34 (namespace device), the fp_t constants (the fr_t ones,
//     lines 35-54, are not used by this kernel)
namespace device {
#define TO_CUDA_T(limb64) (uint32_t)(limb64), (uint32_t)(limb64>>32)
    static __device__ __constant__ __align__(16) const uint32_t BLS12_381_P[12] = {
        TO_CUDA_T(0xb9feffffffffaaab), TO_CUDA_T(0x1eabfffeb153ffff),
        TO_CUDA_T(0x6730d2a0f6b0f624), TO_CUDA_T(0x64774b84f38512bf),
        TO_CUDA_T(0x4b1ba7b6434bacd7), TO_CUDA_T(0x1a0111ea397fe69a)
    };
    static __device__ __constant__ __align__(16) const uint32_t BLS12_381_RR[12] = { /* (1<<768)%P */
        TO_CUDA_T(0xf4df1f341c341746), TO_CUDA_T(0x0a76e6a609d104f1),
        TO_CUDA_T(0x8de5476c4c95b6d5), TO_CUDA_T(0x67eb88a9939d83c0),
        TO_CUDA_T(0x9a793e85b519952d), TO_CUDA_T(0x11988fe592cae3aa)
    };
    static __device__ __constant__ __align__(16) const uint32_t BLS12_381_one[12] = { /* (1<<384)%P */
        TO_CUDA_T(0x760900000002fffd), TO_CUDA_T(0xebf4000bc40c0002),
        TO_CUDA_T(0x5f48985753c758ba), TO_CUDA_T(0x77ce585370525745),
        TO_CUDA_T(0x5c071a97a256ec6d), TO_CUDA_T(0x15f65ec3fa80e493)
    };
    static __device__ __constant__ __align__(16) const uint32_t BLS12_381_Px8[12] = { /* left-aligned value of the modulus */
        TO_CUDA_T(0xcff7fffffffd5558), TO_CUDA_T(0xf55ffff58a9ffffd),
        TO_CUDA_T(0x39869507b587b120), TO_CUDA_T(0x23ba5c279c2895fb),
        TO_CUDA_T(0x58dd3db21a5d66bb), TO_CUDA_T(0xd0088f51cbff34d2)
    };
    static __device__ __constant__ const uint32_t BLS12_381_M0 = 0xfffcfffd;
}

// --- util/vec2d_t.hpp lines 15-58, the device members (the host-only constructors, copy,
//     destructor and operator void* are not compiled for the device)
template<typename T, typename dim_t = unsigned int>
class vec2d_t {
    dim_t dim_x, dim_y_owned;
    T* ptr;

public:
    __host__ __device__
    vec2d_t(T* data, dim_t x) : dim_x(x), dim_y_owned(0), ptr(data) {}
    __host__ __device__
    inline T* operator[](size_t y) const { return ptr + dim_x*y; }
};

// --- ff/pow.hpp line 9 and lines 50-75: pow_byref(T&, int), the overload operator^(int) uses
#  define inline __host__ __device__ __forceinline__

/*
 * Raise to a constant power, e.g. x^7. The idea is to let compiler
 * "decide" how to unroll with expectation that for small constants
 * it will be fully inrolled.
 */
template<class T>
inline T& pow_byref(T& val, int p)
{
    T sqr = val;
    if ((p&1) == 0) {
        do {
            sqr.sqr();
            p >>= 1;
        } while ((p&1) == 0);
        val = sqr;
    }
    for (p >>= 1; p; p >>= 1) {
        sqr.sqr();
        if (p&1)
            val *= sqr;
    }
    return val;
}

// --- ff/pow.hpp line 86
# undef inline

// --- ff/mont_t.cuh lines 12-17 (__GNUC__ is defined)
# define inline __device__ __forceinline__

// --- ff/mont_t.cuh lines 33-1218: the class template mont_t, the members this kernel reaches
//     (list in NOTES.md). Kept a template: see NOTES.md (its non-template form is not valid C++).
template<const size_t N, const uint32_t MOD[(N+31)/32], const uint32_t& M0,
         const uint32_t RR[(N+31)/32], const uint32_t ONE[(N+31)/32],
         const uint32_t MODx[(N+31)/32] = MOD>
class __align__(((N+127)/128)&1 ? (((N+63)/64)&1 ? 8 : 16) : 32) mont_t {
public:
    static const size_t nbits = N;
    static constexpr size_t __device__ bit_length() { return N; }
    static const uint32_t degree = 1;
    using mem_t = mont_t;
protected:
    static const size_t n = (N+31)/32;
    static_assert((n%2) == 0 && n >= 4, "unsupported bit length");
private:
    uint32_t even[n];

    static inline void mul_n(uint32_t* acc, const uint32_t* a, uint32_t bi,
                             size_t n=n)
    {
        for (size_t j = 0; j < n; j += 2)
            asm("mul.lo.u32 %0, %2, %3; mul.hi.u32 %1, %2, %3;"
                : "=r"(acc[j]), "=r"(acc[j+1])
                : "r"(a[j]), "r"(bi));
    }

    static inline void cmad_n(uint32_t* acc, const uint32_t* a, uint32_t bi,
                              size_t n=n)
    {
        asm("mad.lo.cc.u32 %0, %2, %3, %0; madc.hi.cc.u32 %1, %2, %3, %1;"
            : "+r"(acc[0]), "+r"(acc[1])
            : "r"(a[0]), "r"(bi));
        for (size_t j = 2; j < n; j += 2)
            asm("madc.lo.cc.u32 %0, %2, %3, %0; madc.hi.cc.u32 %1, %2, %3, %1;"
                : "+r"(acc[j]), "+r"(acc[j+1])
                : "r"(a[j]), "r"(bi));
        // return carry flag
    }

    static inline void cadd_n(uint32_t* acc, const uint32_t* a, size_t n=n)
    {
        asm("add.cc.u32 %0, %0, %1;" : "+r"(acc[0]) : "r"(a[0]));
        for (size_t i = 1; i < n; i++)
            asm("addc.cc.u32 %0, %0, %1;" : "+r"(acc[i]) : "r"(a[i]));
        // return carry flag
    }

    class wide_t {
    private:
        union {
            uint32_t even[2*n];
            mont_t s[2];
        };

    public:
        inline uint32_t& operator[](size_t i)               { return even[i]; }
        inline const uint32_t& operator[](size_t i) const   { return even[i]; }
        inline operator mont_t()
        {
            s[0].mul_by_1();
            return s[0] + s[1];
        }
        inline void final_sub(uint32_t carry, uint32_t* tmp)
        {   s[1].final_sub(carry, tmp);   }

        inline wide_t() {}

    private:
        static inline void mad_row(uint32_t* odd, uint32_t* even,
                                   const uint32_t* a, uint32_t bi, size_t n=n)
        {
            cmad_n(odd, a+1, bi, n-2);
            asm("madc.lo.cc.u32 %0, %2, %3, 0; madc.hi.u32 %1, %2, %3, 0;"
                : "=r"(odd[n-2]), "=r"(odd[n-1])
                : "r"(a[n-1]), "r"(bi));

            cmad_n(even, a, bi, n);
            asm("addc.u32 %0, %0, 0;" : "+r"(odd[n-1]));
        }

    public:
        inline wide_t(const mont_t& a, const mont_t& b)     //// |a|*|b|
        {
            size_t i = 0;
            uint32_t odd[2*n-2];

            mul_n(even, &a[0], b[0]);
            mul_n(odd,  &a[1], b[0]);
            ++i; mad_row(&even[i+1], &odd[i-1], &a[0], b[i]);

            #pragma unroll
            while (i < n-2) {
                ++i; mad_row(&odd[i],    &even[i],  &a[0], b[i]);
                ++i; mad_row(&even[i+1], &odd[i-1], &a[0], b[i]);
            }

            // merge |even| and |odd|
            cadd_n(&even[1], &odd[0], 2*n-2);
            asm("addc.u32 %0, %0, 0;" : "+r"(even[2*n-1]));
        }

    private:
        static inline void qad_row(uint32_t* odd, uint32_t* even,
                                   const uint32_t* a, uint32_t bi, size_t n)
        {
            cmad_n(odd, a, bi, n-2);
            asm("madc.lo.cc.u32 %0, %2, %3, 0; madc.hi.u32 %1, %2, %3, 0;"
                : "=r"(odd[n-2]), "=r"(odd[n-1])
                : "r"(a[n-2]), "r"(bi));

            cmad_n(even, a+1, bi, n-2);
            asm("addc.u32 %0, %0, 0;" : "+r"(odd[n-1]));
        }

    public:
        inline wide_t(const mont_t& a)                      //// |a|**2
        {
            size_t i = 0, j;
            uint32_t odd[2*n-2];

            // perform |a[i]|*|a[j]| for all j>i
            mul_n(even+2, &a[2], a[0], n-2);
            mul_n(odd,    &a[1], a[0], n);

            #pragma unroll
            while (i < n-4) {
                ++i; mad_row(&even[2*i+2], &odd[2*i], &a[i+1], a[i], n-i-1);
                ++i; qad_row(&odd[2*i], &even[2*i+2], &a[i+1], a[i], n-i);
            }

            asm("mul.lo.u32 %0, %2, %3; mul.hi.u32 %1, %2, %3;"
                : "=r"(even[2*n-4]), "=r"(even[2*n-3])
                : "r"(a[n-1]), "r"(a[n-3]));
            asm("mad.lo.cc.u32 %0, %2, %3, %0; madc.hi.cc.u32 %1, %2, %3, %1;"
                : "+r"(odd[2*n-6]), "+r"(odd[2*n-5])
                : "r"(a[n-2]), "r"(a[n-3]));
            asm("addc.u32 %0, %0, 0;" : "+r"(even[2*n-3]));

            asm("mul.lo.u32 %0, %2, %3; mul.hi.u32 %1, %2, %3;"
                : "=r"(odd[2*n-4]), "=r"(odd[2*n-3])
                : "r"(a[n-1]), "r"(a[n-2]));

            // merge |even[2:]| and |odd[1:]|
            cadd_n(&even[2], &odd[1], 2*n-4);
            asm("addc.u32 %0, %1, 0;" : "=r"(even[2*n-2]) : "r"(odd[2*n-3]));

            // double |even|
            even[0] = 0;
            asm("add.cc.u32 %0, %1, %1;" : "=r"(even[1]) : "r"(odd[0]));
            for (j = 2; j < 2*n-1; j++)
                asm("addc.cc.u32 %0, %0, %0;" : "+r"(even[j]));
            asm("addc.u32 %0, 0, 0;" : "=r"(even[j]));

            // accumulate "diagonal" |a[i]|*|a[i]| product
            i = 0;
            asm("mad.lo.cc.u32 %0, %2, %2, %0; madc.hi.cc.u32 %1, %2, %2, %1;"
                : "+r"(even[2*i]), "+r"(even[2*i+1])
                : "r"(a[i]));
            for (++i; i < n; i++)
                asm("madc.lo.cc.u32 %0, %2, %2, %0; madc.hi.cc.u32 %1, %2, %2, %1;"
                    : "+r"(even[2*i]), "+r"(even[2*i+1])
                    : "r"(a[i]));
        }
    };

private:
    inline operator const uint32_t*() const             { return even;    }
    inline operator uint32_t*()                         { return even;    }

public:
    inline uint32_t& operator[](size_t i)               { return even[i]; }
    inline const uint32_t& operator[](size_t i) const   { return even[i]; }
    inline constexpr size_t len() const                 { return n;       }

    inline mont_t() {}

    inline mont_t& operator+=(const mont_t& b)
    {
        cadd_n(&even[0], &b[0]);
        final_subc();
        return *this;
    }
    friend inline mont_t operator+(mont_t a, const mont_t& b)
    {   return a += b;   }

    inline mont_t& operator<<=(unsigned l)
    {
        while (l--) {
            asm("add.cc.u32 %0, %0, %0;" : "+r"(even[0]));
            for (size_t i = 1; i < n; i++)
                asm("addc.cc.u32 %0, %0, %0;" : "+r"(even[i]));
            final_subc();
        }

        return *this;
    }
    friend inline mont_t operator<<(mont_t a, unsigned l)
    {   return a <<= l;   }

    inline mont_t& operator-=(const mont_t& b)
    {
        size_t i;
        uint32_t tmp[n], borrow;

        asm("sub.cc.u32 %0, %0, %1;" : "+r"(even[0]) : "r"(b[0]));
        for (i = 1; i < n; i++)
            asm("subc.cc.u32 %0, %0, %1;" : "+r"(even[i]) : "r"(b[i]));
        asm("subc.u32 %0, 0, 0;" : "=r"(borrow));

        asm("add.cc.u32 %0, %1, %2;" : "=r"(tmp[0]) : "r"(even[0]), "r"(MOD[0]));
        for (i = 1; i < n-1; i++)
            asm("addc.cc.u32 %0, %1, %2;" : "=r"(tmp[i]) : "r"(even[i]), "r"(MOD[i]));
        asm("addc.u32 %0, %1, %2;" : "=r"(tmp[i]) : "r"(even[i]), "r"(MOD[i]));

        asm("{ .reg.pred %top; setp.ne.u32 %top, %0, 0;" :: "r"(borrow));
        for (i = 0; i < n; i++)
            asm("@%top mov.b32 %0, %1;" : "+r"(even[i]) : "r"(tmp[i]));
        asm("}");

        return *this;
    }
    friend inline mont_t operator-(mont_t a, const mont_t& b)
    {   return a -= b;   }

    inline mont_t& cneg(bool flag)
    {
        size_t i;
        uint32_t tmp[n], is_zero = even[0];
        asm("{ .reg.pred %flag; setp.ne.u32 %flag, %0, 0;" :: "r"((int)flag));

        asm("sub.cc.u32 %0, %1, %2;" : "=r"(tmp[0]) : "r"(MOD[0]), "r"(even[0]));
        for (i = 1; i < n; i++) {
            asm("subc.cc.u32 %0, %1, %2;" : "=r"(tmp[i]) : "r"(MOD[i]), "r"(even[i]));
            asm("or.b32 %0, %0, %1;" : "+r"(is_zero) : "r"(even[i]));
        }

        asm("@%flag setp.ne.u32 %flag, %0, 0;" :: "r"(is_zero));

        for (i = 0; i < n; i++)
            asm("@%flag mov.b32 %0, %1;" : "+r"(even[i]) : "r"(tmp[i]));

        asm("}");
        return *this;
    }
    static inline mont_t cneg(mont_t a, bool flag)
    {   return a.cneg(flag);   }

private:
    static inline void madc_n_rshift(uint32_t* odd, const uint32_t *a, uint32_t bi)
    {
        for (size_t j = 0; j < n-2; j += 2)
            asm("madc.lo.cc.u32 %0, %2, %3, %4; madc.hi.cc.u32 %1, %2, %3, %5;"
                : "=r"(odd[j]), "=r"(odd[j+1])
                : "r"(a[j]), "r"(bi), "r"(odd[j+2]), "r"(odd[j+3]));
        asm("madc.lo.cc.u32 %0, %2, %3, 0; madc.hi.u32 %1, %2, %3, 0;"
            : "=r"(odd[n-2]), "=r"(odd[n-1])
            : "r"(a[n-2]), "r"(bi));
    }

    static inline void mad_n_redc(uint32_t *even, uint32_t* odd,
                                  const uint32_t *a, uint32_t bi, bool first=false)
    {
        if (first) {
            mul_n(odd, a+1, bi);
            mul_n(even, a,  bi);
        } else {
            asm("add.cc.u32 %0, %0, %1;" : "+r"(even[0]) : "r"(odd[1]));
            madc_n_rshift(odd, a+1, bi);
            cmad_n(even, a, bi);
            asm("addc.u32 %0, %0, 0;" : "+r"(odd[n-1]));
        }

        uint32_t mi = even[0] * M0;

        cmad_n(odd, MOD+1, mi);
        cmad_n(even, MOD,  mi);
        asm("addc.u32 %0, %0, 0;" : "+r"(odd[n-1]));
    }

public:
    friend inline mont_t operator*(const mont_t& a, const mont_t& b)
    {
        if (N%32 == 0) {
            return wide_t{a, b};
        } else {
            mont_t even, odd;

            #pragma unroll
            for (size_t i = 0; i < n; i += 2) {
                mad_n_redc(&even[0], &odd[0], &a[0], b[i], i==0);
                mad_n_redc(&odd[0], &even[0], &a[0], b[i+1]);
            }

            // merge |even| and |odd|
            cadd_n(&even[0], &odd[1], n-1);
            asm("addc.u32 %0, %0, 0;" : "+r"(even[n-1]));

            even.final_sub(0, &odd[0]);

            return even;
        }
    }
    inline mont_t& operator*=(const mont_t& a)
    {   return *this = *this * a;   }

    inline mont_t& sqr()
    {   return *this = wide_t{*this};   }

    // raise to a constant power, e.g. x^7, to be unrolled at compile time
    inline mont_t& operator^=(int p)
    {   return pow_byref(*this, p);   }
    friend inline mont_t operator^(mont_t a, int p)
    {   return p == 2 ? (mont_t)wide_t{a} : a ^= p;   }

    static inline const mont_t& one()
    {   return *reinterpret_cast<const mont_t*>(ONE);   }

    static inline mont_t one(int or_zero)
    {
        mont_t ret;
        asm("{ .reg.pred %or_zero;");
        asm("setp.ne.s32 %or_zero, %0, 0;" : : "r"(or_zero));
        for (size_t i = 0; i < n; i++)
            asm("selp.u32 %0, 0, %1, %or_zero;" : "=r"(ret[i]) : "r"(ONE[i]));
        asm("}");
        return ret;
    }


    inline bool is_zero() const
    {
        uint32_t is_zero = even[0] | even[1];

        for (size_t i = 2; i < n; i += 2)
            is_zero |= even[i] | even[i+1];

        return is_zero == 0;
    }

    inline bool is_zero(const mont_t& a) const
    {
        uint32_t is_zero = even[0] | a[0];

        for (size_t i = 1; i < n; i++)
            is_zero |= even[i] | a[i];

        return is_zero == 0;
    }

    inline void zero()
    {
        if (n%4 == 0) {
            uint4* p = (uint4*)even;
            for (size_t i=0; i<sizeof(even)/sizeof(*p); i++)
                p[i] = uint4{0, 0, 0, 0};
        } else {
            uint64_t* p = (uint64_t*)even;
            for (size_t i=0; i<sizeof(even)/sizeof(uint64_t); i++)
                p[i] = 0;
        }
    }

    friend inline mont_t czero(const mont_t& a, int set_z)
    {
        mont_t ret;
        asm("{ .reg.pred %set_z;");
        asm("setp.ne.s32 %set_z, %0, 0;" : : "r"(set_z));
        for (size_t i = 0; i < n; i++)
            asm("selp.u32 %0, 0, %1, %set_z;" : "=r"(ret[i]) : "r"(a[i]));
        asm("}");
        return ret;
    }

    static inline mont_t csel(const mont_t& a, const mont_t& b, int sel_a)
    {
        mont_t ret;
        asm("{ .reg.pred %sel_a;");
        asm("setp.ne.s32 %sel_a, %0, 0;" : : "r"(sel_a));
        for (size_t i = 0; i < n; i++)
            asm("selp.u32 %0, %1, %2, %sel_a;" : "=r"(ret[i]) : "r"(a[i]), "r"(b[i]));
        asm("}");
        return ret;
    }

private:
    static inline void mul_by_1_row(uint32_t* even, uint32_t* odd, bool first=false)
    {
        uint32_t mi;

        if (first) {
            mi = even[0] * M0;
            mul_n(odd, MOD+1, mi);
            cmad_n(even, MOD,  mi);
            asm("addc.u32 %0, %0, 0;" : "+r"(odd[n-1]));
        } else {
            asm("add.cc.u32 %0, %0, %1;" : "+r"(even[0]) : "r"(odd[1]));
            mi = even[0] * M0;
            madc_n_rshift(odd, MOD+1, mi);
            cmad_n(even, MOD, mi);
            asm("addc.u32 %0, %0, 0;" : "+r"(odd[n-1]));
        }
    }
    inline void mul_by_1()
    {
        mont_t odd;

        #pragma unroll
        for (size_t i = 0; i < n; i += 2) {
            mul_by_1_row(&even[0], &odd[0], i==0);
            mul_by_1_row(&odd[0], &even[0]);
        }

        cadd_n(&even[0], &odd[1], n-1);
        asm("addc.u32 %0, %0, 0;" : "+r"(even[n-1]));
    }

    inline void final_sub(uint32_t carry, uint32_t* tmp)
    {
        size_t i;
        asm("{ .reg.pred %top;");

        asm("sub.cc.u32 %0, %1, %2;" : "=r"(tmp[0]) : "r"(even[0]), "r"(MOD[0]));
        for (i = 1; i < n; i++)
            asm("subc.cc.u32 %0, %1, %2;" : "=r"(tmp[i]) : "r"(even[i]), "r"(MOD[i]));
        if (N%32 == 0)
            asm("subc.u32 %0, %0, 0; setp.eq.u32 %top, %0, 0;" : "+r"(carry));
        else
            asm("subc.u32 %0, 0, 0; setp.eq.u32 %top, %0, 0;" : "=r"(carry));

        for (i = 0; i < n; i++)
            asm("@%top mov.b32 %0, %1;" : "+r"(even[i]) : "r"(tmp[i]));

        asm("}");
    }

    inline void final_subc()
    {
        uint32_t carry, tmp[n];

        asm("addc.u32 %0, 0, 0;" : "=r"(carry));

        asm("sub.cc.u32 %0, %1, %2;" : "=r"(tmp[0]) : "r"(even[0]), "r"(MOD[0]));
        for (size_t i = 1; i < n; i++)
            asm("subc.cc.u32 %0, %1, %2;" : "=r"(tmp[i]) : "r"(even[i]), "r"(MOD[i]));
        asm("subc.u32 %0, %0, 0;" : "+r"(carry));

        asm("{ .reg.pred %top;");
        asm("setp.eq.u32 %top, %0, 0;" :: "r"(carry));
        for (size_t i = 0; i < n; i++)
            asm("@%top mov.b32 %0, %1;" : "+r"(even[i]) : "r"(tmp[i]));
        asm("}");
    }
};

// --- ff/mont_t.cuh lines 1219-1220
# undef inline

// --- ff/bls12-381.hpp lines 62-71: fp_t (device side)
typedef mont_t<381, device::BLS12_381_P, device::BLS12_381_M0,
                    device::BLS12_381_RR, device::BLS12_381_one,
                    device::BLS12_381_Px8> fp_mont;
struct fp_t : public fp_mont {
    using mem_t = fp_t;
    __device__ __forceinline__ fp_t() {}
    __device__ __forceinline__ fp_t(const fp_mont& a) : fp_mont(a) {}
    template<typename... Ts> constexpr fp_t(Ts... a)  : fp_mont{a...} {}
};

// --- ec/affine_t.hpp lines 17-69: Affine_t<fp_t, fp_t, nullptr> (device side)
class xyzz_t;
class Affine_t {
friend class xyzz_t;

    fp_t X, Y;

public:
    inline __host__ __device__ Affine_t() {}
    inline __host__ __device__ Affine_t(const fp_t& x, const fp_t& y) :
                                                     X(x),             Y(y) {}

    inline __device__ bool is_inf() const
    {   return (bool)(X.is_zero(Y));   }
    inline __host__ __device__ void cneg(bool neg) { Y.cneg(neg); }

    inline __host__ __device__ operator xyzz_t() const;

    class mem_t {
        fp_t X, Y;

    public:
        inline __device__ operator Affine_t() const
        {
            Affine_t p;
            p.X = X;
            p.Y = Y;
            return p;
        }
    };
};

// --- ec/xyzz_t.hpp lines 14-108 and 344-542: xyzz_t<fp_t, fp_t, nullptr> (device side)
class xyzz_t {
    fp_t X, Y, ZZZ, ZZ;
    static constexpr const fp_t* a4 = nullptr;

public:
    static const unsigned int degree = fp_t::degree;

    xyzz_t() = default;
    inline __host__ __device__ xyzz_t(const fp_t& x, const fp_t& y, bool is_inf) :
                                                   X(x),             Y(y),
                                                   ZZZ(fp_t::one(is_inf)),
                                                   ZZ(ZZZ) {}

    class mem_t { friend class xyzz_t;
        fp_t X, Y, ZZZ, ZZ;

    public:
        inline __device__ operator xyzz_t() const
        {
            xyzz_t p;
            p.X   = X;
            p.Y   = Y;
            p.ZZZ = ZZZ;
            p.ZZ  = ZZ;
            return p;
        }
        inline __device__ mem_t& operator=(const xyzz_t& p)
        {
            X   = p.X;
            Y   = p.Y;
            ZZZ = p.ZZZ;
            ZZ  = p.ZZ;
            return *this;
        }
        inline __device__ void inf() { ZZZ.zero(); ZZ.zero(); }
    };

    inline __host__ __device__ xyzz_t& operator=(const Affine_t& a)
    {
        X = a.X;
        Y = a.Y;
        ZZZ = ZZ = fp_t::one(a.is_inf());
        return *this;
    }

    inline __device__ bool is_inf() const
    {   return (bool)(ZZZ.is_zero(ZZ));   }
    inline __host__ __device__ void inf()          { ZZZ.zero(); ZZ.zero(); }
    inline __host__ __device__ void cneg(bool neg) { ZZZ.cneg(neg); }


    /*
     * http://hyperelliptic.org/EFD/g1p/auto-shortw-xyzz.html#addition-madd-2008-s
     * http://hyperelliptic.org/EFD/g1p/auto-shortw-xyzz.html#doubling-mdbl-2008-s-1
     * with twists to handle even subtractions and either input at infinity.
     * Addition costs 8M+2S, while conditional doubling - 2M+4M+3S.
     */
    __host__ __device__ void add(const Affine_t& p2, bool subtract = false)
    {
        xyzz_t p31 = *this;

        if (p2.is_inf()) {
            return;
        } else if (p31.is_inf()) {
            p31 = p2;
            p31.ZZZ.cneg(subtract);
        } else {
            fp_t P, R;

            R = p2.Y * p31.ZZZ;         /* S2 = Y2*ZZZ1 */
            R.cneg(subtract);
            R -= p31.Y;                 /* R = S2-Y1 */
            P = p2.X * p31.ZZ;          /* U2 = X2*ZZ1 */
            P -= p31.X;                 /* P = U2-X1 */

            if (!P.is_zero()) {         /* X1!=X2 */
                fp_t PP;             /* add |p2| to |p1| */

                PP = P^2;               /* PP = P^2 */
#define PPP P
                PPP = P * PP;           /* PPP = P*PP */
                p31.ZZ *= PP;           /* ZZ3 = ZZ1*PP */
                p31.ZZZ *= PPP;         /* ZZZ3 = ZZZ1*PPP */
#define Q PP
                Q = PP * p31.X;         /* Q = X1*PP */
                p31.X = R^2;            /* R^2 */
                p31.X -= PPP;           /* R^2-PPP */
                p31.X -= Q;
                p31.X -= Q;             /* X3 = R^2-PPP-2*Q */
                Q -= p31.X;
                Q *= R;                 /* R*(Q-X3) */
                p31.Y *= PPP;           /* Y1*PPP */
                p31.Y = Q - p31.Y;      /* Y3 = R*(Q-X3)-Y1*PPP */
#undef Q
#undef PPP
            } else if (R.is_zero()) {   /* X1==X2 && Y1==Y2 */
                fp_t M;              /* double |p2| */

#define U P
                U = p2.Y + p2.Y;        /* U = 2*Y1 */
                p31.ZZ = U^2;           /* [ZZ3 =] V = U^2 */
                p31.ZZZ = p31.ZZ * U;   /* [ZZZ3 =] W = U*V */
#define S R
                S = p2.X * p31.ZZ;      /* S = X1*V */
                M = p2.X^2;
                M = M + M + M;          /* M = 3*X1^2[+a] */
                if (a4 != nullptr) {
                    M += (U = *a4);
                }
                p31.X = M^2;
                p31.X -= S;
                p31.X -= S;             /* X3 = M^2-2*S */
                p31.Y = p31.ZZZ * p2.Y; /* W*Y1 */
                S -= p31.X;
                S *= M;                 /* M*(S-X3) */
                p31.Y = S - p31.Y;      /* Y3 = M*(S-X3)-W*Y1 */
#undef S
#undef U
                p31.ZZZ.cneg(subtract);
            } else {                    /* X1==X2 && Y1==-Y2 */
                p31.inf();              /* set |p3| to infinity */
            }
        }
        *this = p31;
    }

    __device__ void uadd(const Affine_t& p2, bool subtract = false)
    {

        if (p2.is_inf()) {
            return;
        } else if (is_inf()) {
            X = p2.X;
            Y = p2.Y;
            ZZ = ZZZ = fp_t::one();
            ZZZ.cneg(subtract);
            return;
        }

        xyzz_t p31 = *this;

        fp_t A, B, R, PP, PPP;
        int pc = -1;
        bool done = false, dbl = false, inf = false;

        A = p2.Y;
        B = p31.ZZZ;
        #pragma unroll 1
        do {
            A = A * B;
            switch (++pc) {
            case 0:                     /* S2 = Y2*ZZZ1 */
                A.cneg(subtract);
                R = A - p31.Y;          /* R = S2-Y1 */
                A = p2.X;
                B = p31.ZZ;
                break;
            case 1:                     /* U2 = X2*ZZ1 */
                A -= p31.X;             /* P = U2-X1 */
                inf = A.is_zero();      /* X1==X2, not add |p2| to |p1| */
                dbl = R.is_zero() & inf;
                if (dbl) {              /* X1==X2 && Y1==Y2, double |p2| */
                    A = p2.Y<<1;        /* U = 2*Y1 */
                    inf = false;        /* don't set |p3| to infinity */
                }
                B = A;
                break;
            case 2:
                PP = A;                 /* PP = P^2 */
                break;
            case 3:
                PPP = A;                /* PPP = P*PP */
                B = czero(p31.ZZZ, inf);
                break;
            case 4:
                p31.ZZZ = fp_t::csel(PPP, A, dbl);   /* ZZZ3 = ZZZ1*PPP */
                A = fp_t::csel(p2.Y, p31.Y, dbl);
                B = PPP;
                break;
            case 5:
                p31.Y = A;              /* Y1*PPP */
                A = czero(p31.ZZ, inf);
                B = PP;
                break;
            case 6:
                p31.ZZ = fp_t::csel(PP, A, dbl);     /* ZZ3 = ZZ1*PP */
                A = fp_t::csel(p2.X, p31.X, dbl);
                break;
            case 7:
                B = R;
#define Q R
                Q = A;                  /* Q = X1*PP */
                A = B;
                break;
            case 8:                     /* R^2 */
                p31.X = A - PPP;        /* R^2-PPP */
                p31.X -= Q;
                p31.X -= Q;             /* X3 = R^2-PPP-2*Q */
                A = Q - p31.X;
                break;
            case 9:                     /* R*(Q-X3) */
                //p31.Y = A - p31.Y;    /* Y3 = R*(Q-X3)-Y1*PPP */
                if (dbl) {
                    //p31.ZZ = PP;      /* [ZZ3 =] V = U^2 */
                    //p31.ZZZ = PPP;    /* [ZZZ3 =] W = U*V */
                    A = p2.X;
                    B = p2.X;
                } else {
                    done = true;
                }
                break;
#undef Q
            /*** double |p2|, V*X1, W*Y1, ZZ3 and ZZZ3 are already calculated ***/
#define S R
            case 10:                    /* X1^2 */
                A += A<<1;              /* M = 3*X1^2[+a] */
                if (a4 != nullptr)
                    A += (B = *a4);
                B = A;
                break;
            case 11:                    /* M^2 */
                p31.X = A - S - S;      /* X3 = M^2-2*S */
                A = S - p31.X;
                break;
            case 12:                    /* M*(S-X3) */
                //p31.Y = A - p31.Y;    /* Y3 = M*(S-X3)-W*Y1 */
                p31.ZZZ.cneg(subtract);
                done = true;
                break;
#undef S
            }
        } while (!done);
        p31.Y = A - p31.Y;              /* Y3 = R*(Q-X3)-Y1*PPP */

        *this = p31;
    }
};

// --- ec/affine_t.hpp lines 39-41: Affine_t::operator point_t() for point_t = xyzz_t
inline __host__ __device__ Affine_t::operator xyzz_t() const
{   return xyzz_t{ X, Y, is_inf() };   }

// --- msm/pippenger.cuh lines 122-142 (__CUDA_ARCH__ >= 800) and 135-142 (defaults)
#  define LARGE_L1_CODE_CACHE 1
#  define ACCUMULATE_NTHREADS 384
# define MSM_NSTREAMS 8

// --- msm/pippenger.cuh lines 145-223: accumulate<bucket_t, affine_h>
__launch_bounds__(ACCUMULATE_NTHREADS) __global__
void accumulate(xyzz_t::mem_t buckets_in[],
                /*const*/ Affine_t::mem_t points_[], const vec2d_t<uint32_t> digits,
                const vec2d_t<uint32_t> histogram)
{
    const uint32_t nwins = 26;
    uint32_t wbits = 10;
    const uint32_t sid = 0;

    vec2d_t<xyzz_t::mem_t> buckets{buckets_in, 1U<<--wbits};
    const Affine_t::mem_t* points = points_;

    static __device__ uint32_t streams[MSM_NSTREAMS];
    uint32_t& current = streams[sid % MSM_NSTREAMS];
    uint32_t laneid;
    asm("mov.u32 %0, %laneid;" : "=r"(laneid));
    const uint32_t degree = xyzz_t::degree;
    const uint32_t warp_sz = WARP_SZ / degree;
    const uint32_t lane_id = laneid / degree;

    uint32_t x, y;
    __shared__ uint32_t xchg;

    if (threadIdx.x == 0)
        xchg = atomicAdd(&current, blockDim.x/degree);
    __syncthreads();
    x = xchg + threadIdx.x/degree;

    while (x < (nwins << wbits)) {
        y = x >> wbits;
        x &= (1U << wbits) - 1;
        const uint32_t* h = &histogram[y][x];

        uint32_t idx, len = h[0];

        asm("{ .reg.pred %did;"
            "  shfl.sync.up.b32 %0|%did, %1, %2, 0, 0xffffffff;"
            "  @!%did mov.b32 %0, 0;"
            "}" : "=r"(idx) : "r"(len), "r"(degree));

        if (lane_id == 0 && x != 0)
            idx = h[-1];

        if ((len -= idx) && !(x == 0 && y == 0)) {
            const uint32_t* digs_ptr = &digits[y][idx];
            uint32_t digit = *digs_ptr++;

            Affine_t p = points[digit & 0x7fffffff];
            xyzz_t bucket = p;
            bucket.cneg(digit >> 31);

            while (--len) {
                digit = *digs_ptr++;
                p = points[digit & 0x7fffffff];
                if (sizeof(bucket) <= 128 || LARGE_L1_CODE_CACHE)
                    bucket.add(p, digit >> 31);
                else
                    bucket.uadd(p, digit >> 31);
            }

            buckets[y][x] = bucket;
        } else {
            buckets[y][x].inf();
        }

        x = laneid == 0 ? atomicAdd(&current, warp_sz) : 0;
        x = __shfl_sync(0xffffffff, x, 0) + lane_id;
    }

    cooperative_groups::this_grid().sync();

    if (threadIdx.x + blockIdx.x == 0)
        current = 0;
}

#undef asm
