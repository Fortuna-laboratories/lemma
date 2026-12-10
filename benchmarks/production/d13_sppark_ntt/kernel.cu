// sppark ntt/kernels/ct_mixed_radix_narrow.cu @ 08033103c14ff3c742e710b9463dde42acc0f058,
// lines 5-187 (_CT_NTT), as launched by CT_launcher::step (lines 204-238) from NTT::CT_NTT
// (ntt/ntt.cuh lines 100-128) for NTT::Base(..., order = RN, direction = forward, type = standard)
// (ntt/ntt.cuh lines 161-230), instantiated for
//   FEATURE_BABY_BEAR (fr_t = bb31_t, the 31-bit Baby Bear field in 32-bit Montgomery form;
//   ct_mixed_radix_narrow.cu is only compiled for FEATURE_BABY_BEAR / FEATURE_GOLDILOCKS,
//   ntt/kernels.cu lines 288-294), MAX_LG_DOMAIN_SIZE = 27 (parameters.cuh default for Baby Bear),
//   lg_domain_size = 7: CT_NTT takes the `lg_domain_size <= 10` branch, one step(7):
//   stage = 0, iterations = 7, radix = 7, num_threads = 64, block_size = 64, num_blocks = 1,
//   Z_COUNT = 256/8/sizeof(bb31_t) = 8, num_blocks < Z_COUNT  ->  _CT_NTT<1> (z_count = 1,
//   coalesced = false) <<<1, 64, shared_sz = sizeof(fr_t) << 6 = 256 bytes>>>.
// CUDA device build with nvcc >= 11 (__NVCC__, __CUDACC__, __GNUC__ defined; __HIPCC__ not).
// Helpers inlined from the same commit (see NOTES.md for files, line ranges and every change):
//   ntt/parameters.cuh   MAX_LG_DOMAIN_SIZE, index_t, LG_WINDOW_SIZE, WINDOW_SIZE, WINDOW_NUM
//                        (Baby Bear branches), bit_rev<unsigned int>, get_intermediate_roots<bb31_t>
//   ntt/ntt.cuh          noop() (the __NVCC__ definition)
//   ff/mont32_t.cuh      mont32_t<31, 0x78000001, 0x77ffffff, 0x45dddde3, 0x0ffffffe>, the members
//                        this kernel uses (template parameters as static constants)
//   ff/baby_bear.hpp     bb31_base, bb31_t (constructors), typedef bb31_t fr_t
// Scalar kernel arguments become const locals with the values CT_launcher passes for these shapes:
//   lg_domain_size = 7, stage = 0, iterations = 7, is_intt = false,
//   d_domain_size_inverse = domain_size_inverse[7] = fr_t(0x02000000u) (ntt/parameters/baby_bear.h).
//
// Upstream launch: _CT_NTT<1><<<1, 64, 256, stream>>>(d_inout, 7, 0, 7, partial_twiddles,
//   plus_one_twiddles, inner_twiddles, false, domain_size_inverse[7]).
// The `// lemma: launch` grammar has no dynamic shared memory: the 256 bytes behind
// `extern __shared__ fr_t shared_exchange[]` are not stated (see NOTES.md, blockers).
// d_inout is transformed IN PLACE (read, then overwritten): it is bound to the spec input `x`, and
// `// lemma: update ret x` states that the output `ret` is x's own memory after the launch.
// partial_twiddles (WINDOW_NUM x WINDOW_SIZE = 5 x 64) and plus_one_twiddles
// ((MAX_LG_DOMAIN_SIZE - 15) x 1024 = 12 x 1024) are NTTParameters tables the kernel only reads
// when stage != 0 (resp. z_count > 1); they are not inputs of the spec.
//
// lemma: shape x 128
// lemma: shape ret 128
// lemma: shape inner_twiddles 512
// lemma: shape partial_twiddles 5 64
// lemma: shape plus_one_twiddles 12 1024
// lemma: update ret x
// lemma: launch _CT_NTT grid 1 block 64

// Port scaffolding (NOTES.md, NVRTC): no host headers; uint32_t is a typedef (size_t is built in). NVRTC
// spells the inline assembly keywords asm and volatile; ff/mont32_t.cuh's `# define asm __asm__ __volatile__`
// (below, upstream) needs the GCC spellings, so the two macros rename them.
typedef unsigned int uint32_t;
#define __asm__ asm
#define __volatile__ volatile

// --- ntt/ntt.cuh lines 15-16 (__NVCC__ branch)
# define noop()

// --- ntt/parameters.cuh lines 11-18 (FEATURE_BABY_BEAR branch)
#  define MAX_LG_DOMAIN_SIZE 27

// --- ntt/parameters.cuh lines 21-25 (MAX_LG_DOMAIN_SIZE <= 32)
typedef unsigned int index_t;

// --- ntt/parameters.cuh lines 27-47 (FEATURE_BABY_BEAR branch; LG_WINDOW_SIZE = 6, not < 6)
# define LG_WINDOW_SIZE ((MAX_LG_DOMAIN_SIZE + 4) / 5)

#define WINDOW_SIZE (1 << LG_WINDOW_SIZE)
#define WINDOW_NUM ((MAX_LG_DOMAIN_SIZE + LG_WINDOW_SIZE - 1) / LG_WINDOW_SIZE)

// --- ff/mont32_t.cuh lines 12-17 (__GNUC__ is defined)
# define inline __device__ __forceinline__
#  define asm __asm__ __volatile__

// --- ff/mont32_t.cuh lines 19-425: mont32_t<N = 31, MOD = 0x78000001, M0 = 0x77ffffff,
//     RR = 0x45dddde3, ONE = 0x0ffffffe> (ff/baby_bear.hpp line 19), the members used here.
class mont32_t {
    static const size_t N = 31;
    static const uint32_t MOD = 0x78000001;
    static const uint32_t M0 = 0x77ffffff;
    static const uint32_t RR = 0x45dddde3;
    static const uint32_t ONE = 0x0ffffffe;

protected:
    uint32_t val;

public:
    inline mont32_t() {}
    __host__ __device__ constexpr mont32_t(uint32_t a)  : val(a) {}

    inline mont32_t& operator+=(const mont32_t b)
    {
        val += b.val;
        if (N == 32) {
            if (val < b.val || val >= MOD)  val -= MOD;
        } else {
            if (val >= MOD)                 val -= MOD;
        }

        return *this;
    }
    friend inline mont32_t operator+(mont32_t a, const mont32_t b)
    {   return a += b;   }

    inline mont32_t& operator-=(const mont32_t b)
    {
        asm("{");
        asm(".reg.pred %brw;");
        asm("setp.lt.u32 %brw, %0, %1;" :: "r"(val), "r"(b.val));
        asm("sub.u32 %0, %0, %1;"       : "+r"(val) : "r"(b.val));
        asm("@%brw add.u32 %0, %0, %1;" : "+r"(val) : "r"(MOD));
        asm("}");

        return *this;
    }
    friend inline mont32_t operator-(mont32_t a, const mont32_t b)
    {   return a -= b;   }

    static inline mont32_t csel(const mont32_t a, const mont32_t b, int sel_a)
    {
        mont32_t ret;

        asm("{");
        asm(".reg.pred %sel_a;");
        asm("setp.ne.s32 %sel_a, %0, 0;" :: "r"(sel_a));
        asm("selp.u32 %0, %1, %2, %sel_a;" : "=r"(ret.val) : "r"(a.val), "r"(b.val));
        asm("}");

        return ret;
    }

private:
    static inline uint32_t final_sub(uint32_t val)
    {
        asm("{");
        asm(".reg.pred %p;");
        if (N == 32) {
            uint32_t carry;

            asm("addc.u32 %0, 0, 0;"            : "=r"(carry));
            asm("setp.lt.u32 %p, %0, %1;"       :: "r"(val), "r"(MOD));
            asm("@%p  setp.eq.u32 %p, %0, 0;"   :: "r"(carry));
            asm("@!%p sub.u32 %0, %0, %1;"      : "+r"(val) : "r"(MOD));
        } else {
            asm("setp.ge.u32 %p, %0, %1;" :: "r"(val), "r"(MOD));
            asm("@%p sub.u32 %0, %0, %1;" : "+r"(val) : "r"(MOD));
        }
        asm("}");

        return val;
    }

    inline mont32_t& mul(const mont32_t b)
    {
        uint32_t tmp[2], red;

        asm("mul.lo.u32 %0, %2, %3; mul.hi.u32 %1, %2, %3;"
            : "=r"(tmp[0]), "=r"(tmp[1])
            : "r"(val), "r"(b.val));
        asm("mul.lo.u32 %0, %1, %2;" : "=r"(red) : "r"(tmp[0]), "r"(M0));
        asm("mad.lo.cc.u32 %0, %2, %3, %0; madc.hi.cc.u32 %1, %2, %3, %1;"
            : "+r"(tmp[0]), "+r"(tmp[1])
            : "r"(red), "r"(MOD));

        val = final_sub(tmp[1]);

        return *this;
    }

public:
    friend inline mont32_t operator*(mont32_t a, const mont32_t b)
    {   return a.mul(b);   }
    inline mont32_t& operator*=(const mont32_t a)
    {   return mul(a);   }

    inline void shfl_bfly(uint32_t laneMask)
    {   val = __shfl_xor_sync(0xFFFFFFFF, val, laneMask);   }

# undef inline
# undef asm
};

// --- ff/baby_bear.hpp line 17
# define inline __device__ __forceinline__

// --- ff/baby_bear.hpp line 19
using bb31_base = mont32_t;

// --- ff/baby_bear.hpp lines 21-29, 68: bb31_t (constructors used here)
struct bb31_t : public bb31_base {
    using mem_t = bb31_t;

    inline bb31_t() {}
    inline bb31_t(const bb31_base& a) : bb31_base(a) {}
    __host__ __device__ constexpr bb31_t(uint32_t a) : bb31_base(a) {}
};

// --- ff/baby_bear.hpp line 668
# undef inline

// --- ff/baby_bear.hpp line 686
typedef bb31_t fr_t;

// --- ntt/parameters.cuh lines 75-83: bit_rev<unsigned int>
__device__ __forceinline__
unsigned int bit_rev(unsigned int i, unsigned int nbits)
{
    if (sizeof(i) == 4 || nbits <= 32)
        return __brev(i) >> (8*sizeof(unsigned int) - nbits);
    else
        return __brevll(i) >> (8*sizeof(unsigned long long) - nbits);
}

// --- ntt/parameters.cuh lines 123-143: get_intermediate_roots<bb31_t>
__device__ __forceinline__
void get_intermediate_roots(fr_t& root0, fr_t& root1,
                            index_t idx0, index_t idx1,
                            const fr_t (*roots)[WINDOW_SIZE])
{
    int win = (WINDOW_NUM - 1) * LG_WINDOW_SIZE;
    int off = (WINDOW_NUM - 1);
    index_t idxo = idx0 | idx1;
    index_t mask = ((index_t)1 << win) - 1;

    root0 = roots[off][idx0 >> win];
    root1 = roots[off][idx1 >> win];
    #pragma unroll 1
    while (off-- && (idxo & mask)) {
        fr_t t;
        win -= LG_WINDOW_SIZE;
        mask >>= LG_WINDOW_SIZE;
        root0 *= (t = roots[off][(idx0 >> win) % WINDOW_SIZE]);
        root1 *= (t = roots[off][(idx1 >> win) % WINDOW_SIZE]);
    }
}

// --- ntt/kernels/ct_mixed_radix_narrow.cu lines 5-187: _CT_NTT<1, false, bb31_t>
__launch_bounds__(768, 1) __global__
void _CT_NTT(fr_t* x,
             const fr_t (*partial_twiddles)[WINDOW_SIZE],
             const fr_t (*plus_one_twiddles)[1024],
             const fr_t* inner_twiddles)
{
    const int z_count = 1;
    const unsigned int lg_domain_size = 7;
    const unsigned int stage = 0;
    const unsigned int iterations = 7;
    const bool is_intt = false;
    const fr_t d_domain_size_inverse = fr_t(0x02000000u);

    __builtin_assume(lg_domain_size <= MAX_LG_DOMAIN_SIZE);
    __builtin_assume(iterations <= 10);
    __builtin_assume(stage <= lg_domain_size - iterations);
    extern __shared__ fr_t shared_exchange[];

    index_t tid = threadIdx.x + blockDim.x * (index_t)blockIdx.x;

    const index_t diff_mask = (1 << (iterations - 1)) - 1;
    const index_t inp_mask = ((index_t)1 << stage) - 1;
    const index_t out_mask = ((index_t)1 << (stage + iterations - 1)) - 1;

    const index_t tiz = (tid & ~diff_mask) * z_count + (tid & diff_mask);
    const index_t thread_ntt_pos = (tiz >> (iterations - 1)) & inp_mask;

    // rearrange |tiz|'s bits
    index_t idx0 = (tiz & ~out_mask) | ((tiz << stage) & out_mask);
    idx0 = idx0 * 2 + thread_ntt_pos;
    index_t idx1 = idx0 + ((index_t)1 << stage);

    fr_t r[2][z_count];

    {
        unsigned int z_shift = inp_mask==0 ? iterations : 0;
        #pragma unroll
        for (int z = 0; z < z_count; z++) {
            r[0][z] = x[idx0 + (z << z_shift)];
            r[1][z] = x[idx1 + (z << z_shift)];
        }
    }

    if (stage != 0) {
        unsigned int thread_ntt_idx = (tiz & diff_mask) * 2;
        unsigned int nbits = MAX_LG_DOMAIN_SIZE - stage;
        index_t idx0 = bit_rev(thread_ntt_idx, nbits);
        index_t root_idx0 = idx0 * thread_ntt_pos;
        index_t root_idx1 = root_idx0 + (thread_ntt_pos << (nbits - 1));

        fr_t first_root, second_root;
        get_intermediate_roots(first_root, second_root,
                               root_idx0, root_idx1, partial_twiddles);
        r[0][0] = r[0][0] * first_root;
        r[1][0] = r[1][0] * second_root;
    }

    {
        volatile auto prefetch = inner_twiddles[threadIdx.x];
        (void)prefetch;
    }

    #pragma unroll
    for (int z = 0; z < z_count; z++) {
        fr_t t = r[1][z];
        r[1][z] = r[0][z] - t;
        r[0][z] = r[0][z] + t;
    }
    noop();

    unsigned int rev_idx = bit_rev((unsigned int)threadIdx.x, iterations);

    #pragma unroll 1
    for (unsigned int s = 1; s < min(iterations, 6u); s++) {
        unsigned int laneMask = 1 << (s - 1);
        unsigned int rev_rank = rev_idx >> (iterations - s);
        bool pos = (rev_rank & 1) == 0;

        fr_t root = inner_twiddles[rev_rank];

        #pragma unroll
        for (int z = 0; z < z_count; z++) {
            fr_t t = fr_t::csel(r[1][z], r[0][z], pos);

            t.shfl_bfly(laneMask);

            r[0][z] = fr_t::csel(r[0][z], t, pos);
            r[1][z] = fr_t::csel(t, r[1][z], pos);

            t = root * r[1][z];
            r[1][z] = r[0][z] - t;
            r[0][z] = r[0][z] + t;
        }
        noop();
    }

    #pragma unroll 1
    for (unsigned int s = 6; s < iterations; s++) {
        unsigned int laneMask = 1 << (s - 1);
        unsigned int rev_rank = rev_idx >> (iterations - s);
        bool pos = (rev_rank & 1) == 0;

        fr_t root = inner_twiddles[rev_rank];

        fr_t (*xchg)[z_count] = reinterpret_cast<decltype(xchg)>(shared_exchange);

        #pragma unroll
        for (int z = 0; z < z_count; z++) {
            fr_t t = fr_t::csel(r[1][z], r[0][z], pos);
            xchg[threadIdx.x][z] = t;
        }

        __syncthreads();

        #pragma unroll
        for (int z = 0; z < z_count; z++) {
            fr_t t = xchg[threadIdx.x ^ laneMask][z];

            r[0][z] = fr_t::csel(r[0][z], t, pos);
            r[1][z] = fr_t::csel(t, r[1][z], pos);

            t = root * r[1][z];
            r[1][z] = r[0][z] - t;
            r[0][z] = t + r[0][z];
        }
        noop();

        __syncthreads();
    }

    if (is_intt && (stage + iterations) == lg_domain_size) {
        #pragma unroll
        for (int z = 0; z < z_count; z++) {
            r[0][z] = r[0][z] * d_domain_size_inverse;
            r[1][z] = r[1][z] * d_domain_size_inverse;
        }
    }

    // rotate "iterations" bits in indices
    index_t mask = (index_t)((1 << iterations) - 1) << stage;
    index_t rotw = idx0 & mask;
    rotw = (rotw >> 1) | (rotw << (iterations - 1));
    idx0 = (idx0 & ~mask) | (rotw & mask);
    rotw = idx1 & mask;
    rotw = (rotw >> 1) | (rotw << (iterations - 1));
    idx1 = (idx1 & ~mask) | (rotw & mask);

    {
        unsigned int z_shift = inp_mask==0 ? iterations : 0;
        #pragma unroll
        for (int z = 0; z < z_count; z++) {
            x[idx0 + (z << z_shift)] = r[0][z];
            x[idx1 + (z << z_shift)] = r[1][z];
        }
    }
}
