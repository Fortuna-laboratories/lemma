// OpenMM platforms/cuda/src/kernels/nonbonded.cu @ e724cf9a5d7188ed19529c9ce856001268af69d8, lines 1-524
// (computeNonbonded, lines 104-524), as assembled at run time by CudaNonbondedUtilities::createInteractionKernel
// (platforms/cuda/src/CudaNonbondedUtilities.cpp lines 545-723) with the interaction source of
// CommonCalcNonbondedForceKernel (platforms/common/src/CommonCalcNonbondedForce.cpp lines 240-276, 585-609:
// platforms/common/src/kernels/coulombLennardJones.cc), for one NonbondedForce (force index 0, prefix
// nonbonded0_), NonbondedMethod NoCutoff, Coulomb and Lennard-Jones (hasCoulomb, hasLJ), charges in posq.w
// (usePosqCharges), single precision (real = mixed = float), forces and energy (forceEnergyKernel), one context.
// Every macro the host splices in (COMPUTE_INTERACTION, LOAD_ATOM1_PARAMETERS, ...) is expanded exactly as the host
// builds it; #if/#ifdef resolved for this configuration. See NOTES.md for every change.
//
// System: N = 96 atoms (PADDED_NUM_ATOMS = 96, NUM_BLOCKS = 3 atom blocks of TILE_SIZE = 32), a chain whose
// exclusions (self + each bonded neighbour i, i+1) fall in 5 tiles (0,0) (1,0) (1,1) (2,1) (2,2); tile (2,0) has
// none and is computed by the second loop. 6 tiles in all.
//
// Buffers (spec names): posq [96] float4 (x, y, z, charge); sigmaEpsilon [96] float2; exclusions [5*32] unsigned
// int bit flags; exclusionTiles [5] int2; ret0 = forceBuffers [3*96] unsigned long long (fixed point, 2^32);
// ret1 = energyBuffer [1024] float (per-thread partial energies; the ret1 of the spec is the total, shape [1]).
// lemma: shape posq 96 4
// lemma: shape sigmaEpsilon 96 2
// lemma: shape exclusions 160
// lemma: shape exclusionTiles 5 2
// lemma: shape ret0 3 96
// lemma: shape ret1 1024
// lemma: launch computeNonbonded grid 4 block 256
//
// Upstream launch: CudaNonbondedUtilities::computeInteractions -> context.executeKernel(kernel, args,
// numForceThreadBlocks*forceThreadBlockSize, forceThreadBlockSize), numForceThreadBlocks = 4*multiprocessors,
// forceThreadBlockSize = 256 (compute capability >= 2.0); executeKernel launches grid min(4*SMs, numThreadBlocks)
// with numThreadBlocks = 6*SMs (4*SMs on cc 6.x). For a 1-SM device (e.g. Jetson Nano, cc 5.3): grid 4, block 256,
// no dynamic shared memory. Energy buffer length max(numThreadBlocks*64, 4*256) = 1024.

// ---------------------------------------------------------------------------------------------------
// Minimal declarations (NOT upstream code) so that clang can parse the kernel without the CUDA toolkit.
// Each is a CUDA built-in outside the Lemma prelude (a blocker).
// ---------------------------------------------------------------------------------------------------
struct float2 { float x, y; };
struct float3 { float x, y, z; };
struct int2 { int x, y; };
__device__ float2 make_float2(float, float);
__device__ float3 make_float3(float, float, float);
__device__ float4 make_float4(float, float, float, float);
__device__ float rsqrtf(float);
__device__ float floor(float);
__device__ float __shfl_sync(unsigned int mask, float var, int srcLane);
__device__ unsigned long long atomicAdd(unsigned long long* address, unsigned long long val);

// ---------------------------------------------------------------------------------------------------
// The defines CudaContext::createModule writes before the source (only those the kernel reads), with the values
// CudaNonbondedUtilities::createInteractionKernel gives them for this system.
// ---------------------------------------------------------------------------------------------------
#define FIRST_EXCLUSION_TILE 0
#define LAST_EXCLUSION_TILE 5
#define NUM_ATOMS 96
#define NUM_BLOCKS 3
#define NUM_TILES_WITH_EXCLUSIONS 5
#define PADDED_NUM_ATOMS 96
#define THREAD_BLOCK_SIZE 256
#define TILE_SIZE 32

// --- platforms/cuda/src/kernels/common.cu lines 36-38 (real = float)
__device__ inline long long realToFixedPoint(float x) {
    return static_cast<long long>(x * 0x100000000);
}

// --- platforms/cuda/src/kernels/vectorOps.cu lines 19-25 and 521-523 (the helpers this kernel calls)
inline __device__ float2 make_float2(float a) {
    return make_float2(a, a);
}

inline __device__ float3 make_float3(float a) {
    return make_float3(a, a, a);
}

inline __device__ void operator*=(float3& a, float b) {
    a.x *= b; a.y *= b; a.z *= b;
}

// --- platforms/cuda/src/kernels/nonbonded.cu (lines 1-6, then 42-524; the doc comment opens on line 42), assembled for this configuration
#define WARPS_PER_GROUP (THREAD_BLOCK_SIZE/TILE_SIZE)

//support for 64 bit shuffles
static __inline__ __device__ float real_shfl(float var, int srcLane) {
    return __shfl_sync(0xffffffff, var, srcLane);;
}

/**
 * Compute nonbonded interactions. The kernel is separated into two parts,
 * tiles with exclusions and tiles without exclusions. It relies heavily on 
 * implicit warp-level synchronization. A tile is defined by two atom blocks 
 * each of warpsize. Each warp computes a range of tiles.
 * 
 * Tiles with exclusions compute the entire set of interactions across
 * atom blocks, equal to warpsize*warpsize. In order to avoid access conflicts 
 * the forces are computed and accumulated diagonally in the manner shown below
 * where, suppose
 *
 * [a-h] comprise atom block 1, [i-p] comprise atom block 2
 *
 * 1 denotes the first set of calculations within the warp
 * 2 denotes the second set of calculations within the warp
 * ... etc.
 * 
 *        threads
 *     0 1 2 3 4 5 6 7
 *         atom1 
 * L    a b c d e f g h 
 * o  i 1 2 3 4 5 6 7 8
 * c  j 8 1 2 3 4 5 6 7
 * a  k 7 8 1 2 3 4 5 6
 * l  l 6 7 8 1 2 3 4 5
 * D  m 5 6 7 8 1 2 3 4 
 * a  n 4 5 6 7 8 1 2 3
 * t  o 3 4 5 6 7 8 1 2
 * a  p 2 3 4 5 6 7 8 1
 *
 * Tiles without exclusions read off directly from the neighbourlist interactingAtoms
 * and follows the same force accumulation method. If more there are more interactingTiles
 * than the size of the neighbourlist initially allocated, the neighbourlist is rebuilt
 * and the full tileset is computed. This should happen on the first step, and very rarely 
 * afterwards.
 *
 * On CUDA devices that support the shuffle intrinsic, on diagonal exclusion tiles use
 * __shfl to broadcast. For all other types of tiles __shfl is used to pass around the 
 * forces, positions, and parameters when computing the forces. 
 *
 * [out]ret0    - forces on each atom to eventually be accumulated
 * [out]ret1    - ret1 to eventually be accumulated
 * [in]posq             - x,y,z,charge 
 * [in]exclusions       - 1024-bit flags denoting atom-atom exclusions for each tile
 * [in]exclusionTiles   - x,y denotes the indices of tiles that have an exclusion
 * [in]startTileIndex   - index into first tile to be processed
 * [in]numTileIndices   - number of tiles this context is responsible for processing
 * [in]int tiles        - the atom block for each tile
 * [in]interactionCount - total number of tiles that have an interaction
 * [in]maxTiles         - stores the size of the neighbourlist in case it needs 
 *                      - to be expanded
 * [in]periodicBoxSize  - size of the Periodic Box, last dimension (w) not used
 * [in]invPeriodicBox   - inverse of the periodicBoxSize, pre-computed for speed
 * [in]blockCenter      - the center of each block in euclidean coordinates
 * [in]blockSize        - size of the each block, radiating from the center
 *                      - x is half the distance of total length
 *                      - y is half the distance of total width
 *                      - z is half the distance of total height
 *                      - w is not used
 * [in]interactingAtoms - a list of interactions within a given tile     
 *
 */
extern "C" __global__ void computeNonbonded(
        unsigned long long* __restrict__ ret0, float* __restrict__ ret1, const float4* __restrict__ posq, const unsigned int* __restrict__ exclusions,
        const int2* __restrict__ exclusionTiles
        , const float2* __restrict__ sigmaEpsilon) {
    const unsigned int startTileIndex = 0;
    const unsigned long long numTileIndices = 6;
    const unsigned int totalWarps = (blockDim.x*gridDim.x)/TILE_SIZE;
    const unsigned int warp = (blockIdx.x*blockDim.x+threadIdx.x)/TILE_SIZE; // global warpIndex
    const unsigned int tgx = threadIdx.x & (TILE_SIZE-1); // index within the warp
    const unsigned int tbx = threadIdx.x - tgx;           // block warpIndex
    float energy = 0;
    

    // First loop: process tiles that contain exclusions.

    const unsigned int firstExclusionTile = FIRST_EXCLUSION_TILE+warp*(LAST_EXCLUSION_TILE-FIRST_EXCLUSION_TILE)/totalWarps;
    const unsigned int lastExclusionTile = FIRST_EXCLUSION_TILE+(warp+1)*(LAST_EXCLUSION_TILE-FIRST_EXCLUSION_TILE)/totalWarps;
    for (int pos = firstExclusionTile; pos < lastExclusionTile; pos++) {
        const int2 tileIndices = exclusionTiles[pos];
        const unsigned int x = tileIndices.x;
        const unsigned int y = tileIndices.y;
        float3 force = make_float3(0);
        unsigned int atom1 = x*TILE_SIZE + tgx;
        float4 posq1 = posq[atom1];
        float2 nonbonded0_sigmaEpsilon1 = sigmaEpsilon[atom1];

        unsigned int excl = exclusions[pos*TILE_SIZE+tgx];
        const bool hasExclusions = true;
        if (x == y) {
            // This tile is on the diagonal.
            float4 shflPosq = posq1;

            // we do not need to fetch parameters from global since this is a symmetric tile
            // instead we can broadcast the values using shuffle
            for (unsigned int j = 0; j < TILE_SIZE; j++) {
                int atom2 = tbx+j;
                float4 posq2;
                posq2.x = real_shfl(shflPosq.x, j);
posq2.y = real_shfl(shflPosq.y, j);
posq2.z = real_shfl(shflPosq.z, j);
posq2.w = real_shfl(shflPosq.w, j);
float2 shflnonbonded0_sigmaEpsilon;
shflnonbonded0_sigmaEpsilon.x=real_shfl(nonbonded0_sigmaEpsilon1.x,j);
shflnonbonded0_sigmaEpsilon.y=real_shfl(nonbonded0_sigmaEpsilon1.y,j);

                float3 delta = make_float3(posq2.x-posq1.x, posq2.y-posq1.y, posq2.z-posq1.z);
                float r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                float invR = rsqrtf(r2);
                float r = r2*invR;
                float2 nonbonded0_sigmaEpsilon2 = shflnonbonded0_sigmaEpsilon;

                atom2 = y*TILE_SIZE+j;
                float dEdR = 0.0f;
                bool isExcluded = (atom1 >= NUM_ATOMS || atom2 >= NUM_ATOMS || !(excl & 0x1));
                float tempEnergy = 0.0f;
                const float interactionScale = 0.5f;
                {
    unsigned int includeInteraction = (!isExcluded);
    float tempForce = 0.0f;
    float sig = nonbonded0_sigmaEpsilon1.x + nonbonded0_sigmaEpsilon2.x;
    float sig2 = invR*sig;
    sig2 *= sig2;
    float sig6 = sig2*sig2*sig2;
    float epssig6 = sig6*(nonbonded0_sigmaEpsilon1.y*nonbonded0_sigmaEpsilon2.y);
    tempForce = epssig6*(12.0f*sig6 - 6.0f);
    float ljEnergy = includeInteraction ? epssig6*(sig6 - 1) : 0;
    tempEnergy += ljEnergy;
    const float prefactor = 1.3893546e+02f*posq1.w*posq2.w*invR;
    tempForce += prefactor;
    tempEnergy += includeInteraction ? prefactor : 0;
    dEdR += includeInteraction ? tempForce*invR*invR : 0;
}


                energy += 0.5f*tempEnergy;
                force.x -= delta.x*dEdR;
                force.y -= delta.y*dEdR;
                force.z -= delta.z*dEdR;
                excl >>= 1;
            }
        }
        else {
            // This is an off-diagonal tile.
            unsigned int j = y*TILE_SIZE + tgx;
            float4 shflPosq = posq[j];
            float3 shflForce;
            shflForce.x = 0.0f;
            shflForce.y = 0.0f;
            shflForce.z = 0.0f;
            float2 shflnonbonded0_sigmaEpsilon;

            shflnonbonded0_sigmaEpsilon = sigmaEpsilon[j];

            excl = (excl >> tgx) | (excl << (TILE_SIZE - tgx));
            unsigned int tj = tgx;
            for (j = 0; j < TILE_SIZE; j++) {
                int atom2 = tbx+tj;
                float4 posq2 = shflPosq;
                float3 delta = make_float3(posq2.x-posq1.x, posq2.y-posq1.y, posq2.z-posq1.z);
                float r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                float invR = rsqrtf(r2);
                float r = r2*invR;
                float2 nonbonded0_sigmaEpsilon2 = shflnonbonded0_sigmaEpsilon;

                atom2 = y*TILE_SIZE+tj;
                float dEdR = 0.0f;
                bool isExcluded = (atom1 >= NUM_ATOMS || atom2 >= NUM_ATOMS || !(excl & 0x1));
                float tempEnergy = 0.0f;
                const float interactionScale = 1.0f;
                {
    unsigned int includeInteraction = (!isExcluded);
    float tempForce = 0.0f;
    float sig = nonbonded0_sigmaEpsilon1.x + nonbonded0_sigmaEpsilon2.x;
    float sig2 = invR*sig;
    sig2 *= sig2;
    float sig6 = sig2*sig2*sig2;
    float epssig6 = sig6*(nonbonded0_sigmaEpsilon1.y*nonbonded0_sigmaEpsilon2.y);
    tempForce = epssig6*(12.0f*sig6 - 6.0f);
    float ljEnergy = includeInteraction ? epssig6*(sig6 - 1) : 0;
    tempEnergy += ljEnergy;
    const float prefactor = 1.3893546e+02f*posq1.w*posq2.w*invR;
    tempForce += prefactor;
    tempEnergy += includeInteraction ? prefactor : 0;
    dEdR += includeInteraction ? tempForce*invR*invR : 0;
}


                energy += tempEnergy;
                delta *= dEdR;
                force.x -= delta.x;
                force.y -= delta.y;
                force.z -= delta.z;
                shflForce.x += delta.x;
                shflForce.y += delta.y;
                shflForce.z += delta.z;
                shflPosq.x = real_shfl(shflPosq.x, tgx+1);
shflPosq.y = real_shfl(shflPosq.y, tgx+1);
shflPosq.z = real_shfl(shflPosq.z, tgx+1);
shflPosq.w = real_shfl(shflPosq.w, tgx+1);
shflForce.x = real_shfl(shflForce.x, tgx+1);
shflForce.y = real_shfl(shflForce.y, tgx+1);
shflForce.z = real_shfl(shflForce.z, tgx+1);
shflnonbonded0_sigmaEpsilon.x=real_shfl(shflnonbonded0_sigmaEpsilon.x, tgx+1);
shflnonbonded0_sigmaEpsilon.y=real_shfl(shflnonbonded0_sigmaEpsilon.y, tgx+1);

                excl >>= 1;
                // cycles the indices
                // 0 1 2 3 4 5 6 7 -> 1 2 3 4 5 6 7 0
                tj = (tj + 1) & (TILE_SIZE - 1);
            }
            const unsigned int offset = y*TILE_SIZE + tgx;
            // write results for off diagonal tiles
            atomicAdd(&ret0[offset], static_cast<unsigned long long>(realToFixedPoint(shflForce.x)));
            atomicAdd(&ret0[offset+PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(shflForce.y)));
            atomicAdd(&ret0[offset+2*PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(shflForce.z)));
        }
        // Write results for on and off diagonal tiles
        const unsigned int offset = x*TILE_SIZE + tgx;
        atomicAdd(&ret0[offset], static_cast<unsigned long long>(realToFixedPoint(force.x)));
        atomicAdd(&ret0[offset+PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(force.y)));
        atomicAdd(&ret0[offset+2*PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(force.z)));
    }

    // Second loop: tiles without exclusions, either from the neighbor list (with cutoff) or just enumerating all
    // of them (no cutoff).

    int pos = (int) (startTileIndex+warp*numTileIndices/totalWarps);
    int end = (int) (startTileIndex+(warp+1)*numTileIndices/totalWarps);
    int skipBase = 0;
    int currentSkipIndex = tbx;
    __shared__ volatile int skipTiles[THREAD_BLOCK_SIZE];
    skipTiles[threadIdx.x] = -1;
    // atomIndices can probably be shuffled as well
    // but it probably wouldn't make things any faster
    __shared__ int atomIndices[THREAD_BLOCK_SIZE];
    
    while (pos < end) {
        const bool hasExclusions = false;
        float3 force = make_float3(0);
        bool includeTile = true;

        // Extract the coordinates of this tile.
        int x, y;
        bool singlePeriodicCopy = false;
        y = (int) floor(NUM_BLOCKS+0.5f-sqrtf((NUM_BLOCKS+0.5f)*(NUM_BLOCKS+0.5f)-2*pos));
        x = (pos-y*NUM_BLOCKS+y*(y+1)/2);
        if (x < y || x >= NUM_BLOCKS) { // Occasionally happens due to roundoff error.
            y += (x < y ? -1 : 1);
            x = (pos-y*NUM_BLOCKS+y*(y+1)/2);
        }

        // Skip over tiles that have exclusions, since they were already processed.

        while (skipTiles[tbx+TILE_SIZE-1] < pos) {
            if (skipBase+tgx < NUM_TILES_WITH_EXCLUSIONS) {
                int2 tile = exclusionTiles[skipBase+tgx];
                skipTiles[threadIdx.x] = tile.x + tile.y*NUM_BLOCKS - tile.y*(tile.y+1)/2;
            }
            else
                skipTiles[threadIdx.x] = end;
            skipBase += TILE_SIZE;            
            currentSkipIndex = tbx;
        }
        while (skipTiles[currentSkipIndex] < pos)
            currentSkipIndex++;
        includeTile = (skipTiles[currentSkipIndex] != pos);
        if (includeTile) {
            unsigned int atom1 = x*TILE_SIZE + tgx;
            // Load atom data for this tile.
            float4 posq1 = posq[atom1];
            float2 nonbonded0_sigmaEpsilon1 = sigmaEpsilon[atom1];

            unsigned int j = y*TILE_SIZE + tgx;
            atomIndices[threadIdx.x] = j;
            float2 shflnonbonded0_sigmaEpsilon;

            float4 shflPosq;
            float3 shflForce;
            shflForce.x = 0.0f;
            shflForce.y = 0.0f;
            shflForce.z = 0.0f;
            if (j < PADDED_NUM_ATOMS) {
                // Load position of atom j from from global memory
                shflPosq = posq[j];
                shflnonbonded0_sigmaEpsilon = sigmaEpsilon[j];

            }
            else {
                shflPosq = make_float4(0, 0, 0, 0);
                shflnonbonded0_sigmaEpsilon = make_float2(0);

            }
            {
                // We need to apply periodic boundary conditions separately for each interaction.
                unsigned int tj = tgx;
                for (j = 0; j < TILE_SIZE; j++) {
                    int atom2 = tbx+tj;
                    float4 posq2 = shflPosq;
                    float3 delta = make_float3(posq2.x-posq1.x, posq2.y-posq1.y, posq2.z-posq1.z);
                    float r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    float invR = rsqrtf(r2);
                    float r = r2*invR;
                    float2 nonbonded0_sigmaEpsilon2 = shflnonbonded0_sigmaEpsilon;

                    atom2 = atomIndices[tbx+tj];
                    float dEdR = 0.0f;
                    bool isExcluded = (atom1 >= NUM_ATOMS || atom2 >= NUM_ATOMS);
                    float tempEnergy = 0.0f;
                    const float interactionScale = 1.0f;
                    {
    unsigned int includeInteraction = (!isExcluded);
    float tempForce = 0.0f;
    float sig = nonbonded0_sigmaEpsilon1.x + nonbonded0_sigmaEpsilon2.x;
    float sig2 = invR*sig;
    sig2 *= sig2;
    float sig6 = sig2*sig2*sig2;
    float epssig6 = sig6*(nonbonded0_sigmaEpsilon1.y*nonbonded0_sigmaEpsilon2.y);
    tempForce = epssig6*(12.0f*sig6 - 6.0f);
    float ljEnergy = includeInteraction ? epssig6*(sig6 - 1) : 0;
    tempEnergy += ljEnergy;
    const float prefactor = 1.3893546e+02f*posq1.w*posq2.w*invR;
    tempForce += prefactor;
    tempEnergy += includeInteraction ? prefactor : 0;
    dEdR += includeInteraction ? tempForce*invR*invR : 0;
}


                    energy += tempEnergy;
                    delta *= dEdR;
                    force.x -= delta.x;
                    force.y -= delta.y;
                    force.z -= delta.z;
                    shflForce.x += delta.x;
                    shflForce.y += delta.y;
                    shflForce.z += delta.z;
                    shflPosq.x = real_shfl(shflPosq.x, tgx+1);
shflPosq.y = real_shfl(shflPosq.y, tgx+1);
shflPosq.z = real_shfl(shflPosq.z, tgx+1);
shflPosq.w = real_shfl(shflPosq.w, tgx+1);
shflForce.x = real_shfl(shflForce.x, tgx+1);
shflForce.y = real_shfl(shflForce.y, tgx+1);
shflForce.z = real_shfl(shflForce.z, tgx+1);
shflnonbonded0_sigmaEpsilon.x=real_shfl(shflnonbonded0_sigmaEpsilon.x, tgx+1);
shflnonbonded0_sigmaEpsilon.y=real_shfl(shflnonbonded0_sigmaEpsilon.y, tgx+1);

                    tj = (tj + 1) & (TILE_SIZE - 1);
                }
            }

            // Write results.
            atomicAdd(&ret0[atom1], static_cast<unsigned long long>(realToFixedPoint(force.x)));
            atomicAdd(&ret0[atom1+PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(force.y)));
            atomicAdd(&ret0[atom1+2*PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(force.z)));
            unsigned int atom2 = y*TILE_SIZE + tgx;
            if (atom2 < PADDED_NUM_ATOMS) {
                atomicAdd(&ret0[atom2], static_cast<unsigned long long>(realToFixedPoint(shflForce.x)));
                atomicAdd(&ret0[atom2+PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(shflForce.y)));
                atomicAdd(&ret0[atom2+2*PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(shflForce.z)));
            }
        }
        pos++;
    }
    
    // Third loop: single pairs that aren't part of a tile.
    
    ret1[blockIdx.x*blockDim.x+threadIdx.x] += energy;
    
}


