---
title: hgemm_mma_m16n8k16_mma2x4_warp4x4_stages_kernel
date: 2026-03-04 23:50:00
tags:
  - CUDA
categories: CUDA
mathjax: false


---

hgemm_mma_m16n8k16_mma2x4_warp4x4_stages_kernel 详解

仓库链接：[xlite-dev/HGEMM at eee72be829545bd6bd115a4b252b5068c9f61597](https://github.com/xlite-dev/HGEMM/tree/eee72be829545bd6bd115a4b252b5068c9f61597)

代码链接：[HGEMM/kernels/hgemm/mma/hgemm_mma_stage.cu at eee72be829545bd6bd115a4b252b5068c9f61597 · xlite-dev/HGEMM](https://github.com/xlite-dev/HGEMM/blob/eee72be829545bd6bd115a4b252b5068c9f61597/kernels/hgemm/mma/hgemm_mma_stage.cu)

本文档详细解析带有多阶段流水线（Multi-stage Pipeline）和 Block Swizzle 优化的 HGEMM MMA Kernel 实现原理。

```c++
#define WARP_SIZE 32
#define DEVICE_INLINE __device__ inline
#define HOST_DEVICE_INLINE __device__ __host__ inline
#define INT4(value) (reinterpret_cast<int4*>(&(value))[0])
#define FLOAT4(value) (reinterpret_cast<float4*>(&(value))[0])
#define HALF2(value) (reinterpret_cast<half2*>(&(value))[0])
#define BFLOAT2(value) (reinterpret_cast<__nv_bfloat162*>(&(value))[0])
#define LDST32BITS(value) (reinterpret_cast<half2*>(&(value))[0])
#define LDST64BITS(value) (reinterpret_cast<float2*>(&(value))[0])
#define LDST128BITS(value) (reinterpret_cast<float4*>(&(value))[0])
// gmem -> smem
#define CP_ASYNC_COMMIT_GROUP() asm volatile("cp.async.commit_group;\n" ::)
#define CP_ASYNC_WAIT_ALL() asm volatile("cp.async.wait_all;\n" ::)
#define CP_ASYNC_WAIT_GROUP(n) asm volatile("cp.async.wait_group %0;\n" ::"n"(n))
// ca(cache all, L1 + L2): support 4, 8, 16 bytes, cg(cache global, L2): only support 16 bytes.
#define CP_ASYNC_CA(dst, src, bytes) asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], %2;\n" ::"r"(dst), "l"(src), "n"(bytes))
#define CP_ASYNC_CG(dst, src, bytes) asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], %2;\n" ::"r"(dst), "l"(src), "n"(bytes))
// smem -> gmem: requires sm_90 or higher.
#define CP_ASYNC_BULK_COMMIT_GROUP() asm volatile("cp.async.bulk.commit_group;\n" ::)
#define CP_ASYNC_BULK_WAIT_ALL() asm volatile("cp.async.bulk.wait_all;\n" ::)
#define CP_ASYNC_BULK_WAIT_GROUP(n) asm volatile("cp.async.bulk.wait_group %0;\n" ::"n"(n))
#define CP_ASYNC_BULK(dst, src, bytes) asm volatile("cp.async.bulk.global.shared::cta.bulk_group.L2::128B [%0], [%1], %2;\n" ::"r"(dst), "l"(src), "n"(bytes))
// ldmatrix
#define LDMATRIX_X1(R, addr) asm volatile("ldmatrix.sync.aligned.x1.m8n8.shared.b16 {%0}, [%1];\n" : "=r"(R) : "r"(addr))
#define LDMATRIX_X2(R0, R1, addr) asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(R0), "=r"(R1) : "r"(addr))
#define LDMATRIX_X4(R0, R1, R2, R3, addr) asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(R0), "=r"(R1), "=r"(R2), "=r"(R3) : "r"(addr))
#define LDMATRIX_X1_T(R, addr) asm volatile("ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];\n" : "=r"(R) : "r"(addr))
#define LDMATRIX_X2_T(R0, R1, addr) asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(R0), "=r"(R1) : "r"(addr))
#define LDMATRIX_X4_T(R0, R1, R2, R3, addr) asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(R0), "=r"(R1), "=r"(R2), "=r"(R3) : "r"(addr))
// stmatrix: requires sm_90 or higher.
#define STMATRIX_X1(addr, R) asm volatile("stmatrix.sync.aligned.x1.m8n8.shared.b16 [%0], {%1};\n" :: "r"(addr), "r"(R))
#define STMATRIX_X2(addr, R0, R1) asm volatile("stmatrix.sync.aligned.x2.m8n8.shared.b16 [%0], {%1, %2};\n" :: "r"(addr), "r"(R0), "r"(R1))
#define STMATRIX_X4(addr, R0, R1, R2, R3) asm volatile("stmatrix.sync.aligned.x4.m8n8.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(addr), "r"(R0), "r"(R1), "r"(R2), "r"(R3))
#define STMATRIX_X1_T(addr, R) asm volatile("stmatrix.sync.aligned.x1.trans.m8n8.shared.b16 [%0], {%1};\n" :: "r"(addr), "r"(R))
#define STMATRIX_X2_T(addr, R0, R1) asm volatile("stmatrix.sync.aligned.x2.trans.m8n8.shared.b16 [%0], {%1, %2};\n" :: "r"(addr), "r"(R0), "r"(R1))
#define STMATRIX_X4_T(addr, R0, R1, R2, R3) asm volatile("stmatrix.sync.aligned.x4.trans.m8n8.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(addr), "r"(R0), "r"(R1), "r"(R2), "r"(R3))
// mma m16n8k16
#define HMMA16816(RD0, RD1, RA0, RA1, RA2, RA3, RB0, RB1, RC0, RC1) asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n" : "=r"(RD0), "=r"(RD1) : "r"(RA0), "r"(RA1), "r"(RA2), "r"(RA3), "r"(RB0), "r"(RB1), "r"(RC0), "r"(RC1))

HOST_DEVICE_INLINE 
int div_ceil(int a, int b) { return (a % b != 0) ? (a / b + 1) : (a / b); }

// 128x128, mma2x4, warp4x4(64,32,16), stages, block swizzle
template<const int MMA_M=16, 
         const int MMA_N=8, 
         const int MMA_K=16,
         const int MMA_TILE_M=2,
         const int MMA_TILE_N=4,
         const int WARP_TILE_M=4,
         const int WARP_TILE_N=4,
         const int A_PAD=0, 
         const int B_PAD=0,
         const int K_STAGE=2, 
         const bool BLOCK_SWIZZLE=true>
__global__ void  __launch_bounds__(256) 
hgemm_mma_m16n8k16_mma2x4_warp4x4_stages_kernel(
  half* A, half* B, half* C, int M, int N, int K) {
  // BLOCK_SWIZZLE 0/1 control use block swizzle or not.
  const int bx = ((int) BLOCK_SWIZZLE) * blockIdx.z * gridDim.x + blockIdx.x;
  const int by = blockIdx.y;
  const int NUM_K_TILES = div_ceil(K, MMA_K);
  constexpr int BM = MMA_M * MMA_TILE_M * WARP_TILE_M; // 16*2*4=128
  constexpr int BN = MMA_N * MMA_TILE_N * WARP_TILE_N; // 8*4*4=128
  constexpr int BK = MMA_K; // 16

  __shared__ half s_a[K_STAGE][BM][BK+A_PAD]; // 128*16*2=4KB
  __shared__ half s_b[K_STAGE][BK][BN+B_PAD]; // 16*128*2=4KB, 16*(128+16)*2=4.5KB
  constexpr int s_a_stage_offset = BM * (BK + A_PAD);
  constexpr int s_b_stage_offset = BK * (BN + B_PAD);

  const int tid = threadIdx.y * blockDim.x + threadIdx.x; // within block
  const int warp_id = tid / WARP_SIZE; // 0~7 warp_id within block
  const int lane_id = tid % WARP_SIZE; // 0~31
  const int warp_m = warp_id % 2; // 0,1
  const int warp_n = warp_id / 2; // 0,1,2,3

  int load_smem_a_m = tid / 2; // row 0~127
  int load_smem_a_k = (tid % 2 == 0) ? 0 : 8; // col 0,8
  int load_smem_b_k = tid / 16; // row 0~15
  int load_smem_b_n = (tid % 16) * 8; // col 0,8,...,120
  int load_gmem_a_m = by * BM + load_smem_a_m; // global row of a and c
  int load_gmem_b_n = bx * BN + load_smem_b_n; // global col of b and c
  if (load_gmem_a_m >= M || load_gmem_b_n >= N) return;

  uint32_t RC[WARP_TILE_M][WARP_TILE_N][2];
  #pragma unroll
  for (int i = 0; i < WARP_TILE_M; ++i) {
    #pragma unroll
    for (int j = 0; j < WARP_TILE_N; ++j) {
      RC[i][j][0] = 0;
      RC[i][j][1] = 0;
    }
  }

  uint32_t smem_a_base_ptr = __cvta_generic_to_shared(s_a);
  uint32_t smem_b_base_ptr = __cvta_generic_to_shared(s_b);

  #pragma unroll
  for (int k = 0; k < (K_STAGE - 1); ++k) { // 0, 1
    // k * WMMA_K, WMMA_K=16 -> (k << 4)
    int load_gmem_a_k = k * BK + load_smem_a_k; // global col of a
    int load_gmem_a_addr = load_gmem_a_m * K + load_gmem_a_k;
    int load_gmem_b_k = k * BK + load_smem_b_k; // global row of b
    int load_gmem_b_addr = load_gmem_b_k * N + load_gmem_b_n; 

    uint32_t load_smem_a_ptr = (
      smem_a_base_ptr + (k * s_a_stage_offset + 
                         load_smem_a_m * (BK + A_PAD) + 
                         load_smem_a_k) * sizeof(half)
    );
    CP_ASYNC_CG(load_smem_a_ptr, &A[load_gmem_a_addr], 16);

    uint32_t load_smem_b_ptr = (
      smem_b_base_ptr + (k * s_b_stage_offset + 
                         load_smem_b_k * (BN + B_PAD) + 
                         load_smem_b_n) * sizeof(half)
    );
    CP_ASYNC_CG(load_smem_b_ptr, &B[load_gmem_b_addr], 16);

    CP_ASYNC_COMMIT_GROUP();
  }

  CP_ASYNC_WAIT_GROUP(K_STAGE-2); // s2->0, s3->1, s4->2
  __syncthreads(); 

  #pragma unroll
  for (int k = (K_STAGE - 1); k < NUM_K_TILES; ++k) {
    // gmem -> smem
    // s2/4 can use bitwise ops but s3 can not, so, we use mod
    // ops for all stages kernel. s2: (k + 1)&1, s4: (k + 1)&3
    // s3: (k + 1) % 3
    int smem_sel = (k + 1) % K_STAGE; // s3 k 2->0, k 3->1, k 4->2...
    int smem_sel_next = k % K_STAGE;  // s3 k 2->2, k 3->0, k 4->1...

    int load_gmem_a_k = k * BK + load_smem_a_k; // global col of a
    int load_gmem_a_addr = load_gmem_a_m * K + load_gmem_a_k;
    int load_gmem_b_k = k * BK + load_smem_b_k; // global row of b
    int load_gmem_b_addr = load_gmem_b_k * N + load_gmem_b_n; 

    uint32_t load_smem_a_ptr = (
      smem_a_base_ptr + (smem_sel_next * s_a_stage_offset + 
                         load_smem_a_m * (BK + A_PAD) + 
                         load_smem_a_k) * sizeof(half)
    );
    CP_ASYNC_CG(load_smem_a_ptr, &A[load_gmem_a_addr], 16);

    uint32_t load_smem_b_ptr = (
      smem_b_base_ptr + (smem_sel_next * s_b_stage_offset + 
                         load_smem_b_k * (BN + B_PAD) + 
                         load_smem_b_n) * sizeof(half)
    );
    CP_ASYNC_CG(load_smem_b_ptr, &B[load_gmem_b_addr], 16);
    CP_ASYNC_COMMIT_GROUP();
    
    // ldmatrix for s_a, ldmatrix.trans for s_b.
    uint32_t RA[WARP_TILE_M][4];
    uint32_t RB[WARP_TILE_N][2];

    // smem -> reg
    #pragma unroll
    for (int i = 0; i < WARP_TILE_M; ++i) {
      int warp_smem_a_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
      int lane_smem_a_m = warp_smem_a_m + lane_id % 16; // 0~15
      int lane_smem_a_k = (lane_id / 16) * 8; // 0,8
      uint32_t lane_smem_a_ptr = __cvta_generic_to_shared(
        &s_a[smem_sel][lane_smem_a_m][lane_smem_a_k]);
      LDMATRIX_X4(RA[i][0], RA[i][1], RA[i][2], RA[i][3], lane_smem_a_ptr);
    }

    #pragma unroll
    for (int j = 0; j < WARP_TILE_N; ++j) {
      int warp_smem_b_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
      int lane_smem_b_k = lane_id % 16;  // 0~15
      int lane_smem_b_n = warp_smem_b_n; // 0, MMA_N=8
      uint32_t lane_smem_b_ptr = __cvta_generic_to_shared(
        &s_b[smem_sel][lane_smem_b_k][lane_smem_b_n]);
      LDMATRIX_X2_T(RB[j][0], RB[j][1], lane_smem_b_ptr);
    }
    
    // MMA compute
    #pragma unroll
    for (int i = 0; i < WARP_TILE_M; ++i) {
      #pragma unroll
      for (int j = 0; j < WARP_TILE_N; ++j) {
        HMMA16816(RC[i][j][0], RC[i][j][1], 
                  RA[i][0], RA[i][1], RA[i][2], RA[i][3], 
                  RB[j][0], RB[j][1], 
                  RC[i][j][0], RC[i][j][1]);
      }
    }

    CP_ASYNC_WAIT_GROUP(K_STAGE-2);
    __syncthreads(); 
  }

  // make sure all memory issues ready.
  if ((K_STAGE - 2) > 0) {
    CP_ASYNC_WAIT_GROUP(0);
    __syncthreads(); 
  }

  // processing last (K_STAGE-1) k iters.
  {
    #pragma unroll
    for (int k = 0; k < (K_STAGE - 1); k++) {
      int stage_sel = ((NUM_K_TILES - (K_STAGE - 1) + k) % K_STAGE);
      // ldmatrix for s_a, ldmatrix.trans for s_b.
      uint32_t RA[WARP_TILE_M][4];
      uint32_t RB[WARP_TILE_N][2];

      // smem -> reg
      #pragma unroll
      for (int i = 0; i < WARP_TILE_M; ++i) {
        int warp_smem_a_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
        int lane_smem_a_m = warp_smem_a_m + lane_id % 16; // 0~15
        int lane_smem_a_k = (lane_id / 16) * 8; // 0,8
        uint32_t lane_smem_a_ptr = __cvta_generic_to_shared(
          &s_a[stage_sel][lane_smem_a_m][lane_smem_a_k]);
        LDMATRIX_X4(RA[i][0], RA[i][1], RA[i][2], RA[i][3], lane_smem_a_ptr);
      }

      #pragma unroll
      for (int j = 0; j < WARP_TILE_N; ++j) {
        int warp_smem_b_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
        int lane_smem_b_k = lane_id % 16;  // 0~15
        int lane_smem_b_n = warp_smem_b_n; // 0, MMA_N=8
        uint32_t lane_smem_b_ptr = __cvta_generic_to_shared(
          &s_b[stage_sel][lane_smem_b_k][lane_smem_b_n]);
        LDMATRIX_X2_T(RB[j][0], RB[j][1], lane_smem_b_ptr);
      }

      // MMA compute
      #pragma unroll
      for (int i = 0; i < WARP_TILE_M; ++i) {
        #pragma unroll
        for (int j = 0; j < WARP_TILE_N; ++j) {
          HMMA16816(RC[i][j][0], RC[i][j][1], 
                    RA[i][0], RA[i][1], RA[i][2], RA[i][3], 
                    RB[j][0], RB[j][1], 
                    RC[i][j][0], RC[i][j][1]);
        }
      }
    }
  }

  // reg -> gmem, MMA_MxMMA_N=16x8
  #pragma unroll
  for (int i = 0; i < WARP_TILE_M; ++i) {
    #pragma unroll
    for (int j = 0; j < WARP_TILE_N; ++j) {
      int store_warp_smem_c_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
      int store_warp_smem_c_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
      // mapping lane smem index -> global index.
      // [16][8], https://docs.nvidia.com/cuda/parallel-thread-execution/index.html
      // #matrix-fragments-for-mma-m16n8k16-with-floating-point-type
      // [0~7][0~3 u32 -> 0~7 f16], [8~15][0~3 u32 -> 0~7 f16]
      int store_lane_gmem_c_m = by * BM + store_warp_smem_c_m + lane_id / 4;
      int store_lane_gmem_c_n = bx * BN + store_warp_smem_c_n + (lane_id % 4) * 2;
      int store_gmem_c_addr_0 = store_lane_gmem_c_m * N + store_lane_gmem_c_n;
      int store_gmem_c_addr_1 = (store_lane_gmem_c_m + 8) * N + store_lane_gmem_c_n;
      LDST32BITS(C[store_gmem_c_addr_0]) = LDST32BITS(RC[i][j][0]); 
      LDST32BITS(C[store_gmem_c_addr_1]) = LDST32BITS(RC[i][j][1]); 
    }
  }
}
```



------

## 目录

1. [Kernel 概述](https://www.yuque.com/u41811030/pvtsxy/tzefza7d94oxfzdu#1-kernel-概述)
2. [Multi-stage Pipeline 原理](https://www.yuque.com/u41811030/pvtsxy/tzefza7d94oxfzdu#2-multi-stage-pipeline-原理)
3. [异步拷贝 cp.async 指令](https://www.yuque.com/u41811030/pvtsxy/tzefza7d94oxfzdu#3-异步拷贝-cpasync-指令)
4. [流水线实现详解](https://www.yuque.com/u41811030/pvtsxy/tzefza7d94oxfzdu#4-流水线实现详解)
5. [Block Swizzle 优化](https://www.yuque.com/u41811030/pvtsxy/tzefza7d94oxfzdu#5-block-swizzle-优化)
6. [完整代码流程](https://www.yuque.com/u41811030/pvtsxy/tzefza7d94oxfzdu#6-完整代码流程)
7. [性能优化要点](https://www.yuque.com/u41811030/pvtsxy/tzefza7d94oxfzdu#7-性能优化要点)

------

## 1. Kernel 概述

### 1.1 功能描述

该 Kernel 在基础版本 `hgemm_mma_m16n8k16_mma2x4_warp4x4_kernel` 基础上增加了两项关键优化：

1. **Multi-stage Pipeline**: 使用异步拷贝实现多阶段流水线，隐藏访存延迟
2. **Block Swizzle**: 重新映射 Block 与矩阵位置的关系，提升 L2 Cache 命中率

### 1.2 核心配置

| 特性          | 值         | 说明                              |
| ------------- | ---------- | --------------------------------- |
| Block Tile    | 128×128    | 每个 Block 计算 C 的 128×128 子块 |
| 线程数/Block  | 256        | 8 个 Warp                         |
| Warp Tile     | 64×32      | 每个 Warp 计算 64×32 区域         |
| K_STAGE       | 2/3/4      | 流水线深度（可配置）              |
| BLOCK_SWIZZLE | true/false | 是否启用 Block Swizzle            |

### 1.3 模板参数

```plain
template<const int MMA_M=16, 
         const int MMA_N=8, 
         const int MMA_K=16,
         const int MMA_TILE_M=2, 
         const int MMA_TILE_N=4,
         const int WARP_TILE_M=4, 
         const int WARP_TILE_N=4, 
         const int WARP_TILE_K=2,  // 每次处理 2 个 K tile (32 elements)
         const int A_PAD=0, 
         const int B_PAD=0, 
         const int K_STAGE=2,      // 流水线阶段数
         const bool BLOCK_SWIZZLE=false>  // 是否启用 Block Swizzle
```

------

## 2. Multi-stage Pipeline 原理

### 2.1 为什么需要流水线？

**问题**：基础 Kernel 的执行模式

```plain
基础版本的串行执行：
┌──────────────────────────────────────────────────────────────┐
│ 时间线                                                        │
├──────────────────────────────────────────────────────────────┤
│ K=0:  [Load A,B] → [等待] → [Compute MMA] → [等待下一次 Load] │
│ K=1:  [Load A,B] → [等待] → [Compute MMA] → [等待下一次 Load] │
│ ...                                                           │
└──────────────────────────────────────────────────────────────┘

问题：Global Memory 访问延迟约 400-800 cycles，计算单元大量空闲！
```

### 2.2 流水线解决方案

```plain
K_STAGE=2 的双缓冲流水线：
┌──────────────────────────────────────────────────────────────────────┐
│ 时间线                                                                │
├──────────────────────────────────────────────────────────────────────┤
│ Stage 0: [Load K=0 → buf0] [Load K=2 → buf0] [Load K=4 → buf0] ...  │
│ Stage 1:        [Load K=1 → buf1] [Load K=3 → buf1] [Load K=5 ...   │
│ Compute:              [MMA K=0]   [MMA K=1]   [MMA K=2]   ...       │
└──────────────────────────────────────────────────────────────────────┘

效果：Load 和 Compute 重叠执行，隐藏访存延迟！
```

### 2.3 K_STAGE 配置对比

| K_STAGE | Shared Memory 用量 | 流水线深度 | 适用场景     |
| ------- | ------------------ | ---------- | ------------ |
| 2       | 2× 基础用量        | 双缓冲     | 通用场景     |
| 3       | 3× 基础用量        | 三缓冲     | 高延迟场景   |
| 4       | 4× 基础用量        | 四缓冲     | 超高延迟场景 |

**Shared Memory 计算** (以 K_STAGE=2 为例):

```plain
s_a: K_STAGE × BM × (BK × WARP_TILE_K + A_PAD) = 2 × 128 × (16×2+8) = 10 KB
s_b: K_STAGE × BK × WARP_TILE_K × (BN + B_PAD) = 2 × 16×2 × (128+8) = 17.4 KB
总计约 27.4 KB
```

------

## 3. 异步拷贝 cp.async 指令

### 3.1 cp.async 指令简介

`cp.async` 是 CUDA 计算能力 8.0+ (Ampere) 引入的异步拷贝指令：

```plain
// 16 bytes (128 bits) 异步拷贝，绕过 L1 cache
cp.async.cg.shared.global [dst], [src], 16;
```

| 特性       | 说明                          |
| ---------- | ----------------------------- |
| `cp.async` | 异步执行，不阻塞后续指令      |
| `.cg`      | Cache Global，仅使用 L2 cache |
| `16`       | 拷贝 16 字节 (8 个 half)      |

### 3.2 关键同步指令

```plain
// 提交所有 cp.async 操作到 async group
cp.async.commit_group;

// 等待 async group 完成（N 表示等待到只剩 N 个未完成）
cp.async.wait_group N;
```

### 3.3 代码中的宏定义

```plain
#define CP_ASYNC_CG(dst, src, bytes) \
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], %2;\n" \
        :: "r"(dst), "l"(src), "n"(bytes))

#define CP_ASYNC_COMMIT_GROUP() asm volatile("cp.async.commit_group;\n" ::)

#define CP_ASYNC_WAIT_GROUP(N)  asm volatile("cp.async.wait_group %0;\n" :: "n"(N))
```

------

## 4. 流水线实现详解

### 4.1 Shared Memory 多缓冲布局

```plain
// K_STAGE 个缓冲区
__shared__ half s_a[K_STAGE][BM][BK * WARP_TILE_K + A_PAD];  
// K_STAGE=2: s_a[2][128][40]

__shared__ half s_b[K_STAGE][BK * WARP_TILE_K][BN + B_PAD];  
// K_STAGE=2: s_b[2][32][136]
```

**缓冲区示意图** (K_STAGE=2):

```plain
Shared Memory 布局：
┌─────────────────────────────────────────┐
│ s_a[0][128][40]  ← Stage 0 的 A buffer  │
├─────────────────────────────────────────┤
│ s_a[1][128][40]  ← Stage 1 的 A buffer  │
├─────────────────────────────────────────┤
│ s_b[0][32][136]  ← Stage 0 的 B buffer  │
├─────────────────────────────────────────┤
│ s_b[1][32][136]  ← Stage 1 的 B buffer  │
└─────────────────────────────────────────┘
```

### 4.2 Prologue（流水线填充阶段）

```plain
// 预加载前 K_STAGE-1 个 tile 到 Shared Memory
#pragma unroll
for (int k = 0; k < (K_STAGE - 1); ++k) {
    // Stage k 加载到 s_a[k] 和 s_b[k]
    int load_gmem_a_k = k * BK * WARP_TILE_K + load_smem_a_k;
    int load_gmem_a_addr = load_gmem_a_m * K + load_gmem_a_k;
    int load_gmem_b_k = k * BK * WARP_TILE_K + load_smem_b_k;
    int load_gmem_b_addr = load_gmem_b_k * N + load_smem_b_n;
    
    uint32_t load_smem_a_ptr = __cvta_generic_to_shared(&s_a[k][load_smem_a_m][load_smem_a_k]);
    CP_ASYNC_CG(load_smem_a_ptr, &A[load_gmem_a_addr], 16);  // 异步加载 A
    
    uint32_t load_smem_b_ptr = __cvta_generic_to_shared(&s_b[k][load_smem_b_k][load_smem_b_n]);
    CP_ASYNC_CG(load_smem_b_ptr, &B[load_gmem_b_addr], 16);  // 异步加载 B
    
    CP_ASYNC_COMMIT_GROUP();  // 提交当前 stage 的异步操作
}

CP_ASYNC_WAIT_GROUP(0);  // 等待所有预加载完成
__syncthreads();
```

**时序图** (K_STAGE=2):

```plain
时间 →
─────────────────────────────────────────────
Prologue:
  [Load K=0 → buf[0]]
  [cp.async.commit]
  [cp.async.wait_group 0]  // 等待 buf[0] 就绪
  [__syncthreads]
─────────────────────────────────────────────
```

### 4.3 Main Loop（主循环流水线）

```plain
#pragma unroll
for (int k = (K_STAGE - 1); k < NUM_K_TILES; ++k) {
    int smem_sel = (k - 1) % K_STAGE;      // 当前计算使用的 buffer
    int smem_sel_next = k % K_STAGE;        // 下一次加载使用的 buffer
    
    // ========== Step 1: 启动下一个 tile 的异步加载 ==========
    int load_gmem_a_k = k * BK * WARP_TILE_K + load_smem_a_k;
    int load_gmem_a_addr = load_gmem_a_m * K + load_gmem_a_k;
    int load_gmem_b_k = k * BK * WARP_TILE_K + load_smem_b_k;
    int load_gmem_b_addr = load_gmem_b_k * N + load_smem_b_n;
    
    uint32_t load_smem_a_ptr = __cvta_generic_to_shared(
        &s_a[smem_sel_next][load_smem_a_m][load_smem_a_k]);
    CP_ASYNC_CG(load_smem_a_ptr, &A[load_gmem_a_addr], 16);
    
    uint32_t load_smem_b_ptr = __cvta_generic_to_shared(
        &s_b[smem_sel_next][load_smem_b_k][load_smem_b_n]);
    CP_ASYNC_CG(load_smem_b_ptr, &B[load_gmem_b_addr], 16);
    
    CP_ASYNC_COMMIT_GROUP();
    
    // ========== Step 2: 从当前 buffer 加载数据到寄存器 ==========
    // 加载 A 到 RA (使用 ldmatrix.x4)
    #pragma unroll
    for (int i = 0; i < WARP_TILE_M; ++i) {
        int warp_smem_a_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
        int lane_smem_a_m = warp_smem_a_m + lane_id % 16;
        int lane_smem_a_k = (lane_id / 16) * 8;
        uint32_t lane_smem_a_ptr = __cvta_generic_to_shared(
            &s_a[smem_sel][lane_smem_a_m][lane_smem_a_k]);
        LDMATRIX_X4(RA[i][0], RA[i][1], RA[i][2], RA[i][3], lane_smem_a_ptr);
    }
    
    // 加载 B 到 RB (使用 ldmatrix.x2.trans)
    #pragma unroll
    for (int j = 0; j < WARP_TILE_N; ++j) {
        int warp_smem_b_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
        int lane_smem_b_k = lane_id % 16;
        uint32_t lane_smem_b_ptr = __cvta_generic_to_shared(
            &s_b[smem_sel][lane_smem_b_k][warp_smem_b_n]);
        LDMATRIX_X2_T(RB[j][0], RB[j][1], lane_smem_b_ptr);
    }
    
    // ========== Step 3: 等待异步加载完成 ==========
    CP_ASYNC_WAIT_GROUP(K_STAGE - 2);
    __syncthreads();
    
    // ========== Step 4: 执行 MMA 计算 ==========
    #pragma unroll
    for (int i = 0; i < WARP_TILE_M; ++i) {
        #pragma unroll
        for (int j = 0; j < WARP_TILE_N; ++j) {
            HMMA16816(RC[i][j][0], RC[i][j][1],
                      RA[i][0], RA[i][1], RA[i][2], RA[i][3],
                      RB[j][0], RB[j][1],
                      RC[i][j][0], RC[i][j][1]);
        }
    }
    
    // 第二个 K tile (WARP_TILE_K=2 时)
    // ... 类似的加载和计算 ...
}
```

### 4.4 流水线时序图 (K_STAGE=2)

```plain
K-tile:     0        1        2        3        4
          ┌────┐  ┌────┐  ┌────┐  ┌────┐  ┌────┐
Load A,B: │buf0│──│buf1│──│buf0│──│buf1│──│buf0│
          └────┘  └────┘  └────┘  └────┘  └────┘
                    │        │        │        │
                    ▼        ▼        ▼        ▼
                 ┌────┐  ┌────┐  ┌────┐  ┌────┐
Compute:         │K=0 │──│K=1 │──│K=2 │──│K=3 │
                 └────┘  └────┘  └────┘  └────┘

Buffer 使用:
- K=0 加载到 buf[0]
- K=1 加载到 buf[1]，同时计算 buf[0] 的数据
- K=2 加载到 buf[0]，同时计算 buf[1] 的数据
- ...
```

### 4.5 Epilogue（流水线排空阶段）

```plain
// 处理最后 K_STAGE-1 个 tile（无需再预加载）
#pragma unroll
for (int k = 0; k < (K_STAGE - 1); ++k) {
    int smem_sel = ((NUM_K_TILES - 1) - (K_STAGE - 2) + k) % K_STAGE;
    
    // 从 buffer 加载到寄存器
    #pragma unroll
    for (int i = 0; i < WARP_TILE_M; ++i) { ... }
    #pragma unroll
    for (int j = 0; j < WARP_TILE_N; ++j) { ... }
    
    // 执行 MMA 计算
    #pragma unroll
    for (int i = 0; i < WARP_TILE_M; ++i) {
        #pragma unroll
        for (int j = 0; j < WARP_TILE_N; ++j) {
            HMMA16816(...);
        }
    }
}
```

------

## 5. Block Swizzle 优化

### 5.1 问题背景：L2 Cache 不友好的访问模式

**传统 Block 调度方式**：GPU 按 `blockIdx.x` 递增顺序调度 Block

```plain
传统调度 (行优先)：
                    矩阵 B 的 N 维度
              ←────────────────────────────────→
              col 0    col 1    col 2    ...
            ┌────────┬────────┬────────┬────────┐
   row 0    │ blk 0  │ blk 1  │ blk 2  │ blk 3  │ ← Block 0,1,2,3 连续执行
            ├────────┼────────┼────────┼────────┤
矩 row 1    │ blk 4  │ blk 5  │ blk 6  │ blk 7  │ ← Block 4,5,6,7 连续执行
阵          ├────────┼────────┼────────┼────────┤
A  row 2    │ blk 8  │ blk 9  │ blk 10 │ blk 11 │
的          └────────┴────────┴────────┴────────┘
M
维
度
```

**问题分析**：

```plain
Block 0 需要: A[row0, :], B[:, col0]
Block 1 需要: A[row0, :], B[:, col1]  // A[row0] 可复用，但 B 不同列
Block 2 需要: A[row0, :], B[:, col2]  // A[row0] 可复用，但 B 不同列
Block 3 需要: A[row0, :], B[:, col3]  // A[row0] 可复用，但 B 不同列

问题：当 N 很大时，B 的不同列可能无法同时在 L2 cache 中
     导致：B[:, col0] 被 evict 后，下一行的 Block 4 还需要访问 B[:, col0]
```

### 5.2 Block Swizzle 解决方案

**核心思想**：将 Block 划分为多个 "Swizzle 组"，每组内的 Block 访问相邻的数据

```plain
// Block Swizzle 实现
const int bx = ((int) BLOCK_SWIZZLE) * blockIdx.z * gridDim.x + blockIdx.x;
const int by = blockIdx.y;
```

**Grid 配置**：

```plain
const int N_SWIZZLE = (N + stride - 1) / stride;  // stride = 2048 (默认)

dim3 grid(
    (div_ceil(N, BN) + N_SWIZZLE - 1) / N_SWIZZLE,  // gridDim.x
    div_ceil(M, BM),                                  // gridDim.y
    N_SWIZZLE                                         // gridDim.z
);
```

### 5.3 Swizzle 映射公式详解

设矩阵大小 `M=N=4096`, `BM=BN=128`, `stride=2048`:

```plain
计算参数:
- blocks_per_row = N / BN = 4096 / 128 = 32 blocks
- N_SWIZZLE = (4096 + 2048 - 1) / 2048 = 2
- gridDim.x = (32 + 2 - 1) / 2 = 16
- gridDim.y = 4096 / 128 = 32
- gridDim.z = 2
```

**映射表**：

| blockIdx.z | blockIdx.x | bx = z*16 + x | 实际列位置   |
| ---------- | ---------- | ------------- | ------------ |
| 0          | 0          | 0             | 列 0-127     |
| 0          | 1          | 1             | 列 128-255   |
| ...        | ...        | ...           | ...          |
| 0          | 15         | 15            | 列 1920-2047 |
| 1          | 0          | 16            | 列 2048-2175 |
| 1          | 1          | 17            | 列 2176-2303 |
| ...        | ...        | ...           | ...          |

### 5.4 Swizzle 效果对比

**传统调度**（无 Swizzle）：

```plain
GPU 调度顺序: 0 → 1 → 2 → 3 → ... → 31 (同一行)
              ↓
             32 → 33 → ... → 63 (下一行)

L2 Cache 行为:
- Block 0-31 逐个访问 B 的 32 列
- 当 Block 32 开始时，B[:, col0] 可能已被 evict
- Block 32 需要重新从 DRAM 加载 B[:, col0]
```

**Swizzle 调度**：

```plain
GPU 调度顺序 (N_SWIZZLE=2):
  z=0: 0 → 1 → 2 → ... → 15  (前 16 列)
  z=1: 16 → 17 → ... → 31    (后 16 列)

物理执行可能: 0, 16, 1, 17, 2, 18, ...（交错执行）

L2 Cache 行为:
- Block 0 和 Block 16 可能同时执行
- Block 0 访问 B[:, col0-15], Block 16 访问 B[:, col16-31]
- 两个 Block 共享相同的 A 行数据！
- 相邻执行的 Block 更可能复用 L2 cache 中的数据
```

### 5.5 可视化对比

```plain
传统调度：Block 按行顺序执行
┌─────────────────────────────────────────────────────┐
│  0 → 1 → 2 → 3 → 4 → 5 → ... → 31                  │ ← 同一行全部执行
├─────────────────────────────────────────────────────┤
│ 32 → 33 → 34 → ...                                 │ ← 换行，B 数据可能已 evict
└─────────────────────────────────────────────────────┘

Swizzle 调度：Block 按 "带" 交错执行
┌─────────────────────┬───────────────────────────────┐
│ z=0: 0,1,2,...,15   │ z=1: 16,17,18,...,31         │
├─────────────────────┼───────────────────────────────┤
│ 相邻 Block (0和16)  │ 可能同时在 L2 cache 中       │
│ 共享 A 的相同行！   │                               │
└─────────────────────┴───────────────────────────────┘
```

### 5.6 stride 参数的选择

```plain
template <const int BLOCK_SWIZZLE_STRIDE = 2048>
```

**stride = 2048 的选择依据**：

1. **L2 Cache 容量匹配**

- A100 L2 cache = 40 MB
- 一条带的 B 数据量: `stride × K × sizeof(half) = 2048 × 4096 × 2 = 16 MB`
- 加上 A 数据，总量仍可容纳在 L2 cache 中

1. **Block 数量平衡**

- `stride / BN = 2048 / 128 = 16 blocks` 为一组
- 16 个 Block 形成一个 "复用组"，共享 A 矩阵的相同行

1. **经验值**

- 太小：Swizzle 效果不明显
- 太大：超出 L2 cache 容量，导致 cache miss
- 2048 是在多种 GPU 上验证过的良好平衡点

### 5.7 Block Swizzle 的本质

**核心问题**：Block Swizzle 本质上是根据 Block 的执行顺序，通过**映射函数**改变 Block 计算的矩阵位置，以达到按顺序执行的 Block 能**最大化数据复用**。

```plain
映射函数: bx = blockIdx.z * gridDim.x + blockIdx.x

作用：将原本按行顺序执行的 Block，重新映射为按 "带" 交错执行
目的：使相邻执行的 Block 能够复用 L2 Cache 中的数据
```

**传统调度 vs Swizzle 调度**：

```plain
传统调度（无 Swizzle）：
- Block 0→1→2→...→31 连续执行同一行
- 每个 Block 读取不同的 A 行或 B 列
- L2 Cache 复用差，大量 cache miss

Swizzle 调度：
- Block 0 计算位置 (row=0, col=0)
- Block 1 计算位置 (row=0, col=16)  // 跳到另一条带
- Block 2 计算位置 (row=0, col=1)   // 回到第一条带
- Block 3 计算位置 (row=0, col=17)
- ...
- 相邻执行的偶数 Block (0,2,4,...) 在第一条带，复用相同的 A 行数据！
```

### 5.8 N_SWIZZLE 和 stride 的确定方法

#### 5.8.1 计算公式

```plain
N_SWIZZLE = (N + stride - 1) / stride;  // 即 ceil(N / stride)
```

其中 `stride = BLOCK_SWIZZLE_STRIDE = 2048`（默认值）

#### 5.8.2 stride 决定 "一条 Swizzle 带" 的宽度

```plain
               N 维度 (例如 4096)
    ←─────────────────────────────────→
    |     stride=2048    |    stride=2048    |
    |   (N_SWIZZLE=0)    |   (N_SWIZZLE=1)   |
    ├────────────────────┼──────────────────┤
    | block 0, 2, 4, ... | block 1, 3, 5,...|
M   | block 0, 2, 4, ... | block 1, 3, 5,...|
维  | ...                | ...              |
度  ├────────────────────┼──────────────────┤
    |                    |                  |
```

#### 5.8.3 为什么 stride = 2048？

**stride = 2048** 的选择基于以下考量：

1. **L2 Cache 大小匹配**

- A100 L2 cache = 40 MB
- 每个 Block 处理 128×128 = 16K 元素 = 32KB (half 类型)
- 一条带(stride=2048)内的 B 数据：`2048 × K × sizeof(half)`
- 对于 K=4096：`2048 × 4096 × 2 = 16MB`，适合 L2 cache

1. **与 Tile 大小的关系**

```plain
stride / BN = 2048 / 128 = 16 blocks
```

意味着每 16 个 Block 形成一个"复用组"，共享 A 矩阵的同一行 Tile

1. **实践经验值**

- 太小（如 512）：Swizzle 效果不明显，复用组太小
- 太大（如 8192）：超出 L2 cache 容量，导致 cache miss
- 2048 是多种 GPU 上验证过的良好平衡点

#### 5.8.4 N_SWIZZLE 计算示例

| 矩阵 N | stride | N_SWIZZLE | 每带 Block 数 | 说明                 |
| ------ | ------ | --------- | ------------- | -------------------- |
| 1024   | 2048   | 1         | 8             | 矩阵小，无需 swizzle |
| 2048   | 2048   | 1         | 16            | 刚好一条带           |
| 4096   | 2048   | 2         | 16            | 分成 2 条带          |
| 8192   | 2048   | 4         | 16            | 分成 4 条带          |
| 16384  | 2048   | 8         | 16            | 分成 8 条带          |

#### 5.8.5 如何调优 stride？

```cpp
// 可以尝试不同的值
BLOCK_SWIZZLE_STRIDE = 1024;  // 更小的复用组
BLOCK_SWIZZLE_STRIDE = 2048;  // 默认值，经验最优
BLOCK_SWIZZLE_STRIDE = 4096;  // 更大的复用组
```

**最优值取决于**：

- **L2 Cache 大小**：stride 对应的数据量不应超过 L2 大小
- **矩阵尺寸**：非常大的矩阵可能需要更大的 stride
- **GPU 架构**：不同 GPU 的 L2 cache 大小不同

| GPU      | L2 Cache | 推荐 stride |
| -------- | -------- | ----------- |
| RTX 3080 | 5 MB     | 1024~2048   |
| A100     | 40 MB    | 2048~4096   |
| H100     | 50 MB    | 2048~4096   |

**总结**：`N_SWIZZLE = 2` 并不是一个固定值，而是 `ceil(N / stride)` 计算得来。`stride = 2048` 是一个基于 L2 cache 大小和实践调优得到的经验值，确保同一 Swizzle 组内的 Block 能最大化复用 L2 cache 中的数据。

------

## 6. 完整代码流程

### 6.1 Kernel 入口

```plain
template<..., const int K_STAGE=2, const bool BLOCK_SWIZZLE=false>
__global__ void hgemm_mma_m16n8k16_mma2x4_warp4x4_stages_kernel(
    half* __restrict__ A,
    half* __restrict__ B, 
    half* __restrict__ C,
    int M, int N, int K) 
{
    // 1. Block Swizzle 坐标映射
    const int bx = ((int) BLOCK_SWIZZLE) * blockIdx.z * gridDim.x + blockIdx.x;
    const int by = blockIdx.y;
    
    // 2. 边界检查
    if (bx >= N / BN || by >= M / BM) return;
    
    // 3. 计算各种索引...
    // 4. Prologue: 预加载
    // 5. Main Loop: 流水线执行
    // 6. Epilogue: 排空流水线
    // 7. 存储结果到 Global Memory
}
```

### 6.2 Launch 宏定义

```plain
#define LAUNCH_16816_STAGE_SWIZZLE_MMA2x4_WARP4x4_KERNEL(stages, stride) \
{                                                                        \
  const int smem_max_size = (                                            \
    (stages) * BM * (BK + A_PAD) * WARP_TILE_K * sizeof(half) +          \
    (stages) * BK * (BN + B_PAD) * WARP_TILE_K * sizeof(half));          \
  cudaFuncSetAttribute(                                                  \
    hgemm_mma_m16n8k16_mma2x4_warp4x4_stages_kernel<                     \
      MMA_M, MMA_N, MMA_K, MMA_TILE_M, MMA_TILE_N,                       \
      WARP_TILE_M, WARP_TILE_N, WARP_TILE_K, A_PAD, B_PAD, (stages), true>,\
    cudaFuncAttributeMaxDynamicSharedMemorySize,                         \
    98304);                                                              \
  const int N_SWIZZLE = (N + (stride) - 1) / (stride);                   \
  dim3 block(NUM_THREADS);                                               \
  dim3 grid((div_ceil(N, BN) + N_SWIZZLE - 1) / N_SWIZZLE,               \
             div_ceil(M, BM),                                            \
             N_SWIZZLE);                                                 \
  hgemm_mma_m16n8k16_mma2x4_warp4x4_stages_kernel<...><<<                \
    grid, block, smem_max_size>>>(a, b, c, M, N, K);                     \
}
```

------

## 7. 性能优化要点

### 7.1 优化技术总结

| 优化技术                  | 实现方式             | 效果                        |
| ------------------------- | -------------------- | --------------------------- |
| **Multi-stage Pipeline**  | K_STAGE=2/3/4        | 隐藏 Global→Shared 访存延迟 |
| **cp.async**              | 异步拷贝指令         | Load 与 Compute 重叠        |
| **Block Swizzle**         | 重映射 Block 坐标    | 提升 L2 Cache 命中率        |
| **WARP_TILE_K=2**         | 每次处理 2 个 K-tile | 增加计算密度                |
| **Shared Memory Padding** | A_PAD=8, B_PAD=8     | 消除 Bank Conflict          |

### 7.2 性能提升预期

| 配置          | vs 基础版本 | 说明           |
| ------------- | ----------- | -------------- |
| K_STAGE=2     | +5~15%      | 基本流水线     |
| K_STAGE=3     | +8~20%      | 更深流水线     |
| Block Swizzle | +3~10%      | 大矩阵效果明显 |
| 组合优化      | +15~30%     | 最佳配置       |

### 7.3 适用场景

- **推荐使用 stages kernel**：

- 矩阵尺寸 ≥ 2048
- K 维度较大（访存延迟明显）
- GPU 计算能力 ≥ 8.0 (支持 cp.async)

- **推荐启用 Block Swizzle**：

- N 维度 ≥ 2048
- L2 cache 压力大的场景
- 多 SM 并行度高的情况

------

## 附录：关键代码片段

### A. cp.async 宏定义

```plain
#define CP_ASYNC_CG(dst, src, bytes) \
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], %2;\n" \
        :: "r"(dst), "l"(src), "n"(bytes))

#define CP_ASYNC_COMMIT_GROUP() \
    asm volatile("cp.async.commit_group;\n" ::)

#define CP_ASYNC_WAIT_GROUP(N) \
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N))
```

### B. ldmatrix 宏定义

```plain
#define LDMATRIX_X4(R0, R1, R2, R3, addr) \
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" \
        : "=r"(R0), "=r"(R1), "=r"(R2), "=r"(R3) : "r"(addr))

#define LDMATRIX_X2_T(R0, R1, addr) \
    asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n" \
        : "=r"(R0), "=r"(R1) : "r"(addr))
```

### C. MMA 指令宏定义

```plain
#define HMMA16816(RD0, RD1, RA0, RA1, RA2, RA3, RB0, RB1, RC0, RC1) \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 \
        {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n" \
        : "=r"(RD0), "=r"(RD1) \
        : "r"(RA0), "r"(RA1), "r"(RA2), "r"(RA3), \
          "r"(RB0), "r"(RB1), "r"(RC0), "r"(RC1))
```

------

## 参考资料

1. [NVIDIA PTX ISA - Asynchronous Copy](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async)
2. [NVIDIA PTX ISA - Matrix Fragments](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#matrix-fragments-for-mma-m16n8k16-with-floating-point-type)
3. [CUTLASS - Efficient GEMM](https://github.com/NVIDIA/cutlass)
4. [NVIDIA Developer Blog - Optimizing Matrix Multiplication](https://developer.nvidia.com/blog/)