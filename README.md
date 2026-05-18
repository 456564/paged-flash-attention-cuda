# Paged Flash Attention CUDA

从 [Flash Attention](https://github.com/456564/flash-attention-cuda) 扩展，在 K/V 全局内存读取处加入 `block_table` 查表，实现 vLLM 风格的 PagedAttention。

## 核心改动

Flash Attention kernel 只改 2 处 K/V load，其余算法不触动：

```cpp
// 原：连续存储
KV_tile[idx] = K[(kv_start + row) * head_dim_half + col];

// 改：block_table 查表
int logical_pos = kv_start + row;
int block_idx = block_table[logical_pos / block_size];
int offset_in_block = logical_pos % block_size;
int physical_offset = (block_idx * N_KV_HEADS + head_kv) * block_size * head_dim_half
                     + offset_in_block * head_dim_half + col;
KV_tile[idx] = kv_cache[physical_offset];
```

K 从 pool 前半读，V 加 `pool_half_size` 从后半读。

## 参数

| 参数 | 值 |
|------|-----|
| SEQ_LEN | 256 |
| HEAD_DIM | 64 |
| N_Q_HEADS / N_KV_HEADS | 14 / 2 (GQA ratio=7) |
| BLOCK_SIZE | 16 |
| Br / Bc | 32 / 64 |

## 编译运行

```bash
nvcc -arch=sm_87 -O3 paged_flash_attn.cu -o paged_flash_attn
./paged_flash_attn
```

## 验证

```
Paged Flash GPU vs CPU 最大误差: 0.000014  (FP16 精度, ≤ 1e-2)
```

## 相关

- 基座项目：[flash-attention-cuda](https://github.com/456564/flash-attention-cuda)
- 论文：vLLM [PagedAttention](https://arxiv.org/abs/2309.06180), Flash [Attention](https://arxiv.org/abs/2205.14135)
