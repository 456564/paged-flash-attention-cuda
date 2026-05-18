# CLAUDE.md — PagedAttention from Scratch

## 环境

- **设备/平台**：Jetson Orin Nano Super (JetPack 6, CUDA 12.6 sm_87)
- **核心依赖**：CUDA Toolkit, nvcc
- **项目路径**：D:\download\code\paged-attention-from-scratch
- **GitHub**: https://github.com/456564/paged-flash-attention-cuda

## 常用命令

```bash
# 编译
nvcc -arch=sm_87 -O3 paged_flash_attn.cu -o paged_flash_attn

# 运行
./paged_flash_attn

# Nsight profiling
sudo /usr/local/cuda-12.6/bin/ncu --set full --launch-skip 305 --launch-count 10 -o paged_attn_ncu ./paged_flash_attn
sudo /usr/local/cuda-12.6/bin/ncu --import paged_attn_ncu.ncu-rep --print-summary per-kernel
```

## 架构

基于 [flash-attention-cuda](https://github.com/456564/flash-attention-cuda) (flash_attn_mini_s1.cu)，只改 2 处 K/V load：

```
block_table[logical_pos / BLOCK_SIZE] → physical_offset → kv_cache[physical_offset]
```

## 关键坑

| 坑 | 解决 |
|----|------|
| KV cache pool 分页后地址计算 | 逻辑 token → block_table 查表 → 物理 block → block 内偏移 |
| block_table 乱序时数据对不上 | kv_cache 填充也走 block_table 查表，和 kernel 读法一致 |

## 验证结果

| 测试 | 误差 |
|------|------|
| 顺序 block_table (i→i) | 0.000014 |
| 乱序 block_table (shuffle) | 0.000015 |

## 进度

详见 [PROGRESS.md](PROGRESS.md)
