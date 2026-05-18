# CLAUDE.md — PagedAttention from Scratch

## 环境

- **设备/平台**：Jetson Orin Nano Super (JetPack 6, CUDA 12.6 sm_87)
- **核心依赖**：CUDA Toolkit, nvcc
- **项目路径**：D:\download\code\paged-attention-from-scratch

## 常用命令

```bash
# 编译
nvcc -arch=sm_87 -O3 paged_flash_attn.cu -o paged_flash_attn

# 运行
./paged_flash_attn
```

## 关键坑

| 坑 | 解决 |
|----|------|
| KV cache pool 分页后地址计算 | 用 block_table 查表，逻辑 token → 物理 block → block 内偏移 |

## 进度

详见 [PROGRESS.md](PROGRESS.md)
