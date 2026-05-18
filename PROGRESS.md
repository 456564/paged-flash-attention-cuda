# PROGRESS.md — PagedAttention from Scratch

## 当前状态：完成

PagedAttention 项目实现和验证全部完成。

## 已完成

- [x] 项目骨架创建
- [x] 复制 s1 kernel → paged_flash_attn.cu，加 BLOCK_SIZE 常量
- [x] Kernel 签名改动（K/V → kv_cache + block_table + pool_half_size）
- [x] K load 加 block_table 查表
- [x] V load 加 block_table 查表 + pool_half_size
- [x] CPU 参考（paged 版）
- [x] Host 代码（kv_cache pool + block_table + 两组测试）
- [x] 顺序 block_table 验证：误差 0.000014
- [x] 乱序 block_table 验证：误差 0.000015
- [x] Nsight profiling 数据采集
- [x] GitHub 推送

## 下一步

- vLLM 整体架构学习（prefill/decode、continuous batching）
- 新 CUDA 算子（RMSNorm、RoPE）
- 面试准备

## 基准数据

| 指标 | 值 | 日期 |
|------|-----|------|
| GPU vs CPU 误差（顺序） | 0.000014 | 2026-05-18 |
| GPU vs CPU 误差（乱序） | 0.000015 | 2026-05-18 |
| 单次耗时（非 profiling） | ~10.9 ms | 2026-05-18 |
