# PROGRESS.md — PagedAttention from Scratch

## 当前状态

在 flash_attn_mini_s1.cu 基础上加 block_table 查表，实现 PagedAttention。

## 已完成

- 项目骨架创建

## 下一步

- 复制 s1 kernel → paged_flash_attn.cu
- 修改 K/V 加载处加 block_table 查表

## 基准数据

| 指标 | 值 | 日期 |
|------|-----|------|
| -- | -- | ---- |
