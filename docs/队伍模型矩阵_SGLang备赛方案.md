# 队伍诗词模型矩阵 + SGLang 推理优化备赛方案

## 一、队伍已有模型资产（6个诗词 Transformer 变体）

| 模型 | 架构创新 | ModelScope | 在线体验 |
|------|---------|------------|---------|
| Standard Transformer | 基线 | Poetry-Standard-Transformer | demo |
| Loop Transformer | 权重共享循环——同一层跑两遍，参数不翻倍增加计算深度 | Poetry-Loop-Transformer | demo |
| QCL-Loop Transformer | 问题条件化链路权重循环——按问题类型动态选择循环路径 | QCL-Loop | demo |
| Loop-PNN V7.1 | 物理路线——物理信息神经网络+循环 | AetherPoem-PNN | demo |
| AetherFold v0.5 | 折叠物理路线——折叠物理信息神经网络 | AetherFold-v05 | demo |
| SharedDict-Loop Transformer | 全局共享权重解析调制循环——全局字典共享+循环调制 | SharedDict-Loop | demo |

**队伍特色**：不是从零训练大模型，而是在 Transformer 架构层面做创新——Loop Transformer（权重共享循环）是 2026 年 11 月智谱 GLM-5.4 才落地的前沿架构，队伍已提前做了 6 个变体。

## 二、SGLang + 队伍模型结合方案

### 2.1 SGLang 推理优化适配队伍模型

| 队伍模型 | SGLang 优化点 | 预期效果 |
|---------|------------|---------|
| Loop Transformer | RadixAttention 前缀缓存——循环层共享前缀自动复用 | 循环推理多轮场景吞吐+30% |
| QCL-Loop Transformer | 结构化生成——按问题类型约束输出格式 | JSON约束解码保证诗词格式 |
| Loop-PNN V7.1 | 连续批处理——物理路线多请求组批 | 物理仿真场景批量推理 |
| SharedDict-Loop | KV缓存优化——全局字典共享减少重复计算 | 共享字典场景显存省20% |

### 2.2 量化方案（RTX 5090 24GB）

| 模型规模 | 推荐量化 | 显存 | 速度 | 说明 |
|---------|---------|------|------|------|
| 队伍7B级模型 | AWQ | ~6GB | 40+ t/s | 全显存，精度最优 |
| 队伍14B级模型 | AWQ | ~10GB | 25-30 t/s | 全显存 |
| 队伍32B级模型 | AWQ | ~21GB | 10-15 t/s | 全显存刚好 |
| 队伍32B级模型 | FP8 | ~23GB | 12-18 t/s | RTX 5090原生支持 |
| 队伍70B级模型 | AWQ | ~40GB | 需卸载16GB到64GB内存 | 3-5 t/s |

### 2.3 黑客松核心创新点（评委视角）

1. **Loop Transformer + SGLang RadixAttention**——循环推理场景的前缀缓存实测数据
   - 传统Transformer：KV缓存随层数线性增长
   - Loop Transformer：循环层共享KV，RadixAttention自动复用——实测对比数据

2. **诗词结构化生成 DSL**——约束解码保证输出格式
   - 用SGLang结构化生成定义诗词输出约束（体裁/韵脚/字数）
   - 队伍6个模型 × 约束解码 = 6种风格的诗词生成Demo

3. **量化选型决策树**——队伍模型 × AWQ/FP8/GPTQ 三维对比
   - 7B/14B/32B × AWQ/FP8/GPTQ = 9组对比数据
   - 精度-速度-显存三维可视化

4. **单卡极限**——24GB显存跑32B全显存
   - 队伍32B模型 AWQ量化全显存跑通
   - 长上下文（32K）+ RadixAttention 实测

5. **架构创新 vs 推理优化**——队伍特色差异化
   - 不是"用现成模型跑推理"，而是"自研架构+推理优化"双轮驱动
   - Loop Transformer是2026年11月智谱GLM-5.4才落地的架构，队伍已做6个变体

## 三、黑客松每日计划（1.11-1.17）

| 日期 | 任务 | 产出 | 队伍模型结合 |
|------|------|------|------------|
| 1.11 | 环境搭建+跑通Standard Transformer | 基础环境 | Standard Transformer AWQ |
| 1.12 | 跑通Loop Transformer+SGLang | 循环推理验证 | Loop Transformer AWQ |
| 1.13 | RadixAttention优化实验 | 前缀缓存对比 | Loop Transformer + RadixAttention |
| 1.14 | 结构化生成+诗词约束 | JSON诗词Demo | QCL-Loop + 约束解码 |
| 1.15 | 量化对比 AWQ/FP8/GPTQ | 量化对比表 | 6模型 × 3量化 = 18组 |
| 1.16 | 长上下文+性能调优 | 调优参数 | SharedDict-Loop 长上下文 |
| 1.17 | 整理提交 | 代码+报告 | 6模型全档位 |

## 四、提交物清单

- GitHub代码仓库（sglang-poetry-demo）
- 技术报告（Markdown/PDF）
- 性能对比数据表（6模型 × 3量化 × 3指标）
- 诗词结构化生成Demo（6风格 × 约束解码）

## 五、与已有赛事联动

| 赛事 | 队伍模型+SGLang复用 |
|------|-------------------|
| 雾客松(1.22-24) | Loop Transformer方法论迁移到Agent安全 |
| AI智能体争霸赛(4.15-5.31) | Agent安全系统底层用SGLang推理 |
| 挑战杯 | SGLang推理优化作为技术背书 |
| 三创赛 | 量化选型决策树作为技术文档 |
| IGARSS | 时空GNN+SGLang推理优化 |

## 六、硬件

- GPU: RTX 5090 Laptop (24GB GDDR7)
- 内存: 64GB DDR5
- 存储: 2TB SSD（放6个模型 × 3量化 = 18个模型文件，约200GB）
