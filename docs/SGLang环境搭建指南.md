# SGLang 环境搭建指南

## 硬件要求
- GPU: RTX 5090 Laptop (24GB GDDR7)
- 内存: 64GB DDR5
- 存储: 2TB SSD
- Python: 3.10+

## 安装步骤

### 1. 确认 CUDA
nvidia-smi

### 2. 创建虚拟环境
conda create -n sglang python=3.10
conda activate sglang

### 3. 安装 SGLang
pip install sglang[all]

### 4. 验证
python -c "import sglang; print(sglang.__version__)"

## 硬件适配矩阵

| 模型 | 量化 | 显存占用 | 24GB显存 | 预期速度 |
|------|------|---------|---------|---------|
| Qwen2.5-7B | AWQ | ~6GB | OK | 40+ t/s |
| Qwen2.5-14B | AWQ | ~10GB | OK | 25-30 t/s |
| Qwen2.5-32B | AWQ | ~21GB | OK | 10-15 t/s |
| Qwen2.5-32B | FP8 | ~23GB | OK | 12-18 t/s |
| Qwen2.5-72B | AWQ | ~40GB | 需卸载16GB | 3-5 t/s |

## 一键启动

# 7B AWQ
python -m sglang.launch_server --model-path Qwen/Qwen2.5-7B-Instruct-AWQ --quantization awq --tp 1 --mem-fraction-static 0.85 --context-length 32768

# 14B AWQ
python -m sglang.launch_server --model-path Qwen/Qwen2.5-14B-Instruct-AWQ --quantization awq --tp 1 --mem-fraction-static 0.85 --context-length 32768

# 32B AWQ
python -m sglang.launch_server --model-path Qwen/Qwen2.5-32B-Instruct-AWQ --quantization awq --tp 1 --mem-fraction-static 0.90 --context-length 16384
