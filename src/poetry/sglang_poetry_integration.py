# -*- coding: utf-8 -*-
"""
SGLang + Poetry Loop Transformer 推理集成脚本
队伍特色：自研Loop Transformer架构 + SGLang推理优化
"""
import json
from sglang import Runtime

# 队伍模型列表（ModelScope路径）
TEAM_MODELS = {
    "standard": {
        "path": "DreamStarPaint/Poetry-Standard-Transformer",
        "quant": "awq",
        "description": "基线Transformer",
    },
    "loop": {
        "path": "DreamStarPaint/Poetry-Loop-Transformer",
        "quant": "awq",
        "description": "权重共享循环Transformer",
    },
    "qcl_loop": {
        "path": "DreamStarPaint/QCL-Loop",
        "quant": "awq",
        "description": "问题条件化链路权重循环",
    },
    "loop_pnn": {
        "path": "DreamStarPaint/AetherPoem-PNN",
        "quant": "awq",
        "description": "物理路线循环",
    },
    "aetherfold": {
        "path": "DreamStarPaint/AetherFold-v05",
        "quant": "awq",
        "description": "折叠物理路线",
    },
    "shareddict": {
        "path": "DreamStarPaint/SharedDict-Loop",
        "quant": "awq",
        "description": "全局共享权重解析调制循环",
    },
}

# 诗词输出约束（结构化生成DSL）
POETRY_CONSTRAINTS = {
    "五言绝句": {
        "type": "regex",
        "pattern": r"^[\u4e00-\u9fff]{5}\n[\u4e00-\u9fff]{5}\n[\u4e00-\u9fff]{5}\n[\u4e00-\u9fff]{5}$",
    },
    "七言绝句": {
        "type": "regex",
        "pattern": r"^[\u4e00-\u9fff]{7}\n[\u4e00-\u9fff]{7}\n[\u4e00-\u9fff]{7}\n[\u4e00-\u9fff]{7}$",
    },
    "JSON格式": {
        "type": "json",
        "schema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "author": {"type": "string"},
                "style": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["title", "style", "content"],
        },
    },
}

def generate_poetry(model_key, prompt, constraint_key="JSON格式"):
    """用队伍模型生成诗词（SGLang推理+结构化生成）"""
    model = TEAM_MODELS.get(model_key)
    if not model:
        raise ValueError(f"未知模型: {model_key}")

    runtime = Runtime(
        model_path=model["path"],
        quantization=model["quant"],
        tp=1,
        mem_fraction_static=0.90,
        context_length=16384,
        # RadixAttention 默认启用——循环推理前缀缓存
        disable_radix_cache=False,
    )

    constraint = POETRY_CONSTRAINTS.get(constraint_key, POETRY_CONSTRAINTS["JSON格式"])

    result = runtime.generate(
        [f"{prompt}\n请按{constraint_key}格式输出"],
        constraint=constraint,
    )

    runtime.shutdown()
    return result

if __name__ == "__main__":
    # Demo: 用Loop Transformer生成五言绝句
    print("=" * 60)
    print("SGLang + Poetry Loop Transformer Demo")
    print("=" * 60)

    prompt = "请以'秋夜'为主题创作一首五言绝句"
    result = generate_poetry("loop", prompt, "五言绝句")
    print(f"\nLoop Transformer 输出:\n{result[0] if result else '无输出'}")

    # Demo: 用QCL-Loop生成JSON格式诗词
    prompt2 = "请以'春风'为主题创作一首诗，JSON格式输出"
    result2 = generate_poetry("qcl_loop", prompt2, "JSON格式")
    print(f"\nQCL-Loop Transformer 输出:\n{result2[0] if result2 else '无输出'}")
