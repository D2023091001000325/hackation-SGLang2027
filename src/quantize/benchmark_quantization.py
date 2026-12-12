# -*- coding: utf-8 -*-
"""Quantization benchmark: AWQ/FP8/GPTQ speed-vram-accuracy."""
import time, torch
from sglang import Runtime

MODELS = {
    "Qwen2.5-7B-AWQ": {"quant": "awq"},
    "Qwen2.5-14B-AWQ": {"quant": "awq"},
    "Qwen2.5-32B-AWQ": {"quant": "awq"},
}

PROMPTS = [
    "Explain LLM inference optimization in one sentence.",
    "List three quantization methods and compare.",
]

def benchmark(model_path, quantization, context_length=8192):
    runtime = Runtime(
        model_path=model_path, quantization=quantization,
        tp=1, mem_fraction_static=0.90, context_length=context_length,
    )
    results = []
    for prompt in PROMPTS:
        start = time.time()
        output = runtime.generate([prompt])
        elapsed = time.time() - start
        tokens = len(output[0]) if output else 0
        tps = tokens / elapsed if elapsed > 0 else 0
        results.append({"prompt": prompt[:30], "tokens": tokens, "elapsed_s": round(elapsed, 2), "tps": round(tps, 1)})
    vram = torch.cuda.memory_allocated() / 1024**3
    runtime.shutdown()
    return results, round(vram, 1)

if __name__ == "__main__":
    print("=" * 60)
    print("SGLang Quantization Benchmark")
    print("=" * 60)
    for model_name, config in MODELS.items():
        print(f"\n--- {model_name} ---")
        results, vram = benchmark(model_name, config["quant"])
        print(f"VRAM: {vram} GB")
        for r in results:
            print(f"  {r['prompt']}... -> {r['tps']} tok/s ({r['elapsed_s']}s)")
