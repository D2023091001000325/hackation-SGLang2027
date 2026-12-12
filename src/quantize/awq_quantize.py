# -*- coding: utf-8 -*-
"""AWQ quantization script."""
import argparse, subprocess, sys

def quantize(model_name, output_dir="./models", w_bit=4, group_size=128):
    output_path = f"{output_dir}/{model_name}-AWQ"
    cmd = [
        sys.executable, "-m", "sglang.quantization.awq",
        "--model-path", f"Qwen/{model_name}-Instruct",
        "--output-path", output_path,
        "--w-bit", str(w_bit),
        "--group-size", str(group_size),
    ]
    print(f"Quantizing: {model_name} -> {output_path}")
    subprocess.run(cmd, check=True)
    print(f"Done: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--w-bit", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--output", default="./models")
    args = parser.parse_args()
    quantize(args.model, args.output, args.w_bit, args.group_size)
