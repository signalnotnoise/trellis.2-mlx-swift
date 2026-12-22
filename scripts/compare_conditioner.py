#!/usr/bin/env python3
"""Compare a Swift --trace-condition export to local Transformers DINOv3 on CPU."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file


def validate(trace):
    shapes = {"pixels": (1, 512, 512, 3), "conditioning": (1, 1029, 1024)}
    if set(trace) != set(shapes):
        raise ValueError("expected pixels and conditioning from --trace-condition")
    for name, shape in shapes.items():
        value = trace[name]
        if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"expected finite FP32 {name} with shape {shape}")


def compare(expected, actual):
    if expected.shape != actual.shape or not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("expected matching finite tokens")
    delta = expected.astype(np.float64) - actual
    return {"rmse": float(np.sqrt(np.mean(delta ** 2))), "max_abs": float(np.max(np.abs(delta)))}


def reference(source, pixels):
    import torch
    from safetensors.torch import load_file as load_torch
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    config = DINOv3ViTConfig.from_json_file(str(source.with_name("config.json")))
    model = DINOv3ViTModel(config)
    model.load_state_dict(load_torch(source), strict=True)
    # TRELLIS consumes the final hidden state with unlearned layer normalization.
    model.norm = torch.nn.LayerNorm(config.hidden_size, eps=1e-5, elementwise_affine=False)
    model.eval()
    with torch.inference_mode():
        image = torch.from_numpy(pixels).permute(0, 3, 1, 2).contiguous()
        return model(pixel_values=image).last_hidden_state.numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Local model.safetensors beside config.json")
    parser.add_argument("--trace", required=True, type=Path)
    args = parser.parse_args()
    trace = load_file(args.trace)
    validate(trace)
    expected = reference(args.source, trace["pixels"])
    actual = trace["conditioning"]
    report = {"all": compare(expected, actual)}
    for name, section in (("cls", slice(0, 1)), ("registers", slice(1, 5)), ("patches", slice(5, None))):
        report[name] = compare(expected[:, section], actual[:, section])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
