#!/usr/bin/env python3
"""Compare local MLX decoder inference with an independent CPU PyTorch forward.

Optional manual diagnostic only. Requires numpy, torch and safetensors.
No downloads. The upstream checkpoint and all intermediate files stay local.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from convert_weights import convert_checkpoint_file


def reference(source: Path, latent: np.ndarray) -> np.ndarray:
    """Execute the original decoder layout without the MLX conversion mapping."""
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file as load_torch

    weights = load_torch(source, device="cpu")

    def conv(x, name):
        # Use float32 CPU convolution and round back at each FP16 boundary.
        return F.conv3d(x.float(), weights[name + ".weight"].float(),
                        weights[name + ".bias"].float(), padding=1).to(x.dtype)

    def norm(x, name):
        y = F.layer_norm(x.movedim(1, -1).float(), (x.shape[1],),
                         weights[name + ".weight"], weights[name + ".bias"])
        return y.movedim(-1, 1).to(x.dtype)

    def residual(x, name):
        h = conv(F.silu(norm(x, name + ".norm1")), name + ".conv1")
        return x + conv(F.silu(norm(h, name + ".norm2")), name + ".conv2")

    x = conv(torch.from_numpy(latent).movedim(-1, 1), "input_layer").half()
    for i in range(2):
        x = residual(x, f"middle_block.{i}")
    for i in range(8):
        if i in (2, 5):
            x = conv(x, f"blocks.{i}.conv")
            b, c, d, h, w = x.shape
            x = x.reshape(b, c // 8, 2, 2, 2, d, h, w).permute(0, 1, 5, 2, 6, 3, 7, 4)
            x = x.reshape(b, c // 8, 2 * d, 2 * h, 2 * w)
        else:
            x = residual(x, f"blocks.{i}")
    logits = conv(F.silu(norm(x.float(), "out_layer.0")), "out_layer.2")
    return logits.movedim(1, -1).numpy()


def compare(expected, result):
    """Report continuous logit error and exact voxel agreement separately."""
    actual = result["logits"]
    if actual.shape != expected.shape or actual.dtype != np.float32:
        raise ValueError("unexpected MLX logits layout")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("nonfinite logits")
    delta = actual.astype(np.float64) - expected
    report = {"rmse": float(np.sqrt(np.mean(delta ** 2))),
              "max_abs": float(np.abs(delta).max())}
    for side in (32, 64):
        ratio = 64 // side

        def occupancy(logits):
            return (logits > 0).reshape(1, side, ratio, side, ratio, side, ratio).any((2, 4, 6))

        target = occupancy(expected)
        observed = occupancy(actual)
        coords = result[f"coords_{side}"]
        if coords.dtype != np.int32 or not np.array_equal(coords, np.argwhere(observed)):
            raise ValueError(f"MLX coordinate ordering or pooling mismatch for {side}")
        union = int((target | observed).sum())
        report[str(side)] = {
            "torch": int(target.sum()), "mlx": int(observed.sum()),
            "disagreements": int((target ^ observed).sum()),
            "iou": int((target & observed).sum()) / union if union else None,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Original ss_dec_conv3d_16l8_fp16.safetensors")
    parser.add_argument("--cli", required=True, type=Path, help="Built TRELLIS2CLI executable")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--scale", default=2.0, type=float,
                        help="Noise amplitude (default 2 to exercise the occupancy threshold)")
    parser.add_argument("--latent", type=Path, help="Optional FP32 latent safetensors instead of seeded noise")
    args = parser.parse_args()
    shape = (1, 16, 16, 16, 8)
    if args.latent:
        latent = load_file(args.latent)["latent"]
    else:
        latent = np.random.default_rng(args.seed).standard_normal(shape, dtype=np.float32) * np.float32(args.scale)
    if latent.dtype != np.float32 or latent.shape != shape or not np.isfinite(latent).all():
        parser.error(f"expected finite FP32 latent {shape}")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        decoder = root / "decoder.safetensors"
        inputs = root / "input.safetensors"
        output = root / "output.safetensors"
        convert_checkpoint_file(args.source, decoder, key="sparse_structure_decoder")
        save_file({"latent": latent}, inputs)
        subprocess.run([args.cli.resolve(), "--decode-sparse", decoder, inputs, output], check=True,
                       stdout=subprocess.DEVNULL)
        report = compare(reference(args.source, latent), load_file(output))
        report["input"] = str(args.latent) if args.latent else {"seed": args.seed, "scale": args.scale}
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
