#!/usr/bin/env python3
"""Manual TRELLIS.2 sparse flow comparison, using local weights and PyTorch MPS.

Run outside CI. The optional output directory must be new. Both backends
receive identical float32 noise and image features, with zero negative tokens.
"""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from safetensors.numpy import load_file, save_file

from compare_sparse_decoder import compare as compare_grids
from convert_weights import convert_checkpoint_file


SHAPE = (1, 16, 16, 16, 8)


def inputs(seed, *, zero_conditioning=False):
    """Match the feature shape and per-token normalization of DINOv3 ViT-L/16."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(SHAPE, dtype=np.float32)
    if zero_conditioning:
        return {"noise": noise, "conditioning": np.zeros((1, 1029, 1024), dtype=np.float32)}
    features = rng.standard_normal((1, 1029, 1024), dtype=np.float32)
    features -= features.mean(axis=-1, keepdims=True)
    features /= np.sqrt(features.var(axis=-1, keepdims=True) + 1e-5)
    return {"noise": noise, "conditioning": features}


def metrics(reference, actual):
    for array in (reference, actual):
        if array.shape != SHAPE or array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError("expected finite FP32 latent [1,16,16,16,8]")
    a, b = (x.flatten().astype(np.float64) for x in (reference, actual))
    difference = a - b
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return {
        "rmse": float(np.sqrt(np.mean(difference ** 2))),
        "max_abs": float(np.abs(difference).max()),
        "cosine": float(np.dot(a, b) / denominator) if denominator else None,
    }


def trajectory_metrics(expected, actual):
    """Compare independent post-update states, excluding initial noise."""
    if expected.shape != (12, *SHAPE) or actual.shape != expected.shape:
        raise ValueError("expected 12 post-step states per sampler")
    return [{"step": i + 1, **metrics(a, b)} for i, (a, b) in enumerate(zip(expected, actual))]


def reference(source, batch, *, trace=False, replay=None, probe=None, fp32=False):
    """Independent PyTorch implementation of the 12-step sparse preset."""
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file as load_torch

    weights = load_torch(source, device="cpu")
    if len(weights) != 640 or any(t.dtype != torch.bfloat16 for t in weights.values()):
        raise ValueError("expected 640 BF16 sparse flow parameters")
    # Upstream keeps time, input and output projections in float32.
    dtype = torch.float32 if fp32 else torch.bfloat16
    weights = {k: v.to("mps", dtype=dtype if k.startswith("blocks.") else torch.float32)
               for k, v in weights.items()}
    grid = torch.cartesian_prod(*[torch.arange(16)] * 3).float()
    inv = 10000 ** (-torch.arange(21).float() / 21)
    angles = F.pad((grid[..., None] * inv).flatten(1), (0, 1))[:, None, :]
    cos, sin = angles.cos().to("mps"), angles.sin().to("mps")
    frequencies = torch.exp(-math.log(10000) * torch.arange(128).float() / 128).to("mps")

    def linear(x, name):
        return F.linear(x, weights[name + ".weight"], weights[name + ".bias"])

    def attention(x, name, context=None):
        def normalize(tensor, key):
            t = tensor.reshape(1, -1, 12, 128)
            scale = weights[name + "." + key + "_rms_norm.gamma"].float()
            t = (F.normalize(t.float(), dim=-1) * scale * math.sqrt(128)).to(dtype)
            if context is None:
                real, imag = t.float().reshape(1, -1, 12, 64, 2).unbind(-1)
                t = torch.stack((real * cos - imag * sin, real * sin + imag * cos), -1)
                t = t.flatten(-2).to(dtype)
            return t.transpose(1, 2)

        if context is None:
            q, k, v = linear(x, name + ".to_qkv").chunk(3, -1)
        else:
            q = linear(x, name + ".to_q")
            k, v = linear(context, name + ".to_kv").chunk(2, -1)
        v = v.reshape(1, -1, 12, 128).transpose(1, 2)
        result = F.scaled_dot_product_attention(normalize(q, "q"), normalize(k, "k"), v)
        return linear(result.transpose(1, 2).reshape_as(x), name + ".to_out")

    def predict(state, t, context):
        phase = float(1000 * t) * frequencies
        time_input = torch.cat((phase.cos(), phase.sin()))[None]
        time_hidden = linear(F.silu(linear(time_input, "t_embedder.mlp.0")), "t_embedder.mlp.2")
        modulation = linear(F.silu(time_hidden), "adaLN_modulation.1").to(dtype)
        x = linear(state.reshape(1, -1, 8), "input_layer").to(dtype)
        if probe is not None:
            modulation = probe("modulation", modulation)
            x = probe("input", x)

        def block(x, i, *, split=False):
            prefix = f"blocks.{i}."
            mod = modulation + weights[prefix + "modulation"]
            shift, scale, gate, shift_ff, scale_ff, gate_ff = mod[:, None].chunk(6, -1)
            h = F.layer_norm(x.float(), (1536,), eps=1e-6).to(dtype)
            x = x + gate * attention(h * (1 + scale) + shift, prefix + "self_attn")
            if split:
                x = probe("block_0_self", x)
            h = F.layer_norm(x.float(), (1536,), weights[prefix + "norm2.weight"].float(),
                             weights[prefix + "norm2.bias"].float(), eps=1e-6)
            x = x + attention(h.to(dtype), prefix + "cross_attn", context)
            if split:
                x = probe("block_0_cross", x)
            h = F.layer_norm(x.float(), (1536,), eps=1e-6).to(dtype)
            h = linear(h * (1 + scale_ff) + shift_ff, prefix + "mlp.mlp.0")
            # PyTorch MPS computes BF16 tanh-GELU with low-precision intermediates
            # (~30% element error vs PyTorch CPU/CUDA). Promote to FP32 and round
            # once back to match PyTorch CPU/CUDA and Swift MLX.
            return x + gate_ff * linear(F.gelu(h.float(), approximate="tanh").to(dtype), prefix + "mlp.mlp.2")

        if probe is not None:
            # Extra replay isolates each residual without altering the whole-block comparison.
            probe("block_0_ff", block(x, 0, split=True))
        for i in range(30):
            x = block(x, i)
            if probe is not None:
                x = probe(f"block_{i}", x)
        return linear(F.layer_norm(x.float(), (1536,)), "out_layer").reshape(SHAPE)

    with torch.inference_mode():
        x = torch.from_numpy(batch["noise"]).to("mps")
        tokens = torch.from_numpy(batch["conditioning"]).to("mps", dtype=dtype)
        blank = torch.zeros_like(tokens)
        zero_tokens = not np.any(batch["conditioning"])
        states = []
        steps = np.linspace(1, 0, 13)
        steps = 5 * steps / (1 + 4 * steps)
        if probe is not None:
            return predict(x, steps[-2], tokens).cpu().numpy()
        for index, (t, prev) in enumerate(zip(steps, steps[1:])):
            # For local error, both backends must start each update from the same state.
            if replay is not None and index:
                x = torch.from_numpy(replay[index - 1]).to("mps")
            positive = predict(x, t, tokens)
            velocity = positive
            if t >= 0.6:
                # Identical conditioning makes both deterministic predictions equal.
                # Preserve the guidance arithmetic, including its FP32 rounding.
                negative = positive if zero_tokens else predict(x, t, blank)
                guided = 7.5 * positive - 6.5 * negative
                base, scale = (1 - 1e-5) * x, float(1e-5 + (1 - 1e-5) * t)
                clean = base - scale * guided
                ratio = (base - scale * positive).std() / clean.std()
                velocity = (base - (0.7 * (clean * ratio) + 0.3 * clean)) / scale
            x = x - float(t - prev) * velocity
            if trace:
                states.append(x)
            torch.mps.synchronize()
            print(f"PyTorch step {index + 1}/12", file=sys.stderr, flush=True)
        return (torch.stack(states) if trace else x).cpu().numpy()


def verify_coordinates(direct, staged):
    """Require exact equality to the selected, validated MLX grid including row order."""
    if set(direct) not in ({"coords_32"}, {"coords_64"}):
        raise ValueError("expected a single coords_32 or coords_64 tensor")
    name, rows = next(iter(direct.items()))
    if rows.dtype != np.int32 or rows.ndim != 2 or rows.shape[1] != 4:
        raise ValueError(f"expected Int32 {name} [N,4]")
    if not np.array_equal(rows, staged[name]):
        raise ValueError(f"{name} differs from staged MLX output, check the image, seed and checkpoints")
    return {"grid": name, "matched_rows": len(rows)}


def decode_both(args, root, *, include_replay=False):
    """Use the same MLX decoder on both latents to isolate sampling differences."""
    decoder = root / "converted.safetensors"
    convert_checkpoint_file(args.decoder, decoder, key="sparse_structure_decoder")
    try:
        grids = {}
        labels = ["mlx", "torch"]
        if include_replay:
            labels.append("replay")
        if args.baseline_cli:
            labels.append("baseline")
            if args.trace_baseline and include_replay:
                labels.append("baseline-replay")
        for label in labels:
            path = root / f"{label}-grids.safetensors"
            subprocess.run([args.cli.resolve(), "--decode-sparse", decoder,
                            root / f"{label}.safetensors", path], check=True, stdout=subprocess.DEVNULL)
            grids[label] = load_file(path)
        result = compare_grids(grids["torch"]["logits"], grids["mlx"])
        if args.verify_coordinates:
            result["direct"] = verify_coordinates(load_file(args.verify_coordinates), grids["mlx"])
        if include_replay:
            result["last_step_replay"] = compare_grids(grids["replay"]["logits"], grids["mlx"])
        if args.baseline_cli:
            result["baseline"] = compare_grids(grids["torch"]["logits"], grids["baseline"])
            if args.trace_baseline and include_replay:
                result["baseline"]["last_step_replay"] = compare_grids(
                    grids["baseline-replay"]["logits"], grids["baseline"])
        return result
    finally:
        decoder.unlink(missing_ok=True)


def sample_cli(cli, source, root, label, trace, *, completed=0):
    """Both builds receive the same saved input file and original weights."""
    operation = "--trace-sparse" if trace else "--sample-sparse"
    suffix = "-trace" if trace else ""
    destination = root / f"{label}{suffix}.safetensors"
    command = [cli.resolve(), operation, source, root / "inputs.safetensors", destination]
    if completed:
        command.extend(["--resume-after", str(completed)])
    subprocess.run(command, stdout=subprocess.DEVNULL, check=True)
    return load_file(destination)["states" if trace else "latent"]


def compare_trace(args, root, batch, expected, actual, label):
    """Replay the reference from this build's own pre-update states."""
    steps = trajectory_metrics(expected, actual)
    if args.replay_mlx:
        replay = reference(args.source, batch, trace=True, replay=actual, fp32=args.fp32_reference)
        for index, (row, local) in enumerate(zip(steps, trajectory_metrics(replay, actual))):
            row["local_rmse"] = local["rmse"]
            # Same PyTorch update, changing only the incoming state.
            row["propagated_rmse"] = metrics(expected[index], replay[index])["rmse"]
        prefix = "" if label == "mlx" else f"{label}-"
        save_file({"states": replay}, root / f"{prefix}torch-replay.safetensors")
        save_file({"latent": replay[-1]}, root / f"{prefix}replay.safetensors")
    save_file({"latent": actual[-1]}, root / f"{label}.safetensors")
    return {**metrics(expected[-1], actual[-1]), "steps": steps}


def run(args, root):
    batch = load_file(args.inputs) if args.inputs else inputs(args.seed, zero_conditioning=args.zero_conditioning)
    save_file(batch, root / "inputs.safetensors")
    start = time.monotonic()
    actual = sample_cli(args.cli, args.source, root, "mlx", args.trace)
    elapsed = time.monotonic() - start
    print(f"MLX sampling finished in {elapsed:.2f}s", file=sys.stderr, flush=True)
    expected = reference(args.source, batch, trace=args.trace, fp32=args.fp32_reference)
    if args.trace:
        save_file({"states": expected}, root / "torch-trace.safetensors")
        report = compare_trace(args, root, batch, expected, actual, "mlx")
    else:
        report = metrics(expected, actual)
    final = expected[-1] if args.trace else expected
    save_file({"latent": final}, root / "torch.safetensors")
    report["input"] = str(args.inputs) if args.inputs else {
        "seed": args.seed, "zero_conditioning": args.zero_conditioning,
    }
    report["reference_dtype"] = "float32" if args.fp32_reference else "bfloat16"
    report["mlx_seconds"] = elapsed
    if args.baseline_cli:
        baseline = sample_cli(args.baseline_cli, args.source, root, "baseline", args.trace_baseline)
        if args.trace_baseline:
            report["baseline"] = compare_trace(args, root, batch, expected, baseline, "baseline")
        else:
            report["baseline"] = metrics(final, baseline)
    if args.decoder:
        report["shared_mlx_decoder"] = decode_both(args, root, include_replay=args.replay_mlx)
    print(json.dumps(report, indent=2))


def saved_states(directory, label):
    states = load_file(directory / f"{label}-trace.safetensors")["states"]
    if states.shape != (12, *SHAPE) or states.dtype != np.float32 or not np.isfinite(states).all():
        raise ValueError(f"expected 12 finite FP32 {label} states")
    return states


def block_inputs(directory):
    """Reuse the conditioning and penultimate state from one saved MLX trajectory."""
    batch = load_file(directory / "inputs.safetensors")
    return {"noise": saved_states(directory, "mlx")[-2], "conditioning": batch["conditioning"]}


def resume(args, root):
    """Finish the saved PyTorch trajectory in MLX without changing the schedule."""
    directory = args.resume_from
    steps = args.resume_after
    states = saved_states(directory, "torch")
    tokens = load_file(directory / "inputs.safetensors")["conditioning"]
    save_file({"noise": states[steps - 1], "conditioning": tokens}, root / "inputs.safetensors")
    actual = sample_cli(args.cli, args.source, root, "mlx", False, completed=steps)
    save_file({"latent": states[-1]}, root / "torch.safetensors")
    report = {"completed_by_torch": steps, **metrics(states[-1], actual)}
    if args.decoder:
        report["shared_mlx_decoder"] = decode_both(args, root)
    print(json.dumps(report, indent=2))


def block_metrics(expected, actual):
    if expected.shape != actual.shape or not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("expected matching finite block activations")
    error = np.sqrt(np.mean(np.square(expected - actual), dtype=np.float64))
    scale = np.sqrt(np.mean(np.square(actual), dtype=np.float64))
    return {"rmse": float(error), "relative_rmse": float(error / scale) if scale else None}


def compare_blocks(args, root):
    """Replay each block on identical hidden states and shared modulation."""
    import torch
    from safetensors import safe_open

    batch = block_inputs(args.blocks_from)
    data = root / "block-inputs.safetensors"
    save_file(batch, data)
    report = {}
    for mode in ("bf16", "fp32"):
        output = root / f"blocks-{mode}.safetensors"
        command = "--trace-blocks-fp32" if mode == "fp32" else "--trace-blocks"
        subprocess.run([args.cli.resolve(), command, args.source, data, output],
                       stdout=subprocess.DEVNULL, check=True)
        rows = {}
        with safe_open(str(output), framework="numpy") as arrays:
            def probe(name, value):
                target = arrays.get_tensor("block_0" if name == "block_0_ff" else name)
                rows[name] = block_metrics(value.float().cpu().numpy(), target)
                return torch.from_numpy(target).to("mps", dtype=value.dtype)

            velocity = reference(args.source, batch, probe=probe, fp32=mode == "fp32")
            rows["output_projection"] = block_metrics(velocity, arrays.get_tensor("velocity"))
        report[mode] = rows
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--cli", required=True, type=Path)
    parser.add_argument("--baseline-cli", type=Path,
                        help="Compare an earlier sampler on identical inputs using the current decoder")
    parser.add_argument("--trace-baseline", action="store_true",
                        help="Trace both builds and apply --replay-mlx to both when requested")
    parser.add_argument("--decoder", type=Path, help="Original decoder checkpoint to compare occupancy")
    parser.add_argument("--verify-coordinates", type=Path,
                        help="Require --sparse-coordinates output to match the staged MLX grid exactly")
    parser.add_argument("--trace", action="store_true", help="Compare all 12 post-step states")
    parser.add_argument("--replay-mlx", action="store_true",
                        help="Also repeat each PyTorch step from the same input as MLX (implies --trace)")
    parser.add_argument("--fp32-reference", action="store_true",
                        help="Promote the PyTorch reference torso to FP32 as a precision gold standard")
    parser.add_argument("--output", type=Path, help="New directory for inputs and both latents")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume-from", type=Path, help="Directory with saved PyTorch trace and inputs")
    parser.add_argument("--resume-after", type=int, choices=range(1, 12), help="Completed PyTorch steps")
    group.add_argument("--blocks-from", type=Path, help="Compare final-step blocks from a saved trace directory")
    group.add_argument("--inputs", type=Path, help="Use an existing sparse flow input file")
    group.add_argument("--seed", type=int, default=42)
    parser.add_argument("--zero-conditioning", action="store_true",
                        help="Use zero tokens with seeded noise for an unconditional comparison")
    args = parser.parse_args()
    if args.verify_coordinates and not (args.decoder and args.inputs):
        parser.error("--verify-coordinates requires --decoder and --inputs")
    if args.trace_baseline and not args.baseline_cli:
        parser.error("--trace-baseline requires --baseline-cli")
    args.trace = args.trace or args.replay_mlx or args.trace_baseline
    if args.inputs and args.zero_conditioning:
        parser.error("--zero-conditioning cannot override --inputs")
    if args.blocks_from and (args.trace or args.zero_conditioning or args.decoder or args.baseline_cli):
        parser.error("--blocks-from uses a saved trajectory and cannot sample or decode")
    if args.fp32_reference and (args.blocks_from or args.resume_from):
        parser.error("--fp32-reference cannot be combined with --blocks-from or --resume-from")
    if bool(args.resume_from) != (args.resume_after is not None):
        parser.error("--resume-from and --resume-after must be used together")
    if args.resume_from and (args.trace or args.zero_conditioning or args.baseline_cli):
        parser.error("restart requires the original conditioning and a single untraced MLX run")
    operation = run
    if args.blocks_from:
        operation = compare_blocks
    elif args.resume_from:
        operation = resume
    if args.output:
        args.output.mkdir(parents=True)
        operation(args, args.output)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            operation(args, Path(tmp))


if __name__ == "__main__":
    main()
