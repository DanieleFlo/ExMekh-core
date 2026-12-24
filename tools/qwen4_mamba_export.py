#!/usr/bin/env python3
"""Export the frozen Mamba-2 SSD-L checkpoint for Qwen4 expert prediction."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

CHECKPOINT_SHA256 = "0151a7e51b67a2dcbb2dbc7694a4a653bf4ae90f0b7c8ac5eba3487fc793a542"
COLLECTOR_MANIFEST_SHA256 = "4bdadceb1ae4dab024ed92bb3f0e85bd2e25f61fc01dcacdf992845c1870777c"
TRUNK_SHARD_SHA256 = "6c05843b3969dfe5cddd363859390cbd3c945442feee71928c03a15ac539ba04"
PLE_SHARD_SHA256 = "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"
SCHEMA = "ds4.qwen4.mamba2-ssd-l.v1"
PARAMETERS = 12_417_129


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tensor_shapes():
    shapes = {
        "inner": (4, 512),
        "empty": (512,),
        "strength": (120, 1, 1),
        "gain": (120, 1, 1),
        "recent": (120, 1, 1),
        "bias": (40, 256),
        "prior": (40, 256),
        "table.weight": (40 * 256, 64),
        "expert.0.weight": (40 * 64,),
        "expert.0.bias": (40 * 64,),
        "expert.1.weight": (512, 40 * 64),
        "expert.1.bias": (512,),
        "shared.0.weight": (2048,),
        "shared.0.bias": (2048,),
        "shared.1.weight": (512, 2048),
        "shared.1.bias": (512,),
        "pool.weight": (1, 512),
        "pool.bias": (1,),
        "signals.weight": (512, 2),
        "cell.weight_ih": (1536, 512),
        "cell.weight_hh": (1536, 512),
        "cell.bias_ih": (1536,),
        "cell.bias_hh": (1536,),
        "to_layers.0.weight": (512,),
        "to_layers.0.bias": (512,),
        "to_layers.1.weight": (40 * 64, 512),
        "to_layers.1.bias": (40 * 64,),
        "h.weight": (120, 64),
        "norm.weight": (64,),
        "norm.bias": (64,),
    }
    block = {
        "log_a": (8,),
        "dt_bias": (8,),
        "skip": (8,),
        "norm.weight": (512,),
        "norm.bias": (512,),
        "project.weight": (2120, 512),
        "project.bias": (2120,),
        "conv.weight": (1088, 1, 4),
        "conv.bias": (1088,),
        "out.0.weight": (1024,),
        "out.1.weight": (512, 1024),
        "out.1.bias": (512,),
    }
    for i in range(4):
        shapes.update({f"temporal.{i}.{name}": shape for name, shape in block.items()})
    return shapes


def bundle_metadata():
    return {
        "schema": SCHEMA,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "collector_manifest_sha256": COLLECTOR_MANIFEST_SHA256,
        "source_epoch": "48",
        "target_shard_sha256": TRUNK_SHARD_SHA256,
        "ple_shard_sha256": PLE_SHARD_SHA256,
        "draft": "embedded-nextn-in-target-shard",
        "dtype": "fp32",
        "feature_boundary": "after-nextn-hc-head-norm-before-vocab-head",
        "feature_dtype": "fp16",
        "route_history_predecessors": "200",
        "mtp_history_predecessors": "50",
        "horizon": "120",
    }


def export(checkpoint, output, *, native=False):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    if digest(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint SHA-256 differs from the frozen SSD-L epoch 48")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    expected = {"arch": "ssd", "size": "L", "shape": [512, 64, 4, 8], "block": 8, "weighted": False}
    if (state["epoch"] != 48 or any(config.get(k) != v for k, v in expected.items())
            or state["identity"]["manifest"] != COLLECTOR_MANIFEST_SHA256):
        raise ValueError("Unexpected checkpoint configuration or training corpus")
    tensors = state["model"]
    shapes = tensor_shapes()
    if set(tensors) != set(shapes):
        raise ValueError("Checkpoint tensor names differ from the SSD-L schema")
    for name, tensor in tensors.items():
        if tensor.dtype != torch.float32 or tuple(tensor.shape) != shapes[name]:
            raise ValueError(f"{name}: unexpected tensor type or shape")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{name}: non-finite tensor")
    if sum(t.numel() for name, t in tensors.items() if name != "prior") != PARAMETERS:
        raise ValueError("Unexpected parameter count")
    prior = tensors["prior"]
    if (prior < 0).any() or not torch.allclose(prior.sum(-1), torch.full((40,), 8.0)):
        raise ValueError("Invalid training prior")

    # Safetensors serializes metadata through a hash map. Use one canonical
    # value to make repeat exports byte-identical across process launches.
    metadata = {"ds4": json.dumps(bundle_metadata(), sort_keys=True, separators=(",", ":"))}
    with tempfile.TemporaryDirectory(prefix=".qwen4-mamba-export-", dir=output.parent) as tmpdir:
        candidate = Path(tmpdir) / "bundle.safetensors"
        if native:
            with candidate.open("wb") as stream:
                stream.write(b"DS4MAM1\n")
                for name in shapes:
                    stream.write(tensors[name].numpy().astype("<f4", copy=False).tobytes())
        else:
            save_file(tensors, candidate, metadata=metadata)
            with safe_open(candidate, framework="pt", device="cpu") as bundle:
                if bundle.metadata() != metadata or set(bundle.keys()) != set(tensors):
                    raise ValueError("Exported bundle has inconsistent metadata")
                for name in tensors:
                    if not torch.equal(tensors[name], bundle.get_tensor(name)):
                        raise ValueError(f"{name}: round-trip tensor mismatch")
        # A failed export or an existing destination leaves the prior output intact.
        output.hardlink_to(candidate)
    return digest(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native", action="store_true", help="Export the frozen native inference pack")
    args = parser.parse_args()
    digest = export(args.checkpoint, args.output, native=args.native)
    print(f"{digest}  {args.output}")


if __name__ == "__main__":
    main()
