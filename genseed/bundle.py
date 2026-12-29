"""Export and load independently stored, ordered DNA segments for inference."""
import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path

import torch

from .model.blt import BLT, Config
from .inference.checkpoint import read_state, restore_model
from .model.sequence import Sequence


def tensor_bytes(tensors):
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


def file_digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_bundle(checkpoint, directory):
    """Write the base and each successive DNA segment into separate files."""
    value, _ = read_state(checkpoint, rollback=False)
    config = Config(**value["config"])
    sequence = Sequence.from_dict(value["sequence"])
    segments = tuple(map(tuple, config.dna_segments)) or ((config.dna_count, config.dna_order),)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    levels = []
    count = 0
    previous = set()
    with torch.random.fork_rng(devices=[]):
        for index, (size, order) in enumerate(segments):
            count += size
            profile = replace(config, dna_count=count, dna_order=order,
                              dna_segments=segments[:index + 1] if index else ())
            template = BLT(sequence, profile)
            keys = tuple(template.state_dict())
            state = {name: value["model"][name] for name in keys}
            shard = {name: tensor for name, tensor in state.items() if name not in previous}
            previous.update(keys)
            name = "core.pt" if index == 0 else f"dna-{count}.pt"
            path = directory / name
            torch.save(shard, path)
            levels.append(dict(dna_count=count, config=asdict(profile), file=name,
                               sha256=file_digest(path), shard_bytes=tensor_bytes(shard.values()),
                               weight_bytes=tensor_bytes(state.values())))
    manifest = dict(version=1, sequence=sequence.to_dict(), levels=levels)
    (directory / "bundle.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_bundle(directory, device="cpu", *, dna_count=None, max_weight_bytes=None):
    """Select a prefix before reading weights or allocating accelerator memory."""
    directory = Path(directory)
    manifest = json.loads((directory / "bundle.json").read_text(encoding="utf-8"))
    if manifest.get("version") != 1 or not manifest.get("levels"):
        raise ValueError("unsupported or empty DNA bundle")
    levels = manifest["levels"]
    if dna_count is not None:
        selected = next((index for index, level in enumerate(levels)
                         if level["dna_count"] == dna_count), None)
        if selected is None:
            raise ValueError("the requested DNA count is not a packaged level")
    elif max_weight_bytes is not None:
        selected = max((index for index, level in enumerate(levels)
                        if level["weight_bytes"] <= max_weight_bytes), default=-1)
        if selected < 0:
            raise ValueError("the core alone exceeds the weight budget")
    else:
        selected = 0
    profile = levels[selected]
    if max_weight_bytes is not None and profile["weight_bytes"] > max_weight_bytes:
        raise ValueError("the requested DNA count exceeds the weight budget")
    state = {}
    files = []
    for index, level in enumerate(levels[:selected + 1]):
        name = "core.pt" if index == 0 else f"dna-{int(level['dna_count'])}.pt"
        if level["file"] != name:
            raise ValueError("invalid DNA shard path")
        path = directory / name
        if file_digest(path) != level["sha256"]:
            raise ValueError(f"DNA shard integrity check failed for {name}")
        shard = torch.load(path, map_location="cpu", weights_only=True)
        if state.keys() & shard.keys():
            raise ValueError(f"DNA shard contains duplicate weights: {name}")
        state.update(shard)
        files.append(name)
    weight_bytes = tensor_bytes(state.values())
    if weight_bytes != profile["weight_bytes"]:
        raise ValueError("DNA bundle weight size does not match its manifest")
    with torch.random.fork_rng(devices=[]):
        model = restore_model(dict(sequence=manifest["sequence"], config=profile["config"],
                                   model=state), "cpu").eval()
    actual_bytes = tensor_bytes(model.state_dict().values())
    if actual_bytes != weight_bytes:
        raise ValueError("restored DNA weight size does not match its manifest")
    return model.to(device), dict(dna_count=model.config.dna_count, weight_bytes=actual_bytes,
                                  loaded_files=files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = export_bundle(args.checkpoint, args.output)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
