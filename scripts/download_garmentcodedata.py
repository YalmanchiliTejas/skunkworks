"""Stage pinned GarmentCodeData v2 batches and optional CLIP weights on the login node."""

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vton3d.garment_diffusion.storage import (
    CLIP,
    CLIP_REV,
    DATA_REV,
    DATASET,
    SPLIT_FILE,
    root,
    scratch_path,
)


def verify_schema(path):
    import pyarrow.parquet as pq

    expected = {"batch", "body", "element", "kind", "data", "sha256"}
    names = pq.ParquetFile(path).schema_arrow.names
    if set(names) != expected or len(names) != len(expected):
        raise ValueError(
            f"Unexpected schema for {path}: expected {sorted(expected)}, found {names}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument(
        "--body", choices=["default_body", "random_body"], default="default_body"
    )
    parser.add_argument(
        "--with-clip", action="store_true", help="Stage frozen CLIP for offline jobs"
    )
    args = parser.parse_args()
    if any(not 0 <= i <= 35 for i in args.batches):
        parser.error("GarmentCodeData v2 batch indices range from 0 through 35")
    raw = scratch_path(root() / "raw_parquet")
    from huggingface_hub import hf_hub_download

    def fetch(name):
        scratch_path(raw / name)
        return hf_hub_download(
            DATASET, name, repo_type="dataset", revision=DATA_REV, local_dir=raw
        )

    fetch(SPLIT_FILE)
    for batch in dict.fromkeys(args.batches):
        path = fetch(f"{args.body}/batch-{batch:02d}.parquet")
        verify_schema(path)
        print(f"Verified {path}", flush=True)
    if args.with_clip:
        dest = scratch_path(root() / "checkpoints/pretrained/clip-vit-large-patch14")
        for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
            hf_hub_download(CLIP, name, revision=CLIP_REV, local_dir=dest)
        print(f"Staged {CLIP}@{CLIP_REV} in {dest}")


if __name__ == "__main__":
    main()
