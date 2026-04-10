from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "sinbase-mpl-cache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize generated Sinbase samples.")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Directory containing train/val/test .npz files")
    parser.add_argument(
        "--split",
        choices=("train", "val", "test", "all"),
        default="train",
        help="Which split to visualize",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory used to save plots. Defaults to <dataset-dir>/plots",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=6,
        help="Number of samples to visualize per split when sample indices are not provided",
    )
    parser.add_argument(
        "--sample-indices",
        type=int,
        nargs="*",
        default=None,
        help="Optional explicit sample indices inside the chosen split",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed used when sampling random examples")
    parser.add_argument("--dpi", type=int, default=160, help="PNG dpi")
    return parser


def _load_metadata(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _iter_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for idx, value in enumerate(mask.astype(bool)):
        if value and start is None:
            start = idx
        elif not value and start is not None:
            runs.append((start, idx))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def _select_indices(total: int, requested: list[int] | None, count: int, seed: int) -> list[int]:
    if requested:
        invalid = [idx for idx in requested if idx < 0 or idx >= total]
        if invalid:
            raise ValueError(f"sample indices out of range: {invalid}")
        return requested

    count = min(count, total)
    rng = np.random.default_rng(seed)
    indices = rng.choice(total, size=count, replace=False)
    return sorted(int(index) for index in indices)


def _component_summary(metadata: dict[str, Any]) -> str:
    segment_strings: list[str] = []
    for segment in metadata["segments"]:
        component_types = [component["type"] for component in segment["components"]]
        segment_strings.append(f"[{segment['start']},{segment['end']}) {'+'.join(component_types)}")
    return " | ".join(segment_strings)


def visualize_split(
    dataset_dir: Path,
    split: str,
    output_dir: Path,
    *,
    requested_indices: list[int] | None,
    num_samples: int,
    seed: int,
    dpi: int,
) -> list[Path]:
    npz_path = dataset_dir / f"{split}.npz"
    metadata_path = dataset_dir / f"{split}_metadata.jsonl"

    if not npz_path.exists():
        raise FileNotFoundError(f"Missing split file: {npz_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata file: {metadata_path}")

    arrays = np.load(npz_path)
    metadata = _load_metadata(metadata_path)
    total = int(arrays["base_signal"].shape[0])
    if total != len(metadata):
        raise ValueError(f"Metadata length mismatch for split {split}: {len(metadata)} vs {total}")

    indices = _select_indices(total, requested_indices, num_samples, seed)
    x = arrays["x"]
    base_signal = arrays["base_signal"]
    target_signal = arrays["target_signal"]
    delta_signal = arrays["delta_signal"]
    modified_mask = arrays["modified_mask"].astype(bool)

    saved_paths: list[Path] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    split_output_dir = output_dir / split
    split_output_dir.mkdir(parents=True, exist_ok=True)

    for sample_index in indices:
        base = base_signal[sample_index]
        target = target_signal[sample_index]
        delta = delta_signal[sample_index]
        mask = modified_mask[sample_index]
        sample_meta = metadata[sample_index]
        runs = _iter_true_runs(mask)

        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, constrained_layout=True)

        axes[0].plot(x, base, label="base", linestyle="--", linewidth=1.8, color="#4C78A8")
        axes[0].plot(x, target, label="target", linewidth=2.0, color="#E45756")
        axes[0].set_ylabel("signal")
        axes[0].legend(loc="upper right")

        axes[1].plot(x, delta, linewidth=1.8, color="#72B7B2")
        axes[1].axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
        axes[1].set_ylabel("delta")

        axes[2].step(x, mask.astype(int), where="mid", linewidth=1.6, color="#54A24B")
        axes[2].set_ylabel("mask")
        axes[2].set_xlabel("x")
        axes[2].set_ylim(-0.1, 1.1)

        for start, end in runs:
            left = x[start]
            right = x[end - 1] if end - 1 < len(x) else x[-1]
            for axis in axes:
                axis.axvspan(left, right, color="#F2CF5B", alpha=0.18)

        base_info = sample_meta["base_function"]
        title = (
            f"{split} sample {sample_index} | "
            f"A={base_info['amplitude']:.3f}, f={base_info['frequency_cycles']:.3f}, "
            f"phi={base_info['phase']:.3f}, C={base_info['offset']:.3f} | "
            f"modified={sample_meta['modified_ratio']:.1%}"
        )
        axes[0].set_title(title)
        axes[1].text(
            0.01,
            0.98,
            _component_summary(sample_meta),
            transform=axes[1].transAxes,
            va="top",
            ha="left",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 3.0},
        )

        save_path = split_output_dir / f"sample_{sample_index:04d}.png"
        fig.savefig(save_path, dpi=dpi)
        plt.close(fig)
        saved_paths.append(save_path)

    return saved_paths


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    dataset_dir = args.dataset_dir
    output_dir = args.output_dir or (dataset_dir / "plots")
    splits = ["train", "val", "test"] if args.split == "all" else [args.split]

    for split_index, split in enumerate(splits):
        split_seed = args.seed + split_index
        saved_paths = visualize_split(
            dataset_dir,
            split,
            output_dir,
            requested_indices=args.sample_indices,
            num_samples=args.num_samples,
            seed=split_seed,
            dpi=args.dpi,
        )
        print(f"{split}: saved {len(saved_paths)} plot(s) to {(output_dir / split)}")


if __name__ == "__main__":
    main()
