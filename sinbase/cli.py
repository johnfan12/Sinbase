from __future__ import annotations

import argparse
from pathlib import Path

from sinbase.generator import GenerationConfig, generate_dataset_bundle, save_dataset_bundle


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a sine-based synthetic dataset with localized additive perturbations."
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory used to save the generated dataset")
    parser.add_argument("--num-samples", type=int, default=1000, help="Number of samples to generate")
    parser.add_argument("--seq-length", type=int, default=256, help="Number of points in each generated sequence")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--x-min", type=float, default=0.0, help="Left boundary of the x grid")
    parser.add_argument("--x-max", type=float, default=1.0, help="Right boundary of the x grid")
    parser.add_argument(
        "--base-amplitude-range",
        type=float,
        nargs=2,
        default=(0.8, 1.8),
        metavar=("LOW", "HIGH"),
        help="Range for the main sine amplitude A",
    )
    parser.add_argument(
        "--base-frequency-range",
        type=float,
        nargs=2,
        default=(0.5, 4.0),
        metavar=("LOW", "HIGH"),
        help="Range for the main sine frequency in cycles over the normalized x-grid",
    )
    parser.add_argument(
        "--base-offset-range",
        type=float,
        nargs=2,
        default=(-0.5, 0.5),
        metavar=("LOW", "HIGH"),
        help="Range for the base constant offset C",
    )
    parser.add_argument(
        "--modified-ratio-range",
        type=float,
        nargs=2,
        default=(0.05, 0.30),
        metavar=("LOW", "HIGH"),
        help="Fraction of points to modify, before splitting into 2-3 contiguous segments",
    )
    parser.add_argument(
        "--segment-count-choices",
        type=int,
        nargs="+",
        default=(2, 3),
        help="Allowed counts for contiguous modified segments",
    )
    parser.add_argument(
        "--components-per-segment-range",
        type=int,
        nargs=2,
        default=(2, 4),
        metavar=("LOW", "HIGH"),
        help="How many additive components to mix into each modified segment",
    )
    parser.add_argument(
        "--split-ratios",
        type=float,
        nargs=3,
        default=(0.8, 0.1, 0.1),
        metavar=("TRAIN", "VAL", "TEST"),
        help="Dataset split ratios",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    config = GenerationConfig(
        num_samples=args.num_samples,
        seq_length=args.seq_length,
        x_min=args.x_min,
        x_max=args.x_max,
        base_amplitude_range=tuple(args.base_amplitude_range),
        base_frequency_range=tuple(args.base_frequency_range),
        base_offset_range=tuple(args.base_offset_range),
        modified_ratio_range=tuple(args.modified_ratio_range),
        segment_count_choices=tuple(args.segment_count_choices),
        components_per_segment_range=tuple(args.components_per_segment_range),
        split_ratios=tuple(args.split_ratios),
    )

    bundle = generate_dataset_bundle(config, seed=args.seed)
    save_dataset_bundle(bundle, args.output_dir)
    split_sizes = {name: len(indices) for name, indices in bundle["splits"].items()}

    print(f"Generated dataset at: {args.output_dir}")
    print(f"Samples: {config.num_samples}")
    print(f"Sequence length: {config.seq_length}")
    print(f"Split sizes: {split_sizes}")
