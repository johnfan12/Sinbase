from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from gluonts.dataset.arrow import ArrowWriter


COMPONENT_TYPES = (
    "constant",
    "linear",
    "secondary_sine",
    "quadratic_bump",
    "gaussian_bump",
    "exponential_curve",
)


@dataclass(frozen=True)
class GenerationConfig:
    num_samples: int = 1000
    seq_length: int = 256
    x_min: float = 0.0
    x_max: float = 1.0

    base_amplitude_range: tuple[float, float] = (0.8, 1.8)
    base_frequency_range: tuple[float, float] = (0.5, 4.0)
    base_phase_range: tuple[float, float] = (0.0, float(2 * np.pi))
    base_offset_range: tuple[float, float] = (-0.5, 0.5)

    modified_ratio_range: tuple[float, float] = (0.05, 0.30)
    segment_count_choices: tuple[int, ...] = (2, 3)
    components_per_segment_range: tuple[int, int] = (2, 4)

    constant_shift_ratio_range: tuple[float, float] = (0.05, 0.35)
    linear_slope_ratio_range: tuple[float, float] = (0.10, 0.90)
    secondary_sine_amplitude_ratio_range: tuple[float, float] = (0.05, 0.80)
    secondary_sine_frequency_multiplier_range: tuple[float, float] = (1.2, 4.0)
    quadratic_bump_ratio_range: tuple[float, float] = (0.05, 0.45)
    gaussian_bump_ratio_range: tuple[float, float] = (0.05, 0.45)
    exponential_curve_ratio_range: tuple[float, float] = (0.05, 0.35)

    split_ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)

    def validate(self) -> None:
        if self.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if self.seq_length < 24:
            raise ValueError("seq_length must be at least 24 so 2-3 contiguous segments are feasible")
        if self.x_max <= self.x_min:
            raise ValueError("x_max must be greater than x_min")

        _validate_pair(self.base_amplitude_range, "base_amplitude_range", positive_only=True)
        _validate_pair(self.base_frequency_range, "base_frequency_range", positive_only=True)
        _validate_pair(self.base_phase_range, "base_phase_range")
        _validate_pair(self.base_offset_range, "base_offset_range")
        _validate_pair(self.modified_ratio_range, "modified_ratio_range", min_allowed=0.0, max_allowed=1.0)
        _validate_pair(
            self.components_per_segment_range,
            "components_per_segment_range",
            integer_pair=True,
            min_allowed=1,
            max_allowed=len(COMPONENT_TYPES),
        )

        if not self.segment_count_choices:
            raise ValueError("segment_count_choices cannot be empty")
        if any(choice not in (2, 3) for choice in self.segment_count_choices):
            raise ValueError("segment_count_choices should only contain 2 and/or 3")
        if abs(sum(self.split_ratios) - 1.0) > 1e-8:
            raise ValueError("split_ratios must sum to 1.0")
        if any(ratio <= 0.0 for ratio in self.split_ratios):
            raise ValueError("split_ratios must all be positive")


def _validate_pair(
    value: tuple[float, float],
    name: str,
    *,
    integer_pair: bool = False,
    positive_only: bool = False,
    min_allowed: float | None = None,
    max_allowed: float | None = None,
) -> None:
    low, high = value
    if high < low:
        raise ValueError(f"{name} must be ordered as (low, high)")
    if integer_pair and (int(low) != low or int(high) != high):
        raise ValueError(f"{name} must contain integers")
    if positive_only and low <= 0:
        raise ValueError(f"{name} must be strictly positive")
    if min_allowed is not None and low < min_allowed:
        raise ValueError(f"{name} low value must be >= {min_allowed}")
    if max_allowed is not None and high > max_allowed:
        raise ValueError(f"{name} high value must be <= {max_allowed}")


def _sample_range(rng: np.random.Generator, value: tuple[float, float]) -> float:
    low, high = value
    return float(rng.uniform(low, high))


def _sample_int_range(rng: np.random.Generator, value: tuple[int, int]) -> int:
    low, high = value
    return int(rng.integers(low, high + 1))


def _native(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, tuple):
        return [_native(item) for item in obj]
    if isinstance(obj, list):
        return [_native(item) for item in obj]
    if isinstance(obj, dict):
        return {key: _native(value) for key, value in obj.items()}
    return obj


def _positive_partition(total: int, n_parts: int, minimum: int, rng: np.random.Generator) -> list[int]:
    if minimum * n_parts > total:
        raise ValueError("minimum is too large for the requested partition")
    remainder = total - minimum * n_parts
    extras = rng.multinomial(remainder, [1.0 / n_parts] * n_parts)
    return [minimum + int(extra) for extra in extras]


def _sample_segments(config: GenerationConfig, rng: np.random.Generator) -> list[tuple[int, int]]:
    n_segments = int(rng.choice(config.segment_count_choices))

    min_total = max(n_segments * 4, int(np.ceil(config.modified_ratio_range[0] * config.seq_length)))
    max_total = int(np.floor(config.modified_ratio_range[1] * config.seq_length))
    if max_total <= min_total:
        max_total = min_total + n_segments
    total_modified = int(rng.integers(min_total, max_total + 1))

    min_segment_length = max(3, total_modified // (n_segments * 3))
    max_available_for_gaps = config.seq_length - total_modified
    min_internal_gap_total = n_segments - 1
    while min_segment_length * n_segments + min_internal_gap_total > config.seq_length and min_segment_length > 1:
        min_segment_length -= 1
    if min_segment_length * n_segments + min_internal_gap_total > config.seq_length:
        raise ValueError("seq_length is too small for the requested segment setup")

    segment_lengths = _positive_partition(total_modified, n_segments, min_segment_length, rng)

    gap_budget = config.seq_length - sum(segment_lengths)
    internal_gaps = [1] * (n_segments - 1)
    remaining_gap_budget = gap_budget - sum(internal_gaps)
    outer_gaps = [0, 0]
    if remaining_gap_budget < 0:
        raise ValueError("Not enough room to separate contiguous segments")

    extra_gap_parts = rng.multinomial(remaining_gap_budget, [1.0 / (n_segments + 1)] * (n_segments + 1))
    gaps = [int(extra_gap_parts[0])] + [
        internal_gaps[i] + int(extra_gap_parts[i + 1]) for i in range(n_segments - 1)
    ] + [int(extra_gap_parts[-1])]

    segments: list[tuple[int, int]] = []
    cursor = gaps[0]
    for index, seg_len in enumerate(segment_lengths):
        start = cursor
        end = start + seg_len
        segments.append((start, end))
        cursor = end + gaps[index + 1]

    return segments


def _constant_component(
    local_x: np.ndarray,
    base_amplitude: float,
    config: GenerationConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    magnitude = _sample_range(rng, config.constant_shift_ratio_range) * base_amplitude
    value = float(rng.choice([-1.0, 1.0]) * magnitude)
    return np.full_like(local_x, value), {"value": value}


def _linear_component(
    local_x: np.ndarray,
    base_amplitude: float,
    config: GenerationConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    centered = local_x - 0.5
    slope = float(rng.choice([-1.0, 1.0]) * _sample_range(rng, config.linear_slope_ratio_range) * base_amplitude)
    values = slope * centered
    return values, {"slope": slope}


def _secondary_sine_component(
    local_x: np.ndarray,
    base_amplitude: float,
    base_frequency: float,
    config: GenerationConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    amplitude = _sample_range(rng, config.secondary_sine_amplitude_ratio_range) * base_amplitude
    amplitude *= float(rng.choice([-1.0, 1.0]))
    freq_multiplier = _sample_range(rng, config.secondary_sine_frequency_multiplier_range)
    phase = _sample_range(rng, config.base_phase_range)
    local_frequency = max(0.5, base_frequency * freq_multiplier)
    values = amplitude * np.sin(2.0 * np.pi * local_frequency * local_x + phase)
    return values, {
        "amplitude": amplitude,
        "frequency_cycles": local_frequency,
        "phase": phase,
    }


def _quadratic_bump_component(
    local_x: np.ndarray,
    base_amplitude: float,
    config: GenerationConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    amplitude = _sample_range(rng, config.quadratic_bump_ratio_range) * base_amplitude
    amplitude *= float(rng.choice([-1.0, 1.0]))
    center = float(rng.uniform(0.25, 0.75))
    width = float(rng.uniform(0.3, 0.75))
    bump = 1.0 - ((local_x - center) / width) ** 2
    bump = np.clip(bump, 0.0, None)
    return amplitude * bump, {"amplitude": amplitude, "center": center, "width": width}


def _gaussian_bump_component(
    local_x: np.ndarray,
    base_amplitude: float,
    config: GenerationConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    amplitude = _sample_range(rng, config.gaussian_bump_ratio_range) * base_amplitude
    amplitude *= float(rng.choice([-1.0, 1.0]))
    center = float(rng.uniform(0.2, 0.8))
    sigma = float(rng.uniform(0.08, 0.25))
    values = amplitude * np.exp(-0.5 * ((local_x - center) / sigma) ** 2)
    return values, {"amplitude": amplitude, "center": center, "sigma": sigma}


def _exponential_curve_component(
    local_x: np.ndarray,
    base_amplitude: float,
    config: GenerationConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    amplitude = _sample_range(rng, config.exponential_curve_ratio_range) * base_amplitude
    amplitude *= float(rng.choice([-1.0, 1.0]))
    rate = float(rng.uniform(1.0, 4.0))
    reverse = bool(rng.integers(0, 2))
    grid = 1.0 - local_x if reverse else local_x
    raw = np.exp(rate * grid) - 1.0
    values = amplitude * (raw / raw.max() - 0.5)
    return values, {"amplitude": amplitude, "rate": rate, "reverse": reverse}


def _component_values(
    component_name: str,
    local_x: np.ndarray,
    base_amplitude: float,
    base_frequency: float,
    config: GenerationConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    if component_name == "constant":
        return _constant_component(local_x, base_amplitude, config, rng)
    if component_name == "linear":
        return _linear_component(local_x, base_amplitude, config, rng)
    if component_name == "secondary_sine":
        return _secondary_sine_component(local_x, base_amplitude, base_frequency, config, rng)
    if component_name == "quadratic_bump":
        return _quadratic_bump_component(local_x, base_amplitude, config, rng)
    if component_name == "gaussian_bump":
        return _gaussian_bump_component(local_x, base_amplitude, config, rng)
    if component_name == "exponential_curve":
        return _exponential_curve_component(local_x, base_amplitude, config, rng)
    raise ValueError(f"Unknown component: {component_name}")


def _generate_one_sample(
    sample_id: int,
    config: GenerationConfig,
    x: np.ndarray,
    normalized_x: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    base_amplitude = _sample_range(rng, config.base_amplitude_range)
    base_frequency = _sample_range(rng, config.base_frequency_range)
    base_phase = _sample_range(rng, config.base_phase_range)
    base_offset = _sample_range(rng, config.base_offset_range)

    base_signal = base_amplitude * np.sin(2.0 * np.pi * base_frequency * normalized_x + base_phase) + base_offset
    delta_signal = np.zeros_like(base_signal)
    modified_mask = np.zeros(config.seq_length, dtype=bool)

    segments = _sample_segments(config, rng)
    segment_metadata: list[dict[str, Any]] = []

    min_components, max_components = config.components_per_segment_range
    for start, end in segments:
        seg_length = end - start
        local_x = np.linspace(0.0, 1.0, seg_length, dtype=np.float64)
        n_components = _sample_int_range(rng, (min_components, min(max_components, len(COMPONENT_TYPES))))
        component_names = list(rng.choice(COMPONENT_TYPES, size=n_components, replace=False))

        segment_delta = np.zeros(seg_length, dtype=np.float64)
        components_meta: list[dict[str, Any]] = []
        for component_name in component_names:
            values, component_meta = _component_values(
                component_name,
                local_x,
                base_amplitude,
                base_frequency,
                config,
                rng,
            )
            segment_delta += values
            components_meta.append({"type": component_name, **_native(component_meta)})

        delta_signal[start:end] += segment_delta
        modified_mask[start:end] = True
        segment_metadata.append(
            {
                "start": start,
                "end": end,
                "length": seg_length,
                "components": components_meta,
            }
        )

    target_signal = base_signal + delta_signal
    metadata = {
        "sample_id": sample_id,
        "base_function": {
            "formula": "A * sin(2*pi*f*x_norm + phase) + C",
            "amplitude": base_amplitude,
            "frequency_cycles": base_frequency,
            "omega_equivalent": float(2.0 * np.pi * base_frequency / (config.x_max - config.x_min)),
            "phase": base_phase,
            "offset": base_offset,
        },
        "modified_ratio": float(modified_mask.mean()),
        "n_segments": len(segment_metadata),
        "segments": segment_metadata,
    }
    return base_signal, target_signal, delta_signal, modified_mask, metadata


def generate_dataset_bundle(
    config: GenerationConfig,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    config.validate()
    rng = np.random.default_rng(seed)

    x = np.linspace(config.x_min, config.x_max, config.seq_length, dtype=np.float64)
    normalized_x = (x - config.x_min) / (config.x_max - config.x_min)

    base_signals = np.zeros((config.num_samples, config.seq_length), dtype=np.float64)
    target_signals = np.zeros_like(base_signals)
    delta_signals = np.zeros_like(base_signals)
    modified_masks = np.zeros((config.num_samples, config.seq_length), dtype=bool)
    metadata: list[dict[str, Any]] = []

    for sample_id in range(config.num_samples):
        base_signal, target_signal, delta_signal, modified_mask, sample_metadata = _generate_one_sample(
            sample_id,
            config,
            x,
            normalized_x,
            rng,
        )
        base_signals[sample_id] = base_signal
        target_signals[sample_id] = target_signal
        delta_signals[sample_id] = delta_signal
        modified_masks[sample_id] = modified_mask
        metadata.append(sample_metadata)

    splits = _split_indices(config.num_samples, config.split_ratios, seed + 1)
    return {
        "x": x,
        "base_signal": base_signals,
        "target_signal": target_signals,
        "delta_signal": delta_signals,
        "modified_mask": modified_masks,
        "metadata": metadata,
        "splits": splits,
        "seed": seed,
        "config": asdict(config),
    }


def _split_indices(
    num_samples: int,
    split_ratios: tuple[float, float, float],
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = np.arange(num_samples)
    rng.shuffle(indices)

    train_count = int(np.floor(num_samples * split_ratios[0]))
    val_count = int(np.floor(num_samples * split_ratios[1]))
    test_count = num_samples - train_count - val_count

    splits = {
        "train": indices[:train_count],
        "val": indices[train_count : train_count + val_count],
        "test": indices[train_count + val_count : train_count + val_count + test_count],
    }
    return splits


def save_dataset_bundle(bundle: dict[str, Any], output_dir: str | Path) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    x = bundle["x"]
    metadata = bundle["metadata"]
    splits = bundle["splits"]

    manifest = {
        "seed": bundle["seed"],
        "num_samples": int(bundle["base_signal"].shape[0]),
        "seq_length": int(bundle["base_signal"].shape[1]),
        "splits": {name: int(len(indices)) for name, indices in splits.items()},
        "files": {},
    }

    for split_name, indices in splits.items():
        split_npz = output_path / f"{split_name}.npz"
        split_jsonl = output_path / f"{split_name}_metadata.jsonl"

        np.savez_compressed(
            split_npz,
            x=x,
            base_signal=bundle["base_signal"][indices],
            target_signal=bundle["target_signal"][indices],
            delta_signal=bundle["delta_signal"][indices],
            modified_mask=bundle["modified_mask"][indices].astype(np.uint8),
        )

        with split_jsonl.open("w", encoding="utf-8") as handle:
            for index in indices:
                handle.write(json.dumps(_native(metadata[int(index)]), ensure_ascii=True) + "\n")

        manifest["files"][split_name] = {
            "npz": split_npz.name,
            "metadata": split_jsonl.name,
        }

    config_json = output_path / "config.json"
    manifest_json = output_path / "manifest.json"

    with config_json.open("w", encoding="utf-8") as handle:
        json.dump(_native(bundle["config"]), handle, indent=2, ensure_ascii=True)

    with manifest_json.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=True)


def _write_arrow_timeseries(path: Path, timeseries: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset = [{"start": "2024-01-01 00:00", "target": timeseries}]
    ArrowWriter(compression="lz4").write_to_file(dataset, path=path)


def save_dataset_bundle_for_panda(
    bundle: dict[str, Any],
    output_dir: str | Path,
    *,
    system_name: str = "sinbase_multivariate",
    channel_mode: str = "target_base_delta",
) -> dict[str, str]:
    """
    Export the generated dataset as Panda-compatible Arrow files.

    The resulting layout is:

    output_dir/
      train/<system_name>/*.arrow
      val/<system_name>/*.arrow
      test/<system_name>/*.arrow

    channel_mode="target_base_delta" stores each sample as a 3-channel series:
    [target_signal, base_signal, delta_signal]
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if channel_mode != "target_base_delta":
        raise ValueError(f"Unsupported channel_mode: {channel_mode}")

    manifest = {
        "system_name": system_name,
        "channel_mode": channel_mode,
        "splits": {},
    }

    for split_name, indices in bundle["splits"].items():
        split_dir = output_path / split_name / system_name
        split_dir.mkdir(parents=True, exist_ok=True)
        manifest["splits"][split_name] = int(len(indices))

        for item_idx, sample_index in enumerate(indices, start=1):
            sample_index = int(sample_index)
            timeseries = np.stack(
                [
                    bundle["target_signal"][sample_index],
                    bundle["base_signal"][sample_index],
                    bundle["delta_signal"][sample_index],
                ],
                axis=0,
            ).astype(np.float32)
            _write_arrow_timeseries(split_dir / f"{item_idx}_T-{timeseries.shape[-1]}.arrow", timeseries)

    manifest_path = output_path / "panda_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=True)

    return {split_name: str((output_path / split_name)) for split_name in bundle["splits"]}
