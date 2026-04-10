# Sinbase

A sine-based synthetic dataset generator.

## What It Generates

Each sample starts from a random base function:

```text
A * sin(w * x + phi) + C
```

In the current implementation this is sampled as:

```text
A * sin(2*pi*f*x_norm + phi) + C
```

where:

- `A` is the main amplitude
- `f` is the main frequency on the normalized x-grid
- `phi` is the phase
- `C` is a constant offset

Then the generator selects `5%` to `30%` of the sequence and splits those points into `2` or `3` disjoint contiguous segments. Inside those segments it adds a random mixture of extra functions to enrich the base sine:

- constant shift
- linear trend
- smaller-amplitude secondary sine
- quadratic bump
- gaussian bump
- exponential curve

This matches the idea of using a sine base while injecting local, structured perturbations that make the resulting dataset much more diverse.

## Output Format

The generator writes one directory containing:

- `train.npz`
- `val.npz`
- `test.npz`
- `train_metadata.jsonl`
- `val_metadata.jsonl`
- `test_metadata.jsonl`
- `config.json`
- `manifest.json`

Each `.npz` file contains:

- `x`
- `base_signal`
- `target_signal`
- `delta_signal`
- `modified_mask`

`target_signal = base_signal + delta_signal`

Each metadata line records the base sine parameters and the exact perturbation segments/components used for that sample.

## Quick Start

Run directly from the repo root:

```bash
python -m sinbase \
  --output-dir outputs/sinbase_demo \
  --num-samples 1000 \
  --seq-length 256 \
  --seed 42
```

Or via the CLI entry point after installation:

```bash
pip install -e .
sinbase-generate \
  --output-dir outputs/sinbase_demo \
  --num-samples 1000 \
  --seq-length 256 \
  --seed 42
```

Generate sample visualizations:

```bash
python -m sinbase.visualize \
  --dataset-dir outputs/sinbase_demo \
  --split train \
  --num-samples 6
```

Or via the installed CLI:

```bash
sinbase-visualize \
  --dataset-dir outputs/sinbase_demo \
  --split all \
  --num-samples 4
```

## Useful Arguments

```bash
python -m sinbase \
  --output-dir outputs/custom \
  --num-samples 2000 \
  --seq-length 512 \
  --base-amplitude-range 0.8 2.2 \
  --base-frequency-range 0.5 6.0 \
  --base-offset-range -0.8 0.8 \
  --modified-ratio-range 0.05 0.30 \
  --segment-count-choices 2 3 \
  --components-per-segment-range 2 4 \
  --split-ratios 0.8 0.1 0.1 \
  --seed 123
```

## Notes

- The additional sine component is always constrained to have amplitude smaller than the main base amplitude.
- Modified regions are always contiguous and separated into 2 or 3 parts.
- The visualization script highlights modified segments and saves one PNG per sampled sequence.
- The project depends on `numpy` and `matplotlib`.
