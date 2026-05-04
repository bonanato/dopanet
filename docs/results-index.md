# DopaNet Results Artefact Index

Compact manifest of committed result artefacts. For interpretation see the dissertation. For commands see [reproducibility.md](reproducibility.md).

## Retained Result Lines (10 seeds)

These are the inferential anchors used in the dissertation.

### MVP confirmation
- `results/final_confirmation_10seed.summary.csv`

### V2 global confidence
- `results/v2_confidence_0p25_seed[0-9].json`
- `results/v2_confidence_0p25_10seed.summary.csv`

### V2 vs MVP paired comparison
- `results/v2_vs_mvp_paired_10seed.csv`
- `results/v2_vs_mvp_paired_10seed.summary.csv`

### Random-reward control
- `results/ablation_random_reward_final_seed[0-9].json`

## Supporting Evidence (3 to 5 seeds, descriptive)

### Matched supervised baselines
- `results/baselines_seed[0-2].json`

### Learning curves
- `results/learning_curves.csv`
- `results/learning_curves.json`

### Transport correctness comparison
- `results/compare_seed[0-2].json`

### V2 extended-training check
- `results/v2_confidence_0p25_long_seed[0-2].json`

### Extended-training check (30 epochs)
- `results/extended_training_30epoch_mvp_v2_summary.json`

### Single-run MVP examples
- `results/inmemory_seed[0-2].json`

## Systems Benchmarks

### Throughput at shard count 2
- `results/benchmark_inmemory.csv`
- `results/benchmark_nats.csv`

### Shard-count scaling
- `results/benchmark_scale_inmemory.csv`
- `results/benchmark_scale_nats.csv`

### Pure transport microbenchmark
- `results/transport_microbenchmark.csv`

## Exploratory Sweeps (not retained)

Used during development to select the retained configuration.

- `results/sweep_learning.summary.csv`
- `results/sweep_topology.summary.csv`
- `results/final_p2s4_regimeA.summary.csv`
- `results/final_p2s4_regimeB.summary.csv`
- `results/final_p4s2_regimeA.summary.csv`
- `results/final_p4s2_regimeB.summary.csv`

## Generated Analysis

Run `python analysis/export_thesis_assets.py` to regenerate from the artefacts above. Output in `analysis/generated/`.

### Main figures
- `figure_accuracy_by_seed.png`
- `figure_learning_curve_presentations.png`
- `figure_transport_scaling_cost_per_spike.png`
- `figure_transport_penalty_ratio.png`

### Supporting figures
- `figure_per_class_accuracy_short.png`
- `figure_v2_short_regime_variability.png`
- `figure_learning_curve_auc.png`
- `figure_learning_curve_time.png`
- `figure_transport_scaling_accuracy.png`
- `figure_transport_scaling_elapsed.png`
- `figure_transport_scaling_throughput.png`
- `figure_transport_micro_latency.png`

### Generated tables
- `table_short.csv`
- `table_long.csv`
- `table_learning_curve_summary.csv`
- `table_transport_scaling_summary.csv`
