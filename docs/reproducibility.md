# DopaNet Reproducibility Guide

How to reproduce DopaNet experiments from the repository root.

## Environment

Python 3.11.4. Editable install from the repo root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

This installs the editable `dopenet` package along with `pytest` and `nats-py`.

Run the test suite:

```bash
pytest -q
```

`pythonpath = ["src"]` is set in `pyproject.toml`, so no extra `PYTHONPATH` is needed.

## NATS

The distributed transport requires `nats-server` on `PATH`. Check:

```bash
which nats-server
```

Start it manually if you want it running outside the experiment scripts:

```bash
nats-server -a 127.0.0.1 -p 4222
```

Config file at `config/nats.yaml`:

```yaml
nats_url: nats://127.0.0.1:4222
vote_subject: brainstem
poll_interval_ms: 50
```

## Quick Verification

In-memory smoke run:

```bash
python -m dopenet.experiments.train_binary \
  --transport in-memory \
  --max-iterations 10 \
  --epochs 3 \
  --seed 0
```

NATS smoke run:

```bash
python -m dopenet.experiments.train_binary \
  --transport nats \
  --max-iterations 10 \
  --epochs 3 \
  --seed 0 \
  --config config/nats.yaml
```

## Reproducing the Retained Result Lines

### MVP Confirmation (10 seeds)

Reproduces `results/final_confirmation_10seed.summary.csv`:

```bash
python -m dopenet.experiments.sweep \
  --output results/final_confirmation_10seed.csv \
  --transport in-memory \
  --max-iterations 20 \
  --epochs 3 \
  --patch-sizes 2 \
  --strides 4 \
  --learning-rates 0.2 \
  --vote-thresholds 1.0 \
  --max-weights 1.5 \
  --model-selection best \
  --seeds 0,1,2,3,4,5,6,7,8,9
```

The summary CSV is written automatically at `<output>.summary.csv`.

### V2 Global Confidence (10 seeds)

Reproduces `results/v2_confidence_0p25_seed[0-9].json` and `results/v2_confidence_0p25_10seed.summary.csv`. Run for each seed `0..9`:

```bash
python -m dopenet.experiments.train_binary \
  --transport in-memory \
  --max-iterations 20 \
  --epochs 3 \
  --seed 0 \
  --patch-size 2 \
  --stride 4 \
  --learning-rate 0.2 \
  --vote-threshold 1.0 \
  --max-weight 1.5 \
  --model-selection best \
  --confidence-reward-mode margin \
  --confidence-strength 0.25 \
  --output-json results/v2_confidence_0p25_seed0.json
```

### Random-Reward Control (10 seeds)

Reproduces `results/ablation_random_reward_final_seed[0-9].json`:

```bash
for s in 0 1 2 3 4 5 6 7 8 9; do
  python -m dopenet.experiments.train_binary \
    --transport in-memory \
    --max-iterations 20 \
    --epochs 3 \
    --seed "$s" \
    --patch-size 2 \
    --stride 4 \
    --learning-rate 0.2 \
    --vote-threshold 1.0 \
    --max-weight 1.5 \
    --model-selection final \
    --reward-ablation-mode random_sign \
    --output-json results/ablation_random_reward_final_seed${s}.json
done
```

`--model-selection final` is required here. Best-epoch selection on a small held-out set can recover above-chance accuracy from a null reward signal by chance (seed 4 produces 0.84 best-epoch despite random reward; final-epoch is 0.33).

### Matched Supervised Baselines

Reproduces `results/baselines_seed[0-2].json`:

```bash
python -m dopenet.experiments.baselines \
  --seed 0 \
  --max-train-samples 200 \
  --max-eval-samples 100 \
  --models dummy,logreg,mlp \
  --output-json results/baselines_seed0.json
```

### Learning Curves

Reproduces `results/learning_curves.csv`:

```bash
python -m dopenet.experiments.learning_curves \
  --seeds 0,1,2 \
  --budgets 20,40,60,100,200 \
  --models dope_mvp,dope_confidence,dummy,sgd_logreg,mlp_incremental \
  --patch-size 2 \
  --stride 4 \
  --learning-rate 0.2 \
  --vote-threshold 1.0 \
  --max-weight 1.5 \
  --confidence-reward-mode margin \
  --confidence-strength 0.25 \
  --output-csv results/learning_curves.csv \
  --output-json results/learning_curves.json
```

## Transport Benchmarks

In-memory throughput (`results/benchmark_inmemory.csv`):

```bash
python -m dopenet.experiments.benchmark_transport \
  --output results/benchmark_inmemory.csv \
  --transports in-memory \
  --shard-counts 2 \
  --epochs 2 \
  --max-iterations 20 \
  --seeds 0,1
```

NATS throughput (`results/benchmark_nats.csv`):

```bash
python -m dopenet.experiments.benchmark_transport \
  --output results/benchmark_nats.csv \
  --transports nats \
  --shard-counts 2 \
  --epochs 2 \
  --max-iterations 20 \
  --seeds 0,1 \
  --config config/nats.yaml
```

Shard-count scaling, in-memory (`results/benchmark_scale_inmemory.csv`):

```bash
python -m dopenet.experiments.benchmark_transport \
  --output results/benchmark_scale_inmemory.csv \
  --transports in-memory \
  --shard-counts 1,2,4,8 \
  --epochs 2 \
  --max-iterations 20 \
  --seeds 0,1,2
```

Shard-count scaling, NATS (`results/benchmark_scale_nats.csv`):

```bash
python -m dopenet.experiments.benchmark_transport \
  --output results/benchmark_scale_nats.csv \
  --transports nats \
  --shard-counts 1,2,4,8 \
  --epochs 2 \
  --max-iterations 20 \
  --seeds 0,1,2 \
  --config config/nats.yaml
```

Pure transport microbenchmark (`results/transport_microbenchmark.csv`):

```bash
python -m dopenet.experiments.transport_microbenchmark \
  --transports in-memory,nats \
  --shard-counts 1,2,4,8 \
  --seeds 0,1,2 \
  --latency-probes 100 \
  --spikes-per-worker 1000 \
  --output-csv results/transport_microbenchmark.csv \
  --config config/nats.yaml
```

Transport correctness comparison (`results/compare_seed[0-2].json`):

```bash
python -m dopenet.experiments.compare_transports \
  --max-iterations 20 \
  --epochs 2 \
  --seed 0 \
  --config config/nats.yaml \
  --output-json results/compare_seed0.json
```

## Exploratory Sweeps

These are not retained results, but the commands are kept for completeness.

Learning sweep (`results/sweep_learning.summary.csv`):

```bash
python -m dopenet.experiments.sweep \
  --output results/sweep_learning.csv \
  --transport in-memory \
  --max-iterations 10 \
  --epochs 3 \
  --patch-sizes 4 \
  --strides 4 \
  --learning-rates 0.05,0.1,0.2 \
  --vote-thresholds 0.6,0.8,1.0 \
  --max-weights 1.5,3.0 \
  --seeds 0,1
```

Topology sweep (`results/sweep_topology.summary.csv`):

```bash
python -m dopenet.experiments.sweep \
  --output results/sweep_topology.csv \
  --transport in-memory \
  --max-iterations 10 \
  --epochs 3 \
  --patch-sizes 2,4,7 \
  --strides 2,4 \
  --learning-rates 0.1 \
  --vote-thresholds 0.8 \
  --max-weights 3.0 \
  --seeds 0,1
```

## Generated Analysis Outputs

Build figures and tables from committed result artefacts:

```bash
python analysis/export_thesis_assets.py
```

Writes into `analysis/generated/`.

## Determinism

Experiments are deterministic for a fixed `--seed`:

- stratified train/eval split
- epoch shuffling
- vote-head bootstrap initialisation

To reproduce a result, keep `--seed` and all other CLI flags fixed.

## Troubleshooting

`nats-server` not found:

```bash
which nats-server
```

Install it and add to `PATH`, or restrict to in-memory commands.

Import errors:

```bash
python -c "import dopenet; print('ok')"
```

If this fails, the virtual environment is not active or `pip install -r requirements.txt` did not complete. Run from the repository root with the venv activated.

## Result File Index

For the full list of committed artefacts and what they contain, see [results-index.md](results-index.md).