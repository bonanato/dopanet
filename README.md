# DopaNet

A distributed event-driven runtime for backpropagation-free neural learning. Neurons are sharded across workers, spikes are routed explicitly, and a central brainstem broadcasts one scalar reward. No global gradient is transported.

This repository contains the implementation, experiment code, documentation, and committed result artefacts used in the dissertation.

## What it shows

DopaNet is a proof of concept for one question: can a distributed neural system learn with local synaptic updates and a single scalar reward, without backpropagation?

On a binary Fashion-MNIST task across ten seeds, the answer is yes. The MVP variant reaches mean accuracy `0.752`, against chance at `0.500`. A random-reward control falls to `0.459`, close to chance. Logistic regression and an MLP both reach `0.923` on the same task and split, so DopaNet does not match standard supervised baselines on this problem.

The runtime also makes the systems cost visible. It runs in memory and over NATS, and the two paths do not preserve learning behaviour exactly on matched seeds.

## Quick start

Python 3.14.x. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

Run a smoke experiment:

```bash
python -m dopenet.experiments.train_binary \
  --transport in-memory \
  --max-iterations 10 \
  --epochs 3 \
  --seed 0
```

For full experiment commands and the retained result lines, see [docs/reproducibility.md](docs/reproducibility.md).


## Documentation

Key documents in `docs/`:

- [docs/architecture.md](docs/architecture.md): runtime structure, event model, learning rule, and retained configurations.
- [docs/reproducibility.md](docs/reproducibility.md): commands for the retained result lines and supporting artefacts.
- [docs/results-index.md](docs/results-index.md): manifest of committed result artefacts grouped by role.
- [Bonanato_DopaNet_2026_dissertation.pdf](Bonanato_DopaNet_2026_dissertation.pdf): DopaNet Dissertation.

For methodology and interpretation, see the dissertation.

## Headline results

| Result line | Mean accuracy | n seeds | Notes |
|---|---|---|---|
| MVP confirmation | 0.752 | 10 | t(9) = 8.17, p < 0.001 vs chance |
| V2 global confidence | 0.788 | 10 | Paired t(9) = 1.01, p = 0.34 vs MVP. Not significant. |
| Random-reward control | 0.459 | 10 | Final-epoch reporting. Not significantly different from chance. |
| Logistic regression | 0.923 | 3 | Matched task and split. |
| MLP classifier | 0.923 | 3 | Matched task and split. |

V2 is reported as a candidate refinement, not an established improvement. The 16-point gap between in-memory (`0.857`) and NATS (`0.693`) on matched seeds is a correctness problem, not just a throughput issue.

## Reproducibility

All retained result artefacts are committed under `results/`. Every command in [docs/reproducibility.md](docs/reproducibility.md) is deterministic for a fixed `--seed`. Keep `--patience 2` fixed when reproducing the retained MVP and V2 lines.
