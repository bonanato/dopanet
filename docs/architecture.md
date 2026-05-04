# DopaNet Architecture

Reference for the DopaNet runtime as implemented in this repository. Covers the runtime, message model, learning rule, execution modes, and the configuration behind the committed result artefacts. Scope is limited to implemented behaviour. Where CLI defaults differ from the retained experimental configuration, both are listed explicitly.

## System Overview

DopaNet is a distributed, backpropagation-free classifier built around worker-sharded spiking neurons. One training sample is active at a time. Input activations are converted into spikes, propagated through receptive-field neurons, accumulated by vote neurons, then evaluated by a central coordinator that emits a scalar reward.

The codebase is split into three layers.

- **Domain layer.** Neuron state, events, eligibility traces, routing tables, topology construction.
- **Application layer.** `Brainstem`, `WorkerRuntime`, the trainer, and the worker-process entrypoint for NATS mode.
- **Transport layer.** Carries worker-level routed messages either in memory or over NATS.

## Core Runtime Components

### Brainstem

`Brainstem` is the central coordinator. It owns the worker registry, stores `StimulusEvent` objects by iteration id, collects `VoteEvent` objects, computes a scalar `RewardEvent`, and broadcasts reward to all workers.

In training mode, `Brainstem.inject_stimulus()` converts sparse input activations into `SpikeEvent` objects with source ids of the form `input:<index>`. `Brainstem.compute_reward()` aggregates votes by class and returns `+1.0` if the winning class matches the stimulus label, `-1.0` otherwise. No votes returns `0.0`.

### WorkerRuntime

`WorkerRuntime` owns a set of local neurons, a `RoutingTable`, and a transport implementation. It is responsible for forwarding routed spikes to destination workers, delivering inbound spikes and rewards to local neurons, and publishing votes through an injected vote sink.

Workers exchange transport messages at worker granularity, not neuron granularity. Routing is explicit: every published spike already contains the destination worker id and the tuple of destination neuron ids on that worker.

### Domain Layer

The domain layer is transport-agnostic. It contains immutable domain events in `events.py`, the `Neuron` and `EligibilityTrace` types, an explicit `RoutingTable` and `RemoteTarget`, and the topology construction for local receptive fields.

### Transport Layer

The transport interface is a small protocol with `publish(target_worker_id, event)` and `poll(worker_id)`.

Two implementations exist. `InMemoryTransport` stores per-worker lists of routed messages. `NatsTransport` serialises routed worker messages and votes as JSON over NATS, and exposes a control plane for readiness, iteration completion, and worker snapshots.

## Event Model

| Event | Fields | Notes |
|---|---|---|
| `StimulusEvent` | `iteration_id`, `sample_id`, `label`, `activations: tuple[InputActivation, ...]` | Each `InputActivation` stores `index` and `value`. Activations normalised to a tuple on construction. |
| `SpikeEvent` | `iteration_id`, `source_id`, `value` | Used for input activations and neuron-to-neuron firing. Vote neurons emit `VoteEvent`, not `SpikeEvent`. |
| `VoteEvent` | `iteration_id`, `neuron_id`, `class_id`, `value` | Vote neuron ids start with `vote:`. On threshold crossing, value is `1.0` and `class_id` is parsed from the neuron id. |
| `RewardEvent` | `iteration_id`, `reward` | The only learning signal. Scalar, broadcast uniformly to every worker. |
| `RoutedSpike` | `iteration_id`, `source_id`, `target_ids`, `value` | Worker-level transport message, not a domain event. Delivers one spike to one destination worker, targeting a tuple of neuron ids. |
| `RoutedReward` | `iteration_id`, `target_ids`, `reward` | Worker-level transport message. `Brainstem.broadcast_reward()` sends each worker a local `RoutedReward` covering all neurons it owns. |

## Data Flow for One Training Iteration

1. Trainer creates an `iteration_id` and injects one `StimulusEvent` into the `Brainstem`.
2. `Brainstem` stores the stimulus and converts each activation into an input `SpikeEvent`.
3. Each worker forwards spikes according to its `RoutingTable`. Receptive-field neurons integrate weighted input into membrane state.
4. A hidden neuron crossing threshold emits a `SpikeEvent`. A vote neuron crossing threshold emits a `VoteEvent`.
5. `Brainstem` collects votes for the iteration and computes a scalar reward from the winning class.
6. `Brainstem` broadcasts a `RewardEvent` to all workers. Each neuron updates only synapses whose local eligibility traces match the current iteration and whose postsynaptic neuron fired.
7. Trainer clears per-iteration transient state. In evaluation mode, neuron learning rates are temporarily set to `0.0`.

In in-memory mode, quiescence is detected by draining worker queues until no `RoutedSpike` messages remain. In NATS mode, quiescence goes through an explicit worker iteration-completion barrier.

## Topology

The topology builder creates a feedforward grid of receptive-field neurons over a fixed `28x28` input. Each neuron connects to a local patch of input indices. Receptive-field neurons are distributed across `shard_count` logical shards. The experiment runtime maps shards to worker ids, using `worker-a` and `worker-b` for the first two workers and extending larger layouts with `worker-2`, `worker-3`, and so on.

Vote neurons sit on a designated vote worker, the last in the constructed worker-id sequence. There is one per class, for example `vote:0` and `vote:1` in the binary Fashion-MNIST experiment. Vote neurons connect to all receptive-field neurons. Initial weights use a deterministic bootstrap: sorted receptive-field neuron ids are assigned a preferred class by index modulo class count, and matching vote heads receive a higher initial weight than non-matching ones.

In the binary configuration used for the main experiments, the receptive-field layer contains 49 neurons and the vote head contains 2 vote neurons. Total 51 neurons, 294 learnable synaptic weights (196 input-to-receptive-field, 98 receptive-field-to-vote).

## Learning Rule

Each neuron uses a local reward-modulated Hebbian rule:

Applied to local synapses only. No backpropagation, no global gradient state. The rule is a simplified instance of the three-factor learning family (Frémaux and Gerstner, 2016). The implementation uses a thresholded rate-coded neuron, a discrete eligibility trace, and a binary reward, so the conditions under which three-factor rules approximate gradient ascent on expected reward are not satisfied here.

### Eligibility Traces

Every neuron stores one `EligibilityTrace` per presynaptic source id. On spike arrival, the neuron records `iteration_id`, `pre_value`, and `post_fired=False`. If the neuron crosses threshold in the same iteration, all traces for that iteration are marked `post_fired=True`. On reward, only traces that both match the iteration and have `post_fired=True` are eligible for update. Matching traces are cleared after processing.

### Bounded Weights

Synaptic weights are clipped after every reward-driven update. The retained experimental configuration uses `min_weight = 0.0` and `max_weight = 1.5`. The CLI default in `train_binary.py` uses `max_weight = 3.0`, which is wider and used for exploratory work.

### Best-Model Selection and Early Stopping

The trainer supports `model_selection = "final" | "best"` and optional `patience`. After each epoch the model is evaluated on the held-out split. When evaluation accuracy improves, the current state becomes the best snapshot. In-memory mode does this by direct state copy. NATS mode uses transport control plane snapshots. With patience set, training stops early after the configured number of consecutive non-improving epochs. Final reporting uses the selected model state.

## Execution Modes

### In-Memory

All workers run inside one process connected via `InMemoryTransport`. This is the reference path for the trainer and most integration tests. The committed benchmarks show higher spike throughput for in-memory than NATS at the same two-shard configuration.

### NATS

Workers run as separate processes. `train_binary.py` starts `worker_process.py` instances, waits for explicit worker-ready messages, injects stimuli through the same `Brainstem` interface, and uses an iteration-completion barrier for quiescence.

The NATS control plane covers worker-ready messages, iteration-completion request/reply, vote collection, and snapshot request/reply. At epoch boundaries and at final reporting, the main process requests worker snapshots and reconstructs the trained runtime locally for evaluation and metric export.

### Transport Sensitivity

The two transports are functionally aligned but not numerically identical. On matched seeds, V2 in-memory averaged 0.857 selected evaluation accuracy and V2 over NATS averaged 0.693, a 16-point gap. The likely cause is non-deterministic message delivery ordering: spikes from different workers arrive in different orders depending on network timing, which changes within-iteration firing order, vote formation, and which traces are present at reward time. Small differences accumulate across iterations.

The current architecture does not preserve learning behaviour across transport modes. That is treated as a correctness issue, not just a throughput cost.

## Configuration

### CLI Defaults

The CLI defaults in `train_binary.py` are intended for quick smoke tests, not for retained results.

- `patch_size = 4`
- `stride = 4`
- `learning_rate = 0.1`
- `vote_threshold = 0.5`
- `max_weight = 3.0`
- `epochs = 1`
- `max_iterations = 10`
- `model_selection = "best"`
- `shard_count = 2`

### Retained Experimental Configuration

The retained MVP and V2 result lines use the configuration recorded in `results/final_confirmation_10seed.summary.csv` and `results/v2_confidence_0p25_10seed.summary.csv`.

- dataset: Fashion-MNIST classes `7` and `9`, remapped to labels `0` and `1`
- `transport = "in-memory"`
- `patch_size = 2`
- `stride = 4`
- `learning_rate = 0.2`
- `vote_threshold = 1.0`
- `max_weight = 1.5`
- `epochs = 3`
- `max_iterations = 20`
- `model_selection = "best"`
- `shard_count = 2`

V2 adds two additional flags to the configuration above:

- `confidence_reward_mode = "margin"`
- `confidence_strength = 0.25`

### Confirmed Result Summaries

MVP ten-seed confirmation (`results/final_confirmation_10seed.summary.csv`):

- `run_count = 10`
- `mean_selected_evaluation_accuracy = 0.752`
- `min_selected_evaluation_accuracy = 0.59`
- `max_selected_evaluation_accuracy = 0.86`
- `mean_final_training_accuracy = 0.655`
- `mean_class_0_accuracy = 0.712`
- `mean_class_1_accuracy = 0.792`

V2 ten-seed (`results/v2_confidence_0p25_10seed.summary.csv`):

- `run_count = 10`
- mean `0.788`
- sample SD `0.063`
- median `0.790`
- minimum `0.670`
- maximum `0.860`

Paired V2 versus MVP comparison (`results/v2_vs_mvp_paired_10seed.summary.csv`):

- mean delta `0.036`
- paired `t(9) = 1.014`, `p = 0.337`
- per-seed deltas span `-0.13` to `+0.18`
- three of ten seeds favoured MVP

The 3.6-point shift is not statistically distinguishable from zero at standard thresholds. V2 is documented as a candidate refinement.

Random-reward control (`results/ablation_random_reward_final_seed[0-9].json`):

- `run_count = 10`
- mean final-epoch accuracy `0.459`
- one-sample `t(9) = -1.89`, `p = 0.091`
- not significantly different from chance

Benchmark spike throughput at `shard_count = 2`:

- `results/benchmark_inmemory.csv`: about 2174 to 2244 spikes per second
- `results/benchmark_nats.csv`: about 1179 to 1324 spikes per second

## Known Architectural Constraints

- One sample is in flight at a time.
- Feedforward only. No general recurrence.
- No decay, leak, inhibition, or batching.
- Domain events are transport-agnostic. Routed worker messages are transport-layer envelopes.
- Reward is a single scalar per iteration, not class-specific or synapse-specific.
- Vote neurons are collocated on one designated worker.
- Evaluation disables learning by setting neuron learning rates to zero temporarily.
- The NATS path requires a live NATS server and the Python `nats-py` client.
- The architecture is not transport-invariant. In-memory and NATS execution produce different learning behaviour on matched seeds.
