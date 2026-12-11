# Learning to Schedule Heterogeneous Assembly over Bottlenecked Topologies

**From Global Scheduling to Continuous Navigation** — AAAI 2027

![Continuous execution of one schedule with and without the passage-contention adapter](media/adapter_on_off.gif)

*One schedule of our learned scheduler (50 tasks, 15 robots of 5 species) executed in continuous space.
With the passage-contention adapter (left) each single-lane passage carries one direction of travel at
a time; without it (right) robots meet head-on inside passages (magenta) and the tasks finish 325 s later.*

Heterogeneous robots form coalitions to serve assembly tasks on a topological
map whose single-lane passages (bottlenecks) admit one direction of travel at a
time.  A learned scheduler dispatches one robot per decision; a topology
encoder with topological-distance bias scores the candidate tasks.  The
resulting schedules are executed in continuous space with MPPI control and a
passage-contention adapter.

## Repository layout

```
bsched/                     scheduling environment, policies, training, evaluation
  env/scheduling_env.py       event-driven environment (VMAS scenario), passage contention
  env/topology_generator.py   random cross-shaped topologies with bottleneck gates
  env/instances.py            instance export / generation
  models/policy.py            Ours (topology GNN + pointer decoder) and Attention-RL
  baselines/                  Greedy, AVNR, CTAS-D and plan replay in the environment
  train.py                    MAPPO training (BenchMARL)
  checkpoint.py, evaluate.py  policy files and batched evaluation
scripts/                    instance sets, evaluation, timing, result tables
figures/make_figures.py     training curves, MS distribution, computation time
continuous/                 continuous execution: layouts, MPPI, passage adapter
data/instances/             test (in-distribution) and OOD instance sets
data/layouts/               physical layouts used for continuous execution
media/                      animation shown above
checkpoints/                trained policies: ours, attention_rl, wo_topo_dist; seeds 0-2
results/                    all results reported in the paper
```

## Installation

Python 3.10, tested on Linux with CUDA 12.

```bash
pip install -r requirements.txt
pip install -e .
```

## Quick start

Evaluate a trained policy on the in-distribution test set:

```bash
python scripts/evaluate.py rl --set data/instances/test.json \
    --checkpoints checkpoints/ours_seed0.pt --out outputs/rl_test.json
```

Each row is `{setting, seed, makespan, success_rate}` for one instance; a
setting `50_5x3` means 50 tasks and 5 species with 3 robots each
(15 robots).  Incomplete episodes have makespan `T_max = 200`.

## Reproducing the paper

All result files are included, so every table and figure can be regenerated
without re-running anything:

```bash
python scripts/summarize.py           # main table, ablation, computation time
python figures/make_figures.py        # fig_train, fig_ms_box, fig_ct
python continuous/aggregate.py --episodes results/continuous/episodes   # continuous execution table
```

To recompute the results:

```bash
# 1. instance sets (identical to data/instances)
python scripts/make_instance_sets.py --out-dir outputs/instances

# 2. learned policies, test and OOD
python scripts/evaluate.py rl --set data/instances/test.json --checkpoints checkpoints/*.pt --out results/rl_test.json
python scripts/evaluate.py rl --set data/instances/ood.json  --checkpoints checkpoints/*.pt --out results/rl_ood.json

# 3. baselines (AVNR 5 s, CTAS-D 30 s with 16 threads)
python scripts/evaluate.py baselines --set data/instances/test.json --out results/baselines_test.json
python scripts/evaluate.py baselines --set data/instances/ood.json  --out results/baselines_ood.json

# 4. single-instance computation time on one CPU thread
python scripts/time_policy.py --set data/instances/test.json \
    --checkpoint checkpoints/ours_seed0.pt --out results/timing/ours_seed0_test.json
```

Policy evaluation is deterministic and reproduces the included results
exactly.  AVNR and CTAS-D are wall-clock-limited searches, so their numbers
vary slightly with the machine.

### Training

The defaults reproduce the paper (9.98 M frames, 64 collector processes):

```bash
python -m bsched.train --model ours --seed 0 --save-folder runs/ours_s0
python -m bsched.train --model attention_rl --seed 0 --save-folder runs/attention_rl_s0
python -m bsched.train --model ours --no-topo-distance --seed 0 --save-folder runs/wo_topo_dist_s0
```

The policy is written to `<save-folder>/policy.pt` and can be evaluated as
above.  Training curves of the released policies are in
`results/training_curves`.

### Continuous execution

The 20 lowest-seed instances of the (50, 15, 5) test setting are executed on
length-preserving layouts (12 m per topology length unit, plaza radius 3 m).

```bash
# high-level schedules (the ones used in the paper are in results/continuous/schedules)
python continuous/export_schedules.py --out-dir outputs/continuous/schedules

# layouts (identical to data/layouts)
python continuous/layout.py --out-dir outputs/layouts

# episodes: adapter on for all methods, and Ours without adapter
python continuous/run_batch.py --methods ours attention_rl greedy avnr --adapter on --devices cuda:0
python continuous/run_batch.py --methods ours --adapter off --devices cuda:0
python continuous/aggregate.py
```

`run_continuous.py` runs a single episode (`--method ours --instances 0`).
The animation above is rendered from instance 10 (seed 901010):

```bash
python continuous/run_continuous.py --method ours --adapter on  --instances 10
python continuous/run_continuous.py --method ours --adapter off --instances 10
python continuous/render_comparison.py \
    outputs/continuous/episodes/50_5x3_ours_adapteron/seed901010.json \
    outputs/continuous/episodes/50_5x3_ours_adapteroff/seed901010.json --out media/adapter_on_off.gif
```

By default the episodes use the schedules of `results/continuous/schedules`;
they reproduce the included episode results exactly.

## License

MIT, see [LICENSE](LICENSE).
