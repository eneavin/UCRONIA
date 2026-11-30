# UCRONIA

Counterfactual query processing over LLM-agent simulations: code for the
paper *Back to the Future, Incrementally: Counterfactual Query Processing
over LLM-Agent Simulations* (VLDB 2027 submission).

Given a completed simulation in which every agent decision is made by an
LLM, UCRONIA answers *what-if* queries by re-executing only the decisions an
intervention affects, with the same result as a full re-simulation.

1. **Fixed noise.** Each decision chooses among enumerated options by
   Gumbel-max, with noise keyed by `(seed, agent, tick, slot, option)`, so a
   counterfactual is well defined.
2. **Decision provenance.** Agents read state through a reader that records
   phantom-safe read-sets.
3. **Incremental propagation.** After an intervention, only decisions whose
   read-set touches state that differs from the factual run are re-examined;
   a decision whose re-rendered prompt is unchanged is reused without calling
   the model.

## Layout

```
src/ucronia/   core: state store, decisions, noise, reader, log, queries
  engine/      executor and policies (full, fork, prompt_cache, ucronia), dirty set, approximate mode
  sims/        workloads: hello, commute, opinion, market, memory
  backends/    mock, transformers (hf), vllm, ollama
experiments/   campaign runner (run.py), determinism check, plots
configs/       campaign and backend configurations (configs/main/: the GPU campaign)
scripts/gpu/   environment setup and detached runs on a GPU machine
tests/
```

## Install and test (CPU)

Python >= 3.11.

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-lock.txt && pip install -e ".[dev]"
make test-fast
```

`tests/test_invariants.py::test_counterfactual_equivalence` checks the
exactness theorem on every workload and policy over random interventions:
the decision log and final state of `fork`, `prompt_cache` and `ucronia`
are bit-identical to a full counterfactual re-run with the same seed.

## Experiments

Small scale on CPU, with a deterministic mock backend in place of the LLM
(4 workloads, N up to 1,000, 4 policies, plus the variance experiment):

```
python experiments/run.py --config configs/cpu_mock.yaml --out results --data data
```

Results go to `results/cpu_mock/{runs,curves,variance}.csv`; every column
except wall-clock times is a deterministic function of the configuration.
`python experiments/plots.py --results results/cpu_mock --out figs` draws
the figures.

GPU campaign of the paper: `Qwen/Qwen2.5-7B-Instruct` (revision
`a09a35458c702b33eeacc393d103063234e8bc28`), float16, transformers backend
with fixed-shape batching, which makes scores independent of batch
composition. Our runs used torch 2.4.0, transformers 4.45.2, CUDA 12.1 on
one NVIDIA A30 (18.6 GPU-hours).

```
pip install -e ".[dev,hf]"
scripts/gpu/run_bg.sh main scripts/gpu/main.sh     # detached; log in logs/main.log
```

`main.sh` first checks that scores are bit-identical across batch sizes and
orders (`experiments/check_determinism.py`) and stops otherwise, then runs
the slices in `configs/main/`. Jobs are keyed by a hash of their
configuration and checkpoint every tick: after an interruption, run the
same command again. `scripts/gpu/checks.sh` runs the additional checks
(`configs/checks/`): an extended determinism check with adversarial prompts and
a whole-trajectory comparison of `ucronia` against the full re-run, with
per-tick digests of decisions, writes and state (`trajectory.csv`).

The full proof of the exactness theorem is in `extended.pdf`, the extended
version of the paper.

## Authors and license

Enea Vincenzo Napolitano and Elio Masciari, University of Naples Federico II.
MIT License (`LICENSE`).
