<div align="center">

<h1>Act on the Low Frequencies:<br>Prefix Execution of Vision-Language-Action Chunks</h1>

[Ziming Wang](https://openreview.net/profile?id=~Ziming_Wang17)<sup>1</sup>&ensp;
[Jingmin Zhu](https://openreview.net/profile?id=~Jingmin_Zhu1)<sup>2</sup>&ensp;
[Chutian Wang](https://openreview.net/profile?id=~Chutian_Wang3)<sup>3</sup>&ensp;
[Wenhao Zhang](https://openreview.net/profile?id=~Wenhao_Zhang40)<sup>4</sup>&ensp;
[Xiuyu Li](https://openreview.net/profile?id=~Xiuyu_Li2)<sup>5</sup>

<sup>1</sup>The Hong Kong University of Science and Technology&emsp;<sup>2</sup>Monash University&emsp;<sup>3</sup>Sun Yat-sen University<br><sup>4</sup>Xidian University&emsp;<sup>5</sup>Renmin University of China

<a href="https://arxiv.org/abs/2611.41170"><img src="https://img.shields.io/badge/arXiv-2611.41170-b31b1b.svg?logo=arxiv&logoColor=white" alt="arXiv 2611.41170"></a>
<a href="https://github.com/ZenAlexa/act-on-the-low-frequencies/actions/workflows/reproduce.yml"><img src="https://github.com/ZenAlexa/act-on-the-low-frequencies/actions/workflows/reproduce.yml/badge.svg" alt="reproduce"></a>
<a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%E2%80%933.13-3776ab.svg?logo=python&logoColor=white" alt="Python 3.11–3.13"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-750014.svg" alt="Code license MIT"></a>
<a href="https://creativecommons.org/licenses/by/4.0/"><img src="https://img.shields.io/badge/records-CC%20BY%204.0-ef9421.svg" alt="Records license CC BY 4.0"></a>

**Frequency-prefix execution (FPE) sends only the lowest temporal frequencies of each action chunk and executes the
rebuilt chunk: on LIBERO, two of eight cosine rows keep OpenVLA-OFT's task success on Spatial and Object, and four keep
it on LIBERO-10.**

</div>

<p align="center"><img src="assets/teaser.png" width="100%" alt="FPE on OpenVLA-OFT: one LIBERO-Goal episode with two rows sent per call, and the per-task success change of FPE against the quantized full code"></p>

*(a) One OpenVLA-OFT episode with two rows sent per call; (b) success change per task over 50 paired episodes.*

## News

- **2026-12-01** Code and recorded outcomes released.
- **2026-11-30** Paper released on arXiv: [2611.41170](https://arxiv.org/abs/2611.41170).

## Overview

A vision-language-action (VLA) policy controls a robot by predicting an action chunk, a short sequence of future
actions, and a remote policy sends every chunk to the robot as a message. FPE applies the orthonormal discrete cosine
transform (DCT) along time, rounds the coefficients and sends only the first *k* rows, the lowest frequencies, which carry
the overall motion. The robot sets the missing rows to zero, inverts the transform and executes all steps of the
rebuilt chunk, so the policy, its weights and its call schedule stay unchanged and no training is needed. Before
quantization, the error of the rebuilt chunk equals the energy of the rows left out.

The part of a chunk a robot needs varies with the state. **PairGap** is a certificate computed before deployment from
simulator rollouts at saved states. Each comparison of rollouts becomes an edge of a graph whose vertices are the
options the robot could execute, and the worst-case loss of task success from executing the received prefix, against
every option it could wait for, is a shortest-path distance in that graph (Theorem 5).

<p align="center"><img src="assets/pairgap.png" width="100%" alt="PairGap at one LaRA-VLA state: the options, the edges and the shortest-path distances into the executed prefix"></p>

*PairGap at LaRA-VLA state 1 with 64 rollouts per edge: the certificate is 0.076, within the tolerance 0.10.*

**Key results.** *Keeps* means the arm passes the registered two-point non-inferiority test against the quantized full
code over 500 paired episodes per suite and seed.

| Setting | Result | Record |
|---|---|---|
| OpenVLA-OFT, FPE | *k* = 2 (720 of 1,328 bits per call) keeps Spatial (98.8%) and Object (95.8%); *k* = 4 (952 bits) keeps LIBERO-10 (92.6%) | [Spatial](results/decision-adaptive-successive-refinement/openvla-oft-frequency-truncation-v1.json), [Object](results/decision-adaptive-successive-refinement/openvla-oft-every-chunk-extensions-v1.json), [LIBERO-10](results/decision-adaptive-successive-refinement/openvla-oft-libero10-every-chunk-partial-v1.json) |
| π0.5, FPE, seeds 7 and 8 | *k* = 4 (952 of 1,112 bits) keeps all four suites; *k* = 2 keeps Spatial, Object and Goal | [pooled test](results/decision-adaptive-successive-refinement/pi05-every-chunk-seed8-v1.json) |
| OpenVLA-OFT, time truncation, LIBERO-10 | executing four of eight steps per call makes 2.18× the policy calls of native execution and changes success by −5.6 points against a native rerun in the same runtime | [record](results/decision-adaptive-successive-refinement/openvla-oft-libero10-time-truncation-v1.json) |
| PairGap, bank of one chunk per state | certifies all 8 LaRA-VLA states at ε = 0.05 and all 40 Flex-π and 10 Gaussian OpenVLA-OFT states at ε = 0.10 | [LaRA-VLA](results/decision-adaptive-successive-refinement/depth-certificate-shared-seed-k1-v1.json), [Flex-π](results/decision-adaptive-successive-refinement/depth-certificate-flexpi-libero10-k1-v1.json), [OpenVLA-OFT](results/decision-adaptive-successive-refinement/depth-certificate-openvla-oft-relational-full-k1-v1.json) |

## Installation

The method needs Python 3.11 to 3.13 and NumPy.

```sh
git clone https://github.com/ZenAlexa/act-on-the-low-frequencies.git
cd act-on-the-low-frequencies
uv sync --frozen
```

Without [uv](https://docs.astral.sh/uv/), run `pip install -e .` and pass `PYTHON=python3` to `make`. The distribution
is `act-on-the-low-frequencies`; Python imports `fpe` and `pairgap`.

## Quick start

[`examples/quickstart.py`](examples/quickstart.py) codes one action chunk with FPE and certifies executing a received
prefix at one state with PairGap:

```python
"""Send the two lowest cosine rows of an action chunk; certify executing a received prefix."""

import hashlib

import numpy as np

import fpe
from pairgap import DecisionGraph, clopper_pearson_lower, clopper_pearson_upper

# FPE: the policy predicts 8 steps x 7 action dimensions; the message carries 2 lowest rows.
rng = np.random.default_rng(0)
chunk = np.cumsum(rng.normal(0.0, 0.05, size=(8, 7)), axis=0)
binding = hashlib.sha256(chunk.tobytes()).hexdigest()  # ties the message to this chunk

code = fpe.encode(chunk, binding=binding)  # cosine rows along time, rounded at scale 10
message = code.message(2)  # the bytes sent to the robot
received = fpe.decode(message, binding=binding)  # missing rows set to zero, 8 steps rebuilt

error = np.linalg.norm(received.chunk - code.quantized_full_chunk)
print(f"bits per message: k=2 {code.bits(2)}, k=4 {code.bits(4)}, full code {code.bits(8)}")
print(f"executed chunk {received.chunk.shape}, "
      f"error to the quantized full code {error:.4f}, "
      f"norm of the rows left out {code.residual(2):.4f}")

# PairGap: options 0 and 1 are candidate 1's received prefix and its full code in flight,
# options 2 and 3 those of candidate 2. Each sampled edge has 64 rollouts, and the online
# error 0.025 splits over one absolute and one paired edge.
n, online = 64, 0.025
absolute = clopper_pearson_upper(0, n, online / 2)  # prefix 1 failed on none of its seeds
paired = clopper_pearson_upper(0, n, online / 4) - clopper_pearson_lower(1, n, online / 4)
depth = clopper_pearson_upper(3, 448, 0.025)  # other states: prefix failed, full code won

graph = DecisionGraph(lower=[0, 0, 0, 0], upper=[absolute, 1, 1, 1])
graph.constrain(2, 0, paired)  # mu_0 - mu_2 <= paired, from 64 shared seeds of both prefixes
graph.constrain(1, 0, depth)  # mu_0 - mu_1 <= depth, full code 1 into prefix 1
graph.constrain(3, 2, depth)
certificate = graph.certificate([0])
names = ["z", "prefix 1", "full 1", "prefix 2", "full 2"]
path = " -> ".join(names[vertex] for vertex in certificate.paths[certificate.challenger])
regret = float(certificate.upper_regret)
print(f"worst-case regret of executing prefix 1: {regret:.4f}, witness path {path}")
```

```sh
uv run --frozen python examples/quickstart.py
```

```text
bits per message: k=2 720, k=4 952, full code 1328
executed chunk (8, 7), error to the quantized full code 0.2449, norm of the rows left out 0.2449
worst-case regret of executing prefix 1: 0.0662, witness path prefix 2 -> z -> prefix 1
```

The error to the quantized full code equals the norm of the rows left out (Eq. 3), and the message sizes are those of
Eq. 4. The public functions and the part of the paper each one implements:

| Function | Implements |
|---|---|
| `fpe.encode(chunk, *, binding, scale=10.0)` | Temporal DCT, rounding at scale *s* and the nested row packets of a chunk (Section 3.1) |
| `FrequencyRowCode.message(k)`, `fpe.decode(message, *, binding)` | The *k*-row message and the rebuilt chunk of all steps (Eq. 1) |
| `FrequencyRowCode.bits(k)` | Serialized size ℓ(*k*) of a *k*-row message (Eq. 4, Proposition 1) |
| `FrequencyRowCode.residual(k)` | Norm of the quantized rows left out, the error to the quantized full code (Eq. 3) |
| `fpe.transmit(chunk, k, *, binding)` | Encode, send *k* rows and decode one chunk, as the LIBERO runners do at every call (Section 4.1) |
| `fpe.encode_discrete_gripper(code)`, `fpe.decode_discrete_gripper(message, *, binding)` | Two rows with a ternary gripper channel (Appendix C.5) |
| `pairgap.clopper_pearson_upper(c, n, δ)`, `pairgap.clopper_pearson_lower(c, n, δ)` | Clopper–Pearson limits that weight the absolute, paired and depth edges (Section 5.1) |
| `pairgap.DecisionGraph(lower, upper)`, `.constrain(b, a, w)`, `.certificate(executable)` | Edge μ<sub>a</sub> − μ<sub>b</sub> ≤ *w* and the certificate R<sub>w</sub>(a) with its witness path (Eq. 7, Theorem 5) |
| `DecisionGraph.extremal_costs(challenger)` | Failure rates that attain the certified regret (Theorem 5) |
| `pairgap.collect_fresh_pairs(...)` | Fresh-seed paired sampling: both options of an edge run on each new seed until a certificate or the budget (Appendix F.4) |
| `pairgap.empirical_bernstein_radius(...)` | Empirical-Bernstein radius of a paired edge (Appendix F.4) |
| `pairgap.PlannedBetting(...)` | Betting bounds on a mean in [0, 1] over a planned sample window (Proposition 15) |

## Reproducing the paper

```sh
make reproduce
```

`make reproduce` reruns 14 analyses on the recorded per-episode and per-rollout outcomes, writes their outputs to
`reproduced/` and compares each output with the recorded file. It takes about 10 seconds on an Apple M4 Pro CPU and
prints:

```text
match     reproduced/openvla-oft-precision-prefix-v1.json
match     reproduced/official-scale-openvla-oft-v1.json
match     reproduced/openvla-oft-frequency-truncation-v1.json
match     reproduced/depth-certificate-v1.json
match     reproduced/variance-adaptive-paired-certificates-v1.json
match     reproduced/relation-discordance-v1.json
match     reproduced/lara-analysis.json
match     reproduced/libero10-panel-counts.json
match     reproduced/openvla-oft-every-chunk-extensions-v1.json
match     reproduced/openvla-oft-second-seed-v1.json
match     reproduced/openvla-oft-libero10-time-truncation-v1.json
match     reproduced/openvla-oft-rate-success-curves-v1.json
match     reproduced/pi05-every-chunk-v1.json
match     reproduced/pi05-every-chunk-seed8-v1.json
```

An output that agrees with its record up to floating-point rounding prints `close`.

The longer replays:

- `make replay-heldout` replays the held-out selection study of Figures 11 and 12 (about seven minutes on the same CPU)
  and prints one `match` line.
- `make certificate-banks` regenerates three certificate banks of Table 13 and prints three `match` lines.
- `make fast-prices` prices the LaRA-VLA and Flex-π chunks under the public FAST+ processor (Figures 8 and 9).
- `make spectral-figure` installs the optional matplotlib extra and draws the per-task energy and success change on
  Spatial and Goal to `figures/spectral-tasks.pdf`.
- `python experiments/headline_table.py` prints the tables of [Results](#results) from the recorded files.

<details>
<summary>Paper → code map: the command and the record behind each figure, table and headline number</summary>

Record names are relative to `results/decision-adaptive-successive-refinement/`; paths that start with `results/` are
given in full.

| Paper | Command | Records |
|---|---|---|
| Figure 1 | `make every-chunk extensions precision-prefix` | `openvla-oft-frequency-truncation-v1.json`, `openvla-oft-every-chunk-extensions-v1.json`, `openvla-oft-libero10-every-chunk-partial-v1.json`, `openvla-oft-precision-prefix-shards-20261002/` |
| Figure 2, Table 7 | `make extensions` | `openvla-oft-rate-success-curves-v1.json` |
| Figure 3 | `make spectral-depth libero10-panel` | `results/spectral-depth-s4-v1/lara-analysis.json`, `libero10-panel-counts.json` |
| Figure 4 | `make certificates` | `depth-certificate-v1.json`, `results/fresh-method-comparison-v1.json` |
| Figure 5, Table 12 | `make certificates` | `depth-certificate-v1.json` |
| Figure 6 | `make every-chunk` | `official-scale-openvla-oft-v1.json`, `openvla-oft-frequency-truncation-v1.json` |
| Figure 7 | `make every-chunk spectral-figure`, `python experiments/analyze_task_energy_success.py --output reproduced/openvla-oft-task-energy-success-v1.json` | `openvla-oft-frequency-truncation-v1.json`, `openvla-oft-libero10-every-chunk-partial-v1.json`, `openvla-oft-spectral-geometry-v1.json`, `openvla-oft-task-energy-success-v1.json` |
| Figures 8 and 9 | `make fast-prices` | `fast-row-prices-v1.json` |
| Figure 11 | `make replay-heldout` | `held-out-selection-replay-v1.json` |
| Figure 12 | `make replay-heldout certificates` | `held-out-selection-replay-v1.json`, `variance-adaptive-paired-certificates-v1.json` |
| Tables 1 and 4 | `make every-chunk extensions pi05`, `python experiments/headline_table.py` | `openvla-oft-frequency-truncation-v1.json`, `openvla-oft-libero10-every-chunk-partial-v1.json`, `openvla-oft-libero10-time-truncation-v1.json`, `openvla-oft-every-chunk-extensions-v1.json`, `pi05-every-chunk-v1.json`, `pi05-every-chunk-seed8-v1.json` |
| Table 2 | `make precision-prefix` | `openvla-oft-precision-prefix-v1.json` |
| Table 3 | [LIBERO.md](LIBERO.md#pinned-revisions) | |
| Table 5 | `make extensions` | `openvla-oft-second-seed-v1.json`, `openvla-oft-every-chunk-extensions-v1.json` |
| Table 6 | `make pi05` | `pi05-every-chunk-v1.json`, `pi05-every-chunk-seed8-v1.json` |
| Table 10 | `make spectral-depth libero10-panel fast-prices` | `results/spectral-depth-s4-v1/lara-analysis.json`, `libero10-depth-panel-e3-shards/`, `fast-row-prices-v1.json` |
| Table 11 | `make libero10-panel` | `libero10-panel-counts.json` |
| Table 13 | `make certificates certificate-banks`, `python experiments/headline_table.py` | `depth-certificate-v1.json`, `depth-certificate-shared-seed-k1-v1.json`, `depth-certificate-flexpi-libero10-v1.json`, `depth-certificate-flexpi-libero10-k1-v1.json`, `depth-certificate-openvla-oft-relational-full-v1.json`, `depth-certificate-openvla-oft-relational-full-k1-v1.json` |
| Section 4.2 and abstract: time truncation on LIBERO-10, 2.18× calls, −5.6 points | `make extensions` | `openvla-oft-libero10-time-truncation-v1.json` |

</details>

## Results

Task success (%) of every-chunk execution on the four LIBERO suites, 500 episodes per suite and arm, printed by
`python experiments/headline_table.py` from
[`openvla-oft-frequency-truncation-v1.json`](results/decision-adaptive-successive-refinement/openvla-oft-frequency-truncation-v1.json),
[`openvla-oft-libero10-every-chunk-partial-v1.json`](results/decision-adaptive-successive-refinement/openvla-oft-libero10-every-chunk-partial-v1.json),
[`openvla-oft-every-chunk-extensions-v1.json`](results/decision-adaptive-successive-refinement/openvla-oft-every-chunk-extensions-v1.json)
(Object), [`pi05-every-chunk-v1.json`](results/decision-adaptive-successive-refinement/pi05-every-chunk-v1.json) and
[`pi05-every-chunk-seed8-v1.json`](results/decision-adaptive-successive-refinement/pi05-every-chunk-seed8-v1.json).
Bits/call is the fixed-length price of one message. ✓ marks an FPE arm that passes the registered non-inferiority test
against the quantized full code (2-point tolerance, one-sided exact sign-flip test over task units at level 0.025; π0.5
pools the 20 task-seed units of seeds 7 and 8).

| OpenVLA-OFT, seed 7 | Bits/call | Spatial | Object | Goal | LIBERO-10 |
|---|---:|---:|---:|---:|---:|
| Native full chunk | 1,328 | 98.4 | 97.6 | 97.0 | 93.8 |
| Quantized full chunk | 1,328 | 98.6 | 94.8 | 97.6 | 92.2 |
| FPE, k = 2 rows | 720 | 98.8 ✓ | 95.8 ✓ | 96.6 | 90.0 |
| FPE, k = 4 rows | 952 | 98.8 ✓ | 94.8 | 96.8 | 92.6 ✓ |

| π0.5, seeds 7 and 8 | Bits/call | Spatial | Object | Goal | LIBERO-10 |
|---|---:|---:|---:|---:|---:|
| Native full chunk | 1,112 | 98.4 | 99.4 | 96.5 | 93.1 |
| Quantized full chunk | 1,112 | 98.8 | 98.5 | 96.4 | 92.9 |
| FPE, k = 2 rows | 720 | 98.6 ✓ | 98.5 ✓ | 96.1 ✓ | 92.8 |
| FPE, k = 4 rows | 952 | 98.5 ✓ | 98.5 ✓ | 96.2 ✓ | 92.8 ✓ |

States whose certified success-loss bound is at most 0.10 at the largest rollout budget, for the bank of four sampled
candidates and for the bank of one chunk per state, from the six `depth-certificate-*` records of Table 13:

| Rule, bank | LaRA-VLA (8 states) | Flex-π LIBERO-10 (40 states) | Gaussian OpenVLA-OFT Goal (10 states) |
|---|---:|---:|---:|
| Absolute bound, four candidates | 6 | 0 | 0 |
| PairGap, four candidates | 6 | 0 | 0 |
| Absolute bound, one candidate | 6 | 0 | 0 |
| PairGap, one candidate | 8 | 40 | 10 |

## LIBERO episodes on a GPU

The closed-loop episodes run the public OpenVLA-OFT and openpi code with the released checkpoints on a Linux host with
an NVIDIA GPU. [LIBERO.md](LIBERO.md) gives the requirements, the pinned revisions of Table 3, the commands for
OpenVLA-OFT and π0.5 at a given number of rows, the job lists of every recorded study and the conversion of finished runs
into the shard records under `results/`.

## Repository structure

```text
act-on-the-low-frequencies/
├── fpe/                    FPE codec: encode, message, decode, bits, residual, transmit
├── pairgap/                PairGap certificate: constraint graph, Clopper–Pearson edges
├── examples/               quickstart.py, the Quick start above
├── experiments/            analyses behind the paper's figures and tables, record comparison
│   └── protocols/          registered arms, seeds and decision rules of each study
├── scripts/                LIBERO runners, job lists and runtime setup (LIBERO.md)
├── results/                recorded outcomes, read-only (CC BY 4.0)
│   ├── decision-adaptive-successive-refinement/   shards and aggregates of every study
│   ├── spectral-depth-s4-v1/                      restored-state LaRA-VLA and Flex-π banks
│   ├── frontier-lara-libero/                      LaRA-VLA independent continuations
│   └── fresh-method-comparison-v1.json            LaRA-VLA panel of the certificate study
├── figures/                spectral_tasks.py and its style (make spectral-figure)
├── assets/                 figures of this README
├── .github/workflows/      reproduce.yml: make reproduce on every push and pull request
├── Makefile                make reproduce, the longer replays and the paper → code targets
├── LIBERO.md               closed-loop LIBERO episodes on a GPU
├── CITATION.cff
├── pyproject.toml, uv.lock, .python-version
└── LICENSE
```

## Acknowledgements

The episodes run the [OpenVLA-OFT](https://github.com/moojink/openvla-oft) LIBERO runner and its
[released checkpoints](https://huggingface.co/moojink), π0.5 served by [openpi](https://github.com/Physical-Intelligence/openpi),
and the [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) benchmark. The message prices use the
[FAST+](https://huggingface.co/physical-intelligence/fast) tokenizer, and the restored-state studies use the released
[LaRA-VLA](https://arxiv.org/abs/2602.01166) and [Flex-π](https://arxiv.org/abs/2608.10860) policies.

## Citation

```bibtex
@article{wang2026act,
  title   = {Act on the Low Frequencies: Prefix Execution of Vision-Language-Action Chunks},
  author  = {Wang, Ziming and Zhu, Jingmin and Wang, Chutian and Zhang, Wenhao and Li, Xiuyu},
  journal = {arXiv preprint arXiv:2611.41170},
  year    = {2026}
}
```

## License

The code is released under the [MIT License](LICENSE). The recorded outcomes under `results/` are released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). LIBERO, OpenVLA-OFT, openpi, the released checkpoints
(OpenVLA-OFT, π0.5, LaRA-VLA, Flex-π) and the FAST+ tokenizer keep their own licenses.
