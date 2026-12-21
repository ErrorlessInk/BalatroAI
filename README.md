# BalatroAI

Code, engine patches, tests and paper data for the paper

> **What Keeps Reinforcement Learning Improving in a Luck-Dominated Game That Is Almost Always Lost?
> An Empirical Study on Balatro at Gold Stake** (Xinrui Huang, 2026; arXiv link to follow).

The agent plays Balatro at gold stake, the hardest of eight stakes, on all fifteen decks. The policy
sees only public information. It is an entity transformer trained with PPO, without human data.
The final model wins 22.6% of 9,000 held-out test games with greedy play, and 24.5% with a search
at decision time that also reads only the public state.

## What is here

| Folder | Contents |
|---|---|
| `balatro_ai/` | Python package: observations and actions, the network, PPO training, distillation, evaluation, the decision-time search (`planning/`), and the experiments behind the paper (`experiments/`) |
| `native/` | Rust extension `balatro_native`: the public-state simulator wrapper, candidate actions and their computed consequences (`src/`), and our patches to the engine (`patches/`) |
| `configs/` | Training configurations of the from-scratch ablation (`ablation/`) and the frozen search configuration of the final model (`search-plugin-u3496.json`) |
| `tests/` | Unit and regression tests |
| `paper/` | LaTeX source of the paper (comments removed), its tables (`data/*.tex`), the data behind them (`data/*.json`), the scripts that compute them (`scripts/`) and the figures |
| `scripts/` | Setup and build scripts for Linux and Windows, and helpers for paired comparisons |

## What is not here

- **The raw game records and training checkpoints** (about 30 GB). The paper's numbers are computed
  from them by the scripts in `paper/scripts/`; those scripts are included, but the scripts that
  read raw records cannot be rerun from this repository alone. The derived data they write is
  in `paper/data/`.
- **The trained weights.**
- **The project log.** It was written during the work, in Chinese, and holds private notes. Code
  comments and `paper/data` cite it by date or line number.
- **Anything from the game itself.** The engine is Jackdaw, an independent reimplementation of the
  rules (see below). No game executable, art, audio or data file of Balatro is included.

## Setup

Requirements: Python 3.12 or later, PyTorch 2.8 or later, a Rust toolchain (1.98.1 was used) and
maturin. A CUDA GPU is needed for training at the paper's scale, not for the tests.

The simulator is [Jackdaw](https://github.com/TylerFlar/jackdaw-balatro) v0.3.2, commit
`0d81301187756917ea4a140a9ccf2531b2974480`. It is cloned into `vendor/jackdaw`, and the four
patches in `native/patches/` are applied to it in name order. The bootstrap scripts do all of this,
build the native extension and run the tests:

```bash
bash scripts/bootstrap_linux.sh          # Linux
```

```powershell
powershell -ExecutionPolicy Bypass -File scripts/bootstrap_windows.ps1   # Windows
```

Run the tests on their own:

```bash
python -m pytest -q
```

Training is started with `python -m balatro_ai.train --config <config.json> --run <folder>`.
`balatro_ai/experiments/planner_eval.py` plays the decision-time search against greedy play on
paired games.

## How the work was done

The author conceived the project and set its goal and constraints (gold stake; the policy sees
public information only). The author provided the compute and made the directional decisions:
which training lines to start, stop or restart, which changes to adopt or revert, the step-size and
distillation decisions, the choice of the final model and the single use of the test split. Under
the author's direction, AI coding agents (Claude, Anthropic) wrote the code, designed and ran the
individual experiments, analysed the results and drafted the paper. A second AI tool (Codex,
OpenAI) was used to check the paper. The author reviewed the manuscript, checked the reported
numbers, and takes full responsibility for the content. Code comments keep the dates and some of
the author's decisions as they were recorded at the time, partly in Chinese.

## License

The code is released under the MIT License (`LICENSE`). Third-party sources and their licenses are
listed in `THIRD_PARTY_NOTICES.md`. Balatro is created by LocalThunk and published by Playstack;
this project is not affiliated with either.
