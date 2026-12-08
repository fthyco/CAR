# Contextual Action Representation (CAR)

**Search-aware, action-centric representations for Monte Carlo Tree Search.**

CAR explores how neural representations can make additional search computation more useful. Rather than treating legal actions solely as output indices of a policy network, CAR constructs a board-conditioned representation for each candidate action.

[Research paper](throught_the_mcts.pdf) · [Model](model/contextual_policy.py) · [Evaluation](notebooks/evals/car_search_utility_benchmark.ipynb)

## Architecture

Given a chess position, each legal move queries a shared representation of the board through cross-attention. The resulting contextual action representations are used for both policy prediction and position evaluation.

```mermaid
flowchart TD
    B[Board state] --> E[Residual board encoder]
    A[Legal actions] --> M[Action embeddings]
    M --> S[Move self-attention]
    E --> C[Action-to-board cross-attention]
    S --> C
    C --> R[Contextual action representations]
    R --> P[Per-action policy scores]
    R --> V[Attention-pooled position value]
    P --> T[MCTS]
    V --> T
```

For a state $s$ and legal action $a$, the network learns a representation $r(s,a)$ rather than relying exclusively on a shared state-level representation.

- **Action encoder:** learned embeddings of legal moves, with optional move-to-move self-attention.
- **Board encoder:** spatial board tokens conditioned on player Elo and search budget.
- **Interactor:** actions provide queries; board tokens provide keys and values.
- **Policy and value:** individual action scores and an attention-pooled estimate of the position.

## Search-aware learning

CAR is trained using supervised learning augmented with Monte Carlo Tree Search trajectories (SL-MCTS). Search decisions at different simulation budgets are evaluated using Stockfish-derived move-quality signals.

The objective is to learn representations that support effective downstream search, not just accurate predictions before search.

## Experimental results

Reported results on a held-out benchmark of 979 chess positions. The comparison uses two checkpoints of the same CAR architecture, labeled Epoch 0 and Epoch 5 in the evaluation notebook.

| MCTS simulations | Epoch 0 | Epoch 5 |
| ---: | ---: | ---: |
| 0 | 9.70% | **17.06%** |
| 25 | 11.95% | **21.65%** |
| 50 | 12.16% | **23.70%** |
| 100 | 13.69% | **24.21%** |
| 200 | 14.81% | **26.56%** |
| 400 | 14.40% | **29.11%** |

Accuracy measures agreement with the benchmark's reference moves.

At 400 simulations, the stronger checkpoint gains **12.05 percentage points** over its raw policy, compared with **4.70** for the other checkpoint. Search corrects 118 net decisions versus 46. The reported paired difference in accuracy is 14.71 percentage points (95% bootstrap CI: 11.54–17.77).

These findings illustrate how learned representations can differ in the decision improvement extracted from search. The checkpoint comparison does not isolate the effect of action-to-board attention against a state-centric architecture.

## Repository

| Directory | Contents |
| --- | --- |
| [`model/`](model/) | CAR architecture, supervised learning and self-play |
| [`core/`](core/) | Native C++ chess environment and bindings |
| [`model/rl/mcts_core/`](model/rl/mcts_core/) | Native MCTS implementation |
| [`data/`](data/) | Position encoding, sampling and data loading |
| [`conf/`](conf/) | Model, training and search configurations |
| [`notebooks/`](notebooks/) | Data preparation, evaluation and diagnostics |
| [`tests/`](tests/) | Model, data and search tests |

## Evaluation

- [Search utility benchmark](notebooks/evals/car_search_utility_benchmark.ipynb)
- [Representation probing](notebooks/evals/CAR%20Rep.ipynb)
- [Attention analysis](notebooks/evals/pure_sl_attention_eval.ipynb)
- [128-dimensional CAR configuration](conf/model/car_dense_128.yaml)

The benchmark requires the native `fast_core` extension, the held-out Parquet dataset and the corresponding TorchScript checkpoints. The current repository does not include these artifacts or the `setup_fast_core.py` build entry point referenced by `rebuild_fast_core.sh`; the evaluation is therefore not fully reproducible from a fresh clone alone.

## Citation

```bibtex
@misc{fathy2026contextual,
  title  = {Contextual Action Representation: Search-Aware, Action-Centric Representations for Monte Carlo Tree Search},
  author = {Fathy, Muhammad},
  year   = {2026},
  url    = {https://github.com/fthyco/CAR}
}
```
