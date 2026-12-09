# CAR — Neural Representations Through the Lens of Search

CAR studies how the way neural representations are used during training shapes what a shared residual CNN learns and how its representations support downstream search.

The core provides three policy readouts: Local (square-pair features), Global (shared board context), and CAR (action-conditioned cross-attention), with a shared board encoder, value head, position encoding and PUCT search. The training and evaluation interfaces also support frozen-encoder comparisons.

## Repository

- `car_v2/`: model, encoding, evaluation, training and search.
- `tests/`: core representation, interface and search correctness tests.
- [`experiment`](https://github.com/fthyco/CAR/tree/experiment): experimental protocols and reproducibility code for the completed research campaign.

## Dependencies

Python 3.12, PyTorch and python-chess. To run the core tests, install pytest and run `python -m pytest -q`.

The [P2–P8 campaign](https://github.com/fthyco/CAR/actions/runs/48051374352) and its [evidence artifact](https://github.com/fthyco/CAR/actions/runs/48051374352/artifacts/16219197157) are separate from the reusable core. Workflow artifacts are subject to GitHub retention limits.
