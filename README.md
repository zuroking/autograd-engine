English | [Русский](README.ru.md)

# autograd-engine

A minimal reverse-mode automatic differentiation framework built on NumPy — in the spirit of
[micrograd](https://github.com/karpathy/micrograd), but operating on **tensors** instead of scalars:
full broadcasting in the backward pass, `nn` layers, loss functions and an SGD optimizer —
in other words, a complete minimal training loop, not just an engine.

![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Types](https://img.shields.io/badge/mypy-strict-blue)

## Features

- **Dynamic graph (define-by-run)**, PyTorch-style: the graph is built as code executes,
  backward runs through an iterative topological sort (explicit stack, no recursion).
- **Full broadcasting with correct gradient reduction** — a single `reduce_grad_to_shape`
  utility un-sums broadcast gradients for every binary op; the classic silent-bug spot,
  covered by dedicated central-difference gradchecks.
- **float64 everywhere** — a single project dtype, chosen so the gradcheck tolerances
  (`atol=1e-4, rtol=1e-3`) are meaningful.
- **Fail-loud philosophy** — invalid inputs raise `ValueError` instead of silently
  producing NaN: shape/label contracts on losses, gradient-shape contracts in the optimizer.
- **Honest gradient semantics**: untouched leaves keep `grad is None`; repeated `backward()`
  accumulates (locked-in PyTorch-like semantics, pinned by tests); constants fall out of the
  graph entirely.

## Operations

| Category | API |
|---|---|
| Arithmetic | `+ - * / **` (unary `-`), reflected forms, scalars/ndarrays coerced to constant tensors |
| Matmul | `@` — strictly 2D, batch is the first axis |
| Reductions | `sum(axis=None \| int \| tuple, keepdims=False)`, `mean(...)` |
| Activations | `Tensor.relu()`, `Tensor.softmax(axis=-1)` (numerically stable) |
| Losses | `MSELoss`, `CrossEntropyLoss` (logits + integer labels, mean reduction, fused `log_softmax`) |
| Layers | `Linear` (He init, `x @ W + b`), `ReLU`, `Softmax`, `Sequential` (recursive `parameters()`) |
| Optimizer | `SGD(parameters, lr, momentum=0.0)` — PyTorch convention `v = m*v + g` |

## Quick start

```bash
git clone <your-repo-url>
cd autograd
pip install -e ".[dev]"
```

A minimal training loop — MLP on XOR, converges in ~15 epochs:

```python
import numpy as np
from autograd_engine import Tensor
from autograd_engine.nn import Linear, ReLU, Sequential
from autograd_engine.loss import CrossEntropyLoss
from autograd_engine.optim import SGD

np.random.seed(42)

X = Tensor(np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]))
labels = np.array([0, 1, 1, 0])

model = Sequential(Linear(2, 8), ReLU(), Linear(8, 2))
loss_fn = CrossEntropyLoss()
opt = SGD(model.parameters(), lr=0.5, momentum=0.9)

for epoch in range(1, 1001):
    opt.zero_grad()
    logits = model(X)
    loss = loss_fn(logits, labels)
    loss.backward()
    opt.step()
    if float(loss.data) < 0.05 and (logits.data.argmax(axis=-1) == labels).all():
        break

print(f"epoch {epoch}: loss {float(loss.data):.4f}")  # epoch 14: loss 0.0245
```

Gradients work exactly as you'd expect:

```python
from autograd_engine import Tensor

x = Tensor([1.0, 2.0], requires_grad=True)
(x * x).sum().backward()
print(x.grad)  # [2. 4.]
```

The full runnable version lives in [`examples/train_xor.py`](examples/train_xor.py):

```bash
python -m examples.train_xor
```

## How it is tested

Every operation that has a backward is verified against a **central-difference numerical
gradient** (`(f(x+h) - f(x-h)) / 2h`, `h = 1e-5`) — including every broadcasting case and
the loss functions with respect to their inputs. The suite also pins the semantic contracts:
gradient accumulation, constants staying out of the graph, `zero_grad` resetting to `None`,
optimizer state integrity under in-place gradient accumulation.

```bash
pytest tests/ -v     # 155 tests
mypy autograd_engine examples   # strict mode, clean
```

CI runs the same checks on Python 3.12–3.14.

## Design decisions

The project was built spec-first: every architectural decision was locked in
[`CLAUDE_PROMPT.md`](CLAUDE_PROMPT.md) *before* implementation. The notable ones:

- `Tensor.__eq__`/`__hash__` keep identity semantics — required by the `visited` set in
  topological sort and by the graph's `_prev` sets.
- Backward composes automatically from graph primitives, with **one explicit exception**:
  `log_softmax` is a single fused op with a hand-written analytical backward
  (`dx = g - softmax * sum(g)`), living locally in `loss.py` next to its only consumer.
- `CrossEntropyLoss` takes raw logits and integer labels; the one-hot matrix is a constant
  that never enters the graph.
- `SGD` snapshots the parameter list at construction (PyTorch `param_groups` parity) and
  copies the gradient into the momentum buffer on the first step — in-place gradient
  accumulation (a locked-in core semantic) can never silently corrupt optimizer state.

## Limitations (v1 scope)

- `@` is strictly 2D; batched 3D matmul is out of scope (batch is the first axis of a 2D matmul).
- No `.log()` / `.exp()` public ops — `log_softmax` covers the one place they were needed.
- NumPy/CPU only, by design.
- `Sequential.parameters()` does not deduplicate shared layers — reusing one layer instance
  twice will update it twice per step.

## License

[MIT](LICENSE)
