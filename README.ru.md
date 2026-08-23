[English](README.md) | Русский

# autograd-engine

Минималистичный фреймворк обратного режима автоматического дифференцирования поверх NumPy —
в духе [micrograd](https://github.com/karpathy/micrograd), но работающий с **тензорами**,
а не скалярами: полный broadcasting в backward pass, слои `nn`, loss-функции и SGD-оптимизатор —
то есть минимальный training loop целиком, а не только engine.

![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Types](https://img.shields.io/badge/mypy-strict-blue)

## Возможности

- **Динамический граф (define-by-run)**, как в PyTorch: граф строится по ходу исполнения,
  backward идёт через итеративную топологическую сортировку (явный стек, без рекурсии).
- **Полный broadcasting с корректной редукцией градиентов** — единая утилита
  `reduce_grad_to_shape` сворачивает broadcast-градиенты для всех бинарных операций;
  классическое место тихих багов, покрытое отдельными gradcheck'ами.
- **float64 везде** — единый dtype проекта, подобранный так, чтобы допуски gradcheck'а
  (`atol=1e-4, rtol=1e-3`) были осмысленными.
- **Fail-loud философия** — невалидный вход вызывает `ValueError` вместо тихого NaN:
  контракты форм и меток у лоссов, контракты shape градиентов в оптимизаторе.
- **Честная семантика градиентов**: лист, не участвовавший в backward, остаётся с
  `grad is None`; повторный `backward()` накапливает (зафиксированная PyTorch-семантика,
  закреплённая тестами); константы полностью выпадают из графа.

## Операции

| Категория | API |
|---|---|
| Арифметика | `+ - * / **` (унарный `-`), отражённые формы, скаляры/ndarray coerced в константные тензоры |
| Matmul | `@` — строго 2D, batch — первая ось |
| Редукции | `sum(axis=None \| int \| tuple, keepdims=False)`, `mean(...)` |
| Активации | `Tensor.relu()`, `Tensor.softmax(axis=-1)` (numerically stable) |
| Лоссы | `MSELoss`, `CrossEntropyLoss` (логиты + целые метки, mean-редукция, fused `log_softmax`) |
| Слои | `Linear` (He-init, `x @ W + b`), `ReLU`, `Softmax`, `Sequential` (рекурсивный `parameters()`) |
| Оптимизатор | `SGD(parameters, lr, momentum=0.0)` — PyTorch-конвенция `v = m*v + g` |

## Быстрый старт

```bash
git clone <your-repo-url>
cd autograd
pip install -e ".[dev]"
```

Минимальный training loop — MLP на XOR, сходится примерно за 15 эпох:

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

print(f"epoch {epoch}: loss {float(loss.data):.4f}")  # эпоха 14: loss 0.0245
```

Градиенты работают ровно как ожидается:

```python
from autograd_engine import Tensor

x = Tensor([1.0, 2.0], requires_grad=True)
(x * x).sum().backward()
print(x.grad)  # [2. 4.]
```

Полная запускаемая версия — в [`examples/train_xor.py`](examples/train_xor.py):

```bash
python -m examples.train_xor
```

## Как это тестируется

Каждая операция с backward проверяется численным градиентом по **central difference**
(`(f(x+h) - f(x-h)) / 2h`, `h = 1e-5`) — включая все broadcasting-кейсы и лоссы относительно
их входов. Сюита также закрепляет семантические контракты: накопление градиента, выпадение
констант из графа, сброс `zero_grad` в `None`, целостность состояния оптимизатора при
inplace-накоплении градиентов.

```bash
pytest tests/ -v     # 155 тестов
mypy autograd_engine examples   # strict mode, чисто
```

CI гоняет те же проверки на Python 3.12–3.14.

## Архитектурные решения

Проект строился spec-first: каждое архитектурное решение было зафиксировано в
[`CLAUDE_PROMPT.md`](CLAUDE_PROMPT.md) *до* реализации. Наиболее заметные:

- `Tensor.__eq__`/`__hash__` сохраняют identity-семантику — это требуется для множества
  `visited` в топологической сортировке и для `_prev`-множеств графа.
- Backward композируется автоматически из примитивов графа, с **одним явным исключением**:
  `log_softmax` — единая fused-операция с ручным аналитическим backward
  (`dx = g - softmax * sum(g)`), живёт локально в `loss.py` рядом со своим единственным
  потребителем.
- `CrossEntropyLoss` принимает сырые логиты и целые метки; one-hot матрица — константа,
  которая никогда не входит в граф.
- `SGD` фиксирует список параметров снапшотом на момент создания (паритет с param_groups
  PyTorch) и копирует градиент в momentum-буфер на первом шаге — inplace-накопление
  градиента (зафиксированная семантика ядра) физически не может молча испортить состояние
  оптимизатора.

## Ограничения (scope v1)

- `@` строго 2D; batched 3D matmul вне scope (batch — первая ось 2D matmul).
- Нет публичных операций `.log()` / `.exp()` — `log_softmax` покрывает единственное место,
  где они были нужны.
- Только NumPy/CPU — намеренно.
- `Sequential.parameters()` не дедуплицирует переиспользованные слои — один экземпляр слоя,
  включённый дважды, обновится за шаг дважды.

## Лицензия

[MIT](LICENSE)
