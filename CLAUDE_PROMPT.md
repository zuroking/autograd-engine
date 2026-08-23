# CLAUDE_PROMPT.md — `autograd-engine`

## 0. Роль и протокол работы

Ты — агент, реализующий проект `autograd-engine` с нуля. Это мини-фреймворк
автодифференцирования в духе micrograd (Karpathy), но:
- работает над **тензорами NumPy**, а не скалярами;
- поддерживает **полный broadcasting** в backward pass;
- включает **слои, loss-функции и SGD-оптимизатор** — то есть по факту
  минимальный training loop, а не только engine.

**Жёсткое правило: сначала — locked decisions, потом — код.**
Все решения в разделе 1 ниже считаются зафиксированными. Если в процессе
работы возникает архитектурная развилка, не описанная в этом файле —
**останавливайся и явно спрашивай**, а не выбирай дефолт молча.
Автор (я) — практикующий разработчик, ожидает технически точных,
структурированных ответов, а не прозы "всё готово, всё работает".

**Обязательные скиллы для этого проекта:**
- `superpowers@claude-plugins-official` — для декомпозиции задачи и
  системного подхода к сложным этапам (backward graph, gradcheck).
- `code-review@claude-plugins-official` — самоаудит кода перед сдачей
  каждого модуля, особенно backward-функций.
- `engineering-skills@claude-code-skills` — общие инженерные практики:
  типизация, докстринги, структура пакета.
- `grill-me@claude-code-skills` — использовать для проверки собственных
  архитектурных решений и тестов "на прочность" перед финальной сдачей
  этапа (задавай себе провокационные вопросы: "а что если grad накопится
  дважды?", "а что если shape после broadcast не редьюснется правильно?").

`frontend-design` **не используется** — проект чисто backend/ML, без UI.

---

## 1. Locked architectural decisions

### 1.1. Ядро: класс `Tensor`
- Обёртка над `np.ndarray`, НЕ скаляр. Конструктор принимает любой
  `int / float / np.ndarray` и приводит `data` к `np.float64` — единый
  dtype проекта (допуск gradcheck из 1.7 рассчитан именно на float64).
- Поля:
  - `data: np.ndarray`
  - `grad: np.ndarray | None` (инициализируется `None`, создаётся лениво
    при первом backward; параметр, не участвовавший в пути к лоссу,
    после backward остаётся `None`, а не нулями)
  - `requires_grad: bool` (дефолт конструктора — `False`)
  - `_backward: Callable[[], None]` (по умолчанию no-op)
  - `_prev: set[Tensor]` — родители в графе; **только** родители с
    `requires_grad=True` — узлы-константы полностью выпадают из графа
  - `_op: str` — имя операции (для отладки/repr)
- Правило распространения для всех операций:
  `result.requires_grad = any(вход.requires_grad)`.
- Граф строится **динамически** (define-by-run), как в PyTorch, а не
  статически объявляется заранее.
- Backward pass — через топологическую сортировку (итеративный DFS со
  стеком, без рекурсии; `visited` set), затем вызов `_backward()` в
  обратном топологическом порядке.
- Сигнатура: `backward(grad: np.ndarray | None = None)`; по умолчанию —
  `np.ones_like(data)`. Вызов `backward()` на тензоре с
  `requires_grad=False` → `RuntimeError` (fail-loud).
- **Накопление градиента обязательно через `+=`**, никогда через
  перезапись — узел может использоваться в графе несколько раз. Первый
  backward при `grad=None` присваивает, последующие — аккумулируют.
  Повторный `backward()` без `zero_grad()` между вызовами **накапливает**
  градиент (gradient accumulation, как в PyTorch) — это осознанная
  семантика, а не баг; фиксируется явным тестом.
- 0-d тензоры валидны (`Tensor(3.0)`, `sum()` без axis → shape `()`).
- `__eq__`/`__hash__` на `Tensor` НЕ переопределяются: identity-семантика
  обязательна для `visited` set и `_prev`; поэлементное `==` как
  операция — вне scope v1.

### 1.2. Broadcasting — обязателен с самого начала
- Все бинарные операции (`+`, `-`, `*`, `/`, `@`) должны поддерживать
  NumPy broadcasting между операндами разных shape.
- После вычисления `grad` для операнда в backward-функции, если shape
  полученного градиента не совпадает с исходным shape операнда —
  **обязательна редукция**. Это единая утилита
  `reduce_grad_to_shape(grad: np.ndarray, target_shape: tuple) -> np.ndarray`,
  используется во ВСЕХ операциях, а не дублируется вручную.
  Точный алгоритм: дослать единицы слева до `ndim(grad)`, затем `sum`
  по лишним старшим осям, затем `sum(axis=i, keepdims=True)` по осям,
  где `target_shape[i] == 1`. `target_shape == ()` валиден (редукция
  в скаляр).
- Это самое частое место скрытых багов — см. 1.7 (обязательный gradcheck).

### 1.3. Набор операций Tensor (v1, обязательный минимум)
Арифметика (с broadcasting + backward):
- `__add__`, `__sub__`, `__mul__`, `__truediv__`, `__pow__`, `__neg__`
- `__pow__(self, other: float)` — экспонента строго скаляр-float, не
  тензор; Tensor-экспонента отклоняется в рантайме (`TypeError`).
  Отрицательное основание с дробной степенью даёт NaN — gradcheck
  гоняется только на положительных основаниях.
- `__matmul__` (`@`) — строго 2D matmul (`assert ndim == 2`, 1-D векторы
  отклоняются), backward через транспонирование. Batch — это первая ось
  2D, а не третье измерение; batched 3D matmul — вне scope v1.
- Отражённые операции `__radd__`, `__rsub__`, `__rmul__`, `__rtruediv__`
  — чтобы работали `2 * x`, `1 - x`, `x / 2`.
- Любой не-`Tensor` операнд (`int`, `float`, `np.ndarray`) coerced в
  константный `Tensor(requires_grad=False)` — единое правило для всех
  операций и loss-функций.

Редукции:
- `.sum(axis: None | int | tuple[int, ...] = None, keepdims=False)`
- `.mean(axis: None | int | tuple[int, ...] = None, keepdims=False)`

Активации — **методы класса `Tensor`** (не свободные функции, не `F.relu(x)`):
- `.relu()`
- `.softmax(axis=-1)` — обязательно numerically stable (вычитание max
  перед exp)
- `log_softmax(axis=-1)` — fused op с ручным аналитическим backward
  (`dx = g − softmax · Σg`) — живёт НЕ в `tensor.py`, а локально в
  `loss.py`, рядом с единственным потребителем `CrossEntropyLoss`
  (этап 5): это не активация общего назначения, и выносить его в ядро —
  значит держать непокрытый вызовами код два этапа. Явное исключение из
  принципа "backward композируется из графа", фиксируется комментарием
  в коде. Публичного API на `Tensor` для него нет; отдельных op `.log()`
  и `.exp()` в v1 нет.
- опционально: `.tanh()`, `.sigmoid()` — если время позволяет, не блокер

Стиль зафиксирован окончательно, не менять и не смешивать со свободными
функциями нигде в проекте.

### 1.4. Слои (`nn.py` или `layers.py`)
Единый интерфейс:
```python
class Module:
    def __call__(self, *args, **kwargs): return self.forward(*args, **kwargs)
    def forward(self, *args, **kwargs): raise NotImplementedError
    def parameters(self) -> list[Tensor]: raise NotImplementedError
    def zero_grad(self) -> None: _zero_grad(self.parameters())  # см. 1.6
```
- `zero_grad()` выставляет `p.grad = None` (не `np.zeros_like`).
  Единственная реализация логики — приватный хелпер
  `_zero_grad(tensors)`; `Module.zero_grad()` и `SGD.zero_grad()`
  делегируют в него (см. 1.6), дублирования нет.
- `Linear(in_features: int, out_features: int, bias: bool = True)`:
  - вес `W` — shape `(in_features, out_features)`, forward — `x @ W + b`
    (первая ось = fan_in);
  - инициализация — He/Kaiming для ReLU-сетей:
    `np.random.randn(in_features, out_features) * sqrt(2 / in_features)`;
  - bias — `np.zeros(out_features)`; при `bias=False` поля нет,
    `parameters()` возвращает `[W]`.
- `ReLU`, `Softmax` — stateless модули, `parameters()` возвращает `[]`
- `Sequential(*modules)` — контейнер, прогоняет вход через модули по
  порядку; `parameters()` обходит детей **рекурсивно** (вложенные
  `Sequential` включаются).

### 1.5. Loss-функции (`loss.py`)
- `MSELoss` и `CrossEntropyLoss` — наследники `Module`
  (`parameters()` возвращает `[]`).
- `MSELoss` — `mean((pred - target) ** 2)`
- `CrossEntropyLoss` — принимает **логиты** (не softmax-выход) и
  integer class labels (`np.ndarray` целых, shape `(N,)`); редукция —
  жёстко mean по батчу, параметра `reduction` нет. Внутри:
  `-(onehot * log_softmax).sum(-1).mean()` — численная стабильность
  даётся fused `log_softmax` (см. 1.3), one-hot — константа без
  градиента, gather/indexing не нужен. Не делать softmax отдельно,
  потом log — теряется точность.
- Не-`Tensor` аргументы (`target`, labels) coerced по единому правилу
  из 1.3 в константные тензоры.

### 1.6. Optimizer (`optim.py`)
- `SGD(parameters: list[Tensor], lr: float, momentum: float = 0.0)`
- `.step()` — обновляет `.data` параметров по `.grad`; параметры с
  `grad is None` пропускаются. Momentum — PyTorch-конвенция:
  `v = momentum * v + grad` (буфер инициализируется нулями), затем
  `p.data -= lr * v`.
- `.zero_grad()` — делегирует в общий хелпер `_zero_grad(tensors)`, как
  и `Module.zero_grad()` (см. 1.4); единственная реализация — хелпер.

### 1.7. Тестирование — обязательный gradcheck
- Для КАЖДОЙ операции с backward — численная проверка градиента
  (central difference: `(f(x+h) - f(x-h)) / (2h)`, `h ~ 1e-5`) против
  аналитического backward.
- Допуск: `np.allclose(analytical, numerical, atol=1e-4, rtol=1e-3)` —
  не более мягкий, если тест не проходит — это баг, а не "погрешность".
- Отдельные тесты на broadcasting-кейсы: `(3,1) + (1,4)`, `(3,4) * (4,)`,
  matmul (batch — первая ось 2D, см. 1.3).
- **Реальный вывод `pytest -v` в ответе агента обязателен.** Прозаическое
  summary без вывода тестов ("все тесты прошли") не принимается —
  это соответствует процессу, уже установленному на предыдущих проектах.

### 1.8. Стек и стиль
- Python 3.12+, strict `mypy`, только `numpy` как зависимость рантайма
  (никаких autograd-библиотек, само собой)
- Google-style docstrings на всех публичных методах/классах
- Никакого `eval()`
- Структура пакета:
  ```
  autograd_engine/
    __init__.py
    tensor.py        # ядро: Tensor, граф, backward
    ops.py            # опционально: если операции вынесены отдельно от Tensor
    nn.py              # Module, Linear, ReLU, Softmax, Sequential
    loss.py            # MSELoss, CrossEntropyLoss
    optim.py           # SGD
  tests/
    test_tensor_ops.py
    test_broadcasting.py
    test_gradcheck.py
    test_nn.py
    test_optim.py
  examples/
    train_xor.py       # sanity-check: XOR, seed 42; сдача — loss < 0.05 и 4/4 классов
  ```

---

## 3. Порядок работы (этапы, каждый — отдельный проверяемый шаг)

1. `Tensor` — поэлементные операции на **одинаковых** shapes (например
   `(3,4) ⊕ (3,4)`), без broadcasting; 0-d — отдельным тестом; топосорт,
   backward. Gradcheck-тесты на `+`, `*`, `**`, `sum`. Broadcasting —
   только с этапа 2.
2. Добавить broadcasting + `reduce_grad_to_shape`. Тесты на broadcasting-кейсы.
3. `matmul`, `mean`, активации (`relu`, `softmax`). Gradcheck.
4. `nn.py`: `Module`, `Linear`, `Sequential`. Тест forward+backward через
   слой.
5. `loss.py`: `MSELoss`, `CrossEntropyLoss`. Gradcheck на loss относительно
   входа. `log_softmax` реализуется здесь же, локально в `loss.py`
   (см. 1.3).
6. `optim.py`: `SGD`. Тест — сходимость на простой синтетической задаче.
7. `examples/train_xor.py` — end-to-end training loop; критерий сдачи —
   loss < 0.05 и 4/4 правильных класса (seed 42, до 1000 эпох, см. 1.8).
   Несходимость на выбранном seed — повод разбираться в init/lr/
   архитектуре, а не менять критерий или перебирать seed.

**После каждого этапа — самоаудит через `code-review` skill, затем
`grill-me` перед переходом к следующему этапу.** Не переходи к этапу N+1,
пока не показан реальный вывод `pytest -v` для этапа N.

## 4. Что агент НЕ должен делать
- Не использовать `torch`, `jax`, `autograd`, `tensorflow` даже для
  сверки (сверка — только через ручной central difference).
- Не добавлять GPU/CUDA-поддержку — вне scope.
- Не молчать о неопределённостях — если решение не покрыто разделом 1,
  сформулировать вопрос и остановиться.
- Не заявлять "тесты пройдены" без вставленного реального терминального
  вывода.
