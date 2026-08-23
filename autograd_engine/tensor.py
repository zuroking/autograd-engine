"""Ядро движка: класс Tensor, динамический граф вычислений и backward pass.

Зафиксировано CLAUDE_PROMPT.md (1.1-1.3):
- граф строится динамически (define-by-run);
- ``_prev`` содержит только родителей с ``requires_grad=True``;
- накопление градиента через ``+=``, первый backward присваивает;
- повторный backward без zero_grad линейно накапливает grad ЛИСТЬЕВ
  (gradient accumulation, как в PyTorch): промежуточные узлы начинают
  каждый проход с чистым grad и его между проходами не хранят;
- топологическая сортировка - итеративный DFS со стеком;
- ``__eq__``/``__hash__`` не переопределяются (identity-семантика графа).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

TensorLike = float | int | np.ndarray | list[Any]
"""Данные, которые конструктор Tensor и операции принимают напрямую."""


def _noop() -> None:
    """No-op backward для листовых узлов графа."""
    return None


class Tensor:
    """Тензор NumPy с reverse-mode автоматическим дифференцированием.

    Attributes:
        data: значения тензора, всегда приведены к ``np.float64``.
        grad: градиент по этому тензору; ``None`` до первого backward
            и у листьев вне пути к лоссу.
        requires_grad: участвует ли тензор в графе и копит ли градиент.
        _backward: замыкание, прокидывающее градиент родителям.
        _prev: родители в графе - только с ``requires_grad=True``.
        _op: имя породившей операции, для отладки и repr.

    Отключение ufunc-протокола NumPy: без ``__array_ufunc__ = None``
    выражение ``ndarray + Tensor`` не доходит до ``__radd__`` -
    ndarray перехватывает операцию и строит object-массив из Tensor'ов.
    """

    # Заставляет ndarray отдавать двоичные операции нашим
    # reflected-методам (документированный протокол NumPy).
    __array_ufunc__ = None

    def __init__(self, data: TensorLike, requires_grad: bool = False) -> None:
        """Привести ``data`` к float64-массиву и создать лист графа.

        Args:
            data: скаляр или массив значений тензора.
            requires_grad: строить граф через этот тензор и копить градиент.
        """
        self.data: np.ndarray = np.asarray(data, dtype=np.float64)
        self.grad: np.ndarray | None = None
        self.requires_grad: bool = requires_grad
        self._backward: Callable[[], None] = _noop
        self._prev: set[Tensor] = set()
        self._op: str = ""

    # --- механика графа -------------------------------------------------

    def _topological_order(self) -> list[Tensor]:
        """Итеративный post-order DFS от ``self`` по ``_prev``.

        Итерация со стеком вместо рекурсии: глубина графа заранее не
        ограничена (граф перестраивается каждый шаг обучения).

        Returns:
            Узлы снизу вверх по графу: каждый узел появляется только после
            всех своих родителей из ``_prev``, корень - последним;
            ``reversed(order)`` даёт порядок backward от лосса к листьям.
        """
        order: list[Tensor] = []
        visited: set[Tensor] = {self}
        stack: list[tuple[Tensor, Iterator[Tensor]]] = [(self, iter(self._prev))]
        while stack:
            node, parents = stack[-1]
            for parent in parents:
                if parent not in visited:
                    visited.add(parent)
                    stack.append((parent, iter(parent._prev)))
                    break
            else:
                order.append(node)
                stack.pop()
        return order

    def backward(self, grad: np.ndarray | None = None) -> None:
        """Прогнать градиент по графу в обратном топологическом порядке.

        Повторный вызов без обнуления накапливает градиент ЛИСТЬЕВ
        (gradient accumulation, как в PyTorch); промежуточные узлы
        получают чистый grad текущего прохода - осознанная семантика.

        Args:
            grad: upstream-градиент; по умолчанию ``ones_like(data)``.

        Raises:
            RuntimeError: если ``requires_grad`` равен ``False``.
            ValueError: если shape ``grad`` не совпадает с shape данных.
        """
        if not self.requires_grad:
            raise RuntimeError("backward() вызван на тензоре с requires_grad=False")
        seed = (
            np.ones_like(self.data)
            if grad is None
            else np.asarray(grad, dtype=np.float64)
        )
        if seed.shape != self.data.shape:
            raise ValueError(
                f"shape seed'а {seed.shape} не совпадает "
                f"с shape тензора {self.data.shape}"
            )
        order = self._topological_order()
        # Промежуточные узлы начинают каждый проход с чистым grad: иначе
        # остатки прошлого прохода сложились бы с новым seed'ом, и
        # повторный backward рос бы квадратично, а не линейно. Листья не
        # трогаем - именно их накопление между вызовами является
        # gradient accumulation (см. 1.1).
        for node in order:
            if node._prev:
                node.grad = None
        _accumulate_grad(self, seed)
        for node in reversed(order):
            node._backward()

    # --- арифметика ------------------------------------------------------

    def __add__(self, other: Tensor | TensorLike) -> Tensor:
        """Поэлементное сложение с NumPy broadcasting (см. 1.2)."""
        rhs = _as_tensor(other)
        out = Tensor(
            self.data + rhs.data,
            requires_grad=self.requires_grad or rhs.requires_grad,
        )
        out._prev = {t for t in (self, rhs) if t.requires_grad}
        out._op = "+"

        def _backward() -> None:
            assert out.grad is not None
            if self.requires_grad:
                _accumulate_grad(
                    self, reduce_grad_to_shape(out.grad, self.data.shape)
                )
            if rhs.requires_grad:
                _accumulate_grad(
                    rhs, reduce_grad_to_shape(out.grad, rhs.data.shape)
                )

        out._backward = _backward
        return out

    def __radd__(self, other: TensorLike) -> Tensor:
        """Отражённое сложение ``2 + x`` (операция коммутативна)."""
        return self + other

    def __sub__(self, other: Tensor | TensorLike) -> Tensor:
        """Поэлементная разность с NumPy broadcasting (см. 1.2)."""
        rhs = _as_tensor(other)
        out = Tensor(
            self.data - rhs.data,
            requires_grad=self.requires_grad or rhs.requires_grad,
        )
        out._prev = {t for t in (self, rhs) if t.requires_grad}
        out._op = "-"

        def _backward() -> None:
            assert out.grad is not None
            if self.requires_grad:
                _accumulate_grad(
                    self, reduce_grad_to_shape(out.grad, self.data.shape)
                )
            if rhs.requires_grad:
                _accumulate_grad(
                    rhs, reduce_grad_to_shape(-out.grad, rhs.data.shape)
                )

        out._backward = _backward
        return out

    def __rsub__(self, other: TensorLike) -> Tensor:
        """Отражённая разность ``2 - x`` (некоммутативна: константа слева)."""
        return _as_tensor(other) - self

    def __mul__(self, other: Tensor | TensorLike) -> Tensor:
        """Поэлементное умножение с NumPy broadcasting (см. 1.2)."""
        rhs = _as_tensor(other)
        out = Tensor(
            self.data * rhs.data,
            requires_grad=self.requires_grad or rhs.requires_grad,
        )
        out._prev = {t for t in (self, rhs) if t.requires_grad}
        out._op = "*"

        def _backward() -> None:
            assert out.grad is not None
            if self.requires_grad:
                _accumulate_grad(
                    self,
                    reduce_grad_to_shape(out.grad * rhs.data, self.data.shape),
                )
            if rhs.requires_grad:
                _accumulate_grad(
                    rhs,
                    reduce_grad_to_shape(out.grad * self.data, rhs.data.shape),
                )

        out._backward = _backward
        return out

    def __rmul__(self, other: TensorLike) -> Tensor:
        """Отражённое умножение ``2 * x`` (операция коммутативна)."""
        return self * other

    def __truediv__(self, other: Tensor | TensorLike) -> Tensor:
        """Поэлементное деление с NumPy broadcasting (см. 1.2)."""
        rhs = _as_tensor(other)
        out = Tensor(
            self.data / rhs.data,
            requires_grad=self.requires_grad or rhs.requires_grad,
        )
        out._prev = {t for t in (self, rhs) if t.requires_grad}
        out._op = "/"

        def _backward() -> None:
            assert out.grad is not None
            if self.requires_grad:
                _accumulate_grad(
                    self,
                    reduce_grad_to_shape(out.grad / rhs.data, self.data.shape),
                )
            if rhs.requires_grad:
                _accumulate_grad(
                    rhs,
                    reduce_grad_to_shape(
                        -out.grad * self.data / rhs.data**2, rhs.data.shape
                    ),
                )

        out._backward = _backward
        return out

    def __rtruediv__(self, other: TensorLike) -> Tensor:
        """Отражённое деление ``2 / x`` (некоммутативно: константа слева)."""
        return _as_tensor(other) / self

    def __neg__(self) -> Tensor:
        """Поэлементное унарное отрицание."""
        out = Tensor(-self.data, requires_grad=self.requires_grad)
        out._prev = {self} if self.requires_grad else set()
        out._op = "neg"

        def _backward() -> None:
            assert out.grad is not None
            _accumulate_grad(self, -out.grad)

        out._backward = _backward
        return out

    def __matmul__(self, other: Tensor | TensorLike) -> Tensor:
        """Матричное умножение строго 2D-операндов (см. 1.3).

        Batch - первая ось 2D, не третье измерение; batched 3D matmul
        вне scope v1.

        Raises:
            AssertionError: если хотя бы один операнд не 2D.
        """
        rhs = _as_tensor(other)
        assert self.data.ndim == 2 and rhs.data.ndim == 2, (
            "__matmul__ определён только для пары 2D-тензоров "
            f"(batch - первая ось 2D), получены "
            f"{self.data.shape} и {rhs.data.shape}"
        )
        out = Tensor(
            self.data @ rhs.data,
            requires_grad=self.requires_grad or rhs.requires_grad,
        )
        out._prev = {t for t in (self, rhs) if t.requires_grad}
        out._op = "@"

        def _backward() -> None:
            assert out.grad is not None
            if self.requires_grad:
                _accumulate_grad(
                    self,
                    reduce_grad_to_shape(out.grad @ rhs.data.T, self.data.shape),
                )
            if rhs.requires_grad:
                _accumulate_grad(
                    rhs,
                    reduce_grad_to_shape(self.data.T @ out.grad, rhs.data.shape),
                )

        out._backward = _backward
        return out

    def __pow__(self, other: float) -> Tensor:
        """Поэлементное возведение в скалярную степень.

        Args:
            other: экспонента - строго числовой скаляр, не Tensor и не
                строка/bool/массив: молчаливое приведение через
                ``float()`` маскирует опечатки (lock 1.3).

        Raises:
            TypeError: если экспонента не является скалярным числом.
        """
        if isinstance(other, Tensor):
            raise TypeError("экспонента __pow__ должна быть скаляром, не Tensor")
        # bool - подкласс int, отсекается явно до допуска числовых типов.
        numeric = isinstance(other, (int, float, np.integer, np.floating))
        if isinstance(other, bool) or not numeric:
            raise TypeError(
                "экспонента __pow__ должна быть скалярным числом, "
                f"получено {type(other).__name__}"
            )
        exponent = float(other)
        out = Tensor(self.data**exponent, requires_grad=self.requires_grad)
        out._prev = {self} if self.requires_grad else set()
        out._op = "**"

        def _backward() -> None:
            assert out.grad is not None
            _accumulate_grad(
                self, out.grad * exponent * self.data ** (exponent - 1.0)
            )

        out._backward = _backward
        return out

    # --- редукции ---------------------------------------------------------

    def sum(
        self,
        axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False,
    ) -> Tensor:
        """Сумма элементов по осям (или по всем, если ``axis=None``).

        Args:
            axis: ось или оси редукции; ``None`` - редуцировать всё.
            keepdims: сохранять редуцированные оси размера 1.

        Returns:
            Новый Tensor с результатом редукции.
        """
        if axis is None:
            # Стабы numpy не дают единой перегрузки для axis=None вместе
            # с произвольным bool keepdims - ветвим вручную.
            reduced: Any = self.data.sum()
            if keepdims:
                reduced = reduced.reshape((1,) * self.data.ndim)
        else:
            # Литеральные True/False нужны стабам numpy для выбора перегрузки.
            reduced = (
                self.data.sum(axis=axis, keepdims=True)
                if keepdims
                else self.data.sum(axis=axis)
            )
        out = Tensor(reduced, requires_grad=self.requires_grad)
        out._prev = {self} if self.requires_grad else set()
        out._op = "sum"

        def _backward() -> None:
            assert out.grad is not None
            restored = _restore_reduced_dims(
                out.grad, axis, keepdims, self.data.shape
            )
            # Read-only view вместо полного временного массива единиц;
            # безопасно: _accumulate_grad копирует при первом присваивании.
            _accumulate_grad(self, np.broadcast_to(restored, self.data.shape))

        out._backward = _backward
        return out

    def mean(
        self,
        axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False,
    ) -> Tensor:
        """Среднее арифметическое по осям (или по всем, если ``axis=None``).

        Args:
            axis: ось или оси редукции; ``None`` - редуцировать всё.
            keepdims: сохранять редуцированные оси размера 1.

        Returns:
            Новый Tensor с результатом редукции.
        """
        if axis is None:
            # Стабы numpy не дают единой перегрузки для axis=None вместе
            # с произвольным bool keepdims - ветвим вручную (как в sum).
            reduced: Any = self.data.mean()
            if keepdims:
                reduced = reduced.reshape((1,) * self.data.ndim)
        else:
            reduced = (
                self.data.mean(axis=axis, keepdims=True)
                if keepdims
                else self.data.mean(axis=axis)
            )
        out = Tensor(reduced, requires_grad=self.requires_grad)
        out._prev = {self} if self.requires_grad else set()
        out._op = "mean"

        def _backward() -> None:
            assert out.grad is not None
            restored = _restore_reduced_dims(
                out.grad, axis, keepdims, self.data.shape
            )
            count = self.data.size // out.data.size
            _accumulate_grad(
                self, np.broadcast_to(restored / count, self.data.shape)
            )

        out._backward = _backward
        return out

    # --- активации -----------------------------------------------------------

    def relu(self) -> Tensor:
        """ReLU: ``max(x, 0)``; субградиент в нуле выбран равным нулю.

        Returns:
            Новый Tensor той же формы.
        """
        out = Tensor(np.maximum(self.data, 0.0), requires_grad=self.requires_grad)
        out._prev = {self} if self.requires_grad else set()
        out._op = "relu"

        def _backward() -> None:
            assert out.grad is not None
            _accumulate_grad(self, out.grad * (self.data > 0))

        out._backward = _backward
        return out

    def softmax(self, axis: int = -1) -> Tensor:
        """Численно стабильный softmax по одной оси (см. 1.3).

        Вычитание максимума вдоль ``axis`` перед экспонентой исключает
        переполнение. Backward - ручной аналитический
        ``dx = s * (g - sum(g * s))``: через композицию примитивов графа
        он невыразим без отдельных op ``log``/``exp``, которых в v1 нет.

        Args:
            axis: ось нормировки, по умолчанию последняя.
        """
        shifted = self.data - self.data.max(axis=axis, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(axis=axis, keepdims=True)
        out = Tensor(probs, requires_grad=self.requires_grad)
        out._prev = {self} if self.requires_grad else set()
        out._op = "softmax"

        def _backward() -> None:
            assert out.grad is not None
            s = out.data
            _accumulate_grad(
                self,
                s * (out.grad - (out.grad * s).sum(axis=axis, keepdims=True)),
            )

        out._backward = _backward
        return out

    # --- служебное ----------------------------------------------------------

    def __repr__(self) -> str:
        """Отладочное представление: data, requires_grad, породившая op."""
        return (
            f"Tensor(data={self.data!r}, requires_grad={self.requires_grad!r}, "
            f"op={self._op!r})"
        )


def _as_tensor(value: Tensor | TensorLike) -> Tensor:
    """Coerce не-Tensor операнда в константный Tensor (см. 1.3)."""
    return value if isinstance(value, Tensor) else Tensor(value)


def _restore_reduced_dims(
    grad: np.ndarray,
    axis: int | tuple[int, ...] | None,
    keepdims: bool,
    data_shape: tuple[int, ...],
) -> np.ndarray:
    """Дослать редуцированные оси единицами для broadcast в shape данных.

    Общий хвост backward'а sum/mean: при ``keepdims=False`` upstream-градиент
    приходит без редуцированных осей - возвращаем их размером 1, чтобы
    ``np.broadcast_to`` дотянул массив до исходного тензора.
    """
    if axis is None or keepdims:
        return grad
    axes = axis if isinstance(axis, tuple) else (axis,)
    shape = list(data_shape)
    for a in axes:
        shape[a % len(shape)] = 1
    return grad.reshape(shape)


def reduce_grad_to_shape(
    grad: np.ndarray, target_shape: tuple[int, ...]
) -> np.ndarray:
    """Редуцировать broadcast-градиент к shape исходного операнда (см. 1.2).

    Единая утилита для всех бинарных операций: NumPy растягивает операнд
    на forward, поэтому upstream-градиент приходит в broadcast-shape
    результата - его нужно свернуть обратно до аккумуляции.

    Алгоритм: суммирование по старшим осям, добавленным досылкой единиц
    слева, затем ``sum(axis=i, keepdims=True)`` по осям, где у операнда
    стоит 1; финальный ``reshape`` возвращает точный ``target_shape``
    (включая вырожденный ``()`` - редукция в скаляр).

    Args:
        grad: градиент в broadcast-shape результата операции.
        target_shape: shape операнда, к которому приводим градиент.

    Returns:
        Массив формы ``target_shape``. Если формы уже совпадают, ``grad``
        возвращается без копии - безопасность обеспечивает копирование на
        первом присваивании в ``_accumulate_grad``.
    """
    if grad.shape == target_shape:
        return grad
    extra_dims = grad.ndim - len(target_shape)
    if extra_dims > 0:
        grad = grad.sum(axis=tuple(range(extra_dims)))
    singleton_axes = tuple(i for i, dim in enumerate(target_shape) if dim == 1)
    if singleton_axes:
        grad = grad.sum(axis=singleton_axes, keepdims=True)
    return grad.reshape(target_shape)


def _accumulate_grad(target: Tensor, grad: np.ndarray) -> None:
    """Накопить ``grad`` в ``target.grad`` - семантика ``+=`` из 1.1.

    Первое присваивание делает КОПИЮ массива: один массив градиента может
    уйти двум разным родителям, и in-place ``+=`` без копии корруптил бы
    чужой grad до момента его использования (регрессионный тест
    ``test_shared_upstream_grad_not_corrupted_by_accumulation``).
    Последующие накопления - честный in-place ``+=``.
    """
    if target.grad is None:
        target.grad = grad.copy()
    else:
        target.grad += grad
