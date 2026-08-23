"""Слои и контейнеры: Module, Linear (He-init), ReLU/Softmax, Sequential.

Зафиксировано CLAUDE_PROMPT.md (1.4):
- единый интерфейс ``Module``: ``__call__`` делегирует ``forward``,
  базовые ``forward``/``parameters`` абстрактные (NotImplementedError);
- ``zero_grad()`` выставляет ``p.grad = None``; единственная реализация
  логики - приватный хелпер ``_zero_grad``, куда позже делегирует и SGD
  (1.6), дублирования нет;
- Linear держит веса формы ``(in_features, out_features)`` (первая ось
  входа = fan_in), forward - ``x @ W + b``, инициализация He/Kaiming;
- Sequential прогоняет вход через модули по порядку, ``parameters()``
  обходит детей рекурсивно - вложенные контейнеры включаются.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from autograd_engine.tensor import Tensor


def _zero_grad(tensors: Iterable[Tensor]) -> None:
    """Выставить ``grad = None`` всем тензорам - единственная реализация.

    Сброс именно в ``None`` (не ``np.zeros_like``): параметр, не участвовавший
    в пути к следующему лоссу, должен остаться без градиента (см. 1.1).
    """
    for tensor in tensors:
        tensor.grad = None


class Module:
    """Базовый класс слоя: вызов как функции + доступ к параметрам."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Прогнать forward через синтаксис ``module(x)``."""
        return self.forward(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Переопределяется в наследниках.

        Raises:
            NotImplementedError: всегда, в базовом классе.
        """
        raise NotImplementedError

    def parameters(self) -> list[Tensor]:
        """Обучаемые тензоры модуля; переопределяется в наследниках.

        Raises:
            NotImplementedError: всегда, в базовом классе.
        """
        raise NotImplementedError

    def zero_grad(self) -> None:
        """Обнулить градиенты всех параметров через общий хелпер."""
        _zero_grad(self.parameters())


class Linear(Module):
    """Полносвязный слой ``x @ W + b`` с He/Kaiming инициализацией.

    Attributes:
        W: вес формы ``(in_features, out_features)``,
            ``randn * sqrt(2 / in_features)`` под ReLU-сети.
        b: сдвиг из нулей ``(out_features,)``; поле отсутствует при
            ``bias=False`` (по локу 1.4).
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        """Создать слой с обучаемыми ``W`` (и опционально ``b``).

        Args:
            in_features: размерность входа (fan_in, первая ось).
            out_features: размерность выхода.
            bias: добавлять ли обучаемый сдвиг.
        """
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.W = Tensor(
            np.random.randn(in_features, out_features)
            * np.sqrt(2.0 / in_features),
            requires_grad=True,
        )
        if bias:
            self.b = Tensor(np.zeros(out_features), requires_grad=True)

    def forward(self, x: Tensor) -> Tensor:
        """Прогнать вход: ``x @ W``, плюс ``b`` если он есть."""
        out = x @ self.W
        if self.bias:
            out = out + self.b
        return out

    def parameters(self) -> list[Tensor]:
        """``[W, b]`` либо только ``[W]`` при ``bias=False``."""
        return [self.W] + ([self.b] if self.bias else [])


class ReLU(Module):
    """Stateless ReLU-обёртка над методом тензора (см. 1.3)."""

    def forward(self, x: Tensor) -> Tensor:
        """Применить ReLU поэлементно."""
        return x.relu()

    def parameters(self) -> list[Tensor]:
        """У ReLU нет обучаемых параметров."""
        return []


class Softmax(Module):
    """Stateless Softmax-обёртка (ось по умолчанию - последняя)."""

    def __init__(self, axis: int = -1) -> None:
        """Запомнить ось нормировки.

        Args:
            axis: ось softmax, передаётся в ``Tensor.softmax``.
        """
        self.axis = axis

    def forward(self, x: Tensor) -> Tensor:
        """Применить численно стабильный softmax вдоль запомненной оси."""
        return x.softmax(axis=self.axis)

    def parameters(self) -> list[Tensor]:
        """У Softmax нет обучаемых параметров."""
        return []


class Sequential(Module):
    """Контейнер: прогоняет вход через дочерние модули по порядку.

    ``parameters()`` обходит детей рекурсивно - вложенные ``Sequential``
    включаются (см. 1.4).
    """

    def __init__(self, *modules: Module) -> None:
        """Зафиксировать порядок дочерних модулей.

        Args:
            modules: модули в порядке применения к входу.
        """
        self._modules: tuple[Module, ...] = modules

    def forward(self, x: Tensor) -> Tensor:
        """Последовательно применить все дочерние модули."""
        out: Any = x
        for module in self._modules:
            out = module(out)
        result: Tensor = out
        return result

    def parameters(self) -> list[Tensor]:
        """Рекурсивный обход параметров всех детей в порядке конструкции."""
        params: list[Tensor] = []
        for module in self._modules:
            params.extend(module.parameters())
        return params
