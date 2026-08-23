"""Loss-функции: MSELoss, CrossEntropyLoss и локальный fused log_softmax.

Зафиксировано CLAUDE_PROMPT.md (1.5):
- обе потери - наследники Module с пустым parameters();
- MSELoss - ``mean((pred - target) ** 2)``;
- CrossEntropyLoss принимает ЛОГИТЫ (не softmax) и целые метки классов
  shape ``(N,)``; редукция жёстко mean по батчу, параметра reduction нет;
  внутри ``-(onehot * log_softmax).sum(-1).mean()``, one-hot - константа
  без градиента, gather/indexing по тензору не нужен;
- не-Tensor аргументы (target, labels) coerced по единому правилу 1.3;
- входные контракты проверяются fail-loud (ValueError): форма логитов,
  форма и число меток, целочисленность значений, непустота батча -
  тихий NaN вместо ошибки считается дефектом границы training loop'а.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from autograd_engine.nn import Module
from autograd_engine.tensor import Tensor, TensorLike, _accumulate_grad, _as_tensor


def _log_softmax(logits: Tensor, axis: int = -1) -> Tensor:
    """Fused log_softmax с ручным аналитическим backward.

    ЯВНОЕ ИСКЛЮЧЕНИЕ из общего принципа проекта "backward композируется
    автоматически из примитивов графа": это единый op с формулой
    ``dx = g - softmax * sum(g)`` вдоль ``axis``. Живёт локально в loss.py
    рядом с единственным потребителем CrossEntropyLoss (решение автора):
    это не активация общего назначения, публичного API на Tensor для него
    нет - иначе ядро два этапа держало бы непокрытый вызовами код.

    Численная стабильность: вычитание максимума до exp/log (см. 1.3).

    Args:
        logits: тензор произвольной формы; нормировка вдоль ``axis``.
        axis: ось распределения классов, по умолчанию последняя.

    Returns:
        Tensor лог-вероятностей той же формы.
    """
    shifted = logits.data - logits.data.max(axis=axis, keepdims=True)
    log_probs_data = shifted - np.log(np.exp(shifted).sum(axis=axis, keepdims=True))
    out = Tensor(log_probs_data, requires_grad=logits.requires_grad)
    # Провенанс ставится безусловно - как во всех ops ядра; выход без
    # градиента не теряет имя операции для отладки.
    out._op = "log_softmax"
    if not logits.requires_grad:
        return out
    out._prev = {logits}

    def _backward() -> None:
        assert out.grad is not None
        # softmax восстановлен из готовых лог-вероятностей: exp(-inf..0),
        # переполнение исключено конструкцией.
        softmax_data = np.exp(log_probs_data)
        g = out.grad
        # Якорь лог-вероятностей: d lp_k / d x_j = delta_kj - s_j, отсюда
        # dx = g - softmax * sum(g) вдоль оси - именно так в локе 1.3.
        # (Формула softmax-оператора s*(g - sum(g*s)) здесь НЕ годится -
        # у log_softmax другой якобиан; оба неверных варианта были пойманы
        # gradcheck'ом.)
        _accumulate_grad(
            logits,
            g - softmax_data * g.sum(axis=axis, keepdims=True),
        )

    out._backward = _backward
    return out


def _as_class_indices(labels: Any, num_classes: int) -> np.ndarray:
    """Привести метки к int64-массиву формы ``(N,)`` с проверкой контракта.

    Args:
        labels: целые метки ``(N,)`` - ndarray/list или Tensor.
        num_classes: число классов по последней оси логитов.

    Returns:
        Массив индексов классов для построения one-hot.

    Raises:
        ValueError: если форма не одномерная, батч пуст, метки нечисловые
            или нецелые по значению, либо вне ``[0, num_classes)``.
    """
    raw = labels.data if isinstance(labels, Tensor) else labels
    arr = np.asarray(raw)
    if arr.ndim != 1:
        raise ValueError(
            f"метки классов должны быть формы (N,), получено {arr.shape}"
        )
    if arr.size == 0:
        raise ValueError("пустой батч меток")
    if arr.dtype.kind not in "biuf":
        raise ValueError(
            f"метки должны быть числом, получен dtype {arr.dtype}"
        )
    # Контракт - целые ЗНАЧЕНИЯ, а не dtype: float64-метки с целыми
    # значениями валидны (иначе сломался бы coerce Tensor-меток в float64).
    # Конечность проверяется ДО каста: иначе NaN/inf в int64 дают
    # RuntimeWarning из NumPy вместо одного чистого ValueError.
    if arr.dtype.kind == "f":
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(
                f"метки должны быть конечными целыми, получено {raw!r}"
            )
        idx = arr.astype(np.int64)
        if not bool(np.all(arr == idx)):
            raise ValueError(
                f"метки классов должны быть целыми, получено {raw!r}"
            )
    else:
        idx = arr.astype(np.int64)
    if int(idx.min()) < 0 or int(idx.max()) >= num_classes:
        raise ValueError(f"метки вне диапазона [0, {num_classes})")
    return idx


class MSELoss(Module):
    """Среднеквадратичная потеря: ``mean((pred - target) ** 2)``."""

    def forward(self, pred: Tensor, target: Tensor | TensorLike) -> Tensor:
        """Посчитать MSE между предсказанием и целью.

        Args:
            pred: предсказание модели.
            target: цель; не-Tensor coerced в константный тензор (1.3);
                Tensor с ``requires_grad=True`` остаётся узлом графа.

        Returns:
            Скалярный Tensor со средним по всем элементам.

        Raises:
            ValueError: если вход пуст - mean по нулю элементов дал бы
                тихий NaN вместо ошибки.
        """
        t = _as_tensor(target)
        if pred.data.size == 0 or t.data.size == 0:
            raise ValueError("пустой вход MSELoss")
        diff = pred - t
        return (diff**2.0).mean()

    def parameters(self) -> list[Tensor]:
        """У лосса нет обучаемых параметров."""
        return []


class CrossEntropyLoss(Module):
    """Кросс-энтропия по логитам и целым меткам, mean по батчу."""

    def forward(self, logits: Tensor, labels: Any) -> Tensor:
        """Посчитать кросс-энтропию: mean по батчу пер-sample NLL.

        Args:
            logits: сырые логиты ``(N, C)`` - НЕ softmax-выход.
            labels: целые метки ``(N,)`` (ndarray/list/Tensor), по числу
                совпадающие с размером батча.

        Returns:
            Скалярный Tensor со средней потерей по батчу.

        Raises:
            ValueError: если логиты не 2-D, метки пустые, нецелые,
                вне диапазона классов или их число не совпадает с батчем.
        """
        if logits.data.ndim != 2:
            raise ValueError(
                "логиты должны быть формы (N, C), "
                f"получен ndim={logits.data.ndim}"
            )
        idx = _as_class_indices(labels, logits.data.shape[-1])
        if idx.shape[0] != logits.data.shape[0]:
            raise ValueError(
                f"число меток ({idx.shape[0]}) не совпадает "
                f"с размером батча ({logits.data.shape[0]})"
            )
        onehot = np.zeros(logits.data.shape, dtype=np.float64)
        onehot[np.arange(idx.shape[0]), idx] = 1.0
        # Константа без градиента: полностью выпадает из графа (1.3).
        log_probs = _log_softmax(logits)
        per_sample = -(Tensor(onehot) * log_probs).sum(axis=-1)
        return per_sample.mean()

    def parameters(self) -> list[Tensor]:
        """У лосса нет обучаемых параметров."""
        return []
