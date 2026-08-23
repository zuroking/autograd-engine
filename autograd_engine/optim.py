"""SGD-оптимизатор с опциональным momentum в PyTorch-конвенции (1.6).

Зафиксировано CLAUDE_PROMPT.md (1.6):
- ``SGD(parameters, lr, momentum=0.0)``;
- ``.step()`` обновляет ``.data`` параметров по ``.grad``; параметры с
  ``grad is None`` пропускаются - неучастие в пути к лоссу не ошибка;
- momentum: ``v = momentum * v + grad`` (буфер инициализируется нулями),
  затем ``p.data -= lr * v``;
- ``.zero_grad()`` делегирует в общий хелпер ``_zero_grad`` из nn (1.4) -
  единственная реализация сброса, дублирования нет;
- fail-loud дополнения аудита этапа 6: список параметров фиксируется
  снапшотом при создании (мутации извне не трогают состояние), буфер
  скорости хранит копию градиента первого шага (иначе inplace-накопление
  из 1.1 молча переписывает momentum через алиасинг), ``step()``
  отклоняет градиент несовместимого shape вместо тихого broadcast.
"""

from __future__ import annotations

import numpy as np

from autograd_engine.nn import _zero_grad
from autograd_engine.tensor import Tensor


class SGD:
    """Стохастический градиентный спуск по фиксированному списку параметров.

    Args:
        parameters: параметры для обновления. Список фиксируется снапшотом
            на момент создания (паритет с param_groups PyTorch): мутации
            списка вызывающим кодом после ``SGD(...)`` не меняют набор
            оптимизируемых тензоров и не сбивают позиционные буферы.
            Обновление ``p.data`` по-прежнему видно вызывающему коду -
            копируются ссылки, не тензоры.
        lr: скорость обучения.
        momentum: коэффициент инерции буфера скорости; 0.0 отключает
            буфер (чистый градиентный спуск).
    """

    def __init__(
        self, parameters: list[Tensor], lr: float, momentum: float = 0.0
    ) -> None:
        self.parameters = list(parameters)
        self.lr = lr
        self.momentum = momentum
        # Буферы скорости выровнены по позиции в списке параметров;
        # None до первого шага этого параметра (семантика нулевого старта).
        self._velocity: list[np.ndarray | None] = [None] * len(parameters)

    def step(self) -> None:
        """Обновить ``.data`` параметров по ``.grad``.

        Параметр без градиента пропускается молча: это нормальная ситуация
        для ветки графа, не участвовавшей в backward (см. 1.1).

        Raises:
            ValueError: если shape градиента параметра не совпадает с
                shape его данных - broadcast совместимого, но неверного
                shape двигал бы элементы молча.
        """
        for i, p in enumerate(self.parameters):
            if p.grad is None:
                continue
            if p.grad.shape != p.data.shape:
                raise ValueError(
                    f"shape градиента {p.grad.shape} не совпадает "
                    f"с shape данных {p.data.shape}"
                )
            update = p.grad
            if self.momentum != 0.0:
                buf = self._velocity[i]
                if buf is None:
                    # Первый шаг: buf эквивалентен нулю -> v = grad. Копия
                    # обязательна: ссылка сделала бы буфер алиасом массива
                    # p.grad, и inplace-накопление градиента (1.1) молча
                    # переписывало бы momentum-состояние.
                    update = p.grad.copy()
                else:
                    update = self.momentum * buf + p.grad  # свежий массив
                self._velocity[i] = update
            p.data -= self.lr * update

    def zero_grad(self) -> None:
        """Сбросить градиенты всех параметров в None через общий хелпер."""
        _zero_grad(self.parameters)
