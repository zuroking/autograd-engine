"""Sanity-check проекта: end-to-end обучение MLP на XOR (этап 7, см. 1.8).

Критерии сдачи зафиксированы CLAUDE_PROMPT.md: seed 42, до 1000 эпох,
сдача - loss < 0.05 и 4/4 правильных классов. Несходимость на выбранном
seed - повод разбираться в init/lr/архитектуре, а не менять критерий
или перебирать seed.

Запуск: ``python examples/train_xor.py``; код возврата 0 при сдаче,
1 при провале за отведённые эпохи.
"""

from __future__ import annotations

import numpy as np

from autograd_engine import Tensor
from autograd_engine.loss import CrossEntropyLoss
from autograd_engine.nn import Linear, ReLU, Sequential
from autograd_engine.optim import SGD

SEED = 42
MAX_EPOCHS = 1000
LOSS_THRESHOLD = 0.05


def main() -> int:
    """Обучить сеть на всех четырёх XOR-примерах и вернуть код сдачи."""
    # Глобальный RNG - He-инициализация Linear тянется из него (см. 1.4),
    # поэтому прогон воспроизводим.
    np.random.seed(SEED)

    X = Tensor(np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]))
    labels = np.array([0, 1, 1, 0])

    model = Sequential(Linear(2, 8), ReLU(), Linear(8, 2))
    loss_fn = CrossEntropyLoss()
    opt = SGD(model.parameters(), lr=0.5, momentum=0.9)

    converged_at: int | None = None
    for epoch in range(1, MAX_EPOCHS + 1):
        opt.zero_grad()
        logits = model(X)
        loss = loss_fn(logits, labels)
        loss.backward()
        opt.step()

        loss_value = float(loss.data)
        correct = int((logits.data.argmax(axis=-1) == labels).sum())
        if epoch == 1 or epoch % 100 == 0:
            print(f"эпоха {epoch:4d}: loss = {loss_value:.6f}, классов {correct}/4")
        if loss_value < LOSS_THRESHOLD and correct == 4:
            converged_at = epoch
            break

    # Итоговый прогон на текущих весах - честная контрольная точка.
    final_logits = model(X)
    final_loss = float(loss_fn(final_logits, labels).data)
    preds = final_logits.data.argmax(axis=-1)
    print("\nитоговая проверка:")
    for x_row, label, pred in zip(X.data, labels, preds):
        mark = "+" if pred == label else "-"
        print(f"  вход {x_row} -> класс {pred} (ожидался {label}) {mark}")

    if converged_at is not None and final_loss < LOSS_THRESHOLD and bool(
        np.all(preds == labels)
    ):
        print(
            f"\nСДАНО: сходимость с эпохи {converged_at}, "
            f"итоговый loss {final_loss:.6f}, 4/4 классов."
        )
        return 0
    print(
        f"\nПРОВАЛ: за {MAX_EPOCHS} эпох loss {final_loss:.6f}, "
        f"{int((preds == labels).sum())}/4 классов."
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
