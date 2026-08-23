"""SGD-оптимизатор: шаг по .grad, momentum в PyTorch-конвенции, zero_grad (1.6)."""

import numpy as np
import pytest

from autograd_engine import Tensor
from autograd_engine.loss import MSELoss
from autograd_engine.nn import Linear
from autograd_engine.optim import SGD


# --- step ---------------------------------------------------------------------


def test_sgd_step_updates_data_by_lr_times_grad() -> None:
    p = Tensor([1.0, 2.0], requires_grad=True)
    opt = SGD([p], lr=0.1)
    p.grad = np.array([1.0, -2.0])
    opt.step()
    np.testing.assert_allclose(p.data, [0.9, 2.2])  # data -= lr * grad


def test_sgd_step_skips_parameters_without_grad() -> None:
    touched = Tensor([1.0], requires_grad=True)
    untouched = Tensor([5.0], requires_grad=True)
    opt = SGD([touched, untouched], lr=0.1)
    touched.grad = np.array([2.0])
    opt.step()
    np.testing.assert_allclose(touched.data, [0.8])
    np.testing.assert_allclose(untouched.data, [5.0])  # grad None -> пропуск


def test_sgd_zero_grad_delegates_to_shared_helper() -> None:
    p = Tensor([1.0], requires_grad=True)
    p.grad = np.array([3.0])
    SGD([p], lr=0.1).zero_grad()
    assert p.grad is None  # None, не нули - единый хелпер 1.4


# --- momentum ---------------------------------------------------------------


def test_sgd_momentum_first_step_equals_plain_sgd() -> None:
    # Буфер скорости инициализируется нулями: v = m*0 + grad = grad,
    # поэтому первый шаг совпадает с чистым SGD.
    a = Tensor([1.0], requires_grad=True)
    b = Tensor([1.0], requires_grad=True)
    a.grad = b.grad = np.array([4.0])
    SGD([a], lr=0.1).step()
    SGD([b], lr=0.1, momentum=0.9).step()
    np.testing.assert_allclose(a.data, b.data)


def test_sgd_momentum_accumulates_pytorch_convention() -> None:
    # v1 = g; v2 = m*v1 + g; data -= lr * v на каждом шаге (1.6).
    p = Tensor([0.0], requires_grad=True)
    opt = SGD([p], lr=0.1, momentum=0.9)
    p.grad = np.array([1.0])
    opt.step()
    p.grad = np.array([1.0])
    opt.step()
    # v2 = 0.9 * 1 + 1 = 1.9 -> data = -0.1 - 0.19 = -0.29
    np.testing.assert_allclose(p.data, [-0.29])


def test_sgd_momentum_buffers_independent_per_parameter() -> None:
    a = Tensor([0.0], requires_grad=True)
    b = Tensor([0.0], requires_grad=True)
    opt = SGD([a, b], lr=1.0, momentum=0.5)
    for _ in range(2):
        a.grad = np.array([1.0])
        b.grad = np.array([10.0])
        opt.step()
    # Скорости копятся раздельно (1.5 и 15) поверх первого шага (-1 и -10):
    # итоговые -2.5 и -25 - буферы не смешались.
    np.testing.assert_allclose(a.data, [-2.5])
    np.testing.assert_allclose(b.data, [-25.0])


# --- сходимость на синтетике (этап 6) ------------------------------------------


def test_sgd_converges_on_synthetic_quadratic() -> None:
    # Минимизация ||x - target|^2 / N: градиентный спуск обязан стянуться
    # к цели с точностью далеко за допуском.
    rng = np.random.default_rng(42)
    target = rng.uniform(-1.0, 1.0, size=(5,))
    x = Tensor(np.zeros(5), requires_grad=True)
    opt = SGD([x], lr=0.3)
    for _ in range(300):
        opt.zero_grad()
        MSELoss()(x, target).backward()
        opt.step()
    np.testing.assert_allclose(x.data, target, atol=1e-6)


def test_sgd_trains_tiny_linear_regression() -> None:
    rng = np.random.default_rng(42)
    X = rng.uniform(-2.0, 2.0, size=(32, 3))
    true_w = np.array([[1.5], [-2.0], [0.5]])
    y = X @ true_w
    np.random.seed(42)
    model = Linear(3, 1)
    opt = SGD(model.parameters(), lr=0.05)
    losses: list[float] = []
    for _ in range(500):
        opt.zero_grad()
        loss = MSELoss()(model(Tensor(X)), Tensor(y))
        losses.append(float(loss.data))
        loss.backward()
        opt.step()
    assert losses[0] > 1e-2  # старт не в минимуме - обучение есть куда
    assert losses[-1] < 1e-4  # сходимость по критерию этапа


# --- контракты состояния optimizer'а -----------------------------------------


def test_sgd_step_leaves_grad_values_untouched() -> None:
    p = Tensor([1.0, 1.0], requires_grad=True)
    opt = SGD([p], lr=0.5)
    g = np.array([3.0, -1.0])
    p.grad = g
    opt.step()
    assert p.grad is g  # массив не подменён
    np.testing.assert_allclose(g, [3.0, -1.0])  # и значения не тронуты


def test_sgd_momentum_buffer_untouched_by_grad_accumulation() -> None:
    # Семантика 1.1: p.grad += ... inplace между шагами - легальна;
    # буфер скорости обязан держать копию, а не ссылку на массив grad,
    # иначе накопление молча переписывает momentum-состояние.
    p = Tensor([0.0], requires_grad=True)
    opt = SGD([p], lr=1.0, momentum=0.9)
    p.grad = np.array([1.0])
    opt.step()
    np.testing.assert_allclose(p.data, [-1.0])
    p.grad += 20.0  # накопление inplace: grad стал [21]
    opt.step()
    np.testing.assert_allclose(p.data, [-22.9])  # v = 0.9 * 1 + 21


def test_sgd_snapshot_of_parameters_is_immune_to_caller_reorder() -> None:
    a = Tensor([0.0], requires_grad=True)
    b = Tensor([0.0], requires_grad=True)
    params = [a, b]
    opt = SGD(params, lr=1.0, momentum=0.5)
    a.grad = np.array([1.0])
    b.grad = np.array([10.0])
    opt.step()
    params.reverse()  # мутация списка вызывающего после создания
    a.grad = np.array([1.0])
    b.grad = np.array([10.0])
    opt.step()
    # Каждый параметр тратит СВОЮ скорость (1.5 и 15 поверх -1 и -10).
    np.testing.assert_allclose(a.data, [-2.5])
    np.testing.assert_allclose(b.data, [-25.0])


def test_sgd_ignores_parameters_appended_after_init() -> None:
    p = Tensor([1.0], requires_grad=True)
    late = Tensor([100.0], requires_grad=True)
    params = [p]
    opt = SGD(params, lr=0.1)
    params.append(late)  # список параметров зафиксирован на создании
    late.grad = np.array([1.0])
    opt.step()
    np.testing.assert_allclose(late.data, [100.0])


def test_sgd_rejects_grad_shape_mismatch() -> None:
    # Broadcast совместимого, но неверного shape двигал бы все элементы
    # одним скаляром молча - fail-loud принцип проекта требует ошибки.
    p = Tensor(np.zeros(5), requires_grad=True)
    p.grad = np.ones(1)
    with pytest.raises(ValueError):
        SGD([p], lr=0.1).step()


def test_sgd_late_grad_starts_zero_buffer_like_plain_sgd() -> None:
    cold = Tensor([0.0], requires_grad=True)
    warm = Tensor([0.0], requires_grad=True)
    opt = SGD([cold, warm], lr=0.1, momentum=0.9)
    warm.grad = np.array([2.0])
    opt.step()  # cold пропущен: его буфер остаётся нетронутым
    assert opt._velocity[0] is None
    cold.grad = np.array([2.0])
    warm.grad = None  # warm в этом шаге не участвует
    opt.step()
    np.testing.assert_allclose(warm.data, [-0.2])  # с прошлого шага
    # Первый ЭФФЕКТИВНЫЙ шаг cold: v = grad (нулевой старт), как у ванильного
    # SGD и как первый шаг warm.
    plain = Tensor([0.0], requires_grad=True)
    plain.grad = np.array([2.0])
    SGD([plain], lr=0.1).step()
    np.testing.assert_allclose(cold.data, plain.data)


def test_sgd_with_momentum_converges_on_synthetic_quadratic() -> None:
    rng = np.random.default_rng(42)
    target = rng.uniform(-1.0, 1.0, size=(5,))
    x = Tensor(np.zeros(5), requires_grad=True)
    opt = SGD([x], lr=0.1, momentum=0.9)
    for _ in range(500):
        opt.zero_grad()
        MSELoss()(x, target).backward()
        opt.step()
    np.testing.assert_allclose(x.data, target, atol=1e-8)


def test_sgd_interplays_with_gradient_accumulation_semantics() -> None:
    # 1.1: два backward без zero_grad удваивают градиент - это контракт;
    # step обязан применить суммарный градиент за один шаг ровно один раз.
    p = Tensor([0.0], requires_grad=True)
    opt = SGD([p], lr=0.1)
    MSELoss()(p, np.array([1.0])).backward()  # grad = 2 * (0 - 1) = -2
    MSELoss()(p, np.array([1.0])).backward()  # накоплено: -4
    opt.step()
    np.testing.assert_allclose(p.data, [0.4])
    opt.zero_grad()
    assert p.grad is None
