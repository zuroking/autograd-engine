"""Central-difference gradcheck for every op with a backward (stage 1)."""

from collections.abc import Callable

import numpy as np

from autograd_engine import Tensor

H = 1e-5
ATOL = 1e-4
RTOL = 1e-3


def _grad(t: Tensor) -> np.ndarray:
    """Градиент тензора с проверкой, что backward его заполнил."""
    assert t.grad is not None
    return t.grad


def _numerical_grad(f: Callable[[np.ndarray], float], x: np.ndarray) -> np.ndarray:
    """Central difference: (f(x+h) - f(x-h)) / 2h по каждому элементу."""
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        original = x[idx]
        x[idx] = original + H
        f_plus = f(x)
        x[idx] = original - H
        f_minus = f(x)
        x[idx] = original
        grad[idx] = (f_plus - f_minus) / (2.0 * H)
        it.iternext()
    return grad


def assert_gradcheck(build: Callable[[Tensor], Tensor], x_data: np.ndarray) -> None:
    """Аналитический backward против central difference.

    Численный градиент считается для скаляризованного выхода
    (сумма элементов), что эквивалентно аналитическому seed из ones.
    """
    t = Tensor(x_data, requires_grad=True)
    build(t).backward()
    assert t.grad is not None
    numerical = _numerical_grad(lambda a: float(build(Tensor(a)).data.sum()), x_data)
    np.testing.assert_allclose(_grad(t), numerical, atol=ATOL, rtol=RTOL)


def _rng(shape: tuple[int, ...], *, seed: int = 42) -> np.ndarray:
    # Положительные значения в (0.5, 2.0): безопасно для дробных степеней.
    # Явный seed - когда тесту нужны ДВА разных массива: с одним seed'ом
    # константа совпадает со входом и тест вырождается (t*c == t*t).
    return np.random.default_rng(seed).uniform(0.5, 2.0, size=shape)


def test_gradcheck_add() -> None:
    c = _rng((3, 4), seed=7)
    assert_gradcheck(lambda t: t + c, _rng((3, 4)))


def test_gradcheck_add_both_operands_require_grad() -> None:
    a_data, b_data = _rng((3, 4)), _rng((3, 4))
    a = Tensor(a_data, requires_grad=True)
    b = Tensor(b_data, requires_grad=True)
    (a + b).sum().backward()
    num_a = _numerical_grad(
        lambda x: float((Tensor(x) + Tensor(b_data)).data.sum()), a_data
    )
    num_b = _numerical_grad(
        lambda x: float((Tensor(a_data) + Tensor(x)).data.sum()), b_data
    )
    assert a.grad is not None and b.grad is not None
    np.testing.assert_allclose(_grad(a), num_a, atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(_grad(b), num_b, atol=ATOL, rtol=RTOL)


def test_gradcheck_add_scalar_coerced() -> None:
    assert_gradcheck(lambda t: t + 2.5, _rng((3, 4)))


def test_gradcheck_radd_scalar_left() -> None:
    assert_gradcheck(lambda t: 2.5 + t, _rng((3, 4)))


def test_gradcheck_mul() -> None:
    c = _rng((3, 4), seed=7)  # seed=7: c != x_data, иначе тест вырожден в t*t
    assert_gradcheck(lambda t: t * c, _rng((3, 4)))


def test_gradcheck_mul_self() -> None:
    assert_gradcheck(lambda t: t * t, _rng((3, 4)))


def test_gradcheck_rmul_scalar_left() -> None:
    assert_gradcheck(lambda t: 2.0 * t, _rng((3, 4)))


def test_gradcheck_pow_integer_exponent() -> None:
    assert_gradcheck(lambda t: t**3, _rng((3, 4)))


def test_gradcheck_pow_fractional_exponent() -> None:
    assert_gradcheck(lambda t: t**2.5, _rng((3, 4)))


def test_gradcheck_sum_full_reduction() -> None:
    assert_gradcheck(lambda t: t.sum(), _rng((3, 4)))


def test_gradcheck_sum_axis_int() -> None:
    assert_gradcheck(lambda t: t.sum(axis=0), _rng((3, 4)))
    assert_gradcheck(lambda t: t.sum(axis=1), _rng((3, 4)))


def test_gradcheck_sum_axis_tuple() -> None:
    assert_gradcheck(lambda t: t.sum(axis=(0, 1)), _rng((2, 3, 4)))


def test_gradcheck_sum_keepdims() -> None:
    assert_gradcheck(lambda t: t.sum(axis=1, keepdims=True), _rng((3, 4)))


def test_gradcheck_sum_negative_axis() -> None:
    assert_gradcheck(lambda t: t.sum(axis=-1), _rng((2, 3)))


def test_gradcheck_sum_on_zero_d() -> None:
    assert_gradcheck(lambda t: t.sum(), np.array(2.5))


def test_gradcheck_composite_chain_with_reuse() -> None:
    # Переиспользование узла + все операции этапа в одном графе.
    assert_gradcheck(lambda t: ((t**2) * t + 2.0 * t).sum(), _rng((3, 4)))


def test_gradcheck_sub() -> None:
    c = _rng((3, 4), seed=7)
    assert_gradcheck(lambda t: t - c, _rng((3, 4)))


def test_gradcheck_rsub_scalar_left() -> None:
    assert_gradcheck(lambda t: 2.5 - t, _rng((3, 4)))


def test_gradcheck_truediv() -> None:
    c = _rng((3, 4), seed=7)  # положительные знаменатели
    assert_gradcheck(lambda t: t / c, _rng((3, 4)))


def test_gradcheck_rtruediv_scalar_left() -> None:
    assert_gradcheck(lambda t: 2.5 / t, _rng((3, 4)))  # t > 0


def test_gradcheck_truediv_both_operands_require_grad() -> None:
    a_data, b_data = _rng((3, 4)), _rng((3, 4))
    a = Tensor(a_data, requires_grad=True)
    b = Tensor(b_data, requires_grad=True)
    (a / b).sum().backward()
    num_a = _numerical_grad(
        lambda x: float((Tensor(x) / Tensor(b_data)).data.sum()), a_data
    )
    num_b = _numerical_grad(
        lambda x: float((Tensor(a_data) / Tensor(x)).data.sum()), b_data
    )
    assert a.grad is not None and b.grad is not None
    np.testing.assert_allclose(_grad(a), num_a, atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(_grad(b), num_b, atol=ATOL, rtol=RTOL)


def test_gradcheck_neg() -> None:
    assert_gradcheck(lambda t: -t, _rng((3, 4)))


# --- broadcasting-кейсы из 1.7 -------------------------------------------


def test_gradcheck_add_broadcast_column_plus_row() -> None:
    c = _rng((1, 4), seed=7)
    assert_gradcheck(lambda t: t + c, _rng((3, 1)))


def test_gradcheck_mul_broadcast_column_times_row() -> None:
    c = _rng((1, 4), seed=7)
    assert_gradcheck(lambda t: t * c, _rng((3, 1)))


def test_gradcheck_add_broadcast_vector_over_rows() -> None:
    c = _rng((4,), seed=7)
    assert_gradcheck(lambda t: t + c, _rng((3, 4)))


def test_gradcheck_mul_broadcast_vector_operand() -> None:
    c = _rng((4,), seed=7)
    assert_gradcheck(lambda t: t * c, _rng((3, 4)))


def test_gradcheck_operand_expanded_along_leading_axis() -> None:
    # Операнд (4,) внутри (3, 4): его градиент - сумма по ведущей оси.
    c = _rng((3, 4), seed=7)
    assert_gradcheck(lambda t: c + t, _rng((4,)))


def test_gradcheck_broadcast_chain_mixed_operands() -> None:
    # Все новые пути сразу: broadcast-умножение + деление + редукция осей.
    c1 = _rng((1, 4), seed=7)
    c2 = _rng((4,), seed=11)
    assert_gradcheck(lambda t: ((t * c1) / c2 + 2.0 - t).sum(), _rng((3, 4)))


# --- этап 3: matmul, mean, relu, softmax ----------------------------------


def test_gradcheck_matmul() -> None:
    c = _rng((4, 3), seed=7)
    assert_gradcheck(lambda t: t @ c, _rng((3, 4)))


def test_gradcheck_matmul_both_operands_require_grad() -> None:
    a_data, b_data = _rng((3, 4)), _rng((4, 5))
    a = Tensor(a_data, requires_grad=True)
    b = Tensor(b_data, requires_grad=True)
    (a @ b).sum().backward()
    num_a = _numerical_grad(
        lambda x: float((Tensor(x) @ Tensor(b_data)).data.sum()), a_data
    )
    num_b = _numerical_grad(
        lambda x: float((Tensor(a_data) @ Tensor(x)).data.sum()), b_data
    )
    assert a.grad is not None and b.grad is not None
    np.testing.assert_allclose(_grad(a), num_a, atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(_grad(b), num_b, atol=ATOL, rtol=RTOL)


def test_gradcheck_matmul_batch_as_first_axis() -> None:
    # Batch - первая ось 2D: (N, k) @ (k, m), градиент через транспонирование.
    c = _rng((2, 5), seed=7)
    assert_gradcheck(lambda t: t @ c, _rng((6, 2)))


def test_gradcheck_mean_full_reduction() -> None:
    assert_gradcheck(lambda t: t.mean(), _rng((3, 4)))


def test_gradcheck_mean_axis_int_and_negative() -> None:
    assert_gradcheck(lambda t: t.mean(axis=0), _rng((3, 4)))
    assert_gradcheck(lambda t: t.mean(axis=-1), _rng((2, 3)))


def test_gradcheck_mean_axis_tuple_keepdims_zero_d() -> None:
    assert_gradcheck(lambda t: t.mean(axis=(0, 1)), _rng((2, 3, 4)))
    assert_gradcheck(lambda t: t.mean(axis=1, keepdims=True), _rng((3, 4)))
    assert_gradcheck(lambda t: t.mean(), np.array(2.5))


def _signed_away_from_kink(shape: tuple[int, ...]) -> np.ndarray:
    # Значения с |x| >= 0.5 и разными знаками: численный градиент relu не
    # должен наступать на излом в нуле.
    vals = np.random.default_rng(13).uniform(0.5, 2.0, size=shape)
    signs = np.random.default_rng(29).choice([-1.0, 1.0], size=shape)
    return vals * signs


def test_gradcheck_relu_off_kink() -> None:
    assert_gradcheck(lambda t: t.relu(), _signed_away_from_kink((3, 4)))


def test_gradcheck_softmax_default_axis() -> None:
    assert_gradcheck(lambda t: t.softmax(), _signed_away_from_kink((3, 4)) * 0.5)


def test_gradcheck_softmax_axis_zero() -> None:
    assert_gradcheck(
        lambda t: t.softmax(axis=0), _signed_away_from_kink((3, 4)) * 0.5
    )


def test_gradcheck_mse_loss_wrt_input() -> None:
    from autograd_engine.loss import MSELoss

    target = _rng((3, 4), seed=5)
    assert_gradcheck(lambda t: MSELoss()(t, target), _rng((3, 4)))


def test_gradcheck_cross_entropy_wrt_logits() -> None:
    # Gradcheck loss относительно входа (требование 1.7, этап 5):
    # fused log_softmax - единственный ручной backward в loss-пути.
    from autograd_engine.loss import CrossEntropyLoss

    labels = np.array([1, 0, 2])
    assert_gradcheck(lambda t: CrossEntropyLoss()(t, labels), _rng((3, 3)))


def test_gradcheck_cross_entropy_repeated_labels() -> None:
    from autograd_engine.loss import CrossEntropyLoss

    labels = np.array([2, 2])  # один столбец one-hot на весь батч
    assert_gradcheck(lambda t: CrossEntropyLoss()(t, labels), _rng((2, 3)))


def test_gradcheck_log_softmax_manual_backward_axis_zero() -> None:
    # CE-градчеки покрывают ось по умолчанию; параметр axis пиннится
    # отдельно - это единственный ручной backward проекта, и его ветка
    # нестандартной оси иначе остаётся непокрытой.
    from autograd_engine.loss import _log_softmax

    assert_gradcheck(lambda t: _log_softmax(t, axis=0).sum(), _rng((3, 4)))
