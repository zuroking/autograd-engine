"""Поведенческие тесты ядра Tensor: граф, жизненный цикл grad, coerce."""

import numpy as np
import pytest

from autograd_engine import Tensor


def _grad(t: Tensor) -> np.ndarray:
    """Градиент тензора с проверкой, что backward его заполнил."""
    assert t.grad is not None
    return t.grad


def test_constructor_coerces_to_float64() -> None:
    assert Tensor(3).data.dtype == np.float64
    t = Tensor([[1, 2], [3, 4]])
    assert t.data.dtype == np.float64
    assert t.data.shape == (2, 2)


def test_requires_grad_defaults_to_false() -> None:
    assert Tensor([1.0, 2.0]).requires_grad is False


def test_requires_grad_propagates_as_or() -> None:
    const = Tensor([1.0])
    req = Tensor([1.0], requires_grad=True)
    assert (req + const).requires_grad is True
    assert (const * req).requires_grad is True
    assert (const + const).requires_grad is False


def test_constants_excluded_from_prev() -> None:
    x = Tensor([1.0, 2.0], requires_grad=True)
    out = x + Tensor([5.0, 5.0])
    assert out._prev == {x}


def test_backward_on_constant_raises_runtime_error() -> None:
    with pytest.raises(RuntimeError):
        Tensor([1.0]).backward()


def test_backward_seed_shape_mismatch_raises_value_error() -> None:
    x = Tensor(np.ones((2, 3)), requires_grad=True)
    with pytest.raises(ValueError):
        (x * 2.0).backward(np.ones(6))


def test_grad_none_before_backward_and_for_untouched_leaf() -> None:
    x = Tensor([1.0, 2.0], requires_grad=True)
    y = Tensor([3.0, 4.0], requires_grad=True)
    assert x.grad is None
    (x * 2.0).sum().backward()
    assert x.grad is not None
    assert y.grad is None  # y не участвует в пути к лоссу — остаётся None


def test_grad_accumulates_across_backward_calls() -> None:
    # Осознанная семантика gradient accumulation (см. 1.1): повторный
    # backward без zero_grad накапливает, а не перезаписывает.
    x = Tensor([1.0, 2.0], requires_grad=True)
    out = (x * 3.0).sum()
    out.backward()
    out.backward()
    np.testing.assert_allclose(_grad(x), [6.0, 6.0])


def test_node_reused_in_graph_accumulates_within_pass() -> None:
    x = Tensor([3.0], requires_grad=True)
    y = x * x + x  # dy/dx = 2x + 1 = 7 при x = 3
    y.backward()  # seed ones на shape (1,)
    np.testing.assert_allclose(_grad(x), [7.0])


def test_shared_upstream_grad_not_corrupted_by_accumulation() -> None:
    # Регрессионный тест на aliasing: c1.grad и c2.grad могут получить
    # один и тот же массив из r.grad; in-place аккумуляция без копии на
    # первом присваивании портила бы c2.grad до его _backward.
    x = Tensor([1.0], requires_grad=True)
    c1 = x * 2.0
    c2 = x * 3.0
    r = (c1 + c2) + (c1 + x)  # (2x + 3x) + (2x + x) = 8x
    r.backward()
    np.testing.assert_allclose(_grad(x), [8.0])
    # grad промежуточного узла - значение текущего прохода:
    # dr/dc1 = 1 (через t) + 1 (через t2) = 2
    np.testing.assert_allclose(_grad(c1), [2.0])


def test_scalar_coercion_and_reverse_ops() -> None:
    x = Tensor([1.0, 2.0], requires_grad=True)
    out = (2 + x) + (2 * x)  # __radd__ и __rmul__
    out.sum().backward()
    np.testing.assert_allclose(_grad(x), [3.0, 3.0])  # d/dx (2 + 3x) = 3


def test_ndarray_on_the_left_returns_tensor() -> None:
    # Регрессия: ndarray.__add__ не возвращает NotImplemented и без
    # подавления __array_ufunc__ строит object-массив из Tensor'ов,
    # минуя наши reflected-операции.
    x = Tensor([1.0, 2.0], requires_grad=True)
    out = np.array([10.0, 20.0]) + x
    assert isinstance(out, Tensor)
    out2 = np.array([2.0, 3.0]) * x
    assert isinstance(out2, Tensor)
    (out + out2).sum().backward()
    np.testing.assert_allclose(_grad(x), [3.0, 4.0])  # 1+2, 1+3


def test_pow_rejects_tensor_exponent() -> None:
    x = Tensor([2.0], requires_grad=True)
    with pytest.raises(TypeError):
        x.__pow__(Tensor([2.0]))  # type: ignore[operator]


def test_zero_d_tensors_are_valid() -> None:
    x = Tensor(3.0, requires_grad=True)
    y = x * x + 1.0
    assert y.data.shape == ()
    y.backward()
    np.testing.assert_allclose(_grad(x), 6.0)


def test_identity_equality_and_hashing_untouched() -> None:
    a = Tensor([1.0])
    b = Tensor([1.0])
    assert a != b  # identity-семантика, не поэлементное сравнение
    assert b not in {a}


def test_iterative_toposort_handles_deep_chains() -> None:
    # Регрессионный тест на рекурсивный DFS: цепочка в тысячи узлов
    # не должна упираться в лимит рекурсии.
    x = Tensor(1.0, requires_grad=True)
    y = x
    for _ in range(3000):
        y = y + 1.0
    y.backward()
    np.testing.assert_allclose(_grad(x), 1.0)


def test_op_names_recorded_for_debugging() -> None:
    x = Tensor([1.0], requires_grad=True)
    assert x._op == ""  # лист
    assert (x + x)._op == "+"
    assert (x * x)._op == "*"
    assert (x**2.0)._op == "**"
    assert x.sum()._op == "sum"


def test_sum_forward_variants() -> None:
    x = Tensor(np.arange(6.0).reshape(2, 3))
    np.testing.assert_allclose(x.sum().data, 15.0)
    np.testing.assert_allclose(x.sum(axis=0).data, [3.0, 5.0, 7.0])
    np.testing.assert_allclose(x.sum(axis=1).data, [3.0, 12.0])
    np.testing.assert_allclose(x.sum(axis=(0, 1)).data, 15.0)
    np.testing.assert_allclose(x.sum(axis=0, keepdims=True).data, [[3.0, 5.0, 7.0]])


def test_backward_default_seed_is_ones() -> None:
    # Нескалярный backward без аргумента допустим: seed = ones_like(data).
    x = Tensor(np.ones((2, 2)), requires_grad=True)
    (x * 1.0).backward()
    np.testing.assert_allclose(_grad(x), np.ones((2, 2)))


def test_backward_with_custom_seed_propagates_to_leaf() -> None:
    # Позитивный путь пользовательского seed: dtype приводится к float64.
    x = Tensor([1.0, 2.0], requires_grad=True)
    (x * 1.0).backward(np.array([2, 3], dtype=np.int32))
    assert _grad(x).dtype == np.float64
    np.testing.assert_allclose(_grad(x), [2.0, 3.0])


def test_pow_rejects_non_scalar_exponent_types() -> None:
    # Lock 1.3: экспонента строго скаляр-float - строки, bool и 0-d массивы
    # отклоняются, а не молча приводятся через float().
    x = Tensor([2.0], requires_grad=True)
    for bad in ("2", True, np.array(2.0)):
        with pytest.raises(TypeError):
            x.__pow__(bad)  # type: ignore[operator]


def test_sum_full_reduction_keepdims_shapes_match_ndim() -> None:
    x = Tensor(np.arange(6.0).reshape(2, 3), requires_grad=True)
    out = x.sum(keepdims=True)
    assert out.data.shape == (1, 1)
    out.backward(np.ones((1, 1)))
    np.testing.assert_allclose(_grad(x), np.ones((2, 3)))


def test_sum_negative_axes_inside_tuple() -> None:
    x = Tensor(np.arange(6.0).reshape(2, 3), requires_grad=True)
    out = x.sum(axis=(0, -1))
    np.testing.assert_allclose(out.data, 15.0)
    out.backward()
    np.testing.assert_allclose(_grad(x), np.ones((2, 3)))


def test_sub_and_rsub_forward() -> None:
    x = Tensor([5.0, 7.0], requires_grad=True)
    np.testing.assert_allclose((x - 2.0).data, [3.0, 5.0])
    np.testing.assert_allclose((2.0 - x).data, [-3.0, -5.0])
    assert (x - x)._op == "-"


def test_sub_backward_accumulates_both_signs() -> None:
    x = Tensor([5.0, 7.0], requires_grad=True)
    y = Tensor([1.0, 1.0], requires_grad=True)
    ((x - y) + (10.0 - x)).sum().backward()
    np.testing.assert_allclose(_grad(x), [0.0, 0.0])  # (+1) + (-1)
    np.testing.assert_allclose(_grad(y), [-1.0, -1.0])


def test_truediv_and_rtruediv_forward() -> None:
    x = Tensor([4.0, 8.0], requires_grad=True)
    np.testing.assert_allclose((x / 2.0).data, [2.0, 4.0])
    np.testing.assert_allclose((16.0 / x).data, [4.0, 2.0])


def test_truediv_backward_quotient_and_reciprocal_paths() -> None:
    x = Tensor([4.0], requires_grad=True)
    y = Tensor([8.0], requires_grad=True)
    ((x / y) + (8.0 / x)).sum().backward()
    np.testing.assert_allclose(_grad(x), [0.125 - 0.5])  # 1/y - 8/x^2
    np.testing.assert_allclose(_grad(y), [-4.0 / 64.0])  # -x/y^2


def test_neg_forward_backward_and_op_name() -> None:
    x = Tensor([1.0, -2.0], requires_grad=True)
    out = -x
    np.testing.assert_allclose(out.data, [-1.0, 2.0])
    assert out._op == "neg"
    out.sum().backward()
    np.testing.assert_allclose(_grad(x), [-1.0, -1.0])


def test_ndarray_on_the_left_for_sub_and_div() -> None:
    # Регрессия ufunc-протокола для некоммутативных отражённых операций.
    x = Tensor([4.0, 8.0], requires_grad=True)
    out = np.array([10.0, 24.0]) - x
    out2 = np.array([16.0, 16.0]) / x
    assert isinstance(out, Tensor)
    assert isinstance(out2, Tensor)
    np.testing.assert_allclose(out.data, [6.0, 16.0])
    np.testing.assert_allclose(out2.data, [4.0, 2.0])


# --- matmul (этап 3) -----------------------------------------------------


def test_matmul_forward_2d_and_op_name() -> None:
    a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    b = Tensor([[0.0, 1.0], [1.0, 0.0]])
    out = a @ b
    np.testing.assert_allclose(out.data, [[2.0, 1.0], [4.0, 3.0]])
    assert out._op == "@"
    out.sum().backward()
    np.testing.assert_allclose(_grad(a), [[1.0, 1.0], [1.0, 1.0]])  # ones @ b.T


def test_matmul_rejects_1d_vectors_both_sides() -> None:
    a = Tensor([1.0, 2.0])
    m = Tensor(np.ones((2, 2)))
    with pytest.raises(AssertionError):
        a @ m
    with pytest.raises(AssertionError):
        m @ a


def test_matmul_rejects_3d_batched_input() -> None:
    # Batch - первая ось 2D, batched 3D matmul вне scope v1 (см. 1.3).
    a = Tensor(np.ones((2, 3, 4)))
    b = Tensor(np.ones((4, 5)))
    with pytest.raises(AssertionError):
        a @ b


def test_matmul_batch_is_first_axis_of_2d() -> None:
    x = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], requires_grad=True)  # (N=3, k=2)
    w = Tensor([[10.0, 20.0], [30.0, 40.0]])  # (k=2, m=2)
    out = x @ w
    assert out.data.shape == (3, 2)
    np.testing.assert_allclose(
        out.data, [[70.0, 100.0], [150.0, 220.0], [230.0, 340.0]]
    )


# --- mean (этап 3) -------------------------------------------------------


def test_mean_forward_variants() -> None:
    x = Tensor(np.arange(6.0).reshape(2, 3))
    np.testing.assert_allclose(x.mean().data, 2.5)
    np.testing.assert_allclose(x.mean(axis=0).data, [1.5, 2.5, 3.5])
    np.testing.assert_allclose(x.mean(axis=1).data, [1.0, 4.0])
    np.testing.assert_allclose(x.mean(axis=(0, 1)).data, 2.5)
    np.testing.assert_allclose(x.mean(axis=-1).data, [1.0, 4.0])
    np.testing.assert_allclose(x.mean(axis=0, keepdims=True).data, [[1.5, 2.5, 3.5]])
    assert x.mean()._op == "mean"


def test_mean_backward_splits_count_evenly() -> None:
    x = Tensor(np.arange(6.0).reshape(2, 3), requires_grad=True)
    x.mean().backward()
    np.testing.assert_allclose(_grad(x), np.full((2, 3), 1.0 / 6.0))
    x.grad = None
    x.mean(axis=0).backward()
    np.testing.assert_allclose(_grad(x), np.full((2, 3), 1.0 / 2.0))


# --- relu (этап 3) -------------------------------------------------------


def test_relu_forward_values_and_op_name() -> None:
    x = Tensor([-2.0, -0.0, 0.0, 3.0], requires_grad=True)
    out = x.relu()
    np.testing.assert_allclose(out.data, [0.0, 0.0, 0.0, 3.0])
    assert out._op == "relu"


def test_relu_subgradient_at_zero_is_zero() -> None:
    # Конвенция субградиента: d relu/dx в точке 0 равна 0 (левая константа).
    x = Tensor([-1.0, 0.0, 2.0], requires_grad=True)
    x.relu().backward()
    np.testing.assert_allclose(_grad(x), [0.0, 0.0, 1.0])


# --- softmax (этап 3) ----------------------------------------------------


def test_softmax_rows_sum_to_one_and_op_name() -> None:
    x = Tensor(np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]]), requires_grad=True)
    out = x.softmax()
    np.testing.assert_allclose(out.data.sum(axis=-1), 1.0)
    np.testing.assert_allclose(out.data[0], _softmax_ref(x.data[0]))
    assert out._op == "softmax"


def _softmax_ref(row: np.ndarray) -> np.ndarray:
    """Референс без движка: стабильная формула напрямую."""
    e = np.exp(row - row.max())
    return np.asarray(e / e.sum())


def test_softmax_is_shift_invariant_and_numerically_stable() -> None:
    logits = np.array([[1000.0, 1001.0, 1002.0], [-1000.0, -1002.0, -999.0]])
    out = Tensor(logits).softmax()
    assert np.all(np.isfinite(out.data))
    # Инвариантность к сдвигу вдоль оси: константа не меняет вероятности.
    np.testing.assert_allclose(
        out.data, Tensor(logits - 1000.0).softmax().data, atol=1e-12
    )


def test_softmax_axis_0_normalizes_columns() -> None:
    x = Tensor([[1.0, 1000.0], [2.0, 1000.0]])
    out = x.softmax(axis=0)
    np.testing.assert_allclose(out.data.sum(axis=0), [1.0, 1.0])
