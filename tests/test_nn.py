"""Слои nn.Module: Linear (He-init), ReLU/Softmax-обёртки, Sequential (1.4)."""

import numpy as np
import pytest

from autograd_engine import Tensor
from autograd_engine.nn import Linear, Module, ReLU, Sequential, Softmax


def _grad(t: Tensor) -> np.ndarray:
    """Градиент тензора с проверкой, что backward его заполнил."""
    assert t.grad is not None
    return t.grad


# --- базовый Module --------------------------------------------------------


def test_base_module_forward_raises_not_implemented() -> None:
    with pytest.raises(NotImplementedError):
        Module().forward()


def test_base_module_parameters_raises_not_implemented() -> None:
    # По локу 1.4 базовый parameters() абстрактный: каждый модуль объявляет
    # свой список параметров явно.
    with pytest.raises(NotImplementedError):
        Module().parameters()


def test_call_delegates_to_forward() -> None:
    np.random.seed(42)
    m = Linear(3, 2)
    x = Tensor(np.ones((4, 3)))
    np.testing.assert_allclose(m(x).data, m.forward(x).data)


# --- Linear ----------------------------------------------------------------


def test_linear_shapes_dtype_and_requires_grad() -> None:
    np.random.seed(42)
    m = Linear(3, 2)
    assert m.W.data.shape == (3, 2)  # первая ось = fan_in
    assert m.W.data.dtype == np.float64
    assert m.W.requires_grad is True
    assert m.b.data.shape == (2,)
    np.testing.assert_allclose(m.b.data, [0.0, 0.0])
    assert m.b.requires_grad is True


def test_linear_init_matches_he_formula_exactly() -> None:
    # Пересеяем перед КАЖДЫМ вызовом: конструктор и эталон должны тянуть
    # одну и ту же последовательность из глобального RNG.
    np.random.seed(7)
    expected_w = np.random.randn(4, 6) * np.sqrt(2.0 / 4.0)
    np.random.seed(7)
    m = Linear(4, 6)
    np.testing.assert_allclose(m.W.data, expected_w)


def test_he_init_standard_deviation_near_sqrt_two_over_fan_in() -> None:
    np.random.seed(42)
    fan_in = 512
    w = Linear(fan_in, 1024).W.data
    sigma = np.sqrt(2.0 / fan_in)
    assert abs(float(w.std()) - sigma) < 0.1 * sigma


def test_linear_forward_is_x_at_W_plus_b() -> None:
    np.random.seed(42)
    m = Linear(3, 2)
    x = Tensor([[1.0, 0.0, -1.0], [2.0, 1.0, 0.0]])
    np.testing.assert_allclose(m(x).data, x.data @ m.W.data + m.b.data)


def test_linear_backward_flows_to_input_and_all_parameters() -> None:
    np.random.seed(42)
    m = Linear(3, 2)
    x = Tensor(np.ones((4, 3)), requires_grad=True)
    m(x).sum().backward()
    np.testing.assert_allclose(_grad(m.b), [4.0, 4.0])  # столбец единиц входа
    assert m.W.grad is not None and m.W.grad.shape == (3, 2)
    assert x.grad is not None and x.grad.shape == (4, 3)


def test_linear_without_bias_has_no_b_field_and_single_parameter() -> None:
    np.random.seed(42)
    m = Linear(3, 2, bias=False)
    assert not hasattr(m, "b")
    params = m.parameters()
    assert len(params) == 1
    assert params[0] is m.W
    # Ветка forward без сдвига тоже фиксируется.
    x = Tensor(np.ones((2, 3)))
    np.testing.assert_allclose(m(x).data, x.data @ m.W.data)


def test_linear_parameters_identity_order_w_then_b() -> None:
    np.random.seed(42)
    m = Linear(2, 2)
    params = m.parameters()
    assert params[0] is m.W
    assert params[1] is m.b


# --- stateless обёртки -------------------------------------------------------


def test_relu_module_values_and_empty_parameters() -> None:
    relu = ReLU()
    out = relu(Tensor([-2.0, 0.0, 3.0], requires_grad=True))
    np.testing.assert_allclose(out.data, [0.0, 0.0, 3.0])
    assert relu.parameters() == []


def test_softmax_module_rows_sum_to_one_and_empty_parameters() -> None:
    sm = Softmax()
    out = sm(Tensor([[1.0, 2.0], [3.0, -1.0]]))
    np.testing.assert_allclose(out.data.sum(axis=-1), [1.0, 1.0])
    assert sm.parameters() == []


# --- Sequential ---------------------------------------------------------------


def test_sequential_composes_forward_stepwise() -> None:
    np.random.seed(42)
    l1, l2 = Linear(3, 4), Linear(4, 2)
    seq: Module = Sequential(l1, ReLU(), l2)
    x = Tensor(np.ones((5, 3)))
    expected = l2(l1(x).relu())
    np.testing.assert_allclose(seq(x).data, expected.data)


def test_sequential_parameters_recursive_by_identity() -> None:
    np.random.seed(42)
    deep = Linear(4, 2)
    inner = Sequential(deep, Softmax())
    l1 = Linear(3, 4)
    seq = Sequential(l1, inner)
    params = seq.parameters()
    # Два Linear по два параметра (W и b); ReLU и Softmax ничего не добавляют.
    assert len(params) == 4
    assert any(p is l1.W for p in params)
    assert any(p is l1.b for p in params)
    assert any(p is deep.W for p in params)  # вложенный Sequential включён
    assert any(p is deep.b for p in params)


def test_sequential_backward_populates_every_parameter_grad() -> None:
    np.random.seed(42)
    seq = Sequential(
        Linear(3, 4),
        ReLU(),
        Sequential(Linear(4, 2), Softmax()),
    )
    seq(Tensor(np.ones((5, 3)))).sum().backward()
    for i, p in enumerate(seq.parameters()):
        assert p.grad is not None, f"параметр {i} без градиента"
        assert bool(np.all(np.isfinite(p.grad)))


# --- zero_grad -----------------------------------------------------------------


def test_zero_grad_resets_parameter_grads_to_none() -> None:
    np.random.seed(42)
    seq = Sequential(Linear(3, 4), ReLU(), Linear(4, 2))
    seq(Tensor(np.ones((5, 3)))).sum().backward()
    assert all(p.grad is not None for p in seq.parameters())
    seq.zero_grad()
    assert all(p.grad is None for p in seq.parameters())


def test_private_zero_grad_helper_clears_plain_tensors() -> None:
    from autograd_engine.nn import _zero_grad

    t = Tensor([1.0], requires_grad=True)
    t.grad = np.array([5.0])
    _zero_grad([t])
    assert t.grad is None
