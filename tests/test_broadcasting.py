"""Broadcasting: forward-семантика NumPy и редукция градиента к операнду (1.2)."""

import numpy as np
import pytest

from autograd_engine import Tensor


def _grad(t: Tensor) -> np.ndarray:
    """Градиент тензора с проверкой, что backward его заполнил."""
    assert t.grad is not None
    return t.grad


# --- forward: трансляция совпадает с NumPy -------------------------------


def test_add_row_column_broadcasts_to_matrix() -> None:
    x = Tensor(np.ones((3, 1)))
    y = Tensor(np.full((1, 4), 10.0))
    np.testing.assert_allclose((x + y).data, np.full((3, 4), 11.0))


def test_mul_matrix_by_vector_broadcasts_last_axis() -> None:
    x = Tensor([[1.0, 2.0, 3.0, 4.0]] * 3)
    v = Tensor([10.0, 20.0, 30.0, 40.0])
    np.testing.assert_allclose((x * v).data, [[10.0, 40.0, 90.0, 160.0]] * 3)


def test_add_supports_middle_axis_in_3d() -> None:
    x = Tensor(np.ones((2, 1, 4)))
    y = Tensor(np.ones((3, 1)))
    assert (x + y).data.shape == (2, 3, 4)


def test_zero_d_ndarray_operand_broadcasts() -> None:
    x = Tensor(np.ones((2, 2)))
    np.testing.assert_allclose((x * np.array(3.0)).data, np.full((2, 2), 3.0))


# --- backward: обязательная редукция к shape операнда --------------------


def test_backward_reduces_column_and_row_operands() -> None:
    x = Tensor(np.zeros((3, 1)), requires_grad=True)
    y = Tensor(np.zeros((1, 4)), requires_grad=True)
    (x + y).backward()  # seed ones на (3, 4)
    np.testing.assert_allclose(_grad(x), np.full((3, 1), 4.0))
    np.testing.assert_allclose(_grad(y), np.full((1, 4), 3.0))


def test_backward_reduces_vector_operand_in_mul() -> None:
    # Неоднородные значения в обоих операндах: иначе редукция маскирует
    # пропущенный множитель (столбцы из ones неразличимы).
    x = Tensor([[1.0, 2.0, 3.0, 4.0]] * 3, requires_grad=True)
    v = Tensor([10.0, 20.0, 30.0, 40.0], requires_grad=True)
    (x * v).sum().backward()
    np.testing.assert_allclose(_grad(x), np.tile([10.0, 20.0, 30.0, 40.0], (3, 1)))
    np.testing.assert_allclose(
        _grad(v), [3.0, 6.0, 9.0, 12.0]
    )  # суммы столбцов x: d/dv = x


def test_backward_reduces_operand_getting_leading_axis() -> None:
    x = Tensor(np.ones(4), requires_grad=True)
    m = Tensor(np.full((3, 4), 2.0), requires_grad=True)
    (m + x).sum().backward()
    np.testing.assert_allclose(_grad(x), np.full(4, 3.0))  # сумма по ведущей оси
    np.testing.assert_allclose(_grad(m), np.ones((3, 4)))


def test_backward_reduces_middle_axis_of_3d_pair() -> None:
    x = Tensor(np.ones((2, 1, 4)), requires_grad=True)
    y = Tensor(np.ones((3, 1)), requires_grad=True)
    (x + y).sum().backward()
    np.testing.assert_allclose(_grad(x), np.full((2, 1, 4), 3.0))  # ось 1: из 3
    np.testing.assert_allclose(_grad(y), np.full((3, 1), 8.0))  # оси 0 и 2


def test_backward_reduces_zero_d_operand() -> None:
    x = Tensor(np.ones((3, 4)), requires_grad=True)
    s = Tensor(2.0, requires_grad=True)
    (x * s).sum().backward()
    np.testing.assert_allclose(_grad(s), 12.0)


# --- утилита reduce_grad_to_shape ----------------------------------------


@pytest.mark.parametrize(
    ("grad_shape", "target_shape", "expected"),
    [
        ((3, 4), (3, 1), np.ones((3, 1)) * 4.0),
        ((3, 4), (1, 4), np.ones((1, 4)) * 3.0),
        ((3, 4), (4,), np.full(4, 3.0)),
        ((3, 4), (), 12.0),
        ((2, 3, 4), (3, 1), np.ones((3, 1)) * 8.0),
        ((1,), (), 1.0),
        # Случай () -> (1,) недостижим и потому не тестируется: у операнда
        # ndim не бывает больше ndim результата broadcasting-операции.
        ((5,), (5,), 1.0),
    ],
)
def test_reduce_grad_to_shape_sums_redundant_axes(
    grad_shape: tuple[int, ...],
    target_shape: tuple[int, ...],
    expected: np.ndarray,
) -> None:
    from autograd_engine.tensor import reduce_grad_to_shape

    result = reduce_grad_to_shape(np.ones(grad_shape), target_shape)
    assert result.shape == target_shape
    np.testing.assert_allclose(result, expected)
