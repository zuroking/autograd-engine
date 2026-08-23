"""Loss-функции: MSELoss и CrossEntropyLoss с fused log_softmax (1.5)."""

import numpy as np
import pytest

from autograd_engine import Tensor
from autograd_engine.loss import CrossEntropyLoss, MSELoss


def _grad(t: Tensor) -> np.ndarray:
    """Градиент тензора с проверкой, что backward его заполнил."""
    assert t.grad is not None
    return t.grad


def _log_softmax_ref(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Референс без движка: стабильная формула напрямую."""
    shifted = logits - logits.max(axis=axis, keepdims=True)
    result = shifted - np.log(np.exp(shifted).sum(axis=axis, keepdims=True))
    return np.asarray(result)


# --- MSELoss ---------------------------------------------------------------


def test_mse_forward_value() -> None:
    pred = Tensor([[1.0, 2.0], [3.0, 4.0]])
    target = Tensor(np.zeros((2, 2)))
    loss = MSELoss()(pred, target)
    np.testing.assert_allclose(loss.data, 7.5)  # (1 + 4 + 9 + 16) / 4


def test_mse_coerces_ndarray_and_scalar_targets() -> None:
    pred = Tensor([1.0, 2.0])
    via_tensor = MSELoss()(pred, Tensor([3.0, 4.0]))
    via_ndarray = MSELoss()(pred, np.array([3.0, 4.0]))
    via_list = MSELoss()(pred, [3.0, 4.0])
    np.testing.assert_allclose(via_tensor.data, 4.0)  # (4 + 4) / 2
    np.testing.assert_allclose(via_ndarray.data, 4.0)
    np.testing.assert_allclose(via_list.data, 4.0)


def test_mse_backward_formula_two_diff_over_n() -> None:
    pred = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    target = Tensor(np.ones((2, 2)))
    MSELoss()(pred, target).backward()
    diff = pred.data - target.data
    expected = 2.0 * diff / diff.size
    np.testing.assert_allclose(_grad(pred), expected)


def test_mse_parameters_empty() -> None:
    assert MSELoss().parameters() == []


# --- CrossEntropyLoss --------------------------------------------------------


def test_ce_matches_manual_log_softmax_reference() -> None:
    logits = Tensor([[1.0, 2.0, 0.5], [0.1, -0.2, 0.7]], requires_grad=True)
    labels = np.array([1, 2])
    loss = CrossEntropyLoss()(logits, labels)
    lp = _log_softmax_ref(logits.data)
    per_sample = -(lp[np.arange(2), labels])
    np.testing.assert_allclose(loss.data, per_sample.mean())


def test_ce_reduces_mean_over_batch_not_sum() -> None:
    logits = Tensor(np.array([[2.0, 0.0], [0.0, 2.0]]))
    loss = CrossEntropyLoss()(logits, np.array([0, 1]))
    single1 = CrossEntropyLoss()(Tensor(logits.data[:1]), np.array([0]))
    single2 = CrossEntropyLoss()(Tensor(logits.data[1:]), np.array([1]))
    np.testing.assert_allclose(
        loss.data, (single1.data + single2.data) / 2.0
    )


def test_ce_numerically_stable_on_huge_logits() -> None:
    logits = Tensor([[1000.0, 1001.0], [-1000.0, -1002.0]])
    loss = CrossEntropyLoss()(logits, np.array([1, 0]))
    assert np.isfinite(loss.data)
    lp = _log_softmax_ref(logits.data)
    expected = -(lp[np.arange(2), np.array([1, 0])]).mean()
    np.testing.assert_allclose(loss.data, expected)


def test_ce_accepts_labels_as_tensor_or_ndarray_identically() -> None:
    logits = Tensor([[0.5, -1.0], [2.0, 0.3]], requires_grad=True)
    as_array = CrossEntropyLoss()(Tensor(logits.data), np.array([0, 0]))
    as_tensor = CrossEntropyLoss()(Tensor(logits.data), Tensor([0, 0]))
    np.testing.assert_allclose(as_array.data, as_tensor.data)


def test_ce_onehot_is_constant_only_logits_get_grad() -> None:
    logits = Tensor([[1.0, -1.0], [0.5, 2.0]], requires_grad=True)
    CrossEntropyLoss()(logits, np.array([1, 0])).backward()
    assert _grad(logits).shape == (2, 2)


def test_ce_parameters_empty() -> None:
    assert CrossEntropyLoss().parameters() == []


def test_ce_rejects_non_1d_labels() -> None:
    with pytest.raises(ValueError):
        CrossEntropyLoss()(Tensor(np.ones((2, 2))), np.zeros((2, 2), dtype=int))


def test_ce_rejects_out_of_range_labels() -> None:
    with pytest.raises(ValueError):
        CrossEntropyLoss()(Tensor(np.ones((2, 3))), np.array([0, 3]))


def test_ce_rejects_negative_labels() -> None:
    with pytest.raises(ValueError):
        CrossEntropyLoss()(Tensor(np.ones((2, 3))), np.array([-1, 0]))


def test_zero_grad_on_loss_module_is_noop() -> None:
    # Наследники Module с parameters() == []: zero_grad обязан не падать.
    MSELoss().zero_grad()
    CrossEntropyLoss().zero_grad()


# --- валидация входа и инварианты графа --------------------------------------


def test_ce_rejects_label_count_mismatch_with_batch() -> None:
    with pytest.raises(ValueError):
        CrossEntropyLoss()(Tensor(np.ones((3, 2))), np.array([1]))


def test_ce_rejects_non_2d_logits() -> None:
    # Контракт лока жёсткий (N, C): 1-D/0-d раньше падали криптичным
    # IndexError, 3-D считался молча и неверно.
    with pytest.raises(ValueError):
        CrossEntropyLoss()(Tensor(np.ones(3)), np.array([1]))
    with pytest.raises(ValueError):
        CrossEntropyLoss()(Tensor(2.0), np.array([0]))
    with pytest.raises(ValueError):
        CrossEntropyLoss()(Tensor(np.ones((2, 3, 4))), np.array([0, 1]))


def test_ce_rejects_fractional_labels() -> None:
    with pytest.raises(ValueError):
        CrossEntropyLoss()(Tensor(np.ones((2, 3))), np.array([0.9, 1.7]))


def test_ce_rejects_nan_labels() -> None:
    with pytest.raises(ValueError):
        CrossEntropyLoss()(
            Tensor(np.ones((2, 3))), np.array([np.nan, 0.0])
        )


def test_ce_rejects_non_numeric_labels() -> None:
    with pytest.raises(ValueError):
        CrossEntropyLoss()(Tensor(np.ones((2, 3))), np.array(["1", "0"]))


def test_ce_accepts_integral_float_labels() -> None:
    # Контракт - целые ЗНАЧЕНИЯ, а не dtype: float64 с целыми значениями
    # остаётся валидным (проверка dtype сломала бы coerce Tensor-меток).
    as_int = CrossEntropyLoss()(Tensor(np.ones((2, 3))), np.array([0, 1]))
    as_float = CrossEntropyLoss()(
        Tensor(np.ones((2, 3))), np.array([0.0, 1.0])
    )
    np.testing.assert_allclose(as_int.data, as_float.data)


def test_ce_rejects_empty_batch() -> None:
    with pytest.raises(ValueError):
        CrossEntropyLoss()(Tensor(np.zeros((0, 3))), np.array([], dtype=int))


def test_mse_rejects_empty_input() -> None:
    with pytest.raises(ValueError):
        MSELoss()(Tensor(np.zeros((0, 3))), Tensor(np.zeros((0, 3))))


def test_ce_labels_tensor_never_enters_graph() -> None:
    # Инвариант 1.5: one-hot строится из данных меток как константа;
    # даже requires_grad=True на метках не втягивает их в граф.
    labels = Tensor([1, 0], requires_grad=True)
    logits = Tensor([[1.0, -1.0], [0.5, 2.0]], requires_grad=True)
    CrossEntropyLoss()(logits, labels).backward()
    assert labels.grad is None
    assert logits.grad is not None


def test_mse_gradient_flows_to_target_tensor_symmetrically() -> None:
    # Coerce затрагивает только не-Tensor (1.3): Tensor-target остаётся
    # узлом графа и получает градиент 2 * diff / N.
    target = Tensor([3.0, 4.0], requires_grad=True)
    MSELoss()(Tensor([1.0, 2.0]), target).backward()
    assert target.grad is not None
    np.testing.assert_allclose(_grad(target), [2.0, 2.0])


def test_log_softmax_stamps_op_name_on_constant_output_too() -> None:
    from autograd_engine.loss import _log_softmax

    # Провенанс ставится безусловно, как во всех ops ядра, включая
    # выход с requires_grad=False (ранний return до правки его терял).
    out = _log_softmax(Tensor([[1.0, 2.0]]))
    assert out._op == "log_softmax"
