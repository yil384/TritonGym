"""Semantic checks for explicit-index and explicit-randomness task repairs."""
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from benchmark.taskpacks.core import load_pack, validate_pack
from benchmark.taskpacks.references_indexed import (
    torch_cache_transform, torch_cross_entropy_loss, torch_embedding,
    torch_fast_ce_loss, torch_multinomial_sampling, torch_token_attn_llama2,
)


def test_decode_observes_both_rotary_caches():
    cosine = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    sine = -cosine - 1
    lengths = torch.tensor([4, 1, 3], dtype=torch.int32)
    actual_cosine, actual_sine = torch_cache_transform(cosine, sine, lengths)
    assert torch.equal(actual_cosine, torch.tensor([[9., 10., 11.], [0., 1., 2.], [6., 7., 8.]]))
    assert torch.equal(actual_sine, -actual_cosine - 1)


def test_prompt_cache_concatenates_each_sequence_from_position_zero():
    cosine = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
    out, sin_out = torch_cache_transform(cosine, cosine + 10, torch.tensor([2, 1, 3]), is_prompts=True)
    expected = torch.tensor([[1., 2.], [3., 4.], [1., 2.], [1., 2.], [3., 4.], [5., 6.]])
    assert torch.equal(out, expected)
    assert torch.equal(sin_out, expected + 10)


@pytest.mark.parametrize("lengths", [torch.tensor([0]), torch.tensor([4]), torch.tensor([1.])])
def test_cache_invalid_lengths_are_rejected(lengths):
    with pytest.raises(ValueError):
        torch_cache_transform(torch.ones(3, 2), torch.ones(3, 2), lengths)


def test_embedding_uses_actual_shard_bounds_and_preserves_id_shape():
    weight = torch.tensor([[10., 11.], [20., 21.], [30., 31.]])
    ids = torch.tensor([[4, 5, 7], [8, 6, -100]], dtype=torch.int32)
    out = torch_embedding(weight, ids, vocab_start=5)
    expected = torch.tensor([[[0., 0.], [10., 11.], [30., 31.]], [[0., 0.], [20., 21.], [0., 0.]]])
    assert torch.equal(out, expected)


def test_embedding_supports_strided_tables_and_repeated_ids():
    weight = torch.arange(15, dtype=torch.float32).reshape(3, 5).t()
    assert not weight.is_contiguous()
    out = torch_embedding(weight, torch.tensor([4, 0, 4]))
    assert torch.equal(out, torch.tensor([[4., 9., 14.], [0., 5., 10.], [4., 9., 14.]]))


def test_cross_entropy_smoothing_and_lse_have_known_values():
    logits = torch.tensor([[0., math.log(3)], [0., 0.]], dtype=torch.float32)
    labels = torch.tensor([0, -100])
    out = torch_cross_entropy_loss(logits, labels, label_smoothing=0.2, lse_square_scale=0.1)
    expected = 0.8 * math.log(4) + 0.1 * (math.log(4) + math.log(4 / 3)) + 0.1 * math.log(4) ** 2
    torch.testing.assert_close(out, torch.tensor([expected, 0.]), atol=1e-6, rtol=1e-6)


def test_cross_entropy_matches_independent_library_loss_for_valid_labels():
    logits = torch.tensor([[1., -2., 0.5], [0., 1., 2.], [-3., 0., 4.]], dtype=torch.float16)
    labels = torch.tensor([2, 1, 0], dtype=torch.int32)
    actual = torch_cross_entropy_loss(logits, labels, label_smoothing=0.15)
    expected = F.cross_entropy(logits.float(), labels.long(), reduction="none", label_smoothing=0.15)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("labels", [torch.tensor([-1]), torch.tensor([3]), torch.tensor([1.])])
def test_cross_entropy_rejects_bad_labels(labels):
    with pytest.raises(ValueError):
        torch_cross_entropy_loss(torch.ones(1, 3), labels)


def test_all_ignored_cross_entropy_is_zero_with_regularization():
    out = torch_cross_entropy_loss(torch.ones(3, 7), torch.full((3,), -100),
                                   label_smoothing=1.0, lse_square_scale=3.0)
    assert torch.equal(out, torch.zeros(3))


def test_fast_cross_entropy_scales_before_softcapping():
    logits = torch.tensor([[[1., 3.], [-1., 2.]]])
    labels = torch.tensor([[1, 0]])
    actual = torch_fast_ce_loss(logits, labels, logit_scaling=2, logit_softcapping=1.5)
    expected_rows = []
    for row, label in [([1., 3.], 1), ([-1., 2.], 0)]:
        transformed = [1.5 * math.tanh(2 * value / 1.5) for value in row]
        expected_rows.append(math.log(sum(math.exp(value) for value in transformed)) - transformed[label])
    torch.testing.assert_close(actual, torch.tensor(sum(expected_rows) / 2), atol=1e-6, rtol=1e-6)
    normalized = torch_fast_ce_loss(logits, labels, logit_scaling=2, logit_softcapping=1.5, n_items=4)
    torch.testing.assert_close(normalized, actual / 2)


def test_fast_cross_entropy_all_ignored_and_explicit_denominator():
    logits = torch.ones(2, 3, 4)
    labels = torch.full((2, 3), -100)
    actual = torch_fast_ce_loss(logits, labels)
    assert actual.shape == () and actual.dtype == torch.float32 and actual.item() == 0
    with pytest.raises(ValueError, match="n_items"):
        torch_fast_ce_loss(logits, labels, n_items=0)


def test_fast_cross_entropy_handles_noncontiguous_logits():
    logits = torch.arange(30, dtype=torch.float32).reshape(2, 5, 3).transpose(1, 2)
    labels = torch.tensor([[0, 1, 2], [3, 4, -100]])
    actual = torch_fast_ce_loss(logits, labels)
    expected = F.cross_entropy(logits.reshape(-1, 5), labels.reshape(-1), ignore_index=-100)
    torch.testing.assert_close(actual, expected)


def test_indexed_attention_uses_tail_locations_and_zero_padding():
    q = torch.tensor([[[[1., 2.], [3., 4.], [5., 6.]]]])
    k = torch.tensor([[[[1., 0.], [0., 2.], [3., 1.], [1., 1.]]]])
    locations = torch.tensor([[0, 0, 2, 1]])
    actual = torch_token_attn_llama2(q, k, locations, torch.tensor([2], dtype=torch.int32))
    expected = torch.tensor([[[5 / math.sqrt(2), 8 / math.sqrt(2), 0.]]])
    torch.testing.assert_close(actual, expected)
    zero = torch_token_attn_llama2(q, k, locations, torch.tensor([0]))
    assert torch.equal(zero, torch.zeros_like(actual))


@pytest.mark.parametrize("locations,lengths", [
    (torch.tensor([[0, 2]]), torch.tensor([1])),
    (torch.tensor([[0, 1]]), torch.tensor([3])),
    (torch.tensor([[0., 1.]]), torch.tensor([1])),
])
def test_indexed_attention_rejects_invalid_domains(locations, lengths):
    with pytest.raises(ValueError):
        torch_token_attn_llama2(torch.ones(1, 1, 2, 3), torch.ones(1, 1, 2, 3), locations, lengths)


def test_sampling_cdf_boundary_convention_and_one_category():
    scores = torch.zeros(4, 2)
    draws = torch.tensor([0., 0.49, 0.5, 0.999])
    assert torch.equal(torch_multinomial_sampling(scores, draws), torch.tensor([0, 0, 1, 1]))
    assert torch.equal(torch_multinomial_sampling(torch.ones(4, 1), draws), torch.zeros(4, dtype=torch.int64))
    # Do not round a representable float64 draw below 1 up to 1 before comparing.
    out = torch_multinomial_sampling(torch.zeros(1, 2), torch.tensor([1.0 - 1e-12], dtype=torch.float64))
    assert out.item() == 1


def test_sampling_fixed_uniform_grid_preserves_categorical_probabilities():
    # A deterministic evenly spaced grid gives four equal category counts;
    # this checks inverse-CDF behavior without a probabilistic/flaky assertion.
    draws = (torch.arange(128, dtype=torch.float32) + 0.5) / 128
    out = torch_multinomial_sampling(torch.zeros(128, 4), draws)
    assert torch.equal(torch.bincount(out, minlength=4), torch.full((4,), 32))


@pytest.mark.parametrize("draw", [-0.1, 1.0, float("nan"), float("inf")])
def test_sampling_rejects_invalid_draws(draw):
    with pytest.raises(ValueError):
        torch_multinomial_sampling(torch.zeros(1, 3), torch.tensor([draw]))


def test_indexed_pack_all_public_cases_are_valid_and_deterministic():
    path = Path(__file__).resolve().parents[2] / "benchmark/taskpacks/repairs_indexed.json"
    pack = load_pack(path)
    before = torch.get_rng_state().clone()
    report = validate_pack(pack)
    assert report["all_healthy"], report
    assert report["task_count"] == 6 and report["case_count"] == 24
    assert torch.equal(before, torch.get_rng_state()), "references must not draw from global RNG"
def test_cross_entropy_extreme_finite_logits_do_not_evaluate_unused_smoothing():
    import torch
    from benchmark.taskpacks.references_indexed import torch_cross_entropy_loss, torch_fast_ce_loss
    logits = torch.tensor([[3e38, -3e38]], dtype=torch.float32)
    labels = torch.tensor([0])
    loss = torch_cross_entropy_loss(logits, labels)
    assert torch.isfinite(loss).all() and loss.item() == 0.0
    fast = torch_fast_ce_loss(logits.reshape(1, 1, 2), labels.reshape(1, 1))
    assert torch.isfinite(fast) and fast.item() == 0.0
