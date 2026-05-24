import torch

from verl.trainer.ppo.core_algos import compute_memory_efficient_kl, compute_opd_disagreement_mask


def test_disagreement_mask_has_no_kept_token_when_threshold_not_exceeded():
    actor_logits_k = torch.tensor([[[0.0, 1.0]]])
    ref_logits_k = torch.tensor([[[0.0, 0.0]]])
    logsumexp = torch.zeros(1, 1)
    log_prob = torch.tensor([[1.0]])
    ref_log_prob = torch.tensor([[0.0]])

    token_mask, topk_mask, joint_delta = compute_opd_disagreement_mask(
        actor_logits_k=actor_logits_k,
        actor_logsumexp=logsumexp,
        ref_logits_k=ref_logits_k,
        ref_logsumexp=logsumexp,
        log_prob=log_prob,
        ref_log_prob=ref_log_prob,
        threshold=0.1,
    )

    assert token_mask.tolist() == [[False]]
    assert topk_mask.tolist() == [[[False, False]]]
    torch.testing.assert_close(joint_delta, torch.tensor([[[-1.0, 0.0]]]))


def test_disagreement_mask_keeps_token_when_one_candidate_exceeds_threshold():
    actor_logits_k = torch.tensor([[[0.0, 3.0, 1.0]]])
    ref_logits_k = torch.tensor([[[0.0, 0.0, 0.0]]])
    logsumexp = torch.zeros(1, 1)
    log_prob = torch.tensor([[1.0]])
    ref_log_prob = torch.tensor([[0.0]])

    token_mask, topk_mask, _ = compute_opd_disagreement_mask(
        actor_logits_k=actor_logits_k,
        actor_logsumexp=logsumexp,
        ref_logits_k=ref_logits_k,
        ref_logsumexp=logsumexp,
        log_prob=log_prob,
        ref_log_prob=ref_log_prob,
        threshold=0.5,
    )

    assert token_mask.tolist() == [[True]]
    assert topk_mask.tolist() == [[[False, True, False]]]


def test_disagreement_mask_does_not_count_sampled_token_without_better_candidate():
    actor_logits_k = torch.tensor([[[2.0, 1.0, 0.0]]])
    ref_logits_k = torch.tensor([[[2.0, 1.0, 0.0]]])
    logsumexp = torch.zeros(1, 1)
    log_prob = torch.tensor([[2.0]])
    ref_log_prob = torch.tensor([[2.0]])

    token_mask, topk_mask, _ = compute_opd_disagreement_mask(
        actor_logits_k=actor_logits_k,
        actor_logsumexp=logsumexp,
        ref_logits_k=ref_logits_k,
        ref_logsumexp=logsumexp,
        log_prob=log_prob,
        ref_log_prob=ref_log_prob,
        threshold=0.0,
    )

    assert token_mask.tolist() == [[False]]
    assert topk_mask.tolist() == [[[False, False, False]]]


def _compute_kl(actor_logits_k, ref_logits_k, topk_element_mask=None):
    logsumexp = torch.zeros(actor_logits_k.shape[:2])
    return compute_memory_efficient_kl(
        actor_logits_k=actor_logits_k,
        actor_logsumexp=logsumexp,
        ref_logits_k=ref_logits_k,
        ref_logsumexp=logsumexp,
        sampled_indices=torch.zeros(actor_logits_k.shape[:2], dtype=torch.long),
        norm_to_one_for_kl=True,
        topk_element_mask=topk_element_mask,
    )


def test_topk_element_mask_none_matches_all_true_mask():
    actor_logits_k = torch.tensor([[[2.0, 1.0, -1.0]]])
    ref_logits_k = torch.tensor([[[0.0, 2.0, -2.0]]])

    l1_none, l2_none, _ = _compute_kl(actor_logits_k, ref_logits_k)
    l1_all, l2_all, _ = _compute_kl(
        actor_logits_k,
        ref_logits_k,
        topk_element_mask=torch.ones_like(actor_logits_k, dtype=torch.bool),
    )

    torch.testing.assert_close(l1_none, l1_all)
    torch.testing.assert_close(l2_none, l2_all)


def test_topk_element_mask_restricts_normalized_kl_support():
    actor_logits_k = torch.tensor([[[2.0, 1.0, -1.0]]])
    ref_logits_k = torch.tensor([[[0.0, 2.0, -2.0]]])
    partial_mask = torch.tensor([[[True, True, False]]])

    l1_partial, l2_partial, _ = _compute_kl(actor_logits_k, ref_logits_k, topk_element_mask=partial_mask)

    actor_norm = torch.nn.functional.log_softmax(actor_logits_k[..., :2], dim=-1)
    ref_norm = torch.nn.functional.log_softmax(ref_logits_k[..., :2], dim=-1)
    expected = (actor_norm.exp() * (actor_norm - ref_norm)).sum(dim=-1)

    torch.testing.assert_close(l1_partial, expected)
    torch.testing.assert_close(l2_partial, torch.zeros_like(l2_partial))


def test_disagreement_topk_only_mask_can_drive_partial_kl_support():
    actor_logits_k = torch.tensor([[[0.0, 3.0, 1.0]]])
    ref_logits_k = torch.tensor([[[0.0, 0.0, 0.0]]])
    logsumexp = torch.zeros(1, 1)
    log_prob = torch.tensor([[1.0]])
    ref_log_prob = torch.tensor([[0.0]])
    _, topk_mask, _ = compute_opd_disagreement_mask(
        actor_logits_k=actor_logits_k,
        actor_logsumexp=logsumexp,
        ref_logits_k=ref_logits_k,
        ref_logsumexp=logsumexp,
        log_prob=log_prob,
        ref_log_prob=ref_log_prob,
        threshold=0.5,
    )

    l1_partial, _, _ = _compute_kl(actor_logits_k, ref_logits_k, topk_element_mask=topk_mask)

    torch.testing.assert_close(l1_partial, torch.zeros_like(l1_partial))
    assert topk_mask.tolist() == [[[False, True, False]]]
