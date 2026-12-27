"""Response-only logprob wrapper: keep LP_CHUNK=1 exactness on valid response rows only.

Eliminates full-sequence Python/c10d/autograd overhead (~2.0s/step on 2K+16) while
preserving bit-exact FP32 logprobs and training grad_norms.
"""
import functools
import torch


def install():
    from megatron.core import mpu
    from slime.backends.megatron_utils import loss as loss_module
    from slime.utils.ppo_utils import calculate_log_probs_and_entropy

    orig = loss_module.get_log_probs_and_entropy

    @functools.wraps(orig)
    def response_only(
        logits: torch.Tensor,
        *,
        args,
        unconcat_tokens: list[torch.Tensor],
        total_lengths: list[int],
        response_lengths: list[int],
        with_entropy: bool = False,
        non_loss_data: bool = True,
        top_p_token_ids=None,
        top_p_token_offsets=None,
    ):
        cp_size = mpu.get_context_parallel_world_size()
        assert cp_size == 1 and top_p_token_ids is None and top_p_token_offsets is None
        assert non_loss_data and logits.dtype == torch.float32
        assert logits.ndim == 3 and logits.size(0) == 1
        logits_2d = logits.squeeze(0)
        rollout_temperature = getattr(args, "rollout_temperature", 1.0)
        if rollout_temperature != 1.0:
            logits_2d = logits_2d / rollout_temperature
        tp_group = mpu.get_tensor_model_parallel_group()
        chunk_size = args.log_probs_chunk_size
        with_entropy_grad = with_entropy and getattr(args, "entropy_coef", 0.0) != 0

        log_probs_list = []
        entropy_list = []
        offset = 0
        for tokens, total_length, response_length in zip(
            unconcat_tokens, total_lengths, response_lengths, strict=True
        ):
            end = offset + total_length
            start = end - response_length
            resp_logits = logits_2d[start - 1 : end - 1]
            resp_tokens = tokens[-response_length:].to(logits_2d.device)
            lp, ent = calculate_log_probs_and_entropy(
                resp_logits,
                resp_tokens,
                tp_group,
                with_entropy=with_entropy,
                with_entropy_grad=with_entropy_grad,
                chunk_size=chunk_size,
                log_prob_keep_mask=None,
            )
            log_probs_list.append(lp.squeeze(-1))
            if with_entropy:
                entropy_list.append(ent)
            offset += total_length

        res = {"log_probs": log_probs_list}
        if with_entropy:
            res["entropy"] = entropy_list
        return torch.empty((0,), device=logits_2d.device), res

    loss_module.get_log_probs_and_entropy = response_only
    return orig
