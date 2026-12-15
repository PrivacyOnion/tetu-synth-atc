"""Pure-PyTorch RNN-T loss (no torchaudio / CUDA extension needed).

The forward variable alpha(t, u) satisfies, for each time step t,
    alpha(t, u) = logaddexp( alpha(t-1, u) + blank(t-1, u),  alpha(t, u-1) + emit(t, u-1) )
The u-recursion inside one row is a linear recurrence in log space, solved in closed form with a cumulative
sum and logcumsumexp, so the loop runs over T only (each step fully vectorised over batch and U):
    alpha(t, u) = C(u) + logcumsumexp_k<=u( a_t(k) - C(k) ),  C(u) = sum_{j<u} emit(t, j),
    a_t(k) = alpha(t-1, k) + blank(t-1, k)
Autograd handles the backward pass; memory beyond the joint logits is O(B*T*U).
"""
import torch


def rnnt_log_probs(logits, labels, blank):
    """logits (B,T,U+1,V) any float dtype -> (blank_lp (B,T,U+1), emit_lp (B,T,U)) in float32."""
    lse = torch.logsumexp(logits.float(), dim=-1)
    blank_lp = logits[..., blank].float() - lse
    B, T, U1, _ = logits.shape
    idx = labels[:, None, :, None].expand(B, T, U1 - 1, 1)
    emit_lp = logits[:, :, :U1 - 1, :].gather(-1, idx).squeeze(-1).float() - lse[:, :, :U1 - 1]
    return blank_lp, emit_lp


def rnnt_loss(logits, labels, logit_lengths, label_lengths, blank, reduction='none'):
    """Same contract as torchaudio.functional.rnnt_loss(reduction=...) with fused log-softmax."""
    blank_lp, emit_lp = rnnt_log_probs(logits, labels.long(), blank)
    B, T, U1 = blank_lp.shape
    neg_inf = torch.finfo(torch.float32).min / 4
    zero = emit_lp.new_zeros(B, 1)
    # alpha row 0: only emissions along u
    alpha = torch.cat([zero, torch.cumsum(emit_lp[:, 0], dim=1)], dim=1)          # (B, U+1)
    t_last = (logit_lengths.long() - 1).clamp(min=0)
    u_last = label_lengths.long()
    final = alpha.new_full((B,), neg_inf)
    rows = torch.arange(B, device=logits.device)
    hit = t_last == 0
    if hit.any():
        final = torch.where(hit, alpha[rows, u_last] + blank_lp[rows, 0, u_last], final)
    for t in range(1, T):
        a = alpha + blank_lp[:, t - 1]                                               # (B, U+1)
        C = torch.cat([zero, torch.cumsum(emit_lp[:, t], dim=1)], dim=1)             # (B, U+1)
        alpha = C + torch.logcumsumexp(a - C, dim=1)
        hit = t_last == t
        if hit.any():
            final = torch.where(hit, alpha[rows, u_last] + blank_lp[rows, t, u_last], final)
    losses = -final
    if reduction == 'none':
        return losses
    if reduction == 'sum':
        return losses.sum()
    if reduction == 'mean':
        return (losses / label_lengths.float()).mean()
    raise ValueError(reduction)


if __name__ == '__main__':   # tiny correctness check against torchaudio (when available)
    torch.manual_seed(0)
    B, T, U, V = 3, 7, 4, 6
    logits = torch.randn(B, T, U + 1, V, requires_grad=True)
    labels = torch.randint(1, V, (B, U))
    tl = torch.tensor([7, 5, 3])
    ul = torch.tensor([4, 2, 1])
    ours = rnnt_loss(logits, labels, tl, ul, blank=0)
    g1, = torch.autograd.grad(ours.sum(), logits)
    print('ours ', ours.detach().numpy())
    try:
        import torchaudio
        ref = torchaudio.functional.rnnt_loss(logits, labels.int(), tl.int(), ul.int(), blank=0, reduction='none')
        g2, = torch.autograd.grad(ref.sum(), logits)
        print('torchaudio', ref.detach().numpy())
        print('max |dloss|', float((ours - ref).abs().max()), ' max |dgrad|', float((g1 - g2).abs().max()))
    except ImportError:
        pass
