import torch

from tglab.data import mask_tokens
from tglab.models import MiniBERT, ModelConfig


def test_minibert_learns_a_bidirectional_task():
    """Palindromes: token i equals token T-1-i, so a masked token is predictable
    only from context on the *other* side. A causal model could not solve the
    first half; the MLM must use bidirectional attention."""
    torch.manual_seed(0)
    V, T = 40, 16
    m = MiniBERT(ModelConfig(vocab_size=V + 2, block_size=T, n_layer=2, n_head=2, n_embd=64))
    opt = torch.optim.AdamW(m.parameters(), 3e-3)
    g = torch.Generator().manual_seed(0)
    for _ in range(400):
        h = torch.randint(0, V, (64, T // 2))
        x = torch.cat([h, h.flip(1)], 1)
        inp, lab = mask_tokens(x, V, V, [V, V + 1], g, mask_prob=0.15)
        _, loss = m(inp, lab)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 1.0  # chance level is ln(40) = 3.7
