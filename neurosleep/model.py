"""Small decoder-only Transformer with accessible MLP neurons for recycling."""
import math
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

VOCAB = "0123456789mM,="
VOCAB_SIZE = len(VOCAB)


def encode(prompts):
    return torch.tensor([[VOCAB.index(ch) for ch in prompt] for prompt in prompts], dtype=torch.long)


class Block(nn.Module):
    def __init__(self, width, heads, ff_mult=4):
        super().__init__()
        self.n1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.n2 = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width * ff_mult)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(width * ff_mult, width)

    def forward(self, x):
        h = self.n1(x)
        n = h.shape[1]
        causal = torch.ones(n, n, dtype=torch.bool, device=x.device).triu(1)
        x = x + self.attn(h, h, h, attn_mask=causal, need_weights=False)[0]
        x = x + self.fc2(self.act(self.fc1(self.n2(x))))
        return x


class TinyTransformer(nn.Module):
    def __init__(self, width=64, depth=2, heads=4, max_seq=32, vocab_size=VOCAB_SIZE):
        super().__init__()
        assert width % heads == 0
        self.token = nn.Embedding(vocab_size, width)
        self.pos = nn.Embedding(max_seq, width)
        self.blocks = nn.ModuleList([Block(width, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab_size, bias=False)
        self.head.weight = self.token.weight

    def forward(self, x, *, all_positions=False, checkpoint_blocks=False):
        n = x.shape[1]
        if n > self.pos.num_embeddings:
            raise ValueError("Prompt longer than configured context window")
        h = self.token(x) + self.pos(torch.arange(n, device=x.device))[None, :, :]
        for block in self.blocks:
            if checkpoint_blocks and self.training and torch.is_grad_enabled():
                h = checkpoint(block, h, use_reentrant=False)
            else:
                h = block(h)
        return self.head(self.norm(h if all_positions else h[:, -1]))


@torch.no_grad()
def relative_activity(model, probe):
    """Mean absolute post-GELU activation relative to each block's mean."""
    stats = [None] * len(model.blocks)
    hooks = []
    for i, block in enumerate(model.blocks):
        def monitor(_module, _inp, out, i=i):
            # Discard padding when probing variable-length text.
            active = out.detach() if mask is None else out.detach()[mask]
            total = active.float().abs().reshape(-1, out.shape[-1]).sum(0)
            stats[i] = total if stats[i] is None else stats[i] + total
        hooks.append(block.act.register_forward_hook(monitor))
    was_training = model.training
    model.eval()
    try:
        batches = [probe] if isinstance(probe, torch.Tensor) else probe
        for batch in batches:
            x, mask = batch if isinstance(batch, tuple) else (batch, None)
            model(x)
    finally:
        for hook in hooks:
            hook.remove()
        model.train(was_training)
    return [avg / avg.mean().clamp_min(1e-8) if avg is not None else None for avg in stats]


@torch.no_grad()
def recycle_dormant(model, probe, threshold=0.025, max_fraction=0.05, mode="targeted"):
    """ReDo-inspired reset for MLP neurons: fresh incoming, zero outgoing."""
    if mode == "none" or threshold <= 0 or max_fraction <= 0:
        return {"recycled": 0, "fractions": [], "below_threshold": []}
    if mode not in ("targeted", "random", "measure") or not 0 <= max_fraction <= 1:
        raise ValueError("Invalid recycle mode or fraction")
    stats = relative_activity(model, probe)
    total = 0
    fractions = []
    below = []
    for block, scores in zip(model.blocks, stats):
        if scores is None:
            fractions.append(0.0)
            continue
        choices = (scores < threshold).nonzero().flatten()
        below.append(len(choices) / len(scores))
        if mode == "measure":
            fractions.append(0.0)
            continue
        limit = int(max_fraction * scores.numel())
        if len(choices) > limit:
            choices = choices[torch.argsort(scores[choices])[:limit]]
        count = len(choices)
        if mode == "random":
            choices = torch.randperm(len(scores), device=scores.device)[:count]
        fractions.append(count / len(scores))
        if not count:
            continue
        # Match torch Linear's default initialisation distribution.
        fan_in = block.fc1.in_features
        bound = 1.0 / math.sqrt(fan_in)
        block.fc1.weight[choices] = torch.empty_like(block.fc1.weight[choices]).uniform_(-bound, bound)
        if block.fc1.bias is not None:
            block.fc1.bias[choices] = torch.empty_like(block.fc1.bias[choices]).uniform_(-bound, bound)
        block.fc2.weight[:, choices] = 0
        total += count
    return {"recycled": total, "fractions": fractions, "below_threshold": below}


@torch.no_grad()
def resize_mlp(model, hidden):
    """Preserve shared units. Newly added units have zero outgoing weights."""
    for block in model.blocks:
        old_in, old_out = block.fc1, block.fc2
        if hidden == old_in.out_features:
            continue
        options = dict(device=old_in.weight.device, dtype=old_in.weight.dtype)
        incoming = nn.Linear(old_in.in_features, hidden, **options)
        outgoing = nn.Linear(hidden, old_out.out_features, **options)
        shared = min(hidden, old_in.out_features)
        incoming.weight[:shared].copy_(old_in.weight[:shared])
        incoming.bias[:shared].copy_(old_in.bias[:shared])
        outgoing.weight[:, :shared].copy_(old_out.weight[:, :shared])
        outgoing.weight[:, shared:].zero_()
        outgoing.bias.copy_(old_out.bias)
        block.fc1, block.fc2 = incoming, outgoing
