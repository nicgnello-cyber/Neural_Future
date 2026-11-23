"""La scuola: teach a small transformer arithmetic the way people learn it, then examine it on numbers far longer
than anything it practised.

Two ingredients, each with its own ablation:
  * squared paper (--abacus): every digit knows its column (units = 1, tens = 2, ...), instead of its absolute
    position in the sentence. Training adds a random column offset so that high columns are practised too.
  * the written method (--trace): the student does not just write the answer; it writes every step of the column
    method, one column at a time: digit of a, digit of b, carry in, digit written, carry out. Every step is
    checked (the loss covers every box). As on a school worksheet, each position knows which box comes next.
Lessons: one- and two-digit sums first, then up to --train-len digits. Exam: 1 to --exam-len digits, never seen.

Run from the project root:  python -m experiments.school --output runs/school/add
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from neurosleep.model import Block

PLUS, EQ, SEP, END, PAD, BOS = 10, 11, 12, 13, 14, 15
VOCAB = 16
NONE, A, B, X, Y, CIN, S, COUT, ANS = range(9)
ROLES = 9


def digits(n):
    return [int(c) for c in str(n)]


def worksheet(a, b, trace):
    """Tokens, roles and columns of "a+b=" followed by the written column method (or the reversed answer)."""
    tok, role, col = [BOS], [NONE], [0]
    for operand, r in ((a, A), (b, B)):
        ds = digits(operand)
        tok += ds
        role += [r] * len(ds)
        col += list(range(len(ds), 0, -1))  # written most significant first; column 1 = units
        tok.append(PLUS if r == A else EQ)
        role.append(NONE)
        col.append(0)
    start = len(tok)
    da, db = digits(a)[::-1], digits(b)[::-1]
    if trace:
        carry = 0
        for k in range(1, max(len(da), len(db)) + 1):
            x, y = (da[k - 1] if k <= len(da) else 0), (db[k - 1] if k <= len(db) else 0)
            s, out = (x + y + carry) % 10, (x + y + carry) // 10
            tok += [x, y, carry, s, out, SEP]
            role += [X, Y, CIN, S, COUT, NONE]
            col += [k] * 6
            carry = out
    else:
        ans = digits(a + b)[::-1]  # least significant first, the order of the column method
        tok += ans
        role += [ANS] * len(ans)
        col += list(range(1, len(ans) + 1))
    tok.append(END)
    role.append(NONE)
    col.append(0)
    return tok, role, col, start


def read_answer(tok, trace):
    """What the student wrote, as a number (used to double-check the exam)."""
    body = tok[tok.index(EQ) + 1:tok.index(END)]
    if trace:
        cols = [body[i:i + 6] for i in range(0, len(body), 6)]
        out = "".join(str(c[3]) for c in cols)[::-1]
        return int(("1" if cols[-1][4] else "") + out)
    return int("".join(map(str, body))[::-1])


def batch(problems, args, offsets, device):
    """Padded tensors: inputs carry the token, its box and column, and the box and column that come next."""
    rows = [worksheet(a, b, args.trace) for a, b in problems]
    n = max(len(r[0]) for r in rows)
    shape = (len(rows), n)
    tok = torch.full(shape, PAD)
    role, col = torch.zeros(shape, dtype=torch.long), torch.zeros(shape, dtype=torch.long)
    learn = torch.zeros(shape, dtype=torch.bool)
    for i, ((t, r, c, start), off) in enumerate(zip(rows, offsets)):
        tok[i, :len(t)] = torch.tensor(t)
        role[i, :len(r)] = torch.tensor(r)
        col[i, :len(c)] = torch.tensor([v + off if v else 0 for v in c])
        learn[i, start:len(t)] = True  # every box after "=" is checked, the END included
    x = dict(tok=tok[:, :-1], role=role[:, :-1], col=col[:, :-1], next_role=role[:, 1:], next_col=col[:, 1:])
    y = tok[:, 1:].clone()
    y[~learn[:, 1:]] = -100
    return {k: v.to(device) for k, v in x.items()}, y.to(device)


class RulerBlock(Block):
    """A transformer block whose attention can be steered by an additive (batch*heads, T, T) mask."""

    def forward(self, x, mask):
        h = self.n1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.fc2(self.act(self.fc1(self.n2(x))))


class Student(torch.nn.Module):
    def __init__(self, args):
        super().__init__()
        w = args.width
        self.abacus = args.abacus
        self.tok, self.role, self.next_role = (torch.nn.Embedding(VOCAB, w), torch.nn.Embedding(ROLES, w),
                                               torch.nn.Embedding(ROLES, w))
        self.col, self.next_col = torch.nn.Embedding(args.columns, w), torch.nn.Embedding(args.columns, w)
        self.pos = torch.nn.Embedding(args.max_len, w)
        self.ruler, self.heads = args.ruler, args.heads
        self.blocks = torch.nn.ModuleList([RulerBlock(w, args.heads) for _ in range(args.depth)])
        # The ruler: per layer and head, a learned push towards boxes of the same column as the one being written,
        # and towards the previous column (where the carry comes from). An equality test, the same for every column.
        self.same = torch.nn.Parameter(torch.full((args.depth, args.heads), 2.0))
        self.prev = torch.nn.Parameter(torch.full((args.depth, args.heads), 2.0))
        self.norm = torch.nn.LayerNorm(w)
        self.head = torch.nn.Linear(w, VOCAB, bias=False)
        for e in (self.tok, self.role, self.next_role, self.col, self.next_col, self.pos):
            torch.nn.init.normal_(e.weight, std=0.02)

    def forward(self, tok, role, col, next_role, next_col):
        h = self.tok(tok) + self.role(role) + self.next_role(next_role)
        if self.abacus:  # squared paper: the column of this box and of the next one
            h = h + self.col(col) + self.next_col(next_col)
        else:  # the usual absolute position in the sentence
            h = h + self.pos(torch.arange(tok.shape[1], device=tok.device))[None]
        n = tok.shape[1]
        causal = torch.zeros(n, n, device=tok.device).masked_fill(
            torch.ones(n, n, dtype=torch.bool, device=tok.device).triu(1), float("-inf"))
        if self.ruler:
            has = (col > 0)[:, None, :]
            same = ((next_col[:, :, None] == col[:, None, :]) & has).float()
            prev = ((next_col[:, :, None] - 1 == col[:, None, :]) & has).float()
        for i, block in enumerate(self.blocks):
            mask = causal.expand(tok.shape[0] * self.heads, n, n)
            if self.ruler:
                bias = (same[:, None] * self.same[i][None, :, None, None]
                        + prev[:, None] * self.prev[i][None, :, None, None])
                mask = mask + bias.reshape(-1, n, n)
            h = block(h, mask)
        return self.head(self.norm(h))


def draw(length, gen):
    """A number with exactly `length` digits, digit by digit (10**20 does not fit a 64-bit integer)."""
    ds = torch.randint(0, 10, (length,), generator=gen).tolist()
    if length > 1:
        ds[0] = int(torch.randint(1, 10, (1,), generator=gen))
    return int("".join(map(str, ds)))


def lesson(step, args, gen):
    """Problems for this step: lengths up to 2 for the first fifth of the course, then up to train_len."""
    top = 2 if step < args.steps // 5 else args.train_len
    lens = torch.randint(1, top + 1, (args.batch, 2), generator=gen).tolist()
    problems = [(draw(la, gen), draw(lb, gen)) for la, lb in lens]
    offsets = (torch.randint(0, args.max_offset + 1, (args.batch,), generator=gen).tolist()
               if args.abacus else [0] * args.batch)
    return problems, offsets


@torch.no_grad()
def exam(model, args, gen):
    """Exact score per length (both operands that long): every box right = the greedy answer is right."""
    model.eval()
    out = {}
    for length in range(1, args.exam_len + 1):
        problems = [(draw(length, gen), draw(length, gen)) for _ in range(args.exam_size)]
        x, y = batch(problems, args, [0] * len(problems), args.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"):
            pred = model(**x).argmax(-1)
        out[length] = float(((pred == y) | (y == -100)).all(1).float().mean())
    model.train()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--output", required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-trace", dest="trace", action="store_false")
    p.add_argument("--no-abacus", dest="abacus", action="store_false")
    p.add_argument("--ruler", action="store_true", help="attention pushed towards the same and previous column")
    for key, default in (("seed", 1), ("steps", 4000), ("batch", 128), ("width", 128), ("depth", 4), ("heads", 4),
                         ("train-len", 5), ("exam-len", 20), ("exam-size", 200), ("max-offset", 20),
                         ("columns", 64), ("max-len", 200), ("warmup", 100)):
        p.add_argument("--" + key, type=int, default=default)
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    model = Student(args).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    start, log = time.perf_counter(), []
    for step in range(1, args.steps + 1):
        for group in opt.param_groups:
            group["lr"] = args.lr * min(1, step / args.warmup) * (0.1 + 0.45 * (1 + math.cos(math.pi * step / args.steps)))
        problems, offsets = lesson(step, args, gen)
        x, y = batch(problems, args, offsets, args.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"):
            logits = model(**x).float()
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % (args.steps // 4) == 0:
            scores = exam(model, args, torch.Generator().manual_seed(12345))
            log.append(dict(step=step, loss=float(loss), exam=scores, seconds=time.perf_counter() - start))
            print(f"step {step} loss {float(loss):.4f} exam " + " ".join(f"{k}:{v:.2f}" for k, v in scores.items()),
                  flush=True)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "student.pt")
    (out / "school.json").write_text(json.dumps(dict(args=vars(args), log=log,
                                                     parameters=sum(p.numel() for p in model.parameters())),
                                                indent=2))


if __name__ == "__main__":
    main()
