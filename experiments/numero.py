"""What is a number: a plain transformer learns number and counting from examples, and nothing else.

The network sees only sequences of symbols: a question and its answer. Python is the teacher (it writes the
examples) and the examiner (it checks the answers); it never helps at exam time: the network writes the whole
answer on its own, greedily. The architecture is generic: a causal transformer with no position code at all (NoPE;
the causal mask alone lets it tell positions apart), so nothing in it is built for numbers.

Ten questions share one network, so that they have to share one idea of number:
  count        ●●●●●●● =  7              (with --aloud, touch and say: ● 1 ● 2 ... ● 7)
  show         13 =  ●●●●●●●●●●●●●        (with --aloud, the same touch and say, stopping at 13)
  next / prev  399 =  400 / 400 = 399     and the number after a row: ●●●●● = 6
  compare      ●●●● , ●●●●●● =  <       with digits (1003 , 998 = >), a row against a number (●●●● , 7 = <),
                                          and both at once (7 ●●●●●●● , 3 ●●● = >)
  match        7 ●●●●●● =  no            does the name say the quantity? (near misses: it must really count)

The exam of understanding (no help, never-seen sizes):
  * longer: rows of objects longer than any studied, numbers with more digits;
  * coherence: comparing two rows and comparing their numbers must give the same verdict; showing n objects and
    counting them back must give n;
  * inside: a linear probe reads the number from the network's state; trained on rows of objects it must also read
    it on digits (one idea of number, not two). The untrained network is the control.

Run from the project root:  python -m experiments.numero --output runs/numero/base
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

OBJ, SEP, EQ, END, PAD, LT, SAME, GT, COUNT, SHOW, NEXT, PREV, CMP, MATCH, YES, NO = range(10, 26)
VOCAB = 26
TASKS = ("count", "show", "next", "prev", "cmp_objects", "cmp_digits", "cmp_mixed", "cmp_both", "next_objects",
         "match", "count_on", "show_on")
OBJECT_TASKS = {"count", "show", "cmp_objects", "cmp_mixed", "cmp_both", "next_objects", "match"}


def digits(n):
    return [int(c) for c in str(n)]


def touch_and_say(n, start=0):
    """Counting aloud as a child does: touch an object, say its number. ● 1 ● 2 ... ● n; from a start s:
    ● s+1 ... ● s+n. Nothing to touch: the start itself (0 from the beginning)."""
    return [t for k in range(start + 1, start + n + 1) for t in [OBJ] + digits(k)] if n else digits(start)


def example(task, a, b=0, aloud=False):
    """(question, answer) token lists; the question ends with "=", the answer with END. With aloud, count and
    show answer the same way (touch and say): count stops when the objects run out, show when n is said; and a
    question that needs the name of a row first counts the row aloud (as a person would), then answers."""
    first = (lambda n: touch_and_say(n) + [SEP]) if aloud else (lambda n: [])  # count the row, then answer
    if task == "count":
        return [COUNT] + [OBJ] * a + [EQ], (touch_and_say(a) if aloud else digits(a)) + [END]
    if task == "count_on":  # count on from a: the start changes every time, so no rhyme can be learned by heart
        return [COUNT] + digits(a) + [SEP] + [OBJ] * b + [EQ], (touch_and_say(b, a) if aloud else digits(a + b)) + [END]
    if task == "show":
        return [SHOW] + digits(a) + [EQ], (touch_and_say(a) if aloud and a else [OBJ] * a) + [END]
    if task == "show_on":  # show from a up to b: stop when b is said, whatever the start
        return [SHOW] + digits(a) + [SEP] + digits(b) + [EQ], (
            touch_and_say(b - a, a) if aloud and b > a else [OBJ] * (b - a)) + [END]
    if task == "next":
        return [NEXT] + digits(a) + [EQ], digits(a + 1) + [END]
    if task == "next_objects":  # the number after a row: the quantity and the names must meet
        return [NEXT] + [OBJ] * a + [EQ], first(a) + digits(a + 1) + [END]
    if task == "prev":
        return [PREV] + digits(a) + [EQ], digits(a - 1) + [END]
    if task == "match":  # does the name say the quantity? It cannot be answered without binding the two
        return [MATCH] + digits(a) + [OBJ] * b + [EQ], first(b) + [YES if a == b else NO, END]
    verdict = [LT if a < b else SAME if a == b else GT, END]
    if task == "cmp_both":  # both ways of saying each number, side by side: 7 ●●●●●●● , 3 ●●●
        return [CMP] + digits(a) + [OBJ] * a + [SEP] + digits(b) + [OBJ] * b + [EQ], verdict
    if task == "cmp_objects":
        return [CMP] + [OBJ] * a + [SEP] + [OBJ] * b + [EQ], verdict
    if task == "cmp_mixed":  # a row against a written number; which side is which alternates
        row_first = (a + b) % 2 == 0
        left, right = ([OBJ] * a, digits(b)) if row_first else (digits(a), [OBJ] * b)
        return [CMP] + left + [SEP] + right + [EQ], first(a if row_first else b) + verdict
    return [CMP] + digits(a) + [SEP] + digits(b) + [EQ], verdict


def verdict_of(answer):
    """The final verdict of an answer (after any counting aloud)."""
    return answer[-2] if len(answer) >= 2 and answer[-1] == END else None


def number(rng, lo, hi):
    """A number with lo..hi digits."""
    k = rng.randint(lo, hi)
    return rng.randrange(10 ** (k - 1) if k > 1 else 0, 10 ** k)


def draw(task, rng, counts, sizes):
    """The numbers of one exercise: rows of objects in counts = (lo, hi), written numbers with sizes = (lo, hi)
    digits. A quarter of next/prev cross a carry (399 -> 400), a third of comparisons are equal."""
    if task == "count_on":  # a written start, a row of objects
        return number(rng, *sizes), rng.randint(*counts)
    if task == "show_on":  # a written start, and an end a row away
        a = number(rng, *sizes)
        return a, a + rng.randint(*counts)
    pick = (lambda: rng.randint(*counts)) if task in OBJECT_TASKS else (lambda: number(rng, *sizes))
    a = pick()
    if task in ("next", "prev") and rng.random() < 0.25:
        s = str(a)
        j = rng.randint(1, len(s))
        a = int(s[:len(s) - j] + "9" * j) + (task == "prev")
    if task == "prev" and a == 0:
        a = 1
    if task == "match":  # half true; the false ones are near misses, so the rows must really be counted
        return a, a if rng.random() < 0.5 else max(0, a + rng.choice((-2, -1, 1, 2)))
    b = a if rng.random() < 0.3 else pick()
    return a, b


def lesson(rng, n, counts, sizes, aloud, tasks=TASKS):
    return [example(t, *draw(t, rng, counts, sizes), aloud=aloud) for t in rng.choices(tasks, k=n)]


def batch(pairs, device):
    """Inputs and targets: only the answer is learned (the question is given)."""
    n = max(len(q) + len(a) for q, a in pairs)
    x = torch.full((len(pairs), n), PAD)
    y = torch.full((len(pairs), n), -100)
    for i, (q, a) in enumerate(pairs):
        x[i, :len(q) + len(a)] = torch.tensor(q + a)
        y[i, len(q) - 1:len(q) - 1 + len(a)] = torch.tensor(a)
    return x.to(device), y.to(device)


class Block(torch.nn.Module):
    """A pre-norm causal transformer block: attention, then a GELU MLP four times wider."""

    def __init__(self, width, heads):
        super().__init__()
        self.n1, self.n2 = torch.nn.LayerNorm(width), torch.nn.LayerNorm(width)
        self.attn = torch.nn.MultiheadAttention(width, heads, batch_first=True)
        self.fc1, self.act, self.fc2 = torch.nn.Linear(width, 4 * width), torch.nn.GELU(), torch.nn.Linear(4 * width,
                                                                                                         width)

    def forward(self, x):
        h = self.n1(x)
        n = h.shape[1]
        causal = torch.ones(n, n, dtype=torch.bool, device=x.device).triu(1)
        x = x + self.attn(h, h, h, attn_mask=causal, need_weights=False)[0]
        return x + self.fc2(self.act(self.fc1(self.n2(x))))


def rope(t):
    """Rotary positions on (batch, heads, length, dim): attention then depends on how far apart two tokens are."""
    half = t.shape[-1] // 2
    freq = 10000 ** (-torch.arange(half, device=t.device, dtype=torch.float) / half)
    angle = torch.arange(t.shape[2], device=t.device, dtype=torch.float)[:, None] * freq[None]
    cos, sin = angle.cos(), angle.sin()
    a, b = t[..., :half].float(), t[..., half:].float()
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1).to(t.dtype)


class RopeBlock(torch.nn.Module):
    """The same block as neurosleep.model.Block, with rotary (relative) positions in the attention."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = torch.nn.LayerNorm(width), torch.nn.LayerNorm(width)
        self.qkv, self.proj = torch.nn.Linear(width, 3 * width), torch.nn.Linear(width, width)
        self.fc1, self.act, self.fc2 = torch.nn.Linear(width, 4 * width), torch.nn.GELU(), torch.nn.Linear(4 * width,
                                                                                                         width)

    def forward(self, x):
        b, n, w = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(rope(q), rope(k), v, is_causal=True)
        x = x + self.proj(h.transpose(1, 2).reshape(b, n, w))
        return x + self.fc2(self.act(self.fc1(self.n2(x))))


class WindowBlock(Block):
    """The same block, with half of the heads local: they see only the last `window` symbols. Every position then
    looks at a neighbourhood of the same size, however long the sequence (as in sliding-window transformers); the
    other heads still see everything (to find, say, the number asked for in the question)."""

    def __init__(self, width, heads, window):
        super().__init__(width, heads)
        self.heads, self.window = heads, window

    def forward(self, x):
        h = self.n1(x)
        n = h.shape[1]
        i = torch.arange(n, device=x.device)
        future = i[None, :] > i[:, None]
        far = future | (i[:, None] - i[None, :] >= self.window)
        local = self.heads // 2
        mask = torch.stack([far] * local + [future] * (self.heads - local))  # (heads, n, n)
        mask = mask[None].expand(x.shape[0], -1, -1, -1).reshape(-1, n, n)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.fc2(self.act(self.fc1(self.n2(x))))


class Net(torch.nn.Module):
    """A plain causal transformer. pos="none": no position code (NoPE); "rope": rotary relative positions;
    "learned": the usual learned absolute positions."""

    def __init__(self, width=128, depth=4, heads=4, pos="none", max_len=512, loops=1, recurrent=False, window=0):
        super().__init__()
        self.loops = loops  # the same blocks applied loops times (a looped transformer: same weights, more steps)
        # A recurrent layer under the attention: a running state updated at every symbol, which can keep exact
        # counts over any length (attention can only estimate them by how thinly it is spread).
        self.rnn = torch.nn.LSTM(width, width, batch_first=True) if recurrent else None
        self.tok = torch.nn.Embedding(VOCAB, width)
        self.pos = torch.nn.Embedding(max_len, width) if pos == "learned" else None
        make = (lambda: WindowBlock(width, heads, window)) if window else (
            lambda: (RopeBlock if pos == "rope" else Block)(width, heads))
        self.blocks = torch.nn.ModuleList([make() for _ in range(depth)])
        self.norm = torch.nn.LayerNorm(width)
        self.head = torch.nn.Linear(width, VOCAB, bias=False)

    def forward(self, x, states=False):
        h = self.tok(x)
        if self.pos is not None:
            h = h + self.pos(torch.arange(x.shape[1], device=x.device))[None]
        if self.rnn is not None:
            with torch.autocast("cuda", enabled=False):  # the LSTM runs in full precision
                h = h + self.rnn(h.float())[0].to(h.dtype)
        inside = []
        for _ in range(self.loops):
            for block in self.blocks:
                h = block(h)
                inside.append(h)
        out = self.head(self.norm(h))
        return (out, inside) if states else out


def by_length(questions, chunk=50):
    """Indices of questions of equal length, at most `chunk` together (a small GPU runs out of memory otherwise)."""
    groups = {}
    for i, q in enumerate(questions):
        groups.setdefault(len(q), []).append(i)
    return [(n, idx[k:k + chunk]) for n, idx in groups.items() for k in range(0, len(idx), chunk)]


@torch.no_grad()
def generate(model, questions, device, max_new):
    """The network's own answers, greedily, with no help (questions of equal length run together, unpadded)."""
    was = model.training
    model.eval()
    out = [None] * len(questions)
    for _, idx in by_length(questions):
        x = torch.tensor([questions[i] for i in idx], device=device)
        answers, done = [[] for _ in idx], torch.zeros(len(idx), dtype=torch.bool, device=device)
        for _ in range(max_new):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                nxt = model(x)[:, -1].argmax(-1)
            x = torch.cat([x, nxt[:, None]], 1)
            for j, t in enumerate(nxt.tolist()):
                if not done[j]:
                    answers[j].append(t)
            done |= nxt == END
            if done.all():
                break
        for j, i in enumerate(idx):
            out[i] = answers[j]
    model.train(was)
    return out


def score(model, pairs, device):
    got = generate(model, [q for q, _ in pairs], device, max(len(a) for _, a in pairs) + 2)
    return sum(g == a for g, (_, a) in zip(got, pairs)) / len(pairs), got


def exam(model, args, rng, device):
    """Exact answers per task, on sizes studied and on larger ones never seen."""
    out = {}
    longer = ((args.count + 1, 2 * args.count), (args.digits + 1, args.digits + 3))
    for name, (counts, sizes) in (("seen", ((0, args.count), (1, args.digits))), ("longer", longer)):
        for task in TASKS:
            pairs = [example(task, *draw(task, rng, counts, sizes), aloud=args.aloud) for _ in range(args.exam_size)]
            out[f"{name} {task}"] = score(model, pairs, device)[0]
    return out


def said(answer):
    """The number at the end of an answer (the last one said, when counting aloud), or None."""
    tail = answer[:-1] if answer and answer[-1] == END else answer
    if OBJ in tail:
        tail = tail[len(tail) - tail[::-1].index(OBJ):]
    return int("".join(map(str, tail))) if tail and all(t < 10 for t in tail) else None


def objects(answer):
    """The objects shown in an answer (counting aloud or not), or None if it is not a well-formed showing."""
    if not answer or answer[-1] != END:
        return None
    body = answer[:-1]
    if body == [0]:
        return []
    return [OBJ] * body.count(OBJ) if all(t == OBJ or t < 10 for t in body) else None


def coherence(model, args, rng, device):
    """Do the questions agree with each other? Same verdict for two rows, for their numbers and for a row against
    a number; show then count gives back the number. On studied sizes and on larger ones only (never seen)."""
    out = {}
    for name, (lo, hi) in (("seen", (0, args.count)), ("longer", (args.count + 1, 2 * args.count))):
        ab = [(rng.randint(lo, hi), rng.randint(lo, hi)) for _ in range(args.exam_size)]
        verdicts = [[verdict_of(v) for v in generate(model, [example(task, a, b)[0] for a, b in ab], device,
                                                     3 * hi + 5)]
                    for task in ("cmp_objects", "cmp_digits", "cmp_mixed")]
        out[f"{name} compare agree"] = sum(o == w == m is not None for o, w, m in zip(*verdicts)) / len(ab)
        ns = [rng.randint(lo, hi) for _ in range(args.exam_size)]
        shown = generate(model, [example("show", n)[0] for n in ns], device, 3 * hi + 3)
        rows = [objects(s) for s in shown]
        back = iter(generate(model, [[COUNT] + r + [EQ] for r in rows if r is not None], device, 3 * hi + 3))
        out[f"{name} show then count"] = sum(r is not None and said(next(back)) == n
                                             for r, n in zip(rows, ns)) / len(ns)
    return out


@torch.no_grad()
def states_at_eq(model, questions, device):
    """Per layer, the state at the "=" that ends each question."""
    was = model.training
    model.eval()
    out = [None] * len(questions)
    for _, idx in by_length(questions):
        x = torch.tensor([questions[i] for i in idx], device=device)
        _, inside = model(x, states=True)
        for j, i in enumerate(idx):
            out[i] = torch.stack([h[j, -1].float() for h in inside])
    model.train(was)
    return torch.stack(out)  # (questions, layers, width)


def ridge(h, y, lam=1e-2):
    h = torch.cat([h, torch.ones(len(h), 1, device=h.device)], 1)
    return torch.linalg.solve(h.T @ h + lam * torch.eye(h.shape[1], device=h.device), h.T @ y)


def r2(w, h, y):
    pred = torch.cat([h, torch.ones(len(h), 1, device=h.device)], 1) @ w
    return float(1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def probes(model, args, device):
    """Can a straight line read the number from the state at "="? Trained on even numbers, tested on odd ones;
    within rows of objects, within digits, and across: trained on objects, read on digits (and back)."""
    ns = list(range(0, 2 * args.count + 1))
    rows = states_at_eq(model, [example("count", n)[0] for n in ns], device)
    names = states_at_eq(model, [example("show", n)[0] for n in ns], device)
    y = torch.tensor(ns, dtype=torch.float, device=rows.device)
    even, odd = y.long() % 2 == 0, y.long() % 2 == 1
    out = {}
    for layer in range(rows.shape[1]):
        r, w = rows[:, layer], names[:, layer]
        out[f"layer {layer + 1}"] = dict(
            objects=r2(ridge(r[even], y[even]), r[odd], y[odd]),
            digits=r2(ridge(w[even], y[even]), w[odd], y[odd]),
            objects_to_digits=r2(ridge(r[even], y[even]), w[odd], y[odd]),
            digits_to_objects=r2(ridge(w[even], y[even]), r[odd], y[odd]))
    return out


def report(model, args, rng, device):
    return dict(exam=exam(model, args, rng, device), coherence=coherence(model, args, rng, device),
                probes=probes(model, args, device))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--output", required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--pos", choices=["none", "rope", "learned"], default="none")
    p.add_argument("--aloud", action="store_true", help="count aloud: touch and say, ● 1 ● 2 ... ● n")
    p.add_argument("--recurrent", action="store_true", help="a recurrent (LSTM) layer under the attention")
    for key, default in (("seed", 1), ("steps", 4000), ("batch", 256), ("width", 128), ("depth", 4), ("heads", 4),
                         ("loops", 1), ("window", 0),
                         ("count", 20), ("digits", 3), ("exam-size", 200), ("warmup", 200)):
        p.add_argument("--" + key, type=int, default=default)
    p.add_argument("--lr", type=float, default=5e-4)
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = Net(args.width, args.depth, args.heads, args.pos, loops=args.loops, recurrent=args.recurrent,
                window=args.window).to(args.device)
    log = dict(args=vars(args), parameters=sum(p.numel() for p in model.parameters()), curve=[])
    print(f"{log['parameters']} parameters", flush=True)
    # The control is the same network before learning anything: only its probes say something (its exams are 0,
    # and an untrained network never says END, so examining it is slow).
    log["untrained"] = dict(probes=probes(model, args, args.device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        progress = step / args.steps
        for group in opt.param_groups:
            group["lr"] = args.lr * min(1, step / args.warmup) * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))
        x, y = batch(lesson(rng, args.batch, (0, args.count), (1, args.digits), args.aloud), args.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"):
            logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, VOCAB), y.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 250 == 0 or step == args.steps:
            log["curve"].append(dict(step=step, loss=float(loss), seconds=time.perf_counter() - start))
            print(f"step {step}: loss {float(loss):.4f} ({time.perf_counter() - start:.0f}s)", flush=True)
    log["trained"] = report(model, args, random.Random(99), args.device)
    for key, v in log["trained"]["exam"].items():
        print(f"exam {key}: {v:.3f}", flush=True)
    for key, v in log["trained"]["coherence"].items():
        print(f"coherence {key}: {v:.3f}", flush=True)
    for layer, v in log["trained"]["probes"].items():
        before = log["untrained"]["probes"][layer]["objects_to_digits"]
        print(f"probe {layer}: " + " ".join(f"{k} {x:.2f}" for k, x in v.items())
              + f" (untrained objects_to_digits {before:.2f})", flush=True)
    (out / "numero.json").write_text(json.dumps(log, indent=2))
    torch.save(model.state_dict(), out / "model.pt")


if __name__ == "__main__":
    main()
