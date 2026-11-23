"""Continual arithmetic at mini scale: sequential, replay, Sleep-style dreams, recycling, seeding, joint.

Five tasks on integers written as characters, learned in order: add, sub, mul, max, mod.
Every arm of a seed starts from the same base (add) and gets the same optimizer steps and batch size.
Dreams follow "Language Models Need Sleep" (Behrouz & Mirrokni, arXiv 2606.03979), adapted to a dense
model with an exact verifier: noisy sampling (dense stand-in for random expert activation), oracle
filter, gradient-importance top-k plus random picks, binary reward gate on dev (ReST-EM style).

Run from the project root:  python -m experiments.math_mini --output runs/math-mini
Report only:                python -m experiments.math_mini --output runs/math-mini --report
Learning curve:             python -m experiments.math_mini --output runs/math-curve --curve
"""
import argparse
import copy
import json
import math
import re
import time
from contextlib import nullcontext
from pathlib import Path
from statistics import mean, stdev

import torch
import torch.nn.functional as F

from neurosleep.model import TinyTransformer, resize_mlp

BASE_CHARS = "0123456789+-*%M,="
CTX = 16


def digit_sum(n):
    return sum(map(int, str(n)))


FIVE = {
    "add": ("+", range(1000), range(1000), lambda a, b: a + b),
    "sub": ("-", range(1000), range(1000), lambda a, b: a - b if a >= b else None),
    "mul": ("*", range(1000), range(10), lambda a, b: a * b),  # 2x2 digits reached 22% in 4000 steps
    "max": ("M", range(1000), range(1000), max),
    "mod": ("%", range(1000), range(1, 10), lambda a, b: a % b),
}
# Twenty tasks to put a small model's capacity under pressure; the first five are FIVE unchanged.
TWENTY = {**FIVE,
          "min": ("A", range(1000), range(1000), min),
          "adiff": ("B", range(1000), range(1000), lambda a, b: abs(a - b)),
          "div": ("C", range(1000), range(1, 10), lambda a, b: a // b),
          "avg": ("D", range(1000), range(1000), lambda a, b: (a + b) // 2),
          "dbl": ("E", range(1000), range(1000), lambda a, b: 2 * a + b),
          "dsum": ("F", range(1000), range(1000), lambda a, b: digit_sum(a) + digit_sum(b)),
          "addw": ("G", range(1000), range(1000), lambda a, b: (a + b) % 1000),
          "shift": ("H", range(1000), range(100), lambda a, b: a + 10 * b),
          "gt": ("I", range(1000), range(1000), lambda a, b: int(a > b)),
          "odd": ("J", range(1000), range(1000), lambda a, b: a % 2 + b % 2),
          "subw": ("K", range(1000), range(1000), lambda a, b: (a - b) % 1000),
          "maxd": ("L", range(1000), range(1000), lambda a, b: max(map(int, f"{a}{b}"))),
          "tens": ("N", range(1000), range(1000), lambda a, b: a // 10 + b // 10),
          "units": ("O", range(1000), range(1000), lambda a, b: a % 100 + b % 100),
          "tri": ("P", range(1000), range(1000), lambda a, b: 3 * a + b)}
SUITES = {"five": FIVE, "twenty": TWENTY}


META_SYMBOLS = "abcdefgh"  # slots for the invented rules of experiments/baldwin.py, never used by the suites


def configure(suite, meta=False, ctx=16):
    """Select the task suite. The five-task suite keeps its original vocabulary, hence its results.
    meta=True appends the Baldwin meta-task symbols, so a network born there fits here."""
    global CHARS, BOS, EOS, PAD, VOCAB, EQ, TASKS, ORDER, SYMBOLS, CTX
    TASKS, CTX = SUITES[suite], ctx
    CHARS = (BASE_CHARS + "".join(sym for sym, *_ in TASKS.values() if sym not in BASE_CHARS)
             + (META_SYMBOLS if meta else ""))
    BOS, EOS, PAD = len(CHARS), len(CHARS) + 1, len(CHARS) + 2
    VOCAB, EQ = len(CHARS) + 3, CHARS.index("=")
    ORDER = list(TASKS)
    SYMBOLS = [CHARS.index(sym) for sym, *_ in TASKS.values()] + ([CHARS.index(c) for c in META_SYMBOLS] if meta else [])


configure("five")
# Dropped after the proto screening (runs/math-proto, 3 seeds): replay_recycle and replay_random (no gain
# over replay), dream_replay_seed (below dream_replay). Their code is in git history.
# Also dropped (runs/math-proto): dream_long (shorter wake, longer sleep: -2.4), dream_reserve and
# dream_reserve_use (reserved units inside a fixed-size model: -9.6 and -8.3 against dream).
ARMS = ("sequential", "replay", "dream", "dream_replay", "oracle", "joint", "dream_extra", "dream_grow", "dream_big",
        "dream_fix", "dream_fix_uniform", "dream_student", "dream_micro",
        "dream_wake_mix", "dream_wake_mix_cont", "oracle_wake_mix", "compose_wake_mix", "genome",
        "genome_joint", "hard_wake_mix")
DREAMING = {"dream", "dream_replay", "dream_extra", "dream_grow", "dream_big", "dream_fix", "dream_fix_uniform",
            "dream_student", "dream_micro", "dream_wake_mix", "dream_wake_mix_cont", "oracle_wake_mix",
            "compose_wake_mix", "genome", "hard_wake_mix"}
# dream_fix: dreams the dreamer got wrong are kept and corrected by the verifier (training always uses the
# true answer), no distillation towards the dreamer's own mistakes, and more dreams for the tasks the
# student is currently weakest at on dev. dream_fix_uniform: the same with old tasks weighted equally.
FIX = {"dream_fix", "dream_fix_uniform", "dream_student", "dream_micro", "dream_wake_mix", "dream_wake_mix_cont",
       "oracle_wake_mix", "compose_wake_mix", "genome", "hard_wake_mix"}
# Both build on dream_fix_uniform. dream_student: half of the dreams come from the current student, whose
# mistakes show what the wake made it forget. dream_micro: the cycle alternates `rounds` short wakes and
# sleeps (e.g. 4 x (250 + 250)) instead of one long wake then one long sleep.
STUDENT = {"dream_student"}
MICRO = {"dream_micro"}
# dream_wake_mix: dream_fix_uniform whose wake batches also carry wake_mix x batch corrected dreams of the
# old tasks, refreshed `rounds` times per wake, because old tasks are wiped within the first 250 wake steps.
WAKE_MIX = {"dream_wake_mix", "dream_wake_mix_cont", "oracle_wake_mix", "compose_wake_mix", "genome",
            "hard_wake_mix"}
# oracle_wake_mix: dream_wake_mix with the dreams replaced by uniformly random training problems and their true
# answers (same mixing, gate and budget). It tells whether the problems the model chooses to dream matter.
ORACLE_SOURCE = {"oracle", "oracle_wake_mix", "compose_wake_mix", "genome", "hard_wake_mix"}
# hard_wake_mix (needs --long): oracle_wake_mix where half of every rehearsal slot is problems LONGER than any
# training example (4 digits and up, a fixed curriculum reaching --max-len), answered by the verifier. joint only
# ever sees the 3-digit data; the test adds 4- and 5-digit problems nobody was given.
HARD = {"hard_wake_mix"}
args_ref = [None]  # the run's arguments, for hard_parts called deep inside old_parts


def long_texts(task, n, lengths, gen, avoid=()):
    """n problems of `task` whose operands have one of the given digit lengths (b keeps its own small range
    for tasks like mul, div, mod), skipping the held-out long test problems."""
    texts = []
    pick_len = lambda: lengths[int(torch.randint(len(lengths), (1,), generator=gen))]
    draw = lambda d: int(torch.randint(10 ** (d - 1) if d > 1 else 0, 10 ** d, (1,), generator=gen))
    while len(texts) < n:
        d = pick_len()
        a = draw(d)
        b = draw(d) if len(task.rb) >= 1000 else task.rb[int(torch.randint(len(task.rb), (1,), generator=gen))]
        r = task.fn(a, b)
        text = f"{task.sym}{a},{b}={str(r)[::-1]}"
        if r is None or r < 0 or (task.name, a, b) in avoid or len(text) + 2 > CTX + 1:
            continue
        texts.append(text)
    return texts


def hard_parts(names, tasks, n, args, gen):
    """n long rehearsal problems spread over `names`, lengths 4..args.level."""
    texts = []
    for i, name in enumerate(names):
        k = n // len(names) + (i < n % len(names))
        texts += long_texts(tasks[name], k, list(range(4, args.level + 1)), gen, args.long_avoid)
    return RawRows(texts, next(iter(tasks.values())).ids.device), torch.arange(len(texts))
# genome: the stored model is a genome a few times smaller than the network, and the network is always generated
# by it (the base too is trained through the genome). By day only fast weights added on top of the generated ones
# learn (the oracle_wake_mix recipe); at night half of the sleep budget compresses "generated + fast" into the
# genome alone by distillation, then the fast weights are reset. The final model is the genome-generated network.
# (A first version let the network live freely and asked the genome to chase it at night: the first night took
# dev from 97% to 0.4%, runs/math-twenty/seed-1/genome_v1.json.)
GENOME = {"genome"}
# compose_wake_mix: oracle_wake_mix where half of every rehearsal slot is invented tasks never given by anyone:
# "XY a,b=" means Y(X(a, b), b) for two tasks X, Y already met (old ones or the current one), answered exactly by
# composing their verifiers. Each learned task multiplies the tasks the model can practise (20 tasks -> 400).
COMPOSE = {"compose_wake_mix"}


class RawRows:
    """Encoded rows built on the fly (invented composite tasks), usable wherever a Task is."""

    def __init__(self, texts, device):
        table = {ord(c): i for i, c in enumerate(CHARS)}
        rows = [(chr(BOS) + t.translate(table) + chr(EOS)).ljust(CTX + 1, chr(PAD)) for t in texts]
        self.ids = torch.frombuffer(bytearray("".join(rows).encode("latin1")),
                                    dtype=torch.uint8).view(-1, CTX + 1).to(device)


def composites(names, tasks, n, gen, device):
    """n random invented tasks Y(X(a, b), b) over the given task names, with exact answers."""
    texts = []
    while len(texts) < n:
        f, g = (tasks[names[i]] for i in torch.randint(len(names), (2,), generator=gen).tolist())
        bs = [b for b in f.rb if b in g.rb]
        a = f.ra[int(torch.randint(len(f.ra), (1,), generator=gen))]
        b = bs[int(torch.randint(len(bs), (1,), generator=gen))]
        inner = f.fn(a, b)
        out = None if inner is None else g.fn(inner, b)
        text = f"{f.sym}{g.sym}{a},{b}={str(out)[::-1]}"
        if out is not None and out >= 0 and len(text) + 2 <= CTX + 1:
            texts.append(text)
    return RawRows(texts, device), torch.arange(n)
# dream_wake_mix_cont: one AdamW for all cycles, its moments never reset; only the warmup + cosine learning-rate
# schedule restarts each cycle (like joint, which never resets its optimizer).
CONTINUOUS = {"dream_wake_mix_cont"}
EXTRA = {"dream_extra"}  # full wake, then extra_factor x the sleep: more total steps than the other arms
# dream_grow starts at the size of dream and adds grow_units MLP units per block for every new task; in the
# wake old MLP units are frozen, new units, attention, embeddings and norms learn. dream_big is dream born
# at dream_grow's final size: it tells growth apart from simply having more parameters.
SCALES = {"toy": (64, 2, 4), "proto": (192, 4, 4), "mini": (384, 10, 6),
          "proto_s": (104, 4, 4)}  # ~0.52M parameters, about the genome's size: the capacity control


class Task:
    """Every operand pair encoded once into a GPU grid: row = (a - a0) * |B| + (b - b0)."""

    def __init__(self, name, split_seed, device):
        self.name = name
        self.sym, self.ra, self.rb, self.fn = TASKS[name]
        table = {ord(c): i for i, c in enumerate(CHARS)}
        rows, valid = [], []
        for a in self.ra:
            for b in self.rb:
                r = self.fn(a, b)
                if r is None:
                    rows.append(chr(PAD) * (CTX + 1))
                    continue
                valid.append(len(rows))
                body = f"{self.sym}{a},{b}={str(r)[::-1]}".translate(table)
                rows.append((chr(BOS) + body + chr(EOS)).ljust(CTX + 1, chr(PAD)))
        self.ids = torch.frombuffer(bytearray("".join(rows).encode("latin1")),
                                    dtype=torch.uint8).view(-1, CTX + 1).to(device)
        g = torch.Generator().manual_seed(hash_seed(split_seed, name))
        valid = torch.tensor(valid)[torch.randperm(len(valid), generator=g)]
        n = min(1000, len(valid) // 20)
        self.test, self.val, self.dev = valid[:n], valid[n:2 * n], valid[2 * n:3 * n]
        self.held = set(valid[:3 * n].tolist())
        self.train = valid[3 * n:]

    def index(self, a, b):
        return (a - self.ra.start) * len(self.rb) + (b - self.rb.start)


def hash_seed(*parts):
    """Stable across runs, unlike Python's salted hash()."""
    h = 1469598103934665603
    for ch in "/".join(map(str, parts)).encode():
        h = ((h ^ ch) * 1099511628211) % 2 ** 63
    return h


def tensors(parts, device):
    """parts: list of (task, grid rows). Loss after the task symbol; exact match on the answer."""
    ids = torch.cat([task.ids[idx.to(device)] for task, idx in parts]).long()
    x, y = ids[:, :-1], ids[:, 1:].clone()
    y[y == PAD] = -100
    y[torch.isin(y, torch.tensor(SYMBOLS, device=device))] = -100  # task symbols are the given context
    eq = (ids == EQ).int().argmax(1)
    ans = (torch.arange(CTX, device=device)[None] >= eq[:, None]) & (y != -100)
    return x, y, ans


def check(task, ids):
    """Verifier: a canonical, valid, non-held-out problem -> (grid row, dreamer's answer was right), else None."""
    text = "".join(CHARS[i] for i in ids if i < len(CHARS))
    m = re.fullmatch(re.escape(task.sym) + r"(\d+),(\d+)=(.*)", text)
    if not m:
        return None
    a, b = int(m[1]), int(m[2])
    if (m[1], m[2]) != (str(a), str(b)) or a not in task.ra or b not in task.rb:
        return None
    result = task.fn(a, b)
    row = task.index(a, b)
    if result is None or row in task.held:
        return None
    return row, str(result)[::-1] == m[3]


def parse(task, ids):
    """Grid row of a valid dream whose answer is also correct, else None."""
    found = check(task, ids)
    return found[0] if found and found[1] else None


def amp_ctx(args):
    return torch.autocast("cuda", dtype=torch.float16) if args.amp else nullcontext()


def new_model(args, seed, hidden=None):
    """hidden: MLP width per block, freshly initialised (default 4 x width)."""
    torch.manual_seed(seed)
    w, d, h = SCALES[args.scale]
    model = TinyTransformer(width=w, depth=d, heads=h, max_seq=CTX, vocab_size=VOCAB)
    if hidden:
        for block in model.blocks:
            block.fc1, block.fc2 = torch.nn.Linear(w, hidden), torch.nn.Linear(hidden, w)
    torch.nn.init.normal_(model.token.weight, std=0.02)
    torch.nn.init.normal_(model.pos.weight, std=0.02)
    if getattr(args, "birth", None) and not hidden:  # a network born elsewhere (experiments/baldwin.py)
        model.load_state_dict(torch.load(args.birth, map_location="cpu", weights_only=True))
    return model.to(args.device)


def final_hidden(args):
    return 4 * SCALES[args.scale][0] + args.grow_units * (len(ORDER) - 1)


def parameters(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def accuracy(model, sets, args):
    """Teacher-forced exact match equals greedy-decoding exact match. sets: name -> (task, rows)."""
    was = model.training
    model.eval()
    out = {}
    for name, (task, rows) in sets.items():
        correct = 0
        for i in range(0, len(rows), 1024):
            x, y, ans = tensors([(task, rows[i:i + 1024])], args.device)
            with amp_ctx(args):
                pred = model(x, all_positions=True).argmax(-1)
            correct += ((pred == y) | ~ans).all(1).sum().item()
        out[name] = correct / len(rows)
    model.train(was)
    return out


@torch.no_grad()
def dormancy(model, tasks, args):
    """Share of MLP units whose contribution on all tasks is below 5% of the block mean,
    plus the historical activation-only count (below 2.5%)."""
    sums = [None] * len(model.blocks)
    state = {}

    def hook(i):
        def fn(_m, _i, o):
            v = o.float().abs()[state["mask"]].sum(0)
            sums[i] = v if sums[i] is None else sums[i] + v
        return fn

    hooks = [b.act.register_forward_hook(hook(i)) for i, b in enumerate(model.blocks)]
    was = model.training
    model.eval()
    try:
        for t in ORDER:
            x, y, _ = tensors([(tasks[t], tasks[t].val[:256])], args.device)
            state["mask"] = y != -100
            with amp_ctx(args):
                model(x, all_positions=True)
    finally:
        for h in hooks:
            h.remove()
        model.train(was)
    contrib, act = [], []
    for block, a in zip(model.blocks, sums):
        c = a * block.fc2.weight.norm(dim=0).float()
        contrib.append((c / c.mean() < 0.05).float().mean().item())
        act.append((a / a.mean() < 0.025).float().mean().item())
    return dict(contribution_below_5pct=contrib, activation_below_2_5pct=act,
                units=sum(len(a) for a in sums))


class Genome(torch.nn.Module):
    """Indirect encoding: every large weight matrix row is generated from a small code by a shared generator."""

    def __init__(self, model, code=32, hidden=256, layer=8):
        super().__init__()
        self.generated = [n for n, p in model.named_parameters()
                          if p.ndim == 2 and n not in ("token.weight", "pos.weight")]
        key = lambda n: n.replace(".", "__")
        shapes = dict((n, p.shape) for n, p in model.named_parameters())
        self.direct = torch.nn.ParameterDict({key(n): torch.nn.Parameter(p.detach().clone())
                                              for n, p in model.named_parameters() if n not in self.generated})
        self.codes = torch.nn.ParameterDict({key(n): torch.nn.Parameter(torch.randn(shapes[n][0], code))
                                             for n in self.generated})
        self.layer = torch.nn.ParameterDict({key(n): torch.nn.Parameter(torch.randn(layer)) for n in self.generated})
        self.scale = torch.nn.ParameterDict({key(n): torch.nn.Parameter(torch.tensor(0.02)) for n in self.generated})
        self.gens = torch.nn.ModuleDict({str(d): torch.nn.Sequential(
            torch.nn.Linear(code + layer, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, d))
            for d in sorted({shapes[n][1] for n in self.generated})})
        self.key = key

    def express(self):
        out = {}
        for n in self.generated:
            c = self.codes[self.key(n)]
            z = torch.cat([c, self.layer[self.key(n)].expand(len(c), -1)], 1)
            out[n] = self.gens[str(self._dims[n])](z) * self.scale[self.key(n)]
        for k, v in self.direct.items():
            out[k.replace("__", ".")] = v
        return out

    def bind(self, model):
        self._dims = {n: p.shape[1] for n, p in model.named_parameters() if n in self.generated}
        return self


class GenomeNet(torch.nn.Module):
    """A network whose weights are genome.express() plus fast weights (delta), run through the structure `net`."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.genome = Genome(net).bind(net)
        self.delta = torch.nn.ParameterDict({n.replace(".", "__"): torch.nn.Parameter(torch.zeros_like(p))
                                             for n, p in net.named_parameters()})

    @property
    def blocks(self):
        return self.net.blocks

    def weights(self, fast=True):
        w = self.genome.express()
        return {n: v + self.delta[n.replace(".", "__")] for n, v in w.items()} if fast else w

    def forward(self, x, *, all_positions=False, checkpoint_blocks=False, fast=True):
        from torch.func import functional_call
        return functional_call(self.net, self.weights(fast), (x,), {"all_positions": all_positions})

    def materialise(self):
        """Copy the genome-generated weights into `net`, e.g. to probe its units."""
        with torch.no_grad():
            for n, v in self.weights().items():
                dict(self.net.named_parameters())[n].copy_(v)
        return self.net


def night(model, gtrainer, tasks, seen, args, gen, steps, log):
    """Compress "generated + fast weights" into the genome alone: distillation plus the verifier's answers on
    rehearsal problems of every task met so far; then reset the fast weights."""
    t = args.temperature
    dev = {n: (tasks[n], tasks[n].dev[:256]) for n in seen}
    before = mean(accuracy(model, dev, args).values())
    gtrainer.restart(steps)
    for _ in range(steps):
        counts = allocate(args.batch, seen)
        x, y, _ = tensors([(tasks[n], pick(tasks[n].train, counts[n], gen)) for n in seen if counts[n]], args.device)
        with torch.no_grad(), amp_ctx(args):
            teacher = model(x, all_positions=True).float()
        with amp_ctx(args):
            student = model(x, all_positions=True, fast=False)
        student = student.float()
        m = y != -100
        loss = F.cross_entropy(student[m], y[m]) + F.kl_div(
            F.log_softmax(student[m] / t, -1), F.softmax(teacher[m] / t, -1), reduction="batchmean") * t * t
        gtrainer.update(loss, model.genome.parameters())
    with torch.no_grad():
        for d in model.delta.values():
            d.zero_()
    after = mean(accuracy(model, dev, args).values())
    log.setdefault("nights", []).append(dict(before=before, after=after))
    return steps


class Trainer:
    """AdamW, linear warmup then cosine decay to 10% over one phase, fp16 loss scaling, clipping."""

    def __init__(self, model, args, total, params=None, decay=0.01, lr=None):
        self.args, self.total, self.lr = args, max(1, total), lr or args.lr
        self.opt = torch.optim.AdamW(params or model.parameters(), lr=self.lr, weight_decay=decay)
        self.scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
        self.k = 0

    def step(self, model, parts, teacher=None, n_kd=0, frozen=0):
        """One update. KD from the teacher on the first n_kd rows (the old slot).
        frozen: the first `frozen` MLP units of every block keep their weights."""
        args = self.args
        x, y, _ = tensors(parts, args.device)
        with amp_ctx(args):
            logits = model(x, all_positions=True)
        logits = logits.float()
        mask = y != -100
        loss = F.cross_entropy(logits[mask], y[mask])
        if teacher is not None and n_kd:
            with torch.no_grad(), amp_ctx(args):
                target = teacher(x[:n_kd], all_positions=True).float()
            m, t = mask[:n_kd], args.temperature
            kl = F.kl_div(F.log_softmax(logits[:n_kd][m] / t, -1), F.softmax(target[m] / t, -1),
                          reduction="batchmean")
            loss = loss + args.kd * kl * t * t
        model.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        if frozen:
            for block in model.blocks:
                block.fc1.weight.grad[:frozen] = 0
                block.fc1.bias.grad[:frozen] = 0
                block.fc2.weight.grad[:, :frozen] = 0
        self.k += 1
        progress = min(1.0, self.k / self.total)
        scale = min(1.0, self.k / args.warmup) * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))
        for group in self.opt.param_groups:
            group["lr"] = self.lr * scale
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_([p for g in self.opt.param_groups for p in g["params"]], 1.0)
        self.scaler.step(self.opt)
        self.scaler.update()

    def update(self, loss, params):
        """A clipped AdamW step on a loss computed by the caller, with the same warmup + cosine schedule.
        Without the warmup the genome's first night (lr 1e-3) took dev from 83% to 0.2%."""
        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.k += 1
        progress = min(1.0, self.k / self.total)
        scale = min(1.0, self.k / self.args.warmup) * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))
        for group in self.opt.param_groups:
            group["lr"] = self.lr * scale
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(list(params), 1.0)
        self.scaler.step(self.opt)
        self.scaler.update()

    def restart(self, total):
        """New learning-rate schedule over `total` steps; AdamW moments are kept."""
        self.total, self.k = max(1, total), 0
        return self

    def state(self):
        return copy.deepcopy(self.opt.state_dict()), self.k

    def load(self, state):
        self.opt.load_state_dict(state[0])
        self.k = state[1]


def pick(pool, k, gen):
    return pool[torch.randint(len(pool), (k,), generator=gen)]


@torch.no_grad()
def sample(model, task, n, args, gen):
    """Dreams: the model writes problem and answer after the task symbol, with random MLP unit masks
    per dream (dense stand-in for the paper's random expert activation)."""
    model.eval()
    out = []
    for start in range(0, n, 512):
        k = min(512, n - start)
        masks = [(torch.rand(k, 1, b.fc1.out_features, device=args.device, generator=gen) > args.dream_noise)
                 for b in model.blocks]
        hooks = [b.act.register_forward_hook(lambda _m, _i, o, keep=keep: o * keep[:o.shape[0]])
                 for b, keep in zip(model.blocks, masks)]
        seq = torch.full((k, CTX), PAD, device=args.device)
        seq[:, 0], seq[:, 1] = BOS, CHARS.index(task.sym)
        done = torch.zeros(k, dtype=torch.bool, device=args.device)
        try:
            for j in range(1, CTX - 1):
                with amp_ctx(args):
                    logits = model(seq[:, :j + 1], all_positions=True)[:, -1].float()
                logits[:, [BOS, PAD]] = -torch.inf
                nxt = torch.multinomial(logits.softmax(-1), 1, generator=gen).squeeze(1)
                nxt[done] = PAD
                seq[:, j + 1] = nxt
                done |= nxt == EOS
                if done.all():
                    break
        finally:
            for h in hooks:
                h.remove()
        for row, ended in zip(seq.tolist(), done.tolist()):
            if ended:
                out.append(row[1:row.index(EOS)])
    model.train()
    return out


@torch.no_grad()
def importance(model, task, rows, args):
    """Per-dream gradient score: norm of dLoss/dlogits over the targets (last-layer proxy of the
    paper's gradient importance; ponytail: full per-sample parameter gradients if this proves too weak)."""
    scores = []
    for i in range(0, len(rows), 1024):
        x, y, _ = tensors([(task, rows[i:i + 1024])], args.device)
        with amp_ctx(args):
            p = model(x, all_positions=True).float().softmax(-1)
        p = p - F.one_hot(y.clamp_min(0), VOCAB).float()
        scores.append(((p * (y != -100).unsqueeze(-1)) ** 2).sum((1, 2)).sqrt().cpu())
    return torch.cat(scores)


def dream_bank(dreamers, student, task, args, gen, cpu_gen, stats, correct=False):
    """Candidates split evenly across dreamers. correct=True keeps valid problems a dreamer answered
    wrongly: the verifier supplies the answer."""
    raw = []
    for i, dreamer in enumerate(dreamers):
        k = args.dream_candidates // len(dreamers) + (i < args.dream_candidates % len(dreamers))
        raw += sample(dreamer, task, k, args, gen)
    found = [f for f in (check(task, ids) for ids in raw) if f]
    right = {row for row, ok in found if ok}
    wrong = {row for row, ok in found if not ok} - right if correct else set()
    rows = sorted(right | wrong)
    for key, value in (("candidates", args.dream_candidates), ("finished", len(raw)), ("verified", len(right)),
                       ("corrected", len(wrong))):
        stats[key] = stats.get(key, 0) + value
    if not rows:
        return torch.empty(0, dtype=torch.long)
    rows = torch.tensor(rows)
    order = importance(student, task, rows, args).argsort(descending=True)
    top, rest = order[:args.dream_top], order[args.dream_top:]
    extra = rest[torch.randperm(len(rest), generator=cpu_gen)[:args.dream_random]]
    return rows[torch.cat([top, extra])]


def allocate(n, keys, weights=None):
    """Split n rows across keys: evenly, or proportionally to weights (largest remainder)."""
    if weights is None:
        return {t: n // len(keys) + (i < n % len(keys)) for i, t in enumerate(keys)}
    total = sum(weights[t] for t in keys)
    exact = {t: n * weights[t] / total for t in keys}
    counts = {t: int(exact[t]) for t in keys}
    for t in sorted(keys, key=lambda t: exact[t] - counts[t], reverse=True)[:n - sum(counts.values())]:
        counts[t] += 1
    return counts


def old_parts(arm, old, tasks, memory, banks, gen, n, weights=None, cur=None):
    """The rehearsal slot of a batch, split across protected tasks (evenly unless weighted)."""
    parts = []
    if arm in HARD:  # half of the slot becomes problems longer than the training data
        comp = n // 2
        parts.append(hard_parts(old + [cur.name], tasks, comp, args_ref[0], gen))
        n -= comp
    if arm in COMPOSE:  # half of the slot becomes invented composite tasks
        comp = n // 2
        parts.append(composites(old + [cur.name], tasks, comp, gen, next(iter(tasks.values())).ids.device))
        n -= comp
    counts = allocate(n, old, weights)
    for t in old:
        k = counts[t]
        if arm == "dream_replay":
            sources = [(memory[t], k - k // 2), (banks.get(t), k // 2)]
        elif arm == "replay":
            sources = [(memory[t], k)]
        elif arm in ORACLE_SOURCE:
            sources = [(tasks[t].train, k)]
        else:
            sources = [(banks.get(t), k)]
        for pool, count in sources:
            if pool is not None and len(pool) and count:
                parts.append((tasks[t], pick(pool, count, gen)))
    return parts, sum(len(idx) for _, idx in parts)


def sleep_step(trainer, model, parent, arm, cur, old, tasks, memory, banks, gen, args, weights=None):
    n_old = args.batch // 2 if arm != "sequential" else 0
    parts, k = old_parts(arm, old, tasks, memory, banks, gen, n_old, weights, cur)
    parts.append((cur, pick(cur.train, args.batch - k, gen)))
    teacher = parent if k and arm not in FIX else None  # FIX learns the verified answers, not the dreamer
    trainer.step(model, parts, teacher, k)


def split(n, parts):
    return [n // parts + (r < n % parts) for r in range(parts)]


def cycle_sleep(model, parent, arm, cur, old, tasks, memory, dev_sets, args, gen, cpu_gen, dev_gen, log, steps,
                trainer=None):
    rounds = args.rounds if arm in DREAMING else 1
    trainer = trainer or Trainer(model, args, steps)
    return sum(sleep_round(model, parent, arm, cur, old, tasks, memory, dev_sets, args, gen, cpu_gen, dev_gen,
                           log, trainer, n) for n in split(steps, rounds))


def sleep_round(model, parent, arm, cur, old, tasks, memory, dev_sets, args, gen, cpu_gen, dev_gen, log, trainer, n):
    """One sleep round: dream, train n steps, keep the round only if dev did not get worse."""
    banks, weights = {}, None
    if arm in DREAMING:
        dreamers = [parent, model] if arm in STUDENT else [parent]
        banks = {} if arm in ORACLE_SOURCE else {
            t: dream_bank(dreamers, model, tasks[t], args, dev_gen, cpu_gen, log["dreams"], arm in FIX) for t in old}
        dev = accuracy(model, dev_sets, args)
        before = mean(dev.values())
        if arm == "dream_fix":  # weakest old tasks dream the most; every task keeps a floor
            weights = {t: 1 - dev[t] + args.weak_floor for t in old}
        snapshot = {k: v.clone() for k, v in model.state_dict().items()}, trainer.state()
    for _ in range(n):
        sleep_step(trainer, model, parent, arm, cur, old, tasks, memory, banks, gen, args, weights)
    if arm in DREAMING:
        after = mean(accuracy(model, dev_sets, args).values())
        # Binary reward: keep the round unless dev got worse by more than its noise. A zero tolerance
        # rejected every round once the wake itself kept old tasks high (dream_wake_mix, seed 1: 0/76).
        accepted = after >= before - args.gate_tolerance
        if not accepted:
            model.load_state_dict(snapshot[0])
            trainer.load(snapshot[1])
        log["rounds"].append(dict(before=before, after=after, accepted=accepted))
    return n


def run_arm(arm, seed, args, tasks, memory, base):
    gen = torch.Generator().manual_seed(hash_seed(seed, arm))
    cpu_gen = torch.Generator().manual_seed(hash_seed(seed, arm, "dreams"))
    dev_gen = torch.Generator(device=args.device).manual_seed(hash_seed(seed, arm, "sampling"))
    val = {t: (tasks[t], tasks[t].val) for t in ORDER}
    start = time.perf_counter()
    log = dict(arm=arm, seed=seed, cycles=[], dreams={}, rounds=[])
    if arm in ("joint", "genome_joint"):  # genome_joint: capacity of the genome, trained on everything at once
        model = new_model(args, seed)
        params, lr = None, None
        if arm == "genome_joint":
            model = GenomeNet(model).to(args.device)
            params, lr = list(model.genome.parameters()), args.genome_lr
        steps = args.base_steps + (len(ORDER) - 1) * (args.wake + args.sleep)
        trainer = Trainer(model, args, steps, params, lr=lr)
        for _ in range(steps):
            counts = torch.bincount(torch.randint(len(ORDER), (args.batch,), generator=gen), minlength=len(ORDER))
            trainer.step(model, [(tasks[t], pick(tasks[t].train, int(c), gen)) for t, c in zip(ORDER, counts) if c])
    else:
        model = base({"dream_big": "big", "genome": "genome"}.get(arm, "standard"))
        steps = args.base_steps
        wake_steps, sleep_steps = args.wake, args.sleep * (args.extra_factor if arm in EXTRA else 1)
        persistent = None
        if arm in GENOME:
            gtrainer = Trainer(model, args, 1, list(model.genome.parameters()), decay=0.0, lr=args.night_lr)
            log["genome_parameters"] = parameters(model.genome)
        for i, name in enumerate(ORDER[1:], 1):
            cur, old, seen = tasks[name], ORDER[:i], ORDER[:i + 1]
            if arm in HARD:  # length curriculum: 4 digits first, --max-len by the last cycles
                args.level = min(args.max_len, 4 + (i - 1) * (args.max_len - 3) // (len(ORDER) - 1))
            parent = copy.deepcopy(model).eval()
            frozen = 0
            if arm == "dream_grow":  # new units for the new task; old MLP units keep what they know
                frozen = model.blocks[0].fc1.out_features
                resize_mlp(model, frozen + args.grow_units)
            # No weight decay on frozen units: AdamW would shrink them even with zero gradients.
            trainer = Trainer(model, args, wake_steps, decay=0.0 if frozen else 0.01)
            dev_sets = {t: (tasks[t], tasks[t].dev[:256]) for t in seen}
            if arm in MICRO:  # short wake, short sleep, repeated: the wake never runs long enough to wipe old tasks
                sleeper = Trainer(model, args, sleep_steps)
                first_wake = None
                for w, z in zip(split(wake_steps, args.rounds), split(sleep_steps, args.rounds)):
                    for _ in range(w):
                        trainer.step(model, [(cur, pick(cur.train, args.batch, gen))])
                    wake = accuracy(model, {t: val[t] for t in seen}, args)
                    first_wake = first_wake or wake
                    steps += w + sleep_round(model, parent, arm, cur, old, tasks, memory, dev_sets, args, gen,
                                             cpu_gen, dev_gen, log, sleeper, z)
                log.setdefault("first_wake", []).append(first_wake)
            elif arm in WAKE_MIX:  # learn the new task without ever stopping the rehearsal of the old ones
                # One optimizer for wake and sleep: a fresh AdamW at sleep start knocked a model whose old tasks
                # were still intact down ~12 dev points every round, so the gate rejected all 76 rounds.
                if arm in CONTINUOUS and persistent is not None:
                    trainer = persistent.restart(wake_steps + sleep_steps)
                elif arm in GENOME:  # by day only the fast weights learn; the genome changes at night
                    trainer = Trainer(model, args, wake_steps + sleep_steps, list(model.delta.parameters()))
                else:
                    trainer = persistent = Trainer(model, args, wake_steps + sleep_steps)
                n_old = round(args.batch * args.wake_mix)
                for w in split(wake_steps, args.rounds):
                    banks = {} if arm in ORACLE_SOURCE else {
                        t: dream_bank([parent], model, tasks[t], args, dev_gen, cpu_gen, log["dreams"], True)
                        for t in old}
                    for _ in range(w):
                        parts, k = old_parts(arm, old, tasks, memory, banks, gen, n_old, cur=cur)
                        trainer.step(model, parts + [(cur, pick(cur.train, args.batch - k, gen))])
                steps += wake_steps
                wake = accuracy(model, {t: val[t] for t in seen}, args)
                compress = args.sleep // 2 if arm in GENOME else 0
                steps += cycle_sleep(model, parent, arm, cur, old, tasks, memory, dev_sets, args, gen, cpu_gen,
                                     dev_gen, log, sleep_steps - compress, trainer)
                if arm in GENOME:
                    steps += night(model, gtrainer, tasks, seen, args, gen, compress, log)
            else:
                for _ in range(wake_steps):
                    trainer.step(model, [(cur, pick(cur.train, args.batch, gen))], frozen=frozen)
                steps += wake_steps
                wake = accuracy(model, {t: val[t] for t in seen}, args)
                steps += cycle_sleep(model, parent, arm, cur, old, tasks, memory, dev_sets, args, gen, cpu_gen,
                                     dev_gen, log, sleep_steps)
            log["cycles"].append(dict(task=name, after_wake=wake,
                                      after_sleep=accuracy(model, {t: val[t] for t in seen}, args)))
            del parent
    is_genome = arm in GENOME or arm == "genome_joint"
    net = model.materialise() if is_genome else model
    log.update(steps=steps, test=accuracy(model, {t: (tasks[t], tasks[t].test) for t in ORDER}, args),
               seconds=time.perf_counter() - start, dormancy=dormancy(net, tasks, args),
               parameters=parameters(model.genome) if is_genome else parameters(model),
               network_parameters=parameters(net))
    log["test_mean"] = mean(log["test"].values())
    if args.long:  # problems longer than every training example of the suite
        log["test_long"] = {d: accuracy(model, sets, args) for d, sets in args.long_sets.items()}
        log["test_long_mean"] = {d: mean(v.values()) for d, v in log["test_long"].items()}
    return log


def load_tasks(args):
    start = time.perf_counter()
    tasks = {t: Task(t, args.split_seed, args.device) for t in ORDER}
    args_ref[0] = args
    if args.long:  # fixed held-out long test sets, 500 problems per task and length
        gen = torch.Generator().manual_seed(hash_seed(args.split_seed, "long"))
        args.long_sets, args.long_avoid = {}, set()
        for d in (4, 5):
            args.long_sets[str(d)] = {}
            for name in ORDER:
                texts = long_texts(tasks[name], 500, [d], gen)
                for text in texts:
                    a, b = text[1:text.index("=")].split(",")
                    args.long_avoid.add((name, int(a), int(b)))
                args.long_sets[str(d)][name] = (RawRows(texts, args.device), torch.arange(len(texts)))
    print(f"tasks encoded in {time.perf_counter() - start:.0f}s", flush=True)
    return tasks


def run(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(args)
    protocol = out / "protocol.json"
    if protocol.exists():  # a later batch of arms in the same folder keeps the first protocol
        protocol = out / f"protocol-{len(list(out.glob('protocol*.json')))}.json"
    protocol.write_text(json.dumps(
        {k: v for k, v in vars(args).items()
         if k not in ("output", "report", "curve", "long_sets", "long_avoid", "level")}, indent=2))
    for seed in args.seeds:
        folder = out / f"seed-{seed}"
        folder.mkdir(exist_ok=True)
        mem_gen = torch.Generator().manual_seed(hash_seed(seed, "memory"))
        memory = {t: tasks[t].train[torch.randperm(len(tasks[t].train), generator=mem_gen)[:args.memory]]
                  for t in ORDER}
        cache = {}

        def make(kind):
            model = new_model(args, seed, final_hidden(args) if kind == "big" else None)
            return GenomeNet(model).to(args.device) if kind == "genome" else model

        def base(kind):
            """Shared base on the first task: standard size, born at dream_grow's final size, or trained
            through a genome (its fast weights stay zero)."""
            if kind not in cache:
                model = make(kind)
                gen = torch.Generator().manual_seed(hash_seed(seed, "base"))
                params = list(model.genome.parameters()) if kind == "genome" else None
                lr = args.genome_lr if kind == "genome" else None
                trainer, first = Trainer(model, args, args.base_steps, params, lr=lr), tasks[ORDER[0]]
                for _ in range(args.base_steps):
                    trainer.step(model, [(first, pick(first.train, args.batch, gen))])
                cache[kind] = model.state_dict()
                print(f"seed {seed} base{'' if kind == 'standard' else f' ({kind}, {parameters(model):,} params)'}: "
                      f"{accuracy(model, {ORDER[0]: (first, first.val)}, args)}", flush=True)
            model = make(kind)
            model.load_state_dict(cache[kind])
            return model

        for arm in args.arms:
            path = folder / f"{arm}.json"
            if path.exists():
                continue
            log = run_arm(arm, seed, args, tasks, memory, base)
            path.write_text(json.dumps(log, indent=2))
            print(f"seed {seed} {arm:18s} test mean {log['test_mean']:.4f} "
                  f"{ {k: round(v, 3) for k, v in log['test'].items()} } steps {log['steps']} "
                  f"{log['seconds']:.0f}s", flush=True)
    report(out)


def curve(args):
    """How many steps each task needs from scratch (single task, fixed seed): sizes the real budget."""
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(args)
    results = {}
    for name in args.curve_tasks:
        model, gen = new_model(args, args.seeds[0]), torch.Generator().manual_seed(hash_seed(args.seeds[0], "base"))
        trainer, task, points = Trainer(model, args, args.base_steps), tasks[name], []
        start = time.perf_counter()
        for k in range(1, args.base_steps + 1):
            trainer.step(model, [(task, pick(task.train, args.batch, gen))])
            if k % 500 == 0:
                points.append((k, accuracy(model, {name: (task, task.val)}, args)[name]))
                print(f"{name} step {k}: {points[-1][1]:.3f} ({time.perf_counter() - start:.0f}s)", flush=True)
        results[name] = points
    (out / "curve.json").write_text(json.dumps(results, indent=2))


def report(out):
    rows = [json.loads(p.read_text()) for p in sorted(out.glob("seed-*/*.json"))]
    if not rows:
        return
    by = {}
    for r in rows:
        by.setdefault(r["arm"], {})[r["seed"]] = r
    arms = [a for a in ARMS if a in by] + sorted(set(by) - set(ARMS))
    if len({r["steps"] for r in rows}) != 1:
        print("WARNING: step budgets differ", {(r["arm"], r["seed"]): r["steps"] for r in rows})
    scale = json.loads((out / "protocol.json").read_text()).get("scale", "?") if (out / "protocol.json").exists() else "?"
    lines = [f"# NeuroSleep – aritmetica continua, scala {scale}", "",
             "Accuratezza esatta sul test (%), media sui semi. Compiti in ordine: " + " → ".join(ORDER) + ".", "",
             f"| Braccio | Semi | Media {len(ORDER)} compiti | ± sd | Parametri finali | Passi | "
             + " | ".join(ORDER) + " | Tempo medio (s) |",
             "|---|---:|---:|---:|---:|---:|" + "---:|" * len(ORDER) + "---:|"]
    for a in arms:
        rs = list(by[a].values())
        ms = [100 * r["test_mean"] for r in rs]
        params = rs[0].get("parameters")
        lines.append(f"| {a} | {len(rs)} | {mean(ms):.2f} | {stdev(ms) if len(ms) > 1 else 0:.2f} | "
                     f"{f'{params:,}' if params else '–'} | {rs[0]['steps']:,} | "
                     + " | ".join(f"{100 * mean(r['test'][t] for r in rs):.2f}" for t in ORDER)
                     + f" | {mean(r['seconds'] for r in rs):.0f} |")
    longs = [a for a in arms if all("test_long_mean" in r for r in by[a].values())]
    if longs:
        lines += ["", "## Numeri più lunghi del training (nessuno li ha mai visti nei dati)", "",
                  "| Braccio | 3 cifre (test standard) | 4 cifre | 5 cifre |", "|---|---:|---:|---:|"]
        for a in longs:
            rs = list(by[a].values())
            lines.append(f"| {a} | {100 * mean(r['test_mean'] for r in rs):.2f} | "
                         + " | ".join(f"{100 * mean(r['test_long_mean'][d] for r in rs):.2f}" for d in ("4", "5"))
                         + " |")
    lines += ["", "## Confronti appaiati (punti, stessi semi)", "",
              "| Confronto | Differenza media | Min / max | Semi a favore |", "|---|---:|---:|---:|"]
    for ref in ("replay", "sequential"):
        for a in arms:
            common = sorted(set(by[a]) & set(by.get(ref, {}))) if a != ref else []
            if not common:
                continue
            d = [100 * (by[a][s]["test_mean"] - by[ref][s]["test_mean"]) for s in common]
            lines.append(f"| {a} − {ref} | {mean(d):+.2f} | {min(d):+.2f} / {max(d):+.2f} | "
                         f"{sum(x > 0 for x in d)}/{len(d)} |")
    lines += ["", "## Sogni e riciclo", "",
              "| Braccio | Candidati | Conclusi | Verificati | Corretti dal verificatore | Turni accettati | "
              "Unità riciclate per ciclo | "
              "Unità dormienti a fine training (contributo <5%) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a in arms:
        rs = list(by[a].values())
        c, f_, v = (sum(r["dreams"].get(k, 0) for r in rs) for k in ("candidates", "finished", "verified"))
        acc = [x["accepted"] for r in rs for x in r["rounds"]]
        rec = [n for r in rs for n in r.get("recycled", [])]
        dorm = [100 * mean(r["dormancy"]["contribution_below_5pct"]) for r in rs if "dormancy" in r]
        fixed = sum(r["dreams"].get("corrected", 0) for r in rs)
        lines.append(f"| {a} | {c} | {f_} | {v} | {fixed} | {f'{sum(acc)}/{len(acc)}' if acc else '–'} | "
                     f"{f'{mean(rec):.1f}' if rec else '–'} | {f'{mean(dorm):.1f}%' if dorm else '–'} |")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--output", default="runs/math-mini")
    p.add_argument("--report", action="store_true")
    p.add_argument("--curve", action="store_true", help="single-task learning curves over --base-steps")
    p.add_argument("--curve-tasks", nargs="+")
    p.add_argument("--suite", choices=SUITES, default="five")
    p.add_argument("--meta-vocab", action="store_true", help="vocabulary that includes the Baldwin meta symbols")
    p.add_argument("--birth", help="state_dict of the network every model starts from (needs --meta-vocab)")
    p.add_argument("--scale", choices=SCALES, default="mini")
    p.add_argument("--arms", nargs="+", choices=ARMS)
    p.add_argument("--long", action="store_true", help="context 24, test on 4- and 5-digit problems")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--split-seed", type=int, default=20261121)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    for key, default in (("base-steps", 4000), ("wake", 1500), ("sleep", 1500), ("batch", 128),
                         ("memory", 256), ("rounds", 4), ("dream-candidates", 1024), ("dream-top", 256),
                         ("dream-random", 64), ("grow-units", 64), ("extra-factor", 2), ("max-len", 6),
                         ("warmup", 100)):
        p.add_argument("--" + key, type=int, default=default)
    for key, default in (("lr", 5e-4),  # 1e-3 diverged on add (runs/math-curve)
                          ("kd", 0.25), ("temperature", 2.0), ("dream-noise", 0.1), ("weak-floor", 0.1), ("wake-mix", 0.25), ("gate-tolerance", 0.0), ("genome-lr", 1e-3), ("night-lr", 2e-4),
                         ):
        p.add_argument("--" + key, type=float, default=default)
    a = p.parse_args(argv)
    a.amp = a.device == "cuda"
    configure(a.suite, a.meta_vocab, 24 if a.long else 16)
    a.arms = a.arms or [arm for arm in ARMS if arm not in HARD or a.long]
    if set(a.arms) & HARD and not a.long:
        p.error("hard_wake_mix needs --long (its problems do not fit the 16-token context)")
    if a.birth and not a.meta_vocab:
        p.error("--birth networks come from experiments/baldwin.py and need --meta-vocab")
    a.curve_tasks = a.curve_tasks or ORDER
    if set(a.curve_tasks) - set(ORDER):
        p.error(f"--curve-tasks must be among {ORDER}")
    if a.batch < 2 or a.rounds < 1 or a.sleep < max(4, a.rounds) or a.warmup < 1:
        p.error("batch >= 2, rounds >= 1, warmup >= 1 and sleep >= max(4, rounds) are required")
    return a


if __name__ == "__main__":
    args = parse_args()
    if args.report:
        report(Path(args.output))
    elif args.curve:
        curve(args)
    else:
        run(args)
