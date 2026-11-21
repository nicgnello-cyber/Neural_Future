"""Datasets for the continual benchmark, including document-disjoint byte language modeling."""
import bisect
import hashlib
import random
import unicodedata
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import TensorDataset

from .model import encode
from .tasks import make_data

BOS, EOS, PAD = 256, 257, 258
TEXT_VOCAB = 259


class TextWindows:
    """Index documents lazily. Each byte and EOS is predicted exactly once per pass."""

    def __init__(self, documents, context):
        self.documents = documents
        self.context = context
        self.ends = []
        count = 0
        for doc in documents:
            count += (len(doc) + 1 + context - 1) // context
            self.ends.append(count)

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        doc_id = bisect.bisect_right(self.ends, index)
        offset = (index - (self.ends[doc_id - 1] if doc_id else 0)) * self.context
        doc = self.documents[doc_id]
        start = [BOS] if offset == 0 else [doc[offset - 1]]
        targets = list(doc[offset:offset + self.context])
        if len(targets) < self.context:
            targets.append(EOS)
        inputs = start + targets[:-1]
        padding = self.context - len(targets)
        return torch.tensor(inputs + [PAD] * padding), torch.tensor(targets + [-100] * padding)


def load_text(root, context, seed):
    """Each sorted directory is one domain. One nonblank UTF-8 line is one document."""
    root = Path(root)
    domains = {}
    seen = set()
    manifest = {}
    digest = hashlib.sha256()
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        docs = []
        for path in sorted(folder.glob("*.txt")):
            with path.open(encoding="utf-8-sig") as source:
                for line in source:
                    normalized = " ".join(unicodedata.normalize("NFC", line).split())
                    if not normalized:
                        continue
                    key = hashlib.sha256(normalized.casefold().encode()).hexdigest()
                    if key in seen:
                        raise ValueError(f"Duplicate document in {path}: {key[:12]}")
                    seen.add(key)
                    docs.append(normalized.encode("utf-8"))
        if len(docs) < 8:
            raise ValueError(f"{folder.name} needs at least eight distinct documents")
        # Stable under file reordering. The split precedes window creation.
        salt = f"{seed}/{folder.name}/".encode()
        docs.sort(key=lambda doc: hashlib.sha256(salt + doc).digest())
        hold = max(1, len(docs) // 8)
        groups = dict(dev=docs[:hold], val=docs[hold:2*hold], test=docs[2*hold:3*hold],
                      train=docs[3*hold:])
        domains[folder.name] = {}
        manifest[folder.name] = {}
        for split, group in groups.items():
            ids = [hashlib.sha256(doc).hexdigest() for doc in group]
            digest.update(f"{folder.name}/{split}/".encode() + "".join(ids).encode())
            ds = TextWindows(group, context)
            domains[folder.name][split] = ds
            manifest[folder.name][split] = dict(documents=len(group), windows=len(ds),
                                                split_sha256=hashlib.sha256("".join(ids).encode()).hexdigest())
    if len(domains) < 2:
        raise ValueError("Provide at least two domain directories with UTF-8 .txt files")
    return domains, digest.hexdigest(), manifest


def load_toy(seed, extended):
    data = make_data(seed)
    if extended:
        # All four tasks are symmetric. Keep reversed operands in the same split.
        pairs = [(a,b) for a in range(10) for b in range(a,10)]
        random.Random(seed).shuffle(pairs)
        groups = dict(train=pairs[:33], dev=pairs[33:39], val=pairs[39:47], test=pairs[47:])
        for name, marker, fn in (("old","m",min), ("new","M",max),
                                 ("sum_mod_10", "0", lambda a,b: (a+b)%10),
                                 ("distance", "1", lambda a,b: abs(a-b))):
            data[name] = {}
            for split, group in groups.items():
                ordered = group + [(b,a) for a,b in group if a!=b]
                data[name][split] = (encode([f"{marker}{a},{b}=" for a,b in ordered]),
                                    torch.tensor([fn(a,b) for a,b in ordered]))
    for splits in data.values():
        if not extended:
            x, y = splits["train"]
            splits["dev"] = (x[-10:], y[-10:])
            splits["train"] = (x[:-10], y[:-10])
        for split, pair in splits.items():
            splits[split] = TensorDataset(*pair)
    return data, f"toy-v3/{seed}/{extended}", {}


def rare_targets(dataset):
    """Lowest-frequency quartile among target symbols observed in training."""
    counts = Counter()
    if isinstance(dataset, TextWindows):
        for doc in dataset.documents:
            counts.update(doc)
    else:
        counts.update(dataset.tensors[1].tolist())
    cutoff = sorted(counts.values())[(len(counts)-1)//4]
    return sorted(k for k,n in counts.items() if n<=cutoff)


def batch_at(dataset, indices):
    if isinstance(dataset, TensorDataset):
        return tuple(t[indices] for t in dataset.tensors)
    examples = [dataset[i] for i in indices]
    return tuple(torch.stack(column) for column in zip(*examples))


def stratified_indices(dataset, limit, seed):
    return random.Random(seed).sample(range(len(dataset)), min(limit, len(dataset)))

