"""Sample UTF-8 bytes from a NeuroSleep language checkpoint."""
import argparse
import sys

import torch

from neurosleep.data import BOS, EOS, PAD, TEXT_VOCAB
from neurosleep.model import TinyTransformer


@torch.inference_mode()
def generate(path, prompt, limit, temperature, seed, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config["vocab_size"] != TEXT_VOCAB:
        raise ValueError("A byte-language checkpoint is required")
    model = TinyTransformer(**config)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    seq = [BOS, *prompt.encode("utf-8")]
    sampled = bytearray()
    rng = torch.Generator(device=device).manual_seed(seed)
    for _ in range(limit):
        x = torch.tensor([seq[-config["max_seq"]:]], device=device)
        logits = model(x)[0]
        logits[[BOS,PAD]] = -torch.inf
        token = (logits.argmax() if temperature==0 else torch.multinomial(
            (logits/temperature).softmax(-1), 1, generator=rng)).item()
        if token==EOS:
            break
        seq.append(token)
        sampled.append(token)
    return prompt + sampled.decode("utf-8",errors="replace")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("prompt")
    p.add_argument("--bytes",type=int,default=120)
    p.add_argument("--temperature",type=float,default=0.8)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=p.parse_args()
    if args.bytes<0 or not 0<=args.temperature<float("inf"):
        p.error("Invalid generation length or temperature")
    torch.set_num_threads(2)
    sys.stdout.reconfigure(errors="backslashreplace")
    print(generate(args.checkpoint,args.prompt,args.bytes,args.temperature,args.seed,args.device))

