import argparse
import copy
import json
import statistics
from pathlib import Path

from neurosleep.engine import atomic, lock_run, run

SCALES = {"toy": (64, 2, 4), "proto": (192, 4, 4),
          "mini": (384, 10, 6), "target": (768, 14, 12)}
ARMS = [("finetune", "fixed"), ("replay", "fixed"), ("recycle", "fixed"),
        ("combined", "fixed"), ("combined", "random"), ("combined", "evolve")]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="NeuroSleep continual learning experiment")
    p.add_argument("--output")
    p.add_argument("--benchmark", choices=["toy","text"], default="toy")
    p.add_argument("--extended", action="store_true", help="four-task toy curriculum")
    p.add_argument("--corpus", default=str(Path(__file__).parent / "examples" / "corpus"))
    p.add_argument("--scale", choices=SCALES)
    p.add_argument("--method", choices=["finetune","replay","recycle","combined"], default="combined")
    p.add_argument("--strategy", choices=["fixed","random","evolve"], default="evolve")
    p.add_argument("--reset", choices=["none","random","targeted"], default="targeted")
    for key in ("width","depth","heads","context","batch"):
        p.add_argument("--"+key, type=int)
    for key, default in (("generations",3),("population",3),("lineages",1),("initial-steps",150),
                         ("awake-steps",35),("sleep-steps",75),("accum",1),("memory",64),
                         ("probe",32),("threads",2),("seed",42),("split-seed",42)):
        p.add_argument("--"+key, type=int, default=default)
    for key, default in (("initial-lr",0.001),("temperature",2.0),("max-forgetting",0.075),
                         ("min-gain",0.005),("recycle-fraction",0.05)):
        p.add_argument("--"+key, type=float, default=default)
    p.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
    for key in ("profile-only","profile-step","resume","amp","checkpoint-blocks","compare"):
        p.add_argument("--"+key, action="store_true")
    p.add_argument("--stop-after", type=int, help="pause after this generation before final test")
    p.add_argument("--init-checkpoint", help="trusted compatible NeuroSleep champion.pt")
    p.add_argument("--growth", type=float, help="temporary MLP width factor; 1 is the distillation control")
    p.add_argument("--seeds", type=int, nargs="+", help="independent training seeds for --compare")
    a = p.parse_args(argv)
    a.scale = a.scale or ("proto" if a.benchmark=="text" else "toy")
    for key, value in zip(("width","depth","heads"), SCALES[a.scale]):
        if getattr(a,key) is None:
            setattr(a,key,value)
    if a.batch is None:
        a.batch = 4 if a.benchmark=="text" else 32
    if a.context is None:
        a.context = 64 if a.benchmark=="text" else 32
    if a.output is None:
        if a.profile_step:
            a.output = f"runs/profile-{a.scale}"
        else:
            a.output = "runs/comparison" if a.compare else f"runs/{a.method}"
    if min(a.width,a.depth,a.heads,a.batch,a.context,a.generations,a.population,a.lineages,
           a.accum,a.memory,a.probe,a.threads) < 1 or a.width % a.heads:
        p.error("Dimensions and counts must be positive; width must be divisible by heads")
    if a.benchmark=="toy" and a.context < 5:
        p.error("Toy prompts require context >= 5")
    if a.extended and a.benchmark != "toy":
        p.error("--extended is a toy curriculum")
    if min(a.initial_steps,a.awake_steps,a.sleep_steps) < 0 or (a.stop_after is not None and a.stop_after<0):
        p.error("Step counts cannot be negative")
    if a.lineages > a.population or (a.strategy=="fixed" and a.lineages!=1):
        p.error("Lineages must fit the population; fixed training uses one lineage")
    import math
    if not all(math.isfinite(v) for v in (a.initial_lr,a.temperature,a.max_forgetting,a.min_gain,a.recycle_fraction)):
        p.error("Hyperparameters must be finite")
    if (a.initial_lr<=0 or a.temperature<=0 or min(a.max_forgetting,a.min_gain)<0
            or not 0 <= a.recycle_fraction <= 1):
        p.error("Invalid learning rate, temperature, selection threshold or reset fraction")
    if a.seeds and (not a.compare or len(set(a.seeds))!=len(a.seeds)):
        p.error("--seeds requires --compare and distinct values")
    if a.compare and (a.stop_after is not None or a.profile_only or a.profile_step):
        p.error("Comparison requires complete runs")
    if a.profile_step and (a.profile_only or a.resume or a.init_checkpoint or a.growth):
        p.error("--profile-step measures one update from scratch at the requested final size")
    if a.growth is not None and (not 1 <= a.growth < float("inf") or a.method != "combined"
                                 or not a.sleep_steps or a.compare):
        p.error("--growth requires a finite factor >= 1, combined training and a sleep phase outside --compare")
    return a


def compare(args):
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    with lock_run(root):
        return compare_arms(args, root)


def compare_arms(args, root):
    rows = []
    for seed in args.seeds or [args.seed]:
        for method, strategy in ARMS:
            arm = copy.copy(args)
            arm.seed, arm.method, arm.strategy = seed, method, strategy
            if strategy=="fixed":
                arm.lineages = 1
            arm.output = str(root / f"seed-{seed}" / f"{method}-{strategy}")
            arm.resume = args.resume and (Path(arm.output)/"state.pt").exists()
            res = run(arm)
            rows.append(dict(seed=seed, method=method, strategy=strategy, score=res["mean_score"],
                             steps=res["training_steps"], updates=res["optimizer_updates"],
                             input_tokens=res["training_input_tokens"], targets=res["training_targets"]))
    budgets = {(r["steps"],r["input_tokens"]) for r in rows}
    if len(budgets)!=1:
        raise RuntimeError("Mismatched student training budget")
    summaries = []
    for method,strategy in ARMS:
        scores = [r["score"] for r in rows if (r["method"],r["strategy"])==(method,strategy)]
        summaries.append(dict(method=method,strategy=strategy,n=len(scores),mean=statistics.mean(scores),
                              sd=statistics.stdev(scores) if len(scores)>1 else None))
    atomic(root/"comparison.json", lambda p:p.write_text(json.dumps(dict(runs=rows,summary=summaries),indent=2),
                                                         encoding="utf-8"))


if __name__ == "__main__":
    args = parse_args()
    if args.compare:
        compare(args)
    else:
        run(args)

