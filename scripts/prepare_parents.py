"""Prepare a shared Auto, its cached regions and the two parent initializations."""
import argparse
from pathlib import Path

from training.parents import ROOT, cache_auto, fit, parent_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="Private run directory. A separate subdirectory is used for each seed.")
    parser.add_argument("--seed", type=int, choices=[2026, 2027, 2028], required=True)
    parser.add_argument("--stage", choices=["all", "auto_unet", "cache", "cache-val", "prompt_unet",
                                           "gt_n1", "mix_n1"], default="all")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    data = args.data_root.expanduser().resolve()
    dest = args.output.expanduser().resolve() / str(args.seed)
    if any(p.is_relative_to(ROOT) for p in (data, dest, (data / "auto").resolve())):
        parser.error("Choose private storage outside this checkout")
    tasks = ("auto_unet", "cache", "prompt_unet", "gt_n1", "mix_n1")
    for task in tasks if args.stage == "all" else (args.stage,):
        print(f"Seed {args.seed} · {task}", flush=True)
        if task in ("cache", "cache-val"):
            cfg = parent_config(data, args.seed, "auto_unet")
            cfg["device"] = args.device
            cache_auto(cfg, dest / "auto_unet/best_dice.pth", data / "auto" / str(args.seed),
                       validation_only=task == "cache-val")
        elif task in ("gt_n1", "mix_n1"):
            cfg = parent_config(data, args.seed, "parent", task)
            cfg["device"] = args.device
            fit(cfg, dest / task, dest / "prompt_unet/best_dice.pth")
        else:
            cfg = parent_config(data, args.seed, task)
            cfg["device"] = args.device
            fit(cfg, dest / task)


if __name__ == "__main__":
    main()
