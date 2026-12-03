"""Attack throughput / VRAM probe: pick the GPU type and batch size by measured $ per image-step.

    python infra/submit.py run bench-L40S --gpu L40S --max-minutes 15 -- bench.py --gpu-label L40S
    python bench.py --tiny                                   # CPU test

For each (model, loops, batch size, weight dtype): a few warm-up then --steps timed APGD steps on the
exp1/exp5 velocity loss ||v(x_t+d) - v(x_t)||^2 at t=0.5 (one APGD step = one forward + backward, the
unit every attack here pays). Logs s/img-step, peak VRAM and, with --price, $ per 1000 image-steps.
Uses the real dataset's text embeddings when present (prompt lengths matter little: attention runs over
the padded 256 tokens). Writes results/bench/<label>_<timestamp>.json and prints one line per config.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import torch

import attacks
import common
import models


def measure(m, x_t, text, mask, loops, bs: int, steps: int, warmup: int, dev) -> dict:
    x, tx, mk = x_t[:bs], text[:bs], mask[:bs]
    with torch.no_grad(), common.autocast(dev):
        v0 = m.predict_velocity(x, 0.5, tx, mk, loops).float()

    def loss_fn(d):
        with common.autocast(dev):
            v = m.predict_velocity(x + d, 0.5, tx, mk, loops)
        return attacks.per_sample((v.float() - v0) ** 2)

    ids = list(range(bs))
    eps = attacks.eps_model(4 / 255)
    attacks.apgd(loss_fn, x, eps, steps=warmup, init_fn=lambda r: common.fixed_uniform(ids, x.shape[1:]))
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.time()
    attacks.apgd(loss_fn, x, eps, steps=steps, init_fn=lambda r: common.fixed_uniform(ids, x.shape[1:]))
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    # steps + 1 forward/backward passes (the start is evaluated too, the last step skips its backward)
    sec = (time.time() - t0) / (steps + 1)
    return {"s_per_step": sec, "s_per_img_step": sec / bs, "peak_vram_gb": common.peak_vram_gb(dev)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", default="b16:1,b16:4,b16:6,minit2i-b16:na", help="model:loops,...")
    ap.add_argument("--bs", default="4,8,16,32")
    ap.add_argument("--weights", default="fp32,bf16", help="master weight dtypes to try")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--gpu-label", default=None, help="name for the output file (e.g. the Modal GPU type)")
    ap.add_argument("--price", type=float, default=None, help="$/h of this job (GPU + CPU + memory)")
    ap.add_argument("--data", default="coco200.pt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    common.seed_all()
    dev = common.get_device(a.device)
    label = a.gpu_label or common.gpu_name(dev)
    bss = common.parse_list(a.bs, int)
    n = max(bss)
    if a.tiny:
        d = common.fake_dataset(n, **models.TINY_DATA)
    elif common.dataset_path(a.data).exists():
        d = common.load_dataset(a.data, ids=f"0:{n}")
        if len(d["ids"]) < n:
            reps = -(-n // len(d["ids"]))
            d = {**d, **{k: torch.cat([d[k]] * reps)[:n] for k in ("images", "embeds", "masks")}}
    else:
        print("no dataset on this volume: random images, full-length random prompts", flush=True)
        d = {"images": torch.randint(0, 256, (n, 3, 512, 512), dtype=torch.uint8),
             "embeds": torch.randn(n, 256, 1024), "masks": torch.ones(n, 256, dtype=torch.long)}  # fmt: skip
    x1 = common.to_model_range(d["images"]).to(dev)
    noise = common.fixed_noise(range(n), x1.shape[1:]).to(dev)
    x_t = 0.5 * x1 + 0.5 * common.NOISE_SCALE * noise
    text, mask = d["embeds"].float().to(dev), d["masks"].to(dev)
    rows = []
    for wname in a.weights.split(","):
        cache: dict[str, models.Wrapped] = {}
        for cfg in a.configs.split(","):
            name, L = cfg.split(":")
            name = common.model_name(name, a.tiny)
            loops = None if L == "na" else int(L)
            if name not in cache:
                cache.clear()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                cache[name] = models.load(name, dev, dtype=models.WEIGHT_DTYPES[wname])
            m = cache[name]
            for bs in bss:
                row = {"gpu": label, "model": name, "loops": loops, "bs": bs, "weights": wname}
                try:
                    row.update(measure(m, x_t, text, mask, loops, bs, a.steps, a.warmup, dev))
                except torch.cuda.OutOfMemoryError:
                    row["oom"] = True
                    torch.cuda.empty_cache()
                if a.price and "s_per_img_step" in row:
                    row["usd_per_1k_img_steps"] = row["s_per_img_step"] * 1000 / 3600 * a.price
                rows.append(row)
                print(json.dumps(row), flush=True)
                if row.get("oom"):
                    break
    out = common.RESULTS_DIR if a.out is None else common.Path(a.out)
    p = out / "bench" / f"{label}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"gpu": label, "torch": torch.__version__, "argv": sys.argv[1:], "rows": rows,
                             **common.git_info()}, indent=1))  # fmt: skip
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
