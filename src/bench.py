import argparse
import csv
import json
import platform
import statistics
import time
from pathlib import Path

import torch
from transformers import DynamicCache, Qwen2Config, Qwen2ForCausalLM

BATCHES = [1, 2, 4, 8, 16]
CONTEXTS = [16, 256, 1024, 4096]
STEPS = 16
WARMUP = 3

QWEN25_05B = dict(
    vocab_size=151936,
    hidden_size=896,
    intermediate_size=4864,
    num_hidden_layers=24,
    num_attention_heads=14,
    num_key_value_heads=2,
    max_position_embeddings=32768,
    rope_theta=1000000.0,
    rms_norm_eps=1e-6,
    hidden_act="silu",
    tie_word_embeddings=True,
)


def head_dim(cfg):
    return cfg.hidden_size // cfg.num_attention_heads


def device_name(device):
    if device == "cuda":
        return torch.cuda.get_device_name(0)
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return f"{line.split(':', 1)[1].strip()}, {torch.get_num_threads()} threads"
    except OSError:
        pass
    return f"{platform.processor() or platform.machine()}, {torch.get_num_threads()} threads"


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def timed(fn, device):
    sync(device)
    start = time.perf_counter()
    out = fn()
    sync(device)
    return out, (time.perf_counter() - start) * 1000


def build_cache(model, batch, context, device):
    cfg = model.config
    dtype = next(model.parameters()).dtype
    cache = DynamicCache()
    for layer in range(cfg.num_hidden_layers):
        keys = torch.randn(batch, cfg.num_key_value_heads, context, head_dim(cfg), device=device, dtype=dtype)
        cache.update(keys, torch.randn_like(keys), layer)
    return cache


@torch.no_grad()
def step_times(model, batch, context, steps, device):
    cache = build_cache(model, batch, context, device)
    token = torch.randint(0, model.config.vocab_size, (batch, 1), device=device)
    times = []
    for _ in range(WARMUP + steps):
        _, ms = timed(lambda: model(token, past_key_values=cache, use_cache=True), device)
        times.append(ms)
    return times[WARMUP:]


def collect(model, device, batches, contexts, steps):
    rows = []
    for batch in batches:
        for context in contexts:
            failed = False
            try:
                step_ms = statistics.median(step_times(model, batch, context, steps, device))
            except torch.cuda.OutOfMemoryError:
                failed = True
            if device == "cuda":
                torch.cuda.empty_cache()
            if failed:
                print(f"B={batch} L={context} skipped (out of memory)", flush=True)
                continue
            rows.append({"batch": batch, "context": context, "step_ms": step_ms})
            print(f"B={batch} L={context} step={step_ms:.2f}ms", flush=True)
    return rows


def describe(model):
    cfg = model.config
    params = list(model.parameters())
    return {
        "params": sum(p.numel() for p in params),
        "weight_bytes": sum(p.numel() * p.element_size() for p in params),
        "kv_bytes_per_token": 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * head_dim(cfg) * params[0].element_size(),
    }


def save(rows, meta, out):
    out = Path(out)
    out.mkdir(exist_ok=True)
    with open(out / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["batch", "context", "step_ms"])
        writer.writeheader()
        writer.writerows(rows)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(**QWEN25_05B)).to(dtype).to(device).eval()
    rows = collect(model, device, BATCHES, CONTEXTS, STEPS)
    meta = describe(model)
    meta.update(model="Qwen2.5-0.5B", device=device_name(device), dtype=str(dtype).split(".")[-1], steps=STEPS)
    save(rows, meta, args.out)


if __name__ == "__main__":
    main()
