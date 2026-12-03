import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

TRAIN_BATCHES = [1, 4, 16]
THRESHOLD = 0.15
BOUNDS = ([np.log(1e-6), np.log(1e9), np.log(1e9)], [np.log(1.0), np.log(1e13), np.log(1e16)])


def predict(theta, batch, context, meta):
    t0, bandwidth, flops = theta
    memory = (meta["weight_bytes"] + batch * context * meta["kv_bytes_per_token"]) / bandwidth
    compute = 2 * meta["params"] * batch / flops
    return t0 + np.maximum(memory, compute)


def fit(df, meta):
    observed = df.step_ms.values / 1000
    batch, context = df.batch.values, df.context.values

    def residual(x):
        return (predict(np.exp(x), batch, context, meta) - observed) / observed

    best = None
    for bw_scale, flops_scale in [(1, 1), (0.1, 1), (1, 0.1), (10, 10)]:
        start = np.log([max(observed.min() * 0.5, 2e-6), 2e11 * bw_scale, 1e13 * flops_scale])
        result = least_squares(residual, start, bounds=BOUNDS, x_scale="jac")
        if best is None or result.cost < best.cost:
            best = result
    return np.exp(best.x)


def with_error(df, theta, meta):
    pred = predict(theta, df.batch.values, df.context.values, meta) * 1000
    return df.assign(pred_ms=pred, error=np.abs(pred - df.step_ms) / df.step_ms)


def plot(train, test, theta, meta, path):
    plt.rcParams.update({"font.size": 8})
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.5), dpi=220)
    low = min(train.step_ms.min(), test.step_ms.min()) * 0.8
    high = max(train.step_ms.max(), test.step_ms.max()) * 1.25
    line = np.array([low, high])
    left.plot(line, line, color="#52514e", linewidth=0.8)
    left.plot(line, line * (1 + THRESHOLD), color="#52514e", linewidth=0.6, linestyle="--")
    left.plot(line, line * (1 - THRESHOLD), color="#52514e", linewidth=0.6, linestyle="--")
    left.scatter(train.step_ms, train.pred_ms, s=10, color="#9a9894", label="train")
    left.scatter(test.step_ms, test.pred_ms, s=10, color="#2a78d6", label="held-out")
    left.set_xscale("log")
    left.set_yscale("log")
    for axis in (left.xaxis, left.yaxis):
        axis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    left.set_xticks([100, 200, 400, 800])
    left.set_yticks([100, 200, 400, 800])
    left.set_xlabel("measured step time (ms)")
    left.set_ylabel("predicted step time (ms)")
    left.legend(frameon=False)
    both = pd.concat([train, test])
    contexts = sorted(both.context.unique())
    shown = sorted({contexts[0], contexts[len(contexts) // 2], contexts[-1]})
    colors = dict(zip(shown, ["#9ec5f4", "#4b92e6", "#1c5aa8"]))
    grid = np.arange(1, both.batch.max() + 1)
    for context in shown:
        part = both[both.context == context]
        right.scatter(part.batch, part.step_ms, s=10, color=colors[context])
        right.plot(grid, predict(theta, grid, context, meta) * 1000, color=colors[context], label=f"L={context}")
    right.set_xlabel("batch size B")
    right.set_ylabel("step time (ms)")
    right.legend(frameon=False)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")


def rates(df, meta):
    low, high = df.context.min(), df.context.max()
    base = df[df.context == low].set_index("batch").step_ms
    top = df[df.context == high].set_index("batch").step_ms
    batches = base.index.intersection(top.index)
    base, top = base.loc[batches], top.loc[batches]
    flops = 2 * meta["params"] * batches.values / (base.values / 1000) / 1e9
    kv_bytes = batches.values * (high - low) * meta["kv_bytes_per_token"]
    kv_rate = kv_bytes / ((top.values - base.values) / 1000) / 1e9
    weight_rate = meta["weight_bytes"] / (base.iloc[0] / 1000) / 1e9
    return batches.values, base.values, flops, kv_rate, weight_rate, low, high


def write_macros(df, train, test, theta, meta, path):
    worst = test.loc[test.error.idxmax()]
    median_test = test.error.median()
    batches, base, flops, kv_rate, weight_rate, low, high = rates(df, meta)
    rows = "".join(f"{b} & {t:.1f} & {f:.1f} & {k:.1f} \\\\\n" for b, t, f, k in zip(batches, base, flops, kv_rate))
    Path("report/generated/rates.tex").write_text(rows + "\\hline\n")
    macros = {
        "Device": meta["device"],
        "ModelName": meta["model"],
        "Dtype": meta["dtype"],
        "WeightGB": f"{meta['weight_bytes'] / 1e9:.2f}",
        "KVKiB": f"{meta['kv_bytes_per_token'] / 1024:.0f}",
        "NRuns": str(len(train) + len(test)),
        "NTrain": str(len(train)),
        "NTest": str(len(test)),
        "TZero": f"{theta[0] * 1000:.1f}",
        "BWFit": f"{theta[1] / 1e9:.0f}",
        "FFit": f"{theta[2] / 1e9:.0f}",
        "TrainErr": f"{100 * train.error.median():.1f}",
        "TestErr": f"{100 * median_test:.1f}",
        "TestMax": f"{100 * worst.error:.1f}",
        "TestMaxB": str(int(worst.batch)),
        "TestMaxL": str(int(worst.context)),
        "OverTest": str(int((test.error > THRESHOLD).sum())),
        "LowL": str(int(low)),
        "HighL": str(int(high)),
        "FlopsMin": f"{flops.min():.0f}",
        "FlopsMax": f"{flops.max():.0f}",
        "FlopsMaxB": str(int(batches[flops.argmax()])),
        "KVRate": f"{np.median(kv_rate):.1f}",
        "WeightRate": f"{weight_rate:.1f}",
        "Verdict": "met" if median_test < THRESHOLD else "not met",
    }
    path.write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    Path("results/metrics.json").write_text(json.dumps(macros, indent=2))


def main():
    df = pd.read_csv("results/results.csv")
    meta = json.loads(Path("results/meta.json").read_text())
    is_train = df.batch.isin(TRAIN_BATCHES)
    theta = fit(df[is_train], meta)
    train = with_error(df[is_train], theta, meta)
    test = with_error(df[~is_train], theta, meta)
    Path("figs").mkdir(exist_ok=True)
    Path("report/generated").mkdir(parents=True, exist_ok=True)
    plot(train, test, theta, meta, "figs/fit.png")
    write_macros(df, train, test, theta, meta, Path("report/generated/fit.tex"))
    print(f"t0={theta[0] * 1000:.2f}ms bandwidth={theta[1] / 1e9:.0f}GB/s flops={theta[2] / 1e9:.0f}GFLOPS")
    print(f"median error train={100 * train.error.median():.1f}% test={100 * test.error.median():.1f}%")


if __name__ == "__main__":
    main()
