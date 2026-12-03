import json
import urllib.request
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

URL = "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json"
DATA = Path("data/alpaca_data.json")


def load():
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, DATA)
    return json.loads(DATA.read_text())


def word_lengths(records):
    return np.array([len((r["instruction"] + " " + r["input"]).split()) for r in records])


def plot(lengths, path):
    plt.rcParams.update({"font.size": 8})
    fig, ax = plt.subplots(figsize=(3.4, 2.2), dpi=220)
    ax.hist(lengths, bins=np.arange(0, 101, 2), color="#2a78d6", edgecolor="white", linewidth=0.4)
    ax.axvline(np.percentile(lengths, 99), color="#52514e", linestyle="--", linewidth=0.8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("prompt length (words)")
    ax.set_ylabel("prompts")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")


def write_macros(records, lengths, path):
    pairs = [(r["instruction"], r["input"]) for r in records]
    stats = {
        "PromptN": f"{len(records):,}".replace(",", "{,}"),
        "PromptWithInput": f"{sum(1 for r in records if r['input'].strip()):,}".replace(",", "{,}"),
        "PromptDup": str(len(pairs) - len(set(pairs))),
        "PromptMean": f"{lengths.mean():.0f}",
        "PromptMedian": f"{np.median(lengths):.0f}",
        "PromptPNinetyNine": f"{np.percentile(lengths, 99):.0f}",
        "PromptMax": str(lengths.max()),
    }
    path.write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in stats.items()))


def main():
    records = load()
    lengths = word_lengths(records)
    Path("figs").mkdir(exist_ok=True)
    Path("report/generated").mkdir(parents=True, exist_ok=True)
    plot(lengths, "figs/prompt.png")
    write_macros(records, lengths, Path("report/generated/prompt.tex"))


if __name__ == "__main__":
    main()
