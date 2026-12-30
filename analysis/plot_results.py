"""Plot actual summary.json results produced by python -m nreval analyze."""

from pathlib import Path
import argparse, json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def plot(input_path, output_dir):
    data = json.loads(Path(input_path).read_text(encoding="utf-8"))
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    available = {f.name for f in font_manager.fontManager.ttflist}
    for font in ["Noto Sans CJK SC", "Microsoft YaHei", "SimHei", "Arial Unicode MS"]:
        if font in available:
            plt.rcParams["font.family"] = font
            break
    plt.rcParams["axes.unicode_minus"] = False
    levels = ["知识认知", "理解应用", "操作方案生成"]
    models = list(data["level_means"])
    if data.get("overall_scores"):
        models = sorted(models, key=lambda m: data["overall_scores"][m], reverse=True)
    values = np.array([[data["level_means"][m].get(l, np.nan) for l in levels] for m in models])
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(models))
    for j, level in enumerate(levels):
        ax.bar(x + (j - 1) * 0.24, values[:, j], width=0.24, label=level)
    ax.set_xticks(x, models, rotation=30, ha="right")
    ax.set_ylabel("Score (0–10)")
    ax.set_ylim(0, 10)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "level_scores.svg")
    fig.savefig(out / "level_scores.png", dpi=200)
    plt.close(fig)
    domains = ["土地资源", "地质勘查", "国土空间规划", "测绘", "林业", "海洋"]
    lookup = {
        (r["model"], r["domain"], r["level"]): r["mean_score"] for r in data["domain_level_means"]
    }
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=True)
    for ax, domain in zip(axes.flat, domains):
        for model in models:
            ax.plot(
                levels,
                [lookup.get((model, domain, l), np.nan) for l in levels],
                marker="o",
                lw=1,
                label=model,
            )
        ax.set_title(domain)
        ax.set_ylim(0, 10)
        ax.grid(axis="y", alpha=0.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(out / "domain_profiles.svg")
    fig.savefig(out / "domain_profiles.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()
    plot(args.input, args.output)
