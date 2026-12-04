"""Every figure in the README, rebuilt from the CSV files in results/."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .experiments import read_csv  # noqa: E402

INK = "#1f2933"
BLUE = "#2f6fdf"
ORANGE = "#e8833a"
GREEN = "#2e9e6b"
RED = "#d64545"
GREY = "#9aa5b1"
PURPLE = "#7b5ea7"
FAMILY = {"classical": GREY, "quantum": PURPLE}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GREY,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.grid": True,
        "grid.color": "#e4e7eb",
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "figure.dpi": 100,
    }
)

TITLES = {
    "breast_cancer": "Breast cancer (real data, 6 qubits)",
    "ad_hoc_2q": "Ad hoc data, 2 qubits",
    "ad_hoc_3q": "Ad hoc data, 3 qubits",
}


def _save(fig, out: Path, name: str, rect=(0, 0, 1, 1)) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.svg"
    fig.tight_layout(rect=rect)
    fig.savefig(path, format="svg", metadata={"Date": None})
    plt.close(fig)
    return path


def benchmark(results: Path, out: Path) -> Path:
    summary = [r for r in read_csv(results / "summary.csv") if r["metric"] == "accuracy"]
    datasets = list(dict.fromkeys(r["dataset"] for r in summary))
    heights = [len([r for r in summary if r["dataset"] == d]) for d in datasets]
    fig, axes = plt.subplots(
        len(datasets),
        1,
        figsize=(9, 0.42 * sum(heights) + 2),
        gridspec_kw={"height_ratios": heights},
    )
    for ax, ds in zip(axes, datasets, strict=True):
        rows = sorted((r for r in summary if r["dataset"] == ds), key=lambda r: r["mean"])
        y = np.arange(len(rows))
        ax.barh(
            y,
            [r["mean"] for r in rows],
            xerr=[r["sd"] for r in rows],
            color=[FAMILY[r["family"]] for r in rows],
            height=0.65,
            error_kw={"ecolor": INK, "lw": 1, "capsize": 2},
        )
        ax.set_yticks(y, [r["model"] for r in rows])
        for yi, r in zip(y, rows, strict=True):
            note = f"{r['mean']:.3f}"
            if r["model"] == r["best_classical"]:
                note += "   best classical"
            elif r["family"] == "quantum":
                note += f"   p = {r['p_corrected']:.2g}"
            ax.text(
                1.012,
                yi,
                note,
                va="center",
                fontsize=8,
                color=INK,
                transform=ax.get_yaxis_transform(),
            )
        low = min(r["mean"] - r["sd"] for r in rows)
        ax.set_xlim(max(0.0, np.floor(low * 20) / 20), 1.0)
        ax.set_title(TITLES.get(ds, ds), loc="left")
        ax.grid(axis="y", visible=False)
    axes[-1].set_xlabel("test accuracy (mean and sd over 15 outer folds)")
    from matplotlib.patches import Patch

    fig.legend(
        handles=[Patch(color=GREY, label="classical"), Patch(color=PURPLE, label="quantum")],
        loc="lower right",
        ncol=2,
    )
    return _save(fig, out, "benchmark", rect=(0, 0.02, 0.86, 1))


def concentration(results: Path, out: Path) -> Path:
    kern = read_csv(results / "concentration_kernel.csv")
    acc = read_csv(results / "concentration_accuracy.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.6))
    styles = {
        ("fidelity", 1.0): (RED, "-", "fidelity kernel, bandwidth 1"),
        ("fidelity", 0.1): (RED, "--", "fidelity kernel, bandwidth 0.1"),
        ("projected", 1.0): (BLUE, "-", "projected kernel, bandwidth 1"),
        ("projected", 0.1): (BLUE, "--", "projected kernel, bandwidth 0.1"),
    }
    for (kind, b), (colour, ls, label) in styles.items():
        pts = [r for r in kern if r["kernel"] == kind and r["bandwidth"] == b]
        ax.plot(
            [r["qubits"] for r in pts],
            [r["var_offdiag"] for r in pts],
            ls,
            marker="o",
            color=colour,
            label=label,
        )
    n = np.arange(2, 15)
    ax.plot(n, 2.0 ** (-2 * n), ":", color=GREY, label="2^(-2n) for reference")
    ax.set_yscale("log")
    ax.set(
        xlabel="qubits (PCA components)",
        ylabel="variance of off-diagonal kernel values",
        title="Kernel concentration: values collapse as qubits grow",
    )
    ax.legend(fontsize=8)
    colours = {
        "quantum kernel, bandwidth 1": RED,
        "quantum kernel, bandwidth tuned": PURPLE,
        "projected kernel, tuned": BLUE,
        "RBF SVM": GREY,
    }
    for name, colour in colours.items():
        pts = [r for r in acc if r["model"] == name]
        bx.errorbar(
            [r["qubits"] for r in pts],
            [r["accuracy"] for r in pts],
            yerr=[r["sd"] for r in pts],
            marker="o",
            capsize=2,
            color=colour,
            label=name,
        )
    bx.axhline(357 / 569, color=INK, ls=":", lw=1)
    bx.text(14, 357 / 569 + 0.01, "always 'benign'", ha="right", fontsize=8)
    bx.set(
        xlabel="qubits (PCA components)",
        ylabel="test accuracy (5-fold CV)",
        title="Tuning the bandwidth rescues the quantum kernel",
    )
    bx.legend(fontsize=8, loc="center right")
    return _save(fig, out, "concentration")


def kernel_matrices(results: Path, out: Path) -> Path:
    rows = read_csv(results / "kernel_matrices.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, b in zip(axes, (1.0, 0.05), strict=True):
        pts = [r for r in rows if r["bandwidth"] == b]
        m = int(np.sqrt(len(pts)))
        k = np.zeros((m, m))
        for r in pts:
            k[r["i"], r["j"]] = r["k"]
        im = ax.imshow(k, cmap="magma", vmin=0, vmax=1)
        ax.axhline(m / 2 - 0.5, color="white", lw=0.8)
        ax.axvline(m / 2 - 0.5, color="white", lw=0.8)
        ax.set_title(f"bandwidth {b:g}")
        ax.set_xticks([m / 4, 3 * m / 4], ["benign", "malignant"])
        ax.set_yticks([m / 4, 3 * m / 4], ["benign", "malignant"])
        ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.8, label="k(x, x')")
    fig.suptitle("12-qubit fidelity kernel on 80 patients", fontweight="bold")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "kernel_matrices.svg"
    fig.savefig(path, format="svg", metadata={"Date": None}, bbox_inches="tight")
    plt.close(fig)
    return path


def shot_noise(results: Path, out: Path) -> Path:
    rows = read_csv(results / "shot_noise.csv")
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for (n, b), colour in (((6, 0.05), PURPLE), ((12, 0.02), ORANGE)):
        pts = [r for r in rows if r["qubits"] == n and r["bandwidth"] == b]
        finite = [r for r in pts if r["shots"] != "exact"]
        exact = next(r for r in pts if r["shots"] == "exact")
        ax.errorbar(
            [r["shots"] for r in finite],
            [r["accuracy"] for r in finite],
            yerr=[r["sd"] for r in finite],
            marker="o",
            capsize=2,
            color=colour,
            label=f"{n} qubits, bandwidth {b:g} (mean kernel value "
            f"{exact['mean_offdiag_kernel']:.2g})",
        )
        ax.axhline(exact["accuracy"], color=colour, ls="--", lw=1)
    ax.axhline(357 / 569, color=INK, ls=":", lw=1)
    ax.text(10, 357 / 569 + 0.01, "always 'benign'", fontsize=8)
    ax.set_xscale("log")
    ax.set(
        xlabel="shots per kernel entry (dashed: exact kernel)",
        ylabel="test accuracy",
        title="Every kernel entry is a measurement: shot noise",
    )
    ax.legend(fontsize=8, loc="lower right")
    ax.set_ylim(0.6, 1.0)
    return _save(fig, out, "shot_noise")


def barren_plateaus(results: Path, out: Path) -> Path:
    rows = read_csv(results / "barren_plateaus.csv")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    styles = {
        ("local", "2 layers"): (BLUE, "-"),
        ("local", "n layers"): (BLUE, "--"),
        ("global", "2 layers"): (RED, "-"),
        ("global", "n layers"): (RED, "--"),
    }
    for (obs, depth), (colour, ls) in styles.items():
        pts = [r for r in rows if r["observable"] == obs and r["depth"] == depth]
        label = f"{'<Z_0> (local)' if obs == 'local' else '<Z...Z> (global)'}, {depth}"
        ax.plot(
            [r["qubits"] for r in pts],
            [r["grad_variance"] for r in pts],
            ls,
            marker="o",
            color=colour,
            label=label,
        )
    ax.set_yscale("log")
    ax.set(
        xlabel="qubits",
        ylabel="Var[ dC / d theta_1 ] over random parameters",
        title="Barren plateaus: gradients vanish with qubits",
    )
    ax.legend(fontsize=9)
    return _save(fig, out, "barren_plateaus")


def training_curves(results: Path, out: Path) -> Path:
    rows = read_csv(results / "training_curves.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for layers, colour in ((1, GREY), (2, PURPLE), (4, BLUE)):
        pts = [r for r in rows if r["layers"] == layers]
        ax.plot(
            [r["epoch"] for r in pts],
            [r["loss"] for r in pts],
            color=colour,
            lw=2,
            label=f"{layers} layer(s): test accuracy {pts[0]['test_accuracy']:.3f}",
        )
    ax.set(
        xlabel="epoch (full batch, Adam, parameter-shift gradients)",
        ylabel="training cross-entropy",
        title="Training the variational classifier",
    )
    ax.legend()
    return _save(fig, out, "training_curves")


def ad_hoc(results: Path, out: Path) -> Path:
    points = read_csv(results / "ad_hoc_points.csv")
    grid = read_csv(results / "ad_hoc_grid.csv")
    m = int(np.sqrt(len(grid)))
    x1 = np.array([r["x1"] for r in grid]).reshape(m, m)
    x2 = np.array([r["x2"] for r in grid]).reshape(m, m)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
    panels = (
        ("truth", "the labelling rule (white: inside the gap)"),
        ("quantum", "quantum kernel's decision"),
        ("rbf", "RBF SVM's decision"),
    )
    for ax, (key, title) in zip(axes, panels, strict=True):
        z = np.array([r[key] for r in grid]).reshape(m, m)
        # the labelling rule is undefined inside the gap: leave it blank
        z = np.where(np.abs(z) < 0.3, np.nan, np.sign(z)) if key == "truth" else np.sign(z)
        ax.pcolormesh(x1, x2, z, cmap="coolwarm", vmin=-1.5, vmax=1.5, shading="auto")
        for label, colour in ((0, BLUE), (1, RED)):
            pts = [p for p in points if p["label"] == label]
            ax.scatter(
                [p["x1"] for p in pts],
                [p["x2"] for p in pts],
                s=8,
                color=colour,
                edgecolor="white",
                linewidth=0.4,
            )
        ax.set(title=title, xlabel="x1", xlim=(0, 2 * np.pi), ylim=(0, 2 * np.pi))
        ax.grid(False)
    axes[0].set_ylabel("x2")
    return _save(fig, out, "ad_hoc")


def build_all(results: Path, out: Path) -> list[Path]:
    return [
        benchmark(results, out),
        concentration(results, out),
        kernel_matrices(results, out),
        shot_noise(results, out),
        barren_plateaus(results, out),
        training_curves(results, out),
        ad_hoc(results, out),
    ]
