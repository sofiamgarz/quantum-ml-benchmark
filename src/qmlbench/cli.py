"""Command line: `qmlbench compare`, `qmlbench experiments`, `qmlbench figures`."""

from __future__ import annotations

import argparse
from pathlib import Path


def _compare(args) -> None:
    """A quick 5-fold comparison on one dataset (the full protocol is `experiments`)."""
    import numpy as np
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    from .data import ad_hoc, breast_cancer
    from .experiments import zoo

    ds = breast_cancer() if args.dataset == "breast_cancer" else ad_hoc(200, args.qubits)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    for name, (family, model) in zoo(ds).items():
        if args.skip_vqc and name == "variational classifier":
            continue
        acc = cross_val_score(model, ds.x, ds.y, cv=cv, scoring="accuracy")
        print(f"{family:9s} {name:38s} {np.mean(acc):.3f} ± {np.std(acc, ddof=1):.3f}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="qmlbench", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compare", help="quick 5-fold comparison of every model on one dataset")
    c.add_argument("--dataset", choices=["breast_cancer", "ad_hoc"], default="breast_cancer")
    c.add_argument("--qubits", type=int, default=2, help="qubits for the ad hoc dataset")
    c.add_argument("--skip-vqc", action="store_true", help="leave out the slowest model")
    c.set_defaults(func=_compare)

    e = sub.add_parser("experiments", help="rerun every experiment into results/ (about 40 min)")
    e.add_argument("--results", type=Path, default=Path("results"))

    def _experiments(a):
        from .experiments import run_all

        run_all(a.results)

    e.set_defaults(func=_experiments)

    f = sub.add_parser("figures", help="redraw docs/figures from results/")
    f.add_argument("--results", type=Path, default=Path("results"))
    f.add_argument("--out", type=Path, default=Path("docs/figures"))

    def _figures(a):
        from .figures import build_all

        for p in build_all(a.results, a.out):
            print("wrote", p)

    f.set_defaults(func=_figures)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
