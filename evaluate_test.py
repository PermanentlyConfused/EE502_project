from __future__ import annotations

import argparse

from screening import config as C
from screening.harness import bundle_path, evaluate, load_test_set, write_results

ALL_MODELS = ("hmm", "lda", "logreg", "random_forest", "svm")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", nargs="+", default=list(C.LABELS), choices=C.LABELS)
    ap.add_argument("--models", nargs="+", default=list(ALL_MODELS), choices=ALL_MODELS)
    args = ap.parse_args()

    missing = [(l, m) for l in args.labels for m in args.models if not bundle_path(l, m).exists()]
    if missing:
        raise SystemExit("missing bundles (run train.py first): " + ", ".join(f"{l}/{m}" for l, m in missing))

    ts = load_test_set(with_frames="hmm" in args.models)
    print(f"{len(ts.children)} test children, {len(ts.static)} recordings")
    rows, scores = [], {}
    for label in args.labels:
        print(f"\n== {label}: {int(ts.pheno[label].sum())} positive test children "
              f"(always-negative accuracy {1 - ts.pheno[label].mean():.3f})")
        for model in args.models:
            row, s, _ = evaluate(label, model, ts)
            rows.append(row)
            scores[(label, model)] = s
            print(f"  {model:>13}: AUC {row['test_auc']:.3f} [{row['test_auc_lo']:.3f}, {row['test_auc_hi']:.3f}]"
                  f"  PR-AUC {row['test_pr_auc']:.3f}  age+sex {row['baseline_test_auc']:.3f}"
                  f" (diff {row['auc_minus_baseline']:+.3f} [{row['diff_lo']:+.3f}, {row['diff_hi']:+.3f}])"
                  f"  CV {row['cv_auc']:.3f}"
                  f"  sens {row['test_sensitivity']:.2f} spec {row['test_specificity']:.2f}"
                  f"  TP {row['test_tp']} FP {row['test_fp']} FN {row['test_fn']} TN {row['test_tn']}")
    write_results(rows, scores)
    print(f"\nwrote {C.TEST_RESULTS / 'test_results.csv'}")


if __name__ == "__main__":
    main()
