"""Markdown report from the run_vscreen summary dict."""
from __future__ import annotations

from pathlib import Path


def _f(v, d=3) -> str:
    return "n/a" if v is None or v != v else f"{v:.{d}f}"


def _esc(t) -> str:
    return str(t).replace("|", "\\|")


def write_report(summary: dict, path) -> None:
    out = ["# vscreen nested-CV results", ""]
    for label, s in summary.items():
        lo, hi = s["ci"]
        lift_lo, lift_hi = s.get("lift_ci") or (None, None)
        failed = s.get("failed_candidates")
        lifts = [a - b for a, b in zip(s["auc_per_repeat"], s["baseline_auc_per_repeat"])]
        out += [
            f"## {label}", "",
            f"- Provenance: quick={s.get('quick')}, candidates_filter={s.get('candidates_filter')}, "
            f"{s.get('n_candidates')} candidates, {s.get('repeats')} repeat(s), sig={str(s.get('sig'))[:12]}",
            f"- Nested-CV AUC: {_f(s['auc_mean'])} +/- {_f(s['auc_sd'])} (SD over "
            f"{len(s['auc_per_repeat'])} repeats; per repeat: "
            f"{', '.join(_f(a) for a in s['auc_per_repeat'])})",
            f"- AutoScreener mean per-fold outer AUC: {_f(s.get('outer_auc_fold_mean'))} "
            f"(like-for-like with the candidates' mean per-fold outer AUC below)",
            f"- Bootstrap 95% CI (pooled OOF, repeat 0): [{_f(lo)}, {_f(hi)}]",
            f"- PR-AUC (repeat 0): {_f(s['pr_auc'])} (prevalence {_f(s['prevalence'])})",
            f"- Age+sex baseline AUC per repeat: {', '.join(_f(a) for a in s['baseline_auc_per_repeat'])}",
            f"- Lift over baseline per repeat: {', '.join(_f(a) for a in lifts)}",
            f"- Paired bootstrap 95% CI of lift (model AUC - baseline AUC, pooled OOF, repeat 0, "
            f"same resampled children): [{_f(lift_lo)}, {_f(lift_hi)}]",
            f"- At the inner-derived 80%-sensitivity threshold: sensitivity "
            f"{_f(s['sensitivity_mean'])}, specificity {_f(s['specificity_mean'])} (mean over folds)",
            f"- Failed candidates: {s.get('n_failed_total', 'n/a')} inner-CV failure(s) and "
            f"{s.get('n_failed_describe_total', 'n/a')} outer (descriptive) fit failure(s), summed "
            f"over folds; failed at least once: "
            f"{'n/a' if failed is None else (', '.join(_esc(c) for c in failed) or 'none')}",
            "", "### Selection frequency (outer folds)", "",
            "| choice | folds |", "|---|---|",
        ]
        out += [f"| {_esc(k)} | {v} |" for k, v in sorted(s["choice_counts"].items(), key=lambda kv: -kv[1])]
        top = s.get("top_candidates") or []
        out += ["", "### Top 15 candidates by mean per-fold outer AUC "
                "(descriptive: selecting the max is optimistic)", ""]
        if top:
            out += ["| candidate | mean per-fold outer AUC | pooled outer AUC (raw scores) |",
                    "|---|---|---|"]
            out += [f"| {_esc(t['candidate'])} | {_f(t.get('auc_fold_mean'))} | {_f(t['auc_mean'])} |"
                    for t in top]
        else:
            out += ["No per-candidate outer AUCs recorded."]
        out.append("")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(out), encoding="utf-8")
