"""Extra analyses for the final report (Sections 7 and 8), computed from the saved test predictions.

Run from the repository root, after the three commands in the README:

    python -m src.extra_analysis

Makes no API calls. Writes CSV files to results/analysis/ and prints a summary:

1. Each LLM configuration against the baseline: Holm-adjusted McNemar p-values and a paired bootstrap
   95% interval for the accuracy difference (10,000 resamples of the 500 test articles, seed 0).
2. Each LLM with 0, 12, and 48 examples against itself (paired McNemar).
3. Error breakdown per configuration: errors per true topic and Business <-> Sci/Tech confusions.
4. Error groups: articles every configuration got wrong, articles only the LLMs fixed or broke.
5. Exploratory: what happens if only the baseline's low-confidence articles go to an LLM. The threshold
   is applied on the test split itself, so this is a hypothesis to test on validation, not a result.
6. How many test articles a paired test would need to detect the best observed gain.
7. Other numbers quoted in the report: tokens, Llama latency per provider, baseline confidence, grid sensitivity.
8. The text of selected test articles, for the error analysis (console only; no article text is saved).
"""

import math

import numpy as np
import pandas as pd

from src.data import LABEL_NAMES, REPO_ROOT

RESULTS = REPO_ROOT / "results"
OUT = RESULTS / "analysis"
BASELINE = "TF-IDF + LR"
LLMS = ("gpt-4o-mini", "llama-3.3-70b")
SHOTS = (0, 12, 48)
SEED = 0
N_BOOTSTRAP = 10_000

# Test articles quoted in the error analysis (Section 8.1): row IDs in the AG News test file.
EXAMPLE_IDS = {
    "all seven wrong, same label, baseline confident (likely label noise)": [196, 2028, 3063, 3671, 2095],
    "baseline right, all six LLM configurations wrong": [716, 6864, 2386],
    "Sci/Tech called Business by GPT-4o-mini without examples, fixed by 48 examples": [1784, 6768, 758],
}


def load_all() -> dict[str, pd.DataFrame]:
    """Return every configuration's test predictions, indexed by article ID in the baseline's order."""
    base = pd.read_csv(RESULTS / "baseline" / "test_predictions.csv").set_index("id")
    runs = {BASELINE: base}
    for model in LLMS:
        for shots in SHOTS:
            path = RESULTS / "llm" / f"test_predictions_{model}_{shots}_shot.csv"
            runs[f"{model} {shots}"] = pd.read_csv(path).set_index("id").loc[base.index]
    return runs


def mcnemar(only_a: int, only_b: int) -> float:
    """Exact two-sided McNemar p-value from the two discordant counts (same formula as the comparison script)."""
    n = only_a + only_b
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n) if n else 1.0


def holm(p_values: pd.Series) -> pd.Series:
    """Holm step-down adjusted p-values."""
    order = p_values.sort_values()
    m, running, adjusted = len(order), 0.0, {}
    for rank, (key, p) in enumerate(order.items()):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[key] = running
    return pd.Series(adjusted)[p_values.index]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load_all()
    correct = pd.DataFrame({name: (df.true_label == df.predicted_label) for name, df in runs.items()})
    llm_names = [name for name in runs if name != BASELINE]
    base_ok = correct[BASELINE]

    # 1. Against the baseline: Holm and paired bootstrap.
    rng = np.random.default_rng(SEED)
    resamples = rng.integers(0, len(correct), size=(N_BOOTSTRAP, len(correct)))
    rows = []
    for name in llm_names:
        only_llm, only_base = int((correct[name] & ~base_ok).sum()), int((~correct[name] & base_ok).sum())
        diff = correct[name].to_numpy(float) - base_ok.to_numpy(float)
        boot = diff[resamples].mean(axis=1) * 100
        rows.append({"configuration": name, "points_above_baseline": diff.mean() * 100,
                     "boot_ci_low": np.percentile(boot, 2.5), "boot_ci_high": np.percentile(boot, 97.5),
                     "only_llm_correct": only_llm, "only_baseline_correct": only_base,
                     "p_value": mcnemar(only_llm, only_base)})
    vs_base = pd.DataFrame(rows).set_index("configuration")
    vs_base["p_holm"] = holm(vs_base.p_value)
    vs_base.to_csv(OUT / "test_vs_baseline_holm_bootstrap.csv")
    print("== 1. LLM configurations against the baseline ==")
    print(vs_base.round(3).to_string())

    # 2. Each LLM against itself across shot counts.
    rows = []
    for model in LLMS:
        for a, b in ((0, 12), (12, 48), (0, 48)):
            ca, cb = correct[f"{model} {a}"], correct[f"{model} {b}"]
            fixed, broken = int((cb & ~ca).sum()), int((~cb & ca).sum())
            rows.append({"model": model, "from_shots": a, "to_shots": b,
                         "points_gained": (cb.mean() - ca.mean()) * 100, "articles_fixed": fixed,
                         "articles_broken": broken, "p_value": mcnemar(fixed, broken)})
    shots = pd.DataFrame(rows)
    shots.to_csv(OUT / "test_shots_paired.csv", index=False)
    print("\n== 2. More examples, same model (paired) ==")
    print(shots.round(4).to_string(index=False))

    # 3. Error breakdown.
    rows = []
    for name, df in runs.items():
        wrong = df[df.true_label != df.predicted_label]
        cross = int(((wrong.true_label == "Business") & (wrong.predicted_label == "Sci/Tech")).sum())
        back = int(((wrong.true_label == "Sci/Tech") & (wrong.predicted_label == "Business")).sum())
        rows.append({"configuration": name, "errors": len(wrong),
                     **{f"errors_true_{t}": int((wrong.true_label == t).sum()) for t in LABEL_NAMES},
                     "business_to_scitech": cross, "scitech_to_business": back,
                     "business_scitech_share": (cross + back) / len(wrong)})
    errors = pd.DataFrame(rows)
    errors.to_csv(OUT / "test_error_breakdown.csv", index=False)
    print("\n== 3. Errors per true topic and Business <-> Sci/Tech confusions ==")
    print(errors.round(3).to_string(index=False))

    # 4. Error groups.
    preds = pd.DataFrame({name: df.predicted_label for name, df in runs.items()})
    preds.insert(0, "true_label", runs[BASELINE].true_label)
    preds["baseline_confidence"] = runs[BASELINE].confidence.round(3)
    group = pd.Series("", index=correct.index)
    group[~correct.any(axis=1)] = "all seven wrong"
    group[base_ok & ~correct[llm_names].any(axis=1)] = "baseline right, all LLMs wrong"
    group[~base_ok & correct[llm_names].all(axis=1)] = "baseline wrong, all LLMs right"
    preds["group"] = group
    preds[group != ""].sort_values("group").to_csv(OUT / "test_error_groups.csv")
    gpt, llama = correct["gpt-4o-mini 48"], correct["llama-3.3-70b 48"]
    print("\n== 4. Error groups ==")
    print(f"all seven right: {int(correct.all(axis=1).sum())}, all seven wrong: {int((~correct).all(axis=1).sum())}, "
          f"all six LLM configurations wrong: {int((~correct[llm_names]).all(axis=1).sum())}")
    print(f"errors shared by GPT-4o-mini 48 and Llama 48: {int((~gpt & ~llama).sum())} "
          f"(of {int((~gpt).sum())} and {int((~llama).sum())})")
    print(group[group != ""].value_counts().to_string())

    # 5. Exploratory: send the baseline's least confident articles to GPT-4o-mini with 48 examples.
    print("\n== 5. Exploratory cascade, threshold applied on test (not a result) ==")
    confidence = runs[BASELINE].confidence
    price = runs["gpt-4o-mini 48"].cost_usd.mean() * 1000
    for threshold in (0.5, 0.6, 0.7):
        low = confidence < threshold
        cascade = np.where(low, correct["gpt-4o-mini 48"], base_ok)
        print(f"confidence < {threshold}: {int(low.sum())} articles hold {int((low & ~base_ok).sum())} of "
              f"{int((~base_ok).sum())} baseline errors; cascade accuracy {cascade.mean():.3f}, "
              f"LLM cost about ${low.mean() * price:.3f} per 1,000 articles")

    # 6. Test articles needed for the best observed gain to clear Holm's strictest threshold.
    print("\n== 6. Power of the paired test for the best observed gain (simulation) ==")
    best = vs_base.p_value.idxmin()
    n_disc = vs_base.loc[best, "only_llm_correct"] + vs_base.loc[best, "only_baseline_correct"]
    p_disc, split = n_disc / len(correct), vs_base.loc[best, "only_llm_correct"] / n_disc
    sim = np.random.default_rng(1)
    for n in (500, 750, 1000, 1500):
        hits = sum(mcnemar(b := sim.binomial(d := sim.binomial(n, p_disc), split), d - b) < 0.05 / 6
                   for _ in range(4000))
        print(f"{n:>5} test articles: power {hits / 4000:.2f} at p < 0.05/6 for {best}")

    # 7. Other numbers quoted in the report.
    print("\n== 7. Other numbers in the report ==")
    for name in llm_names:
        print(f"{name}: mean input tokens {runs[name].input_tokens.mean():,.0f}")
    for model in LLMS:
        added = (runs[f"{model} 48"].input_tokens.mean() - runs[f"{model} 0"].input_tokens.mean()) / 48
        print(f"{model}: about {added:.0f} input tokens per demonstration")
    print("Llama calls per provider (calls, mean latency in s):")
    for shots in SHOTS:
        by_provider = runs[f"llama-3.3-70b {shots}"].groupby("provider").latency_s.agg(["size", "mean"])
        print(f"  {shots} examples: " + "; ".join(f"{p} {int(r['size'])}, {r['mean']:.2f}" for p, r in by_provider.iterrows()))
    confidence = runs[BASELINE].confidence
    print(f"baseline mean confidence: {confidence[base_ok].mean():.2f} when right, {confidence[~base_ok].mean():.2f} when wrong")
    grid = pd.read_csv(RESULTS / "baseline" / "validation_grid.csv")
    best = grid.accuracy.max()
    print(f"validation grid: {len(grid)} settings, accuracy {grid.accuracy.min():.3f}-{best:.3f}, "
          f"{int((grid.accuracy >= best - 0.01).sum())} within 1 point of the best")
    for column in ("ngram_range", "min_df", "sublinear_tf", "C"):
        means = grid.groupby(column).accuracy.mean()
        print(f"  mean accuracy by {column}: " + ", ".join(f"{k}: {v:.3f}" for k, v in means.items()))

    # 8. Article text for the error analysis.
    print("\n== 8. Selected test articles ==")
    from src.data import load_split
    text = load_split("test").set_index("id").text
    for title, ids in EXAMPLE_IDS.items():
        print(f"\n-- {title} --")
        for article_id in ids:
            row = preds.loc[article_id]
            print(f"[{article_id}] true {row.true_label}; baseline {row[BASELINE]} ({row.baseline_confidence:.2f}); "
                  f"GPT-4o-mini 48 {row['gpt-4o-mini 48']}; Llama 48 {row['llama-3.3-70b 48']}\n    {text[article_id]}")
    print(f"\nWrote CSV files to {OUT}")


if __name__ == "__main__":
    main()
