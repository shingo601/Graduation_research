"""Print RQ1-style code-only F1 tables from completed evaluate_encoders runs."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if __file__ != "<stdin>":  # Also runnable as python - from the experiment root.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.code_ensemble import summarize_folds
from scripts.evaluate_encoders import MODES
from shared.common import N_REP


# Table III display order, applied here to the code-only experiment.
AGENT_NAMES = {
    "OpenAI_Codex": "OpenAI Codex",
    "Copilot": "GitHub Copilot",
    "Devin": "Devin",
    "Cursor": "Cursor",
    "Claude_Code": "Claude Code",
}
OVERALL = ["weighted_f1", "macro_f1"]
PER_AGENT = [f"f1_{name}" for name in AGENT_NAMES]


def load_runs(runs):
    """Return validated, unrounded split results shared by the tables and plots."""
    selected = None
    frames = []
    dimensions = {}
    expected = [(i + 1, i // 5 + 1, i % 5 + 1) for i in range(5 * N_REP)]
    for run in runs:
        if not (run / "summary.csv").exists():
            print(f"集計対象外（summary.csv がありません） {run}", file=sys.stderr)
            continue
        prs = pd.read_csv(run / "selected_prs.csv", usecols=["pr_id", "agent"])
        if not prs.pr_id.is_unique or prs.pr_id.isna().any() or set(prs.agent) != set(AGENT_NAMES):
            raise ValueError(f"{run} のPR IDまたはエージェントラベルを確認してください")
        if selected is None:
            selected = prs
        if not selected.equals(prs):
            raise ValueError(f"{run} のPR、並び順または正解ラベルが一致しません")

        summary = pd.read_csv(run / "summary.csv").set_index("encoder", verify_integrity=True)
        folds = pd.read_csv(run / "fold_metrics.csv")
        if set(folds.encoder) != set(summary.index):
            raise ValueError(f"{run} の集計値と分割別データのモデルが一致しません")
        for name, rows in folds.groupby("encoder", sort=False):
            if name in dimensions:
                raise ValueError(f"{name} が重複しています。採用する実行フォルダを1つ指定してください")
            for key in ("mode", "max_length"):
                if not rows[key].eq(summary.loc[name, key]).all():
                    raise ValueError(f"{run} の {name} の {key} が summary.csv と一致しません")
            splits = rows.sort_values("split")[["split", "repeat", "fold"]]
            if list(splits.itertuples(index=False, name=None)) != expected:
                raise ValueError(f"{run} の {name} の分割に不足か重複があります")
            if not (rows.train_prs + rows.test_prs == len(prs)).all():
                raise ValueError(f"{run} の {name} のPR数が一致しません")
            if not rows[OVERALL + PER_AGENT].apply(lambda col: col.between(0, 1)).all().all():
                raise ValueError(f"{run} の {name} のF1に欠損または範囲外の値があります")
            if not np.allclose(rows[OVERALL].mean(), summary.loc[name, OVERALL].astype(float)):
                raise ValueError(f"{run} の {name} のF1平均が summary.csv と一致しません")
            dimensions[name] = int(summary.loc[name, "dimensions"])
        frames.append(folds)

    if not dimensions:
        raise ValueError("評価が完了したモデルがありません")
    folds = pd.concat(frames, ignore_index=True)
    if not folds["mode"].isin(MODES).all() or len(folds[["mode", "max_length"]].drop_duplicates()) != 1:
        raise ValueError("評価モードまたは入力上限が異なる実験は別々に集計してください")
    return folds, selected, dimensions


def collect(runs):
    folds, selected, dimensions = load_runs(runs)
    scores = summarize_folds(folds, "encoder", OVERALL + PER_AGENT).set_index("encoder")
    order = folds.groupby("encoder").weighted_f1.mean().sort_values(ascending=False).index
    scores["dimensions"] = pd.Series(dimensions)
    return scores.loc[order], selected, folds["mode"].iloc[0], folds.max_length.iloc[0]


def report(runs):
    scores, prs, mode, length = collect(runs)
    counts = prs.agent.value_counts()
    lines = [
        "# コードの追加行によるAIコーディングエージェントの識別",
        "",
        f"{len(prs):,}件のPRを対象に、{len(scores)}モデルを評価した。"
        f"入力上限は{length}トークンとし、層化5分割交差検証を{N_REP}回繰り返した。",
        "各分割の訓練データだけで標準化の統計量を求めた（`leakage_free`）。" if mode == "leakage_free"
        else "分割前に全PRで標準化した（`legacy_reproduction`）。",
        "",
        "## 表1　コード単体の識別性能",
        "",
        "| エンコーダー | 次元数 | Weighted F1 | Macro F1 |",
        "|---|---:|---:|---:|",
    ]
    for name, row in scores.iterrows():
        values = [f"{row[m + '_mean']:.3f} ± {row[m + '_ci95_halfwidth']:.3f}" for m in OVERALL]
        lines.append(f"| {name} | {int(row.dimensions)} | {' | '.join(values)} |")
    lines += [
        "",
        "平均 ± 95%信頼区間の半幅。AgenTagの再現コードに合わせ、分割間の標本標準偏差に"
        f" 1.96 / √{5 * N_REP} を掛けた。分割間には依存があるため、この区間からモデル間の有意差は判定しない。",
        "",
        "## 表2　エージェント別F1の平均",
        "",
        "| エンコーダー | " + " | ".join(f"{label}（{counts[key]:,}件）" for key, label in AGENT_NAMES.items()) + " |",
        "|---|" + "---:|" * len(PER_AGENT),
    ]
    for name, row in scores.iterrows():
        lines.append(f"| {name} | " + " | ".join(f"{row[m + '_mean']:.3f}" for m in PER_AGENT) + " |")
    lines += [
        "",
        "[AgenTagのRQ1](https://arxiv.org/html/2608.00966v1) のコード単体・教師あり対照学習に"
        "対象を絞った。表2は原論文のTable IIIに合わせてエージェントを並べ、コード単体の結果を示した。",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="evaluate_encoders.py の出力フォルダ")
    args = parser.parse_args()
    try:
        print(report(args.runs))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
