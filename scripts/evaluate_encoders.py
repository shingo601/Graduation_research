"""Compare frozen encoders on AgenTag RQ1 using the same PRs and 5x5 splits."""

import argparse
from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shared.encoders import ENCODERS, MAX_LENGTH, encode


MODES = ("leakage_free", "legacy_reproduction")
REFERENCE_WEIGHTED_F1 = {  # rq1.json: code
    "CodeBERT": 0.560,
    "GraphCodeBERT": 0.591,
    "MiniLM": 0.589,
}


@dataclass(frozen=True)
class ExperimentConfig:
    encoders: tuple[str, ...] = tuple(REFERENCE_WEIGHTED_F1)
    device: str = "cpu"
    mode: str = "leakage_free"
    batch_size: int | None = None
    max_length: int = MAX_LENGTH
    cache: Path | None = None
    output_dir: Path | None = None
    reference_tolerance: float = 0.005

    def __post_init__(self):
        if not self.encoders or any(name not in ENCODERS for name in self.encoders):
            raise ValueError("At least one supported encoder is required")
        if self.device not in ("cpu", "cuda"):
            raise ValueError("Device must be cpu or cuda")
        if self.mode not in MODES:
            raise ValueError(f"Unknown evaluation mode: {self.mode}")
        if self.batch_size is not None and self.batch_size < 1:
            raise ValueError("--batch-size must be positive")
        if not 5 <= self.max_length <= 512:
            raise ValueError("--max-length must be between 5 and 512 tokens")
        if not isfinite(self.reference_tolerance) or self.reference_tolerance < 0:
            raise ValueError("--reference-tolerance must be finite and non-negative")

    def batch_size_for(self, name: str) -> int:
        if self.batch_size is not None:
            return self.batch_size
        return 128 if name == "MiniLM" else 32


def run(config: ExperimentConfig):
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import RepeatedStratifiedKFold
    import torch

    from scripts.code_ensemble import (
        f1_metrics,
        load_reproduction_prs,
        reproduction_code,
        reproduction_metadata,
        score_repeated_folds,
    )
    from shared.common import AGENTS, N_REP, SEED

    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    output_dir = config.output_dir or (
        ROOT / "results" / "evaluate_encoders" / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    cache = config.cache or ROOT / "results" / "repro_emb.npz"
    cached_minilm = None
    if config.cache is not None or (config.mode == "legacy_reproduction" and cache.is_file()):
        prs, _, cached_minilm, validation = load_reproduction_prs(cache)
        print(validation["verification_scope"], flush=True)
        if config.max_length != MAX_LENGTH:
            cached_minilm = None
            print("Using cache for PR validation only because the token limit changed.", flush=True)
    else:
        prs = reproduction_code(*reproduction_metadata())
        print("PR selection reconstructed from local data without the original cache.", flush=True)

    y = pd.Categorical(prs["agent"], categories=AGENTS).codes.astype(np.int64)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=N_REP, random_state=SEED)
    splits = list(cv.split(np.zeros(len(y)), y))
    print(f"{config.mode} | {len(prs):,} PRs | {len(splits)} splits | {config.max_length} tokens", flush=True)
    if config.mode == "legacy_reproduction":
        print("Reproduction only: standardization uses all PRs before cross-validation.", flush=True)
    output_dir.mkdir(parents=True, exist_ok=False)
    prs[["eligible_index", "pr_id", "agent"]].to_csv(output_dir / "selected_prs.csv", index=False)
    texts = prs["code"].tolist()
    device = torch.device(config.device)
    rows = []
    summaries = []
    for name in dict.fromkeys(config.encoders):
        use_cache = name == "MiniLM" and cached_minilm is not None
        source = "original code_bal cache" if use_cache else "local encoding"
        print(f"{name} | {source}", flush=True)
        if use_cache:
            features = cached_minilm
        else:
            features = encode(name, texts, device, config.batch_size_for(name), max_length=config.max_length)
        if features.ndim != 2 or len(features) != len(prs) or not np.isfinite(features).all():
            raise ValueError(f"Invalid embedding matrix for {name}: {features.shape}")
        scores = score_repeated_folds(features, y, splits, mode=config.mode)

        encoder_rows = []
        for index, ((train, test), score) in enumerate(zip(splits, scores, strict=True)):
            encoder_rows.append({
                "encoder": name,
                "mode": config.mode,
                "max_length": config.max_length,
                "split": index + 1,
                "repeat": index // 5 + 1,
                "fold": index % 5 + 1,
                "train_prs": len(train),
                "test_prs": len(test),
                **f1_metrics(y[test], score.argmax(axis=1)),
            })
        rows.extend(encoder_rows)
        encoder_folds = pd.DataFrame(encoder_rows)
        weighted_f1 = encoder_folds["weighted_f1"].mean()
        reference = None
        if config.mode == "legacy_reproduction" and config.max_length == MAX_LENGTH:
            reference = REFERENCE_WEIGHTED_F1.get(name)
        delta = weighted_f1 - reference if reference is not None else None
        model_id, revision = ENCODERS[name]
        summaries.append({
            "encoder": name,
            "mode": config.mode,
            "model_id": model_id,
            "revision": None if use_cache else revision,
            "dimensions": features.shape[1],
            "max_length": config.max_length,
            "embedding_source": source,
            "weighted_f1": weighted_f1,
            "macro_f1": encoder_folds["macro_f1"].mean(),
            "reference_weighted_f1": reference,
            "delta_weighted_f1": delta,
            "reference_tolerance": config.reference_tolerance if reference is not None else None,
            "within_tolerance": abs(delta) <= config.reference_tolerance if delta is not None else None,
        })

        # Keep completed models' results if a later download or GPU run fails.
        pd.DataFrame(rows).to_csv(output_dir / "fold_metrics.csv", index=False)
        summary = pd.DataFrame(summaries)
        summary.to_csv(output_dir / "summary.csv", index=False)
    columns = ["encoder", "weighted_f1", "macro_f1"]
    if summary["within_tolerance"].notna().any():
        columns.append("within_tolerance")
    print(summary[columns].to_string(index=False, float_format="{:.6f}".format, na_rep="-"))
    print(f"Results saved to {output_dir}")


def main():
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--encoder", choices=ENCODERS, action="append",
        help="Repeat for multiple models. Defaults to the three AgenTag baselines.",
    )
    selection.add_argument("--all", action="store_true", help="Evaluate all registered encoders.")
    selection.add_argument("--list-encoders", action="store_true", help="List models and exit.")
    parser.add_argument(
        "--mode", choices=MODES, default=defaults.mode,
        help="Fit the scaler on training folds (default) or all PRs for historical reproduction.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default=defaults.device)
    parser.add_argument(
        "--batch-size", type=int, default=defaults.batch_size,
        help="Override the embedding batch size for all models (default 128 for MiniLM, 32 for others).",
    )
    parser.add_argument("--max-length", type=int, default=defaults.max_length, help="Token limit (default 256).")
    parser.add_argument("--cache", type=Path, help="Validate PRs and reuse original MiniLM vectors at 256 tokens.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--reference-tolerance", type=float, default=defaults.reference_tolerance)
    args = parser.parse_args()

    if args.list_encoders:
        for name, (model_id, _) in ENCODERS.items():
            print(f"{name:16} {model_id}")
        return

    try:
        config = ExperimentConfig(
            encoders=tuple(ENCODERS) if args.all else tuple(args.encoder or defaults.encoders),
            device=args.device,
            mode=args.mode,
            batch_size=args.batch_size,
            max_length=args.max_length,
            cache=args.cache,
            output_dir=args.output_dir,
            reference_tolerance=args.reference_tolerance,
        )
    except ValueError as error:
        parser.error(str(error))
    run(config)


if __name__ == "__main__":
    main()
