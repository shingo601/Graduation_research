# AgenTag の卒論

先行研究（AgenTag）のCode onlyに対し、出力側にアンサンブル学習機やファインチューニングなどを加えたものです
https://arxiv.org/html/2608.00966v1
コードに対してのアンサンブル評価のスクリプトと、その実行に必要な共通ソースコードが含まれてます。

## 作成した目的

先行研究のRQ1では、code onlyの識別性能がPR本文やコミットメッセージを用いた場合より低い。そこで本実験ではMiniLM・CodeBERT・GraphCodeBERTの3も出rの予測を組み合わせて、各モデル単体で生じる誤分類を補い、識別性能を改善できるかを検証した。
実行した結果としては先行研究の重み付きF1スコアは0.558に対して、アンサンブル学習機をかけたものでは0.645のスコアまで上げることが確認できた。


##先行研究からの利用部分

本研究では、AgenTagのReplication Packageに含まれる実験実証を参照し、データの前処理、特徴量の生成や、対象学習、評価処理の一部を再利用しています。

shared/common.pyは、先行研究に由来する関数や実装が含んでいます。


- 原著者：Taher A. Ghaleb
- 論文：[AgenTag (2026)](https://arxiv.org/abs/2608.00966)
- ソースコード・データ：[AgenTag Replication Package (Figshare)](https://figshare.com/s/6c4fb60ba3f5abf1ffdf)


## スクリプト

- `scripts/evaluate_encoders.py` でモデルを1つずつ評価し、同じPR・同じ分割で識別性能を比較します。
- `scripts/fine_tuning.py` でCodeBERTの末尾の層をファインチューニングできます。
- `scripts/code_ensemble.py`: AIDevデータセットを用いて、MiniLM、CodeBERT、GraphCodeBERTのアンサンブルを評価
- `shared/encoders.py` にモデルの一覧、リビジョン、埋め込み処理をまとめています。
- `shared/common.py`: データパス、埋め込み生成用の補助関数、対照学習ヘッドの学習コードが含まれています。
- `requirements.txt`: pythonの依存ライブラリの一覧

## 入力データ

- `data/pull_request.parquet`
- `data/pr_commit_details.parquet`
- `results/extracted_features.csv`

データセットはファイルサイズが大きいのか、変な圧縮ファイルに変換されたせいか、リポジトリに登録しませんでした。
データは元の研究のReplication Package：https://figshare.com/s/6c4fb60ba3f5abf1ffdf?から習得してください。

## モデル単体の比較

旧 `scripts/fine_tuning_2.py` は `scripts/evaluate_encoders.py` に変更しました。
プロジェクト直下で実行します。初回は指定したモデルをHugging Faceから取得します。

```bash
python -m pip install -r requirements.txt
python scripts/evaluate_encoders.py --list-encoders

# CodeT5-smallだけをCPUで評価
python scripts/evaluate_encoders.py --encoder CodeT5-small

# GPUで既存モデルと追加モデルを比較
python scripts/evaluate_encoders.py --device cuda \
    --encoder GraphCodeBERT --encoder UniXcoder --encoder CodeT5+220M

# 旧スクリプトの3モデルと標準化方法で再現
python scripts/evaluate_encoders.py --mode legacy_reproduction
```

| 指定方法 | 評価対象 |
|---|---|
| モデル指定なし | MiniLM、CodeBERT、GraphCodeBERT |
| `--encoder 名前` を繰り返す | 指定したモデルを順番に評価 |
| `--all` | 既存3モデルとUniXcoder、CodeT5-small、CodeT5+220M、CodeT5+770M、CodeReviewer、PLBART |

埋め込み生成時のバッチサイズは、既定でMiniLMが128、ほかのモデルが32です。
`--batch-size` を指定すると、選択した全モデルで指定値を使います。
各PRの追加行の先頭4,000文字を使い、全モデルで既定の入力上限は256トークンです。
`--max-length 512` で上限を変更できます。すべてのモデルで本体の重みは固定します。
Encoder-Decoder型はエンコーダー側の出力を使い、パディングを除いて平均し、L2正規化します。
CodeReviewerも追加行だけを入力します。モデルごとに教師あり対照学習のヘッドだけを学習します。

層化5分割を5回繰り返し、既定の `leakage_free` では各分割の訓練データだけで標準化の統計量を計算します。
リポジトリ単位の分割は行いません。`--mode legacy_reproduction` は旧実験と同じく分割前に全PRで標準化し、
`results/repro_emb.npz` があれば読み込みます。`--cache` で明示した場合もPR順を検証し、256トークンのときだけ
MiniLMの埋め込みを再利用します。先行研究の参照値との照合は旧モード・256トークン・既存3モデルに限ります。

新しい結果は `results/evaluate_encoders/<実行日時>/` に保存します。
`selected_prs.csv` は対象PR、`fold_metrics.csv` は分割ごとのF1、`summary.csv` は各モデルの平均Weighted F1とMacro F1です。
各モデルの評価が終わるたびにCSVを更新します。過去の `results/fine_tuning_2/` はそのまま残ります。

<!--

## Run

The environment used for the study is Python 3.13.

```bash
pip install -r requirements.txt
python scripts/code_ensemble.py
```

Useful options:

```bash
python scripts/code_ensemble.py --help
python scripts/code_ensemble.py --device cpu --folds 5 --batch-size 32
python scripts/code_ensemble.py --output-dir results/code_ensemble/run
```

The models are downloaded from Hugging Face on first use. Results are written
to `results/code_ensemble/<timestamp>/` by default.

-->


## 参考文献（References）

[1] T. A. Ghaleb,
"AgenTag: Attribution of AI Coding Agents from Behavioral Fingerprints,"
arXiv:2608.00966, 2026.
https://arxiv.org/abs/2608.00966

[2] T. A. Ghaleb,
"AgenTag: Attribution of AI Coding Agents from Behavioral Fingerprints
(Replication Package)," Figshare, 2026.
https://figshare.com/s/6c4fb60ba3f5abf1ffdf

[3] H. Li, H. Zhang, and A. E. Hassan,
"The Rise of AI Teammates in Software Engineering (SE) 3.0:
How Autonomous Coding Agents Are Reshaping Software Engineering,"
arXiv:2507.15003, 2025.
https://arxiv.org/abs/2507.15003
