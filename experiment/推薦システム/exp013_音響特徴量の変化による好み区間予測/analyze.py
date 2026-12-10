"""
実験ID exp013
実験名 音響特徴量の変化による好み区間予測

目的・仮説
曲内時刻による予測に、窓内の音響特徴量の変化を加えると、
未知の提示音源での最終選択区間の予測が改善するかを調べる。

特徴量・前処理
除外後データの本番共通曲の押下あり試行を用いる。選択窓は記録済みの両端を
0.1秒刻みで照合する。4秒の音響水準には保存済みCSVを使い、変化量には
WAVから抽出する後ろ2秒と前の2秒の符号付き差を使う。
説明変数は学習曲の窓だけを使って標準化する。

モデル・評価
候補窓に対するL2正則化付き条件付きソフトマックス。正則化係数0.05を固定。
1提示音源ずつ外す評価と、ファイル名先頭の元音源番号単位の評価。
主要指標は選択窓の対数損失、補助指標は選択窓の順位百分位。
乱数を使わない。

出力
statistics.csv、picturesの係数重要度とフォールド別対数損失。
2秒窓から作った変化量はoutputs/exp013/<run_id>/acoustic_changes.csv。

実行結果
964試行・15提示音源・元音源番号4グループ。元音源番号単位の平均対数損失は
時刻5.37002、時刻＋変化5.37013、時刻＋水準5.34477、全特徴量5.36649。
時刻基準に変化を加えた各フォールドの改善量は順に
+0.00379、−0.00768、−0.07487、+0.02045（元音源番号順）。
提示音源単位では時刻5.36868、時刻＋変化5.36230、時刻＋水準5.33360、
全特徴量5.33940。フォールド別の全指標と件数はstatistics.csvを参照。
未知の元音源は4グループで、同一参加者は学習と評価の両方に現れ得る。
"""

import argparse
import importlib.util
import io
import re
import subprocess
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WINDOW_FILE = ROOT / "datas/acoustic_features_sliding_max4sec_step0_1sec.csv"
EXTRACTOR = ROOT / "experiment/推薦システム/exp003_移動窓音響特徴量/最大4秒窓特徴量計算.py"
TICKS = np.arange(40, 321)
RIDGE = 0.05
WINDOW_METADATA = ["filename", "source_path", "window_start_sec", "window_end_sec", "window_sec"]
METRICS = ("log_loss", "rank_percentile")
BASE_LABELS = ["time", "first_window", "second_half", "crosses_boundary"]
CENTERS = (6, 10, 14, 18, 22, 26, 30)
BASE_LABELS += [f"time_rbf_{center}" for center in CENTERS]


def read_selected_counts(songs):
    query = """
source("src/common_song_trials.R")
trials <- read_common_song_trials()
pressed <- subset(trials, has_press == "TRUE")
pressed$tick <- round(pressed$selected_segment_end_sec * 10)
stopifnot(all(abs(pressed$tick / 10 - pressed$selected_segment_end_sec) <= .050001),
          all(abs(pressed$tick / 10 - 4 - pressed$selected_segment_start_sec) <= .050001))
counts <- aggregate(list(n = rep(1L, nrow(pressed))), pressed[c("song", "tick")], sum)
write.csv(counts, stdout(), row.names = FALSE)
cat(sprintf("Common trials %d | selected %d | people %d | raw press before 4 s %d\n",
            nrow(trials), nrow(pressed), length(unique(pressed$participant_id)),
            sum(pressed$selected_audio_time_sec < 4)), file = stderr())
"""
    csv = subprocess.check_output(["Rscript", "-e", query], cwd=ROOT, text=True)
    counts = pd.read_csv(io.StringIO(csv)).pivot(index="song", columns="tick", values="n")
    if set(counts.index) != set(songs) or not set(counts.columns) <= set(TICKS):
        raise ValueError("選択窓と候補窓の曲・時刻が一致しません")
    return counts.reindex(index=songs, columns=TICKS).fillna(0).to_numpy(dtype=int)


def read_levels():
    windows = pd.read_csv(WINDOW_FILE, encoding="utf-8-sig")
    windows = windows.loc[
        windows["source_path"].str.startswith("music_wav/common/") & windows["window_sec"].eq(4)
    ].copy()
    windows["tick"] = np.rint(10 * windows["window_end_sec"]).astype(int)
    windows["song"] = windows["source_path"].map(lambda path: Path(path).stem)
    features = windows.columns.difference(WINDOW_METADATA + ["song", "tick"], sort=False).tolist()
    songs = sorted(windows["song"].unique())
    grid = pd.MultiIndex.from_product([songs, TICKS], names=["song", "tick"])
    levels = windows.set_index(["song", "tick"]).reindex(grid)
    if len(features) != 41 or not np.isfinite(levels[features]).to_numpy().all():
        raise ValueError("4秒窓の特徴量の列数・欠損を確認してください")
    if not np.allclose(levels["window_start_sec"], np.tile(TICKS / 10 - 4, len(songs))):
        raise ValueError("4秒窓の開始時刻が想定と一致しません")
    return songs, features, levels


def extract_changes(songs, features, levels):
    spec = importlib.util.spec_from_file_location("sliding_window_features", EXTRACTOR)
    extractor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extractor)
    blocks = []
    for index, song in enumerate(songs, 1):
        print(f"2秒窓の計算 {index}/{len(songs)}", flush=True)
        path = ROOT / levels.loc[(song, 40), "source_path"]
        with redirect_stdout(io.StringIO()):
            rows = extractor.extract_sliding_window_features(path, window_sec=2)
        windows = pd.DataFrame(rows).loc[lambda frame: frame["window_sec"].eq(2)].copy()
        windows["tick"] = np.rint(10 * windows["window_end_sec"]).astype(int)
        values = windows.set_index("tick")[features]
        early = values.loc[TICKS - 20].to_numpy()
        late = values.loc[TICKS].to_numpy()
        changes = late - early
        if not np.isfinite(changes).all():
            raise ValueError("2秒窓の差に欠損または無限値があります")
        blocks.append(changes)
    return np.stack(blocks)


def time_features():
    times = TICKS / 10
    radial = np.exp(-0.5 * ((times[:, None] - np.asarray(CENTERS)) / 2) ** 2)
    return np.column_stack([
        times, TICKS == 40, TICKS >= 160, (TICKS > 160) & (TICKS < 200), radial
    ])


def fit_predict(train_features, counts, test_features):
    flattened = train_features.reshape(-1, train_features.shape[-1])
    center = flattened.mean(axis=0)
    scale = flattened.std(axis=0)
    scale[scale == 0] = 1
    train = (train_features - center) / scale
    test = (test_features - center) / scale
    totals = counts.sum(axis=1, keepdims=True)
    n_trials = totals.sum()
    offset = np.zeros(len(TICKS))
    offset[-1] = np.log(0.5)  # The 32.0 s bin covers only half the usual width.

    def objective(beta):
        logits = train @ beta + offset
        log_prob = logits - logsumexp(logits, axis=1, keepdims=True)
        gradient = (np.exp(log_prob) * totals - counts)[:, :, None] * train
        loss = -(counts * log_prob).sum() / n_trials + 0.5 * RIDGE * (beta @ beta)
        return loss, gradient.sum(axis=(0, 1)) / n_trials + RIDGE * beta

    fit = minimize(objective, np.zeros(train.shape[-1]), method="L-BFGS-B", jac=True,
                   options={"gtol": 1e-8, "ftol": 1e-12})
    if not fit.success:
        raise RuntimeError(f"モデル推定に失敗しました: {fit.message}")
    logits = test @ fit.x + offset
    return logits - logsumexp(logits, axis=1, keepdims=True), fit.x


def score(log_prob, counts):
    ranks = rankdata(-log_prob, method="average", axis=1)
    percentile = 1 - (ranks - 1) / (len(TICKS) - 1)
    return np.array([-(log_prob * counts).sum(), (percentile * counts).sum()]) / counts.sum()


def evaluate(songs, designs, counts):
    # The first four digits are the source-track identifier in common-stimulus filenames.
    if not all(re.match(r"^[0-9]{4}[^0-9]", song) for song in songs):
        raise ValueError("提示音源名の元音源番号を確認してください")
    schemes = {"leave_stimulus_out": songs, "leave_source_out": [song[:4] for song in songs]}
    records = []
    coefficients = []
    for scheme, group_ids in schemes.items():
        groups = np.asarray(group_ids)
        for fold_number, group in enumerate(dict.fromkeys(group_ids), 1):
            in_test = groups == group
            test_counts = counts[in_test]
            scores = {}
            for model, design in designs.items():
                log_prob, beta = fit_predict(design[~in_test], counts[~in_test], design[in_test])
                scores[model] = score(log_prob, test_counts)
                if scheme == "leave_source_out" and model == "time_plus_change":
                    coefficients.append(beta[len(BASE_LABELS):])
            improvements = {
                "change_gain_over_time": scores["time_only"] - scores["time_plus_change"],
                "change_gain_over_level": scores["time_plus_level"] - scores["time_plus_level_and_change"],
            }
            scores.update({name: values * [1, -1] for name, values in improvements.items()})
            for model, values in scores.items():
                for metric, estimate in zip(METRICS, values):
                    records.append({
                        "scheme": scheme, "fold": str(fold_number), "holdout": group,
                        "model_or_comparison": model, "metric": metric, "estimate": estimate,
                        "n_trials": test_counts.sum(), "n_stimuli": in_test.sum(),
                    })
    table = pd.DataFrame(records)
    summaries = []
    for (scheme, model, metric), rows in table.groupby(
        ["scheme", "model_or_comparison", "metric"], sort=False
    ):
        summaries.append({
            "scheme": scheme, "fold": "all", "holdout": "", "model_or_comparison": model,
            "metric": metric, "estimate": np.average(rows["estimate"], weights=rows["n_trials"]),
            "fold_sd": rows["estimate"].std(), "n_trials": rows["n_trials"].sum(),
            "n_stimuli": rows["n_stimuli"].sum(),
        })
    table = pd.concat([table, pd.DataFrame(summaries)], ignore_index=True)
    summary = table.loc[table["fold"].eq("all")]
    print(summary[["scheme", "model_or_comparison", "metric", "estimate", "fold_sd"]]
          .to_string(index=False, float_format=lambda value: f"{value:.5f}"))
    return table, np.mean(np.abs(coefficients), axis=0)


def main():
    parser = argparse.ArgumentParser(description="曲内で選ばれた4秒窓の予測")
    parser.add_argument("--run-id", default="analysis_v1")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        parser.error("--run-id は半角英数、ハイフン、アンダースコアのみです")
    work = ROOT / "outputs" / "exp013" / args.run_id
    work.mkdir(parents=True, exist_ok=True)
    songs, features, windows = read_levels()
    counts = read_selected_counts(songs)
    changes = extract_changes(songs, features, windows)
    pd.DataFrame(changes.reshape(-1, len(features)), index=windows.index, columns=features).to_csv(
        work / "acoustic_changes.csv"
    )
    static = windows[features].to_numpy().reshape(changes.shape)
    time = np.broadcast_to(time_features(), (*changes.shape[:2], len(BASE_LABELS)))
    designs = {
        "time_only": time,
        "time_plus_change": np.concatenate((time, changes), axis=-1),
        "time_plus_level": np.concatenate((time, static), axis=-1),
        "time_plus_level_and_change": np.concatenate((time, static, changes), axis=-1),
    }
    table, importance = evaluate(songs, designs, counts)
    table["statistic"] = np.nan
    table["p_value"] = np.nan
    table.to_csv(HERE / "statistics.csv", index=False)
    pd.DataFrame({"feature": features, "mean_abs_coefficient": importance}).to_csv(
        work / "feature_importance.csv", index=False
    )
    subprocess.run(["Rscript", str(HERE / "plot.R"), str(work / "feature_importance.csv")],
                   cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
