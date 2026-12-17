"""固定4秒窓における低エネルギー率とRMSを再計算する。"""
import argparse
import csv
from pathlib import Path

import librosa
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    original = Path("datas/acoustic_features_fixed4sec_step0_1sec_experiment60_2026-11-19.csv")
    with original.open(encoding="utf-8-sig", newline="") as handle:
        names = {row["filename"] for row in csv.DictReader(handle)}
    sources = [path for path in Path("music_wav").rglob("*.wav") if path.stem in names]
    if len(sources) != len(names) or {path.stem for path in sources} != names:
        raise ValueError("音源とCSVの曲名が一対一で対応しません")

    rows = []
    for path in sorted(sources):
        y, sr = librosa.load(path, sr=44100, duration=32)
        rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
        times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=512)
        for tick in range(1, 321):
            end = tick / 10
            start = max(0, (tick - 40) / 10)
            frames = rms[(times >= start) & (times < end)]
            if frames.size == 0:
                raise ValueError("集計対象フレームがありません")
            mean_rms = np.mean(frames)
            rows.append((path.stem, tick, mean_rms, np.mean(frames < mean_rms)))
            if tick >= 40:
                fixed_end = start + 4
                fixed = rms[(times >= start) & (times < fixed_end)]
                rows.append((path.stem, -tick, np.mean(fixed), np.mean(fixed < np.mean(fixed))))

    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "tick", "rms_recomputed", "low_energy"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
