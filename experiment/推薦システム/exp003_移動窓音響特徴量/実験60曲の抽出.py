import csv
import os
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "datas"
REFERENCE = DATA / "acoustic_features_sliding_max4sec_step0_1sec.csv"
SOURCE = DATA / "acoustic_features_sliding_4sec_1sec.csv"
TARGET = DATA / "acoustic_features_fixed4sec_step0_1sec_experiment60_2026-11-19.csv"


def main():
    with REFERENCE.open(encoding="utf-8-sig", newline="") as f:
        paths = {row["source_path"] for row in csv.DictReader(f)}
    wavs = {p.relative_to(ROOT).as_posix() for p in (ROOT / "music_wav").rglob("*.wav")}
    names = {Path(path).stem for path in paths}
    if paths != wavs or len(paths) != 60 or len(names) != 60:
        raise ValueError("Expected 60 uniquely named experimental WAV files")

    windows = {name: set() for name in names}
    expected_starts = {i / 10 for i in range(281)}
    with SOURCE.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.reader(src)
        header = next(reader)
        if len(header) != 45 or header[:4] != [
            "filename", "window_start_sec", "window_end_sec", "window_sec"
        ]:
            raise ValueError("Unexpected acoustic feature columns")

        with NamedTemporaryFile(
            dir=DATA, mode="w", encoding="utf-8-sig", newline="", delete=False
        ) as temp:
            temp_path = Path(temp.name)
            try:
                writer = csv.writer(temp)
                writer.writerow(header)
                for row in reader:
                    if row[0] not in names:
                        continue
                    start, end, length = map(float, row[1:4])
                    starts = windows[row[0]]
                    valid_window = abs(end - start - 4) < 1e-8 and length == 4
                    if len(row) != len(header) or start in starts or not valid_window:
                        raise ValueError("Invalid or duplicate four-second window")
                    starts.add(start)
                    writer.writerow(row)
                if any(starts != expected_starts for starts in windows.values()):
                    raise ValueError("At least one experimental WAV is missing its expected windows")
                temp.close()
                # Publish a complete file and leave any existing version intact.
                os.link(temp_path, TARGET)
            finally:
                temp_path.unlink()

    folders = Counter(Path(path).parent.name for path in paths)
    print(f"{len(names)} songs, {sum(map(len, windows.values()))} rows, {len(header)} columns")
    print(f"Common: {folders['common']} | Train: {folders['train']} | Test: {folders['test']}")
    print(TARGET.relative_to(ROOT))


if __name__ == "__main__":
    main()
