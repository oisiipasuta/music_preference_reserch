from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf


def measure(path):
    samples, rate = sf.read(path, always_2d=True)
    assert len(samples) >= 18 * rate, path
    offsets = np.arange(-40, 41)
    edges = np.rint((16 + offsets * 0.05) * rate).astype(int)
    rms = np.array([
        np.sqrt(np.mean(samples[start:end] ** 2))
        for start, end in zip(edges[:-1], edges[1:])
    ])
    return pd.DataFrame({
        "song": path.stem,
        "midpoint": 16 + (offsets[:-1] + 0.5) * 0.05,
        "dbfs": 20 * np.log10(np.maximum(rms, 1e-6)),
    })


if __name__ == "__main__":
    paths = sorted(Path("music_wav/common").rglob("*.wav"))
    assert len(paths) == 15
    print(pd.concat([measure(path) for path in paths]).to_csv(index=False), end="")
