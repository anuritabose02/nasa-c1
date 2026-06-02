import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler

RUL_CAP = 125

DROP_SENSORS = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]

SENSOR_COLS = [f"s{i}" for i in range(1, 22) if f"s{i}" not in DROP_SENSORS]
OP_COLS = ["op1", "op2", "op3"]
FEATURE_COLS = OP_COLS + SENSOR_COLS


def cap_rul(df: pd.DataFrame, cap: int = RUL_CAP) -> pd.DataFrame:
    df = df.copy()
    df["RUL"] = df["RUL"].clip(upper=cap)
    return df


def normalize_per_engine(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    scaled_parts = []
    for engine_id, group in df.groupby("engine_id"):
        scaler = MinMaxScaler()
        group = group.copy()
        group[FEATURE_COLS] = scaler.fit_transform(group[FEATURE_COLS])
        scaled_parts.append(group)
    return pd.concat(scaled_parts).sort_values(["engine_id", "cycle"]).reset_index(drop=True)


def make_windows(
    df: pd.DataFrame,
    window_size: int = 30,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for _, group in df.groupby("engine_id"):
        group = group.sort_values("cycle")
        features = group[FEATURE_COLS].values
        labels = group["RUL"].values
        for start in range(0, len(group) - window_size + 1, stride):
            end = start + window_size
            X.append(features[start:end])
            y.append(labels[end - 1])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def run_preprocessing(
    input_path: Path,
    output_dir: Path,
    window_size: int = 30,
    stride: int = 1,
) -> None:
    df = pd.read_csv(input_path)

    df = cap_rul(df)
    df = normalize_per_engine(df)

    X, y = make_windows(df, window_size=window_size, stride=stride)

    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "X_train.npy", X)
    np.save(output_dir / "y_train.npy", y)

    print(f"X_train shape : {X.shape}")
    print(f"y_train shape : {y.shape}")
    print(f"num_features={len(FEATURE_COLS)} (FEATURE_COLS={FEATURE_COLS})")

    print(f"Saved to      : {output_dir.resolve()}")

if __name__ == "__main__":
    run_preprocessing(
        input_path=Path("data/processed/FD001/train_with_rul.csv"),
        output_dir=Path("data/processed/FD001"),
    )