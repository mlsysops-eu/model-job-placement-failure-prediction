#   Copyright (c) 2026. MLSysOps Consortium
#   #
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#   #
#       http://www.apache.org/licenses/LICENSE-2.0
#   #
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
#  #

import argparse
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import onnxruntime as ort


def load_bundle(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x))


def to_list(x) -> List[float]:
    if isinstance(x, (list, tuple, np.ndarray)):
        return list(x)
    return []


def pad_or_truncate(arr: Sequence[float], target_len: int) -> np.ndarray:
    if target_len <= 0:
        return np.zeros((0,), dtype=np.float32)
    arr = list(arr) if arr is not None else []
    if len(arr) >= target_len:
        return np.asarray(arr[:target_len], dtype=np.float32)
    out = np.zeros((target_len,), dtype=np.float32)
    if len(arr) > 0:
        out[: len(arr)] = np.asarray(arr, dtype=np.float32)
    return out


def prepare_inputs(df: pd.DataFrame, bundle: Dict[str, Any]) -> Dict[str, np.ndarray]:
    numeric_cols = list(bundle.get("numeric_cols", []))
    mean = np.asarray(bundle.get("scaler_mean", []), dtype=np.float32)
    scale = np.asarray(bundle.get("scaler_scale", []), dtype=np.float32)

    include_vectors = bool(bundle.get("include_vector_features", False))
    use_bitmap = bool(bundle.get("use_bitmap", True))
    use_conn = bool(bundle.get("use_conn", True))
    su_len = int(bundle.get("su_bitmap_len", 0))
    conn_len = int(bundle.get("conn_flat_len", 0))
    vector_encoder = str(bundle.get("vector_encoder", "none")).lower()

    if not numeric_cols:
        raise ValueError("bundle.json missing numeric_cols (cannot build numeric input).")

    X_num = (
        df[numeric_cols]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )

    if X_num.shape[1] != mean.shape[0] or X_num.shape[1] != scale.shape[0]:
        raise ValueError(
            "Mismatch between parquet numeric columns and bundle scaler.\n"
            f"X_num cols: {X_num.shape[1]}\n"
            f"bundle mean: {mean.shape[0]}\n"
            f"bundle scale: {scale.shape[0]}\n"
            "This usually means numeric_cols differ from training."
        )

    scale_safe = np.where(scale == 0.0, 1.0, scale).astype(np.float32)
    X_num = (X_num - mean) / scale_safe

    if vector_encoder == "none":
        return {"x_num": X_num.astype(np.float32)}

    if include_vectors:
        if use_bitmap:
            Xb = np.stack(
                df["f18_su_server_bitmap"].apply(lambda v: pad_or_truncate(to_list(v), su_len)).to_numpy()
            ).astype(np.float32)
        else:
            Xb = np.zeros((len(df), su_len), dtype=np.float32)

        if use_conn:
            Xc = np.stack(
                df["f19_leaf_up"].apply(lambda v: pad_or_truncate(to_list(v), conn_len)).to_numpy()
            ).astype(np.float32)
        else:
            Xc = np.zeros((len(df), conn_len), dtype=np.float32)
    else:
        Xb = np.zeros((len(df), 0), dtype=np.float32)
        Xc = np.zeros((len(df), 0), dtype=np.float32)

    return {"x_num": X_num.astype(np.float32), "x_bitmap": Xb, "x_conn": Xc}


def metrics_from_preds(y_true: np.ndarray, pred: np.ndarray) -> Tuple[float, float, float, float]:
    y_true = y_true.astype(np.int64)
    pred = pred.astype(np.int64)

    acc = float((pred == y_true).mean())

    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return acc, precision, recall, f1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True, help="Path to model.onnx")
    ap.add_argument("--bundle", required=True, help="Path to bundle.json")
    ap.add_argument("--parquet", required=True, help="Path to parquet file")
    ap.add_argument("--n", type=int, default=1000, help="Rows to load")
    ap.add_argument("--label_col", default=None, help="Optional label column for metrics")
    args = ap.parse_args()

    bundle = load_bundle(args.bundle)

    numeric_cols = list(bundle.get("numeric_cols", []))
    include_vectors = bool(bundle.get("include_vector_features", False))
    vector_encoder = str(bundle.get("vector_encoder", "none")).lower()

    needed_cols = list(numeric_cols)
    if include_vectors and vector_encoder != "none":
        needed_cols += ["f18_su_server_bitmap", "f19_leaf_up"]
    if args.label_col:
        needed_cols += [args.label_col]

    df = pd.read_parquet(args.parquet, columns=list(dict.fromkeys(needed_cols))).head(int(args.n)).copy()

    ort_inputs = prepare_inputs(df, bundle)

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])

    logits = sess.run(["logits"], ort_inputs)[0]
    logits = np.asarray(logits, dtype=np.float32).reshape(-1)

    threshold = float(bundle.get("threshold", 0.5))
    proba = sigmoid(logits)
    pred = (proba >= threshold).astype(np.int64)  # 1 => failed

    for i in range(len(pred)):
        label = "failed" if pred[i] == 1 else "not failed"
        print(f"{i}\t{label}\tproba={proba[i]:.6f}")

    if args.label_col and args.label_col in df.columns:
        y_true = (pd.to_numeric(df[args.label_col], errors="coerce").fillna(0.0).to_numpy() > 0).astype(np.int64)
        acc, precision, recall, f1 = metrics_from_preds(y_true, pred)
        print("\nMetrics on loaded rows:")
        print(f"accuracy={acc:.6f} precision={precision:.6f} recall={recall:.6f} f1={f1:.6f}")


if __name__ == "__main__":
    main()