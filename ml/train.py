"""Train the ML signal filter and export it to ONNX for SmartRecoveryEA.

Usage:
    python train.py --csv history_XAUUSDc_M15.csv --symbol XAUUSDc --timeframe M15

Outputs (in --out and --report):
    xau_m15_filter.onnx        model used by the EA (copy to MQL5/Files)
    model_parity.csv           features + expected probability for the MQL5 parity test
    training_report.md/.json   data period, validation and holdout metrics

Every number in the report comes from the CSV that was given. Nothing is
estimated or filled in by hand.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

from srea_ml.data import load_history  # noqa: E402
from srea_ml.dataset import build_dataset, time_split, walk_forward_folds  # noqa: E402
from srea_ml.features import FEATURE_NAMES, N_FEATURES, WINDOW  # noqa: E402
from srea_ml.model import candidates, onnx_predict_proba, to_onnx_bytes  # noqa: E402

THRESHOLDS = [0.50, 0.55, 0.60, 0.65]


def fmt_time(ts):
    # Bar times are broker server time stored as seconds; shown without timezone.
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def threshold_table(y, p):
    rows = []
    for th in THRESHOLDS:
        sel = p >= th
        rows.append({
            "threshold": th,
            "rows_passing": int(sel.sum()),
            "pass_rate": float(sel.mean()) if len(sel) else 0.0,
            "hit_rate_passing": float(y[sel].mean()) if sel.any() else None,
        })
    return rows


def run(args):
    df = load_history(args.csv)
    ds = build_dataset(df, horizon=args.horizon, k=args.k)
    train, test = time_split(ds.bar, args.holdout, purge=args.horizon)
    if train.sum() < 1000 or test.sum() < 200:
        raise SystemExit("not enough data: export more bars (at least ~20,000 M15 bars recommended)")

    Xtr, ytr, bar_tr = ds.X[train], ds.y[train], ds.bar[train]
    Xte, yte = ds.X[test], ds.y[test]

    cv = {}
    for name, model in candidates().items():
        aucs = []
        for f_tr, f_va in walk_forward_folds(bar_tr, n_folds=args.folds, purge=args.horizon):
            m = clone(model).fit(Xtr[f_tr], ytr[f_tr])
            yv = ytr[f_va]
            if len(np.unique(yv)) < 2:
                continue
            aucs.append(float(roc_auc_score(yv, m.predict_proba(Xtr[f_va])[:, 1])))
        cv[name] = {"fold_auc": aucs, "mean_auc": float(np.mean(aucs)) if aucs else None}
        print(f"{name}: walk-forward AUC per fold {np.round(aucs, 4).tolist()}")

    best = max(cv, key=lambda n: cv[n]["mean_auc"] or -1.0)
    model = clone(candidates()[best]).fit(Xtr, ytr)
    p_sklearn = model.predict_proba(Xte)[:, 1]

    model_bytes = to_onnx_bytes(model)
    p_onnx = onnx_predict_proba(model_bytes, Xte)
    max_diff = float(np.max(np.abs(p_onnx - p_sklearn)))
    if max_diff > 1e-4:
        raise SystemExit(f"ONNX output differs from sklearn by {max_diff}")

    out = Path(args.out)
    rep = Path(args.report)
    out.mkdir(parents=True, exist_ok=True)
    rep.mkdir(parents=True, exist_ok=True)
    (out / args.model_name).write_bytes(model_bytes)

    # Parity rows for MQL5/Scripts/MLParityTest.mq5 (evenly spaced holdout rows).
    pick = np.linspace(0, len(Xte) - 1, min(50, len(Xte))).astype(int)
    with open(out / "model_parity.csv", "w", encoding="ascii") as fh:
        fh.write(",".join(FEATURE_NAMES + ["expected_prob"]) + "\n")
        for i in pick:
            fh.write(",".join(f"{v:.9g}" for v in Xte[i]) + f",{p_onnx[i]:.9g}\n")

    t = df["time"].to_numpy()
    tr_bars, te_bars = ds.bar[train], ds.bar[test]
    report = {
        "symbol": args.symbol,
        "timeframe": args.timeframe,
        "source_csv": Path(args.csv).name,
        "bars_in_csv": int(len(df)),
        "data_from": fmt_time(t[0]),
        "data_to": fmt_time(t[-1]),
        "train_from": fmt_time(t[tr_bars.min()]),
        "train_to": fmt_time(t[tr_bars.max()]),
        "holdout_from": fmt_time(t[te_bars.min()]),
        "holdout_to": fmt_time(t[te_bars.max()]),
        "train_rows": int(train.sum()),
        "holdout_rows": int(test.sum()),
        "window_bars": WINDOW,
        "n_features": N_FEATURES,
        "label": {"type": "triple_barrier", "horizon_bars": args.horizon, "k_atr": args.k},
        "walk_forward_cv": cv,
        "selected_model": best,
        "holdout": {
            "base_hit_rate": float(yte.mean()),
            "auc": float(roc_auc_score(yte, p_onnx)) if len(np.unique(yte)) > 1 else None,
            "thresholds": threshold_table(yte, p_onnx),
        },
        "onnx_vs_sklearn_max_abs_diff": max_diff,
    }
    (rep / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (rep / "training_report.md").write_text(render_markdown(report), encoding="utf-8")
    print(f"selected: {best}; holdout AUC {report['holdout']['auc']}")
    print(f"wrote {out / args.model_name}, {out / 'model_parity.csv'}, {rep / 'training_report.md'}")
    return report


def render_markdown(r):
    lines = [
        "# รายงานการเทรนตัวกรอง ML",
        "",
        "ตัวเลขทั้งหมดคำนวณจากไฟล์ข้อมูลที่ระบุด้านล่าง โดย `ml/train.py`",
        "",
        "| รายการ | ค่า |",
        "|---|---|",
        f"| สัญลักษณ์ / กรอบเวลา | {r['symbol']} / {r['timeframe']} |",
        f"| ไฟล์ข้อมูล | `{r['source_csv']}` ({r['bars_in_csv']:,} แท่ง) |",
        f"| ช่วงข้อมูล (เวลาเซิร์ฟเวอร์) | {r['data_from']} ถึง {r['data_to']} |",
        f"| ช่วงเทรน | {r['train_from']} ถึง {r['train_to']} ({r['train_rows']:,} แถว) |",
        f"| ช่วงทดสอบนอกตัวอย่าง (holdout) | {r['holdout_from']} ถึง {r['holdout_to']} ({r['holdout_rows']:,} แถว) |",
        f"| ป้ายกำกับ | Triple barrier: ±{r['label']['k_atr']} ATR ภายใน {r['label']['horizon_bars']} แท่ง |",
        f"| โมเดลที่เลือก | {r['selected_model']} |",
        f"| ONNX เทียบ sklearn (ต่างสูงสุด) | {r['onnx_vs_sklearn_max_abs_diff']:.2e} |",
        "",
        "## Walk-forward validation (ช่วงเทรน)",
        "",
        "| โมเดล | AUC แต่ละรอบ | AUC เฉลี่ย |",
        "|---|---|---|",
    ]
    for name, v in r["walk_forward_cv"].items():
        folds = ", ".join(f"{a:.4f}" for a in v["fold_auc"])
        mean = f"{v['mean_auc']:.4f}" if v["mean_auc"] is not None else "-"
        lines.append(f"| {name} | {folds} | {mean} |")
    h = r["holdout"]
    auc = f"{h['auc']:.4f}" if h["auc"] is not None else "-"
    lines += [
        "",
        "## ผลช่วง holdout",
        "",
        f"- อัตราชนะพื้นฐาน (ไม่กรอง): {h['base_hit_rate']:.4f}",
        f"- AUC: {auc}",
        "",
        "| เกณฑ์ความน่าจะเป็น | แถวที่ผ่าน | สัดส่วนที่ผ่าน | อัตราชนะของแถวที่ผ่าน |",
        "|---|---|---|---|",
    ]
    for row in h["thresholds"]:
        hit = f"{row['hit_rate_passing']:.4f}" if row["hit_rate_passing"] is not None else "-"
        lines.append(f"| {row['threshold']:.2f} | {row['rows_passing']:,} | {row['pass_rate']:.4f} | {hit} |")
    lines += [
        "",
        "## ข้อจำกัด",
        "",
        "- \"อัตราชนะ\" ในที่นี้คือสัดส่วนที่ราคาแตะเป้า ±ATR ก่อนจุดตัดขาดทุน ไม่ใช่ผลการเทรดของ EA",
        "- ไม่รวม spread, ค่าคอมมิชชัน และ slippage",
        "- ผลในอดีตไม่รับประกันผลในอนาคต ต้องยืนยันด้วย Strategy Tester ในช่วง holdout",
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--symbol", default="XAUUSD")
    ap.add_argument("--timeframe", default="M15")
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--k", type=float, default=1.0)
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "models"))
    ap.add_argument("--report", default=str(Path(__file__).resolve().parent / "reports"))
    ap.add_argument("--model-name", default="xau_m15_filter.onnx")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
