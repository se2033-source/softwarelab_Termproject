# train_compare.py — 진단기 A(LSM 특징 + MLP) vs 진단기 B(AI-Hub 베이스라인 특징 + XGBoost)
#
# 두 가지 분할로 5-fold 교차검증:
#   random : 파일 단위 무작위 분할 (같은 모터가 train/test 에 섞임 → 낙관적)
#   motor  : 모터 단위 분할 (처음 보는 모터로 평가 → 실제 상황)
#
# 준비물 (같은 폴더):
#   dataset_5k.npz, features_lsm.npz
#   Current_Feature_Extractor.py  ← AI-Hub 제공 코드(03.AI모델/current/)를 복사. 출처: 한국지능정보사회진흥원 AI 허브
#
# 사용법:  python train_compare.py
# 출력:    results/compare_scores.csv, results/confusion_<모델>_motor.png

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from xgboost import XGBClassifier

SEED = 42
N_FOLDS = 5
FS_SAMPLE = 2000
OUT = "results"
LABELS_EN = ["Normal", "Bearing", "Unbalance", "Misalign", "Belt"]   # 그래프용 영문 라벨


# ---------------------------------------------------------------- 베이스라인 특징
def baseline_features(X, rpm, motor):
    """AI-Hub 제공 Current_Feature_Extractor 로 45개 특징 + 출력(kW) = 46개."""
    from Current_Feature_Extractor import (Extract_Time_Features, Extract_Phase_Features,
                                           Extract_Freq_Features)
    feats = []
    for i in range(len(X)):
        cur = X[i].astype(np.float64)
        f_time = Extract_Time_Features(cur).Features().flatten()
        f_phase = Extract_Phase_Features(cur, FS_SAMPLE).Features().flatten()
        f_freq = Extract_Freq_Features(cur, rpm[i], FS_SAMPLE).Features().flatten()
        kw = float(motor[i].split("kW")[0])
        feats.append(np.concatenate([[kw], f_time, f_phase, f_freq]))
        if (i + 1) % 1000 == 0:
            print(f"  베이스라인 특징 {i + 1}/{len(X)}")
    return np.array(feats, dtype=np.float32)


def load_baseline(cache="features_base.npz"):
    if os.path.exists(cache):
        return np.load(cache)["F"]
    print("베이스라인 특징 추출 (최초 1회)...")
    d = np.load("dataset_5k.npz")
    F = baseline_features(d["X"], d["rpm"], d["motor"])
    np.savez_compressed(cache, F=F)
    return F


# ---------------------------------------------------------------- 모델
def model_a():
    """진단기 A: LSM 특징 → 표준화 → MLP (7강)."""
    return make_pipeline(StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3,
                                       max_iter=500, early_stopping=True, random_state=SEED))


def model_b():
    """진단기 B: AI-Hub 베이스라인 특징 → XGBoost."""
    return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                         subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=-1)


# ---------------------------------------------------------------- 평가
def cross_validate(make_model, F, y, groups, split):
    if split == "random":
        folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(F, y)
    else:
        folds = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED).split(F, y, groups)
    accs, f1s = [], []
    oof = np.full(len(y), -1)
    for tr, te in folds:
        model = make_model().fit(F[tr], y[tr])
        pred = model.predict(F[te])
        oof[te] = pred
        accs.append(accuracy_score(y[te], pred))
        f1s.append(f1_score(y[te], pred, average="macro", labels=np.unique(y[te])))
    return np.array(accs), np.array(f1s), oof


def plot_confusion(y, pred, title, path):
    cm = confusion_matrix(y, pred, labels=range(5), normalize="true") * 100
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center",
                    color="white" if cm[i, j] > 60 else "black", fontsize=9)
    ax.set_xticks(range(5), LABELS_EN, rotation=30)
    ax.set_yticks(range(5), LABELS_EN)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, label="% of true class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    lsm = np.load("features_lsm.npz")
    y, groups = lsm["y"], lsm["motor"]
    feature_sets = {
        "A_LSM+MLP": (model_a, lsm["F"]),
        "B_Baseline+XGBoost": (model_b, load_baseline()),
    }

    rows = []
    for name, (make_model, F) in feature_sets.items():
        for split in ["random", "motor"]:
            accs, f1s, oof = cross_validate(make_model, F, y, groups, split)
            rows.append({"model": name, "split": split,
                         "acc_mean": accs.mean(), "acc_std": accs.std(),
                         "macroF1_mean": f1s.mean(), "macroF1_std": f1s.std()})
            print(f"{name:20s} | {split:6s} | acc {accs.mean():.3f}±{accs.std():.3f}"
                  f" | macro-F1 {f1s.mean():.3f}±{f1s.std():.3f}")
            if split == "motor":
                plot_confusion(y, oof, f"{name} (motor split, 5-fold)",
                               f"{OUT}/confusion_{name}_motor.png")

    pd.DataFrame(rows).to_csv(f"{OUT}/compare_scores.csv", index=False, encoding="utf-8-sig")
    print(f"\n저장: {OUT}/compare_scores.csv, {OUT}/confusion_*_motor.png")


if __name__ == "__main__":
    main()
