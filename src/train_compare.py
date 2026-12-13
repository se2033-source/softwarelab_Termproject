# train_compare.py — 진단기 A(LSM 특징 + MLP) vs 진단기 B(AI-Hub 베이스라인 특징 + XGBoost)
#
# 실험 설정 (모두 5-fold 교차검증):
#   split  random : 파일 단위 무작위 분할 (같은 모터가 train/test 에 섞임 → 낙관적)
#          motor  : 모터 단위 분할 (처음 보는 모터로 평가 → 실제 상황)
#   norm   raw    : 특징 그대로
#          motor  : 모터별 정상 기준 정규화 — 모터마다 정상 샘플의 절반을 '설치 시 기록한 기준'으로
#                   떼어 평균·표준편차를 구하고, 그 모터의 나머지 샘플을 (x-평균)/표준편차 로 변환.
#                   기준 샘플은 학습·평가에서 제외.
#   task   5class : 5종 분류,  binary : 정상/고장
#   + 비지도 이상탐지: 학습 없이, 모터별 기준 대비 이상 점수 = max|z| 로 정상/고장 구분 (AUROC)
#
# 준비물:
#   data/features_lsm.npz, data/features_base.npz  (저장소에 포함 → 원본 데이터 없이 바로 실행 가능)
#   features_base.npz 가 없을 때만: data/dataset_5k.npz + src/Current_Feature_Extractor.py
#     (AI-Hub 제공 코드 03.AI모델/current/ 를 복사. 출처: 한국지능정보사회진흥원 AI 허브)
#
# 사용법:  python src/train_compare.py   (저장소 최상위 폴더에서 실행)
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
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score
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


def load_baseline(cache=os.path.join("data", "features_base.npz")):
    if os.path.exists(cache):
        return np.load(cache)["F"]
    print("베이스라인 특징 추출 (최초 1회)...")
    d = np.load(os.path.join("data", "dataset_5k.npz"))
    F = baseline_features(d["X"], d["rpm"], d["motor"])
    np.savez_compressed(cache, F=F)
    return F


# ---------------------------------------------------------------- 모터별 정상 기준 정규화
REF_FRAC = 0.5      # 모터별 정상 샘플 중 기준으로 쓸 비율


def normalize_per_motor(F, y, motor, seed=SEED):
    """반환: 정규화된 특징, 평가에 쓸 샘플 마스크(기준 샘플·기준 없는 모터 제외)."""
    rng = np.random.default_rng(seed)
    Fn = np.zeros_like(F, dtype=np.float64)
    use = np.zeros(len(y), dtype=bool)
    for m in np.unique(motor):
        idx = np.flatnonzero(motor == m)
        normal = idx[y[idx] == 0]
        if len(normal) < 10:
            continue                                     # 기준을 만들 정상 데이터가 부족한 모터
        ref = rng.choice(normal, int(len(normal) * REF_FRAC), replace=False)
        mu, sd = F[ref].mean(axis=0), F[ref].std(axis=0) + 1e-6
        rest = np.setdiff1d(idx, ref)
        Fn[rest] = (F[rest] - mu) / sd
        use[rest] = True
    return Fn.astype(np.float32), use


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


def plot_confusion(y, pred, title, path, names=LABELS_EN):
    k = len(names)
    cm = confusion_matrix(y, pred, labels=range(k), normalize="true") * 100
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    for i in range(k):
        for j in range(k):
            ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center",
                    color="white" if cm[i, j] > 60 else "black", fontsize=9)
    ax.set_xticks(range(k), names, rotation=30)
    ax.set_yticks(range(k), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, label="% of true class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


EXPERIMENTS = [            # (정규화, 과제, 분할)
    ("raw", "5class", "random"),
    ("raw", "5class", "motor"),
    ("raw", "binary", "motor"),
    ("motor", "5class", "motor"),
    ("motor", "binary", "motor"),
]


def main():
    os.makedirs(OUT, exist_ok=True)
    lsm = np.load(os.path.join("data", "features_lsm.npz"))
    y_all, groups_all = lsm["y"], lsm["motor"]
    feature_sets = {
        "A_LSM+MLP": (model_a, lsm["F"]),
        "B_Baseline+XGBoost": (model_b, load_baseline()),
    }

    rows = []
    for name, (make_model, F_raw) in feature_sets.items():
        F_norm, use_norm = normalize_per_motor(F_raw, y_all, groups_all)
        for norm, task, split in EXPERIMENTS:
            if norm == "raw":
                F, mask = F_raw, np.ones(len(y_all), dtype=bool)
            else:
                F, mask = F_norm, use_norm
            F, y, groups = F[mask], y_all[mask], groups_all[mask]
            if task == "binary":
                y = (y > 0).astype(int)
            accs, f1s, oof = cross_validate(make_model, F, y, groups, split)
            tag = f"{norm}-norm | {task:6s} | {split:6s}"
            rows.append({"model": name, "norm": norm, "task": task, "split": split, "n": len(y),
                         "acc_mean": accs.mean(), "acc_std": accs.std(),
                         "macroF1_mean": f1s.mean(), "macroF1_std": f1s.std()})
            print(f"{name:20s} | {tag} | acc {accs.mean():.3f}±{accs.std():.3f}"
                  f" | macro-F1 {f1s.mean():.3f}±{f1s.std():.3f}")
            if split == "motor":
                names = LABELS_EN if task == "5class" else ["Normal", "Fault"]
                plot_confusion(y, oof, f"{name} ({norm}-norm, {task}, motor split)",
                               f"{OUT}/confusion_{name}_{norm}_{task}_motor.png", names)

        # 비지도 이상탐지: 모델 학습 없이 '기준 대비 가장 크게 벗어난 특징'의 크기로 판정
        aucs = []
        for seed in range(3):
            Fz, use = normalize_per_motor(F_raw, y_all, groups_all, seed=seed)
            score = np.abs(Fz[use]).max(axis=1)
            aucs.append(roc_auc_score((y_all[use] > 0).astype(int), score))
        rows.append({"model": name, "norm": "motor", "task": "anomaly(max|z|)", "split": "all-unseen",
                     "n": int(use.sum()), "AUROC_mean": np.mean(aucs), "AUROC_std": np.std(aucs)})
        print(f"{name:20s} | 비지도 이상탐지 max|z| | AUROC {np.mean(aucs):.3f}±{np.std(aucs):.3f}")

    pd.DataFrame(rows).to_csv(f"{OUT}/compare_scores.csv", index=False, encoding="utf-8-sig")
    print(f"\n저장: {OUT}/compare_scores.csv, {OUT}/confusion_*.png")


if __name__ == "__main__":
    main()
