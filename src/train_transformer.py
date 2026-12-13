# train_transformer.py — 진단기 C: 원신호 3상 전류를 그대로 보는 소형 Transformer (11강)
#
# 구조:
#   [3, 2000] 파형 → 샘플별 RMS 로 크기 정규화 (모터 크기 영향 제거)
#   → 길이 PATCH 의 구간 40개로 자름 (각 구간 = 3상 x PATCH 값 = 토큰 하나)
#   → 선형 임베딩 + 학습되는 위치 임베딩 + [CLS] 토큰
#   → Transformer 인코더 (self-attention) N_LAYERS 층
#   → [CLS] 출력으로 5종 분류
#
# 평가: train_compare.py 와 같은 5-fold (random / motor 분할), 같은 시드
# 입력 방식 (--input):
#   wave     : 시간 파형 [3, 2000] 을 25ms 구간 40개로 자른 토큰
#   spectrum : FFT 크기 스펙트럼 [3, 1000] (0~1000Hz, 1Hz 간격) 을 25Hz 대역 40개로 자른 토큰
#              → 위상(파형 시작 시점)과 무관, attention = '어느 주파수 대역을 봤나'
#
# --motornorm (spectrum 전용): 모터별 정상 기준 정규화. train_compare.py 와 같은 기준 샘플(같은 시드)을 골라
#   그 모터의 log 스펙트럼에서 기준 평균을 뺌 → '정상 대비 스펙트럼 변화'만 입력. 기준 샘플은 평가에서 제외.
#   이때는 모터 단위 분할로 5종 분류 + 정상/고장 두 과제를 평가.
#
# 사용법:  python src/train_transformer.py --input spectrum            (data/dataset_5k.npz 필요)
#         python src/train_transformer.py --input spectrum --motornorm
#         python src/train_transformer.py --input spectrum --quick    (fold 1개만, 동작 확인용)
# 출력:    results/transformer_scores.csv, results/confusion_C_Transformer_motor.png,
#          results/transformer_curve_<split>.png

import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score

from train_compare import plot_confusion, LABELS_EN   # 같은 그림 형식 사용

SEED = 42
N_FOLDS = 5
INPUT = "spectrum" if "spectrum" in sys.argv else "wave"
MOTORNORM = "--motornorm" in sys.argv
REF_FRAC = 0.5
PATCH = 25 if INPUT == "spectrum" else 50    # 토큰 하나 길이: 25Hz 대역 / 50샘플(25ms)
SEQ_LEN = 1000 if INPUT == "spectrum" else 2000
D_MODEL = 64
N_HEADS = 4
N_LAYERS = 2
EPOCHS = 20             # 학습 곡선상 15~20 에폭이면 수렴
BATCH = 64
LR = 1e-3
OUT = "results"


class PatchTransformer(nn.Module):
    def __init__(self, n_classes=5, seq_len=SEQ_LEN, n_ch=3):
        super().__init__()
        self.n_patch = seq_len // PATCH
        self.embed = nn.Linear(n_ch * PATCH, D_MODEL)                    # 구간 → 토큰 벡터
        self.cls = nn.Parameter(torch.zeros(1, 1, D_MODEL))              # 분류용 [CLS] 토큰
        self.pos = nn.Parameter(torch.randn(1, self.n_patch + 1, D_MODEL) * 0.02)   # 위치 임베딩
        layer = nn.TransformerEncoderLayer(D_MODEL, N_HEADS, dim_feedforward=4 * D_MODEL,
                                           dropout=0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, N_LAYERS, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(D_MODEL), nn.Linear(D_MODEL, n_classes))

    def tokens(self, x):
        """x: [B, 3, L] → [B, n_patch, 3*PATCH] (각 구간의 3상 값을 이어 붙인 토큰)."""
        b, c, _ = x.shape
        x = x[:, :, : self.n_patch * PATCH].reshape(b, c, self.n_patch, PATCH)
        return x.permute(0, 2, 1, 3).reshape(b, self.n_patch, c * PATCH)

    def forward(self, x):
        z = self.embed(self.tokens(x))
        z = torch.cat([self.cls.expand(len(z), -1, -1), z], dim=1) + self.pos
        z = self.encoder(z)
        return self.head(z[:, 0])


def preprocess(X):
    """평균 제거 + 샘플별 3상 RMS 로 나눔 → 전류 크기(모터 용량·부하)와 무관한 모양만 남김.
    spectrum 입력이면 FFT 크기를 log 스케일로 (작은 고조파·측파대도 보이도록)."""
    X = X - X.mean(axis=2, keepdims=True)
    rms = np.sqrt((X ** 2).mean(axis=(1, 2), keepdims=True)) + 1e-8
    X = X / rms
    if INPUT == "spectrum":
        mag = np.abs(np.fft.rfft(X, axis=2))[:, :, 1:SEQ_LEN + 1] / (X.shape[2] / 2)   # 1~1000Hz
        X = np.log10(mag + 1e-4)
        X = (X - X.mean()) / X.std()
    return X.astype(np.float32)


def motor_reference_norm(X, y, motor):
    """모터별 정상 기준 평균을 뺌. 기준 샘플 선택은 train_compare.normalize_per_motor 와 동일(같은 난수 순서)."""
    rng = np.random.default_rng(SEED)
    Xn = np.zeros_like(X)
    use = np.zeros(len(y), dtype=bool)
    for m in np.unique(motor):
        idx = np.flatnonzero(motor == m)
        normal = idx[y[idx] == 0]
        if len(normal) < 10:
            continue
        ref = rng.choice(normal, int(len(normal) * REF_FRAC), replace=False)
        rest = np.setdiff1d(idx, ref)
        Xn[rest] = X[rest] - X[ref].mean(axis=0)
        use[rest] = True
    return Xn, use


def train_one(Xtr, ytr, Xte, yte, n_classes=5):
    torch.manual_seed(SEED)
    model = PatchTransformer(n_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    counts = np.bincount(ytr, minlength=n_classes)
    weight = torch.tensor(len(ytr) / (n_classes * np.maximum(counts, 1)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weight)     # 클래스 불균형 보정
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr).long()
    Xte_t = torch.from_numpy(Xte)
    curve = []
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        total = 0.0
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            xb = Xtr_t[idx]
            if INPUT == "wave":
                # 데이터 증강: 시작 위치를 임의로 밀어 위상에 덜 민감하게
                xb = torch.roll(xb, shifts=int(torch.randint(0, PATCH, (1,))), dims=2)
            loss = loss_fn(model(xb), ytr_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        pred = predict(model, Xte_t)
        curve.append((total / len(Xtr_t), accuracy_score(yte, pred)))
    return model, predict(model, Xte_t), curve


@torch.no_grad()
def predict(model, X):
    model.eval()
    return np.concatenate([model(X[i:i + 256]).argmax(1).numpy() for i in range(0, len(X), 256)])


def save_curve(curves, split):
    import matplotlib.pyplot as plt
    c = np.array(curves)                                 # [fold, epoch, 2]
    fig, ax1 = plt.subplots(figsize=(5.5, 3.6))
    ep = np.arange(1, c.shape[1] + 1)
    ax1.plot(ep, c[:, :, 0].mean(0), color="#1f77b4", label="train loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train loss (cross-entropy)")
    ax2 = ax1.twinx()
    ax2.plot(ep, c[:, :, 1].mean(0) * 100, color="#d62728", label="test accuracy")
    ax2.set_ylabel("Test accuracy (%)")
    ax2.set_ylim(0, 100)
    ax1.set_title(f"Transformer learning curve ({split}, mean of folds)", fontsize=10)
    fig.legend(loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(f"{OUT}/transformer_curve_{split}.png", dpi=150)
    plt.close(fig)


def main(quick=False):
    os.makedirs(OUT, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() - 1))
    d = np.load(os.path.join("data", "dataset_5k.npz"))
    X, y_all, groups_all = preprocess(d["X"]), d["y"], d["motor"]
    n_params = sum(p.numel() for p in PatchTransformer().parameters())
    print(f"입력 {INPUT}: {X.shape}, 모델 파라미터 {n_params:,}개")

    if MOTORNORM:
        assert INPUT == "spectrum", "--motornorm 은 --input spectrum 과 함께 사용"
        X, use = motor_reference_norm(X, y_all, groups_all)
        X, y_all, groups_all = X[use], y_all[use], groups_all[use]
        norm = "motor"
        experiments = [("5class", "motor"), ("binary", "motor")]
    else:
        norm = "raw"
        experiments = [("5class", "random"), ("5class", "motor")]
    name = f"C_Transformer_{INPUT}"

    rows = []
    for task, split in experiments:
        y = (y_all > 0).astype(int) if task == "binary" else y_all
        k = 2 if task == "binary" else 5
        if split == "random":
            folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(X, y)
        else:
            folds = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED).split(X, y, groups_all)
        accs, f1s, curves = [], [], []
        oof = np.full(len(y), -1)
        for f, (tr, te) in enumerate(folds):
            t0 = time.time()
            _, pred, curve = train_one(X[tr], y[tr], X[te], y[te], k)
            oof[te] = pred
            accs.append(accuracy_score(y[te], pred))
            f1s.append(f1_score(y[te], pred, average="macro", labels=np.unique(y[te])))
            curves.append(curve)
            print(f"  {norm}-norm {task} {split} fold {f + 1}: acc {accs[-1]:.3f}, "
                  f"macro-F1 {f1s[-1]:.3f} ({time.time() - t0:.0f}초)")
            if quick:
                break
        accs, f1s = np.array(accs), np.array(f1s)
        print(f"{name:20s} | {norm}-norm | {task:6s} | {split:6s} | acc {accs.mean():.3f}±{accs.std():.3f}"
              f" | macro-F1 {f1s.mean():.3f}±{f1s.std():.3f}")
        rows.append({"model": name, "norm": norm, "task": task, "split": split, "n": len(y),
                     "acc_mean": accs.mean(), "acc_std": accs.std(),
                     "macroF1_mean": f1s.mean(), "macroF1_std": f1s.std()})
        tag = f"{INPUT}_{norm}_{task}_{split}"
        save_curve(curves, tag)
        if split == "motor" and not quick:
            names = LABELS_EN if task == "5class" else ["Normal", "Fault"]
            plot_confusion(y, oof, f"{name} ({norm}-norm, {task}, motor split)",
                           f"{OUT}/confusion_{name}_{norm}_{task}_motor.png", names)

    out = f"{OUT}/transformer_scores_{INPUT}_{norm}.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n저장: {out}, {OUT}/transformer_curve_*.png")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
