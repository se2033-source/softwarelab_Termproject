# lsm_features.py — 4강 LSM으로 3상 전류의 고조파 성분을 추정해 특징으로 저장
#
# 신호 모델 (상마다):
#   i(t) = c0 + Σ_k [ a_k·cos(2π f_k t) + b_k·sin(2π f_k t) ] + 잡음
#   f_k : 전원 기본파 fs 와 그 홀수 고조파(3,5,7fs),
#         회전 주파수 fr = rpm/60 의 1x~4x,
#         고장 측파대 fs±fr, fs±2fr
# 계수 [c0, a_1, b_1, ...] 는 정규방정식 (AᵀA)θ = Aᵀx 로 구한다 (4강 LSM).
# 성분 k 의 진폭 = sqrt(a_k² + b_k²), 위상 = atan2(-b_k, a_k)
#
# 사용법:
#   python src/lsm_features.py --selftest                  # 합성 신호로 추정 정확도 검증
#   python src/lsm_features.py data/dataset_5k.npz         # data/features_lsm.npz 생성

import os
import sys
import numpy as np

FS_SAMPLE = 2000.0           # 샘플링 주파수 [Hz]
FS_SEARCH = (10.0, 80.0)     # 기본파 탐색 범위 [Hz] — 인버터(VVVF) 모터는 60Hz가 아닐 수 있어 넓게
LINE_FREQ = 60.0             # 명판 rpm 의 기준 전원 주파수 [Hz]
FS_STEP = 0.05               # 기본파 탐색 간격 [Hz]
MIN_GAP = 1.0                # 이보다 가까운 주파수는 하나로 합침 [Hz] (1초 창의 분해능)
RIDGE = 1e-6                 # 정규방정식 안정화용 아주 작은 정칙화

COMPONENT_NAMES = ["fs", "3fs", "5fs", "7fs", "1x", "2x", "3x", "4x",
                   "fs-fr", "fs+fr", "fs-2fr", "fs+2fr"]


def component_freqs(fs, fr):
    """특징으로 쓸 12개 성분의 주파수 목록."""
    return [fs, 3 * fs, 5 * fs, 7 * fs, fr, 2 * fr, 3 * fr, 4 * fr,
            fs - fr, fs + fr, fs - 2 * fr, fs + 2 * fr]


def estimate_supply_freq(x, t):
    """기본파 주파수 탐색: 후보 주파수마다 사인 1개 LSM 적합 → 설명 에너지가 최대인 주파수.
    1초 창에서는 cos·sin 기저가 거의 직교라 투영값 제곱합이 LSM 설명 에너지와 같다."""
    grid, C, S = _search_basis(len(t))
    xc = x - x.mean(axis=1, keepdims=True)               # [3, N]
    energy = (xc @ C) ** 2 + (xc @ S) ** 2               # [3, G]
    return grid[energy.sum(axis=0).argmax()]


_CACHE = {}


def _search_basis(n):
    """탐색용 cos·sin 행렬은 모든 샘플에 공통이라 한 번만 만들어 재사용."""
    if n not in _CACHE:
        grid = np.arange(FS_SEARCH[0], FS_SEARCH[1], FS_STEP)
        w = 2 * np.pi * np.outer(np.arange(n) / FS_SAMPLE, grid)     # [N, G]
        _CACHE[n] = (grid, np.cos(w), np.sin(w))
    return _CACHE[n]


def build_basis(freqs, t):
    """설계행렬 A = [1, cos f1, sin f1, cos f2, sin f2, ...]  (N x (1+2K))."""
    cols = [np.ones_like(t)]
    for f in freqs:
        cols += [np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t)]
    return np.stack(cols, axis=1)


def lsm_fit(A, x):
    """정규방정식 (AᵀA + λI)θ = Aᵀx 를 직접 풀어 계수 θ 반환. x: [3, N] → θ: [3, P]"""
    AtA = A.T @ A
    AtA += RIDGE * np.trace(AtA) / len(AtA) * np.eye(len(AtA))
    theta = np.linalg.solve(AtA, A.T @ x.T)              # [P, 3]
    return theta.T


def analyze(x, rpm):
    """3상 신호 x [3, N] 하나를 분석해 (성분별 진폭, 위상, 잔차 비율, fs, fr) 반환."""
    n = x.shape[1]
    t = np.arange(n) / FS_SAMPLE
    fs = estimate_supply_freq(x, t)
    # 명판 rpm 은 60Hz 기준 → 인버터로 주파수가 바뀌면 회전 속도도 비례해서 바뀜
    fr = rpm / 60.0 * fs / LINE_FREQ

    # 성분 주파수 정리: 유효 범위 밖이거나 앞선 성분과 MIN_GAP 이내면 기저에서 제외
    freqs = component_freqs(fs, fr)
    used, keep = [], []
    for f in freqs:
        ok = MIN_GAP < f < FS_SAMPLE / 2 - MIN_GAP and all(abs(f - u) >= MIN_GAP for u in used)
        keep.append(ok)
        if ok:
            used.append(f)

    A = build_basis(used, t)
    theta = lsm_fit(A, x)                                # [3, 1+2K]
    a, b = theta[:, 1::2], theta[:, 2::2]                # [3, K]
    amp_used = np.sqrt(a ** 2 + b ** 2)
    ph_used = np.arctan2(-b, a)

    # 제외된 성분은 진폭 0, 위상 0 으로 채워 항상 12개 성분 형태 유지
    amp = np.zeros((3, len(freqs)))
    ph = np.zeros((3, len(freqs)))
    idx = np.flatnonzero(keep)
    amp[:, idx] = amp_used
    ph[:, idx] = ph_used

    resid = x - theta @ A.T
    xc = x - x.mean(axis=1, keepdims=True)
    resid_ratio = np.sqrt((resid ** 2).mean(axis=1) / (xc ** 2).mean(axis=1))
    return amp, ph, resid_ratio, fs, fr


def wrap(p):
    """위상을 [-π, π) 로."""
    return (p + np.pi) % (2 * np.pi) - np.pi


def feature_vector(x, rpm):
    """신호 하나 → 특징 벡터 (부하 크기와 무관하도록 기본파 진폭으로 정규화)."""
    amp, ph, resid_ratio, fs, fr = analyze(x, rpm)
    a1 = amp[:, 0]                                       # 상별 기본파 진폭
    rel = amp[:, 1:] / a1[:, None]                       # 기본파 대비 성분 비 [3, 11]
    feats = [
        rel.flatten(),                                   # 33개: 상별 고조파·측파대 비율
        resid_ratio,                                     # 3개: 모델로 설명 안 되는 잔차 비율
        [np.log(a1.mean())],                             # 1개: 부하 크기
        [a1.std() / a1.mean()],                          # 1개: 3상 진폭 불평형
        [wrap(ph[0, 0] - ph[1, 0]), wrap(ph[1, 0] - ph[2, 0])],   # 2개: 상간 위상차
        [fs, fr],                                        # 2개: 기본파, 회전 주파수
    ]
    return np.concatenate([np.ravel(f) for f in feats]).astype(np.float32)


def feature_names():
    names = [f"{p}_{c}/fs" for p in "RST" for c in COMPONENT_NAMES[1:]]
    names += [f"{p}_resid" for p in "RST"]
    names += ["log_A1", "A1_unbalance", "phase_RS", "phase_ST", "fs", "fr"]
    return names


# ---------------------------------------------------------------- 검증
def selftest(trials=200, seed=0):
    """진폭을 아는 합성 3상 신호로 LSM 추정 오차를 측정 (성공 기준: 1% 이내)."""
    rng = np.random.default_rng(seed)
    t = np.arange(2000) / FS_SAMPLE
    errors = {name: [] for name in COMPONENT_NAMES[:8]}
    fs_err = []
    for _ in range(trials):
        fs = rng.uniform(25, 61) if rng.random() < 0.3 else rng.uniform(59, 61)   # 30%는 인버터 모터
        rpm = rng.uniform(1700, 1780)                     # 명판(60Hz 기준) rpm
        fr = rpm / 60 * fs / LINE_FREQ
        true = {"fs": rng.uniform(10, 20), "3fs": rng.uniform(0.2, 1), "5fs": rng.uniform(0.2, 1),
                "7fs": rng.uniform(0.1, 0.5), "1x": rng.uniform(0.05, 0.3),
                "2x": rng.uniform(0.05, 0.3), "3x": rng.uniform(0.05, 0.3), "4x": rng.uniform(0.05, 0.3)}
        freq = dict(zip(COMPONENT_NAMES, component_freqs(fs, fr)))
        x = np.zeros((3, len(t)))
        for p in range(3):
            for name, A in true.items():
                shift = -2 * np.pi * p / 3 if name == "fs" else rng.uniform(0, 2 * np.pi)
                x[p] += A * np.cos(2 * np.pi * freq[name] * t + shift)
        x += rng.normal(0, 0.1, x.shape)                 # 측정 잡음
        amp, _, _, fs_hat, _ = analyze(x, rpm)
        fs_err.append(abs(fs_hat - fs))
        for i, name in enumerate(COMPONENT_NAMES[:8]):
            if amp[0, i] == 0:          # fs 와 MIN_GAP 이내라 기저에서 빠진 성분 (분해능 한계)
                errors[name].append(np.nan)
                continue
            errors[name].append(np.abs(amp[:, i] - true[name]).mean() / true[name] * 100)
    print(f"[LSM 자체검증] 합성 신호 {trials}개, 잡음 σ=0.1")
    print(f"  기본파 주파수 추정 오차: 평균 {np.mean(fs_err):.3f} Hz, 최대 {np.max(fs_err):.3f} Hz")
    for name, e in errors.items():
        e = np.array(e)
        ok = e[~np.isnan(e)]
        skipped = np.isnan(e).mean() * 100
        print(f"  {name:>4} 진폭 오차: 평균 {np.mean(ok):6.2f} %, 95백분위 {np.percentile(ok, 95):6.2f} %"
              f"  (분리 불가로 제외 {skipped:.0f}%)")


def main(path):
    d = np.load(path)
    X, rpm = d["X"], d["rpm"]
    feats = []
    for i in range(len(X)):
        feats.append(feature_vector(X[i].astype(np.float64), rpm[i]))
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{len(X)} 처리")
    F = np.stack(feats)
    out = os.path.join("data", "features_lsm.npz")
    np.savez_compressed(out, F=F, names=np.array(feature_names()),
                        y=d["y"], motor=d["motor"], labels=d["labels"])
    print("저장 완료:", out, F.shape)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        selftest()
    elif len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        print("사용법: python src/lsm_features.py --selftest | data/dataset_5k.npz")
