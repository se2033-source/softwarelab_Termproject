# demo.py — 시연용: CSV 파일 하나를 넣으면 LSM 분석 + '정상 기준 대비' 이상 판정
#
# 흐름
#   1) 3상 전류 CSV 를 읽음 (AI-Hub 형식: 헤더 9줄 + 시간,R,S,T)
#   2) 4강 LSM 으로 기본파·고조파·측파대 12개 성분을 추정해 파형을 복원 (그림 ①)
#   3) 스펙트럼과 성분 위치 표시 (그림 ②)
#   4) 같은 모터의 '정상' 폴더에서 고르게 뽑은 파일 20개로 기준을 만들고, 기준 대비 특징 변화(z)를 계산 (그림 3)
#      이상점수 = max|z|,  기준 파일끼리 leave-one-out 으로 구한 점수의 최대값을 임계값으로 사용
#   5) 콘솔에 판정과 가장 크게 변한 성분 출력
#
# 사용법:  python src/demo.py <CSV 경로>              (같은 모터 폴더에 '정상' 하위 폴더 필요)
#         python src/demo.py <CSV 경로> --ref <정상 CSV 폴더>
#         python src/demo.py <CSV 경로> --save results/demo_xxx.png   (창 대신 파일 저장)

import os
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

# 윈도우 한글 파일명이 그림 제목에 깨지지 않도록 맑은 고딕 사용 (없으면 기본 글꼴)
if any("Malgun Gothic" in f.name for f in font_manager.fontManager.ttflist):
    plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lsm_features import (FS_SAMPLE, MIN_GAP, LINE_FREQ, COMPONENT_NAMES, estimate_supply_freq,
                          component_freqs, build_basis, lsm_fit, feature_vector, feature_names)

N_REF = 20                  # 기준으로 쓸 정상 파일 최대 개수
LEN = 2000


def read_csv(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        head = [next(f) for _ in range(9)]
    spec = head[4].strip().split(",")
    rpm = float(spec[2])
    label = head[2].strip().split(",")[1] if "," in head[2] else "?"
    x = pd.read_csv(path, header=None, skiprows=9, usecols=[1, 2, 3]).to_numpy(np.float64)[:LEN].T
    return x, rpm, spec[1], label


def lsm_reconstruct(x, rpm):
    """lsm_features.analyze 와 같은 절차로 적합한 뒤 복원 파형까지 돌려줌."""
    t = np.arange(x.shape[1]) / FS_SAMPLE
    fs = estimate_supply_freq(x, t)
    fr = rpm / 60.0 * fs / LINE_FREQ
    used = []
    for f in component_freqs(fs, fr):
        if MIN_GAP < f < FS_SAMPLE / 2 - MIN_GAP and all(abs(f - u) >= MIN_GAP for u in used):
            used.append(f)
    A = build_basis(used, t)
    theta = lsm_fit(A, x)
    return theta @ A.T, fs, fr


def reference_files(test_path, ref_dir):
    """같은 모터의 정상 폴더에서 기준 파일을 고름. 이름순 앞쪽만 쓰면 특정 측정 시기에 치우치므로
    폴더 전체에서 고정 시드로 고르게 뽑음 (여러 날의 '평소 정상 상태'를 기준으로 삼는 셈)."""
    if ref_dir is None:                                   # .../<모터>/<상태>/파일.csv → .../<모터>/정상/
        ref_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(test_path))), "정상")
    files = sorted(glob.glob(os.path.join(ref_dir, "*.csv")))
    files = [f for f in files if os.path.abspath(f) != os.path.abspath(test_path)]
    if len(files) > N_REF:
        rng = np.random.default_rng(0)
        files = sorted(rng.choice(files, N_REF, replace=False).tolist())
    return files, ref_dir


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__ if __doc__ else "사용법: python src/demo.py <CSV>")
        sys.exit(1)
    test_path = args[0]
    ref_dir = args[args.index("--ref") + 1] if "--ref" in args else None
    save = args[args.index("--save") + 1] if "--save" in args else None

    x, rpm, motor, label = read_csv(test_path)
    fit, fs, fr = lsm_reconstruct(x, rpm)
    names = feature_names()
    f_test = feature_vector(x, rpm)

    refs, ref_dir = reference_files(test_path, ref_dir)
    if len(refs) < 5:
        sys.exit(f"[중단] 기준 정상 파일이 부족합니다 ({len(refs)}개): {ref_dir}")
    F_ref = []
    for f in refs:
        x_ref, rpm_ref, _, _ = read_csv(f)
        F_ref.append(feature_vector(x_ref, rpm_ref))        # 기준 파일은 각자 헤더의 rpm 사용
    F_ref = np.stack(F_ref)
    mu, sd = F_ref.mean(0), F_ref.std(0) + 1e-6
    z = (f_test - mu) / sd
    score = np.abs(z).max()
    # 임계값: 기준 파일 하나씩 빼고 나머지로 기준을 만들었을 때의 점수(leave-one-out) 중 최대
    loo = []
    for i in range(len(F_ref)):
        rest = np.delete(F_ref, i, axis=0)
        loo.append(np.abs((F_ref[i] - rest.mean(0)) / (rest.std(0) + 1e-6)).max())
    thr = max(loo)
    verdict = "이상 (고장 의심)" if score > thr else "정상"

    # ---------------- 콘솔 출력
    resid = np.sqrt(((x - fit) ** 2).mean() / ((x - x.mean(1, keepdims=True)) ** 2).mean())
    print("=" * 60)
    print(f"파일     : {os.path.basename(test_path)}")
    print(f"모터     : {motor}  (명판 {rpm:.0f} rpm)   폴더 라벨: {label}")
    print(f"LSM 적합 : 기본파 fs = {fs:.2f} Hz, 회전 주파수 fr = {fr:.2f} Hz, 잔차 비율 {resid * 100:.2f}%")
    print(f"기준     : {ref_dir} 의 정상 파일 {len(refs)}개")
    print(f"이상점수 : max|z| = {score:.1f}   (임계값 {thr:.1f})")
    print(f"판정     : {verdict}")
    print("기준 대비 가장 크게 변한 특징:")
    for k in np.argsort(-np.abs(z))[:3]:
        print(f"   {names[k]:>14s}  z = {z[k]:+.1f}")
    print("=" * 60)

    # ---------------- 그림
    fig = plt.figure(figsize=(12, 7.5))
    t_ms = np.arange(x.shape[1]) / FS_SAMPLE * 1000
    show = t_ms <= 100
    ax1 = fig.add_subplot(2, 2, (1, 2))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for p, ph in enumerate("RST"):
        ax1.plot(t_ms[show], x[p, show], color=colors[p], lw=1.2, alpha=0.55, label=f"{ph} measured")
        ax1.plot(t_ms[show], fit[p, show], color=colors[p], lw=1.0, ls="--", label=f"{ph} LSM fit")
    ax1.set_xlabel("Time (ms)")
    ax1.set_ylabel("Current (A)")
    ax1.set_title(f"(1) 3-phase current and LSM reconstruction (first 100 ms)  —  residual {resid * 100:.2f}%",
                  fontsize=10, loc="left")
    lo, hi = ax1.get_ylim()
    ax1.set_ylim(lo, hi + (hi - lo) * 0.25)                  # 범례 자리
    ax1.legend(ncol=6, fontsize=7, loc="upper right")

    ax2 = fig.add_subplot(2, 2, 3)
    spec = np.abs(np.fft.rfft(x[0] - x[0].mean())) / (LEN / 2)
    freq = np.fft.rfftfreq(LEN, 1 / FS_SAMPLE)
    ax2.semilogy(freq, spec + 1e-6, color="#555555", lw=0.7)
    for name, f in zip(COMPONENT_NAMES, component_freqs(fs, fr)):
        if 0 < f < 500:
            c = "#d62728" if "fr" in name else ("#1f77b4" if "fs" in name else "#2ca02c")
            ax2.axvline(f, color=c, lw=0.8, alpha=0.6)
    ax2.set_xlim(0, 500)
    ax2.set_ylim(1e-4, None)
    # 로그축 눈금을 10^-1 같은 수식 대신 0.1, 0.01 로 표시 (맑은 고딕에 수식용 마이너스 글자가 없음)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Amplitude (A, phase R)")
    ax2.set_title("(2) Spectrum  (blue: fs harmonics, green: 1x–4x, red: sidebands)", fontsize=10, loc="left")

    ax3 = fig.add_subplot(2, 2, 4)
    top = np.argsort(-np.abs(z))[:8][::-1]
    bar_c = ["#d62728" if abs(z[k]) > thr else "#1f77b4" for k in top]
    ax3.barh([names[k] for k in top], np.abs(z[top]), color=bar_c)
    ax3.axvline(thr, color="k", ls="--", lw=1, label=f"threshold {thr:.1f}")
    ax3.set_xlabel("|z|  (change from this motor's normal reference)")
    ax3.set_title(f"(3) Anomaly score max|z| = {score:.1f}  →  {'FAULT SUSPECTED' if score > thr else 'NORMAL'}",
                  fontsize=10, loc="left", color="#d62728" if score > thr else "#2ca02c")
    ax3.legend(fontsize=8, loc="lower right")
    ax3.tick_params(axis="y", labelsize=8)

    fig.suptitle(f"{os.path.basename(test_path)}   |   motor {motor}   |   data: AI-Hub (NIA, Korea) or synthetic sample",
                 fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    if save:
        os.makedirs(os.path.dirname(save) or ".", exist_ok=True)
        fig.savefig(save, dpi=130)
        print(f"그림 저장: {save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
