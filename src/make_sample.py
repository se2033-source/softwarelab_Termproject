# make_sample.py — 합성 3상 전류 샘플 생성기 (1강 사인파 합성 응용)
#
# AI-Hub 원본은 이용약관상 제출·공개할 수 없으므로, 같은 CSV 형식(헤더 9줄 + 시간,R,S,T)으로
# 고장 패턴을 흉내 낸 합성 데이터를 만든다. demo.py 시연과 동작 확인용이며 실측 데이터가 아니다.
#
# 신호 모델 (상마다, 상 간 120° 위상차):
#   정상         : 기본파 fs + 5·7 고조파 + 아주 작은 측파대 + 잡음
#   회전체불평형 : 측파대 fs±fr 증가
#   축정렬불량   : 측파대 fs±2fr 증가 + 3상 진폭 불평형
#   베어링불량   : 베어링 결함 주파수 fb(≈3.6fr) 측파대 + 순간 충격(첨도 증가)
#   벨트느슨함   : 벨트 주파수(≈0.4fr)로 진폭 변조
#
# 사용법:  python src/make_sample.py            → data/sample/<kW>/<모터ID>/<상태>/*.csv

import os
import numpy as np

OUT = os.path.join("data", "sample")
FS_SAMPLE = 2000
N = 2000                     # 1초
SEED = 7
LABELS = ["정상", "베어링불량", "회전체불평형", "축정렬불량", "벨트느슨함"]
# (kW, 모터 ID, 명판 rpm, 고장 상태) — 모터마다 정상 + 고장 1종
MOTORS = [("2.2kW", "SYN-01", 1750, "베어링불량"),
          ("3.7kW", "SYN-02", 1745, "회전체불평형"),
          ("5.5kW", "SYN-03", 1755, "축정렬불량"),
          ("7.5kW", "SYN-04", 1760, "벨트느슨함")]
N_NORMAL, N_FAULT = 24, 8


def three_phase(rng, rpm, kw, label):
    t = np.arange(N) / FS_SAMPLE
    fs = 60.0 + rng.normal(0, 0.05)
    fr = rpm / 60.0 * (1 + rng.normal(0, 0.002))
    a1 = 4.0 * float(kw.replace("kW", "")) ** 0.8 * (1 + rng.normal(0, 0.03))   # 출력에 따른 전류 크기
    phase0 = rng.uniform(0, 2 * np.pi)
    x = np.zeros((3, N))
    for p in range(3):
        th = phase0 - 2 * np.pi * p / 3
        gain = 1.0
        if label == "축정렬불량":
            gain = 1 + [0.04, -0.03, -0.01][p]
        comps = [(fs, 1.0, 0.0), (5 * fs, 0.03, 0.4), (7 * fs, 0.02, 1.1),
                 (fs - fr, 0.003, 0.7), (fs + fr, 0.003, 2.0)]
        if label == "회전체불평형":
            comps += [(fs - fr, 0.02, 0.3), (fs + fr, 0.02, 1.5)]
        if label == "축정렬불량":
            comps += [(fs - 2 * fr, 0.015, 0.9), (fs + 2 * fr, 0.015, 2.4)]
        if label == "베어링불량":
            fb = 3.6 * fr
            comps += [(fs - fb, 0.01, 0.2), (fs + fb, 0.01, 1.7)]
        sig = sum(a * np.cos(2 * np.pi * f * t + th * (f / fs) + ph) for f, a, ph in comps)
        if label == "벨트느슨함":
            sig *= 1 + 0.10 * np.sin(2 * np.pi * 0.4 * fr * t + rng.uniform(0, 6.28))
        x[p] = a1 * gain * sig
    if label == "베어링불량":                      # 순간 충격: 감쇠 진동 펄스
        for t0 in rng.choice(N - 40, 6, replace=False):
            pulse = 0.35 * a1 * np.exp(-np.arange(40) / 6) * np.sin(2 * np.pi * 400 * np.arange(40) / FS_SAMPLE)
            x[:, t0:t0 + 40] += pulse
    x += rng.normal(0, 0.01 * a1, x.shape)
    return x


def write_csv(path, x, motor_id, rpm, kw, label, idx):
    t = np.arange(N) / FS_SAMPLE
    rms = np.sqrt((x ** 2).mean(axis=1))
    with open(path, "w", encoding="utf-8") as f:
        f.write("Date,2026-12-10 00:00:00\n")
        f.write(f"Filename,SYNTHETIC_{motor_id}_{idx:03d}.dat\n")
        f.write(f"Data Label,{label}\n")
        f.write(f"Label No,{LABELS.index(label):02d}\n")
        f.write(f"Motor Spec,{motor_id},{rpm},{kw.replace('kW', '')},0,\n")
        f.write("Period,1SEC\n")
        f.write(f"Sample Rate,{FS_SAMPLE}\n")
        f.write("RMS," + ",".join(f"{v:.5f}" for v in rms) + ",\n")
        f.write(f"Data Length,{N},\n")
        for i in range(N):
            f.write(f"{t[i]:g},{x[0, i]:.6f},{x[1, i]:.6f},{x[2, i]:.6f},\n")


def main():
    rng = np.random.default_rng(SEED)
    count = 0
    for kw, motor_id, rpm, fault in MOTORS:
        for label, n in [("정상", N_NORMAL), (fault, N_FAULT)]:
            d = os.path.join(OUT, kw, motor_id, label)
            os.makedirs(d, exist_ok=True)
            for i in range(n):
                write_csv(os.path.join(d, f"{motor_id}_{label}_{i:03d}.csv"),
                          three_phase(rng, rpm, kw, label), motor_id, rpm, kw, label, i)
                count += 1
    print(f"합성 샘플 {count}개 생성 → {OUT}  (실측 데이터 아님)")


if __name__ == "__main__":
    main()
