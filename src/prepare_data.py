# prepare_data.py — 상태별 N개씩 균형 샘플링해 npz 하나로 저장
import os, sys, random, collections
import numpy as np
import pandas as pd

ROOT = sys.argv[1]                  # ...\2._Validation\current
PER_CLASS = 1000                    # 상태별 샘플 수
LEN = 2000                          # 2kHz x 1초
SEED = 42
LABELS = ["정상", "베어링불량", "회전체불평형", "축정렬불량", "벨트느슨함"]
OUT_DIR = "data"                    # 결과 저장 폴더 (저장소 최상위에서 실행)

random.seed(SEED)

# 1) (상태, 모터키)별 파일 목록 모으기 — 모터키 = "kW/모터ID"
groups = collections.defaultdict(list)
for dirpath, _, files in os.walk(ROOT):
    csvs = [f for f in files if f.endswith(".csv")]
    if not csvs:
        continue
    kw, motor, label = dirpath.split(os.sep)[-3:]
    groups[(label, f"{kw}/{motor}")] += [os.path.join(dirpath, f) for f in csvs]

# 2) 상태별로 모터마다 고르게 뽑기
picked = []
for label in LABELS:
    motors = [m for (l, m) in groups if l == label]
    per_motor = PER_CLASS // len(motors) + 1
    pool = []
    for m in motors:
        files = groups[(label, m)]
        pool += [(label, m, f) for f in random.sample(files, min(per_motor, len(files)))]
    picked += random.sample(pool, min(PER_CLASS, len(pool)))
print("선택된 파일 수:", len(picked))

# 3) 읽어서 배열로 저장
X, y, motor_keys, rpms, paths = [], [], [], [], []
for i, (label, m, path) in enumerate(picked):
    with open(path, encoding="utf-8", errors="ignore") as f:
        head = [next(f) for _ in range(9)]
    rpm = float(head[4].split(",")[2])                       # Motor Spec 줄
    data = pd.read_csv(path, header=None, skiprows=9, usecols=[1, 2, 3]).to_numpy(np.float32)
    if len(data) < LEN:
        continue                                             # 길이 부족 파일 제외
    X.append(data[:LEN].T)                                   # [3, 2000]
    y.append(LABELS.index(label))
    motor_keys.append(m)
    rpms.append(rpm)
    paths.append(path)
    if (i + 1) % 500 == 0:
        print(f"{i + 1}/{len(picked)} 읽음")

os.makedirs(OUT_DIR, exist_ok=True)
np.savez_compressed(os.path.join(OUT_DIR, "dataset_5k.npz"), X=np.stack(X), y=np.array(y),
                    motor=np.array(motor_keys), rpm=np.array(rpms), labels=np.array(LABELS))
pd.DataFrame({"path": paths, "label": [LABELS[k] for k in y], "motor": motor_keys}).to_csv(
    os.path.join(OUT_DIR, "dataset_5k_files.csv"), index=False, encoding="utf-8-sig")
print("저장 완료: X", np.stack(X).shape, "| 상태별", collections.Counter(y))
