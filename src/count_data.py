# count_data.py — 폴더 경로(kW/모터ID/상태)만으로 파일 수 집계
import os, sys, collections

root = sys.argv[1]
by_label = collections.Counter()
by_kw_label = collections.Counter()
motors = collections.defaultdict(set)   # 상태별 모터 목록

for dirpath, _, files in os.walk(root):
    n = sum(f.endswith(".csv") for f in files)
    if n == 0:
        continue
    kw, motor, label = dirpath.split(os.sep)[-3:]
    by_label[label] += n
    by_kw_label[(kw, label)] += n
    motors[label].add(motor)

print("[상태별 파일 수]")
for k, v in by_label.most_common():
    print(f"  {k}: {v}개 (모터 {len(motors[k])}대)")

print("\n[kW별 x 상태별 파일 수]")
for (kw, label), v in sorted(by_kw_label.items()):
    print(f"  {kw:>6} | {label}: {v}")

print("\n[상태별 모터 ID]")
for k, s in motors.items():
    print(f"  {k}: {sorted(s)}")