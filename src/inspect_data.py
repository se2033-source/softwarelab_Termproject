# inspect_data.py — 사용법: python inspect_data.py <압축 푼 폴더 경로>
import sys, glob, collections, itertools

root = sys.argv[1] if len(sys.argv) > 1 else "."
files = glob.glob(f"{root}/**/*.csv", recursive=True)
print("CSV 파일 수:", len(files))

# 첫 파일의 헤더 9줄 출력 (데이터 형식 확인용)
with open(files[0], encoding="utf-8", errors="ignore") as f:
    print("\n[예시 헤더]", files[0])
    for line in itertools.islice(f, 11):
        print(line.rstrip()[:120])

label_cnt = collections.Counter()
label_watt = collections.Counter()
for path in files:
    with open(path, encoding="utf-8", errors="ignore") as f:
        head = [next(f, "") for _ in range(5)]
    label = head[3].split(",")[1].strip()   # 4번째 줄: 라벨
    watt = head[4].split(",")[3].strip()    # 5번째 줄: 출력(kW)
    label_cnt[label] += 1
    label_watt[(watt, label)] += 1

print("\n[라벨별 개수]", dict(sorted(label_cnt.items())))
print("\n[출력(kW), 라벨]별 개수")
for k, v in sorted(label_watt.items()):
    print(k, v)