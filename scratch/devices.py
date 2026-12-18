"""选择一块可用的 A100，尊重已有分配。查询时不在任何 GPU 上创建 CUDA 上下文。"""
import os
import subprocess
import time


def query(option):
    data = subprocess.check_output(
        ["nvidia-smi", option, "--format=csv,noheader,nounits"], text=True
    )
    return [[piece.strip() for piece in line.split(",")] for line in data.splitlines() if line]


def snapshot():
    active = {row[0] for row in query("--query-compute-apps=gpu_uuid")}
    allowed = os.environ.get("CUDA_VISIBLE_DEVICES")
    result = {}
    for index, uuid, model, used, free, util in query(
        "--query-gpu=index,uuid,name,memory.used,memory.free,utilization.gpu"
    ):
        if "A100" not in model or not all(v.isdigit() for v in (used, free, util)):
            continue
        if allowed is not None and not any(
            s == index or (s.startswith("GPU-") and uuid.startswith(s))
            for s in map(str.strip, allowed.split(","))
        ):
            continue
        result[uuid] = (index, int(used), int(free), int(util), uuid in active)
    return result


def try_select():
    samples = []
    for i in range(3):
        if i:
            time.sleep(1)
        samples.append(snapshot())
    candidates = []
    for uuid in set.intersection(*(set(s) for s in samples)):
        rows = [s[uuid] for s in samples]
        index = rows[0][0]
        used = max(r[1] for r in rows)
        util = max(r[3] for r in rows)
        busy = any(r[4] for r in rows)
        if not busy and used < 128 and util == 0:
            candidates.append((used, util, index, uuid))
    if not candidates:
        return None
    used, util, index, uuid = min(candidates)
    print(f"【启动前复查】GPU {index} 空闲，"
          f"三次采样最高 {used} MiB，利用率最高 {util}%。仅运行 8 次微型 kernel。")
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    return dict(index=int(index), shared=False, peak_used_mib=used, peak_util_pct=util)


def select_device():
    deadline = time.monotonic() + max(0, int(os.environ.get("LARK_WAIT_SECONDS", "180")))
    while True:
        result = try_select()
        if result:
            return result
        left = deadline - time.monotonic()
        if left <= 0:
            print("【未执行】未找到满足负载限制的 A100，未启动 CUDA。")
            raise SystemExit(75)
        print(f"【等待】无合适的 A100，约剩 {left:.0f} 秒。")
        time.sleep(min(8, left))
