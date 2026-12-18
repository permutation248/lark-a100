"""从仓库根目录运行。只测试原始 CUDA 核函数的数值结果，不参与 Lean 证明。"""
import argparse
import hashlib
import json
import math
import runpy
import shlex
import shutil
import struct
import subprocess
from pathlib import Path

import torch

from devices import select_device


# 三个 kernel 都没有边界检查。先核对原有调用约定，防止改过的任务越界。
SUPPORTED = {
    "vector_add": (["x", "y"], [4], 2, 2),
    "reverse": (["x"], [4], 1, 4),
    "matmul": (["a", "b"], [2, 2], 1, 4),
}


def read_task(name, src):
    task = json.loads((src / "task.json").read_text())
    buffers = task["buffers"]
    inputs = [buf["name"] for buf in buffers[:-1]]
    shape = buffers[-1]["shape"]
    grid, block = task["launch"]["grid"], task["launch"]["block"]
    if (task["entry"] != name or task["language"] != "cuda"
            or (inputs, shape, grid, block) != SUPPORTED[name]
            or [b["role"] for b in buffers] != ["input"] * len(inputs) + ["output"]
            or any(b["dtype"] != "float32" or b["shape"] != shape for b in buffers)):
        raise ValueError("任务与原始 CUDA 示例的固定形状或调用约定不匹配")
    return task, inputs, shape, grid, block


def cases(name, shape, n):
    def fp32(data):
        return torch.tensor(data, dtype=torch.float32).reshape(shape)

    yield "全零", [torch.zeros(shape, dtype=torch.float32) for _ in range(n)]
    x = fp32([-3, 0, 2, 5])
    y = fp32([1, -2, 4, -1])
    yield "非对称", [x, y][:n]
    if name == "matmul":
        yield "单位矩阵", [x, torch.eye(2, dtype=torch.float32)]
        # 二的幂可精确表示，乘积与中间累加均不溢出。
        q = float(2**60)
        yield "大数抵消", [fp32([q, q, -q, q]), fp32([q, -q, -q, q])]
    else:
        yield "正负与零", [fp32([0.0, -0.0, 1.0, -1.0]), -x][:n]
        info = torch.finfo(torch.float32)
        z = fp32([info.tiny, -info.tiny, info.max / 2, -info.max / 2])
        yield "有限值边界", [z, z][:n]
    for seed in (0, 7, 42, 2026):
        generator = torch.Generator().manual_seed(seed)
        yield f"随机种子 {seed}", [
            torch.randn(shape, dtype=torch.float32, generator=generator) for _ in range(n)
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", choices=SUPPORTED)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    name, dst = args.example, args.directory
    src = Path("examples") / name
    torch.set_num_threads(1)
    task, inputs, shape, grid, block = read_task(name, src)
    elems = math.prod(shape)
    dst.mkdir(parents=True, exist_ok=True)

    def run(*cmd, capture=False):
        command = shlex.join(map(str, cmd))
        print(f"$ {command}", flush=True)
        with (dst / "commands.log").open("a") as log:
            print(command, file=log)
        return subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE if capture else None).stdout

    # 不改写 kernel.cu，host 直接 include 原文件，另编 PTX 供阅读。
    print(f"【GPU 数值测试】{name}  shape={shape}  grid={grid}  block={block}")
    nvcc = ["nvcc", "-arch=sm_80", "-O3", "-std=c++17"]
    host = dst / "host"
    run(*nvcc, f"-I{src}", f"-DTASK_ENTRY={task['entry']}", f"-DTASK_INPUTS={len(inputs)}",
        f"-DTASK_ELEMS={elems}", f"-DTASK_GRID={grid}", f"-DTASK_BLOCK={block}",
        "scratch/host.cu", "-o", host)
    run(*nvcc, "--ptx", src / "kernel.cu", "-o", dst / "kernel.ptx")
    ptx = (dst / "kernel.ptx").read_text()
    if ".target sm_80" not in ptx or f".entry {name}(" not in ptx:
        raise RuntimeError("PTX 的目标架构或 kernel 入口不匹配")
    sass_status = "未安装 cuobjdump"
    if shutil.which("cuobjdump"):
        try:
            sass = run("cuobjdump", "--dump-sass", host, capture=True)
            if task["entry"] not in sass:
                raise ValueError("反汇编中没有目标 kernel")
            (dst / "kernel.sass").write_text(sass)
            sass_status = "已导出"
        except (subprocess.CalledProcessError, ValueError) as exc:
            sass_status = f"导出失败，{exc}"
    print(f"SASS {sass_status}")

    reference = runpy.run_path(str(src / "reference.py"))["reference"]
    samples = list(cases(name, shape, len(inputs)))
    raw_in, raw_out = dst / "inputs.f32", dst / "outputs.f32"
    with raw_in.open("wb") as stream:
        for _, tensors in samples:
            for x in tensors:
                stream.write(struct.pack(f"={elems}f", *x.flatten().tolist()))
    selection = select_device()
    device = json.loads(run(host, raw_in, raw_out, capture=True))
    print(f"GPU {device['name']}  sm_{device['sm']}  实际启动 {device['launches']} 次")
    if device["launches"] != len(samples):
        raise RuntimeError("实际 kernel 启动次数不匹配")
    output = torch.frombuffer(bytearray(raw_out.read_bytes()), dtype=torch.float32)
    output = output.reshape(len(samples), *shape)

    # Matmul 的 FMA 及 CPU 点积舍入顺序可能不同。
    atol, rtol = (1e-6, 1e-5) if name == "matmul" else (0.0, 0.0)
    rows = []
    for (label, tensors), actual in zip(samples, output, strict=True):
        expected = reference(*tensors)
        if expected.shape != actual.shape or expected.dtype != actual.dtype:
            raise RuntimeError("PyTorch 输出形状或类型不匹配")
        finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
        passed = finite and torch.allclose(actual, expected, atol=atol, rtol=rtol)
        error = (actual.double() - expected.double()).abs().max().item() if finite else None
        data = {k: v.tolist() for k, v in zip(inputs, tensors, strict=True)}
        row = dict(case=label, inputs=data, gpu=actual.tolist(), reference=expected.tolist(),
                   max_abs_error=error, passed=passed)
        print(f"[{'通过' if passed else '失败'}] {label}  输入={data}  GPU={row['gpu']}  "
              f"PyTorch CPU={row['reference']}  最大绝对误差={error}")
        if not finite:
            row.update(gpu=str(row["gpu"]), reference=str(row["reference"]))
        rows.append(row)

    passed_count = sum(row["passed"] for row in rows)
    errors = [row["max_abs_error"] for row in rows]
    worst = None if None in errors else max(errors)
    files = (src / "kernel.cu", src / "reference.py", src / "task.json",
             Path("scratch/host.cu"), raw_in, raw_out, dst / "kernel.ptx")
    report = dict(task=task, device=device, selection=selection, pytorch=torch.__version__, reference_device="cpu",
                  sass=sass_status, atol=atol, rtol=rtol, cases=rows, passed_count=passed_count,
                  passed=passed_count == len(rows), max_abs_error=worst,
                  sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (dst / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                 allow_nan=False) + "\n")
    print(f"【GPU 数值结果】{passed_count}/{len(rows)}  最大绝对误差={worst}  "
          f"atol={atol}  rtol={rtol}  详见 {dst / 'results.json'}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
