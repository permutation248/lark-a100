"""Verify a newly archived PTX GEMM run and write its summary and inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from lark_kernels import ptx_matrix_certificate as checker  # noqa: E402

CASE = REPO / "reproduction/ptx/full-size/gemm"
ENTRY = "induction_gemm_cuda_1_64_256_512"
INPUT_HASHES = {
    "kernel.ptx": "896f2337328f9bb0b62975117174405f0eab90560fe91c672beb31094e86c74c",
    "reference.py": "18cc07d00af098bcc9c2d94fb5b3805f4264c810d64ca9814c07e9e25f0db466",
    "contract.json": "2a2eb23fa4daf7b7a97bb7024e2e53648952698b0f6747e5609e89f3b4309f41",
}
CONTROLS = (
    "wrong-product",
    "wrong-loop-counter-stride",
    "wrong-B-pointer-stride",
    "conflicting-output-address",
)
STAGES = {
    "export": "源程序绑定与 Lean 证明",
    "replay": "独立源码重放",
    "controls": "四项 Lean 绑定负例",
    "gpu": "A100 原始 PTX 实测",
    "archive_replay": "归档后再次独立重放",
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(condition, message: str):
    if not condition:
        raise ValueError(message)


def is_nonnegative_finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def successful_lean(row):
    require(row["exit_code"] == 0 and row["timed_out"] is False,
            "Lean 返回非零退出码或超时")


def check_proof(run: Path, folder: str):
    directory = run / folder
    checker.check_inventory(directory)
    result = read_json(directory / "results.json")
    require(result["source_bound_proof_accepted"] is True
            and result["status"] == "verified-source-bound-full-PTX-GEMM",
            "未获得完整 PTX GEMM 源绑定证明")
    require(result["shapes"] == [[64, 256], [256, 512], [64, 512]]
            and result["dtypes"] == ["float16"] * 3
            and result["launch"] == {"grid": 32768, "block": 1, "warp": 32}
            and result["unchanged_CUDA_contract_fuel"] == [1030, 1, 1, 1]
            and result["PTX_instructions"] == 171,
            "固定任务范围发生变化")
    require(result["input_bindings"] == INPUT_HASHES,
            "证明输入哈希与固定案例不一致")
    for name, expected in INPUT_HASHES.items():
        require(sha256(directory / name) == expected,
                f"归档输入字节不一致：{folder}/{name}")
    require(result["lean_binary_sha256"] == checker.LEAN_SHA256
            and result["lean_version"].startswith("Lean (version 4.19.0,")
            and result["limits"] == checker.LIMITS,
            "Lean 二进制/版本或原始资源限制发生变化")
    require(result["old_owned_olean_cache_used"] is False
            and result["owned_Lean_modules_freshly_compiled"] == len(checker.MODULES)
            and len(result["module_checks"]) == len(checker.MODULES),
            "没有从源文件重新构建全部 Lean 模块")
    for name, row in zip(checker.MODULES, result["module_checks"], strict=True):
        successful_lean(row)
        require(row["module"] == "Lark." + name
                and (directory / f"modules/Lark/{name}.olean").is_file(),
                f"缺少 {name} 的新编译模块")
    successful_lean(result["main_check"])
    require(result["main_sha256"] == sha256(directory / "Main.lean"),
            "Main.lean 哈希不一致")
    require(result["reference_ast_sha256"] == sha256(directory / "reference-ast.json")
            and result["source_bindings_sha256"] == sha256(directory / "source-bindings.json"),
            "AST 或源绑定哈希不一致")
    return result


def check_replay(run: Path, folder: str):
    original = run / "export"
    proof = check_proof(run, folder)
    replay_dir = run / folder
    result = read_json(replay_dir / "replay.json")
    require(result["status"] == "fresh-source-only-PTX-GEMM-proof-replay-passed"
            and result["main_regenerated_identically"] is True
            and result["owned_modules_freshly_compiled"] == len(checker.MODULES)
            and result["old_owned_olean_cache_used"] is False,
            "独立重放未重新生成 Main 或重用了旧缓存")
    require(result["recording_manifest_sha256"] == sha256(original / "manifest.json")
            and result["fresh_export_manifest_sha256"]
            == sha256(replay_dir / "proof-export-manifest.json")
            and result["main_sha256"] == sha256(original / "Main.lean")
            == proof["main_sha256"],
            "重放哈希没有绑定归档中的 export")
    return result


def check_controls(run: Path):
    directory = run / "controls"
    checker.check_inventory(directory)
    result = read_json(directory / "results.json")
    require(result["status"] == "full-size-PTX-GEMM-source-controls-passed"
            and result["direct_Lean_negative_controls"] == 4
            and result["timeouts"] == 0,
            "需要四个 Lean 源绑定拒绝且零超时")
    require(result["recording_manifest_sha256"] == sha256(run / "export/manifest.json")
            and result["gpu_trials"] == 0 and result["nvidia_execution"] is False,
            "负例记录范围或输入绑定不一致")
    positive = check_replay(run, "controls/positive-source-only-replay")
    require(result["positive"] == positive, "负例的正例重放记录不一致")
    rows = result["negative_controls"]
    require([row["control"] for row in rows] == list(CONTROLS), "四个负例名单不完整")
    for row in rows:
        name = row["control"]
        case = directory / name
        require(read_json(case / "results.json") == row, f"{name} 结果不一致")
        require(row["reader_accepted"] is True and row["source_fragments_changed"] == 1
                and row["all_shapes_dtypes_geometry_and_CUDA_fuel_unchanged"] is True
                and row["channel"] == "source-program-equality-proof-refused",
                f"{name} 没有到达预期的 Lean 源绑定检查")
        require(type(row["Lean"]["exit_code"]) is int and row["Lean"]["exit_code"] != 0
                and row["Lean"]["timed_out"] is False, f"{name} 未获有效拒绝")
        log = (case / "Main.log").read_text()
        proof_line = next(i + 1 for i, line in enumerate((case / "Main.lean").read_text().splitlines())
                          if line.startswith("theorem source_program "))
        errors = [int(value) for value in re.findall(r"Main\.lean:([0-9]+):[0-9]+: error:", log)]
        require(proof_line in errors and "tactic 'decide' proved that" in log and "is false" in log
                and not any(s in log for s in (
                    "maximum recursion", "maximum number of heartbeats", "maximum heartbeats",
                    "Stack overflow", "Lean process timed out.")),
                f"{name} 日志并非预期的 source_program 拒绝")
        require(sha256(case / "Main.log") == row["Lean"]["log_sha256"]
                and sha256(case / "Main.lean") == row["main_sha256"]
                and sha256(case / "kernel.ptx") == row["source_sha256"]
                != INPUT_HASHES["kernel.ptx"], f"{name} 源和日志绑定不一致")
        for file in ("contract.json", "reference.py"):
            require(sha256(case / file) == INPUT_HASHES[file], f"{name} 修改了规约")
    return result


def check_gpu(run: Path):
    result = read_json(run / "gpu/results.json")
    require(result["status"] == "passed" and result["passed"] is True,
            "GPU 硬件实测未全部通过")
    require(result["ptx_sha256"] == result["source_ptx_sha256"]
            == sha256(run / "export/kernel.ptx") == INPUT_HASHES["kernel.ptx"],
            "GPU 加载的 PTX 字节与证书不一致")
    device = result["device"]
    require("A100" in device["name"] and device["sm"] == 80
            and type(device["index"]) is int and device["driver_version"],
            "没有实测的 A100 sm_80 设备证据")
    require(result["driver_api"]["module_loader"] == "cuModuleLoad"
            and result["driver_api"]["launch"] == "cuLaunchKernel"
            and result["driver_api"]["synchronize"] == "cuCtxSynchronize"
            and result["reference_device"] == "cpu"
            and result["input_bindings"] == INPUT_HASHES,
            "GPU 未记录原始 PTX 的 CUDA Driver API 加载和 CPU 参考")
    launch = result["launch"]
    require(launch["entry"] == ENTRY and launch["grid"] == [32768, 1, 1]
            and launch["block"] == [1, 1, 1] and launch["shared_mem_bytes"] == 0,
            "GPU 启动范围变化")
    cases = result["cases"]
    count = len(cases)
    require(count >= 4 and result["case_count"] == result["actual_gpu_launches"]
            == result["passed_count"] == count, "GPU 启动次数或样本数不足")
    require(result["tolerances"] == {
        "pytorch": {"atol": 0.001, "rtol": 0.001}, "ordered": {"atol": 0, "rtol": 0}
    }, "GPU 容差与预先设定值不一致")
    names = {case["name"] for case in cases}
    require({"zeros", "sparse-row-column-markers", "alternating-signs"} <= names
            and any(type(case["seed"]) is int for case in cases),
            "缺少指定的全零、稀疏、正负交错或固定种子随机输入")
    expected_files = {
        "a": ([64, 256], "float16", 2 * 64 * 256),
        "b": ([256, 512], "float16", 2 * 256 * 512),
        "gpu": ([64, 512], "float16", 2 * 64 * 512),
        "pytorch": ([64, 512], "float16", 2 * 64 * 512),
        "ordered": ([64, 512], "float16", 2 * 64 * 512),
        "ordered_fp32": ([64, 512], "float32", 4 * 64 * 512),
    }
    gpu_root = run / "gpu"
    seen_paths = set()
    for case in cases:
        require(case["passed"] is True, f"{case['name']} 未通过")
        require(is_nonnegative_finite(case["launch_seconds"]),
                f"{case['name']} 缺少实际启动的耗时")
        require(set(case["files"]) == set(expected_files),
                f"{case['name']} 缺少二进制输入、输出或参考文件")
        for name, (shape, dtype, size) in expected_files.items():
            metadata = case["files"][name]
            path = gpu_root / metadata["path"]
            require(path.resolve().is_relative_to(gpu_root.resolve()) and path.is_file()
                    and path.resolve() not in seen_paths, "重复或越界的 GPU 样本文件")
            seen_paths.add(path.resolve())
            require(metadata["shape"] == shape and metadata["dtype"] == dtype
                    and metadata["nbytes"] == path.stat().st_size == size
                    and metadata["sha256"] == sha256(path),
                    f"{case['name']} 的 {name} 原始文件哈希、形状或大小不一致")
        for reference in ("pytorch", "ordered"):
            comparison = case["comparisons"][reference]
            require(comparison["passed"] is True and comparison["checked_outputs"] == 32768
                    and comparison["exceeded_count"] == comparison["nonfinite_count"] == 0
                    and is_nonnegative_finite(comparison["max_abs_error"]),
                    f"{case['name']} 的 {reference} 全输出检查未通过")
    for reference in ("pytorch", "ordered"):
        require(result["max_abs_error"][reference]
                == max(case["comparisons"][reference]["max_abs_error"] for case in cases),
                f"{reference} 汇总误差与逐组数据不一致")
    return result


def check_archive_replay(run: Path):
    result = check_replay(run, "logs/archive-replay-evidence")
    require(read_json(run / "logs/archive-replay.json") == result,
            "归档重放摘要与完整重放证据不一致")
    return result


def load_steps(run: Path):
    rows = {}
    path = run / "logs/steps.jsonl"
    if path.exists():
        for text in path.read_text(encoding="utf-8").splitlines():
            if text.strip():
                row = json.loads(text)
                require(row["name"] not in rows, f"重复的阶段日志：{row['name']}")
                rows[row["name"]] = row
    return rows


def check_step(run: Path, row):
    require(type(row["exit_code"]) is int and row["exit_code"] == 0
            and is_nonnegative_finite(row["elapsed_seconds"]) and row["command"],
            "阶段命令失败、缺少耗时或退出码")
    log = Path(row["log"])
    paths = [log] if log.is_absolute() else [run / log, run / "logs" / log]
    require(any(path.is_file() and path.resolve().is_relative_to(run.resolve()) for path in paths),
            f"阶段命令日志缺失：{row['log']}")


def relative(run: Path, target: Path) -> str:
    return Path(os.path.relpath(target, run)).as_posix()


def link(run: Path, path: str, label: str | None = None) -> str:
    # Partial failures can lack a file. Keep its path visible without creating broken links.
    return f"[{label or path}]({path})" if (run / path).is_file() else f"`{path}`"


def link_theorem(run: Path, name: str):
    path = "export/owned-sources/lean/Lark/PtxMatrix.lean"
    source = run / path
    if source.is_file():
        for number, line in enumerate(source.read_text().splitlines(), 1):
            if line.startswith(f"theorem {name} "):
                return f"[`{name}`]({path}#L{number})"
    return f"`{name}`"


def write_readme(run: Path, baseline: str, work: Path, stages: dict, results: dict):
    status_text = {"passed": "通过", "failed": "失败", "not_executed": "未执行"}
    passed = all(data["status"] == "passed" for data in stages.values())
    lines = [
        "# Full-size FP16 PTX GEMM · A100 复现记录",
        "",
        f"**总体结论：{'通过' if passed else '未通过'}**",
        "",
        f"- 唯一算子 FP16 A[64,256] × B[256,512]，FP32 累加并转 FP16 C[64,512]。",
        "- 目标 sm_80，grid=(32768,1,1)，block=(1,1,1)，共 32768 个输出。",
        f"- 基线提交 `{baseline}`，本轮输出 `{relative(REPO, run)}`。",
        f"- 工作区外的临时实验目录 `{work}`。",
        f"- 固定实验方法见 [{relative(run, REPO / 'reproduction/ptx/MATRIX.md')}]"
        f"({relative(run, REPO / 'reproduction/ptx/MATRIX.md')})。",
        "",
        "从项目根目录执行。",
        "",
        "```bash",
        "bash scratch/mini_ptx_gemm.sh",
        "```",
        "",
        "| 环节 | 结论 | 总耗时（秒） | 退出码 | 结果 |",
        "|---|---|---:|---:|---|",
    ]
    result_paths = {
        "export": "export/results.json",
        "replay": "replay/replay.json",
        "controls": "controls/results.json",
        "gpu": "gpu/results.json",
        "archive_replay": "logs/archive-replay.json",
    }
    for name, label in STAGES.items():
        data = stages[name]
        row = data.get("step", {})
        elapsed = row.get("elapsed_seconds")
        elapsed_text = f"{elapsed:.3f}" if is_nonnegative_finite(elapsed) else "—"
        lines.append(f"| {label} | {status_text[data['status']]} | {elapsed_text} | "
                     f"{row.get('exit_code', '—')} | {link(run, result_paths[name])} |")
        if data.get("error"):
            lines.append(f"<!-- {name} diagnosis: {str(data['error']).replace('-->', '')} -->")
    lines.extend([
        "",
        f"所有命令、输出、耗时和退出码见 {link(run, 'logs/steps.jsonl')} 及其对应日志。",
        "",
        "## 输入、翻译和证明",
        "",
        "| 内容 | 本轮文件 | 原始代码 |",
        "|---|---|---|",
    ])
    for name, original in (("kernel.ptx", "kernel.ptx"), ("reference.py", "reference.py"),
                           ("contract.json", "task.json")):
        source = relative(run, CASE / original)
        lines.append(f"| {name} | {link(run, 'export/' + name)} | [{original}]({source}) |")
    result = results.get("export", {})
    lines.extend([
        "",
        "| 输入 SHA-256 | 哈希 |",
        "|---|---|",
        *[f"| {name} | `{digest}` |" for name, digest in INPUT_HASHES.items()],
        "",
        f"Lean 4.19.0 二进制固定哈希为 `{checker.LEAN_SHA256}`。",
        "",
        f"- PTX reader/IR 和原始规约 AST 分别见 {link(run, 'export/translation.json')} 和 "
        f"{link(run, 'export/reference-ast.json')}。",
        f"- 全部 SDK 和 Lean 实现保存在 `export/owned-sources/`，"
        f"{link(run, 'export/source-bindings.json')} 绑定各文件的实际字节。",
        f"- {link(run, 'export/Main.lean')} 将 171 条 PTX 指令绑定到特定证明程序，"
        f"将解析后的参考 AST 绑定到闭合的 GEMM 规约，并检查六个定理。"
        f"实际 Lean 输出见 {link(run, 'export/Main.log')}。",
        f"- 归档主证明文件 SHA-256 为 `{result.get('main_sha256', '未得到')}`，"
        "所有复核使用相同主文件字节。",
        "",
        "本轮专用证明的核心定理来自 PtxMatrix.lean。",
        "",
        "| 定理 | 作用 |",
        "|---|---|",
        f"| {link_theorem(run, 'runTerms_execute')} | 在一轮 16 项的循环体中归纳执行若干乘加项，"
        "证明实际指令转移及累加、指针、读取等 BodyInvariant。 |",
        f"| {link_theorem(run, 'runChunks_execute')} | 对 16 轮真实回跳循环归纳执行并维持 "
        "LoopInvariant，包括程序计数器、A/B 指针、循环计数器和累加器。 |",
        f"| {link_theorem(run, 'launch_raceFree')} | 由每个线程的访问安全性质推出覆盖全部 32768 "
        "个活跃线程的实际访存轨迹无竞争。 |",
        f"| {link_theorem(run, 'kernel_correct')} | 对任意抽象标量输入和外部内存，把整个 launch "
        "执行、无竞争、全部输出等于有序 256 项规约和输出区外内存不变合成 Correct。 |",
        "",
        "## 源程序绑定负例",
        "",
        "下列负例使用上游控制脚本，各自只改变一个 PTX 源片段，规约与形状保持不变。",
        "",
        "| 负例 | 修改 | Lean 检查日志 |",
        "|---|---|---|",
    ])
    control_descriptions = ("乘法改为加法", "外层循环计数器步长 16 改为 8",
                            "B 指针步长 16384 改为 1024", "将 C 的写入地址改为错误地址")
    for name, description in zip(CONTROLS, control_descriptions, strict=True):
        lines.append(f"| {name} | {description} | "
                     f"{link(run, f'controls/{name}/Main.log')} |")
    lines.extend([
        "",
        "有效负例要求实际 reader 成功，Lean 在 source_program 处报告 decide 证明该等式为假，"
        "且无超时或资源上限报错。该结果针对固定专用证明的源程序绑定。全部变异版仅由 Lean 检查。",
        "",
        "## A100 数值实验",
        "",
    ])
    gpu = results.get("gpu", {})
    if gpu:
        device = gpu.get("device", {})
        lines.extend([
            f"本次实际设备为 {device.get('name')}，设备号 {device.get('index')}，"
            f"驱动 {device.get('driver_version')}，采样时间 {device.get('selected_at_utc')}。",
            f"实际启动 {gpu.get('actual_gpu_launches')} 次，GPU 装载 PTX SHA-256 为 "
            f"`{gpu.get('ptx_sha256')}`。",
            f"固定容差为 PyTorch CPU `{gpu.get('tolerances', {}).get('pytorch')}`，"
            f"K 顺序 FP32 后转 FP16 `{gpu.get('tolerances', {}).get('ordered')}`。",
            "",
            "| 输入 | 种子 | PyTorch CPU 最大绝对误差 | 超差数 | K 顺序参考最大绝对误差 | 超差数 |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for case in gpu.get("cases", []):
            p = case.get("comparisons", {}).get("pytorch", {})
            o = case.get("comparisons", {}).get("ordered", {})
            lines.append(f"| {case.get('name')} | {case.get('seed')} | {p.get('max_abs_error')} | "
                         f"{p.get('exceeded_count')} | {o.get('max_abs_error')} | {o.get('exceeded_count')} |")
    else:
        lines.append("本轮未取得可验收的 GPU 结果。")
    lines.extend([
        "",
        f"{link(run, 'gpu/results.json')} 记录样本对应文件、固定种子、全部检查统计及首个差异。"
        "实际输入、GPU 输出、两种参考输出位于 gpu/。"
        "GPU 加载的是证书内的原始 PTX；CPU 通过原始 reference.py 与按 K 顺序进行的独立累加构造参考值。",
        "",
        "## 归档及边界",
        "",
        f"三份上游目录 export/、replay/、controls/ 保留了全部受清单约束的源码、.olean 和日志，"
        f"各自的 manifest.json 可独立检查。复制后再次从 export/ 运行独立 replay，完整记录在 "
        f"`logs/archive-replay-evidence/`，摘要为 {link(run, 'logs/archive-replay.json')}。",
        "",
        f"汇总文件为 {link(run, 'summary.json')}。完整归档可从本目录执行 "
        "`sha256sum -c SHA256SUMS` 校验。",
        "",
        "本轮形式化结论针对声明的抽象标量解释下的专用单线程 Block GEMM。",
        "逻辑指针来源、对齐且不重叠和不回绕的分配、Python 解析和参考形式化、标量操作对应关系仍属于可信假设。",
        "Tensor Core、共享内存协作、LLM 自动分段和全部 IEEE 浮点行为超出本案例的证明范围。"
        "单独的 CUDA Driver API 实测给出了有限样本的硬件数值对照。"
        "四个绑定负例只展示固定源程序绑定定理对变异 PTX 的拒绝。",
    ])
    failed = [f"- {STAGES[name]}：{stage.get('error', stage['status'])}"
              for name, stage in stages.items() if stage["status"] != "passed"]
    if failed:
        lines.extend(["", "## 未通过或未执行的环节", "", *failed])
    (run / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_manifest(run: Path):
    entries = []
    for path in sorted(run.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"归档中包含未展开的符号链接：{path}")
        if path.is_file() and path != run / "SHA256SUMS":
            name = path.relative_to(run).as_posix()
            require("\n" not in name and "\r" not in name and "\\" not in name,
                    f"不安全的归档文件名：{name}")
            entries.append(f"{sha256(path)}  {name}\n")
    (run / "SHA256SUMS").write_text("".join(entries), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    require(run.is_dir() and run.is_relative_to(REPO / "scratch/runs/ptx_gemm_fp16_m64_n512_k256_sm80"),
            "报告必须生成于对应的独立 run 目录")
    require(all(not (run / name).exists() for name in ("README.md", "summary.json", "SHA256SUMS")),
            "拒绝覆盖已生成的实验报告")
    require(re.fullmatch(r"[0-9a-f]{40}", args.baseline) is not None,
            "需要完整 Git 基线 SHA")
    checks = {
        "export": lambda: check_proof(run, "export"),
        "replay": lambda: check_replay(run, "replay"),
        "controls": lambda: check_controls(run),
        "gpu": lambda: check_gpu(run),
        "archive_replay": lambda: check_archive_replay(run),
    }
    try:
        steps = load_steps(run)
        steps_error = None
    except Exception as exc:
        steps, steps_error = {}, str(exc)
    stages = {}
    results = {}
    for name, check in checks.items():
        step = steps.get(name)
        if step is None:
            stages[name] = {"status": "not_executed", "error": steps_error or "无阶段执行记录"}
            continue
        if name == "gpu" and step.get("exit_code") == 75:
            result_path = run / "gpu/results.json"
            if result_path.is_file() and read_json(result_path).get("status") == "not_executed":
                stages[name] = {"status": "not_executed", "step": step,
                                "error": "等待期间无符合空闲条件的 A100"}
                print(f"{STAGES[name]}: not_executed", flush=True)
                continue
        try:
            check_step(run, step)
            results[name] = check()
            stages[name] = {"status": "passed", "step": step}
        except Exception as exc:
            stages[name] = {"status": "failed", "step": step, "error": str(exc)}
        print(f"{STAGES[name]}: {stages[name]['status']}", flush=True)

    passed = all(item["status"] == "passed" for item in stages.values())
    summary = {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "baseline": args.baseline,
        "run": relative(REPO, run),
        "entry": ENTRY,
        "shape": {"m": 64, "n": 512, "k": 256},
        "launch": {"target": "sm_80", "grid": [32768, 1, 1], "block": [1, 1, 1]},
        "inputs_sha256": INPUT_HASHES,
        "lean_binary_sha256": checker.LEAN_SHA256,
        "acceptance": stages,
        "source_bound_proof_accepted": results.get("export", {}).get("source_bound_proof_accepted", False),
        "main_regenerated_identically": results.get("replay", {}).get("main_regenerated_identically", False),
        "direct_Lean_negative_controls": results.get("controls", {}).get("direct_Lean_negative_controls", 0),
        "negative_control_timeouts": results.get("controls", {}).get("timeouts"),
        "archive_main_regenerated_identically": results.get("archive_replay", {}).get(
            "main_regenerated_identically", False),
        "gpu": {name: results.get("gpu", {}).get(name)
                for name in ("status", "device", "case_count", "actual_gpu_launches",
                             "passed_count", "max_abs_error", "tolerances", "ptx_sha256")},
        "evidence": {"export": "export/results.json", "replay": "replay/replay.json",
                     "controls": "controls/results.json", "gpu": "gpu/results.json",
                     "archive_replay": "logs/archive-replay.json"},
    }
    (run / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                    encoding="utf-8")
    write_readme(run, args.baseline, args.work, stages, results)
    write_manifest(run)
    print(f"完整归档清单：{run / 'SHA256SUMS'}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
