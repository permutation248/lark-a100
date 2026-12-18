"""按阶段顺序复现实验。失败时保留日志，独立阶段可继续。"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import negative
from lark_kernels.ir import Task, lean_spec
from lark_kernels.spec import read_spec

BASE = "0911ad6ec09aea6bc9dd37ae4526165a531e62c1"
NAMES = ("vector_add", "reverse", "matmul")
FILES = ("kernel.cu", "reference.py", "task.json")
CLI = ("python3", "-m", "lark_kernels")


class Skip(Exception):
    pass


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def run(log, *cmd, cwd=Path(".")):
    shown = shlex.join(map(str, cmd))
    print(f"$ (cd {cwd} && {shown})")
    with log.open("w") as dest:
        try:
            with subprocess.Popen(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT) as proc:
                for line in proc.stdout:
                    print(line, end="")
                    dest.write(line)
                    dest.flush()
                code = proc.wait()
        except FileNotFoundError as e:
            code = 127
            print(e)
            print(e, file=dest)
    output = log.read_text()
    with (log.parent / "steps.jsonl").open("a") as f:
        print(json.dumps(dict(command=shown, cwd=str(cwd), log=log.name, exit_code=code)), file=f)
    return code, output


def must(log, *cmd, **kwargs):
    code, output = run(log, *cmd, **kwargs)
    if code:
        raise RuntimeError(f"{log.stem} 退出码 {code}，详见 {log}")
    return output


def environment(dst, stage):
    print("【环境】读取工具版本和负载，不更改全局环境")
    tools = {
        "python3": ("--version",), "elan": ("--version",), "lean": ("--version",),
        "lake": ("--version",), "nvcc": ("--version",),
        "nvidia-smi": ("--query-gpu=index,name,driver_version,memory.used,memory.free,utilization.gpu", "--format=csv"),
        "torch": ("-c", "import torch; print(torch.__version__)"),
    }
    versions = {}
    for tool, args in tools.items():
        cmd = "python3" if tool == "torch" else tool
        if stage in ("proof", "bug") and tool in ("torch", "nvcc", "nvidia-smi"):
            continue
        if stage in ("gpu", "bug") and tool in ("lean", "lake", "elan"):
            continue
        code, text = run(dst / f"{tool}.log", cmd, *args)
        if code or (tool == "lean" and "version 4.19.0," not in text and "version 4.19.0 " not in text):
            versions[tool] = "失败"
        else:
            versions[tool] = text.strip()
    if os.environ.get("ELAN_TOOLCHAIN") != "leanprover/lean4:v4.19.0":
        raise RuntimeError("根目录 lean-toolchain 与固定版本不符")
    failed = [t for t in versions if versions[t] == "失败"]
    if failed:
        raise RuntimeError("环境检查未通过 " + ", ".join(failed))
    return versions


def check_sources(names, dst):
    # 既检查上游文件，也允许 clone 后新增 scratch/ 提交。
    tracked = ["lean-toolchain", "lean/Lark/Model.lean", "lean/Lark/ProofSyntax.lean", "lark_kernels"]
    tracked.extend(f"examples/{name}/{file}" for name in names for file in FILES)
    subprocess.run(["git", "diff", "--quiet", BASE, "--", *tracked], check=True)
    manifest = {}
    for name in names:
        for file in FILES:
            path = Path("examples") / name / file
            manifest[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    dump(dst / "sources.json", manifest)
    return manifest


def proof(name, dst):
    src, cert = Path("examples") / name, dst / "cert"
    ref = src / "reference.py"
    args = (src / "kernel.cu", "--reference", ref, "--task", src / "task.json")
    info = json.loads(must(dst / "inspect.log", *CLI, "inspect", *args))
    print("【预检】读取源码成功，尚未得到证明。")
    # 仅供阅读，不作为 verify 输入。
    (dst / "reference.ast.txt").write_text(ast.dump(ast.parse(ref.read_text()), indent=2) + "\n")
    spec = read_spec(ref.read_text(), Task.read(src / "task.json"))
    dump(dst / "spec.json", [node.data() for node in spec])
    (dst / "spec.txt").write_text("\n".join(lean_spec(n) for n in spec) + "\n")
    if cert.exists() or cert.is_symlink():
        raise FileExistsError(cert)
    must(dst / "verify.log", *CLI, "verify", *args, "--output", cert)
    report = json.loads((cert / "report.json").read_text())
    if report["status"] != "verified" or any(
        (cert / file).read_bytes() != (src / file).read_bytes() for file in FILES
    ):
        raise RuntimeError("原始输入绑定检查失败")
    must(dst / "check.log", *CLI, "check", cert)
    audit = must(dst / "lean.log", "lean", "Main.lean", cwd=cert)
    if "sorry" in audit or "error:" in audit or "LarkCertificate.kernel_eq_spec'" not in audit:
        raise RuntimeError("独立 Lean 输出异常")
    return dict(inspect=info, verify=report["status"], check="通过", lean="通过",
                main_sha256=report["files"]["Main.lean"])


def numerical(name, dst):
    code, _ = run(dst / "gpu.log", "python3", "scratch/gpu.py", name, dst)
    if code == 75:
        raise Skip("没有满足空闲条件的 A100，编译产物已保留")
    if code:
        raise RuntimeError(f"GPU 测试退出码 {code}，见 {dst / 'gpu.log'}")
    report = json.loads((dst / "results.json").read_text())
    return {k: report[k] for k in ("device", "selection", "passed_count", "max_abs_error", "sass")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", nargs="?", default="all", choices=("all", "env", "proof", "gpu", "bug"))
    p.add_argument("example", nargs="?", default="all", choices=("all", *NAMES))
    args = p.parse_args()
    names = NAMES if args.example == "all" else (args.example,)
    parent = Path("scratch/runs")
    parent.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = Path(tempfile.mkdtemp(prefix=stamp + "-", dir=parent)).resolve().relative_to(Path.cwd())
    print(f"【本次目录】{root}")
    summary = dict(upstream=BASE, stage=args.stage, cases=list(names), results={})
    results = summary["results"]

    def record(label, directory, action):
        directory.mkdir(parents=True, exist_ok=True)
        print(f"\n===== {label} =====")
        try:
            data = action(directory)
            results[label] = dict(status="通过", data=data)
        except Exception as err:
            status = "未执行" if isinstance(err, Skip) else "失败"
            results[label] = dict(status=status, error=str(err))
            print(f"【{status}】{err}")
        dump(root / "summary.json", summary)

    record("环境", root / "env", lambda d: environment(d, args.stage))
    manifest = check_sources(names, root)
    if args.stage in ("all", "proof"):
        for name in names:
            record(f"Lean 证明 / {name}", root / name, lambda d: proof(name, d))
    if args.stage in ("all", "gpu"):
        for name in names:
            record(f"GPU 数值 / {name}", root / name / "gpu", lambda d: numerical(name, d))
    if args.stage in ("all", "bug"):
        for name in names:
            record(f"预期拒绝 / {name}", root / "bugs" / name, lambda d: negative.experiment(name, d, run))
    if check_sources(names, root) != manifest:
        raise RuntimeError("执行期间原始文件发生变化")
    print("\n===== 最终结果 =====")
    for key, data in results.items():
        print(f"【{data['status']}】{key}")
    print("【结果目录】", root)
    return 0 if all(x["status"] == "通过" for x in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
