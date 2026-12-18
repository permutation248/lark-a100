"""仅在本批次的副本中改错。接受负例的条件是两个原生命令均明确报告预期错误。"""
from dataclasses import asdict
import difflib
import json
from pathlib import Path
import shutil

from lark_kernels.frontend import translate
from lark_kernels.ir import Refusal, Task
from lark_kernels.machine import Machine
from lark_kernels.spec import read_spec


MISMATCH = "equivalence: symbolic output differs from reference; no certificate issued"
CASES = {
    "vector_add": (
        "x[i] + y[i]", "x[i] - y[i]", MISMATCH,
        "规格要求 x[i] + y[i]。例如 x[0]=3、y[0]=1 时应得 4，减法得到 2。",
    ),
    "reverse": (
        "    __syncthreads();\n", "",
        "uninitialized: thread 0: load from ('shared', 0, 0, 3)",
        "线程 0 读 staged[3] 时线程 3 还没写入。缺少屏障就无法保证 out[0]=x[3]。"
        "Python 符号执行先报未初始化读，尚未运行 race()。",
    ),
    "matmul": (
        "b[k * 2 + col]", "b[col * 2 + k]", MISMATCH,
        "索引仍在界内，但计算变成 A @ Bᵀ。若 A 为单位矩阵、B=[[1,2],[3,4]]，"
        "则 out[0,1] 应为 2，错误版本得到 3。",
    ),
}


def witness(task, source, reference, expected):
    """用同一个 Python 解释器补录轨迹或首个不同的输出，不产生证明。"""
    spec = read_spec(reference.read_text(), task)
    machine = Machine(task, translate(source, task))
    try:
        machine.run()
    except Refusal as exc:
        if exc.code != "uninitialized" or str(exc) != expected:
            raise
        return {"read_error": exc.detail, "earlier_accesses": [asdict(a) for a in machine.trace]}
    for i, (got, want) in enumerate(zip(machine.outputs(), spec, strict=True)):
        if got != want and expected == MISMATCH:
            return {"flat_index": i, "actual": got.data(), "spec": want.data()}
    raise RuntimeError("无法重现预期的符号差异")


def experiment(name: str, dest: Path, run):
    old, new, expected, why = CASES[name]
    src = Path("examples") / name
    if any(dest.iterdir()):
        raise FileExistsError(f"负例目录必须为空，拒绝复用 {dest}")
    original = (src / "kernel.cu").read_text()
    if original.count(old) != 1:
        raise ValueError(f"{name} 的变更位置不唯一或已改变")
    modified = original.replace(old, new, 1)
    kernel = dest / "kernel.cu"
    kernel.write_text(modified)
    patch = difflib.unified_diff(original.splitlines(True), modified.splitlines(True),
                                 f"a/{src}/kernel.cu", f"b/{src}/kernel.cu")
    (dest / "change.patch").write_text("".join(patch))
    for file in ("reference.py", "task.json"):
        shutil.copyfile(src / file, dest / file)

    ref, task, cert = dest / "reference.py", dest / "task.json", dest / "cert"
    args = (kernel, "--reference", ref, "--task", task)
    cli = ("python3", "-m", "lark_kernels")
    inspect = run(dest / "inspect.log", *cli, "inspect", *args)
    if cert.exists() or cert.is_symlink():
        raise FileExistsError(cert)
    verify = run(dest / "verify.log", *cli, "verify", *args, "--output", cert)
    for step, (code, output) in (("inspect", inspect), ("verify", verify)):
        if code != 2 or output.strip() != "REFUSED: " + expected:
            raise RuntimeError(f"{name} 的 {step} 未按预期拒绝，见 {dest / (step + '.log')}")
    if cert.exists() or cert.is_symlink():
        raise RuntimeError("预检拒绝后不应出现候选证书")
    for file in ("reference.py", "task.json"):
        if (src / file).read_bytes() != (dest / file).read_bytes():
            raise RuntimeError(f"{file} 与原始文件不同")

    result = dict(stage="Python preflight", reason=expected.partition(":")[0],
                  inspect_exit=inspect[0], verify_exit=verify[0],
                  check="未执行", lean="未执行", certificate=False)
    details = dict(result, diagnostic=verify[1].strip(), explanation=why,
                   witness=witness(Task.read(task), modified, ref, expected))
    (dest / "diagnosis.json").write_text(json.dumps(details, ensure_ascii=False, indent=2) + "\n")
    print(f"【负例通过】{name} 在 inspect 和 verify 的 Python 预检中均被拒绝。{why}")
    print("没有生成证书，check 与 lean Main.lean 均未执行。")
    return result
