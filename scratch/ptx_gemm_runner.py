"""Run the pinned full-size PTX GEMM checker and native NVIDIA test once."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

BASE = "5ac35962890ba8231bd2b203ca8274bbc69c5238"
CASE = Path("reproduction/ptx/full-size/gemm")
RUN_ROOT = Path("scratch/runs/ptx_gemm_fp16_m64_n512_k256_sm80")
CHECKER = ["python3", "-m", "lark_kernels.ptx_matrix_certificate"]
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from lark_kernels import ptx_matrix_certificate as checker


def utc():
    return datetime.now(timezone.utc).isoformat()


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def preflight(run, baseline, work, lean):
    protected = ["lark_kernels", "lean", "lean-toolchain", str(CASE),
                 "reproduction/ptx/check_matrix_controls.py", "reproduction/ptx/MATRIX.md"]
    subprocess.run(["git", "merge-base", "--is-ancestor", BASE, baseline], check=True)
    subprocess.run(["git", "diff", "--quiet", BASE, "--", *protected], check=True)
    untracked = output("git", "ls-files", "--others", "--exclude-standard", "--", *protected)
    if untracked:
        raise RuntimeError("Untracked files in protected source paths")
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("Expected Linux x86_64")
    if os.environ.get("ELAN_TOOLCHAIN") != "leanprover/lean4:v4.19.0":
        raise RuntimeError("Unexpected Lean toolchain")
    actual_lean, version = checker.toolchain(Path(lean))
    bindings = json.loads((CASE / "source-bindings.json").read_text())
    if not all(sha(CASE / f) == h for f, h in bindings.items()):
        raise RuntimeError("Pinned input source bindings differ")
    origin = output("git", "remote", "get-url", "origin")
    if origin not in ("git@github.com:permutation248/lark-a100.git",
                      "https://github.com/permutation248/lark-a100.git"):
        raise RuntimeError("Unexpected origin")
    status = output("git", "status", "--porcelain").splitlines()
    write_json(run / "logs/environment.json", {
        "started_at_utc": utc(), "baseline_sha": baseline,
        "branch": output("git", "branch", "--show-current"), "origin": origin,
        "working_tree_changes": len(status), "run_directory": str(run.resolve()),
        "work_directory": str(work), "python": sys.version.split()[0],
        "lean": version, "lean_binary_sha256": sha(actual_lean),
        "input_sha256": bindings, "platform": platform.system() + " " + platform.machine(),
        "toolchain": os.environ["ELAN_TOOLCHAIN"],
    })
    print(f"【基线】{baseline} / {origin}", flush=True)
    print(f"【Lean】{version}; SHA-256 {sha(actual_lean)}", flush=True)


def run_step(run, name, args):
    args = [str(x) for x in args]
    log = run / "logs" / (name + ".log")
    started_at, start = utc(), time.monotonic()
    print(f"\n===== {name} =====\n$ {shlex.join(args)}", flush=True)
    rc = 127
    with log.open("x") as f:
        try:
            with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors="replace") as child:
                for line in child.stdout:
                    print(line, end="", flush=True)
                    f.write(line)
                    f.flush()
                rc = child.wait()
        except OSError as error:
            print(str(error), flush=True)
            f.write(str(error) + "\n")
        finally:
            record = dict(name=name, command=shlex.join(args), started_at_utc=started_at,
                          elapsed_seconds=time.monotonic() - start,
                          exit_code=rc, log=f"logs/{log.name}")
            with (run / "logs/steps.jsonl").open("a") as steps:
                steps.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"【{name}】退出码 {rc}，耗时 {record['elapsed_seconds']:.2f}s", flush=True)
    return rc


def copy_protected(source, target, success):
    if not source.is_dir():
        return
    if success:
        checker.check_inventory(source)
    shutil.copytree(source, target, symlinks=True)
    if success:
        checker.check_inventory(target)
    source_files = {str(p.relative_to(source)): sha(p) for p in source.rglob("*") if p.is_file()}
    target_files = {str(p.relative_to(target)): sha(p) for p in target.rglob("*") if p.is_file()}
    if source_files != target_files:
        raise RuntimeError(f"Archive copy differs: {source}")


def proof_step(run, work, name, args, destination=None):
    rc = run_step(run, name, args)
    copy_protected(work / name, destination or run / name, rc == 0)
    if rc:
        raise RuntimeError(f"{name} failed with exit {rc}; work retained at {work}")


def main():
    baseline = output("git", "rev-parse", "HEAD")
    lean = shutil.which("lean")
    if not lean:
        raise RuntimeError("Lean is missing")
    parent = RUN_ROOT
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = Path(tempfile.mkdtemp(prefix=f"{stamp}_{baseline[:8]}_", dir=parent)).resolve()
    (run / "logs").mkdir()
    work = Path(tempfile.mkdtemp(prefix="lark-ptx-gemm.", dir="/tmp"))
    print(f"【本轮归档】{run}\n【工作目录】{work}", flush=True)
    rc = 1
    try:
        preflight(run, baseline, work, lean)
        proof_step(run, work, "export", [*CHECKER, "verify", "--source", CASE / "kernel.ptx",
                   "--reference", CASE / "reference.py", "--contract", CASE / "task.json",
                   "--output", work / "export", "--lean", lean])
        proof_step(run, work, "replay", [*CHECKER, "replay", "--recording", work / "export",
                   "--output", work / "replay", "--lean", lean])
        proof_step(run, work, "controls", ["python3", "reproduction/ptx/check_matrix_controls.py",
                   "--recording", work / "export", "--output", work / "controls", "--lean", lean])
        checker.check_inventory(run / "controls/positive-source-only-replay")
        # Revalidate the archived export using a fresh Git-external proof output.
        recheck = run_step(run, "archive_replay", [*CHECKER, "replay", "--recording", run / "export",
                           "--output", work / "archive-replay", "--lean", lean])
        copy_protected(work / "archive-replay", run / "logs/archive-replay-evidence", recheck == 0)
        if (work / "archive-replay/replay.json").is_file():
            shutil.copy2(work / "archive-replay/replay.json", run / "logs/archive-replay.json")
        if recheck:
            raise RuntimeError(f"Archive replay failed with exit {recheck}")
        # The GPU helper checks load availability before creating a CUDA context.
        os.environ.setdefault("LARK_WAIT_SECONDS", "900")
        rc = run_step(run, "gpu", ["python3", "scratch/ptx_gemm_gpu.py",
                      "--export", run / "export", "--output", run / "gpu", "--case-dir", CASE])
    except Exception as error:
        (run / "logs/failure.txt").write_text(f"{type(error).__name__}: {error}\n")
        print(f"【失败】{error}; 工作目录保留 {work}", flush=True)
    finally:
        # Reporting occurs after all evidence/logs have been finalized. It verifies the run.
        report = subprocess.run(["python3", "scratch/ptx_gemm_report.py", "--run", str(run),
                                 "--baseline", baseline, "--work", str(work)])
        if report.returncode:
            rc = 1
    print(f"【结果目录】{run}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
