"""Run the source-bound FP16 PTX GEMM on one idle A100 using the CUDA Driver API."""
import argparse
import contextlib
import ctypes as ct
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import time
from datetime import datetime, timezone

import torch

import devices


M, N, K = 64, 512, 256
ENTRY = "induction_gemm_cuda_1_64_256_512"
GRID, BLOCK = (32768, 1, 1), (1, 1, 1)
EXPECTED_PTX_SHA = "896f2337328f9bb0b62975117174405f0eab90560fe91c672beb31094e86c74c"
TOLERANCES = {
    # FP16's relative spacing is at most 2^-10 for normal values. BLAS may
    # reorder FP32 accumulation, so allow about one FP16 ULP plus a small
    # absolute floor for cancellation near zero.
    "pytorch": {"atol": 1e-3, "rtol": 1e-3},
    # The PTX explicitly uses mul.rn.f32 followed by add.rn.f32 in K order.
    # Compare the corresponding ordered CPU reference exactly in value.
    "ordered": {"atol": 0.0, "rtol": 0.0},
}
CASE_DIR = Path("reproduction/ptx/full-size/gemm")


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, report):
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_inputs(case_dir, export):
    original = read(case_dir / "source-bindings.json")
    report = read(export / "results.json")
    bindings = {}
    require(report["source_bound_proof_accepted"] is True, "Export has no accepted proof")
    for source_name, cert_name in (("kernel.ptx", "kernel.ptx"),
                                   ("reference.py", "reference.py"),
                                   ("task.json", "contract.json")):
        source_hash = sha(case_dir / source_name)
        cert_hash = sha(export / cert_name)
        require(source_hash == cert_hash == original[source_name] == report["input_bindings"][cert_name],
                f"Source/certificate hash mismatch on {cert_name}")
        bindings[cert_name] = source_hash
    require(bindings["kernel.ptx"] == EXPECTED_PTX_SHA, "Unexpected pinned PTX SHA-256")
    ptx = (export / "kernel.ptx").read_text()
    require(".target sm_80" in ptx and f".entry {ENTRY}(" in ptx, "PTX target/entry mismatch")
    task = read(export / "contract.json")
    expected_buffers = [
        {"name": "a", "role": "input", "shape": [M, K], "dtype": "float16"},
        {"name": "b", "role": "input", "shape": [K, N], "dtype": "float16"},
        {"name": "out", "role": "output", "shape": [M, N], "dtype": "float16"},
    ]
    require(task["entry"] == ENTRY and task["language"] == "cuda"
            and task["buffers"] == expected_buffers
            and task["launch"] == {"grid": GRID[0], "block": BLOCK[0], "warp": 32},
            "Unexpected fixed task geometry or buffer layout")
    return bindings, task


def choose_device():
    print("【GPU】等待现有设备选择器确认一块空闲 A100", flush=True)
    original_mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    deadline = time.monotonic() + max(0, int(os.environ.get("LARK_WAIT_SECONDS", "180")))
    while True:
        # Reuse the small-example selector's three samples. Replace only its
        # success message, which describes the tiny CUDA examples.
        with contextlib.redirect_stdout(io.StringIO()):
            selection = devices.try_select()
        if selection:
            selected_uuid = os.environ["CUDA_VISIBLE_DEVICES"]
            rows = devices.query(
                "--query-gpu=index,uuid,name,driver_version,memory.used,memory.free,utilization.gpu")
            row, = (r for r in rows if r[1] == selected_uuid)
            active = {r[0] for r in devices.query("--query-compute-apps=gpu_uuid")}
            require(int(row[0]) == selection["index"], "Selected UUID and GPU number differ")
            # Recheck both current load and active compute processes just
            # before opening a CUDA context. Another job may have arrived.
            if int(row[4]) < 128 and int(row[6]) == 0 and selected_uuid not in active:
                device = dict(selection)
                device.update(uuid=selected_uuid, name=row[2], driver_version=row[3],
                              selected_at_utc=utc(), cuda_visible_devices=selected_uuid,
                              selected_memory_used_mib=int(row[4]), selected_memory_free_mib=int(row[5]),
                              selected_utilization_pct=int(row[6]), visible_cuda_ordinal=0,
                              selected_has_active_compute=False)
                print(f"【启动前复查】GPU {device['index']} {device['name']} 持续空闲"
                      f"（显存 {row[4]} MiB，利用率 {row[6]}%，无计算进程），准备运行 8 组 GEMM。",
                      flush=True)
                return device
            print(f"【等待】GPU {selection['index']} 复查时已被占用，重新选择。", flush=True)
            if original_mask is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = original_mask
        left = deadline - time.monotonic()
        if left <= 0:
            print("【未执行】未找到符合空闲条件的 A100，未启动 CUDA。", flush=True)
            raise SystemExit(75)
        print(f"【等待】无合适的 A100，约剩 {left:.0f} 秒。", flush=True)
        time.sleep(min(8, left))


class Driver:
    """Minimal Linux x86_64 CUDA Driver ABI with checked return codes."""
    def __init__(self):
        self.lib = ct.CDLL("libcuda.so.1")
        put = self.bind
        int_, uint, size = ct.c_int, ct.c_uint, ct.c_size_t
        ptr, devptr, charp = ct.c_void_p, ct.c_uint64, ct.c_char_p
        put("cuGetErrorName", int_, ct.POINTER(charp))
        put("cuGetErrorString", int_, ct.POINTER(charp))
        put("cuInit", uint)
        put("cuDriverGetVersion", ct.POINTER(int_))
        put("cuDeviceGetCount", ct.POINTER(int_))
        put("cuDeviceGet", ct.POINTER(int_), int_)
        put("cuDeviceGetName", ct.POINTER(ct.c_char), int_, int_)
        put("cuDeviceGetAttribute", ct.POINTER(int_), int_, int_)
        put("cuCtxCreate_v2", ct.POINTER(ptr), uint, int_)
        put("cuCtxDestroy_v2", ptr)
        put("cuModuleLoad", ct.POINTER(ptr), charp)
        put("cuModuleUnload", ptr)
        put("cuModuleGetFunction", ct.POINTER(ptr), ptr, charp)
        put("cuMemAlloc_v2", ct.POINTER(devptr), size)
        put("cuMemFree_v2", devptr)
        put("cuMemcpyHtoD_v2", devptr, ptr, size)
        put("cuMemcpyDtoH_v2", ptr, devptr, size)
        put("cuLaunchKernel", ptr, uint, uint, uint, uint, uint, uint, uint, ptr,
            ct.POINTER(ptr), ct.POINTER(ptr))
        put("cuCtxSynchronize")

    def bind(self, name, *argtypes):
        function = getattr(self.lib, name)
        function.argtypes = list(argtypes)
        function.restype = ct.c_int

    def call(self, name, *args):
        result = getattr(self.lib, name)(*args)
        if result:
            error_name = ct.c_char_p()
            error_text = ct.c_char_p()
            self.lib.cuGetErrorName(result, ct.byref(error_name))
            self.lib.cuGetErrorString(result, ct.byref(error_text))
            raise RuntimeError(f"{name}: CUresult {result} "
                               f"{error_name.value!r} {error_text.value!r}")

    def integer(self, name, *args):
        value = ct.c_int()
        self.call(name, ct.byref(value), *args)
        return value.value

    def open(self, stack, device, ptx_path):
        self.call("cuInit", 0)
        device["driver_api_version"] = self.integer("cuDriverGetVersion")
        require(self.integer("cuDeviceGetCount") == 1, "CUDA mask must expose exactly one device")
        ordinal = self.integer("cuDeviceGet", 0)
        name = ct.create_string_buffer(128)
        self.call("cuDeviceGetName", name, ct.sizeof(name), ordinal)
        # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR/MINOR.
        major = self.integer("cuDeviceGetAttribute", 75, ordinal)
        minor = self.integer("cuDeviceGetAttribute", 76, ordinal)
        device["name"] = name.value.decode()
        device["sm"] = major * 10 + minor
        require("A100" in device["name"] and device["sm"] == 80,
                f"Unexpected CUDA device: {device}")
        context = ct.c_void_p()
        self.call("cuCtxCreate_v2", ct.byref(context), 0, ordinal)
        stack.callback(self.call, "cuCtxDestroy_v2", context)
        module = ct.c_void_p()
        self.call("cuModuleLoad", ct.byref(module), os.fsencode(ptx_path))
        stack.callback(self.call, "cuModuleUnload", module)
        function = ct.c_void_p()
        self.call("cuModuleGetFunction", ct.byref(function), module, ENTRY.encode())
        return function

    @staticmethod
    def nbytes(tensor):
        return tensor.numel() * tensor.element_size()

    def alloc(self, stack, nbytes):
        device_ptr = ct.c_uint64()
        self.call("cuMemAlloc_v2", ct.byref(device_ptr), nbytes)
        stack.callback(self.call, "cuMemFree_v2", device_ptr)
        return device_ptr

    def execute(self, function, a, b):
        c = torch.full((M, N), float("nan"), dtype=torch.float16, device="cpu")
        with contextlib.ExitStack() as stack:
            ptrs = [self.alloc(stack, self.nbytes(t)) for t in (a, b, c)]
            for ptr, host in zip(ptrs, (a, b, c), strict=True):
                self.call("cuMemcpyHtoD_v2", ptr, ct.c_void_p(host.data_ptr()), self.nbytes(host))
            params = (ct.c_void_p * 3)(*(ct.cast(ct.byref(p), ct.c_void_p) for p in ptrs))
            started = time.monotonic()
            self.call("cuLaunchKernel", function, *GRID, *BLOCK, 0, None, params, None)
            self.call("cuCtxSynchronize")
            seconds = time.monotonic() - started
            self.call("cuMemcpyDtoH_v2", ct.c_void_p(c.data_ptr()), ptrs[2], self.nbytes(c))
        return c, seconds


def samples():
    def zeros():
        return torch.zeros((M, K), dtype=torch.float16, device="cpu"), torch.zeros((K, N), dtype=torch.float16, device="cpu")

    yield "zeros", None, "A 和 B 全零", *zeros()

    a, b = zeros()
    for row in range(M):
        index = 4 * row + 1
        a[row, index] = 1
        # 每个输出行在不同列出现可辨识的正负标记。
        b[index, 8 * row + 1] = (row + 1) / 8
        b[index, 8 * row + 5] = -(row + 1) / 8
        b[index, N - 1 - row] = 0.25 + row / 256
    yield "sparse-row-column-markers", None, "稀疏 one-hot A 与带行列标记的 B", a, b

    row = torch.arange(M, device="cpu").view(-1, 1)
    kk = torch.arange(K, device="cpu").view(1, -1)
    a = (((row + kk) % 2 * 2 - 1) * (1 + (3 * row + kk) % 7) / 8).half()
    kk = torch.arange(K, device="cpu").view(-1, 1)
    col = torch.arange(N, device="cpu").view(1, -1)
    b = ((((kk // 2 + col) % 2 * 2 - 1) * (1 + (kk + 3 * col) % 13)) / 16).half()
    yield "alternating-signs", None, "交错正负号和精确二进制分数，包含抵消", a, b

    a, b = zeros()
    for row, index, sign in ((0, 0, 1), (1, K - 1, -1), (M - 2, 0, -2), (M - 1, K - 1, 2)):
        a[row, index] = sign
    for index, first, last in ((0, 2, -3), (K - 1, -4, 5)):
        b[index, 0] = first
        b[index, N - 1] = last
    yield "sparse-boundary-indices", None, "K、C 行列的首末边界索引", a, b

    for seed in (0, 7, 42, 2026):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        a = torch.randn((M, K), generator=generator, dtype=torch.float32, device="cpu").half()
        b = torch.randn((K, N), generator=generator, dtype=torch.float32, device="cpu").half()
        yield f"random-seed-{seed}", seed, "固定种子正态分布 FP32 采样后转 FP16", a, b


def ordered_reference(a, b):
    # Separate eager PyTorch CPU operations enforce one FP32 multiplication
    # and one FP32 addition per k. No matmul, reduction tree or FMA.
    a, b = a.float(), b.float()
    accumulator = torch.zeros((M, N), dtype=torch.float32, device="cpu")
    for k in range(K):
        product = a[:, k:k + 1] * b[k:k + 1, :]
        accumulator = accumulator + product
    return accumulator.half(), accumulator


def save_tensor(output, folder, name, tensor):
    tensor = tensor.contiguous()
    dtype = str(tensor.dtype).removeprefix("torch.")
    extension = {"float16": "f16", "float32": "f32"}[dtype]
    path = folder / (name + "." + extension)
    path.write_bytes(tensor.numpy().tobytes(order="C"))
    return {"path": path.relative_to(output).as_posix(), "sha256": sha(path),
            "shape": list(tensor.shape), "dtype": dtype, "nbytes": path.stat().st_size}


def json_value(tensor):
    val = tensor.item()
    if val != val:
        return "NaN"
    if val == float("inf"):
        return "+Inf"
    if val == float("-inf"):
        return "-Inf"
    return val


def compare(actual, expected, tolerances):
    require(actual.shape == expected.shape == (M, N), "Unexpected output shape")
    require(actual.dtype == expected.dtype == torch.float16, "Unexpected output dtype")
    x, y = actual.float(), expected.float()
    finite = torch.isfinite(x) & torch.isfinite(y)
    difference = (x - y).abs()
    limit = y.abs() * tolerances["rtol"] + tolerances["atol"]
    exceeded = ~finite | (difference > limit)
    mismatch = x != y
    xbits, ybits = actual.view(torch.int16), expected.view(torch.int16)
    bit_mismatch = xbits != ybits

    def first(mask):
        indices = mask.reshape(-1).nonzero()
        if not indices.numel():
            return None
        flat = int(indices[0, 0])
        index = divmod(flat, N)
        return {"flat_index": flat, "row": index[0], "column": index[1],
                "gpu": json_value(x[index]), "reference": json_value(y[index]),
                "absolute_error": json_value(difference[index]),
                "tolerance": json_value(limit[index]),
                "gpu_f16_bits": f"0x{int(xbits[index]) & 0xffff:04x}",
                "reference_f16_bits": f"0x{int(ybits[index]) & 0xffff:04x}"}

    count = int(exceeded.sum())
    nonfinite = int((~finite).sum())
    return {"checked_outputs": actual.numel(), "max_abs_error": None if nonfinite else float(difference.max()),
            "exceeded_count": count, "nonfinite_count": nonfinite,
            "numerical_difference_count": int(mismatch.sum()), "bit_mismatch_count": int(bit_mismatch.sum()),
            "first_difference": first(mismatch), "first_exceedance": first(exceeded),
            "first_bit_difference": first(bit_mismatch), "passed": count == 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--case-dir", type=Path, default=CASE_DIR)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / "results.json"
    report = {
        "status": "running", "passed": False, "started_at_utc": utc(),
        "driver_api": {"module_loader": "cuModuleLoad", "launch": "cuLaunchKernel",
                       "synchronize": "cuCtxSynchronize", "library": "libcuda.so.1",
                       "cuda_jit_disk_cache_disabled": True},
        "launch": {"entry": ENTRY, "grid": list(GRID), "block": list(BLOCK), "shared_mem_bytes": 0},
        "tolerances": TOLERANCES, "pytorch_version": torch.__version__, "reference_device": "cpu",
        "binary_layout": "raw little-endian IEEE FP16/FP32, row-major contiguous, shapes recorded per file",
        "case_count": 8, "actual_gpu_launches": 0, "cases": [],
        "max_abs_error": {"pytorch": None, "ordered": None}, "passed_count": 0,
        "numerical_scope": "Eight finite input pairs, all outputs checked; no IEEE proof or universal hardware claim.",
    }
    started = time.monotonic()
    write(report_path, report)
    try:
        require(sys.byteorder == "little", "This raw binary format requires a little-endian host")
        bindings, report["task"] = verify_inputs(args.case_dir, args.export)
        ptx = (args.export / "kernel.ptx").resolve()
        report.update(input_bindings=bindings, ptx_sha256=sha(ptx),
                      source_ptx_sha256=sha(args.case_dir / "kernel.ptx"),
                      loaded_ptx_path=str(ptx), archived_ptx_path="../export/kernel.ptx")
        write(report_path, report)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.set_float32_matmul_precision("highest")
        torch.set_flush_denormal(False)
        reference = runpy.run_path(str(args.case_dir / "reference.py"))["reference"]
        report["reference_threads"] = torch.get_num_threads()
        report["reference_matmul_precision"] = torch.get_float32_matmul_precision()
        report["device"] = choose_device()
        # Ensure this load is a Driver JIT from the certificate PTX itself.
        os.environ["CUDA_CACHE_DISABLE"] = "1"
        write(report_path, report)
        print(f"【GPU】cuModuleLoad {ptx}  sha256={report['ptx_sha256']}", flush=True)
        with contextlib.ExitStack() as stack:
            driver = Driver()
            function = driver.open(stack, report["device"], ptx)
            require(sha(ptx) == report["ptx_sha256"], "Loaded PTX hash changed")
            write(report_path, report)
            for i, (name, seed, description, a, b) in enumerate(samples()):
                folder = output / "cases" / f"{i:02d}-{name}"
                folder.mkdir(parents=True)
                a, b = a.contiguous(), b.contiguous()
                row = {"name": name, "seed": seed, "description": description,
                       "started_at_utc": utc(), "files": {}}
                for label, tensor in (("a", a), ("b", b)):
                    row["files"][label] = save_tensor(output, folder, label, tensor)
                expected = reference(a, b)
                ordered, fp32 = ordered_reference(a, b)
                for label, tensor in (("pytorch", expected), ("ordered", ordered), ("ordered_fp32", fp32)):
                    row["files"][label] = save_tensor(output, folder, label, tensor)
                actual, seconds = driver.execute(function, a, b)
                report["actual_gpu_launches"] += 1
                row["files"]["gpu"] = save_tensor(output, folder, "gpu", actual)
                row["launch_seconds"] = seconds
                row["finished_at_utc"] = utc()
                row["comparisons"] = {label: compare(actual, ref, TOLERANCES[label])
                                      for label, ref in (("pytorch", expected), ("ordered", ordered))}
                row["passed"] = all(c["passed"] for c in row["comparisons"].values())
                report["cases"].append(row)
                print(f"【GPU {'通过' if row['passed'] else '失败'}】{name}, "
                      + " / ".join(f"{key}: max_abs={c['max_abs_error']}, exceeded={c['exceeded_count']}"
                                   for key, c in row["comparisons"].items()), flush=True)
                write(report_path, report)
        require(sha(ptx) == report["ptx_sha256"], "PTX hash changed during GPU test")
        report["passed_count"] = sum(row["passed"] for row in report["cases"])
        for label in TOLERANCES:
            errors = [row["comparisons"][label]["max_abs_error"] for row in report["cases"]]
            report["max_abs_error"][label] = None if None in errors else max(errors)
        report["passed"] = report["passed_count"] == report["case_count"] == report["actual_gpu_launches"]
        report["status"] = "passed" if report["passed"] else "failed"
        print("【GPU 数值结果】", report["passed_count"], "/", report["case_count"],
              "最大绝对误差", report["max_abs_error"], flush=True)
        return 0 if report["passed"] else 1
    except SystemExit as exc:
        report.update(status="not_executed", error=f"Device selection exited with {exc.code}")
        return int(exc.code)
    except Exception as exc:
        report.update(status="error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["finished_at_utc"] = utc()
        report["wall_seconds"] = time.monotonic() - started
        write(report_path, report)


if __name__ == "__main__":
    sys.exit(main())
