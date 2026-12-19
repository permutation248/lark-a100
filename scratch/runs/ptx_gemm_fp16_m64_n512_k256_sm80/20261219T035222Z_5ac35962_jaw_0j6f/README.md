# Full-size FP16 PTX GEMM · A100 复现记录

**总体结论：通过**

- 唯一算子 FP16 A[64,256] × B[256,512]，FP32 累加并转 FP16 C[64,512]。
- 目标 sm_80，grid=(32768,1,1)，block=(1,1,1)，共 32768 个输出。
- 基线提交 `5ac35962890ba8231bd2b203ca8274bbc69c5238`，本轮输出 `scratch/runs/ptx_gemm_fp16_m64_n512_k256_sm80/20261219T035222Z_5ac35962_jaw_0j6f`。
- 工作区外的临时实验目录 `/tmp/lark-ptx-gemm.kqclolgh`。
- 固定实验方法见 [../../../../reproduction/ptx/MATRIX.md](../../../../reproduction/ptx/MATRIX.md)。

从项目根目录执行。

```bash
bash scratch/mini_ptx_gemm.sh
```

| 环节 | 结论 | 总耗时（秒） | 退出码 | 结果 |
|---|---|---:|---:|---|
| 源程序绑定与 Lean 证明 | 通过 | 97.527 | 0 | [export/results.json](export/results.json) |
| 独立源码重放 | 通过 | 75.169 | 0 | [replay/replay.json](replay/replay.json) |
| 四项 Lean 绑定负例 | 通过 | 111.357 | 0 | [controls/results.json](controls/results.json) |
| A100 原始 PTX 实测 | 通过 | 160.658 | 0 | [gpu/results.json](gpu/results.json) |
| 归档后再次独立重放 | 通过 | 73.599 | 0 | [logs/archive-replay.json](logs/archive-replay.json) |

所有命令、输出、耗时和退出码见 [logs/steps.jsonl](logs/steps.jsonl) 及其对应日志。

## 输入、翻译和证明

| 内容 | 本轮文件 | 原始代码 |
|---|---|---|
| kernel.ptx | [export/kernel.ptx](export/kernel.ptx) | [kernel.ptx](../../../../reproduction/ptx/full-size/gemm/kernel.ptx) |
| reference.py | [export/reference.py](export/reference.py) | [reference.py](../../../../reproduction/ptx/full-size/gemm/reference.py) |
| contract.json | [export/contract.json](export/contract.json) | [task.json](../../../../reproduction/ptx/full-size/gemm/task.json) |

| 输入 SHA-256 | 哈希 |
|---|---|
| kernel.ptx | `896f2337328f9bb0b62975117174405f0eab90560fe91c672beb31094e86c74c` |
| reference.py | `18cc07d00af098bcc9c2d94fb5b3805f4264c810d64ca9814c07e9e25f0db466` |
| contract.json | `2a2eb23fa4daf7b7a97bb7024e2e53648952698b0f6747e5609e89f3b4309f41` |

Lean 4.19.0 二进制固定哈希为 `92c3d35b5bfaa5e0fea413a775d504cf46cd95e1345df61c2274f76779e7e023`。

- PTX reader/IR 和原始规约 AST 分别见 [export/translation.json](export/translation.json) 和 [export/reference-ast.json](export/reference-ast.json)。
- 全部 SDK 和 Lean 实现保存在 `export/owned-sources/`，[export/source-bindings.json](export/source-bindings.json) 绑定各文件的实际字节。
- [export/Main.lean](export/Main.lean) 将 171 条 PTX 指令绑定到特定证明程序，将解析后的参考 AST 绑定到闭合的 GEMM 规约，并检查六个定理。实际 Lean 输出见 [export/Main.log](export/Main.log)。
- 归档主证明文件 SHA-256 为 `9d074157e0e7a818e8b90b0e2dea8062ec370dbd287371f9a3236f57cbb7f3f4`，所有复核使用相同主文件字节。

本轮专用证明的核心定理来自 PtxMatrix.lean。

| 定理 | 作用 |
|---|---|
| [`runTerms_execute`](export/owned-sources/lean/Lark/PtxMatrix.lean#L966) | 在一轮 16 项的循环体中归纳执行若干乘加项，证明实际指令转移及累加、指针、读取等 BodyInvariant。 |
| [`runChunks_execute`](export/owned-sources/lean/Lark/PtxMatrix.lean#L1199) | 对 16 轮真实回跳循环归纳执行并维持 LoopInvariant，包括程序计数器、A/B 指针、循环计数器和累加器。 |
| [`launch_raceFree`](export/owned-sources/lean/Lark/PtxMatrix.lean#L1752) | 由每个线程的访问安全性质推出覆盖全部 32768 个活跃线程的实际访存轨迹无竞争。 |
| [`kernel_correct`](export/owned-sources/lean/Lark/PtxMatrix.lean#L1805) | 对任意抽象标量输入和外部内存，把整个 launch 执行、无竞争、全部输出等于有序 256 项规约和输出区外内存不变合成 Correct。 |

## 源程序绑定负例

下列负例使用上游控制脚本，各自只改变一个 PTX 源片段，规约与形状保持不变。

| 负例 | 修改 | Lean 检查日志 |
|---|---|---|
| wrong-product | 乘法改为加法 | [controls/wrong-product/Main.log](controls/wrong-product/Main.log) |
| wrong-loop-counter-stride | 外层循环计数器步长 16 改为 8 | [controls/wrong-loop-counter-stride/Main.log](controls/wrong-loop-counter-stride/Main.log) |
| wrong-B-pointer-stride | B 指针步长 16384 改为 1024 | [controls/wrong-B-pointer-stride/Main.log](controls/wrong-B-pointer-stride/Main.log) |
| conflicting-output-address | 将 C 的写入地址改为错误地址 | [controls/conflicting-output-address/Main.log](controls/conflicting-output-address/Main.log) |

有效负例要求实际 reader 成功，Lean 在 source_program 处报告 decide 证明该等式为假，且无超时或资源上限报错。该结果针对固定专用证明的源程序绑定。全部变异版仅由 Lean 检查。

## A100 数值实验

本次实际设备为 NVIDIA A100-PCIE-40GB，设备号 1，驱动 580.126.20，采样时间 2026-12-19T04:01:01.346165+00:00。
实际启动 8 次，GPU 装载 PTX SHA-256 为 `896f2337328f9bb0b62975117174405f0eab90560fe91c672beb31094e86c74c`。
固定容差为 PyTorch CPU `{'atol': 0.001, 'rtol': 0.001}`，K 顺序 FP32 后转 FP16 `{'atol': 0.0, 'rtol': 0.0}`。

| 输入 | 种子 | PyTorch CPU 最大绝对误差 | 超差数 | K 顺序参考最大绝对误差 | 超差数 |
|---|---|---:|---:|---:|---:|
| zeros | None | 0.0 | 0 | 0.0 | 0 |
| sparse-row-column-markers | None | 0.0 | 0 | 0.0 | 0 |
| alternating-signs | None | 0.0 | 0 | 0.0 | 0 |
| sparse-boundary-indices | None | 0.0 | 0 | 0.0 | 0 |
| random-seed-0 | 0 | 0.0 | 0 | 0.0 | 0 |
| random-seed-7 | 7 | 0.0 | 0 | 0.0 | 0 |
| random-seed-42 | 42 | 0.0 | 0 | 0.0 | 0 |
| random-seed-2026 | 2026 | 0.0 | 0 | 0.0 | 0 |

[gpu/results.json](gpu/results.json) 记录样本对应文件、固定种子、全部检查统计及首个差异。实际输入、GPU 输出、两种参考输出位于 gpu/。GPU 加载的是证书内的原始 PTX；CPU 通过原始 reference.py 与按 K 顺序进行的独立累加构造参考值。

## 归档及边界

三份上游目录 export/、replay/、controls/ 保留了全部受清单约束的源码、.olean 和日志，各自的 manifest.json 可独立检查。复制后再次从 export/ 运行独立 replay，完整记录在 `logs/archive-replay-evidence/`，摘要为 [logs/archive-replay.json](logs/archive-replay.json)。

汇总文件为 [summary.json](summary.json)。完整归档可从本目录执行 `sha256sum -c SHA256SUMS` 校验。

本轮形式化结论针对声明的抽象标量解释下的专用单线程 Block GEMM。
逻辑指针来源、对齐且不重叠和不回绕的分配、Python 解析和参考形式化、标量操作对应关系仍属于可信假设。
Tensor Core、共享内存协作、LLM 自动分段和全部 IEEE 浮点行为超出本案例的证明范围。单独的 CUDA Driver API 实测给出了有限样本的硬件数值对照。四个绑定负例只展示固定源程序绑定定理对变异 PTX 的拒绝。
