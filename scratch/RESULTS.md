# A100 实测与 Lean 证明记录

**三个原始内核都通过了 Lean 检查。A100 上的 24 组数值对照全部通过。三个错误副本都在 Python 预检时被拒绝。** 下表各列的证据来自不同的检查。数值列列出已实际执行的样本数和最大绝对误差。

| 原始内核 | 输入形状，grid × block | 指令 / 访存 | inspect → verify → check → 独立 Lean | A100 / PyTorch CPU | 错误副本 |
|---|---|---:|---|---|---|
| [VectorAdd](../examples/vector_add/kernel.cu) | 两个长度 4 的向量，2 × 2 | 3 / 12 | [四步通过](runs/20261218T044343Z-4oehgl2z/vector_add/steps.jsonl) | [8/8，0](runs/20261218T044539Z-xqsqd8we/vector_add/gpu/results.json) | [减法被拒绝](runs/20261218T044343Z-4oehgl2z/bugs/vector_add/diagnosis.json) |
| [Reverse](../examples/reverse/kernel.cu) | 长度 4 的向量，1 × 4 | 5 / 16 | [四步通过](runs/20261218T044343Z-4oehgl2z/reverse/steps.jsonl) | [8/8，0](runs/20261218T044539Z-xqsqd8we/reverse/gpu/results.json) | [去同步被拒绝](runs/20261218T044343Z-4oehgl2z/bugs/reverse/diagnosis.json) |
| [Matmul](../examples/matmul/kernel.cu) | 两个 2 × 2 矩阵，1 × 4 | 11 / 20 | [四步通过](runs/20261218T044343Z-4oehgl2z/matmul/steps.jsonl) | [8/8，0](runs/20261218T044539Z-xqsqd8we/matmul/gpu/results.json) | [索引错误被拒绝](runs/20261218T044343Z-4oehgl2z/bugs/matmul/diagnosis.json) |

## 复现范围和环境

2026-12-18 在远端 Linux x86_64 运行。基线为 [harsh-nod/lark 提交 0911ad6ec09aea6bc9dd37ae4526165a531e62c1](https://github.com/harsh-nod/lark/commit/0911ad6ec09aea6bc9dd37ae4526165a531e62c1)，使用普通 `scalar-v1` 路径及默认的单次证明策略。覆盖这三个示例，未复现论文的整个 KernelCraft 基准。

[环境原始日志](runs/20261218T044343Z-4oehgl2z/env) 记录 Python 3.12.3、PyTorch 2.7.0+cu126、elan 4.5.0、Lean 4.19.0（6caaee842e94）、Lake 5.0.0、驱动 580.126.20、NVCC 13.0.88。PyTorch 只作 CPU 参考，NVIDIA 设备代码由 NVCC 独立编译。系统 CUDA 的 `bin` 和已有的 Python 虚拟环境由入口脚本加入进程 PATH。服务器上 elan 直接下载超时，改从 Lean 官方发行资产取得 Linux 包，经 zstd 完整性检查和两端 SHA-256 比对后用 `elan toolchain link` 注册。归档 SHA-256 为 `6fe3ce97a58f44e2b3567d455b994eacec5bfe9ae7774f2a573444480ba813fe`。项目外的默认工具链仍未设置。没有 sudo、全局版本切换或外部 LLM 调用。

首次运行 [全流程批次](runs/20261218T044343Z-4oehgl2z/summary.json) 时，三份新证明及故障实验全部完成。GPU 当时全忙，三个 Host 已编译，但没有启动。该批次如实记录“未执行”，脚本返回非零。随后 [单独重跑 GPU 阶段](runs/20261218T044539Z-xqsqd8we/summary.json)，等到 NVIDIA A100-PCIE-40GB（sm_80）5 号卡空闲。启动每个 Host 前均采样三次，最高已用显存 0 MiB、最高利用率 0%，未与已有计算任务共享设备。三个案例全部通过。归档分开保留两次原始记录，第一份中的跳过状态没有被改写。

## 如何核读证书

- [VectorAdd 的 Main.lean](runs/20261218T044343Z-4oehgl2z/vector_add/cert/Main.lean#L387-L449) 可与 [参考函数 AST](runs/20261218T044343Z-4oehgl2z/vector_add/reference.ast.txt)、[符号规格](runs/20261218T044343Z-4oehgl2z/vector_add/spec.json)、[CUDA 翻译](runs/20261218T044343Z-4oehgl2z/vector_add/cert/translation.json) 和 [默认策略](runs/20261218T044343Z-4oehgl2z/vector_add/cert/proposal.json) 并排打开。[逐行讲解](SOURCE.md) 追踪了线程 2 的具体执行。
- [Reverse](runs/20261218T044343Z-4oehgl2z/reverse/cert/Main.lean) 和 [Matmul](runs/20261218T044343Z-4oehgl2z/matmul/cert/Main.lean) 均为本次新建。Reverse 的 [独立 Lean 日志](runs/20261218T044343Z-4oehgl2z/reverse/lean.log) 有一条第 393 行 `ops` 未使用的警告。反转只需重新排列元素，无需标量运算。保留原始警告，退出码为 0。
- 三份 [VectorAdd](runs/20261218T044343Z-4oehgl2z/vector_add/lean.log)、[Reverse](runs/20261218T044343Z-4oehgl2z/reverse/lean.log)、[Matmul](runs/20261218T044343Z-4oehgl2z/matmul/lean.log) 公理日志均显示 `race_free` 不依赖公理，另外五条被审计定理只依赖 `propext` 和 `Quot.sound`。三份报告各有一次被接受的尝试。核验了证书中的输入文件与原始文件逐字节一致，以及每个文件的哈希和源绑定检查结果。

## 读数值结果和编译器输出

下面选取每例的“非对称”输入。其余种子、边界值和逐元素结果见表头所链接的 `results.json`。各例均启动 8 次，每次 4 个线程。合计 24 次启动，96 个输出标量。输入二进制和输出二进制已与保存的输入、参考输出和实测输出逐项核对。

| 案例 | 输入 | GPU 与参考的共同输出 | PTX 与 SASS 中的关键指令 |
|---|---|---|---|
| VectorAdd | `[-3,0,2,5]`、`[1,-2,4,-1]` | `[-2,-2,6,4]` | [add.f32](runs/20261218T044539Z-xqsqd8we/vector_add/gpu/kernel.ptx#L41) 和 [FADD](runs/20261218T044539Z-xqsqd8we/vector_add/gpu/kernel.sass#L47) |
| Reverse | `[-3,0,2,5]` | `[5,2,0,-3]` | [bar.sync](runs/20261218T044539Z-xqsqd8we/reverse/gpu/kernel.ptx#L39) 和 [BAR.SYNC.DEFER_BLOCKING](runs/20261218T044539Z-xqsqd8we/reverse/gpu/kernel.sass#L43) |
| Matmul | `[[-3,0],[2,5]]`、`[[1,-2],[4,-1]]` | `[[-3,6],[22,-9]]` | 两次 [fma.rn.f32](runs/20261218T044539Z-xqsqd8we/matmul/gpu/kernel.ptx#L43-L46) 和 [FFMA](runs/20261218T044539Z-xqsqd8we/matmul/gpu/kernel.sass#L51-L55) |

Matmul 的源码先乘后加，NVCC 在此编译选项下生成融合乘加。这个差异说明了界限。Lean 证明复用同一组抽象标量运算，未证明 CUDA 前端、PTX、SASS 和物理调度之间的端到端语义保持，也没有给出 IEEE 754 的逐位保证。零误差只描述本次样本。LARK 原始报告中的 `numerical_testing` 保持原文，独立 GPU 报告另存。

## 故障在哪里被发现

复制三份输入，只有副本的 `kernel.cu` 被改动。以下六个命令都以退出码 2 结束。每个新 `verify` 目标在调用前、拒绝后都不存在。错误程序验证失败，故障实验达到预期。由于没有候选证书，三例的 `check` 和 `lean Main.lean` 均未执行，也没有把潜在数据竞争程序送上 GPU。

| 变更与原始日志 | 实际拒绝原因 | 与原规格的矛盾 |
|---|---|---|
| VectorAdd [补丁](runs/20261218T044343Z-4oehgl2z/bugs/vector_add/change.patch) · [inspect](runs/20261218T044343Z-4oehgl2z/bugs/vector_add/inspect.log) · [verify](runs/20261218T044343Z-4oehgl2z/bugs/vector_add/verify.log) | Python `preflight` 报 `equivalence` | `x[0]=3,y[0]=1` 时，减法得到 2，规格要求 4。 |
| Reverse [补丁](runs/20261218T044343Z-4oehgl2z/bugs/reverse/change.patch) · [inspect](runs/20261218T044343Z-4oehgl2z/bugs/reverse/inspect.log) · [verify](runs/20261218T044343Z-4oehgl2z/bugs/reverse/verify.log) | Python `Machine.expr` 报 `uninitialized` | 线程 0 先写 `staged[0]`，接着读取尚未由线程 3 写入的 `staged[3]`，无法保证 `out[0]=x[3]`。在调用 `race()` 前已抛错。 |
| Matmul [补丁](runs/20261218T044343Z-4oehgl2z/bugs/matmul/change.patch) · [inspect](runs/20261218T044343Z-4oehgl2z/bugs/matmul/inspect.log) · [verify](runs/20261218T044343Z-4oehgl2z/bugs/matmul/verify.log) | Python `preflight` 报 `equivalence` | 将 `b[k*2+col]` 改为 `b[col*2+k]`，下标合法但结果变成 A 乘 B 的转置。取 A 为单位矩阵且 B 为 `[[1,2],[3,4]]`，输出第 0 行第 1 列得到 3，规格要求 2。 |

三例均停在 [certificate.py 第 332 行](../lark_kernels/certificate.py#L332) 触发的预检。Lean 没有收到这三份错误候选，故这里没有观测到 Lean 策略失败。
