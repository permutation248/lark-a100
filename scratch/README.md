# LARK 在 A100 上的 CUDA 与 PTX 实验

## Full-size FP16 PTX GEMM（M=64，N=512，K=256，sm_80）

```bash
bash scratch/mini_ptx_gemm.sh
```

该入口独立复现 [上游 PTX GEMM 专用证明](../reproduction/ptx/MATRIX.md)，从固定 PTX、PyTorch 规约和 contract 开始，重新生成 Lean 证明、独立重放、四项 Lean 源绑定负例、归档重放及 A100 原始 PTX 数值测试。使用 CUDA Driver API 直接加载证书中的 PTX，保留两种 CPU 参考值、全部输入输出、误差和执行日志。

- [本轮完整结果（20261219T041902Z_c201b465_p_cr_zi0）](runs/ptx_gemm_fp16_m64_n512_k256_sm80/20261219T041902Z_c201b465_p_cr_zi0/README.md)
- [本轮验收摘要](runs/ptx_gemm_fp16_m64_n512_k256_sm80/20261219T041902Z_c201b465_p_cr_zi0/summary.json)
- 后续批次按 `scratch/runs/ptx_gemm_fp16_m64_n512_k256_sm80/<UTC时间>_<基线短SHA>_<随机后缀>/` 独立保存。默认等待可用 A100 最多 900 秒，可用 `LARK_WAIT_SECONDS` 调整等待时长。

## 原有 CUDA 标量案例

在远端项目根目录运行下列命令。脚本依次检查环境，重建三份 Lean 证书，编译并启动原始 CUDA 内核，最后对三个错误副本做验证。每个阶段的命令、日志和输入输出都保存在新目录中。

```bash
bash scratch/mini.sh
```

当前 `scratch/runs/` 仅保留最新 Full-size PTX GEMM 运行结果。原有小型案例的源码及 [VectorAdd 源码讲解](SOURCE.md) 仍可用于学习。 使用的是 [harsh-nod/lark 的 0911ad6](https://github.com/harsh-nod/lark/tree/0911ad6ec09aea6bc9dd37ae4526165a531e62c1)，即论文方法的第三方受限实现。上游文件和历史保留原样。下文只涉及三个固定形状的 CUDA 例子。

## 拆开运行

| 想看什么 | 在仓库根目录运行 |
|---|---|
| 只看环境和 GPU 占用 | `bash scratch/mini.sh env` |
| 三个例子都做形式化验证 | `bash scratch/mini.sh proof` |
| 三个例子都编译并上卡 | `bash scratch/mini.sh gpu` |
| 三个故障副本及预期的拒绝日志 | `bash scratch/mini_bug.sh` |
| 单个例子的全部步骤，含相应故障副本 | `bash scratch/mini_vector_add.sh`、`bash scratch/mini_reverse.sh` 或 `bash scratch/mini_matmul.sh` |
| 例子和阶段同时指定 | `bash scratch/mini_reverse.sh proof`、`bash scratch/mini_matmul.sh gpu` 或 `bash scratch/mini_bug.sh vector_add` |

总入口也接受 `bash scratch/mini.sh <all|env|proof|gpu|bug> <all|vector_add|reverse|matmul>`。省略时都取 `all`。分项失败会保留日志，其他独立实验仍会尝试。所选步骤全部按预期结束时返回 0。缺少 GPU、命令失败、负例意外通过或报错原因不符都会返回非零。

## 读一次运行的产物

终端开头和结尾都打印 `scratch/runs/<UTC 时间>-<随机串>`。下表中的 `<例>` 可替换为三个示例名。每次使用空的新批次，`verify` 前确认其目标目录不存在。脚本不读取任何历史批次来生成新证书。

| 相对批次目录的路径 | 内容 |
|---|---|
| `summary.json`、`sources.json`、`env/` | 分阶段状态、输入文件 SHA-256、工具版本和 GPU 快照 |
| `<例>/inspect.log`、`<例>/reference.ast.txt`、`<例>/spec.json`、`<例>/spec.txt` | Python 符号预检、参考函数的 AST、规格表达式和 Lean 项。额外导出的文本仅供阅读 |
| `<例>/cert/translation.json`、`proposal.json`、`Main.lean`、`report.json` | 从原文件得到的 IR、默认分段和证明、独立 Lean 文件、绑定哈希和审计结果 |
| `<例>/verify.log`、`check.log`、`lean.log`、`steps.jsonl` | 原生 CLI 的输出、在证书目录中直接运行 Lean 的输出、工作目录与退出码 |
| `<例>/gpu/` | Host 程序、编译和运行命令、PTX、可用时的 SASS、输入输出二进制、详细数值报告和日志 |
| `bugs/<例>/` | 修改后的独立副本、`change.patch`、两个 CLI 日志、`diagnosis.json` 中的反例或失败前访存记录 |

在 VS Code 中打开 VectorAdd 的 `cert/Main.lean`，按行跳转到 390、394、432，然后回看 355。可在已有证书内单独核读定理。完整复现实验始终从 `examples/` 原文件重新开始。

## 形式化证明

[runner.py](runner.py) 先用 Git 核对指定提交的前端、Lean 模型和原始示例，在仓库根目录实际运行 `python3 -m lark_kernels inspect`、`verify`、`check`，最后进入新证书目录运行 `lean Main.lean`。原始输入为每个例子的 `kernel.cu`、`reference.py` 和 `task.json`。使用默认策略和一次尝试，不配置 provider，不请求外部 LLM。Python 预检不能代替 Lean 证书。

[negative.py](negative.py) 仅在故障目录改动 CUDA 文件，保留原始参考函数和任务。每例均实际调用两次 CLI，严格匹配两个退出码、拒绝原因以及没有发证这一事实。出现“负例通过”表示实验捕获了预期拒绝。未发证时没有可供 `check` 或 Lean 检查的候选。

## 数值实验

- [gpu.py](gpu.py) 读取 `task.json`，检查固定形状和调用约定，将入口、输入个数、元素数、grid、block 传给 [host.cu](host.cu)。Host 第 6 行通过包含路径直接编译原始 `kernel.cu`，第 53、55 行发起 CUDA 调用。NVCC 使用 `-arch=sm_80 -O3 -std=c++17`。另用 `--ptx` 编译同一原文件，并用 `cuobjdump --dump-sass` 反汇编实际 Host 二进制。
- 四个固定用例覆盖全零、非对称、正负零及有限极值，矩阵乘法改用单位矩阵和大数抵消。另用种子 0、7、42、2026 生成四组随机输入。三例每组各有四个输出元素。Host 将输出预填为 NaN，检查启动、同步和拷贝结果。
- 每例把同一批 float32 输入写入 `inputs.f32` 并传给原始 PyTorch 函数，参考函数在 CPU 上运行。二进制按样本顺序、再按任务输入参数顺序连续存储，矩阵按行铺平。GPU 写回 `outputs.f32`。可直接读 `results.json` 中的 `cases`，无需解析二进制。
- 只接受有限输出。向量加、反转要求数值相等。矩阵乘法允许 `|GPU - ref| ≤ 1e-6 + 1e-5 × |ref|`，以容纳乘加融合和舍入差异。实际最大绝对误差独立记录。Lean 对抽象标量模型的定理没有给出这个误差界。

[devices.py](devices.py) 在编译后、启动 Host 前连续采样三次，只选择没有计算进程、已用显存小于 128 MiB、利用率为零的 A100，并按 UUID 限制 Host 只见一张卡。会考虑已有的 `CUDA_VISIBLE_DEVICES`。采样无法预留设备。每例默认最多等待约 180 秒，可用 `LARK_WAIT_SECONDS=0 bash scratch/mini.sh gpu` 只检查一轮。全忙时明确标为“未执行”，保留已编译的 PTX、SASS 和输入，稍后可以单独重跑 GPU 阶段。

## 环境约定

远端已配好 Python 3.12、PyTorch、NVCC 和 Lean 4.19.0。脚本如发现 `scratch/.venv/bin/python3` 会优先复用，否则使用当前 PATH 的 Python 3.11 及以上版本。仓库本身无需安装。Lean 从根目录的 `lean-toolchain` 读取版本，`ELAN_TOOLCHAIN` 只传给当前脚本及其子进程，确保临时目录内的证明解析也用同一版本。CUDA 默认从 `/usr/local/cuda/bin` 查找，可设置 `CUDA_HOME`。不用 sudo，不设置全局 Lean 默认版本。

新克隆需保留指定提交的 Git 历史。虚拟环境、工具链安装包、Host 可执行文件和后续运行批次不随提交分发。仓库只归档本次挑选的真实运行证据，重复执行不会覆盖它们。
