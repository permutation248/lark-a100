# 从 VectorAdd 的一行加法读懂 LARK 证书

本文对应 [harsh-nod/lark 的提交 0911ad6](https://github.com/harsh-nod/lark/tree/0911ad6ec09aea6bc9dd37ae4526165a531e62c1)，只追踪普通 `verify` 的 CUDA 标量路径（`scalar-v1`）。这份第三方实现固定了向量长度 4 和一次启动的形状。**Lean 要证明的是，对任意输入值，在这台抽象机器上执行都成功、无数据竞争，且所有输出等于规格。** A100 上的数值测试另有输入样本和误差记录。

本次生成的 [VectorAdd 证书](runs/20261218T044343Z-4oehgl2z/vector_add/cert/Main.lean#L387-L449) 可直接对照下文。自行重跑后，在 VS Code 打开 `scratch/runs/<批次>/vector_add/cert/Main.lean`，用“转到行”依次看 **390、394、432、355** 行。先看程序与目标输出，再看最终定理和它展开后的准确含义。下文的 `Main.lean` 行号均指使用该提交和默认策略新生成的 VectorAdd 证书。其他文件链接相对仓库内的 `scratch/SOURCE.md`。

```text
reference.py ── ast.parse ── SpecReader ── 4 个符号表达式 ── lean_spec ── spec
                               ↑                                     ↓
task.json ────── Task.parse ───┤                                  Correct
                               ↓                                     ↑
kernel.cu ─── tokenize ─── Reader.read ─── 3 条 IR 指令 ─── lean_node ── program
```

## 1. 固定问题和入口

[examples/vector_add/task.json:5–40](../examples/vector_add/task.json#L5-L40) 决定两条路径的公共接口。[ir.py:36–107](../lark_kernels/ir.py#L36-L107) 的 `Buffer.size` 和 `Task.parse` 按形状计算元素数、检查参数并补齐 CUDA 默认的 warp 宽度 32。

| 案例中的量 | 值 | 在 Lean 中的位置 |
|---|---|---|
| 缓冲区编号 | 0 是 x，1 是 y，2 是 out，均为连续的 4 个 float32 | `Main.lean:387` 的 `layout` 保留角色和长度，标量类型由 `α` 抽象 |
| grid、block、warp | 2、2、32，共 4 个活动线程 | `Main.lean:388` 的 `geometry` |
| lane、warp、block、grid 的递归预算 | 128、16、16、16 | `Main.lean:389` 的 `fuel`，耗尽时解释器返回 `none` |

[__main__.py:1–3](../lark_kernels/__main__.py#L1-L3) 把 `python3 -m lark_kernels` 交给 [cli.py:16](../lark_kernels/cli.py#L16)。[inspect 分支，第 162–178 行](../lark_kernels/cli.py#L162-L178) 依次调用 `Task.read`、`translate`、`read_spec`、`preflight`，打印 `preflight-only` 和 `certificate: false`。[verify 分支，第 247–264 行](../lark_kernels/cli.py#L247-L264) 进入 [certificate.py:305–345](../lark_kernels/certificate.py#L305-L345) 的 `verify`，重新读取三份原始文件。第 320 行拒绝已存在的目标目录，第 332 行完成 Python 预检，第 337 行才创建目录。这样，前端拒绝后不会留下一个貌似通过的旧证书。

## 2. 从 PyTorch 代码得到 Lean 规格

[reference.py:1–4](../examples/vector_add/reference.py#L1-L4) 中的 `reference(x, y)` 返回 `x + y`。证明路径只读取文件文本，无需执行 `import torch` 或调用 PyTorch。数值测试阶段才实际运行这个函数。

1. [spec.py:495–496](../lark_kernels/spec.py#L495-L496) 的 `read_spec` 调用 [SpecReader.read，第 419–452 行](../lark_kernels/spec.py#L419-L452)。第 420 行的 `ast.parse(self.source)` 生成 Python AST。模块内只允许一个函数和受限的导入，形参依次匹配任务输入名。返回语句的关键节点是 `Return(BinOp(Name('x'), Add(), Name('y')))`，这里省略了读写上下文。
2. 第 442–452 行构造符号环境 `self.env`。例如 `x` 是一个形状为 `(4,)` 的 [Tensor](../lark_kernels/spec.py#L13-L18)，其中元素依次为 `node("input", 0, i)`。同理，`y` 的缓冲区号为 1。此处的 `Tensor` 是记录符号表达式的数据类。
3. [SpecReader.expr，第 287–300 行](../lark_kernels/spec.py#L287-L300) 从环境查出左右操作数，把 `ast.Add` 映射到 `"add"`。[Tensor.binary，第 34–66 行](../lark_kernels/spec.py#L34-L66) 在形状一致时用 `zip` 逐项配对。[第 465–492 行](../lark_kernels/spec.py#L465-L492) 检查返回数量、类型、形状，再按输出顺序铺平。拿第 2 号元素举例，`Node.data()` 的结果是 `["bin", "add", ["input", 0, 2], ["input", 1, 2]]`。四个位置都已展开，标量值仍然任意。
4. [ir.py:149–159](../lark_kernels/ir.py#L149-L159) 的 `lean_spec` 把 `input` 叶子写成函数调用，把二元节点递归写成 `ops.add` 等表达式。[certificate.py:207–208](../lark_kernels/certificate.py#L207-L208) 的 `render` 将列表写入 `Main.lean:393–394`。下方仅调整换行。

```lean
def spec (ops : Ops α) (input : Nat → Nat → α) : List α :=
  [(ops.add (input 0 0) (input 1 0)), (ops.add (input 0 1) (input 1 1)),
   (ops.add (input 0 2) (input 1 2)), (ops.add (input 0 3) (input 1 3))]
```

`input b i` 表示缓冲区编号 `b` 中偏移为 `i` 的值。规格只依赖任务和参考代码，生成过程无需读取 CUDA 算式。这也是改错 CUDA 后原规格仍保持加法的原因。

## 3. 从 CUDA 到 IR 和 Lean 程序

[kernel.cu:1–4](../examples/vector_add/kernel.cu#L1-L4) 的第 2 行计算线程对应的下标，第 3 行完成两次读取和一次写入。

- [frontend.py:385–394](../lark_kernels/frontend.py#L385-L394) 的 `translate` 在 CUDA 路径调用 `Reader(source, task).read()`。[tokenize，第 45–59 行](../lark_kernels/frontend.py#L45-L59) 保存 token 及其前面的空白、注释，另存文件尾部文本。[Translation.readback，第 24–42 行](../lark_kernels/frontend.py#L24-L42) 复原源码并由 `translate` 比较 UTF-8 字节。这项检查能发现文本遗漏，不能单独证明翻译语义正确。
- [Reader.read，第 345–382 行](../lark_kernels/frontend.py#L345-L382) 校验入口和参数顺序、类型与名称，给指针分配全局缓冲区编号。它调用 `body` 和 `statement`，结尾追加 `halt` 并做标量类型检查。
- [Reader.statement，第 276–293 行](../lark_kernels/frontend.py#L276-L293) 为 `int i` 分配线程私有索引寄存器 0，产生 `idx`。[第 310–320 行](../lark_kernels/frontend.py#L310-L320) 为 `out[i] = ...` 产生 `store`。[Reader.expr，第 134–202 行](../lark_kernels/frontend.py#L134-L202) 递归处理优先级和变量。下标模式中的 `+` 产生整数 `add`，标量模式的 `+` 产生 `bin, add`，对应两套不同的运算。

[ir.py:18–28](../lark_kernels/ir.py#L18-L28) 的 `Node` 是两边共用的表达式数据结构。打开证书的 `translation.json`，其中 `program` 的完整内容如下，数组首项为操作名。

```json
[
  ["idx", 0, ["add", ["mul", ["bid"], ["bdim"]], ["tid"]]],
  ["store", "global", 2, ["ivar", 0],
    ["bin", "add",
      ["load", "global", 0, ["ivar", 0]],
      ["load", "global", 1, ["ivar", 0]]]],
  ["halt"]
]
```

[ir.py:114–146](../lark_kernels/ir.py#L114-L146) 的 `lean_node` 将操作名映射为 Lean 构造子。[certificate.py:165–208](../lark_kernels/certificate.py#L165-L208) 的 `render` 在模型文本后插入布局、几何参数、执行预算和指令表。对应的 `Main.lean:390` 如下。

```lean
def program : List Instr :=
  [(.index 0 (.add (.mul .bid .bdim) .tid)),
   (.store .global 2 (.ivar (0))
     (.bin .add (.load .global 0 (.ivar (0))) (.load .global 1 (.ivar (0))))),
   .halt]
```

这里的两个 `.add` 属于不同类型。第一个来自 [Index](../lean/Lark/Model.lean#L57-L66)，计算地址。第二个来自 [Binary 和 Expr](../lean/Lark/Model.lean#L75-L84)，最终调用和规格相同的 `ops.add`。`load` 嵌在 `store` 的表达式里，因此指令只有三条。

## 4. 跟踪线程 2 的执行

本路径中常说的 GPU MachineState 在 Lean 的实际名称是 [Lark.State α，Model.lean:113–119](../lean/Lark/Model.lean#L113-L119)。`Main.lean:1–379` 内嵌了这份模型。另一个 [Python Machine](../lark_kernels/machine.py#L27-L36) 用于预检和产生候选访存轨迹。

| 读代码的位置 | 对线程 2 做了什么 |
|---|---|
| [State、initial 和 StdPre，第 113–150 行](../lean/Lark/Model.lean#L113-L150) | `pc` 从 0 开始，索引寄存器 `indices` 和标量寄存器 `regs` 初始为空，`epochs` 为零，`trace` 为空。输入区由 `input` 指定，其他位置初值由任意 `outside` 指定。 |
| [int32、evalIndex，第 152–171 行](../lean/Lark/Model.lean#L152-L171) | 全局线程号 `t = 2` 对应块号 `2 / 2 = 1` 和块内线程号 `2 % 2 = 0`。计算 `1 × 2 + 0 = 2`。本例索引处于允许的非负 int32 范围。 |
| [execute，第 217–241 行](../lean/Lark/Model.lean#L217-L241) | `.index` 写入 `indices 2 0` 并推进 `pc`。接下来的 `.store` 求出目的位置 `⟨.global, 0, 2, 2⟩`，计算右侧值，记一次写并更新内存。 |
| [location、record、evalExpr，第 179–212 行](../lean/Lark/Model.lean#L179-L212) | 检查地址空间、归属、边界和写权限。右侧依次读 `x[2]`、`y[2]`，记两次读，经 `applyBinary` 得到 `ops.add (input 0 2) (input 1 2)`，正好对应规格第 2 号元素。 |
| [parked、runLane 至 runLaunch，第 243–315 行](../lean/Lark/Model.lean#L243-L315) | lane 遇到 `.halt` 停下。warp、block、grid 逐层折叠执行并检查是否在同一位置汇合。遇到相应屏障时，`resume` 推进程序计数器并增加对应同步计数。 |
| [ordered、conflict、raceFree、extract，第 317–339 行](../lean/Lark/Model.lean#L317-L339) | 枚举访问对检查是否冲突，再按输出缓冲区顺序提取结果。不同线程访问同一位置、至少一方写、且没有对双方有效的同步顺序时才构成冲突。 |

四个线程各读两个元素、写一个元素，合计 **12 条访问记录**。每个线程只写自己的输出槽位。Lean 的 `record` 把最新事件放在表头，因此 `Main.lean:391` 先看到线程 3 写 `out[3]`。Python 的 [render，第 181–191 行](../lark_kernels/certificate.py#L181-L191) 反转追加顺序以给出候选 `traceData`，稍后 Lean 会核对它与解释器的真实轨迹。

## 5. 默认 Proof 如何构造

**Python 先尝试拒绝有问题的任务。** [machine.py:222–236](../lark_kernels/machine.py#L222-L236) 的 `preflight` 先让 `Machine.run` 做一次符号执行，再用 `race` 检查冲突，最后比较 `outputs()` 与规格的表达式树。检查的是结构相等，故数学上成立的交换、结合或重排也可能被拒绝。预检通过只说明可以继续制作候选证明。

**Python 再填入默认策略。** [certificate.py:125–162](../lark_kernels/certificate.py#L125-L162) 的 `default_segments` 以屏障或 `halt` 为段尾，`emit_segment` 把指令编号映回程序。VectorAdd 的 `proposal.json` 只有一个含 0、1、2 的 `seq`，对应 `Main.lean:392`。[DEFAULT_PROOFS，第 24–37 行](../lark_kernels/certificate.py#L24-L37) 给出三个固定证明槽位的策略。普通调用默认尝试一次，无需外部模型参与。[validate_proofs，第 105–122 行](../lark_kernels/certificate.py#L105-L122) 限定槽位和策略文本，[proof_syntax.py:25–69](../lark_kernels/proof_syntax.py#L25-L69) 调用 [ProofSyntax.lean:11–33](../lean/Lark/ProofSyntax.lean#L11-L33) 逐项确认每个字符串只含一个完整的 `by` 项。语法检查通过后，才由 [run_lean，第 258–298 行](../lark_kernels/certificate.py#L258-L298) 在证书目录执行 `lean Main.lean`。

**Lean 检查的关键命题** 定义在 [Model.lean:354–359](../lean/Lark/Model.lean#L354-L359)。将其参数代入本例后，`Correct ops layout geometry fuel program (spec ops)` 的含义为

```lean
∀ input outside, ∃ final,
  runLaunch ops layout geometry fuel program (initial layout input outside) = some final ∧
  raceFree geometry final.trace = true ∧
  extract layout final = some (spec ops input)
```

| 定理和生成行号 | 证明内容 | 默认策略的关键步骤 |
|---|---|---|
| `segmentation_data`，401–402 | 将候选分段展开后，指令列表与原程序完全相同。 | 用 `simp` 展开 [flatten、flattenSegment](../lean/Lark/Model.lean#L341-L352)、`segments`、`program`。第 404–407 行的 `segmentation` 再把列表相等改写为任意初态下的执行相等。 |
| `race_free`，412–420 | 对特定的 `Unit` 标量、全为 `()` 的输入和全为 `some ()` 的外部存储，存在成功且无竞争的执行。**这一条单独看没有量化任意输入。** | 用 `finalState` 作见证，靠 `rfl` 核对成功执行以及轨迹等于 `traceData`，改写后以 `decide` 检查有限的访问对。 |
| `segment_equivalence`，422–430 | 对任意 `ops`、输入和外部初值，展开后的分段程序满足完整的 `Correct`，包括一般情形的无竞争。 | `intro` 引入任意输入和外部初值，`rw [segmentation_data]` 后给出终态。两个 `rfl` 分别检查执行成功、提取结果等于规格。中间的无竞争目标重新证明轨迹相等，再用 `decide`。 |
| `kernel_eq_spec`，432–435 | 将上一行的完整正确性转回原始的 Lean `program`。 | 调用 [assemble，第 370–377 行](../lean/Lark/Model.lean#L370-L377)，显式依赖 `segmentation_data` 和 `segment_equivalence`。独立的 `race_free` 无须作为此处的前提。 |

为什么 `rfl` 能完成输出证明？固定的四个线程和有限指令允许 Lean 按定义归约整个解释器。第 2 号位置两侧都会化为同一个 `ops.add (input 0 2) (input 1 2)`，没有对浮点值做枚举，也无需假定加法满足交换律。第 396–399 行的 `finalState` 虽用 `getD` 提供默认状态，正确性目标仍明确要求 `runLaunch … = some final`，执行失败时这个等式无法由默认值补救。

第 437–442 行的 `kernel_eq_spec_pre` 通过 [correct_from_pre](../lean/Lark/Model.lean#L361-L368) 允许传入满足 `StdPre` 的初态。[pre_satisfiable](../lean/Lark/Model.lean#L140-L144) 给出每个输入都存在这样的初态。第 444–449 行用 `#print axioms` 打印六个定理的实际依赖。Python 要求每个定理有唯一审计结果，允许的标准公理仅为 `propext`、`Classical.choice`、`Quot.sound` 的子集。具体用了哪些见该证书的 `lean-1.log`。

## 6. 从错误日志区分失败阶段

- VectorAdd 的 `+` 改为 `-` 后，前端仍能解析，符号输出从 `bin/add` 变成 `bin/sub`。例如取 `x[0]=3`、`y[0]=1`，常规算术下规格给 4，错误程序给 2。[machine.py:232–235](../lark_kernels/machine.py#L232-L235) 在等价性预检阶段就能拒绝。
- [Reverse 第 4–6 行](../examples/reverse/kernel.cu#L4-L6) 的屏障在 [frontend.py:294–305](../lark_kernels/frontend.py#L294-L305) 变为 `barrier, block`。删除后，按 Python 解释器顺序，线程 0 刚写入 `staged[0]` 就去读 `staged[3]`，线程 3 还未写入。[machine.py:98–103](../lark_kernels/machine.py#L98-L103) 先报 `uninitialized`，尚未进入后面的 `race()`。缺少跨线程顺序保证，便不能确保每次都得到 [torch.flip 的逆序输出](../lark_kernels/spec.py#L407-L413)。
- [Matmul 第 7–10 行](../examples/matmul/kernel.cu#L7-L10) 中，输出位置 `(row,col)` 所需的第 `k` 项是 `a[row*2+k] * b[k*2+col]`。[Tensor.matmul，第 111–123 行](../lark_kernels/spec.py#L111-L123) 独立构造相同次序的累加树。本次把第二个因素改为 `b[col * 2 + k]`。例如 `out[0,0]` 的第 2 项原本读 `b[2]`，改后读 `b[1]`。下标都在界内，符号叶子的偏移却不同。

遇到 `REFUSED` 应先看错误代码和退出位置。若 `preflight` 抛出 `Refusal`，CLI 在 [cli.py:265–267](../lark_kernels/cli.py#L265-L267) 返回 2，尚未提交给 Lean。若已经生成候选，但 Lean 检查未通过，则看 `proof-syntax-1.log`、`lean-1.log` 和 `report.json` 中的 `unproved`。证明策略失败本身不能推出程序一定错误。

## 7. 证书、可信假设和真实 GPU

[certificate.py:539–584](../lark_kernels/certificate.py#L539-L584) 中的 `check` 核对证书文件清单与哈希、Lean 配置、模型版本，再从证书附带的源码重新计算翻译和规格，逐字比对生成的 `Main.lean`，重新检查策略和证明。直接运行 `lean Main.lean` 可独立检查该文件中的定理，却不会读取旁边的 CUDA 源文件或确认 Git 提交。要确认输入版本，还应把证书内三份源文件与该提交的 `examples/vector_add/` 对照。

| 层次 | 已检查什么 | 仍需信任或单独验证什么 |
|---|---|---|
| Python | 任务和受限语法、符号预检、生成代码、绑定文件、调用 Lean 并审计日志 | Python 的 AST 解释符合原 PyTorch 行为，CUDA 前端的翻译保留源程序含义。假如两边都被错误翻译，Lean 仍有可能证明生成后的命题。 |
| Lean 4.19.0 | 依据内嵌模型的操作语义检查证明项，覆盖固定启动形状下所有标量输入和外部初值 | Lean 内核和实际公理依赖，所选的抽象模型适合预期用途。具体形状和预算没有推广到任意向量长度。 |
| 主机与设备 | 独立编译源文件，在 A100 对多组相同输入比对 CUDA 和 PyTorch 结果，保留编译与数值证据 | 启动配置、对齐且互不别名的连续缓冲区、编译器代码生成和硬件语义。有限样本无法覆盖所有输入。 |

尤其要注意 [certificate.py:38–55](../lark_kernels/certificate.py#L38-L55) 列出的两个边界。

1. [Ops α](../lean/Lark/Model.lean#L11-L16) 把标量算子当作任意给定的函数，只要两边共享同一套解释。可以选择精确实数运算。本定理没有规定 IEEE 754 舍入、乘加融合、特殊值或误差上界，也没有证明 PyTorch 与编译器对每个运算采取相同实现。
2. Lean 用有界的分层顺序折叠运行，通过访问轨迹和同步计数检查竞争。从这种无竞争执行推广到硬件上所有合法交错，属于实现明确列出的外部假设。**从 CUDA 源文件经 NVCC 生成的 PTX、SASS 到 A100 实际执行，与这里的 Lean 指令表之间仍缺少端到端的语义保持证明。** 保存汇编便于逐项阅读，不能自动补上这段证明。

所以，证书 `report.json` 的 `numerical_testing` 仍会显示原验证器未执行数值测试。应并排阅读独立的 GPU 测试记录和 Lean 证书，分别判断误差与形式化命题。
