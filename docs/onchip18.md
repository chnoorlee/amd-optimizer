# v18 能不能让模型少做几次重复工作

[项目首页](../README.md) · [v16 实测](reuse16.md) · [v17 原理](onchip17.md) · [本轮记录](../results/onchip18/)

给 Qwen2.5-7B-Instruct 发一个短问题，多久能收到第一个词元？让它读完一段长日志再回答，整次请求又要多久？这两个问题要分开测。

在 [v16 与 v12 的旧对照](../results/reuse16/direct/main_inc1.json)中，生成一个词元时，中文短问题慢了 1.11%，英文慢了 0.62%，长日志快了 3.78%。每项先计算每对请求的耗时降幅，再取 12 对请求的中位数。这是本轮选题的依据。**目前没有新一轮 GPU 速度数字。**

## 这次改了哪三处

### 长日志让每批解开的权重多算一倍词元

模型权重平时以无损压缩的形式存放。算矩阵乘法前，计算块会把一小片权重解开。不同计算块不能直接使用对方寄存器里的内容。v18 将更多输入行交给同一个块，减少需要独立解包的块数。

| 2033 个输入词元，固定一组输出列 | v17 | v18 |
|---|---:|---:|
| 一个块处理的输入词元上限 | 2 × 64 | 2 × 128 |
| 覆盖全部输入需要的块数 | 16 | 8 |
| 每块 Gate-Up 输出列数 | 16 | 16 |
| 每块 Down 输出列数 | 32 | 32 |

[长输入内核](../amd_optimizer/gemm17.py)仍然让两组输入共用解开的权重。[v18 分块配置](../amd_optimizer/gemm18.py)扩大了每组输入。[编译中间代码](../results/onchip18/ir18.json)中，两个长输入内核均保留了相邻两次矩阵乘使用同一个权重操作数的结构。不同块之间仍会重复解包。**减半的是每组输出列对应的块数**，实际解包指令、显存流量和耗时要分别测量。

### 短问题让 Down 直接写答案

Down 把前馈层的中间向量变回模型宽度，再加上先前保留的向量，这一步叫残差相加。为了保留原有舍入顺序，短输入的 Down 要分九段累加。

- v17 每段由不同的计算块处理，九份 BF16 部分和写入显存，再用一个内核合并。
- v18 的 [Down 内核](../amd_optimizer/gemm18.py)让一个块顺序算完九段。每段保留两条 FP32 累加链，合并时先舍入到 BF16，再按段序用 FP32 求和。九段相加后再舍入并加残差。横跨分段边界的权重只解一次，剩余部分留给下一段。

每个输出列对应的 256 列权重片段从 80 次访问变成 74 次。每层省下一个形状为 `[9, 输入词元数, 3584]` 的 BF16 临时张量。52 和 64 个词元时分别约为 **3.20 MiB 和 3.94 MiB**。28 层合计少启动 28 次独立的合并内核。临时空间可以逐层复用，整模型峰值不能按 28 倍计算。

这个方案也有代价。每层 Down 的并行计算块从 1008 个减少到 224 个，每个块要做更多工作。短输入首词是否变快，取决于省下的中间读写和内核启动能否抵消并行度下降。

### 短输入的注意力投影只读一组输入行

[QKV 投影](../amd_optimizer/attention18.py)把输入变成注意力需要的三个向量。52 和 64 词元的对齐路径从每块 32 行 × 32 列改为 64 行 × 16 列。总块数仍为 288。同一列的权重只需一块处理，输入向量可能会被更多块读取。Q、K、V 偏置和分段舍入沿用原顺序。其余输入长度沿用已有路径，逐词解码没有改动。

## Henry 上已经核对了什么

[开始探测](../results/onchip18/probe_start.json)和[结束探测](../results/onchip18/probe_end.json)均覆盖 8 个设备编号。0、1、3、4、6 号卡的 CUDA 初始化返回 999，驱动提示 `Reboot`。2、5、7 号卡查询失败。[BF16 预检](../results/onchip18/bf16_probe.txt)也未通过。未重启共享服务器。以下检查仅使用 Henry 的 CPU 和离线编译工具。

| 检查 | 数据和范围 | 结果 |
|---|---|---|
| [前馈层](../results/onchip18/interpret18.json) | 第 0 层的真实 Gate、Up 和 Down 权重。v16、v17、v18 各有 12 个输出块，覆盖 52、64、2033 词元和特殊行 | 合计 87,296 个 BF16 输出值与稠密参考逐位相同，12 组共同区域的摘要也相同 |
| [QKV](../results/onchip18/qkv18.json) | 第 0 层 Q、K、V 末尾各 32 列及第 1 层含特殊行的两组 Q 列，含真实偏置。每组测 52、64 词元 | 10 个区域共 18,560 个值，v15 和 v18 两种分块均与稠密参考逐位相同 |
| [SM89 离线编译](../results/onchip18/cuda18.json) | Triton 3.4.0，ptxas 12.8，假定 16 字节对齐 | 最终 10 个配置均生成矩阵乘指令，未报告寄存器溢出 |
| [HIP 离线编译](../results/onchip18/hip18.json) | gfx942、gfx950、gfx1100、gfx1201 各 10 个配置 | 40 项编译成功，尚未在 AMD 硬件上执行 |
| [测试日志](../results/onchip18/tests18.txt) | 主套件及单独的归档、协议检查 | 主套件 223 项通过，91 项跳过，跳过项没有计入通过数 |

[CPU 解释器](../results/onchip18/interpret.py)使用真实权重、合成的输入向量和残差，按选定计算块运行 Triton 代码，检查越界、掩码和舍入。矩阵乘和指数运算使用 NumPy，BF16 舍入使用 PyTorch。参考计算直接读取稠密权重，按相同的分段规则计算。两边共享 CPU 数学实现，无法复现 GPU 每条矩阵乘指令的舍入，也未生成整段回答。

### 为什么选这组配置

[18 组编译记录](../results/onchip18/sweep18.json)保留了溢出和未采用的配置。表中各项均来自编译器，没有硬件计时。

| SM89 配置 | 每线程寄存器数 | 每块共享内存 KiB | 溢出写入 / 读取字节 |
|---|---:|---:|---:|
| 长 Gate-Up，v17 → v18 | 168 → 144 | 52 → 10 | 0 / 0 → 0 / 0 |
| 长 Down，v17 → v18 | 222 → 180 | 52 → 10 | 0 / 0 → 0 / 0 |
| 短 Down，52 词元，一级 → 两级流水线 | 96 → 126 | 5 → 48 | 32 / 24 → 0 / 0 |
| 短 Down，64 词元，一级 → 两级流水线 | 96 → 124 | 5 → 48 | 16 / 12 → 0 / 0 |

长输入的每块线程束从 4 个增加到 8 个。继续扩大到每块 512 个词元时，Gate-Up 和 Down 均出现溢出。短输入选择了四个线程束的两级流水线，用更多共享内存消除这一配置下的溢出。其他无溢出的候选仍需真机计时比较。

## GPU 恢复后如何判断是否达标

[顺序补测脚本](../results/onchip18/run.sh)先跑完整 v16，核验后再跑 v17，最后跑 v18。旧的 v16 归档只有 72 对与 v12 的计时和 18 次显存试验，缺少生成 48 个词元的计时、原生对照、v15 对照和换卡复测。脚本创建新目录，任一步失败即停止，前序速度没有达标仍可以作为后序对照。

- **同条件比较。** 固定 Qwen2.5-7B-Instruct、BF16、单请求、贪心解码、动态 KV 缓存和相同的生成流程。关闭图回放和整模型编译，使用相同调度的原生算子对照 `lean_dispatch`。对照 v12 的结果单列。两个版本交替计时，在两张低负载卡上分别运行主测和复测。
- **输出一致。** 先核验权重恢复，再核对预热生成的原始 logits、词元 ID 和文本。计时请求逐条核对 ID 和文本。计时之外另查六种提示。模型绑定逐层检查，中文与长日志还核对 GPU 事件，英文有输出和计时检查。
- **速度和显存分开验收。** 三个输入分别生成 1、24、48 个词元。生成 1 个词元的整次请求耗时包含分词、传输和转回文本。每个场景都要稳定超过 v12。相对原生算子的 60% 目标还要求中位降幅、配对比值降幅、置信区间下界以及两种先后顺序的降幅全部达到 60%。单模型常驻分配与各场景峰值分别对照 v15。v18 沿用 v15 的单副本权重格式，实际占用仍待测量。

## 复核命令

在仓库根目录核对已有文件。这组命令不需要 GPU 或模型权重。

```bash
python -S results/reuse16/partial.py
python -S results/onchip17/verify.py
python -S results/onchip17/test_resume.py -v
python -S results/onchip18/verify.py
python -S results/onchip18/test_verify.py -v
python -S results/onchip18/test_interpret.py -v
python -S results/onchip18/test_qkv.py -v
```

重新生成离线证据需要安装对应编译工具，并将 `QWEN7` 指向完整的模型目录。本轮使用 PyTorch 2.8.0+cu128、Triton 3.4.0 和 NumPy 2.4.6。

```bash
(
  set -e
  export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  mkdir -p runs
  out=$(mktemp -d runs/offline18_XXXXXXXX)
  python -m results.onchip18.compile cuda "$out/cuda18.json"
  python -m results.onchip18.compile hip "$out/hip18.json"
  python -m results.onchip18.ir "$out/cuda18.json" "$out/ir18.json"
  python -m results.onchip18.sweep "$out/sweep18.json"
  TRITON_INTERPRET=1 python -m results.onchip18.interpret "$QWEN7" "$out/interpret18.json"
  TRITON_INTERPRET=1 python -m results.onchip18.qkv_check "$QWEN7" "$out/qkv18.json"
)
```

完整 CUDA 补测使用两张低负载卡，下面以 3、1 号卡为例。每个任务开始前都会复查负载和设备标识。输出和日志均在 `runs/` 下。

```bash
bash results/onchip18/run.sh 3 1
```

[基准代码](../amd_optimizer/bench17.py)默认测试 v17，增加 `--wide` 选择 v18。[验收脚本](../results/onchip17/resume.py)支持用 `--verify` 重算已完成的报告。
