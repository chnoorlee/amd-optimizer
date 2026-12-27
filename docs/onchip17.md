# v17 候选如何少写一份临时权重

[项目首页](../README.md) · [v16 已有实测](reuse16.md) · [v17 检查记录](../results/onchip17/) · [算子源码](../amd_optimizer/gemm17.py)

**这次有两项可以核实的进展。** 在 CPU 上用真实模型检查了全部 84 个前馈层权重矩阵，解包和特殊行还原后逐位一致。长输入的编译结果也保留了同一份解包权重供两组词元计算的结构。

**速度还没有新数字。** [CUDA 检查记录](../results/onchip17/probe17.json)中，3 号卡利用率为 0%，空闲显存 48,501 MiB，初始化仍返回 999。0、1、3、4、6 号卡的驱动恢复建议均为 `Reboot`，2、5、7 号卡无法查询。v16 的 48 词元配对计时、原生算子对照、v15 对照和换卡复测仍未完成。v17 尚无 GPU 输出、延迟、显存或总线流量测量。默认脚本继续使用 v16。

## 读长日志时，解开的权重放在哪里

把 2033 个输入词元分成小组，每组都要用同一批权重。v16 解开一段权重，先放进显存，多组词元轮流读取。v17 试着让同一计算块中的两组词元当场用完这批权重。

```text
v16    压缩权重 → 解包 → 临时显存 → 多个计算块各自读入 → 矩阵乘法

v17    压缩权重 → 一个计算块内解包 ┬→ 前 64 个词元的矩阵乘法
                                  └→ 后 64 个词元的矩阵乘法
```

- **少写多少**　v16 的 32.375 MiB 临时缓冲区反复使用。按 28 层、每层三个矩阵计算，一次长输入预填充会向这里写入 `28 × 3 × 18944 × 3584 × 2` 字节，累计约 10.62 GiB。v17 的长输入路径取消了这个缓冲区及 336 次单独解包调用。累计写入量、峰值显存、物理显存总线流量是三个不同指标。
- **多做什么**　每个计算块负责最多 128 个词元，处理同一组输出列仍需 16 个块。不同块要重新读取压缩数据并再次解包。每次只处理 128 列，两个半段的取数会重叠。能否用省下的临时读写抵消这些工作，需要计时。
- **怎样保持计算顺序**　[Gate-Up 和 Down](../amd_optimizer/gemm17.py)把解开的 BF16 片段作为两次矩阵乘法的右操作数。Gate、Up 各算 16 个输出通道，再做 SiLU 和乘法。Down 算 32 个输出通道，把输入按每 64 列一组分成 60、60、60、60、56 组的五段，保留两条 FP32 累加链和逐段 BF16 舍入，最后加残差。

[编译器中间代码摘要](../results/onchip17/ir17.json)记录了两个长输入内核的矩阵乘操作。每个内核在普通行和含特殊行两条分支中共出现 16 条静态 `tt.dot`，相邻两条的输入与累加器不同，权重操作数相同。每个内核有两条输出写入指令。这些计数来自 Triton GPU 中间表示，不能换算成运行时访存次数。

## 回答短问题时，第一步怎么省时间

v16 对比 v12，中文和英文短输入生成 1 个词元的配对耗时中位降幅分别为 −1.11% 和 −0.62%。[原始结果](../results/reuse16/direct/main_inc1.json)包含分词、传输、生成和转回文本。单轮中位数回退并不能定位到某个算子。

v17 针对 52 和 64 词元做了三处改动。Gate-Up 在五段累加前判断一次有哪些行需要读取原值。Down 在完整的 256 列内取数，屏蔽跨越分段边界的部分，保留九段合并。注意力的 [O 投影](../amd_optimizer/attention17.py)从每块 32 行 × 32 列改成 64 行 × 16 列，一块就能覆盖全部输入行。两个 1792 列分段分别舍入，合并后再舍入，直接加上残差。这样每层可以少写、少读一次投影中间结果。

其他长度沿用原有路径。逐词解码没有改动。沿用 v15 的单副本无损权重格式，是否保持 [v15 的 11.575 GiB 常驻分配和 11.869 GiB 请求峰值](reuse16.md#显存和正确性)还需要单模型测量。

## 哪些检查已经完成

| 检查 | 结果 | 能说明什么 |
|---|---|---|
| [真实权重的 CPU 检查](../results/onchip17/weights17.json) | 共 5,703,204,864 个 BF16 值，0 个不同 | 使用独立参考打包和与内核共用的位提取公式，其中 2,898,944 个值从特殊行原值表恢复 |
| [SM89 离线编译](../results/onchip17/cuda17.json) | 10 项，全部无寄存器溢出 | Triton 3.4.0、ptxas 12.8，假设指针按 16 字节对齐 |
| [HIP 离线编译](../results/onchip17/hip17.json) | 40 项通过 | gfx942、gfx950、gfx1100、gfx1201 各 10 项，尚无 AMD 真机结果 |
| [测试日志](../results/onchip17/tests17.txt) | 主套件 213 项通过、87 项跳过，另有 14 项 v16 与 6 项 v17 检查通过 | GPU 单测仍待执行，跳过项未计入通过数 |

[权重检查](../results/onchip17/weights.py)读入 Qwen2.5-7B-Instruct 的 28 层 Gate、Up、Down，记录矩阵摘要。首层摘要与 v12 归档一致，逐层特殊行数与 v16 一致。它没有执行 GPU 的权重打包、矩阵乘法或模型生成。

| 2033 词元的编译结果 | 每线程寄存器 | 每块共享内存 KiB | 溢出写入 / 读取字节 |
|---|---:|---:|---:|
| [v16 Gate-Up](../results/reuse16/resources16.json) | 242 | 24 | 0 / 0 |
| v17 Gate-Up | 168 | 52 | 0 / 0 |
| [v16 Down](../results/reuse16/resources16.json) | 254 | 48 | 40 / 40 |
| v17 Down | 222 | 52 | 0 / 0 |

寄存器用量下降，共享内存用量上升。计算块大小也变了，仅凭这张表无法预测吞吐量。

## 怎样复核

在仓库根目录运行。前两条只需要 Python 3.10 或更高版本，最后一条复算 v16 的历史数据。

```bash
python -S results/onchip17/verify.py
python -S results/onchip17/test_verify.py -v
python -S results/reuse16/partial.py
```

如需重新生成离线记录，先按[项目首页](../README.md#在自己的显卡上运行)安装依赖并设置本地模型目录 `QWEN7`。输出写入新目录。

```bash
mkdir -p runs
out=$(mktemp -d runs/check17_XXXXXXXX)
python -m results.onchip17.compile cuda "$out/cuda17.json"
python -m results.onchip17.ir "$out/cuda17.json" "$out/ir17.json"
python -m results.onchip17.compile hip "$out/hip17.json"
python -m results.onchip17.weights "$QWEN7" "$out/weights17.json" --workers 4
```

## GPU 恢复后怎样补测

先在同一环境下完整重跑 v16，将中断前的样本单独保留。[重测脚本](../results/reuse16/resume.py)按原归档的 RTX 4090、CUDA 12.8、PyTorch 2.8.0+cu128、Triton 3.4.0 核对结果。以下用 3 和 4 举例，实际按当时负载选择两张卡。

```bash
bash results/reuse16/resume.sh --probe-only 3 4
bash results/reuse16/resume.sh 3 4
```

两张卡都要成功执行 BF16 矩阵乘法。每个计时任务启动前连续采样 4 次，要求利用率不高于 15%、空闲显存至少 40,000 MiB、功耗不超过 130 W。脚本检查 v16 的三项 GPU 单测、两套原生对照、换卡反序的 v12 和 v15 对照、首层微测、调用轨迹与显存。新数据写入 `runs/resume16_*`，可用 `bash results/reuse16/resume.sh --verify 目录` 离线复查。

v16 完成后再单独运行 v17。下列命令用于第一张低负载卡，先确认 GPU 测试没有跳过且全部通过。换另一张卡后将 `main` 改为 `replica` 重复测量。

```bash
export CARD=3
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$CARD" --query-gpu=uuid --format=csv,noheader)
python -m unittest discover -s tests -p 'test_*17.py' -v
bash results/onchip17/benchmark.sh onchip main cuda
bash results/onchip17/benchmark.sh vs-direct17 main cuda
bash results/onchip17/benchmark.sh vs-reuse main cuda
```

[计时程序](../amd_optimizer/bench17.py)的三个对照分别回答是否达到原生降幅目标、是否快过 v12、这次改动是否快过 v16。仅原生算子 `lean_dispatch` 对照计算 60% 目标。使用相同生成循环、动态 KV 缓存、BF16、单请求和贪心取词，关闭图回放和 `torch.compile`，不计调度优化。

- 三种固定输入分别生成 1、24、48 个词元。每轮 12 对，平衡谁先运行。输入长度漂移直接拒收。另用六种长度核对回退路径。
- 计时前逐步比较完整词表分数的最大绝对误差及字节摘要。每次计时核对词元编号和文本。另对中文与长日志采集 GPU 调用轨迹。
- 判断稳定快过 v12 使用[原有的 3% 和置信区间标准](reuse16.md#六组实际计时)。原生 60% 目标要求配对降幅中位数、两列中位耗时之比算出的降幅、95% 区间下界及两种先后顺序的中位降幅都达到 60%。单次报告的 `meets_60` 仅代表该组，所有场景和两张卡都通过才能作整体结论。
