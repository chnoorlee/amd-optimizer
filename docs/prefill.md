# 实验记录 · Qwen2.5-7B-Instruct

[项目首页](../README.md)概括了三类请求的结果。[计时明细](timings.md)列出每个测试组的对照耗时、候选耗时、区间和胜负次数。这里解释测量方法和算子取舍。

## 一次请求如何计时

模型是本地完整的 Qwen2.5-7B-Instruct，28 层，BF16 权重，隐藏维度 3584，中间维度 18944。权重和模型配置的摘要在每份报告中。设备报告为 NVIDIA GeForce RTX 4090，驱动可见显存约 47.4 GiB。请留意容量差异。PyTorch 2.8.0+cu128、Triton 3.4.0、Transformers 5.27.1、kernels 0.19.3，Python 3.12。

[筛卡记录](../results/load.json)保留了启动前间隔约两秒的四次采样。入选时要求 GPU 占用不超过 5%、可用显存至少 45500 MiB、功耗低于 115 W。5 号卡由一个常驻进程依次运行两个阶段。3 号卡负责独立复测，7 号卡用于拆开比较每项改动。记录只能说明启动前的负载，不能保证共享服务器全程独占。

- **主对照**用 [lean_dispatch](../amd_optimizer/qwen_direct.py) 和候选版共用同一层调用结构，在对照中执行原生线性层、SDPA、激活、残差等运算。原版 Transformers（stock）独立用于核对答案。所有相对百分数都标明所用的对照。
- **保持相同**的部分包括单请求、单卡、贪心生成、动态 KV Cache、固定生成长度及 Transformers 的 [GenerationMixin._sample 循环](../amd_optimizer/qwen_decode8.py)。两边都没有图回放、torch.compile、连续批处理、请求重排、前缀复用或推测解码。LM Head 在原始分数处理流程中替换 argmax。优化版仍生成完整 logits。
- [计时边界](../amd_optimizer/chat.py)从设备同步后开始，包括算子绑定、聊天模板、分词、传入 GPU、读题、生成、读回词元、还原文本、解除绑定和结束同步。模型加载、权重打包、首次编译、预热、校验和 profiler 不计入。单位为毫秒。结果是热态请求的墙钟时间，包含主机发起算子的开销，无法从中单独分离 GPU 执行时间。
- **输出检查**分两层。每次计时都核对输入长度、完整输出词元 ID 和文本。另在关闭计时的逐步生成中，比较每步全部 152064 个原始 FP32 logits 的字节摘要及最大绝对误差。复算程序会把候选和各级对照再与 stock 结果核对。计时样本保留匹配标记，仓库没有存放整块 logits 张量。
- 主提示是中文米饭问题、英文改期邮件和 140 行合成日志，模板化后分别为 52、64、2033 个词元。另用改写、编程、数学、Unicode、故事和长表格各生成 64 个词元检查正确性。后六项不计入性能统计。固定长度便于核对同一份工作量，不能推断自然停止、多并发、其他模型或其他权重的速度。

## 怎样算稳定

每套主测共 3 种输入 × 2 种输出长度 × 2 张卡 × 2 轮，形成 24 组主测。每组 12 对请求，随机交替，原生先跑和候选先跑各 6 对。另有每卡 3 组、每组 12 对的单词元请求。它测的是生成一个词元并返回文本的完整请求。

[统计代码](../amd_optimizer/paired.py)先对每一对算 `100 × (对照耗时 − 候选耗时) / 对照耗时`，再取中位数。负数表示更慢。单列的对照、候选延迟各自取中位数，直接相除可能与配对降幅略有不同。每组以整对为单位重采样 5000 次，得到组内 95% 区间。区间不包含跨机器、跨时段的不确定性。

复算器要求输出通过检查，且配对中位降幅、两个耗时中位数算出的降幅、区间下界和两种先后顺序各自的中位降幅**全部达到 60%**。每个场景有四组，两张卡两轮都通过才算稳定达标。单次最快值、六个场景的均值、微测降幅都不参与判断。

### 离目标还有多少毫秒

以[第一轮 3 号卡生成 24 个词元](../results/packed/replica_24a.json)为例。先只看“两个耗时中位数算出的降幅”这一条。要降 60%，候选耗时至多为原生的 40%。

| 输入 | 原生中位数 | 新版中位数 | 目标上限 | 还需省下 |
|---|---:|---:|---:|---:|
| 中文问答 | 839.03 ms | 373.20 ms | 335.61 ms | 37.59 ms |
| 日志 | 1004.88 ms | 543.59 ms | 401.95 ms | 141.63 ms |

数值用未舍入的耗时计算。即使把日志这一组的新版耗时再压低 100 毫秒，也过不了这一条。单独看[生成一个词元](../results/packed/replica_first.json)的日志请求，原生约 206.83 毫秒，新版约 193.87 毫秒。此时尚未进入后续的逐词解码，改进解码算子不能解决这一部分差距。下一步优先检查长输入的矩阵乘法。

### 长输入慢在哪里

用相同的 8 词元请求在 [3 号卡](../results/packed/replica_profile.json)、[5 号卡](../results/packed/main_profile.json)和 [7 号卡](../results/packed/ablation_profile.json)上采集新版 GPU 事件。每项为该操作在每张卡上的累计活动时间，再取三张卡的范围。括号中是该操作占本次记录全部 GPU 活动时间之和的比例。

| 操作 | 中文问答 | 2033 词元日志 |
|---|---:|---:|
| 预填充 Gate-Up 和 SwiGLU | 8.36–8.39 ms（7.83%–7.84%） | 92.70–97.37 ms（34.73%–35.35%） |
| 解码 Gate-Up 和 Down | 67.44–67.49 ms（62.99%–63.18%） | 68.62–68.64 ms（24.92%–25.71%） |
| LM Head 投影与局部选词 | 7.27–7.28 ms（6.79%–6.81%） | 7.32 ms（2.66%–2.74%） |

可在每份报告的 `cases` 中选 `custom=true`，分别取 `gpu_us` 下的 `_prefill_gate`、`_packed_gateup + _packed_project`、`_head9`，除以 1000 得毫秒。计算比例时，分母取该条 `gpu_us` 中所有项之和。这里仅展示三个操作组，未列出的操作也计入分母。GPU 活动之和不含主机空档，各项可能重叠，不能直接换算成端到端降幅。

## 第一阶段 · 读入提示和输出层

| 单独测量的操作 | 输入 52 | 输入 64 | 输入 2033 |
|---|---:|---:|---:|
| 两次 GEMM 加已有 SwiGLU → [联合 Gate-Up 与 SwiGLU](../amd_optimizer/qwen_prefill9.py) | 6.07% | 6.83% | 6.28% |
| 原生 Down GEMM 加残差 → [融合版](../amd_optimizer/qwen_down9.py) | 3.11% | 4.40% | −3.03% |

这两组用随机 BF16 矩阵、三档输入幅度做逐位比较，再用 GPU 事件计时。联合投影共用输入块，保留原计算的分段累加和 BF16 舍入点，直接写出激活后的值。只为上述三种长度启用。其他长度使用原生投影和已有 SwiGLU。短输入 Down 将残差相加放进分块结果合并步骤，长输入用单个内核。

[LM Head](../amd_optimizer/qwen_head9.py) 每步读取一个 152064 × 3584 的矩阵。常见权重有三位相同，每八个权重可从 16 字节压到 13 字节。算子在寄存器中恢复原值，遇到不符合条件的块就读保留的 BF16 原件。实测有 15 个块回退。使用真实权重、随机隐藏状态时，[投影和局部选词](../results/prefill/head9.json)的 40 对微测全胜，耗时中位数从 1119.23 降至 912.13 微秒，配对降幅 18.51%。按原始矩阵字节数折算的有效带宽从 973.88 到 1195.00 GB/s。这个值不能当作物理显存带宽读数。

7 号卡上逐项切换，保持每次生成 24 个词元。下表给出**整条请求**的配对中位降幅。

| 只改变这一项 | 中文 | 英文 | 日志 |
|---|---:|---:|---:|
| [融合 Gate-Up](../results/prefill/ablation_gate.json) | 0.03% | 0.11% | 1.13% |
| [短输入 Down 融合](../results/prefill/ablation_down.json) | −0.58% | −0.61% | 未启用 |
| [无损打包 LM Head](../results/prefill/ablation_head.json) | 1.13% | 1.14% | 0.81% |
| [强制长输入 Down 融合](../results/prefill/ablation_forced.json) | 未改变 | 未改变 | −0.27% |

第一阶段候选 `full` 启用短输入 Down。相对前一版 `read`，在 7 号卡上的六组增量为 0.65% 至 2.08%。相对原生对照的主测中，5/24 组通过 60% 判据，配对中位降幅从 43.76% 到 61.52%。全量对照见[第一阶段原始记录](../results/prefill/)。

## 第二阶段 · 逐词生成

`compact` 在 `full` 基础上停用短输入 Prefill Down。随后 `packed` 为解码 Gate-Up 和 Down 加入[无损权重打包](../amd_optimizer/packed_mlp.py)。保留解码 Down 与残差融合。固定权重仅在初始化时打包，修改权重后必须重新建计划。

[第 12 号层的实测](../results/packed/tune.json)用 10 轮打乱顺序的测量选择参数，每轮每项调用 50 次。Gate-Up 从 280.19 降到 229.20 微秒，Down 从 142.95 降到 117.05 微秒。注意力输出投影从 37.51 增到至少 56.92 微秒，继续采用原算子。选完参数才进行整机对照。

在 7 号卡上，[24 词元](../results/packed/ablation_mlp24.json)和 [48 词元](../results/packed/ablation_mlp48.json)的 `compact → packed` 只改变解码 MLP 的存储和读法。三张卡的 `inc24` 与 `inc48` 则比较 `full → packed`，包括停用短输入 Prefill Down。不能把这些相对降幅直接相加。

打包副本与回退标记合计 10,156,460,032 字节，约 9.46 GiB，包含 LM Head。该数仅统计新缓冲。另有原模型、KV Cache、中间结果和运行时开销。三次主计划初始化分别约 76、1341 和 1390 毫秒，含不同的编译缓存状态，不能据此推出统一冷启动时间。

## 为什么又启动新进程复测

我们在 7 号卡上单独切换解码 MLP，六组整次请求的配对中位降幅为 **7.04%–12.37%**。但 3、5 号卡上直接比较两个阶段时，新版有 11 组变慢，降幅范围为 **−6.26% 到 0.61%**。这两张卡的增量测试都排在性能追踪之后，7 号卡则先计时再追踪。

为检查结果能否复现，3、5 号卡分别重新加载模型，在进程首次启动性能追踪之前，用原来的顺序和种子重复两阶段对照。原始测量与复测**均在追踪器关闭时计时**。

| 新进程对照 | 中文问答 | 英文邮件 | 日志 |
|---|---:|---:|---:|
| 3 号卡，生成 24 个词元 | 7.95% | 8.68% | 3.48% |
| 3 号卡，生成 48 个词元 | 9.58% | 9.44% | 4.08% |
| 5 号卡，生成 24 个词元 | 11.01% | 11.23% | 5.12% |
| 5 号卡，生成 48 个词元 | 11.02% | 11.17% | 6.32% |

[这 144 对增量复测](../results/packed/fresh/)中新版每对都更快。重启进程也会改变运行时状态、显存分配、缓存和测试时段。这些记录不能证明差异是 profiler 造成的。

为避免把不同进程状态混在一起，另在两张卡各启一个新进程，用相同的种子和对照再做 [288 对主测和 72 对单词元测试](../results/packed/clean/)，全程不启用 profiler。首次测量时，3 号卡先测主对照再追踪。5 号卡也按此顺序测第二阶段，但在同一进程中已做过第一阶段的追踪。两套主测分别报告，不能挑选各自最好的几组拼成结果。

## 复测与追踪

先按[首页](../README.md)安装依赖和设置模型目录。每次运行生成新的 `runs/` 目录。两阶段的任务清单分别见 [prefill](../results/prefill/jobs.json) 与 [packed](../results/packed/jobs.json)。按需更换设备，避免与其他任务争用。

```bash
bash benchmark.sh prefill main cuda
bash benchmark.sh packed replica cuda
bash benchmark.sh packed ablation cuda
bash benchmark.sh fresh main cuda
bash benchmark.sh clean main cuda
python results/table.py results/prefill
python results/table.py results/packed
python results/table.py results/packed/fresh
python results/table.py results/packed/clean
python results/test_evidence.py
python -m unittest discover -s tests -v
```

`main` 和 `replica` 使用不同的种子和测试顺序，分别在两张卡上运行。`fresh` 只比较两阶段，`clean` 只比较原生和新版。`prefill` 和 `packed` 运行包含正确性检查及追踪的整套任务。复算器用本次保存的设备、版本、提示和样本清单核验仓库记录。新机器运行后，可以将脚本打印的目录传给 `python results/table.py` 查看自己的结果。

以下是各项微测和离线检查的独立入口。输出文件需要事先不存在。

```bash
mkdir -p runs
python results/prefill/gate9bench.py runs/gate.json
python results/prefill/down9bench.py runs/down.json
python results/prefill/head9.py runs/head.json
python results/packed/tune.py --model "$QWEN7" --backend cuda --out runs/tune.json
python results/prefill/hipcheck.py runs/hip.json
python results/prefill/hipcheck.py --packed runs/hip-packed.json
```

独立的 8 词元追踪只覆盖中文和日志。预填充 1 次，随后解码 7 次。新版每个请求应出现 28 次联合预填充、196 次打包 Gate-Up、196 次打包 Down、196 次原版注意力输出投影、8 次 LM Head 与 8 次合并选词。复算器同时检查运行时没有图回放。

5 号卡在常驻进程中有部分 GPU 事件缺失，计数检查未通过。[第一阶段 3 份](../results/prefill/incomplete/)及[第二阶段 2 份](../results/packed/incomplete/)失败记录单独保留。其中包括在追踪前后各等 250 毫秒的尝试，等待也没有解决问题。最终在新进程跑完增量复测后，按原始任务清单补采两阶段追踪，逐项通过计数检查。补采只替换追踪文件，所有计时数据都来自独立请求。下面命令可复现曾尝试过的带等待版本。

```bash
python results/retrace.py --model "$QWEN7" --backend cuda --out runs/new-trace --stage prefill --prefix main
```

[单元测试日志](../results/tests.txt)保留了设备管理库的警告。筛卡由 nvidia-smi 单独完成。HIP 离线编译检查覆盖 gfx942、gfx950、gfx1100 和 gfx1201，只核对能否生成目标代码。AMD 设备上的数值一致性、占用和延迟需要另外实测。
