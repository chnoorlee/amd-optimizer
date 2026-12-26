# 7B 长输入和无损权重实验

[项目首页](../README.md) · [所有配对计时](timings11.md) · [原始数据](../results/lean11/) · [上一版](v10.md)

## 读日志，先要做哪些计算

以 140 行合成日志为例。套入聊天模板后，模型一次读入 2033 个词元。每层先用 Gate 和 Up 两组权重把每个词元的 3584 个特征扩展到 18944 个。Gate 经过 SiLU 再乘以 Up，这一步叫 SwiGLU。Down 把 18944 个特征投回 3584 个，再加回进入这段计算前的向量，这一步叫残差相加。

[新版 Gate-Up](../amd_optimizer/long_gate11.py) 让两次投影共用输入分块。一个线程块计算 128 行，Gate 和 Up 各 32 列，两个结果在寄存器内完成激活和相乘。它保留两路独立的 FP32 累加，两路交替处理每组 32 列，并保留参考路径的 BF16 舍入点。这样能避免把两个完整中间矩阵写回显存。2033 行向上分到 2048 行，尾部屏蔽写入。

[新版 Down](../amd_optimizer/long_down11.py) 在一次 GPU 调用中完成矩阵乘法、分段舍入和残差相加。沿 18944 这一维先处理四个 3840，再处理 3584，每段内用两路累加器交替工作。每段合并后舍入到 BF16，完成投影后才加残差。若提前把残差加入 FP32 累加器，舍入顺序就会改变。上述顺序针对本次软件栈和形状验证，其他平台需要重新核对。

这两项新融合都只针对 2033 词元。52、64 词元沿用上一版的 [Gate-Up](../amd_optimizer/qwen_prefill9.py)。其他长度在预填充阶段用常规线性层和已有的 SwiGLU。逐词生成仍使用已有的注意力和 KV 缓存算子。单副本版在预填充时需要还原 MLP 权重，回退形状也会支付这部分成本。

## 单算子快，整次请求能省多少

随机 BF16 数据下，三个输入幅度 0.125、1、8 都检查了逐位一致性，最后一档计时。每种对照做 24 组 GPU 事件测量，三种实现的六种执行顺序各出现四次，每次测量重复执行 Gate-Up 16 次或 Down 20 次。下表按每组的耗时降幅取中位数，负值代表更慢。

| 长输入算子 | 相对原生对照 | 相对上一版融合 | 实验卡 |
|---|---:|---:|---:|
| [Gate-Up 和 SwiGLU](../results/lean11/gate.json) | +6.68% | +0.72% | 3 |
| [Down 和残差](../results/lean11/down.json) | −1.73% | +1.60% | 7 |

Gate-Up 的原生对照使用两次原生矩阵乘法和项目已有的 SwiGLU。Down 的原生对照为原生线性层加残差。Gate-Up 的两个 64×64 配置相对上一版分别慢 [0.20%](../results/lean11/gate_tuning_2stages.json) 和 [0.65%](../results/lean11/gate_tuning_3stages.json)。Down 又试了 [20 个配置](../results/lean11/down_search.json)。初筛选出的 `swap_64_4` 在新权重和输入上独立验证，配对中位数仍比原生慢 0.66%，比本次固定的融合版慢 0.23%。这些试验没有改变主测配置。

在 7 号卡上，保持完整模型、解码算子和权重存放方式相同，分别开关长输入算子。每格对应 [12 对完整请求](../results/lean11/switches/)，从分词直到还原文本。这里用同一份模型，三个对比各自独立计时，百分数不能相加。

| 改动 | 生成 1 个词元 | 24 个 | 48 个 |
|---|---:|---:|---:|
| 只把上一版 Gate-Up 换成新 Gate-Up | +0.83% | +0.28% | +0.18% |
| 新 Gate-Up 下把原生 Down 换成融合 Down | −0.89% | −0.46% | −0.30% |
| 从上一版 Gate-Up 和原生 Down 同时换成两个新算子 | +0.35% | −0.09% | −0.11% |

[独立追踪](../results/lean11/switches/profile.json)中，2033 词元输入、生成 8 个词元时，两个新算子各执行 28 次。Gate-Up 的 GPU 活动时间由 97.68 ms 降至 96.94 ms，新 Down 用了 50.73 ms。两项一起启用时，总 GPU 活动时间从 276.07 ms 变为 276.21 ms。追踪数据仅用于定位开销，不能当作完整请求的延迟或直接从端到端时间中扣除。

## 权重为什么能原样还原

BF16 的每个数占 16 位。这批权重里，大量数字有三个位置的比特相同。[打包代码](../amd_optimizer/packed_mlp.py)保留符号及另外 12 位。8 个数通常从 16 字节变为 13 字节。遇到不满足前提的值，[单副本实现](../amd_optimizer/single11.py)把该计算块的原始行留在单独的表里，用行索引指向它。它不会把特殊值截断或者近似到附近的数。

| 存储区域 | 矩阵数 | 例外行索引数 | 打包、索引及例外表合计字节 |
|---|---:|---:|---:|
| Gate 和 Up | 56 | 119 | 6,182,299,648 |
| Down | 28 | 108 | 3,093,729,282 |
| LM Head | 1 | 120 | 887,089,152 |

Gate 和 Up 共用例外行索引。一对里的任一矩阵出现例外，两边的该行都保留。Down 按 2 行、LM Head 按 8 行保留。85 个原矩阵合计 12,496,404,480 字节，打包后共 10,163,118,082 字节，减少 18.67%。转换时把每个矩阵还原，再以 16 位整数逐位比较。磁盘上的模型保持原样。

[模型转换](../amd_optimizer/plan11.py)只处理独立加载的推理副本。两种配置都移除 LM Head 的原始大矩阵。单副本版还会移除 28 层的 84 个原始 MLP 矩阵，预填充时按层临时还原。解码时直接边读取边解包，不需要还原整层。转换后的模型只能通过专用推理入口使用，不能用于普通 Transformers 前向、训练或导出权重。

[7 号卡追踪](../results/lean11/inc/main_profile.json)中，生成 8 个词元时单副本版实际调用 84 次还原算子。中文提问累计 21.68 ms，日志累计 23.44 ms。这些调用在每次读题时发生，所以只生成一个词元也需要还原全部 84 个矩阵。

## 计时和核对方法

在一台共享服务器上用两张 NVIDIA GeForce RTX 4090 交叉复测。系统报告每张卡约有 47.4 GiB 显存。主测用 5 号卡先跑单副本再跑速度版，3 号卡顺序相反。每个模式用独立进程，最后各自重测 v10 单模型显存。7 号卡另做算子开关实验、单副本与 v10 对照、独立进程显存实验。5 号卡在主测后追加权重还原和速度版对照。

[启动前采样](../results/lean11/load.json)每秒一次，连续四次均满足 GPU 利用率不高于 5%、可用显存至少 45500 MiB、功耗不高于 115 W 才启动。7 号卡在显存实验后未通过这项检查，后一个任务转到 5 号卡。未锁频、未独占设备。启动前的空闲检查无法排除实验中的负载变化。速率比较只在同卡同轮内配对，未把不同卡上的耗时相除。

- 环境用 Python 3.12、PyTorch 2.8.0+cu128、Triton 3.4.0、Transformers 5.27.1、kernels 0.19.3。Qwen2.5-7B-Instruct 使用 BF16、SDPA、动态 KV 缓存。每次只处理一条请求，贪心解码，固定生成长度。无需网络服务。
- [计时器](../amd_optimizer/chat.py)在 GPU 同步后开始。算子绑定、套用聊天模板、分词、传到显卡、完整预填充、逐词解码、取回结果、还原文本、解除绑定和结束同步都计时。单副本的 84 次权重还原也在其中。加载、初始打包、编译、预热、额外的一致性检查和性能追踪在计时外。
- [主对照](../amd_optimizer/bench11.py)的两份同权重模型在同一张卡上同时驻留。原生对照 `lean_dispatch` 在匹配的逐层调用结构中用 PyTorch 算子。双方复用 Transformers 的 `GenerationMixin._sample` 循环。没有图回放、`torch.compile`、跨请求前缀复用或批次调度变化。结果体现整个算子组合在这个调用结构下的效果。
- 每张卡、每个场景做两轮，每轮 12 对，双方各有 6 次先跑，顺序随机。每个模式共 288 对主测，另有 72 对只生成 1 个词元的完整请求。每次计时都核对输入长度、生成的词元编号和最终文字。原始记录保存预热输出和计时匹配标记。
- 在每组预热和单独的原版 Transformers 测试中，核对每一步全部 152064 个候选的 FP32 原始分数、张量形状及 SHA-256 摘要。每个模式每张卡有 3 条主输入 × 3 种输出长度，另有 6 条提示各生成 64 个词元。两张卡共 30 项原版对照，最大绝对误差为 0。额外输入最长 3829 词元，走长序列新内核的仍只有 2033 词元。
- [统计代码](../amd_optimizer/paired.py)先为每对求 `100 × (原生耗时 − 新版耗时) / 原生耗时`，再取中位数。按整对重采样 5000 次得到组内 95% 区间。它不覆盖跨机器差异或系统负载的相关性。严格通过要求输出一致、稳定性检查通过，且配对降幅中位数、两边耗时中位数计算出的降幅、区间下界及两种先后顺序各自的降幅中位数全部达到 60%。一个场景的四组都通过才算稳定达标。

### 离目标还差多少

按 [5 号卡速度版首轮](../results/lean11/fast/main_24a.json)的耗时中位数估算。中文问答生成 24 个词元从 884.30 ms 到 374.34 ms。要把等待时间缩短 60%，需降至 353.72 ms，还差约 21 ms。相同生成长度下日志排错从 1048.76 ms 到 535.29 ms，需降至 419.50 ms，还差约 116 ms。这里只算了中位数预算，真正通过还要满足区间和顺序要求。

长输入的差距比这次两个融合算子的增量大得多。下一步优先验证直接按矩阵块解包并送入乘法，检查它能否避免整层权重还原，再复测从第一个词元到完整答案的耗时。

## 怎么读显存数据

单位为 GiB。常驻列取模型准备完、尚未发出首个请求时 PyTorch 已分配的显存。加载峰值包含了加载原模型、打包和逐位核对。每个请求先预热，再清理空闲缓存、重置峰值，取三条提示分别生成 1、24、48 个词元共 9 次请求中的最大值。预留列包含 PyTorch 缓存分配器保留的空间。驱动上下文、编译过程以及其他进程的显存不在这些张量统计里。

| 单模型配置 | 常驻 | 加载分配峰值 | 加载预留峰值 | 请求分配峰值 | 请求预留峰值 |
|---|---:|---:|---:|---:|---:|
| [原生模型](../results/lean11/budget/stock.json) | 14.23 | 14.23 | 14.35 | 14.62 | 14.80 |
| [v10](../results/lean11/packed11/replica_packed_memory.json) | 23.76 | 23.76 | 24.02 | 24.08 | 24.27 |
| [速度版](../results/lean11/fast/replica_fast_memory.json) | 22.70 | 22.89 | 23.90 | 23.02 | 23.78 |
| [单副本](../results/lean11/single/replica_single_memory.json) | 12.02 | 16.58 | 16.71 | 12.57 | 14.25 |
| [单副本，加载时暂存](../results/lean11/staged.json) | 12.02 | 15.56 | 15.89 | 12.57 | 14.37 |

v10 和两种新版的常规显存测试在 3、5 号卡上分别重跑，均在加载计时对照前测量。单副本相对 v10 的常驻显存减少 11.74 GiB（49.40%），请求分配峰值减少 11.51 GiB（47.81%）。这包括去掉重复存储的收益。另在 7 号卡用两个独立进程先后测[原生模型](../results/lean11/budget/stock.json)和[单副本](../results/lean11/budget/single.json)，后者的常驻显存低 15.50%，请求分配峰值低 14.06%。这两个进程只用来核对显存和输出。

[可选加载器](../amd_optimizer/staged11.py)先装入完整模型。打包时把输入嵌入表暂存到主机内存，回传后按 1024 行分块核对原始位。3 号卡上加载分配峰值又少了 1.02 GiB，代价是主机上要暂存约 1.02 GiB 数据并进行传输。9 个请求的文本、词元和独立复查的原始分数摘要均与原版一致。这项加载实验没有参与延迟比较。没有在 16 或 24 GiB 显卡上验证可运行性。

## 和 v10 直接比较

显存降了多少和速度提升多少需要分别回答。下列结果是独立的[跨版本配对](timings11.md#单副本版与-v10)，使用相同的 3 条提示和两种生成长度，每组 12 对，未混入原生算子的对照。

| 对比 | 6 组中位数的范围 | 解读 |
|---|---:|---|
| 5 号卡速度版相对 v10 | −0.55% 至 +0.03% | 没有稳定加速，6 组中有 4 组的区间包含零 |
| 7 号卡单副本版相对 v10 | −3.81% 至 −1.15% | 6 组中位数都变慢，有 4 组的区间包含零 |

为了在同一张卡上放下两个模型，速度版与 v10 仅共享已逐位核对的只读稠密 MLP 权重，各自持有独立的解码权重。这些计时不能用来推算单模型显存。

在[另一组只切换还原操作的实验](../results/lean11/isolate/restore.json)里，两边都使用同一个速度版模型、同一组算子和原生 Down。只生成 1 个词元时，每次临时还原 84 个矩阵使中文请求多用 20.31%、英文多用 20.40%、日志多用 11.66%。这里对照的是直接读取已有稠密权重的速度版。首页单词元表述用的是原生算子对照，两者的分母不同。

## 怎样重跑

先按照[首页](../README.md)安装依赖、指定本地模型和一张空闲显卡。下面的命令从仓库根目录执行。脚本会拒绝覆盖已有结果，请选新的输出文件或目录。运行 `benchmark.sh` 时会自动限制 CPU 线程并新建结果目录。直接调用 Python 时可沿用以下环境。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
mkdir -p runs
# 一次只有一个模型在显卡上，依次测原版和单副本版
python results/lean11/budget.py stock --model "$QWEN7" --out runs/budget
python results/lean11/budget.py single --model "$QWEN7" --out runs/budget
python -S results/lean11/budget.py compare --out runs/budget

# 只测加载时暂存输入嵌入表的版本，并与仓库里的原始输出核对
python results/lean11/stage.py --model "$QWEN7" --out runs/staged.json

# 同样的 9 个请求测 v10 单模型显存
python -m amd_optimizer.bench11 --model "$QWEN7" --mode packed --suite main \
  --out runs/packed11 --memory-only

# 完整请求的算子开关、权重还原、两种模式分别与 v10 的对照
python results/lean11/ablate.py --model "$QWEN7" --out runs/switches
python results/lean11/isolate.py --model "$QWEN7" --out runs/isolate
python -m amd_optimizer.bench11 --model "$QWEN7" --mode single --suite main \
  --out runs/inc --compare-packed --jobs packed,24,12,11001,inc24 \
  packed,48,12,11020,inc48 packed,8,-2,0,profile

# 长输入单算子、Down 配置搜索和测试
PYTHONPATH=. python results/lean11/gate.py runs/gate.json
PYTHONPATH=. python results/lean11/down.py runs/down.json
PYTHONPATH=. python results/lean11/down_search.py runs/down_search.json
python -m unittest discover -s tests -v
```

`benchmark.sh fast` 会传入 `--native-down`。直接使用 `python -m amd_optimizer.bench11 --mode fast` 时要加上这个选项，才能复现表里的速度版。`main` 与 `replica` 的配对顺序及种子来自[实验清单](../results/packed/jobs.json)。`CARD` 是记录用的卡号，实际选择由可见设备环境变量控制。复算脚本会核对归档的源码、权重、设备、顺序及历史输出。自行重跑时，换卡、换提示或换模型都应单独报告。

### 只复算已发布的数据

用 Python 3.10+ 即可。主计时见[首页命令](../README.md)。以下命令补充检查历史基线、单算子、跨版本对照、显存和测试。

```bash
python -S results/prefill/verify.py
python -S results/packed/verify.py
python -S results/lean11/test_verify.py
python -S results/lean11/details.py
python -S results/lean11/down_search.py --check results/lean11/down_search.json
python -S results/lean11/budget.py compare --out results/lean11/budget
python -S results/lean11/stage.py --out results/lean11/staged.json
```

[测试日志](../results/lean11/tests.txt)记录了主版本 260 项项目测试和 9 项复算测试。可选的暂存加载器在之后单独做了整模型验证。[HIP 离线编译](../results/lean11/hip.json)覆盖 gfx942、gfx950、gfx1100、gfx1201。可配置 `TRITON_HIP_LLD_PATH` 指向兼容的 LLD，再运行 `PYTHONPATH=. python results/lean11/hipcheck.py runs/hip.json`。编译通过仅说明这些内核可生成目标代码，AMD 真机的数值、显存和速度还需实测。
