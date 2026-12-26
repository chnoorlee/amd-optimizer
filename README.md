# AMD Optimizer

**让大模型少占显存、少等一会儿，同时逐词检查它的回答有没有变。**

我们用 Triton 编写 GPU 算子，把它们放进真实的 Qwen2.5-7B-Instruct 里测试。比如让模型读完 140 行日志，找出哪一分钟出错最多。[这一轮测试](results/mma13/native/main_24a.json)里，从读入问题到生成 24 个词元，原生算子用了 **1066 毫秒**，整套自研算子用了 **647 毫秒**。这里取 12 次请求的中位数。词元是模型读写文字的单位，可能是一个汉字，也可能是一个词的一部分。

**v13 的主要进展是节省显存。** 相比 [v12](docs/v12.md)，单模型常驻少用 **280 MiB**，请求峰值少用 **281 MiB**。代价是同卡比较的 9 个场景都变慢了。关心响应速度时建议保留 v12，显存紧张时可以试 v13。两版都可单独运行。

项目面向 AMD 和 NVIDIA。下文实测来自 **NVIDIA RTX 4090**。新增路径通过了 [80 项 AMD 离线编译检查](results/mma13/hip13.json)，AMD 真机的性能和正确性仍待验证。

## 这次省在哪里

大模型读题时要反复做矩阵乘法。权重就是这些矩阵里的数字。常见的一组 8 个 BF16 数有一些相同的比特，省下这些重复信息，可以把 16 字节装进 13 字节。碰到不符合条件的行，就保留原始数据。运行前逐位核对，避免因为压缩改变模型。

- **让多个词元共用解开的权重。** [新的排布](amd_optimizer/layout13.py)按矩阵乘法取数的顺序组织数据。读 2033 个词元时，前馈网络沿输入长度从 16 个分块减到 8 个。我们还[试了整段只分一块](docs/mma13.md)，中间结果太多，反而更慢。整模实验用每块 256 个词元的版本。
- **把注意力层的权重也压起来。** 28 层的 [112 个投影矩阵](amd_optimizer/attention13.py)从 **1568 MiB 降到 1275.31 MiB**，少了 **18.67%**。逐词写答案时直接读压缩数据。读题时仍需逐层临时展开，共 56 次。这也是下一步要解决的问题。

| 单模型 | 常驻显存 | 请求分配峰值 |
|---|---:|---:|
| [原生模型](results/lean11/budget/stock.json) | 14.23 GiB | 14.62 GiB |
| [v12](results/direct12/native/main_direct_memory.json) | 11.85 GiB | 12.15 GiB |
| [v13](results/mma13/native/main_mma_memory.json) | **11.57 GiB** | **11.88 GiB** |

表中是 PyTorch 为张量分配的显存，前两行来自此前记录。权重字节数和分配器统计的节省量会有差别。v13 加载时分配峰值仍为 15.56 GiB，分配器最多保留 16.65 GiB。测试卡报告约 47.4 GiB 显存，普通 16 GiB 卡能否完成加载仍待验证。

## 从提问到拿到回答，能快多少

下面用同一套生成流程比较原生算子和整套自研算子，包括以前做的解码、注意力和词表投影优化。正数表示等待时间缩短，负数表示变慢。每格列出各轮配对降幅中位数的范围。

| 固定输入 | 生成 1 个词元 | 生成 24 个词元 | 生成 48 个词元 |
|---|---:|---:|---:|
| 中文问答，52 词元 | −12.42% 至 −10.32% | 53.08% 至 53.38% | 54.71% 至 55.34% |
| 英文邮件，64 词元 | −11.86% 至 −9.61% | 52.90% 至 53.16% | 54.89% 至 54.96% |
| 日志排错，2033 词元 | −28.42% 至 −28.17% | 38.61% 至 39.28% | 46.23% 至 46.45% |

生成 24 或 48 个词元时，两张卡各测两轮，**288 对请求全部快于原生算子，达到稳定降低 60% 的有 0/24 组**。只生成一个词元时，两张卡各测一轮，72 对全部变慢。写得越短，读题的时间在总耗时里占比越高。

另外在同一张卡上直接比较 v12 和 v13，单独回答这次改动带来了什么。

| v13 相对 v12 的耗时降幅 | 生成 1 个词元 | 生成 24 个词元 | 生成 48 个词元 |
|---|---:|---:|---:|
| 中文问答 | −18.18% | −8.70% | −7.49% |
| 英文邮件 | −17.65% | −8.50% | −7.88% |
| 日志排错 | −7.35% | −7.11% | −6.88% |

**怎么比才公平？** 双方都跑单条请求、BF16、动态 KV 缓存和贪心生成。计时从应用聊天模板、分词开始，到转回文字并同步 GPU 结束。原生对照 `lean_dispatch` 保持相同调用结构。没有图回放、调度优化或有损量化。模型加载、权重转换、编译预热和正确性核对单独进行。

**回答变了吗？** 以上 468 对请求的词元编号和文本全部一致。另用未经改动的 Transformers 做了 30 项检查，覆盖 9 条不同提示。逐步比较全部 152064 个候选的原始分数，最大绝对误差为 0，字节摘要一致。结果限于已测权重、输入、生成长度和环境。

[逐轮耗时与 95% 区间](docs/timings13.md) · [算子和实验细节](docs/mma13.md) · [原始数据](results/mma13/) · [测试日志](results/mma13/tests.txt)

## 不用显卡也能复算

用 Python 3.10 或更高版本。第一条 Python 命令核对请求、输出记录和达标组数，第二条检查启动负载、首层计时和 AMD 离线编译记录。

```bash
git clone https://github.com/chnoorlee/amd-optimizer.git
cd amd-optimizer
python -S results/mma13/verify.py --direct results/mma13/direct --require-profile --details
python -S results/mma13/check_extra.py
```

## 在自己的显卡上跑

准备 Linux、匹配显卡的 PyTorch 与 Triton，以及完整的 Qwen2.5-7B-Instruct 本地目录。仓库不含模型权重。实测用 PyTorch 2.8.0+cu128、Triton 3.4.0 和 Transformers 5.27.1。换环境后请先复查输出。

```bash
python -m pip install -e '.[eager]'
export QWEN7=/absolute/path/to/Qwen2.5-7B-Instruct
export CARD=0
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$CARD" --query-gpu=uuid --format=csv,noheader)

# 单模型显存测试
bash benchmark.sh mma-memory main cuda

# 计时需要同一张卡放下两个模型
bash benchmark.sh mma main cuda
bash benchmark.sh mma replica cuda
bash benchmark.sh vs-direct main cuda
```

每次运行都会在 `runs/` 下新建目录。`vs-direct` 比较 v12 和 v13。要单独跑 v12，用 `bash benchmark.sh direct main cuda`。无参数启动仍沿用 v10。在单独的 ROCm 环境里可试用 `CARD=0 ROCR_VISIBLE_DEVICES=0 bash benchmark.sh mma-memory main rocm`。
