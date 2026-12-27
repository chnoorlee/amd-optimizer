# AMD Optimizer

**让大模型少占显存、更快回答，同时逐步核对它给出的答案。** 项目用 Triton 编写 GPU 算子，在真实的 Qwen2.5-7B-Instruct 上测整次请求耗时。目标平台包括 AMD 和 NVIDIA，目前的真机结果来自 NVIDIA。

## 最新进展 · v18 减少重复解包，等待 GPU 实测

模型读一段长日志时，不同计算块会把同一批权重解开很多次。[v17](docs/onchip17.md) 让一个块内的两组词元共用权重。[v18 候选](docs/onchip18.md) 把每块处理的词元从 128 个增加到 256 个。读 2033 个词元时，同一组输出列需要的块从 **16 个减到 8 个**。

回答短问题时，v18 尝试缩短等第一个词元的时间。过去每层要把九份中间结果写入显存，随后再读回来相加。现在一个计算块按原顺序算完九段，直接加上残差，只写最终结果。

**目前能确认的是局部计算一致。** 在 Henry 上使用真实 7B 模型权重和合成输入，[36 个前馈层输出块](results/onchip18/interpret18.json)和 [10 个注意力投影区域](results/onchip18/qkv18.json)都与 CPU 参考逐位一致。[CUDA 探测](results/onchip18/probe_end.json)仍报错，v16 的 GPU 补测未完成，v17、v18 的整模型输出、延迟和显存尚待验证。下文保留已有实测，默认入口不变。

## 读一段长日志，要等多久

我们给模型 140 行模拟服务日志，让它找出错误最多的一分钟。相同输入，生成 24 个词元，[v12](docs/v12.md) 用了 **759 毫秒**，v16 用了 **730 毫秒**。这是各自 12 次请求的中位数。逐对比较，v16 每次都更快，耗时降幅中位数为 **3.69%**。词元是模型读写文字的单位，可能是一个汉字，也可能是一个词的一部分。

发一个简短的中文问题，只等模型写出第一个词元，结果就相反了。v16 在 12 对请求中只赢了 3 对。**目前还不能说 v16 在所有场景都稳定快过 v12。相对原生算子稳定降低 60% 的目标也尚未得到验证。**

## v16 改了什么

模型先读题，再逐词写答案。读长题时，GPU 要把上千个词元分成许多块来处理。每块都需要同一批模型权重，过去的做法会把同一批压缩数据反复解开。

v16 一次只解开一小段权重，让多个计算块接着用。用完后，下一段覆盖这块 **32.375 MiB** 的临时空间。Gate-Up 把两路矩阵乘法放在一起做，Down 分段累加，在写回前加上残差。保留原来的舍入顺序，避免改变答案。[算子实现](amd_optimizer/gemm16.py) · [图解、编译数据和取舍](docs/reuse16.md)

## v16 实测结果

使用 NVIDIA GeForce RTX 4090，固定一个请求、BF16 权重和贪心取词。两边都关闭图回放与 `torch.compile`，沿用相同的生成循环和请求调度。**下表比较两个自研版本**，每格是 12 对端到端请求的耗时降幅中位数。正数表示 v16 更快，负数表示更慢。

| 输入 | [生成 1 个词元](results/reuse16/direct/main_inc1.json) | [生成 24 个词元](results/reuse16/direct/main_inc24.json) | 生成 48 个词元 |
|---|---:|---:|---:|
| 中文问答，52 词元 | −1.11% | +2.26% | 缺测 |
| 英文邮件，64 词元 | −0.62% | +2.75% | 缺测 |
| 日志排错，2033 词元 | +3.78% | +3.69% | 缺测 |

- **速度**　只有长日志的两组通过本轮稳定性检查。随后服务器发生 CUDA 故障，未完成独立换卡复测、48 词元计时、v15 速度对照和原生计时。上一轮完整的原生对照见 [v15 报告](docs/v15.md)。
- **显存**　两张卡上的单模型常驻分配均为 **11.575 GiB**，与 v15 一致。请求分配峰值从 v15 的 **11.869 GiB** 降到 **11.861 GiB**。加载转换时仍需 **15.56 GiB** 的分配峰值，分配器保留峰值为 **16.65 GiB**。
- **输出**　72 对计时请求生成的词元编号和文本全部一致。与原版 Transformers 逐步核对词表分数，4 份完整报告共 12 项检查最大绝对误差为 **0**。另有一份中断的报告通过了前 4 项。结论限于已测输入和环境。
- **AMD 进展**　4 种架构的 [120 项 HIP 离线编译](results/reuse16/hip16.json)通过。仍需 AMD 真机验证输出和速度。

[完整数据与局限](docs/reuse16.md) · [原始记录](results/reuse16/) · [启动负载和中断信息](results/reuse16/load.json) · [测试日志](results/reuse16/tests.txt)

## 没有显卡也能核对

用 Python 3.10 或更高版本即可复算本轮已完成的配对计时，检查输出记录、显存差值和归档文件。脚本会明确提示哪些测试还没跑完。

```bash
git clone https://github.com/chnoorlee/amd-optimizer.git
cd amd-optimizer
python -S results/reuse16/partial.py
python -S results/onchip17/verify.py
```

## 在自己的显卡上运行

准备 Linux、与显卡匹配的 PyTorch 和 Triton，以及 Qwen2.5-7B-Instruct 本地目录。仓库不含模型权重。下面以 CUDA 为例。

```bash
python -m pip install -e '.[eager]'
export QWEN7=/absolute/path/to/Qwen2.5-7B-Instruct
export CARD=0
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$CARD" --query-gpu=uuid --format=csv,noheader)

# 先只放一个模型，检查显存
bash benchmark.sh reuse-memory main cuda

# 配对测试需要同一张卡同时放下两个模型
bash benchmark.sh vs-direct16 main cuda
bash benchmark.sh reuse main cuda
```

每次首轮测试会在 `runs/` 下创建新目录。[更多复现命令](docs/reuse16.md#复现实验)涵盖换卡复测、v15 对照和 ROCm 试跑。
