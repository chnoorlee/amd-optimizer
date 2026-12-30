# 多轮对话能少算多少，还能答得一样吗？

模型读完一句话，会为每层保存一组键和值，合称 **KV 缓存**。下一轮对话有两个省资源的机会。等用户打字时，可以把缓存存得更紧凑。用户发来新消息时，可以试着只读新内容。这两件事需要分别验证。

我们用 **Qwen2.5-7B-Instruct 原始 BF16 权重**做了单线程 CPU 对照。压缩后再还原，三组缓存全部逐位一致。直接沿用上一轮的三个位置时，八对测试全部未通过，四对连文字都变了。只保留第一个位置并对齐注意力计算形状后，两例均逐位一致，耗时待测。**默认推理路径保持不变。**

## 等待下一轮时，缓存能存得更小

[打包器](../../amd_optimizer/kvcache_pack.py)保留每个数的符号和尾数。对常见的 15 个连续指数，用半个字节记录相对位置。超出范围的指数另存原值。如果打包不能减少字节数，就保存原始位串。测试覆盖 BF16 的全部 65,536 种位型。

下表来自[三次独立回读](evidence/pack-cpu/pack.json)，单位为字节。打包后大小已包含每组的 56 字节指数基值和例外值。

| 已读词元 | 原始 KV | 打包后 | 其中例外值 | 节省 | 打包期间观测峰值 | 还原期间观测峰值 |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 172,032 | 129,392 | 312 | 24.79% | 187,904 | 188,167 |
| 4 | 229,376 | 172,435 | 347 | 24.82% | 249,856 | 250,887 |
| 7 | 401,408 | 301,536 | 424 | 24.88% | 435,712 | 439,047 |

每组有 28 层，每层各有一份 K 和 V。还原后 **168/168** 个张量的原始字节摘要相同。每组再生成一步，完整预测分数、缓存和词元都与**同样分段**的未压缩对照相同。长度 3 的对照是先读 3 个再读 1 个，长度 4 和 7 的对照是整段读完再生成下一步。

三组张量存储合计从 802,816 降到 603,363 字节。每组另计 Python 容器和对象的浅层大小后，开销从 5,048 增至 16,696 字节，合计净省 164,509 字节。三个例子独立运行。峰值按 PyTorch 算子边界能看到的存活张量存储去重，未覆盖算子内部工作区、模型权重或进程总内存。**两种转换的峰值都比原始缓存大**，节省只发生在存放期间。未测试长上下文、编解码耗时或 GPU 显存。

## 直接沿用整段历史，为什么没有启用

上一轮输入“中国的首都是”，模型接出“北京”。此时缓存里只有输入的三个词元。下一轮分别读入“北京”和“北京，请继续。”，再让模型各生成两个词元。一次整段重读，另一次保留三个旧位置，只处理新内容。使用原始词元序列，无聊天模板。

| 追加内容 | 整段重读的输出 | 复用的输出 | 严格通过 |
|---|---|---|---:|
| 北京 | `，北京` | `，那么` | 0/4 |
| 北京，请继续。 | ` 中国的` | ` 中国的` | 0/4 |

每一步都比较词元 ID、解码文本、全部 152,064 个预测分数和 28 层 KV。浮点张量按 BF16 原始字节计算 SHA-256，不设数值容差。主计时试验在结束后按步截取只追加的缓存，额外的[交叉对照](evidence/cross-cpu/cross.json)逐步现场取摘要。八对的第一步预测分数都有差异，最早发现不同的缓存是第 2 层的 K。即使文字相同也回退到整段结果。

[首层回放](evidence/layer-cpu/native.json)设置了 12 个观测点。输入归一化结果及 Q、K、V 投影相同，最早可见的差异在注意力结果进入输出投影之前。保持分段方式不变，只在原生动态缓存和自研预分配缓存之间切换，四组比较均一致。仅用原生缓存也能复现整段与分段的差异。这缩小了排查范围，仍不能确定唯一原因。

## 只保留第一个位置，能否恢复一致？

[新对照](evidence/aligned-cpu/aligned.json)只保留第一个历史位置的 KV，打包后为 43,200 字节。另两个历史位置和所有新内容都重算。两种做法各跑两个例子，每例生成两个词元，分别与原生整段结果比较。

| 做法 | 两个词元和文字相同 | 逐步预测分数及所有层 KV 也相同 |
|---|---:|---:|
| 直接用原生接口接着读 | 2/2 | 0/2 |
| 补齐查询行，保持方形因果注意力 | 2/2 | 2/2 |

整段读取时，每个位置都有一行查询。复用第一个位置后，查询少了一行，键和值的行数却没变。[实验实现](aligned_check.py)在每层最前面补一行全零查询，让注意力的输入形状和整段相同。它不增加键和值，每个真实位置仍只能看到自己和之前的内容。占位行的结果在输出投影前丢弃。

这次也改用了手写的逐层前向，所以不能单独把一致性归因于补行。只在这两个短例上核对过数值，未计时。下一步需要验证更长前缀能安全保留多少位置，并把压缩、还原和重算时间都计入请求。

## 如何读耗时

以下是[真实 7B 报告](evidence/qwen7b-cpu/report.json)的中位数，每格两对，交换先后顺序。箭头左边是整段，右边是**被拒绝的候选**。两种设置分别使用 Transformers 默认行为和 `TRANSFORMERS_SDPA_FORCE_GQA=1`，后者尝试让带掩码的注意力保留较少的 KV 头。它在[微型模型](evidence/tiny-cpu/report.json)的命中测试中从 2/4 提高到 4/4，在 7B 上仍为 0/4。

| 追加词元 | 注意力设置 | 到首个词元 ID，毫秒 | 生成两个词元的总耗时，毫秒 | 两边结束时各自的 KV |
|---:|---|---:|---:|---:|
| 1 | 默认 | 4,711 → 2,401 | 7,462 → 4,177 | 280 KiB |
| 1 | 保留 KV 头 | 4,915 → 2,462 | 7,264 → 4,727 | 280 KiB |
| 4 | 默认 | 7,568 → 5,505 | 10,740 → 7,725 | 448 KiB |
| 4 | 保留 KV 头 | 7,890 → 6,104 | 11,471 → 8,824 | 448 KiB |

从本轮已有输入 ID 开始，包含前缀判定、输入张量准备、模型执行和选词。未计分词、上一轮建缓存、核验、回退、传输和文本解码。候选更早选出第一个词元，但未通过一致性检查，不能作为可用的首词加速。缓存复用改变了计算量，属于系统优化。这组测试未用图回放，也没有调度或纯算子提速结论。当前测试机的 P40 不支持原生 BF16，本轮没有 GPU 计时或显存数据，无法验证全场景端到端延迟降低 60% 的目标。

## 不加载模型，复算公开结果

在仓库根目录运行。第一条命令只需 Python 标准库，校验六组文件清单、来源关联、逐步差异和存储统计。公开数据隐藏了 CPU 型号，相应文件摘要已更新。复算依赖保留的张量摘要，原始权重和浮点张量未随仓库分发。

```bash
python -S -m tools.kvcache.check_evidence
D=tools/kvcache/evidence/qwen7b-cpu
python -S -m tools.kvcache.turn_report "$D/native.json" "$D/compact.json" --require-7b --require-exact
```

预期第一条退出 0，表示记录相互吻合。最后一条退出 1，表示复用未通过严格检查。去掉 `--require-exact` 可以正常导出包含失败记录的报告。

## 重新运行单线程 CPU 对照

记录环境为 Linux、Python 3.12.3、PyTorch 2.8.0+cpu、Transformers 5.27.1、NumPy 2.6.0、safetensors 0.8.0 和 tokenizers 0.23.3。准备好离线 Qwen2.5-7B-Instruct 的四片原始权重、索引、配置和分词文件。将 `QWEN7` 设为其目录。[运行器](turn_bench.py)校验模型和分词文件，禁止远程代码。不同执行环境的 BF16 结果可能不同。

```bash
set -eu
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m unittest discover -s tests -p 'test_kvcache*.py'
D=$(mktemp -d)
for mode in native compact; do
  python -m tools.kvcache.turn_bench --device cpu --model "$QWEN7" --mode "$mode" --hits-only --out "$D/$mode.json"
done
python -S -m tools.kvcache.turn_report "$D/native.json" "$D/compact.json" --require-7b > "$D/report.json"
for mode in native compact; do
  python -m tools.kvcache.first_layer --model "$QWEN7" --raw "$D/$mode.json" --out "$D/layer-$mode.json"
done
for step in cross pack aligned; do
  python -m "tools.kvcache.${step}_check" --model "$QWEN7" --evidence "$D" --out "$D/$step.json"
done
echo "$D"
```

只想使用微型模型时，另建空目录，运行两次 `turn_bench`，去掉 `--model "$QWEN7"` 和 `--hits-only`。再运行 `turn_report`，去掉 `--require-7b`。后续首层、交叉、压缩和注意力形状对照需要真实权重。
