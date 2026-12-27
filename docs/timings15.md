# v15 在 Qwen2.5-7B-Instruct 上的逐轮端到端计时

[首页](../README.md) · [方法和显存](register15.md) · [复算程序](../results/register15/verify.py)

每行 12 对请求，双方各先运行 6 次。耗时一栏取各自的中位数。降幅一栏先对每对计算 `100 × (1 − v15 耗时 / 对照耗时)`，再取中位数。两列耗时的比值与配对降幅可能不同，甚至方向相反。负数表示 v15 较慢。95% 区间来自本轮 5000 次配对重采样。胜出指 v15 更快的次数，最后两列按谁先跑分别计算降幅。点轮次可读完整记录。

原生对照的 main 和 replica 分别用 0、1 号卡。版本对照的 inc 和 repeat 分别用 3、4 号卡对比 v12，用 4、5 号卡对比 v14。版本复测在看到首轮波动后追加，反转了三种生成长度的测试次序，重新打乱每对的先后。每对都在同一张卡上完成。不同卡和不同轮次的绝对时间不宜直接相减。

## 对照原生算子，生成 24 个词元

12 / 12 组通过稳定正收益检查。0 组通过 60% 检查。

| 任务 | 生成 | 轮次 | 对照 ms | v15 ms | 降幅 | 95% 区间 | 胜出 | 对照先 | 新版先 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 中文问答 | 24 | [main_24a](../results/register15/native/main_24a.json) | 1302.66 | 600.10 | 51.05% | [47.92%, 53.07%] | 12/12 | 51.84% | 50.01% |
| 中文问答 | 24 | [main_24b](../results/register15/native/main_24b.json) | 947.67 | 477.90 | 48.16% | [47.43%, 49.67%] | 12/12 | 48.32% | 47.95% |
| 中文问答 | 24 | [replica_24a](../results/register15/native/replica_24a.json) | 1208.76 | 607.86 | 49.71% | [46.67%, 53.12%] | 12/12 | 49.34% | 53.12% |
| 中文问答 | 24 | [replica_24b](../results/register15/native/replica_24b.json) | 979.44 | 479.62 | 50.32% | [48.19%, 52.12%] | 12/12 | 50.24% | 50.34% |
| 英文邮件 | 24 | [main_24a](../results/register15/native/main_24a.json) | 1209.57 | 601.90 | 46.22% | [44.72%, 54.16%] | 12/12 | 47.23% | 46.22% |
| 英文邮件 | 24 | [main_24b](../results/register15/native/main_24b.json) | 952.59 | 476.21 | 49.20% | [47.57%, 50.21%] | 12/12 | 50.02% | 48.51% |
| 英文邮件 | 24 | [replica_24a](../results/register15/native/replica_24a.json) | 1119.89 | 544.87 | 51.53% | [48.69%, 55.02%] | 12/12 | 50.79% | 51.53% |
| 英文邮件 | 24 | [replica_24b](../results/register15/native/replica_24b.json) | 1027.42 | 513.65 | 47.98% | [45.94%, 50.84%] | 12/12 | 49.91% | 46.43% |
| 日志排错 | 24 | [main_24a](../results/register15/native/main_24a.json) | 1304.01 | 789.47 | 38.85% | [37.17%, 41.78%] | 12/12 | 39.06% | 38.59% |
| 日志排错 | 24 | [main_24b](../results/register15/native/main_24b.json) | 1182.73 | 746.28 | 37.18% | [36.30%, 39.95%] | 12/12 | 37.18% | 37.35% |
| 日志排错 | 24 | [replica_24a](../results/register15/native/replica_24a.json) | 1217.60 | 754.07 | 37.47% | [36.60%, 39.62%] | 12/12 | 38.39% | 37.47% |
| 日志排错 | 24 | [replica_24b](../results/register15/native/replica_24b.json) | 1309.31 | 822.18 | 37.83% | [35.59%, 46.16%] | 12/12 | 42.17% | 37.52% |

## 对照原生算子，生成 48 个词元

12 / 12 组通过稳定正收益检查。0 组通过 60% 检查。

| 任务 | 生成 | 轮次 | 对照 ms | v15 ms | 降幅 | 95% 区间 | 胜出 | 对照先 | 新版先 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 中文问答 | 48 | [main_48a](../results/register15/native/main_48a.json) | 2100.67 | 1045.35 | 51.91% | [49.00%, 54.00%] | 12/12 | 51.91% | 51.36% |
| 中文问答 | 48 | [main_48b](../results/register15/native/main_48b.json) | 2417.84 | 1165.08 | 51.43% | [45.11%, 53.54%] | 12/12 | 49.20% | 51.43% |
| 中文问答 | 48 | [replica_48a](../results/register15/native/replica_48a.json) | 2646.22 | 1329.74 | 49.47% | [48.35%, 50.27%] | 12/12 | 49.33% | 49.47% |
| 中文问答 | 48 | [replica_48b](../results/register15/native/replica_48b.json) | 2425.20 | 1201.92 | 53.69% | [50.67%, 57.38%] | 12/12 | 52.85% | 54.56% |
| 英文邮件 | 48 | [main_48a](../results/register15/native/main_48a.json) | 2133.77 | 1028.01 | 51.32% | [48.13%, 53.14%] | 12/12 | 52.05% | 51.17% |
| 英文邮件 | 48 | [main_48b](../results/register15/native/main_48b.json) | 2637.76 | 1079.04 | 56.77% | [44.90%, 59.35%] | 12/12 | 56.77% | 54.99% |
| 英文邮件 | 48 | [replica_48a](../results/register15/native/replica_48a.json) | 2236.13 | 1087.28 | 53.04% | [50.16%, 54.33%] | 12/12 | 53.47% | 51.38% |
| 英文邮件 | 48 | [replica_48b](../results/register15/native/replica_48b.json) | 2023.02 | 1030.67 | 49.85% | [46.52%, 51.21%] | 12/12 | 50.54% | 46.52% |
| 日志排错 | 48 | [main_48a](../results/register15/native/main_48a.json) | 2507.90 | 1336.20 | 47.41% | [42.89%, 49.54%] | 12/12 | 48.32% | 45.52% |
| 日志排错 | 48 | [main_48b](../results/register15/native/main_48b.json) | 2466.44 | 1358.48 | 46.16% | [42.21%, 51.23%] | 12/12 | 49.02% | 42.21% |
| 日志排错 | 48 | [replica_48a](../results/register15/native/replica_48a.json) | 2647.58 | 1442.73 | 46.30% | [38.92%, 48.68%] | 12/12 | 47.42% | 45.39% |
| 日志排错 | 48 | [replica_48b](../results/register15/native/replica_48b.json) | 2282.98 | 1229.75 | 44.84% | [43.42%, 46.51%] | 12/12 | 43.72% | 45.81% |

## 对照原生算子，只生成一个词元

0 / 6 组通过稳定正收益检查。0 组通过 60% 检查。

| 任务 | 生成 | 轮次 | 对照 ms | v15 ms | 降幅 | 95% 区间 | 胜出 | 对照先 | 新版先 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 中文问答 | 1 | [main_first](../results/register15/native/main_first.json) | 50.15 | 49.41 | 0.90% | [−0.03%, 3.05%] | 9/12 | 1.67% | 0.55% |
| 中文问答 | 1 | [replica_first](../results/register15/native/replica_first.json) | 56.55 | 56.94 | 0.71% | [−2.54%, 4.91%] | 9/12 | 2.42% | 0.45% |
| 英文邮件 | 1 | [main_first](../results/register15/native/main_first.json) | 51.76 | 50.23 | 1.75% | [−0.34%, 3.22%] | 8/12 | 1.75% | 1.65% |
| 英文邮件 | 1 | [replica_first](../results/register15/native/replica_first.json) | 60.28 | 60.66 | 1.00% | [−5.38%, 5.26%] | 7/12 | −0.56% | 2.13% |
| 日志排错 | 1 | [main_first](../results/register15/native/main_first.json) | 253.74 | 288.39 | −13.65% | [−14.61%, −12.46%] | 1/12 | −13.77% | −13.65% |
| 日志排错 | 1 | [replica_first](../results/register15/native/replica_first.json) | 259.96 | 293.53 | −13.72% | [−14.65%, −12.56%] | 0/12 | −13.85% | −13.50% |

## 对照 v12，原始注意力权重常驻

0 / 18 组通过稳定正收益检查。版本对照单独统计。

| 任务 | 生成 | 轮次 | 对照 ms | v15 ms | 降幅 | 95% 区间 | 胜出 | 对照先 | 新版先 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 中文问答 | 1 | [main_inc1](../results/register15/direct/main_inc1.json) | 109.57 | 101.77 | 2.51% | [−3.43%, 8.00%] | 8/12 | 5.27% | 1.35% |
| 中文问答 | 1 | [main_repeat1](../results/register15/direct/main_repeat1.json) | 54.38 | 54.99 | −0.71% | [−1.88%, 1.26%] | 3/12 | −1.00% | −0.71% |
| 中文问答 | 24 | [main_inc24](../results/register15/direct/main_inc24.json) | 727.25 | 793.12 | −2.06% | [−14.50%, 5.68%] | 6/12 | 3.44% | −5.44% |
| 中文问答 | 24 | [main_repeat24](../results/register15/direct/main_repeat24.json) | 474.04 | 474.00 | 0.09% | [−0.77%, 1.26%] | 6/12 | 0.09% | 0.20% |
| 中文问答 | 48 | [main_inc48](../results/register15/direct/main_inc48.json) | 1556.42 | 1399.15 | −2.07% | [−6.51%, 8.67%] | 5/12 | −0.49% | −2.07% |
| 中文问答 | 48 | [main_repeat48](../results/register15/direct/main_repeat48.json) | 941.65 | 934.49 | 1.04% | [−0.86%, 1.70%] | 8/12 | 1.32% | 0.15% |
| 英文邮件 | 1 | [main_inc1](../results/register15/direct/main_inc1.json) | 94.17 | 94.43 | 5.03% | [−2.85%, 6.43%] | 8/12 | 5.41% | 1.74% |
| 英文邮件 | 1 | [main_repeat1](../results/register15/direct/main_repeat1.json) | 50.01 | 50.99 | −0.90% | [−2.64%, 0.18%] | 3/12 | −1.14% | 0.04% |
| 英文邮件 | 24 | [main_inc24](../results/register15/direct/main_inc24.json) | 639.64 | 614.76 | 0.06% | [−9.24%, 9.09%] | 6/12 | −7.63% | 4.03% |
| 英文邮件 | 24 | [main_repeat24](../results/register15/direct/main_repeat24.json) | 479.12 | 467.71 | 2.04% | [1.48%, 3.21%] | 10/12 | 3.05% | 1.90% |
| 英文邮件 | 48 | [main_inc48](../results/register15/direct/main_inc48.json) | 1179.11 | 1256.51 | −9.78% | [−12.88%, −0.90%] | 3/12 | −12.01% | −7.26% |
| 英文邮件 | 48 | [main_repeat48](../results/register15/direct/main_repeat48.json) | 940.20 | 922.27 | 1.44% | [−0.30%, 2.60%] | 9/12 | 1.43% | 1.52% |
| 日志排错 | 1 | [main_inc1](../results/register15/direct/main_inc1.json) | 300.36 | 293.23 | 2.57% | [1.62%, 3.48%] | 11/12 | 2.07% | 2.91% |
| 日志排错 | 1 | [main_repeat1](../results/register15/direct/main_repeat1.json) | 317.46 | 312.83 | 1.54% | [0.80%, 1.97%] | 11/12 | 1.34% | 1.84% |
| 日志排错 | 24 | [main_inc24](../results/register15/direct/main_inc24.json) | 913.14 | 950.34 | −3.43% | [−8.80%, 8.21%] | 5/12 | −2.13% | −3.43% |
| 日志排错 | 24 | [main_repeat24](../results/register15/direct/main_repeat24.json) | 768.09 | 746.13 | 2.51% | [−0.21%, 4.08%] | 9/12 | 2.46% | 2.62% |
| 日志排错 | 48 | [main_inc48](../results/register15/direct/main_inc48.json) | 1414.96 | 1453.06 | −3.45% | [−7.61%, 3.32%] | 4/12 | −2.53% | −5.68% |
| 日志排错 | 48 | [main_repeat48](../results/register15/direct/main_repeat48.json) | 1226.30 | 1202.82 | 1.77% | [0.05%, 3.48%] | 9/12 | 3.48% | 0.05% |

## 对照 v14，上一版压缩权重算子

0 / 18 组通过稳定正收益检查。版本对照单独统计。

| 任务 | 生成 | 轮次 | 对照 ms | v15 ms | 降幅 | 95% 区间 | 胜出 | 对照先 | 新版先 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 中文问答 | 1 | [main_inc1](../results/register15/register/main_inc1.json) | 72.29 | 71.30 | 0.72% | [−4.07%, 6.08%] | 8/12 | 0.72% | 2.98% |
| 中文问答 | 1 | [main_repeat1](../results/register15/register/main_repeat1.json) | 48.13 | 48.72 | 0.67% | [−1.17%, 1.78%] | 7/12 | 1.37% | −0.40% |
| 中文问答 | 24 | [main_inc24](../results/register15/register/main_inc24.json) | 767.42 | 693.75 | 7.89% | [−2.14%, 11.87%] | 9/12 | 8.29% | 3.83% |
| 中文问答 | 24 | [main_repeat24](../results/register15/register/main_repeat24.json) | 435.79 | 438.89 | 1.08% | [−4.78%, 7.04%] | 8/12 | 0.52% | 3.21% |
| 中文问答 | 48 | [main_inc48](../results/register15/register/main_inc48.json) | 1430.64 | 1367.74 | 4.56% | [−6.66%, 8.89%] | 9/12 | 4.56% | 5.30% |
| 中文问答 | 48 | [main_repeat48](../results/register15/register/main_repeat48.json) | 895.31 | 959.74 | −6.35% | [−11.33%, 1.21%] | 4/12 | −7.87% | −3.35% |
| 英文邮件 | 1 | [main_inc1](../results/register15/register/main_inc1.json) | 63.17 | 65.58 | −3.96% | [−8.36%, 4.66%] | 4/12 | −0.79% | −3.96% |
| 英文邮件 | 1 | [main_repeat1](../results/register15/register/main_repeat1.json) | 49.07 | 49.19 | −0.09% | [−3.93%, 3.36%] | 6/12 | −0.09% | −0.62% |
| 英文邮件 | 24 | [main_inc24](../results/register15/register/main_inc24.json) | 631.72 | 639.79 | 1.22% | [−14.50%, 3.07%] | 7/12 | 3.07% | −9.80% |
| 英文邮件 | 24 | [main_repeat24](../results/register15/register/main_repeat24.json) | 456.07 | 446.60 | 0.78% | [−2.74%, 7.79%] | 7/12 | −2.31% | 3.13% |
| 英文邮件 | 48 | [main_inc48](../results/register15/register/main_inc48.json) | 1201.88 | 1209.43 | −1.98% | [−6.36%, 5.66%] | 4/12 | 2.37% | −3.84% |
| 英文邮件 | 48 | [main_repeat48](../results/register15/register/main_repeat48.json) | 920.10 | 912.66 | 0.02% | [−5.04%, 6.22%] | 6/12 | 2.31% | −5.04% |
| 日志排错 | 1 | [main_inc1](../results/register15/register/main_inc1.json) | 316.65 | 308.31 | 3.26% | [1.86%, 4.03%] | 12/12 | 3.51% | 2.95% |
| 日志排错 | 1 | [main_repeat1](../results/register15/register/main_repeat1.json) | 248.29 | 241.98 | 2.96% | [2.06%, 3.68%] | 12/12 | 2.96% | 2.86% |
| 日志排错 | 24 | [main_inc24](../results/register15/register/main_inc24.json) | 1136.71 | 1121.67 | 3.79% | [−9.02%, 9.54%] | 6/12 | 3.79% | −0.14% |
| 日志排错 | 24 | [main_repeat24](../results/register15/register/main_repeat24.json) | 664.97 | 665.78 | −1.33% | [−8.74%, 3.92%] | 4/12 | 0.97% | −1.33% |
| 日志排错 | 48 | [main_inc48](../results/register15/register/main_inc48.json) | 1487.40 | 1594.57 | −6.69% | [−10.52%, 5.71%] | 4/12 | −6.69% | −6.63% |
| 日志排错 | 48 | [main_repeat48](../results/register15/register/main_repeat48.json) | 1107.62 | 1139.52 | −2.72% | [−7.94%, 3.39%] | 5/12 | 2.32% | −5.04% |
