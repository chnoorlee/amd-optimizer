# 每组请求耗时

[返回首页](../README.md) · [测量方法](prefill.md)

每行包含 12 对固定长度的请求。对照和新版的耗时为各自的中位数，降幅为每对相对降幅的中位数。区间按配对重采样得到，单位也是百分比。胜场表示候选耗时低于对照的次数。降幅为负数表示候选较慢。

- `main` 是 5 号卡，`replica` 是 3 号卡，`ablation` 是负责拆开测量每项改动的 7 号卡。a 和 b 表示同一配置的两次测量。
- `lean_dispatch` 使用原生算子。`full` 是第一阶段版本。`compact` 关闭了第一阶段的预填充 Down 融合。`packed` 还对解码 MLP 做了无损打包。
- 同一列的链接指向那组原始 JSON，里面包含每次计时和每次先跑哪一边。追踪和额外正确性检查没有计入时间。

## 新版与原生算子 · 独立进程复测

复算命令为 `python results/table.py results/packed/clean`。

| 记录 | 卡 | 输入 | 生成 | 对照 | 候选 | 对照 ms | 候选 ms | 降幅 | 95% 区间 | 胜场 |
|---|---|---|---:|---|---|---:|---:|---:|---:|---:|
| [main_24a](../results/packed/clean/main_24a.json) | 5 | 中文 | 24 | lean_dispatch | packed | 853.92 | 361.52 | 57.69% | [57.53, 57.79] | 12/12 |
| [main_24a](../results/packed/clean/main_24a.json) | 5 | 邮件 | 24 | lean_dispatch | packed | 855.70 | 362.47 | 57.63% | [57.58, 57.71] | 12/12 |
| [main_24a](../results/packed/clean/main_24a.json) | 5 | 日志 | 24 | lean_dispatch | packed | 1023.82 | 524.19 | 48.82% | [48.66, 48.93] | 12/12 |
| [main_24b](../results/packed/clean/main_24b.json) | 5 | 中文 | 24 | lean_dispatch | packed | 864.91 | 363.16 | 58.00% | [57.91, 58.12] | 12/12 |
| [main_24b](../results/packed/clean/main_24b.json) | 5 | 邮件 | 24 | lean_dispatch | packed | 864.01 | 363.77 | 57.90% | [57.78, 58.14] | 12/12 |
| [main_24b](../results/packed/clean/main_24b.json) | 5 | 日志 | 24 | lean_dispatch | packed | 1027.74 | 525.23 | 48.82% | [48.75, 49.06] | 12/12 |
| [main_48a](../results/packed/clean/main_48a.json) | 5 | 中文 | 48 | lean_dispatch | packed | 1714.97 | 700.87 | 59.03% | [58.99, 59.25] | 12/12 |
| [main_48a](../results/packed/clean/main_48a.json) | 5 | 邮件 | 48 | lean_dispatch | packed | 1709.16 | 703.33 | 58.85% | [58.81, 58.91] | 12/12 |
| [main_48a](../results/packed/clean/main_48a.json) | 5 | 日志 | 48 | lean_dispatch | packed | 1885.39 | 875.15 | 53.59% | [53.45, 53.68] | 12/12 |
| [main_48b](../results/packed/clean/main_48b.json) | 5 | 中文 | 48 | lean_dispatch | packed | 1710.71 | 699.52 | 59.10% | [59.01, 59.16] | 12/12 |
| [main_48b](../results/packed/clean/main_48b.json) | 5 | 邮件 | 48 | lean_dispatch | packed | 1708.10 | 702.06 | 58.91% | [58.84, 58.98] | 12/12 |
| [main_48b](../results/packed/clean/main_48b.json) | 5 | 日志 | 48 | lean_dispatch | packed | 1890.65 | 876.04 | 53.61% | [53.55, 53.72] | 12/12 |
| [main_first](../results/packed/clean/main_first.json) | 5 | 中文 | 1 | lean_dispatch | packed | 45.05 | 39.62 | 12.05% | [11.73, 12.44] | 12/12 |
| [main_first](../results/packed/clean/main_first.json) | 5 | 邮件 | 1 | lean_dispatch | packed | 45.38 | 40.42 | 12.37% | [10.64, 12.55] | 12/12 |
| [main_first](../results/packed/clean/main_first.json) | 5 | 日志 | 1 | lean_dispatch | packed | 205.38 | 192.88 | 6.20% | [5.78, 6.62] | 12/12 |
| [replica_24a](../results/packed/clean/replica_24a.json) | 3 | 中文 | 24 | lean_dispatch | packed | 1163.05 | 465.00 | 59.97% | [59.85, 60.05] | 12/12 |
| [replica_24a](../results/packed/clean/replica_24a.json) | 3 | 邮件 | 24 | lean_dispatch | packed | 1158.55 | 464.17 | 59.99% | [59.89, 60.07] | 12/12 |
| [replica_24a](../results/packed/clean/replica_24a.json) | 3 | 日志 | 24 | lean_dispatch | packed | 1320.30 | 632.40 | 52.08% | [51.84, 52.26] | 12/12 |
| [replica_24b](../results/packed/clean/replica_24b.json) | 3 | 中文 | 24 | lean_dispatch | packed | 1162.81 | 472.49 | 59.69% | [58.77, 59.84] | 12/12 |
| [replica_24b](../results/packed/clean/replica_24b.json) | 3 | 邮件 | 24 | lean_dispatch | packed | 1159.47 | 465.14 | 59.86% | [59.82, 59.96] | 12/12 |
| [replica_24b](../results/packed/clean/replica_24b.json) | 3 | 日志 | 24 | lean_dispatch | packed | 1315.96 | 629.99 | 52.07% | [51.94, 52.21] | 12/12 |
| [replica_48a](../results/packed/clean/replica_48a.json) | 3 | 中文 | 48 | lean_dispatch | packed | 2301.86 | 895.10 | 61.05% | [60.89, 61.20] | 12/12 |
| [replica_48a](../results/packed/clean/replica_48a.json) | 3 | 邮件 | 48 | lean_dispatch | packed | 2363.51 | 937.20 | 60.36% | [60.15, 60.63] | 12/12 |
| [replica_48a](../results/packed/clean/replica_48a.json) | 3 | 日志 | 48 | lean_dispatch | packed | 2482.03 | 1096.74 | 55.84% | [55.42, 56.03] | 12/12 |
| [replica_48b](../results/packed/clean/replica_48b.json) | 3 | 中文 | 48 | lean_dispatch | packed | 2362.31 | 936.18 | 60.33% | [60.12, 60.73] | 12/12 |
| [replica_48b](../results/packed/clean/replica_48b.json) | 3 | 邮件 | 48 | lean_dispatch | packed | 2302.15 | 898.94 | 60.97% | [60.90, 60.99] | 12/12 |
| [replica_48b](../results/packed/clean/replica_48b.json) | 3 | 日志 | 48 | lean_dispatch | packed | 2478.03 | 1094.55 | 55.88% | [55.81, 55.97] | 12/12 |
| [replica_first](../results/packed/clean/replica_first.json) | 3 | 中文 | 1 | lean_dispatch | packed | 58.46 | 47.69 | 18.44% | [18.35, 18.50] | 12/12 |
| [replica_first](../results/packed/clean/replica_first.json) | 3 | 邮件 | 1 | lean_dispatch | packed | 58.50 | 47.84 | 18.23% | [17.98, 18.39] | 12/12 |
| [replica_first](../results/packed/clean/replica_first.json) | 3 | 日志 | 1 | lean_dispatch | packed | 206.60 | 194.10 | 5.65% | [5.27, 6.17] | 12/12 |

## 新版与第一阶段 · 独立进程复测

复算命令为 `python results/table.py results/packed/fresh`。

| 记录 | 卡 | 输入 | 生成 | 对照 | 候选 | 对照 ms | 候选 ms | 降幅 | 95% 区间 | 胜场 |
|---|---|---|---:|---|---|---:|---:|---:|---:|---:|
| [main_inc24](../results/packed/fresh/main_inc24.json) | 5 | 中文 | 24 | full | packed | 412.88 | 366.77 | 11.01% | [10.78, 11.58] | 12/12 |
| [main_inc24](../results/packed/fresh/main_inc24.json) | 5 | 邮件 | 24 | full | packed | 413.55 | 367.03 | 11.23% | [11.17, 11.41] | 12/12 |
| [main_inc24](../results/packed/fresh/main_inc24.json) | 5 | 日志 | 24 | full | packed | 564.56 | 535.85 | 5.12% | [4.81, 5.21] | 12/12 |
| [main_inc48](../results/packed/fresh/main_inc48.json) | 5 | 中文 | 48 | full | packed | 802.09 | 713.81 | 11.02% | [10.89, 11.13] | 12/12 |
| [main_inc48](../results/packed/fresh/main_inc48.json) | 5 | 邮件 | 48 | full | packed | 803.57 | 714.10 | 11.17% | [10.91, 11.27] | 12/12 |
| [main_inc48](../results/packed/fresh/main_inc48.json) | 5 | 日志 | 48 | full | packed | 960.53 | 900.71 | 6.32% | [6.18, 6.35] | 12/12 |
| [replica_inc24](../results/packed/fresh/replica_inc24.json) | 3 | 中文 | 24 | full | packed | 415.85 | 382.45 | 7.95% | [7.77, 8.19] | 12/12 |
| [replica_inc24](../results/packed/fresh/replica_inc24.json) | 3 | 邮件 | 24 | full | packed | 416.22 | 380.03 | 8.68% | [8.10, 8.82] | 12/12 |
| [replica_inc24](../results/packed/fresh/replica_inc24.json) | 3 | 日志 | 24 | full | packed | 569.60 | 549.85 | 3.48% | [3.32, 3.57] | 12/12 |
| [replica_inc48](../results/packed/fresh/replica_inc48.json) | 3 | 中文 | 48 | full | packed | 804.37 | 727.76 | 9.58% | [9.48, 10.04] | 12/12 |
| [replica_inc48](../results/packed/fresh/replica_inc48.json) | 3 | 邮件 | 48 | full | packed | 806.84 | 730.75 | 9.44% | [9.23, 9.55] | 12/12 |
| [replica_inc48](../results/packed/fresh/replica_inc48.json) | 3 | 日志 | 48 | full | packed | 962.29 | 922.80 | 4.08% | [3.99, 4.16] | 12/12 |

## 新版 · 首次对照和拆分测试

复算命令为 `python results/table.py results/packed`。

| 记录 | 卡 | 输入 | 生成 | 对照 | 候选 | 对照 ms | 候选 ms | 降幅 | 95% 区间 | 胜场 |
|---|---|---|---:|---|---|---:|---:|---:|---:|---:|
| [ablation_inc24](../results/packed/ablation_inc24.json) | 7 | 中文 | 24 | full | packed | 414.51 | 363.73 | 12.22% | [11.97, 12.41] | 12/12 |
| [ablation_inc24](../results/packed/ablation_inc24.json) | 7 | 邮件 | 24 | full | packed | 415.37 | 363.73 | 12.36% | [12.33, 12.44] | 12/12 |
| [ablation_inc24](../results/packed/ablation_inc24.json) | 7 | 日志 | 24 | full | packed | 574.28 | 534.31 | 6.76% | [6.68, 6.91] | 12/12 |
| [ablation_inc48](../results/packed/ablation_inc48.json) | 7 | 中文 | 48 | full | packed | 804.65 | 704.04 | 12.51% | [12.21, 12.72] | 12/12 |
| [ablation_inc48](../results/packed/ablation_inc48.json) | 7 | 邮件 | 48 | full | packed | 806.41 | 703.36 | 12.77% | [12.69, 12.85] | 12/12 |
| [ablation_inc48](../results/packed/ablation_inc48.json) | 7 | 日志 | 48 | full | packed | 968.82 | 889.19 | 8.22% | [8.15, 8.45] | 12/12 |
| [ablation_mlp24](../results/packed/ablation_mlp24.json) | 7 | 中文 | 24 | compact | packed | 411.88 | 363.97 | 11.57% | [11.34, 11.99] | 12/12 |
| [ablation_mlp24](../results/packed/ablation_mlp24.json) | 7 | 邮件 | 24 | compact | packed | 413.03 | 364.03 | 11.86% | [11.74, 11.89] | 12/12 |
| [ablation_mlp24](../results/packed/ablation_mlp24.json) | 7 | 日志 | 24 | compact | packed | 571.28 | 531.01 | 7.04% | [6.91, 7.10] | 12/12 |
| [ablation_mlp48](../results/packed/ablation_mlp48.json) | 7 | 中文 | 48 | compact | packed | 802.34 | 704.07 | 12.37% | [12.08, 12.67] | 12/12 |
| [ablation_mlp48](../results/packed/ablation_mlp48.json) | 7 | 邮件 | 48 | compact | packed | 804.19 | 704.98 | 12.32% | [12.19, 12.51] | 12/12 |
| [ablation_mlp48](../results/packed/ablation_mlp48.json) | 7 | 日志 | 48 | compact | packed | 968.49 | 889.78 | 8.13% | [7.93, 8.37] | 12/12 |
| [main_24a](../results/packed/main_24a.json) | 5 | 中文 | 24 | lean_dispatch | packed | 1068.76 | 432.16 | 59.61% | [59.25, 59.69] | 12/12 |
| [main_24a](../results/packed/main_24a.json) | 5 | 邮件 | 24 | lean_dispatch | packed | 1061.67 | 429.80 | 59.47% | [59.32, 59.58] | 12/12 |
| [main_24a](../results/packed/main_24a.json) | 5 | 日志 | 24 | lean_dispatch | packed | 1210.76 | 589.95 | 51.23% | [51.12, 51.45] | 12/12 |
| [main_24b](../results/packed/main_24b.json) | 5 | 中文 | 24 | lean_dispatch | packed | 1064.51 | 430.34 | 59.57% | [59.43, 59.68] | 12/12 |
| [main_24b](../results/packed/main_24b.json) | 5 | 邮件 | 24 | lean_dispatch | packed | 1059.23 | 430.38 | 59.33% | [59.20, 59.58] | 12/12 |
| [main_24b](../results/packed/main_24b.json) | 5 | 日志 | 24 | lean_dispatch | packed | 1213.79 | 590.41 | 51.33% | [51.17, 51.54] | 12/12 |
| [main_48a](../results/packed/main_48a.json) | 5 | 中文 | 48 | lean_dispatch | packed | 2100.59 | 830.33 | 60.44% | [60.25, 60.55] | 12/12 |
| [main_48a](../results/packed/main_48a.json) | 5 | 邮件 | 48 | lean_dispatch | packed | 2033.80 | 802.72 | 60.51% | [60.47, 60.56] | 12/12 |
| [main_48a](../results/packed/main_48a.json) | 5 | 日志 | 48 | lean_dispatch | packed | 2204.21 | 985.72 | 55.32% | [55.23, 55.44] | 12/12 |
| [main_48b](../results/packed/main_48b.json) | 5 | 中文 | 48 | lean_dispatch | packed | 2041.90 | 812.58 | 60.21% | [60.07, 60.34] | 12/12 |
| [main_48b](../results/packed/main_48b.json) | 5 | 邮件 | 48 | lean_dispatch | packed | 2057.61 | 808.54 | 60.71% | [60.66, 60.78] | 12/12 |
| [main_48b](../results/packed/main_48b.json) | 5 | 日志 | 48 | lean_dispatch | packed | 2275.06 | 1009.76 | 55.62% | [55.55, 55.78] | 12/12 |
| [main_first](../results/packed/main_first.json) | 5 | 中文 | 1 | lean_dispatch | packed | 54.21 | 45.65 | 16.04% | [15.54, 16.62] | 12/12 |
| [main_first](../results/packed/main_first.json) | 5 | 邮件 | 1 | lean_dispatch | packed | 54.03 | 45.55 | 15.78% | [15.02, 16.01] | 12/12 |
| [main_first](../results/packed/main_first.json) | 5 | 日志 | 1 | lean_dispatch | packed | 204.78 | 192.44 | 6.19% | [5.58, 6.53] | 12/12 |
| [main_inc24](../results/packed/main_inc24.json) | 5 | 中文 | 24 | full | packed | 422.49 | 423.14 | -0.20% | [-0.67, 0.49] | 5/12 |
| [main_inc24](../results/packed/main_inc24.json) | 5 | 邮件 | 24 | full | packed | 423.11 | 420.69 | 0.61% | [0.52, 0.92] | 12/12 |
| [main_inc24](../results/packed/main_inc24.json) | 5 | 日志 | 24 | full | packed | 569.86 | 589.99 | -3.54% | [-4.10, -3.32] | 0/12 |
| [main_inc48](../results/packed/main_inc48.json) | 5 | 中文 | 48 | full | packed | 815.16 | 818.65 | -0.40% | [-0.91, -0.12] | 1/12 |
| [main_inc48](../results/packed/main_inc48.json) | 5 | 邮件 | 48 | full | packed | 817.30 | 831.05 | -1.76% | [-2.68, -0.70] | 1/12 |
| [main_inc48](../results/packed/main_inc48.json) | 5 | 日志 | 48 | full | packed | 968.68 | 1008.89 | -4.21% | [-4.31, -4.06] | 0/12 |
| [replica_24a](../results/packed/replica_24a.json) | 3 | 中文 | 24 | lean_dispatch | packed | 839.03 | 373.20 | 55.69% | [55.38, 55.74] | 12/12 |
| [replica_24a](../results/packed/replica_24a.json) | 3 | 邮件 | 24 | lean_dispatch | packed | 838.56 | 373.30 | 55.54% | [55.42, 55.65] | 12/12 |
| [replica_24a](../results/packed/replica_24a.json) | 3 | 日志 | 24 | lean_dispatch | packed | 1004.88 | 543.59 | 45.87% | [45.80, 46.03] | 12/12 |
| [replica_24b](../results/packed/replica_24b.json) | 3 | 中文 | 24 | lean_dispatch | packed | 844.58 | 373.22 | 55.81% | [55.70, 55.85] | 12/12 |
| [replica_24b](../results/packed/replica_24b.json) | 3 | 邮件 | 24 | lean_dispatch | packed | 844.32 | 374.10 | 55.68% | [55.57, 55.79] | 12/12 |
| [replica_24b](../results/packed/replica_24b.json) | 3 | 日志 | 24 | lean_dispatch | packed | 1006.72 | 542.29 | 46.11% | [45.98, 46.18] | 12/12 |
| [replica_48a](../results/packed/replica_48a.json) | 3 | 中文 | 48 | lean_dispatch | packed | 1607.63 | 701.64 | 56.37% | [56.22, 56.45] | 12/12 |
| [replica_48a](../results/packed/replica_48a.json) | 3 | 邮件 | 48 | lean_dispatch | packed | 1611.72 | 701.94 | 56.43% | [56.36, 56.47] | 12/12 |
| [replica_48a](../results/packed/replica_48a.json) | 3 | 日志 | 48 | lean_dispatch | packed | 1785.67 | 888.68 | 50.22% | [50.11, 50.37] | 12/12 |
| [replica_48b](../results/packed/replica_48b.json) | 3 | 中文 | 48 | lean_dispatch | packed | 1671.38 | 723.45 | 56.72% | [56.65, 56.76] | 12/12 |
| [replica_48b](../results/packed/replica_48b.json) | 3 | 邮件 | 48 | lean_dispatch | packed | 1672.68 | 721.83 | 56.83% | [56.79, 56.89] | 12/12 |
| [replica_48b](../results/packed/replica_48b.json) | 3 | 日志 | 48 | lean_dispatch | packed | 1847.91 | 913.12 | 50.58% | [50.49, 50.63] | 12/12 |
| [replica_first](../results/packed/replica_first.json) | 3 | 中文 | 1 | lean_dispatch | packed | 44.37 | 39.27 | 11.65% | [11.31, 12.02] | 12/12 |
| [replica_first](../results/packed/replica_first.json) | 3 | 邮件 | 1 | lean_dispatch | packed | 44.18 | 39.13 | 11.37% | [11.24, 11.71] | 12/12 |
| [replica_first](../results/packed/replica_first.json) | 3 | 日志 | 1 | lean_dispatch | packed | 206.83 | 193.87 | 6.00% | [5.64, 6.43] | 12/12 |
| [replica_inc24](../results/packed/replica_inc24.json) | 3 | 中文 | 24 | full | packed | 422.69 | 435.06 | -2.83% | [-3.16, -2.64] | 0/12 |
| [replica_inc24](../results/packed/replica_inc24.json) | 3 | 邮件 | 24 | full | packed | 423.49 | 433.57 | -2.39% | [-2.60, -2.24] | 0/12 |
| [replica_inc24](../results/packed/replica_inc24.json) | 3 | 日志 | 24 | full | packed | 572.79 | 602.22 | -5.16% | [-5.30, -5.01] | 0/12 |
| [replica_inc48](../results/packed/replica_inc48.json) | 3 | 中文 | 48 | full | packed | 814.80 | 833.31 | -2.22% | [-2.45, -1.95] | 0/12 |
| [replica_inc48](../results/packed/replica_inc48.json) | 3 | 邮件 | 48 | full | packed | 817.45 | 838.38 | -2.56% | [-2.77, -2.34] | 0/12 |
| [replica_inc48](../results/packed/replica_inc48.json) | 3 | 日志 | 48 | full | packed | 970.74 | 1031.42 | -6.26% | [-6.43, -6.15] | 0/12 |

## 第一阶段 · 首次对照和拆分测试

复算命令为 `python results/table.py results/prefill`。

| 记录 | 卡 | 输入 | 生成 | 对照 | 候选 | 对照 ms | 候选 ms | 降幅 | 95% 区间 | 胜场 |
|---|---|---|---:|---|---|---:|---:|---:|---:|---:|
| [ablation_down](../results/prefill/ablation_down.json) | 7 | 中文 | 24 | gate9 | down9 | 415.73 | 418.60 | -0.58% | [-0.78, -0.49] | 0/12 |
| [ablation_down](../results/prefill/ablation_down.json) | 7 | 邮件 | 24 | gate9 | down9 | 416.74 | 419.55 | -0.61% | [-0.69, -0.54] | 0/12 |
| [ablation_down](../results/prefill/ablation_down.json) | 7 | 日志 | 24 | gate9 | down9 | 575.83 | 576.07 | -0.02% | [-0.24, 0.15] | 6/12 |
| [ablation_forced](../results/prefill/ablation_forced.json) | 7 | 中文 | 24 | full | all9 | 414.28 | 414.27 | -0.01% | [-0.07, 0.06] | 6/12 |
| [ablation_forced](../results/prefill/ablation_forced.json) | 7 | 邮件 | 24 | full | all9 | 415.52 | 415.98 | -0.05% | [-0.14, -0.01] | 2/12 |
| [ablation_forced](../results/prefill/ablation_forced.json) | 7 | 日志 | 24 | full | all9 | 572.53 | 574.03 | -0.27% | [-0.36, -0.16] | 2/12 |
| [ablation_gate](../results/prefill/ablation_gate.json) | 7 | 中文 | 24 | read | gate9 | 415.76 | 415.49 | 0.03% | [-0.04, 0.10] | 7/12 |
| [ablation_gate](../results/prefill/ablation_gate.json) | 7 | 邮件 | 24 | read | gate9 | 417.17 | 417.04 | 0.11% | [0.00, 0.20] | 9/12 |
| [ablation_gate](../results/prefill/ablation_gate.json) | 7 | 日志 | 24 | read | gate9 | 578.42 | 572.05 | 1.13% | [1.02, 1.20] | 12/12 |
| [ablation_head](../results/prefill/ablation_head.json) | 7 | 中文 | 24 | down9 | full | 419.60 | 414.91 | 1.13% | [1.06, 1.18] | 12/12 |
| [ablation_head](../results/prefill/ablation_head.json) | 7 | 邮件 | 24 | down9 | full | 420.62 | 415.80 | 1.14% | [1.10, 1.17] | 12/12 |
| [ablation_head](../results/prefill/ablation_head.json) | 7 | 日志 | 24 | down9 | full | 577.95 | 573.37 | 0.81% | [0.62, 0.88] | 12/12 |
| [ablation_inc24](../results/prefill/ablation_inc24.json) | 7 | 中文 | 24 | read | full | 416.25 | 413.48 | 0.65% | [0.58, 0.70] | 12/12 |
| [ablation_inc24](../results/prefill/ablation_inc24.json) | 7 | 邮件 | 24 | read | full | 417.41 | 414.55 | 0.67% | [0.58, 0.78] | 12/12 |
| [ablation_inc24](../results/prefill/ablation_inc24.json) | 7 | 日志 | 24 | read | full | 585.06 | 572.99 | 2.08% | [1.93, 2.25] | 12/12 |
| [ablation_inc48](../results/prefill/ablation_inc48.json) | 7 | 中文 | 48 | read | full | 810.80 | 803.53 | 0.90% | [0.77, 1.03] | 12/12 |
| [ablation_inc48](../results/prefill/ablation_inc48.json) | 7 | 邮件 | 48 | read | full | 812.91 | 805.22 | 0.96% | [0.86, 1.04] | 12/12 |
| [ablation_inc48](../results/prefill/ablation_inc48.json) | 7 | 日志 | 48 | read | full | 984.64 | 967.49 | 1.72% | [1.66, 1.78] | 12/12 |
| [main_24a](../results/prefill/main_24a.json) | 5 | 中文 | 24 | lean_dispatch | full | 1073.30 | 423.90 | 60.44% | [60.33, 60.60] | 12/12 |
| [main_24a](../results/prefill/main_24a.json) | 5 | 邮件 | 24 | lean_dispatch | full | 1075.42 | 425.69 | 60.36% | [60.17, 60.53] | 12/12 |
| [main_24a](../results/prefill/main_24a.json) | 5 | 日志 | 24 | lean_dispatch | full | 1174.96 | 568.57 | 51.63% | [51.55, 51.81] | 12/12 |
| [main_24b](../results/prefill/main_24b.json) | 5 | 中文 | 24 | lean_dispatch | full | 1075.14 | 424.60 | 60.53% | [60.37, 60.67] | 12/12 |
| [main_24b](../results/prefill/main_24b.json) | 5 | 邮件 | 24 | lean_dispatch | full | 1074.03 | 425.07 | 60.40% | [60.06, 60.65] | 12/12 |
| [main_24b](../results/prefill/main_24b.json) | 5 | 日志 | 24 | lean_dispatch | full | 1225.31 | 570.07 | 53.46% | [53.29, 53.62] | 12/12 |
| [main_48a](../results/prefill/main_48a.json) | 5 | 中文 | 48 | lean_dispatch | full | 2033.87 | 812.59 | 60.02% | [59.94, 60.10] | 12/12 |
| [main_48a](../results/prefill/main_48a.json) | 5 | 邮件 | 48 | lean_dispatch | full | 2032.11 | 814.22 | 59.90% | [59.85, 60.06] | 12/12 |
| [main_48a](../results/prefill/main_48a.json) | 5 | 日志 | 48 | lean_dispatch | full | 2194.68 | 964.21 | 56.03% | [56.00, 56.16] | 12/12 |
| [main_48b](../results/prefill/main_48b.json) | 5 | 中文 | 48 | lean_dispatch | full | 2028.22 | 812.31 | 59.95% | [59.91, 60.65] | 12/12 |
| [main_48b](../results/prefill/main_48b.json) | 5 | 邮件 | 48 | lean_dispatch | full | 2130.47 | 819.40 | 61.52% | [61.47, 61.63] | 12/12 |
| [main_48b](../results/prefill/main_48b.json) | 5 | 日志 | 48 | lean_dispatch | full | 2302.06 | 968.02 | 57.94% | [57.87, 57.97] | 12/12 |
| [main_first](../results/prefill/main_first.json) | 5 | 中文 | 1 | lean_dispatch | full | 55.30 | 48.71 | 11.64% | [11.40, 12.21] | 12/12 |
| [main_first](../results/prefill/main_first.json) | 5 | 邮件 | 1 | lean_dispatch | full | 55.23 | 48.85 | 11.64% | [11.48, 11.80] | 12/12 |
| [main_first](../results/prefill/main_first.json) | 5 | 日志 | 1 | lean_dispatch | full | 204.61 | 192.68 | 5.85% | [5.23, 6.07] | 12/12 |
| [replica_24a](../results/prefill/replica_24a.json) | 3 | 中文 | 24 | lean_dispatch | full | 842.47 | 411.92 | 51.08% | [51.04, 51.15] | 12/12 |
| [replica_24a](../results/prefill/replica_24a.json) | 3 | 邮件 | 24 | lean_dispatch | full | 841.33 | 413.16 | 50.88% | [50.83, 50.95] | 12/12 |
| [replica_24a](../results/prefill/replica_24a.json) | 3 | 日志 | 24 | lean_dispatch | full | 1009.01 | 567.01 | 43.76% | [43.67, 43.92] | 12/12 |
| [replica_24b](../results/prefill/replica_24b.json) | 3 | 中文 | 24 | lean_dispatch | full | 842.05 | 411.93 | 51.04% | [50.97, 51.13] | 12/12 |
| [replica_24b](../results/prefill/replica_24b.json) | 3 | 邮件 | 24 | lean_dispatch | full | 840.59 | 413.04 | 50.87% | [50.78, 50.92] | 12/12 |
| [replica_24b](../results/prefill/replica_24b.json) | 3 | 日志 | 24 | lean_dispatch | full | 1008.67 | 566.84 | 43.77% | [43.68, 43.94] | 12/12 |
| [replica_48a](../results/prefill/replica_48a.json) | 3 | 中文 | 48 | lean_dispatch | full | 1666.25 | 800.74 | 51.97% | [51.91, 52.06] | 12/12 |
| [replica_48a](../results/prefill/replica_48a.json) | 3 | 邮件 | 48 | lean_dispatch | full | 1669.92 | 802.62 | 51.95% | [51.90, 52.01] | 12/12 |
| [replica_48a](../results/prefill/replica_48a.json) | 3 | 日志 | 48 | lean_dispatch | full | 1848.00 | 959.77 | 48.08% | [47.94, 48.17] | 12/12 |
| [replica_48b](../results/prefill/replica_48b.json) | 3 | 中文 | 48 | lean_dispatch | full | 1669.51 | 800.99 | 52.02% | [51.96, 52.07] | 12/12 |
| [replica_48b](../results/prefill/replica_48b.json) | 3 | 邮件 | 48 | lean_dispatch | full | 1672.68 | 802.43 | 52.04% | [51.83, 52.07] | 12/12 |
| [replica_48b](../results/prefill/replica_48b.json) | 3 | 日志 | 48 | lean_dispatch | full | 1847.59 | 960.74 | 48.00% | [47.93, 48.10] | 12/12 |
| [replica_first](../results/prefill/replica_first.json) | 3 | 中文 | 1 | lean_dispatch | full | 45.03 | 40.96 | 7.53% | [6.93, 8.43] | 12/12 |
| [replica_first](../results/prefill/replica_first.json) | 3 | 邮件 | 1 | lean_dispatch | full | 44.43 | 41.63 | 6.62% | [5.41, 7.13] | 12/12 |
| [replica_first](../results/prefill/replica_first.json) | 3 | 日志 | 1 | lean_dispatch | full | 206.35 | 194.29 | 5.95% | [5.52, 6.41] | 12/12 |
