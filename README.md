# MiniCPM5-1B on Android

**在手机上复用 67 个公共前缀 token，能省下多少推理时间？** 在 Redmi K90 Pro Max 上，缓存复用把单条请求的平均原生耗时从 **948.2 ms 降至 221.5 ms**。64 对请求的导出特征、分类分数和预测标签逐对一致。

[复算程序](replay.py) · [实验方法与限制](METHODS.md) · [C++ 推理路径](source/native/resident.cpp) · [Android 帧提交](source/android/ResultView.java) · [预期输出](expected.txt)

![前缀复用的原生耗时和同配置的两次端到端测量](figures/latency.svg)

## 一条命令核对结果

下载并解压仓库，在项目根目录用 Python 3.10 或更新版本运行以下命令。只需要 Python 标准库，无需手机、显卡、网络或模型权重。

```bash
python replay.py --verify
```

Windows 可运行 `py -3 replay.py --verify`。程序会检查题号、请求顺序、缓存状态、配对输出和计时边界，再与 [expected.txt](expected.txt) 核对结果。错误时返回非零退出码。

| 要核对的问题 | 实测结果 | 证据 |
| --- | --- | --- |
| 复用前缀有多大收益 | 64 条原生累计耗时从 60.685 s 降至 14.177 s，下降 **76.64%**。去掉重算最慢的一对后仍下降 73.85% | [128 条记录](data/prefix.csv) |
| 慢请求是否伴随更多排队 | 28 对同题缓存命中请求中，25 对在较慢时有更高的进程排队占比 | [调度窗口](data/traced.csv) |
| 为什么保留 8 线程 | 复测时 6 线程命中延迟 P95 低 10.67%，中位数高 6.32%，超过 5% 上限。五项条件只通过三项 | [两场线程对照](data/workers.csv) |
| P95 能否反映最长等待 | 同配置两场各 100 条连续请求，P95 分别为 673.00 和 245.06 ms。复测最慢的一条仍耗时 **5.86 s** | [端到端计时](data/response.csv) |

## 从一个慢请求到线程数对照

在一次单独开启 Perfetto 的实验中，同一句话两次都命中了前缀。前向调用先后用了 195.13 和 651.11 ms。第二次有一个应用线程累计等待 CPU 484.29 ms。线程间的运行和等待可能重叠，不能把这段等待直接当成可节省的时间。

![同题第 104 和第 112 条在前向调用期间的线程运行和排队时长](figures/perfetto.svg)

因此另做了两场 8 与 6 线程交替实验。每场每种设置各有 120 条缓存命中请求。6 线程虽然两次都降低了整场 P95，但复测第一轮的 P95 却上升 9.38%。结合中位数的退化，后续测量保留 8 线程。

## 读结果时要区分三件事

- **一致性与正确率。** 前缀实验用 8 条模拟短句反复配对，每种策略均答对 48/64。另两场端到端测试各答对 69/100。参考标签见 [labels.csv](data/labels.csv)。
- **原生耗时与界面响应。** 76.64% 来自逐条重算和前缀复用的受控对照。两场界面测试使用相同配置，P95 的差异反映跨场波动。
- **定位慢在哪一段与解释原因。** 复测第 92 条的 5,855.73 ms 中，5,840.52 ms 位于前向调用内。本句处理阶段主缺页数为 0。缺少同期逐核轨迹，无法确认抢占或降频。

## 从哪里看实现

1. [resident.cpp](source/native/resident.cpp) 的 `warm` 和 `ask` 校验完整公共前缀，计算本句，提取末位词表输出，最后移除本句 KV。
2. [Engine.java](source/android/Engine.java) 和 [Record.java](source/android/Record.java) 连接 JNI，校验线程数、模型状态和计时。
3. [Controller.java](source/android/Controller.java) 与 [ResultView.java](source/android/ResultView.java) 将结果回传到主线程，在绘制和帧提交回调后完成计时。

项目使用 MiniCPM5-1B Q8_0、llama.cpp-omni 和 Android ARM64 CPU，任务为五类短句意图识别。仓库可离线复算真机记录，附端到端应用 0.11.0 的源码选段。完整 APK 构建环境、模型权重和系统原始轨迹未收录。测试应用与分析脚本使用 AI 辅助开发。

```bash
python replay.py --json
python -m unittest discover -s tests -v
python draw_threads.py
```
