# CARE · 序列推荐的自适应校准

[English](README.md) · [方法与公式](docs/method.md) · [数据与实验](docs/experiments.md)

用户兴趣变化后，推荐列表应该有多长？这个 PyTorch 项目实现了 ICML 2026 论文 [CARE: Adaptive Calibration for Reliable Recommendations](https://proceedings.mlr.press/v306/bisht26b.html) 的核心方法。多个冻结的排序模型投票决定返回哪些物品。收到下一次行为反馈后，每个模型分别估计稳定时间窗口，用窗口内的实际损失调整下一轮入选阈值。

## 项目内有什么

- **已有模型接入**。将多个模型对同一批候选物品的分数传给 CARE，直接运行[两轮反馈示例](examples/scores.py)。
- **端到端训练**。按用户有放回采样，训练多个 SASRec 模型，按时间划分数据，保存并加载检查点。支持转换 MovieLens 100K。
- **在线与冻结对照**。分别统计完整集合和页面展示结果，支持变化检测组件消融，并生成随时间变化的对比图。

## 快速运行

使用 Python 3.11 或更高版本，在独立环境中进入项目根目录运行以下命令。

```bash
python -m pip install -e '.[dev]'
care demo runs/events.jsonl
care train runs/events.jsonl configs/demo.json runs/experts.pt
care evaluate runs/events.jsonl runs/experts.pt runs/online --online
care predict runs/online/state.pt u0 i03 i02 i01
care evaluate runs/events.jsonl runs/experts.pt runs/frozen
python examples/compare.py runs/online/trace.jsonl runs/frozen/trace.jsonl runs/drift.svg
```

浏览器打开 `runs/drift.svg` 即可对比两种策略的召回率、平均阈值和集合大小。背景分界对应人工数据中兴趣变化的时点。每个输出目录都包含汇总指标 `metrics.json`、逐次决策 `trace.jsonl` 和检查点 `state.pt`。检查点保存模型、训练词表、各用户的校准历史及随机数状态。

预测命令按从旧到新的顺序传入历史。本次示例得到 `size=9`，首个物品为 `i02`，加权平均分 `score` 约为 0.8794，投票支持度 `support` 为 1.0。`size` 是完整集合大小，`items` 默认最多展示前 15 个。若没有候选通过投票，返回空列表。

## 接入已有模型

```python
from care_recsys import CARE
import torch

stream = CARE(3, seed=7)
scores = torch.tensor([[.91, .30, .20], [.80, .20, .40], [.84, .10, .30]])
recommendation = stream.predict(scores)
print(recommendation.indices)       # [0]
stream.observe(1)
print(stream.thresholds.tolist())   # [0.455, 0.455, 0.455]
```

三行分别对应三个模型。每列都必须指向同一个物品。实际交互发生在第 1 列（从 0 开始编号），三个模型均未选中它，下一轮阈值因此各下降 0.045。每个用户单独维护一个控制器。预测后调用 `observe(列号)` 接收反馈，或用 `discard()` 结束本轮。输入格式见[人工样例](examples/scores.jsonl)。

## 一次可控的兴趣变化

人工序列包含 48 个用户和 32 个物品。从时刻 60 起，用户沿物品环移动的方向反转。两种策略共用相同的模型、校准前缀和随机投票序列。

| 测试策略 | 完整集合召回率 | 平均物品数 | 最后 12 步召回率 |
| --- | ---: | ---: | ---: |
| 校准后冻结 | 5.25% | 1.23 | 6.60% |
| 逐次反馈后更新 | 61.46% | 5.95 | 81.42% |

以上为 2,304 条人工测试事件的 CPU 实测结果，使用 `configs/demo.json`、随机种子 7、Python 3.12 和 PyTorch 2.15。在线策略平均每次多返回约 4.72 个物品，召回率仍低于 90% 的目标。两组曝光量不同，无法由此推断相同曝光预算下的排序提升。论文公开数据集的效果仍待验证。

## 消融与代码阅读顺序

```bash
care evaluate runs/events.jsonl runs/experts.pt runs/ldd --online --detector ldd
care evaluate runs/events.jsonl runs/experts.pt runs/ndcg --online --utility ndcg
care evaluate runs/events.jsonl runs/experts.pt runs/uniform --online --uniform
python -m pytest -q
```

1. [数据处理](src/care_recsys/data.py) 仅用训练期建立词表，按时间构造历史和下一物品标签。
2. [排序模型](src/care_recsys/model.py) 通过因果自注意力得到物品分数。
3. [校准控制器](src/care_recsys/calibration.py) 实现投票、变化点后验、窗口风险和阈值更新。
4. [实验流程](src/care_recsys/pipeline.py) 区分校准、测试和只读预测。
5. [实验说明](docs/experiments.md) 给出 MovieLens 转换、参数和指标口径。

这里实现了在线校准和一类骨干模型。示例采用一次按时间切分、全词表打分和小规模训练。与论文五个数据集实验的差异见[方法说明](docs/method.md)。

## 论文

Nitin Bisht, Huan Huo, Xiuwen Gong, Guandong Xu. [CARE: Adaptive Calibration for Reliable Recommendations](https://proceedings.mlr.press/v306/bisht26b.html). ICML 2026, PMLR 306, 8340–8372. [预印本](https://arxiv.org/abs/2612.38501) · [全文](https://arxiv.org/html/2612.38501v1)

代码采用 [MIT 许可](LICENSE)。外部数据集按各自的条款使用。
