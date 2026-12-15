# 数据与复现

原始月度统计来自 [OpenIntro 的 airline_delay 数据](https://openintrostat.github.io/usdata/reference/airline_delay.html)，上游为美国运输统计局 BTS。随附的 [CSV 快照](source/airline_delay.csv) 有 3,351 行。中文题面、补充记录和复核意见由项目根据这些统计构造，未使用用户聊天记录。

## 训练、选模与评估

| 材料 | 数量 | 用途 |
| --- | ---: | --- |
| [训练题](train.jsonl) | 203 | 训练生成器，构造评价器监督样本 |
| [验证题](valid.jsonl) | 6 | 生成 60 份固定验证稿，用验证损失选权重 |
| [测试题](test.jsonl) | 21 | 复核生成器的初稿，按题核对原始答复与最终结果 |
| [生成器训练候选](generator_drafts.json) | 83 | 34 道训练题的候选原文，与构造稿去重后新增 69 份训练样本 |

[清单](manifest.json)保存各组的题号顺序和校验值。训练、验证、测试三组的机场、原始记录和题号互不重叠。`row` 是原始 CSV 从 1 开始计数的数据行，`case` 是题面，`gold` 是监督和离线评分用的参考结果。模型在测试时只看到材料、题目和必要的草稿。

[题目生成逻辑](../ts12/scenarios.py)用原始行号固定题目变体和材料顺序。例如 `bts-2243-supersede` 对应第 2,243 条月报。空域系统的公开统计值是 85 分钟。程序构造了登记为 102 分钟的初表，再用补交的正式记录恢复 85 分钟。网页第一步显示题目提供的 `case.previous`，第二步使用 [实测记录](../model/traces.jsonl) 里同一题号的 `raw` 与 `steps`。

## 离线核对

在项目根目录运行以下命令。程序从 CSV 逐题重建 230 份题面和参考结果，核对数据划分和 LoRA 校验值，并复算模型成绩。只需要 Python 标准库。

```powershell
python -B -X utf8 -m ts12.refiner_job audit
python -B -X utf8 -m unittest discover -s tests -p test_windows_release.py -v
python -B -X utf8 -m unittest discover -s tests -p test_critic.py -v
```

[训练方法](../docs/REFINER.md) · [数据随附许可 Apache 2.0](source/Apache-2.0.txt) · [GPL 3.0](source/GPL-3.0.txt)
