# TS12 · 基于思维链的 TS 推理微调与多轮纠错

TS12 研究模型如何根据用户反馈纠正中间推理结果。以航班延误月报为例，用户可以补交材料、订正数字或追问依据，查看模型如何更新延误分钟数、证据引用和首位原因。

[下载 Windows 版](https://github.com/oolong050309/ts12-interactive-reasoning/archive/refs/heads/main.zip) · [环境与训练方法](docs/REFINER.md) · [对话接口](docs/API.md) · [数据来源与复现](data/README.md)

## 网页使用

**数据示例**　解压后双击 `TS12.html`，依次点击「查看原记录」和「查看复核结果」。

**实时对话**　按[部署说明](docs/REFINER.md#准备本地模型和环境)配置本地模型，双击 `serve_critic_windows.bat`，打开 [http://127.0.0.1:8766/](http://127.0.0.1:8766/)。

![复核结果，空域系统延误从 102 分钟订正为 85 分钟，引用切换到材料 6](docs/images/chat.png)

实测题 [`bts-2243-supersede`](model/traces.jsonl) 的原记录依据材料 2，将空域系统延误记为 102 分钟。收到材料 6 后，生成器将其更新为 **85 分钟**。前序飞机晚到仍以 1,045 分钟居首。评价器返回 `No hint`，未触发额外修订。

### 多轮订正示例

在「新对话」中依次发送三条消息。

1. 这份月报里，航司运营延误 117 分钟，极端天气 12 分钟，空域系统 102 分钟，安保 0 分钟，前序飞机晚到 1045 分钟。主要原因是什么？
2. 刚收到正式订正，空域系统延误最终核准为 85 分钟，其他数字不变。请更新分析。
3. 这次用了哪条新证据？和第一次分析相比，结论有没有变化？

展开「中间结果」可查看每轮的数值和引用变化。关闭「自动复核」后，由生成器直接根据用户反馈修订。

## 模型如何学习纠错

[生成器](model/generator)和[评价器](model/critic)共用 Qwen2.5-7B-Instruct 的 INT8 底座，各自使用一套 LoRA 权重。训练数据取自 [OpenIntro 航班月度统计](https://openintrostat.github.io/usdata/reference/airline_delay.html)，由项目转写为中文月报、订正记录和反馈样本。

| 阶段 | 训练内容 | 对话时的作用 |
| --- | --- | --- |
| 生成器 | 用 203 道题预热，再用其中 34 道题做三回合交互训练 | 输出五类分钟数 `minutes`、材料编号 `refs`、比较依据 `check` 和首位类别 `top` |
| 评价器 | 固定生成器，用 2,099 份不同草稿学习指出错误位置和类型。正确稿额外采样一次，共 2,302 步 | 对照材料与草稿给出中文反馈，未发现问题时返回 `No hint` |
| 修订 | 训练时用参考结果生成监督信号，测试与实时对话不向模型提供参考答案 | 生成器结合反馈重新作答，默认最多自动修订一次，用户仍可继续补证 |

[训练细节与样本示例](docs/REFINER.md) · [训练样本统计](model/supervision.json) · [验证损失与所选权重](model/critic/training.json)

## 实测结果

在 21 道航班月报题中，模型有 **11 道**同时答对了五类分钟数、材料编号和首位原因。其中 **7 道**也答对了比较依据。

14 份初稿存在错误。评价器只对其中 2 份发出提示，两次都未定位到实际错误。自动修订未改对任何错题，其中一次还将正确的 586 分钟改成了 0。

[查看评分指标](model/metrics.json) · [了解评分方法](docs/REFINER.md#如何读成绩)

## 运行入口

| 目标 | 在项目根目录运行 | 结果 |
| --- | --- | --- |
| 通过本机服务查看示例 | `start_windows.bat` | [示例页面](http://127.0.0.1:8765/) |
| 使用已训练的生成器和评价器 | `serve_critic_windows.bat` | [实时对话](http://127.0.0.1:8766/) |
| 固定生成器，重训评价器并复测 | `train_critic_windows.bat` | `repro/critic` |
| 重新训练评价器和生成器 | `run_refiner_windows.bat` | `repro/refiner` |
| 使用重训后的两个角色 | `serve_refiner_windows.bat` | [实时对话](http://127.0.0.1:8765/) |
| 只使用随附的生成器，关闭评价器 | `serve_chat_windows.bat` | [实时对话](http://127.0.0.1:8765/) |

[复算成绩与运行测试](docs/REFINER.md#复算成绩与运行测试) · [OpenAPI 定义](docs/openapi.json) · [训练代码](ts12/refiner_model.py) · [网页源文件](docs/console.html)
