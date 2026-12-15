# TS12 · 基于思维链的 TS 推理微调与多轮纠错

TS12 用自然语言分析航班延误月报。用户可以补交材料、订正数字、追问引用，逐轮对照模型给出的分钟数、证据和首位原因。项目研究的问题是，当中间结果有误时，模型能否定位错误，并根据反馈修正结论？

[下载 Windows 版](https://github.com/oolong050309/ts12-interactive-reasoning/archive/refs/heads/main.zip) · [环境与训练方法](docs/REFINER.md) · [21 题对照表](docs/comparison.csv) · [对话接口](docs/API.md) · [数据来源与复现](data/README.md)

## 在 Windows 上打开网页

**只看示例**　下载并解压 ZIP，双击根目录的 `TS12.html`，依次点击「查看原记录」和「查看复核结果」。无需安装 Python、下载模型或准备显卡。解压后的 `docs\comparison.html` 还可以逐题查看两版评价器的反馈和修订结果。

**分析自己的材料**　按[环境说明](docs/REFINER.md)准备 Qwen2.5-7B-Instruct 基础模型和 CUDA 依赖。双击 `serve_critic_windows.bat`，等服务启动后访问 [http://127.0.0.1:8766/](http://127.0.0.1:8766/)。仓库附带已训练的生成器和评价器 V2 的 LoRA，首次使用可以直接对话。

![V2 复核结果，空域系统延误从 102 分钟订正为 85 分钟，引用切换到材料 6](docs/images/chat.png)

「数据示例」取自 V2 实测题 `bts-2243-supersede`。第一步展示题目给出的原始记录。第二步展示模型收到材料 6 后的[实际答复](baseline/critic-v2/traces.jsonl)。空域系统的延误从 102 分钟更新为 85 分钟，依据从材料 2 更新为材料 6。前序飞机晚到仍以 1,045 分钟居首。

本题的生成器在收到订正后就给出了正确答案。评价器 V2 返回 `No hint`，因此没有触发额外修订。页面保留了这次复核过程。

模型菜单根据当前服务显示可用选项。接入 7B 后可切换「数据示例」与实时对话。未连接的模型显示「待部署」。本版未提供 Qwen3.6-27B 的权重或训练结果。

### 试一次多轮订正

进入实时模式，选择「新对话」，在同一个对话中依次发送三条消息。

1. 这份月报里，航司运营延误 117 分钟，极端天气 12 分钟，空域系统 102 分钟，安保 0 分钟，前序飞机晚到 1045 分钟。主要原因是什么？
2. 刚收到正式订正，空域系统延误最终核准为 85 分钟，其他数字不变。请更新分析。
3. 这次用了哪条新证据？和第一次分析相比，结论有没有变化？

展开「中间结果」可对照前后两轮的数值和引用。实时聊天按发言轮次编号，一条消息可以包含多项数据。后续轮次可关闭「自动复核」，单独观察生成器如何处理用户的纠正意见。对话期间模型权重保持不变。

历史记录保存在当前浏览器。可按 `Ctrl+K` 搜索、重命名或删除对话，也可导出单段或全部记录为 JSON。导出包含用户材料、模型原文和复核记录。清理站点数据或更换设备前请先备份。

## 模型如何学习纠错

两个角色共用 Qwen2.5-7B-Instruct 的 INT8 底座，各自使用一套 LoRA。训练题基于公开的 [OpenIntro 航班月度统计](https://openintrostat.github.io/usdata/reference/airline_delay.html)，项目将统计数据转写为中文月报、订正记录和反馈样本。

| 阶段 | 训练内容 | 对话时的作用 |
| --- | --- | --- |
| 生成器 | 用 203 道题预热，再用其中 34 道题做三回合交互训练 | 输出五类分钟数 `minutes`、材料编号 `refs`、比较依据 `check` 和首位类别 `top` |
| 评价器 V2 | 固定生成器，用 2,099 份不同草稿学习指出错误位置和类型。正确稿额外采样一次，共 2,302 步 | 对照材料与草稿给出中文反馈，未发现问题时返回 `No hint` |
| 修订 | 训练时用参考结果生成监督信号，测试与实时对话不向模型提供参考答案 | 生成器结合反馈重新作答，默认最多自动修订一次，用户仍可继续补证 |

[训练细节与样本示例](docs/REFINER.md) · [训练样本统计](baseline/critic-v2/supervision.json) · [验证损失与所选权重](baseline/critic-v2/critic/training.json)

## 21 题实测结果

两版评价器使用同一个生成器、相同的 21 份首答和相同的修订上限。主指标要求分钟数、引用和首位类别全部正确。四项全对还要求比较依据正确。

| 指标 | 评价器 V1 | 评价器 V2 |
| --- | ---: | ---: |
| 首答符合主指标 | 11/21 | 11/21 |
| 修订后符合主指标 | 11/21 | 11/21 |
| 修订后四项全对 | 7/21 | 7/21 |
| 有错且收到提示 | 5/14 | 2/14 |
| 漏报 | 9/14 | 12/14 |
| 正确稿被误报 | 3/7 | 0/7 |
| 命中真实错误位置 | 0/48 | 0/48 |

**V2 减少了误报，但没有提高最终正确率。** 两次提示都指错了位置。一次修订重复了首答，另一次把原本正确的 586 分钟改为 0 分钟。该题原本就未通过主指标，因此汇总分数没有反映这次退步。样本只有 21 题，结果限于本次对照。

[逐题对照 CSV](docs/comparison.csv) · [V1 对照记录](baseline/critic-v2/v1-traces.jsonl) · [V2 原始答复](baseline/critic-v2/traces.jsonl) · [两版指标](baseline/critic-v2/comparison.json)

## 运行入口

| 目标 | 在项目根目录运行 | 结果 |
| --- | --- | --- |
| 通过本机服务查看示例 | `start_windows.bat` | [示例页面](http://127.0.0.1:8765/) |
| 使用已训练的评价器 V2 | `serve_critic_windows.bat` | [实时对话](http://127.0.0.1:8766/) |
| 固定生成器，重训评价器并复测 | `train_critic_windows.bat` | `repro/critic-v2` |
| 重新训练评价器和生成器 | `run_refiner_windows.bat` | `repro/refiner` |
| 使用重训后的两个角色 | `serve_refiner_windows.bat` | [实时对话](http://127.0.0.1:8765/) |
| 只使用随附的生成器，关闭评价器 | `serve_chat_windows.bat` | [实时对话](http://127.0.0.1:8765/) |

训练结果与随附权重分开保存。若存在 `repro/critic-v2`，启动器优先使用本次本地训练。相同端口的服务请依次运行。

### 不加载 7B 的检查方法

使用 Python 3.10 至 3.12，在项目根目录打开 PowerShell。前两条命令检查数据划分、适配器摘要、首答配对及复算成绩。其余命令检查本机接口和训练代码。

```powershell
python -B -X utf8 -m ts12.refiner_job audit
python -B -X utf8 -m unittest discover -s tests -p test_windows_release.py -v
python -B -X utf8 examples/smoke.py
python -B -X utf8 -m unittest discover -s tests -v
```

完整测试默认跳过需要分词器的可选检查。安装训练依赖后，可设置 `$env:TS12_TEST_TOKENIZER = '..\Qwen2.5-7B-Instruct'` 再运行测试，用随机初始化的小模型验证 LoRA 更新与恢复。

[Python 与 HTTP 示例](docs/API.md) · [OpenAPI 定义](docs/openapi.json) · [训练代码](ts12/refiner_model.py) · [网页源文件](docs/console.html)
