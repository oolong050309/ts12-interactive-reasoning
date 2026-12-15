# TS12 · REFINER 与 Learned Critic

生成器先读航班月报，写出五类延误分钟数、材料编号、比较依据和首位类别。评价器再对照材料检查整份草稿，给出中文复核意见。生成器据此修订，用户可以继续补充材料或追问。两个角色共用 Qwen2.5-7B-Instruct INT8 底座，分别加载独立 LoRA。

## 在 Windows 上使用

在项目根目录打开 PowerShell。

### 准备本地模型和环境

Windows 启动脚本从 C 盘读取项目、Python、基础模型和缓存。将 [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28) 的配置、分词器、索引和四个 safetensors 分片放在与项目同级的 `Qwen2.5-7B-Instruct` 目录。

```text
C:\TS12\
  Qwen2.5-7B-Instruct\
    config.json
    model.safetensors.index.json
    ...
  ts12-interactive-reasoning-main\
    TS12.html
    serve_critic_windows.bat
    train_critic_windows.bat
    model\
    data\
    requirements.txt
    ts12\
```

训练与实时推理使用支持原生 BF16 的 NVIDIA CUDA 显卡。实验环境为 Python 3.12、12 GB 显存。启动器优先使用项目下的 `.venv`，其次使用当前激活的虚拟环境。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run_refiner_windows.bat check
```

`check` 核对数据、模型配置和权重分片。

### 用已训练的模型对话

```powershell
.\serve_critic_windows.bat
```

对话地址为 [http://127.0.0.1:8766/](http://127.0.0.1:8766/)。启动器优先加载 `repro/critic` 中的本地训练结果。该目录不存在时，加载[随项目提供的两套 LoRA](../model)。

直接指定随附权重时运行以下命令。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -u -m ts12.server --backend refiner --model-dir ..\Qwen2.5-7B-Instruct --refiner-dir model --port 8766
```

只运行生成器时，双击 `serve_chat_windows.bat`，打开 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)。

### 固定生成器，重训评价器

```powershell
.\train_critic_windows.bat
```

程序先校验并复制[生成器权重](../model/generator)，再训练评价器。训练完成后，程序从[实测记录](../model/traces.jsonl)中提取 21 组题号和首答，按题交给评价器复核。参考答案、已保存的反馈和修订结果不会进入模型输入。需要修订时由生成器重新作答。

结果写入 `repro/critic`。`metrics.json` 保存汇总成绩，`cases.csv` 逐题记录评分，`traces.jsonl` 保存模型原文与反馈。如需继续中断的评估，运行 `.\run_refiner_windows.bat evaluate-critic`。完成后运行 `.\serve_critic_windows.bat` 即可对话。

### 重新训练两个角色

运行 `.\run_refiner_windows.bat`，依次训练评价器、预热生成器、进行三回合交互训练并评估 21 题。结果写入 `repro/refiner`。分阶段运行可分别加 `train` 和 `evaluate`。完成后用 `.\serve_refiner_windows.bat` 打开 [双角色对话页](http://127.0.0.1:8765/)。此模式由重训后的生成器重新生成首答。

训练中断后重复原命令即可续跑。评价器每 20 步、验证时和训练结束时保存，生成器预热每 20 步和阶段结束时保存。交互训练每完成一题的全部回合才保存，中断时从该题第一回合恢复。评估逐题保存。若配置、代码或训练材料的校验值不一致，请使用新的输出目录。

### 复算成绩与运行测试

`audit` 重建训练和验证样本，按 21 条实测记录复算成绩，结果写入 `repro/audit`。`test_windows_release.py` 从 CSV 重建题目，核对网页示例、模型权重和逐题评分。

```powershell
python -B -X utf8 -m ts12.refiner_job audit
python -B -X utf8 -m unittest discover -s tests -p test_windows_release.py -v
```

以下命令测试本机接口并运行完整测试。`TS12_TEST_TOKENIZER` 指向本地分词器，用于验证小模型的 LoRA 更新与恢复。

```powershell
python -B -X utf8 examples/smoke.py
$env:TS12_TEST_TOKENIZER = '..\Qwen2.5-7B-Instruct'
python -B -X utf8 -m unittest discover -s tests -v
```

### 模型与数据校验

[训练配置](../model/config.json)记录模型参数、训练设置和题号。[评估清单](../model/evaluation.json)保存两套权重、配置文件和首答的校验值。首答校验值只用按测试清单顺序排列的 `[id, first_raw]` 列表计算。[运行文件清单](../model/runtime.json)记录随附配置与当前代码、数据的对应关系。重训时程序会在输出目录保存独立配置。

## 评价器如何训练

项目按 [REFINER 论文第 3.1 节](https://aclanthology.org/2024.eacl-long.67.pdf#page=4) 的规则扰动和监督学习路线实现。作者的[数学题处理代码](https://github.com/debjitpaul/refiner/blob/55c9eb6f791a491a5c4c081f0ced8e7c8998373a/data_preprocessing/create_negative_examples_mwp.py#L137-L257)会对多个位置生成反馈。本项目将错误类型、位置和核对建议映射到中文月报。领域、模型、每题样本数、生成器草稿的用法、采样比例与验证节奏均为 TS12 的实现选择。

**训练时的 Oracle Critic** 能读取训练参考结果。它按字段比较草稿，生成标注。有效列表里的数值错误与 JSON 结构错误分别处理。反馈不直接给出标准数值、正确材料编号或最终结论。

**上线时的 Learned Critic** 只读材料、会话和模型草稿，自己生成中文反馈。Python 负责传递文本、检查反馈格式和控制轮次。自动修订由生成器完成。离线反馈解析器只参与样本检查和评分，在线不会根据它改写初稿或追加标准提示。

例如，公开训练题 `bts-2549-initial` 有一份模型草稿如下。

```json
{"minutes":[942,9,22,0,123],"refs":[3,2,4,2,5],"check":[942,123],"top":[3]}
```

这份草稿的 **Oracle 训练标签** 为

> 极端天气、空域系统的延误分钟数有误。极端天气、空域系统、安保的材料编号有误。首位类别有误。请对照最新材料核对数值、引用和并列情况。

这个例子展示评价器的学习目标。是否能在新题上给出同样准确的意见，需要用模型实际生成的反馈评分。

### 样本如何构造

- 使用 203 份固定的公开训练月报，另有 6 份验证月报、21 份测试月报。三组的源记录、机场和题号互不重叠。数据来源见 [数据与复现](../data/README.md)。
- 每份训练月报生成 1 份正确稿和 9 份扰动稿。通过遗漏、增加、替换构造错位引用、沿用旧记录、混淆零值与缺报、比较错误、漏掉并列项和少量格式错误。每题包含 3 份跨字段错稿。
- 生成器交互训练使用 34 题、每题 3 回合、每回合 2 份候选，共 204 份。按题去重后保留 83 份，存入 `data/generator_drafts.json`。再排除与合成稿重复的项，净增 69 份。只保留训练题号和候选原文，所有反馈按统一规则标注。
- 共 2,099 份不同训练样本，包括 203 份正确稿、1,188 份单字段错稿、664 份跨字段错稿、44 份格式错稿。每份正确稿额外采样一次，以增加 `No hint` 的训练占比。打乱后共 2,302 次参数更新，含 406 次正确稿监督。
- 6 份验证月报各生成 10 份固定草稿，共 60 份。训练约四分之一、二分之一、四分之三和结束时分别计算验证集回复的平均交叉熵。保存验证损失最低的评价器，同分时选择较早的训练步。验证样本不参与梯度更新，测试成绩不参与选模。

只计算目标回复部分的交叉熵，底座冻结。LoRA 作用于最后一层的线性投影，秩 8，缩放参数 16，学习率 0.0001。固定生成器时只更新评价器的 LoRA。双角色训练时两套适配器分别初始化，推理时按角色切换。评价器训练和选模记录见 `critic/training.json` 中的 `validation` 和 `selected_step`。

## 生成器如何学习修订

双角色模式下，生成器先用 203 份带比较依据的参考答案预热，再按固定顺序选前 34 题进行交互训练。每道题连续进行 3 回合，训练期由 Oracle 反馈。三个回复损失相加后反向传播一次。共 237 次参数更新、305 个损失项。

| 回合 | 输入 | 产生的内容 |
| --- | --- | --- |
| 1 | 问题和原始材料 | 首轮候选和第一条反馈 |
| 2 | 原题、上一份草稿和第一条反馈 | 第二轮候选和第二条反馈 |
| 3 | 原题、第二轮草稿和反馈 | 最后一组候选及反馈，仅记录 |

每回合使用 `top_p=0.5` 采样两份候选。这里沿用作者[数学题 Oracle](https://github.com/debjitpaul/refiner/blob/55c9eb6f791a491a5c4c081f0ced8e7c8998373a/src/refiner.py#L474-L591)和[同分取后者](https://github.com/debjitpaul/refiner/blob/55c9eb6f791a491a5c4c081f0ced8e7c8998373a/src/refiner.py#L263-L279)的实际行为，直接选择最后一份。论文第 3.2 节文字描述为随机选择。训练时即使收到 `No hint` 也走完三回合，学习保留正确内容。

自动推理默认最多修订 1 次。收到 `No hint`、无效反馈、重复草稿或到达上限就停止。用户可以继续提出意见。聊天过程不更新模型参数。

## 训练与实测结果

[汇总指标](../model/metrics.json) · [训练记录](../model/critic/training.json) · [权重与首答校验值](../model/evaluation.json)

评价器更新了 720,896 个 LoRA 参数。固定 60 份验证稿，按回复部分的平均交叉熵选择权重。

| 更新步 | 576 | 1,151 | 1,727 | 2,302 |
| --- | ---: | ---: | ---: | ---: |
| 验证损失 | 0.38750 | 0.33531 | 0.25610 | **0.23855** |

[实测准确率](../README.md#实测结果)按最终答复统计。测试集共 21 题，含 7 种题型，每种 3 题。其中 12 题同时提供上轮结果 `case.previous` 和预设的用户反馈 `case.feedback`，包括补交材料、复核指定数字、正式订正和保留正确结论。其余 9 题为首次分析、单项缺报和整份未报。

## 如何读成绩

用题号 `id` 关联[测试题](../data/test.jsonl)和[实测记录](../model/traces.jsonl)，将最终答复 `raw` 与该题的参考结果逐项核对。[发布检查](../tests/test_windows_release.py)会复算首页的各项准确率。

| 评分项 | 按题计分的条件 |
| --- | --- |
| 分钟数 `minutes` | 五类延误分钟数与参考结果逐项一致 |
| 材料引用 `refs` | 五类对应的材料编号全部正确。正式订正后引用最新材料 |
| 比较依据 `check` | 数据齐全时，最大值和次大值均正确。存在缺报时，列出全部缺报类别 |
| 首位原因 `top` | 列出全部并列首位类别。存在缺报或全部为零时，正确返回空列表 |

分钟数和材料引用还可按类别分别计分。每题各有 5 个位置，21 题共 105 个位置。缺报记作 `null`，明确为零记作 `0`。例如，某题有 4 类分钟数正确，按类别计 4 项正确，按题则未达到五类全对。

### 汇总指标

| 指标 | 含义 |
| --- | --- |
| `first`、`final` | 初稿和最终答复的主指标，分钟数、材料引用和首位类别均正确 |
| `first_all`、`final_all` | 四项全对，还要求比较依据正确。评价器按这四项判断是否有错 |
| `fixed`、`broken`、`net` | 主指标下改对、改错、净增加的题数 |
| `correction_rate` | 初稿未达到主指标的题目中，修订后达到主指标的比例 |
| `critic.alarm` | 只看有没有发出可触发修订的提示，含误报、漏报、精确率、召回率及 F1。即使提示指错地方，也可能算发出报警 |
| `critic.location_micro` | 按错误位置汇总的精确率、召回率及 F1。分钟和引用分成五个类别位置，比较、首位与格式各算一个位置 |
| `critic.issue_exact`、`critic.issue_em` | 错误类型和位置全部匹配、没有漏报或多报的题数与比例。反馈列举顺序不影响结果。正确稿需明确收到 `No hint` |
| `critic.cross_field`、`critic.by_field` | 单独查看跨字段错稿及各字段的表现 |
| `critic.invalid`、`critic.unparsed` | 反馈格式无效的题数、能触发修订但无法按模板解析的题数。后者需结合原文检查，不能据此断言语义一定错误 |

`cases.csv` 可按题查看诊断。`refs.2` 表示第二类的证据引用，`check.0` 表示整体比较依据。分母为零时相应比率为 `null`。完整轨迹见 `traces.jsonl`。

## 交互接口

`POST /v1/chat` 接收当前消息与完整历史问答。结构化接口保留 `POST /v1/analyze` 和 `POST /v1/review`。复核可传用户意见 `feedback`、补证 `add`，也可使用 `human_only=true` 跳过自动评价。`refinement.steps` 记录各次草稿和反馈，`raw` 保留最终生成原文，`audit.answer` 为 `null`。详见[聊天示例](API.md)及 [OpenAPI](openapi.json)。

```python
from ts12 import Algorithm, example

service = Algorithm("refiner", model_dir="../Qwen2.5-7B-Instruct",
                    refiner_dir="model", max_revisions=1)
sample = example()
first = service.analyze(**sample["analyze"])
print(first["refinement"]["steps"])
edited = service.review(session_id=first["session_id"], **sample["review"], human_only=True)
print(edited["raw"])
```

[训练扰动](../ts12/perturb.py) · [反馈标注](../ts12/feedback.py) · [训练样本](../ts12/refiner_data.py) · [双角色训练](../ts12/refiner_model.py) · [推理循环](../ts12/refiner.py) · [评价器评分](../ts12/critic_metrics.py) · [命令入口](../ts12/refiner_job.py)
