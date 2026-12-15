# TS12 · REFINER 与 Learned Critic

生成器先读航班月报，写出五类延误分钟数、材料编号、比较依据和首位类别。评价器再对照材料检查整份草稿，给出中文复核意见。生成器据此修订，用户可以继续补充材料或追问。两个角色共用 Qwen2.5-7B-Instruct INT8 底座，分别加载独立 LoRA。

## 在 Windows 上使用

只看示例时，解压后双击根目录的 [TS12.html](../TS12.html)。以下步骤用于加载本地模型、复现训练或核对实验记录。命令都在项目根目录的 PowerShell 中运行。

### 准备本地模型和环境

Windows 启动脚本要求项目、Python、基础模型和缓存都在 C 盘。下载 [Qwen2.5-7B-Instruct 指定版本](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28) 的配置、分词器、索引和全部四个 safetensors 分片。底座在加载时量化为 INT8。把基础模型与项目文件夹放在同一级，项目文件夹名称可以不同。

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
    baseline\
    data\
    requirements.txt
    ts12\
```

训练与实时推理需要支持原生 BF16 的 NVIDIA CUDA 显卡。实验使用 Python 3.12 和 12 GB 显存。显存有限时，训练和网页推理应分开运行。启动器优先使用项目下的 `.venv`，也支持已激活的虚拟环境。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run_refiner_windows.bat check
```

`check` 核对数据、模型配置及文件是否齐全。模型在启动服务或训练时加载。

### 用已训练的模型对话

```powershell
.\serve_critic_windows.bat
```

出现服务地址后打开 [http://127.0.0.1:8766/](http://127.0.0.1:8766/)。初次运行加载 [随项目提供的两套 LoRA](../baseline/critic-v2)。每次实时提问都由生成器重新作答。选中「数据示例」可查看题目提供的原始记录和 V2 的实测复核结果，切回 7B 即可继续对话。

如果已有 `repro/critic-v2`，启动器会使用该目录中的本地训练结果。训练中断时，请先续训或使用下面的命令显式指定随附版本。这样可以确认页面显示的是哪次实验的模型。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -u -m ts12.server --backend refiner --model-dir ..\Qwen2.5-7B-Instruct --refiner-dir baseline\critic-v2 --port 8766
```

### 固定生成器，重训评价器 V2

```powershell
.\train_critic_windows.bat
```

程序校验并复制 [固定生成器](../baseline/critic-v2/generator)，从初始 LoRA 训练新版评价器，随后评估 21 道题。评估逐题使用 [V1 对照记录](../baseline/critic-v2/v1-traces.jsonl) 中的原始首答，模型看不到旧评价意见或测试参考答案。需要修订时仍调用原生成器。两组的生成器权重、首答和修订上限一致。变化包括评价器的训练样本、指令和选模方式。旧版批量生成，新版逐题执行，数值可能受此影响。

新训练保存在 `repro/critic-v2`，随项目提供的记录保持不变。`comparison.json` 列出两组成绩，`cases.csv` 逐题记录改对和改错，`traces.jsonl` 保存原始答复与反馈。只续评可运行 `.\run_refiner_windows.bat evaluate-critic`。训练完成后再运行 `.\serve_critic_windows.bat`。

### 重新训练两个角色

运行 `.\run_refiner_windows.bat`，依次训练评价器、预热生成器、进行三回合交互训练并评估 21 题。结果写入 `repro/refiner`。分阶段运行可分别加 `train` 和 `evaluate`。完成后用 `.\serve_refiner_windows.bat` 打开 [双角色对话页](http://127.0.0.1:8765/)。此模式重新生成首答，两个角色都发生变化，不能单独估计评价器的作用。

训练中断后重复原命令即可续跑。评价器每 20 步、验证时和训练结束时保存，生成器预热每 20 步和阶段结束时保存。交互训练每完成一题的全部回合才保存，中断时从该题第一回合恢复。评估逐题保存。若配置、代码或训练材料的校验值不一致，请使用新的输出目录。

### 仅用 CPU 核对数据和成绩

```powershell
python -B -X utf8 -m ts12.refiner_job audit
python -B -X utf8 -m unittest discover -s tests -p test_windows_release.py -v
```

第一条命令重建训练和验证样本，核对数据划分并复算 V1 对照分数，在 `repro/audit-v2` 中写入 `supervision.json`、`hour203_metrics.json` 和 `hour203_cases.csv`。第二条命令比对两版的首答、权重摘要、验证选模记录和逐题成绩。两条命令都只需要 Python 标准库。

### 核对发布版本

[原始训练配置](../baseline/critic-v2/config.json)和[评估文件](../baseline/critic-v2/evaluation.json)保留实测时的校验值。当前版本把共用模块移入 `ts12/`，题库按固定清单收录 230 道题。[运行文件清单](../baseline/critic-v2/runtime.json)关联原始配置和当前代码、数据的校验值。启动时核对这些文件及两套权重，重新训练时使用本次运行的独立配置。

固定首答对照里，`hour203` 对应评价器 V1，`critic_v2` 对应评价器 V2。两组共用 `baseline/critic-v2/generator/` 中的一套权重。若只想试用生成器，可运行 `.\serve_chat_windows.bat` 并打开 [生成器对话页](http://127.0.0.1:8765/)。

## 评价器如何训练

项目按 [REFINER 论文第 3.1 节](https://aclanthology.org/2024.eacl-long.67.pdf#page=4) 的规则扰动和监督学习路线实现。作者的[数学题处理代码](https://github.com/debjitpaul/refiner/blob/55c9eb6f791a491a5c4c081f0ced8e7c8998373a/data_preprocessing/create_negative_examples_mwp.py#L137-L257)会对多个位置生成反馈。本项目将错误类型、位置和核对建议映射到中文月报。领域、模型、每题样本数、历史训练草稿补充、采样比例与验证节奏均为 TS12 的实现选择。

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
- 生成器交互训练使用 34 题、每题 3 回合、每回合 2 份候选，共 204 份。按题去重后保留 83 份，存入 `data/hour203_train.json`。再排除与合成稿重复的项，净增 69 份。只保留训练题号和候选原文，所有反馈按新规则重新标注。
- 共 2,099 份不同训练样本，包括 203 份正确稿、1,188 份单字段错稿、664 份跨字段错稿、44 份格式错稿。每份正确稿额外采样一次，以增加 `No hint` 的训练占比。打乱后共 2,302 次参数更新，含 406 次正确稿监督。
- 6 份验证月报各生成 10 份固定草稿，共 60 份。训练约四分之一、二分之一、四分之三和结束时分别计算验证集回复的平均交叉熵。保存验证损失最低的评价器，同分保留较早版本。验证样本不参与梯度更新，测试成绩不参与选模。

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

## 固定首答的实测对照

[逐题对照 CSV](comparison.csv) · [汇总指标](../baseline/critic-v2/comparison.json) · [训练记录](../baseline/critic-v2/critic/training.json) · [权重与首答校验值](../baseline/critic-v2/evaluation.json)

评价器 V2 更新了 720,896 个 LoRA 参数。固定 60 份验证稿，按回复部分的平均交叉熵选择权重。

| 更新步 | 576 | 1,151 | 1,727 | 2,302 |
| --- | ---: | ---: | ---: | ---: |
| 验证损失 | 0.38750 | 0.33531 | 0.25610 | **0.23855** |

在 21 份共同首答里，7 份四项全对，14 份至少有一项错误。原评价器发出 8 次提示，其中 3 次误报。V2 在 19 份首答上返回 `No hint`，其余 2 份确实有错，但提示都指错了位置。

| 测试题 | 实际问题 | V2 提示与修订结果 |
| --- | --- | --- |
| `bts-2413-initial` | 极端天气和安保的材料编号错误 | 提示核对航司运营和前序飞机晚到的分钟数。修订重复原稿 |
| `bts-2133-initial` | 极端天气与安保引用错误，比较依据和首位类别也错 | 提示核对航司运营的引用。生成器把正确的 586 分钟改为 0，并清空首位类别 |

首答和两版最终答复的主指标都是 11/21，四项全对都是 7/21。单看分钟数，五类全部正确的题从 16 道降到 15 道。评价器的提示召回率从 5/14 降为 2/14，两个版本都没有命中 48 个真实错误位置中的任何一个。复测只覆盖这组固定题，需结合具体错误看待验证损失下降。

## 如何读成绩

| 指标 | 含义 |
| --- | --- |
| `first`、`final` | 初稿和最终答复的主指标，分钟数、材料引用和首位类别均正确 |
| `first_all`、`final_all` | 四项全对，还要求比较依据正确。评价器按这四项判断是否有错 |
| `fixed`、`broken`、`net` | 主指标下改对、改错、净增加的题数 |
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
                    refiner_dir="baseline/critic-v2", max_revisions=1)
sample = example()
first = service.analyze(**sample["analyze"])
print(first["refinement"]["steps"])
edited = service.review(session_id=first["session_id"], **sample["review"], human_only=True)
print(edited["raw"])
```

[训练扰动](../ts12/perturb.py) · [反馈标注](../ts12/feedback.py) · [训练样本](../ts12/refiner_data.py) · [双角色训练](../ts12/refiner_model.py) · [推理循环](../ts12/refiner.py) · [评价器评分](../ts12/critic_metrics.py) · [命令入口](../ts12/refiner_job.py)
