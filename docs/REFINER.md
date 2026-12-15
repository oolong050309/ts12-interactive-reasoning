# TS12 · 基于思维链的 TS 推理微调与多轮纠错

## REFINER 训练和交互复核

REFINER 用两个角色处理同一份航班月报。生成器写出分钟数、证据编号、比较依据和结论。评价器对照原材料检查整份草稿，指出需要复核的步骤。生成器读到反馈后重新作答。用户也可以补充材料，或直接向生成器提出修改意见。

## Windows 启动

将压缩包解压到原来的 `C:\Users\<用户名>\TS12_INT8\`。基础模型目录和项目目录应处于同一级，避免多套一层文件夹。

```text
TS12_INT8\
  Qwen2.5-7B-Instruct\                 原有模型配置、分词器和权重
  packages\                            原有依赖目录（如有）
  ts12-star-reasoning-refiner\
    run_refiner_windows.bat             训练和评估
    serve_refiner_windows.bat           REFINER 多轮对话
    serve_chat_windows.bat              使用随包 STaR 适配器对话
    start_windows.bat                   离线回放
    ts12\
    delivery\
```

要使用现有 7B 模型聊天，可直接双击 `serve_chat_windows.bat`。只查看两轮离线示例可运行 `start_windows.bat`。两个入口都不训练模型。下面介绍使用 REFINER 的流程。

1. 双击 `run_refiner_windows.bat`。程序依次训练评价器、训练生成器、执行 21 题评估。命令行显示各阶段进度。等待退出码为 0，查看 `repro\refiner\metrics.json` 和 `cases.csv`。
2. 训练进程结束后，双击 `serve_refiner_windows.bat`。出现服务地址后打开 [本地交互页](http://127.0.0.1:8765/)。同一块显卡上请依次运行训练和服务。
3. 在聊天页输入月报或点击「填入示例」，发送后展开「中间结果」和「复核过程」。继续发送订正或追问，可以对比变更前后的数据。关闭「自动复核」可跳过评价器。按 Ctrl+C 关闭服务。

如需分阶段执行，在项目根目录打开 PowerShell，按需要选择一条命令。

```powershell
.\run_refiner_windows.bat check
.\run_refiner_windows.bat train
.\run_refiner_windows.bat evaluate
.\serve_refiner_windows.bat
```

`check` 核对模型文件、配置摘要和数据切分，不加载权重。`train` 只训练，`evaluate` 仅使用已训练的适配器评估。双击运行等价于 `run`。同一目录重复启动会从中断点继续，已完成的步骤和题目会复用。评价器训练和生成器预热每 5 步及阶段结束时保存。交互训练在每题全部回合完成并更新参数后保存。题目中途被打断时，从该题第一回合恢复。评估按题保存。旧版独立探索的中断点和 JSON 反馈适配器与本版不兼容。可解压到新目录，或保留旧结果并指定新的 `--out`。

启动器只在 C 盘工作，使用本地模型并把缓存和临时文件指向项目的 `repro\`。优先寻找项目的 `.venv\Scripts\python.exe`，否则使用原有的 `C:\Users\<用户名>\AppData\Local\Temp\TS12_Work\TS12_7B\.venv\Scripts\python.exe`。压缩包不含基础权重和 Python 环境。若临时环境被清理，可在项目根目录新建环境，安装命令如下。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -r delivery\project\requirements.txt
```

## 训练与推理如何对应

实现参考 Paul 等人的 [REFINER 论文第 3 节](https://aclanthology.org/2024.eacl-long.67.pdf#page=4) 和 [作者代码](https://github.com/debjitpaul/refiner)。本项目采用联合输出中间步骤与答案的方式，将原方法适配到中文航班延误归因。两个角色共用一个冻结的 Qwen2.5-7B-Instruct INT8 底座，分别训练两套 LoRA。推理逐次切换适配器，只在显存中保留一个底座。

| 阶段 | 数据和操作 | 更新的参数 |
| --- | --- | --- |
| 评价器训练 | 每个训练案例生成 1 份正确草稿和 5 份扰动草稿，覆盖分钟、引用、比较、结论及格式，共 84 对 | 评价器 LoRA |
| 生成器预热 | 从初始 LoRA 开始，使用 14 份带 `check` 的训练答案进行监督微调 | 生成器 LoRA |
| 生成器纠错学习 | 每道题连续交互 3 回合，后两回合使用上一回合的草稿和中文反馈。将三个回合的交叉熵相加，每题反向传播一次 | 生成器 LoRA |
| 自动评估 | 生成初稿，调用训练好的评价器。如有可用的错误反馈，生成器最多修订 1 次。对变更后的草稿再次评价以记录状态 | 无 |
| 人工交互 | 将当前消息和历史问答送入生成器，可选继续自动评价 | 无 |

原文使用不同模型和数据集，预热阶段使用部分训练样本。这里为小规模试验使用全部 14 道训练题预热，保留 6 道验证题，不做验证集选模。两个角色训练相互独立，学习率 `0.0001`，LoRA 在最后一层的线性投影上训练，秩为 8，缩放参数为 16。复用已有 PyTorch 引擎，只对目标回复计算交叉熵。

### 一道题如何完成三次交互

以下顺序对照作者的 [多轮训练循环](https://github.com/debjitpaul/refiner/blob/55c9eb6f791a491a5c4c081f0ced8e7c8998373a/src/refiner.py#L234-L321)。每回合针对同一个参考答案计算一次交叉熵。采样只读该回合的输入，不附加参考答案。

| 回合 | 本次输入 | 本次产物 |
| --- | --- | --- |
| 1 | 原始问题及材料 | 初稿和第一条 Oracle 反馈 |
| 2 | 原题、初稿、第一条反馈 | 修订稿和第二条反馈 |
| 3 | 原题、第二回合修订稿、第二条反馈 | 最后一组候选和反馈，仅记录，不再进入下一回合 |

训练时每次只携带紧邻的上一回合，换题即清空交互记录。训练中即使收到 `No hint` 也走完三回合，学习保留正确内容。直到第三回合结束才更新一次参数。按当前配置，生成器预热 14 步、交互 14 步，共更新 28 次。`mean_nll` 按 14 + 42 = 56 个损失项取平均。评价器单独更新 84 次。

**候选选择**　每回合使用 `top_p=0.5` 依次采样两份草稿。这里遵循公开实现的实际行为。作者的[数学题 Oracle](https://github.com/debjitpaul/refiner/blob/55c9eb6f791a491a5c4c081f0ced8e7c8998373a/src/refiner.py#L474-L591)对各项错误的代价增量均为零，[同分时保留后一个候选](https://github.com/debjitpaul/refiner/blob/55c9eb6f791a491a5c4c081f0ced8e7c8998373a/src/refiner.py#L263-L279)，因此本版直接选最后一份。论文第 3.2 节描述的是随机选择。这里没有按标准答案择优。

### 中文反馈与自动复核

训练时 Oracle 对照训练标签，按分钟数、引用、比较依据、首位类别依次检查，返回首个问题的中文提示。相同的提示也用作评价器的训练目标。例如“前序飞机晚到的材料编号有误，请核对最新的正式记录。”反馈中不填入正确值或结论。生成器仍然输出包含 `minutes`、`refs`、`check`、`top` 的 JSON。

推理时，评价器直接根据材料和草稿生成中文反馈。程序将反馈传给生成器，收到 `No hint` 就停止。该信号只代表评价器没有发现问题，可能存在漏判。重复草稿、无效反馈或达到修订上限也会停止。用户提交的人工意见按原文传递。REFINER 推理路径中，Python 只负责传递文本、检查反馈格式及控制循环，不调用历史规则核验器改写结果。测试标签仅在模型轨迹写完后用于评分。

## 数据与指标

训练清单沿用 `delivery/project/runs/pilot/pilot_ids.json`，测试清单沿用 `delivery/project/runs/delivery/design.json` 中的原始 7 题和扩展 14 题。测试中的历史答案、用户意见或补证来自案例本身。自动评估对比同一批输入上的首次生成与自动反馈后的输出，人工临时输入的效果需要另行统计。

| 文件或字段 | 怎么看 |
| --- | --- |
| `repro/refiner/metrics.json` | `first` 与 `final` 表示分钟、引用和首位类别均正确的题数，沿用旧实验口径 |
| `fixed`、`broken`、`net` | 从错到对、从对到错、净增加的正确题数。`correction_rate` 以原先答错的题数作分母，`regression_rate` 以原先答对的题数作分母，分母为零时返回 `null` |
| `first_check`、`final_check` | 比较依据正确的题数。`first_all`、`final_all` 还要求其余三个字段全对 |
| `flagged_correct`、`missed_errors` | 首答四项全对却被指出问题的题数、首答四项未全对但被评价器放过的题数。无效反馈单列在 `stops` 中 |
| `historical` | 归档的 SFT 和 STaR 模型复核指标，仅用作历史参照。两组训练预算与 REFINER 不同 |
| `repro/refiner/traces.jsonl` | 每题的模型原文和每轮评价意见，便于定位修改发生在哪一步 |
| `repro/refiner/cases.csv` | 逐题初答和最终得分、改对和改错标记，可用 Excel 打开 |
| `repro/refiner/critic/`、`generator/` | 各自的适配器和训练记录。`generator/exploration.json` 按题保存 `turns`，每回合记录种子、候选、从 0 开始的选择索引及文本反馈 |

## 接口和源代码

聊天页使用 `POST /v1/chat`。每次请求包含当前消息和此前各轮的用户输入、助手回复及模型原文。生成器和评价器都能读取完整会话。复核时，评价器还会收到当前草稿，生成器会收到相应的评价意见。浏览器保留各轮草稿与反馈，支持刷新后续聊、搜索和导出。详见[聊天接口示例](../README.md#自然语言对话接口)。

结构化分析继续支持 `POST /v1/analyze` 和 `POST /v1/review`。复核可传 `feedback` 和 `add`，或在有意见或新增材料时传 `human_only=true`。`refinement.steps` 依次记录草稿和评价意见。`raw` 保留最后一次生成原文，`prediction` 给出解析结果，`audit.answer` 固定为 `null`。详见 [OpenAPI](openapi.json)。

```python
from ts12 import Algorithm, example

service = Algorithm("refiner", model_dir="../Qwen2.5-7B-Instruct",
                    refiner_dir="repro/refiner", max_revisions=1)
sample = example()
first = service.analyze(**sample["analyze"])
print(first["refinement"]["steps"])
edited = service.review(session_id=first["session_id"], **sample["review"], human_only=True)
print(edited["raw"])
```

在已安装依赖的 CUDA 环境中，也可以直接执行 Python 模块。实验命令固定使用上述测试设置。交互服务可用 `--max-revisions` 在 0 至 5 次间设置自动修订上限。

```bash
python -B -X utf8 -u -m ts12.refiner_job run --model-dir ../Qwen2.5-7B-Instruct --out repro/refiner
python -B -X utf8 -u -m ts12.server --backend refiner --model-dir ../Qwen2.5-7B-Instruct --refiner-dir repro/refiner
```

[样本与训练反馈](../ts12/refiner_data.py) · [双角色训练](../ts12/refiner_model.py) · [推理循环](../ts12/refiner.py) · [训练入口与离线评分](../ts12/refiner_job.py) · [模拟测试](../tests/test_refiner.py)
