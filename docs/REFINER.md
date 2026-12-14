# 第 12 项 · REFINER 训练和交互复核

REFINER 用两个角色处理同一份航班月报。生成器写出分钟数、证据编号、比较依据和结论。评价器对照原材料检查整份草稿，指出需要复核的步骤。生成器读到反馈后重新作答。用户也可以补充材料，或直接向生成器提出修改意见。

## Windows 启动

将压缩包解压到原来的 `C:\Users\<用户名>\TS12_INT8\`。基础模型目录和项目目录应处于同一级，避免多套一层文件夹。

```text
TS12_INT8\
  Qwen2.5-7B-Instruct\                 原有模型配置、分词器和权重
  packages\                            原有依赖目录（如有）
  ts12-star-reasoning-refiner\
    run_refiner_windows.bat             训练和评估
    serve_refiner_windows.bat           交互服务
    ts12\
    delivery\
```

1. 双击 `run_refiner_windows.bat`。程序依次训练评价器、训练生成器、执行 21 题评估。命令行显示各阶段进度。等待退出码为 0，查看 `repro\refiner\metrics.json` 和 `cases.csv`。
2. 训练进程结束后，双击 `serve_refiner_windows.bat`。出现服务地址后打开 [本地交互页](http://127.0.0.1:8765/)。同一块显卡上请依次运行训练和服务。
3. 点「提交分析」查看初稿和评价意见。点「提交复核」可加入第 6 条正式订正材料。勾选「仅按人工反馈修订一次」时会跳过自动评价。按 Ctrl+C 关闭服务。

如需分阶段执行，在项目根目录打开 PowerShell，按需要选择一条命令。

```powershell
.\run_refiner_windows.bat check
.\run_refiner_windows.bat train
.\run_refiner_windows.bat evaluate
.\serve_refiner_windows.bat
```

`check` 核对模型文件、配置摘要和数据切分，不加载权重。`train` 只训练，`evaluate` 仅使用已训练的适配器评估。双击运行等价于 `run`。同一目录重复启动会从中断点继续，已完成的步骤和题目会复用。训练按每 5 步、探索按每一步、评估按每道题保存。若模型、代码或配置变更，使用新目录以隔离结果。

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
| 生成器纠错学习 | 对 14 个案例做 3 轮探索。每次用当前生成器按 `top_p=0.5` 采样 2 份候选，随机选择一份，与训练标签比较得到反馈，再以标准答案为监督目标 | 生成器 LoRA |
| 自动评估 | 生成初稿，调用训练好的评价器。如有可用的错误反馈，生成器最多修订 1 次。对变更后的草稿再次评价以记录状态 | 无 |
| 人工交互 | 合并新材料，将上轮模型输出和本轮意见送入生成器，可选继续自动评价 | 无 |

原文使用不同模型和数据集，预热阶段使用部分训练样本。这里为小规模试验使用全部 14 道训练题预热，保留 6 道验证题，不做验证集选模。两个角色训练相互独立，学习率 `0.0001`，LoRA 在最后一层的线性投影上训练，秩为 8，缩放参数为 16。复用已有 PyTorch 引擎，只对目标回复计算交叉熵。

**自动复核示例**　若评价器返回 `{"field":"refs","position":5,"error":"replace"}`，含义是第 5 类「前序飞机晚到」的证据编号可能有误。生成器会结合草稿和材料重新提取证据、比较分钟数并生成完整结果。反馈没有给出正确的材料编号或结论。

评价器回复 `No hint` 表示它没有发现问题，可能存在漏判。程序也会在达到修订上限、生成器重复作答或反馈不符合协议时停止。REFINER 推理路径中，Python 负责传递文本、检查反馈结构及控制循环，不调用历史规则核验器改写结果。训练标签只参与构造训练监督。测试标签仅在模型轨迹写完后用于评分。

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
| `repro/refiner/critic/`、`generator/` | 各自的适配器和训练记录。`generator/exploration.json` 保存候选、选择索引和训练反馈 |

## 接口和源代码

用训练目录启动的 HTTP 服务沿用 `POST /v1/analyze` 和 `POST /v1/review`。复核可传 `feedback` 和 `add`，或在有意见或新增材料时传 `human_only=true`。`refinement.steps` 依次记录草稿和评价意见。`raw` 保留最后一次生成原文，`prediction` 给出解析结果，`audit.answer` 固定为 `null`。详见 [OpenAPI](openapi.json)。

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
