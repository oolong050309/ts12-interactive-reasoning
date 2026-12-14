# 包 2 · 第 12 项　基于思维链的 TS 推理微调算法

**航班月度延误归因复核 | Qwen2.5-7B-Instruct | INT8 · LoRA · 两轮 STaR**

## 直接演示

请先完整解压。在浏览器打开 `index.html`，可以离线查看模型真实输出，无须安装 Python、登录服务或加载显卡。三页实验报告见 `Report.pdf`。逐题记录在 `cases.csv`，其中共 42 行数据，每道题有两种模型的独立结果。

1. “逐题复核”默认打开正式订正案例。题面旧值为 102 分钟、来源为材料 2。模型根据材料 6 更新为 85 分钟。分别点击两个模型查看原始首答和复核。
2. “STaR 如何学习”展示实际训练中的一次重试成功和一次拒收。重试时提供正确首位，训练时去掉这个额外提示。
3. “新增证据演示”展示同一会话前后两次真实调用。补交材料 6 后，前序飞机晚到由 930 订正为 93 分钟。STaR 更新了数字和引用，但把两类并列为首位。附加的规则核验将首位修正为单独的航司运营。此案例不纳入测试成绩。
4. “对照结果”查看所有七类任务。点击“数字正确、排名错误”案例，再展开原文下的核验区域，可分别查看模型输出和规则处理。

回放页面读取内嵌的实验记录。对新材料实时推理请使用下方 GPU 命令。正式反馈、中文材料、旧答案及故意加入的错误由程序构造，月度分钟数取自公开统计。需求摘录未给出 TS 的全称，项目采用上述业务场景作为功能示例。

## 核验交付结果

解压根目录下使用 Python 3.10 至 3.12（实测 3.12），只用标准库，不修改原始成绩。

```powershell
python -B -X utf8 verify.py
python -B -X utf8 check_evidence.py
```

校验程序检查文件摘要、数据重建、机场互斥、样本编号、适配器和目标指纹。它从原始输出重新计算两轮样本筛选、21 题配对成绩和独立附录的阶段统计。只有包含在 `SHA256SUMS.txt` 中的原始文件会校验摘要。请在副本中修改代码。

- 初测划分按已有随机种子固定的题库顺序取训练 14 题、验证 6 题、测试 7 题。七类训练各 2 题。验证集缺整行缺报类型。
- 保持模型权重不变，逐类再取后两道测试题，共新增 14 题，合计 21 题。两个模型均使用完全相同的题目，各自复核自己的首答。扩测在小样本试跑之后进行，全部结果保留。
- SFT 学习 14 份参考答案。STaR 第一轮收录 7 份，第二轮收录 6 份。提示重试只用于训练题。复核测试不引入新标签。
- 主评分同时核对 minutes、refs、top，比较依据 check 单独计数。两组首答和复核各为 8/21，未出现错改对或对改错。事后规则辅助两组各为 11/21，属于在同一批样本上分析失败后新增的结果，不能解释为大模型自主纠错提升。10 题需要人工核对，仍保留在分母中。
- 独立附录含另一条实验路线的完整 SFT 适配器、14,051 题训练记录与第一轮生成的前 10,162 条快照。其中严格答案正确 740 条，连同比较依据都正确 476 条。该快照只覆盖训练集的一部分，未完成该路线的两轮 STaR，不与主实验混用。快照截取在暂停任务前。

## 对话接口和可复现训练

使用 Windows、支持 BF16 的 NVIDIA GPU、Python 3.12 和 CUDA 版 PyTorch。实测 RTX 4080 Laptop 12 GB。包内有训练好的 LoRA，基础权重另取 [Qwen2.5-7B-Instruct 指定版本](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28)。使用原始四个 safetensors 分片、索引、配置和分词器，加载时动态量化。已下载时直接指向原目录。

在解压目录打开 PowerShell。新环境可按下列步骤安装，已有可用环境可跳过。指令以 C 盘为工作盘。

```powershell
py -3.12 -m venv .venv
$py = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $py -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
& $py -m pip install -r project\requirements.txt
$model = 'C:\Models\Qwen2.5-7B-Instruct'
```

将上方模型路径设为本机真实目录。以下脚本分别运行正式订正示例、分析自选问题、在原会话追加证据，以及单独执行规则核验。

```powershell
& $py -B -X utf8 project\app.py --local $model --out-dir project\runs\pilot --adapter round-2 demo --out demo.json
& $py -B -X utf8 project\app.py --local $model --out-dir project\runs\pilot --adapter round-2 analyze project\examples\flip-initial.json --out first.json
& $py -B -X utf8 project\app.py --local $model --out-dir project\runs\pilot --adapter round-2 review first.json --add '正式订正：前序飞机晚到累计延误93分钟。' --feedback '请依据正式订正更新结论。' --out second.json
& $py -B -X utf8 check_evidence.py second.json
```

省略 review 的 --add 和 --feedback 时执行中性复核。换为 sft 可演示对照组。普通业务材料用 UTF-8 JSON 提供 subject 和 records，格式参考上述样例。规则辅助仅支持项目的受控模板，每条材料对应一个类别和一个分钟数，正式订正覆盖同项。材料、引用或格式不符时须转人工复核。

若需从头复现实验，以下命令使用新的输出目录。训练程序的 --pilot 只跑初测，第二条命令锁定同样的两组适配器后扩测。不要省略 --pilot，否则将运行完整题库。不同硬件、库版本或重训可能产生数值差异。

```powershell
$root = (Get-Location).Path
& $py -B -X utf8 project\run.py --pilot --local $model --out "$root\repro\pilot"
& $py -B -X utf8 extend_test.py --model $model --pilot "$root\repro\pilot" --out "$root\repro\delivery"
```

项目根目录的报告、回放和 scores.json 对应随包封存的实际运行。复现实验的新结果请看 repro 下的独立目录。适配器元数据中的本机绝对路径已替换为可移植的模型名，权重本身与原始输出未改动。

## 文件导航

| 位置 | 内容 |
|---|---|
| project/source 与 project/data | 原始公开快照、许可、机场划分、题库与标准答案 |
| project/scenarios.py、common.py、core.py | 业务题构造、对话、证据定位和评分 |
| project/protocol.py、training.py、engine.py | STaR、LoRA 训练、INT8 加载及生成 |
| project/run.py、app.py、report.py | 训练入口、多轮应用、初测复算 |
| project/runs/pilot | 三份 LoRA、训练题、初测 7 题及其报告 |
| project/runs/delivery | 固定扩测清单、14 道新增题的双轮输出、额外演示、合并指标 |
| extend_test.py、verify.py | 补充评测与完整离线重算 |
| check_evidence.py | 与原始模型输出分离的事后核验 |
| appendix | 独立的大样本实验快照，不参与 21 题主对照 |

## 资料来源

- [STaR 原论文与 Algorithm 1](https://arxiv.org/pdf/2203.14465) 给出自生成、提示重试和筛选微调的思路。本项目采用结构化中间字段和业务核验规则。
- [CoT 论文](https://arxiv.org/abs/2201.11903) 与 [LoRA 论文](https://arxiv.org/abs/2106.09685)。
- [OpenIntro airline_delay](https://openintrostat.github.io/usdata/reference/airline_delay.html)，原始统计来自美国运输统计局 BTS。随包保留上游快照与许可文本。
- [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)，基础模型另行获取。
