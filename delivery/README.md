# TS12 · 实验数据与训练复现

**航班月度延误归因复核 | Qwen2.5-7B-Instruct | INT8 · LoRA · 两轮 STaR**

## 离线回放

以下路径均相对于仓库中的 `delivery/` 目录。在浏览器打开 `index.html` 即可离线查看保存的模型输出，无须 Python 或 GPU。[实验报告](Report.pdf) 汇总训练流程和测试结果。[逐题记录](cases.csv) 共 42 行，包含两组模型在 21 道题上的输出。

1. “逐题复核”默认打开正式订正案例。题面旧值为 102 分钟、来源为材料 2。模型根据材料 6 更新为 85 分钟。分别点击两个模型查看原始首答和复核。
2. “STaR 如何学习”展示实际训练中的一次重试成功和一次拒收。重试时提供正确首位，训练时去掉这个额外提示。
3. “新增证据演示”展示同一会话前后两次真实调用。补交材料 6 后，前序飞机晚到由 930 订正为 93 分钟。STaR 更新了数字和引用，但把两类并列为首位。附加的规则核验将首位修正为单独的航司运营。此案例不纳入测试成绩。
4. “对照结果”查看所有七类任务。点击“数字正确、排名错误”案例，再展开原文下的核验区域，可分别查看模型输出和规则处理。

月度延误分钟数来自公开统计。程序根据这些数据构造中文材料、旧答案、错误示例和补充反馈。

## 复算实验结果

在 `delivery/` 目录中使用 Python 3.10 至 3.12 运行校验脚本。脚本仅依赖标准库。

```powershell
python -B -X utf8 verify.py
python -B -X utf8 check_evidence.py
```

校验程序检查文件摘要、数据重建、机场互斥、样本编号、适配器和目标指纹。它从原始输出重新计算两轮样本筛选、21 题配对成绩和独立附录的阶段统计。文件摘要的校验范围见 `SHA256SUMS.txt`。

- 初测划分按已有随机种子固定的题库顺序取训练 14 题、验证 6 题、测试 7 题。七类训练各 2 题。验证集缺整行缺报类型。
- 保持模型权重不变，逐类再取后两道测试题，共新增 14 题，合计 21 题。两个模型均使用完全相同的题目，各自复核自己的首答。
- SFT 学习 14 份参考答案。STaR 第一轮收录 7 份，第二轮收录 6 份。提示重试只用于训练题。复核测试不引入新标签。
- 主评分同时核对 minutes、refs、top，比较依据 check 单独计数。两组首答和复核各为 8/21，未出现错改对或对改错。根据错误分析补充规则核验后，两组在同一批题上各答对 11/21。规则辅助结果单列，10 道转人工核对的题保留在分母中。
- 独立附录含另一条实验路线的完整 SFT 适配器、14,051 题训练记录与第一轮生成的前 10,162 条快照。其中严格答案正确 740 条，连同比较依据都正确 476 条。快照仅覆盖第一轮的部分训练样本，不参与主实验评分。

## 对话接口和可复现训练

实验环境为 Windows、RTX 4080 Laptop 12 GB、Python 3.12 和 CUDA 版 PyTorch。仓库提供 LoRA 适配器，基础权重使用 [Qwen2.5-7B-Instruct 指定版本](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28)。使用原始四个 safetensors 分片、索引、配置和分词器，加载时动态量化。已下载时直接指向原目录。

在 `delivery/` 目录打开 PowerShell，创建虚拟环境并安装依赖。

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

`Report.pdf`、`index.html` 和 `scores.json` 对应仓库中保存的实验记录。复现实验的输出写入 `repro/` 目录。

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
