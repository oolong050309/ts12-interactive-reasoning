# TS12 · 基于思维链的 TS 推理微调算法

TS12 使用 Qwen2.5-7B-Instruct 分析航班月报，支持首次分析和多轮复核。模型从编号材料中提取五类延误分钟数，标注引用来源，比较最大值和次大值，给出首要原因。补充材料后，可在同一会话中更新结论。

项目提供 Python 和 HTTP 接口，支持 [REFINER 生成与反馈纠错](docs/REFINER.md)、监督微调（SFT）和两轮 STaR。训练采用 INT8 量化和 LoRA 微调。

[接口定义](docs/openapi.json) · [两轮 HTTP 示例](examples/smoke.py) · [实验报告](delivery/Report.pdf) · [逐题结果](delivery/cases.csv) · [训练复现](delivery/README.md)

## REFINER 训练与交互

生成器输出分钟数、引用、比较依据和排名。评价器检查中间结果，用中文指出错误，生成器根据反馈修订。生成器训练时每题连续交互三回合，汇总损失后更新一次参数。两个角色共用冻结的 Qwen2.5-7B-Instruct，各自训练一套 LoRA。用户可另行提供意见和订正材料。

Windows 项目目录与 `Qwen2.5-7B-Instruct` 目录并列放置在 C 盘。双击 `run_refiner_windows.bat` 训练两个角色并评估 21 道题。完成后双击 `serve_refiner_windows.bat`，在 [交互页](http://127.0.0.1:8765/) 查看各轮草稿和评价。环境、命令和计分方式见 [REFINER 使用说明](docs/REFINER.md)。

## STaR 快速回放

在仓库根目录运行以下命令。回放仅依赖 Python 标准库，推荐 Python 3.10–3.12。macOS 和 Linux 可用 `python3` 替换 `python`。

1. Windows 双击 `start_windows.bat`，或在终端运行 `python -B -X utf8 -m ts12.server`。
2. 在本机浏览器打开 [联调页面](http://127.0.0.1:8765/)，依次点击「提交分析」「提交复核」。按 Ctrl+C 可关闭服务。
3. 第 6 条材料把前序飞机晚到从 930 分钟订正为 93 分钟。模型更新了数值和引用，仍把两个原因列为首位。展开完整响应，可以看到模型给出 `[1,5]`，规则核验给出 `[1]`。此演示不计入测试成绩。

默认 `replay` 模式回放已保存的两轮真实记录，标记 `live=false`。它只接受内置示例，提交新材料会返回 409。需要修改材料时，按下文切换实时模式。没有 Python 时可直接打开 `delivery/index.html` 查看离线实验记录。

## 接入方法

### Python

```python
from ts12 import Algorithm, example

service = Algorithm()  # 回放。实时使用 Algorithm("local", model_dir=模型目录)
sample = example()
first = service.analyze(**sample["analyze"])
second = service.review(session_id=first["session_id"], **sample["review"])
print(second["raw"])
print(second["prediction"])
print(second["audit"])
```

### HTTP

本机服务默认地址为 `http://127.0.0.1:8765`，POST 请求使用 UTF-8 JSON。可将 [OpenAPI 3.0.3 文件](docs/openapi.json) 导入接口调试工具。

| 请求 | 用途 | 输入 |
| --- | --- | --- |
| `GET /health` | 查看服务模式和模型配置 | 无 |
| `GET /v1/example` | 取首次分析和补交材料示例 | 无 |
| `POST /v1/analyze` | 首次分析，创建会话 | `subject` 主题，`records` 材料字符串数组 |
| `POST /v1/review` | 复核前次输出 | `session_id` 必填，`feedback` 意见和 `add` 新材料数组可选，REFINER 还可传 `human_only` |
| `GET /openapi.json` | 获取完整接口定义 | 无 |

启动服务后，在另一个 PowerShell 窗口运行以下示例。请求体按 UTF-8 发送，兼容 Windows PowerShell。

```powershell
$base = 'http://127.0.0.1:8765'
$sample = Invoke-RestMethod "$base/v1/example"
function Invoke-TS12Post($path, $data) {
    $json = ConvertTo-Json -InputObject $data -Depth 10 -Compress
    Invoke-RestMethod -Method Post -Uri "$base/v1/$path" -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($json))
}
$first = Invoke-TS12Post 'analyze' $sample.analyze
$second = Invoke-TS12Post 'review' @{
    session_id = $first.session_id
    feedback = $sample.review.feedback
    add = $sample.review.add
}
$second | ConvertTo-Json -Depth 10
```

实时模式只传 `session_id` 即可请求独立复核。每次返回新的 `session_id`，继续对话时使用最新值。会话只保存在当前服务进程内，标识有效期 30 分钟，最多保留 128 个标识，满额淘汰最早的标识。每条对话最多 8 轮，模型上下文可能先达到上限。

### 响应字段

| 响应字段 | 含义 |
| --- | --- |
| `backend`、`live`、`model`、`adapter` | 后端、是否实时、模型及本地 LoRA 名称。外部服务的适配器为 `null` |
| `session_id`、`turn`、`case` | 下一轮会话标识、当前轮次、合并后的主题与材料 |
| `raw` | 模型返回的完整文本，复核时保留原文 |
| `prediction` | 解析出的 JSON 对象，解析失败时为 `null`。解析成功也可能有业务错误 |
| `refinement` | REFINER 的初稿、逐轮反馈与修订结果、停止原因 |
| `audit` | REFINER 返回停止状态和说明，`answer=null`。其他后端单列规则核验结果 |

`minutes` 和 `refs` 固定按航司运营、极端天气、空域系统、安保、前序飞机晚到排列。材料编号、类别编号均从 1 开始。缺报填 `null`，明确为零填 `0`。`check` 列出最大和次大分钟数，缺报时列出 `null` 和缺报类别。`top` 列出最大正值对应的全部类别，有缺报或全零时为空数组。

规则核验只适用于示例中的受控材料模板。每条材料对应一类和一个分钟数，带「正式订正」的后补材料可覆盖同一项。只有分钟和引用均可核实时才重算比较依据及排名。自由文本或实际来源未经确认时，应由人工复核。

输入上限为主题 160 字符，单条材料和意见各 512 字符，累计材料 1–32 条，请求体 128 KiB。错误体含 `error.code` 和 `error.message`。常见状态码有 400 格式无效、404 会话不存在、409 回放不匹配、413 请求大小异常、415 内容类型不符、422 字段或上下文超限、500 本地推理失败、502 上游服务或输出异常。

## 用新材料实时推理

### 本地 7B

仓库包含 LoRA 适配器，需另备 Qwen2.5-7B-Instruct 基础权重。按 [复现说明](delivery/README.md) 的指定版本准备 CUDA、PyTorch 和依赖。回到仓库根目录，在该 Python 环境中运行以下命令，将路径替换为实际模型目录。

```powershell
python -B -X utf8 -m ts12.server --backend local --model-dir "C:\Models\Qwen2.5-7B-Instruct" --adapter round-2
```

`--adapter round-2` 加载第二轮 STaR 适配器，`--adapter sft` 加载 SFT 对照组。两组都以 INT8 加载基础模型。推理过程中权重保持不变。

### 兼容 Chat Completions 的外部服务

`TS12_ENDPOINT` 指定完整请求地址，`TS12_MODEL` 指定服务端的模型名称。以下示例使用占位值。需要鉴权时，通过环境变量 `TS12_API_KEY` 提供密钥，携带密钥访问远程服务时使用 HTTPS。

```powershell
$env:TS12_ENDPOINT = 'https://service.example.invalid/v1/chat/completions'
$env:TS12_MODEL = 'your-model-id'
python -B -X utf8 -m ts12.server --backend compatible
```

`compatible` 模式将材料和会话历史发送到指定端点，读取响应中的 `choices[0].message.content`。模型由外部服务加载，本地 LoRA 适配器不参与推理。`GET /health` 只报告本地服务状态。

HTTP 接口仅监听本机回环地址 `127.0.0.1`，默认端口为 `8765`。

## SFT 和 STaR 的归档结果与复现

数据集基于公开的航班月度统计构造中文材料、订正记录和交互反馈。[STaR](https://arxiv.org/abs/2203.14465) 训练先由模型生成答案，失败后提供首位类别提示并重试。仅保留分钟数、引用、比较依据和首位类别均正确的样本，移除提示后进行微调。

[训练脚本](delivery/project/run.py) · [实验指标](delivery/scores.json) · [数据来源](delivery/README.md)

主实验使用 14 道训练题、6 道验证题和 21 道测试题。评分要求五类分钟数、材料引用和首位类别全部正确。

| 训练方法 | 首答正确 | 复核正确 | 复核后追加规则核验 |
| --- | ---: | ---: | ---: |
| SFT | 8/21 | 8/21 | 11/21 |
| STaR 第 2 轮 | 8/21 | 8/21 | 11/21 |

两组在独立复核时均未改正首答错误。事后规则核验各修正了 3 道排名错误，结果单独统计。`delivery/appendix/` 保存另一组 SFT 训练记录和第一轮 STaR 的部分候选样本，不计入主实验。

在仓库根目录可独立执行以下检查。两轮 HTTP 测试使用临时本机端口，测试结束自动关闭。

```bash
python -B -X utf8 examples/smoke.py
python -B -X utf8 -m unittest discover -s tests -v
python -B -X utf8 delivery/verify.py
```

在 GPU 上运行两轮推理测试时，给 `examples/smoke.py` 追加 `--model-dir` 和基础模型路径。
