# TS12 · 基于思维链的 TS 推理微调与多轮纠错

TS12 用自然语言对话分析航班延误。用户可以提交月报、追问证据、补充订正，模型据此更新分析。每次分析可以展开查看五类延误分钟数、材料引用、最大值与次大值，以及首位原因的变化。

项目以 Qwen2.5-7B-Instruct 为底座，采用 INT8 加载和 LoRA 微调。训练数据来自公开的 [OpenIntro airline_delay 航班月度统计](https://openintrostat.github.io/usdata/reference/airline_delay.html)。项目将公开统计加工为中文月报、订正和反馈示例，保留数据来源、许可与构造方法，未接入内部业务数据。

[REFINER 使用说明](docs/REFINER.md) · [接口定义](docs/openapi.json) · [结构化接口示例](examples/smoke.py) · [SFT 与 STaR 报告](delivery/Report.pdf) · [数据与复现](delivery/README.md)

## 打开聊天页面

在 Windows 上解压到 C 盘，按用途选择一个入口。实时模式需要本地 Python 环境、CUDA 和与项目目录并列的 `Qwen2.5-7B-Instruct` 目录。详见 [Windows 环境配置](docs/REFINER.md#windows-启动)。

| 启动入口 | 聊天方式 | 所需文件 |
| --- | --- | --- |
| `serve_chat_windows.bat` | 自由输入、连续追问和订正 | 本地 7B 基础模型和随包提供的 STaR 第二轮适配器 |
| `serve_refiner_windows.bat` | 自由对话，额外展示初稿、评价和修订过程 | 本地 7B 基础模型和训练生成的 REFINER 双适配器 |
| `start_windows.bat` | 逐轮回放两条固定消息 | Python 标准库及归档记录 |

出现服务地址后，打开 [TS 推理助手](http://127.0.0.1:8765/)。按 Enter 发送，Shift + Enter 换行，按 Ctrl+C 关闭服务。三个入口均只启动服务。单独运行 `run_refiner_windows.bat` 才会训练并评估 REFINER。

### 用自然语言追问

实时模式下，可选择「填入示例」，也可直接描述情况。下面三条消息可以在同一个对话中依次发送。

1. 这份月报里，航司运营延误 261 分钟，极端天气 0 分钟，空域系统 3 分钟，安保 0 分钟，前序飞机晚到 930 分钟。主要原因是什么？
2. 刚收到正式订正，前序飞机晚到应该是 93 分钟，其他数字不变。请更新分析。
3. 这次用了哪条新证据？请解释和第一次分析相比，结论有没有变化。

展开「中间结果」可对照本次和上次分析。实时聊天以用户发言轮次标记证据，一轮可以包含多项数据。REFINER 会在生成初稿后调用评价器，让生成器结合中文反馈修订。后续轮次可以关闭「自动复核」，只让生成器处理用户意见。聊天期间模型参数保持不变。

### 历史记录

- 每段对话独立保存。左侧可搜索标题和问答、重命名或删除。页面刷新或服务重启后，在同一浏览器、同一地址和相同模型配置下可继续交流。
- 浏览器在本机保存已完成的每轮问答、时间、模型原文、中间结果和服务返回的复核记录。右上角可导出单段 JSON，左下角「管理本地记录」可导出全部。更换设备、关闭隐私窗口或清理站点数据前请先备份。
- 每次发送都会带上当前对话的完整问答和模型原文。历史过长时页面会提示新建对话，已保存的记录仍可查看。切换到其他后端、模型或适配器时，旧对话仅供查阅。选择 `compatible` 模式会将当前对话交给配置的外部服务。

### 离线回放

在仓库根目录运行 `python -B -X utf8 -m ts12.server` 也可以启动回放。推荐 Python 3.10–3.12，macOS 和 Linux 可用 `python3` 替换 `python`。在聊天页连续点击两次发送箭头，查看 STaR 已归档的初次分析和正式订正。`live=false` 时只接受内置消息，其他输入返回 409。

运行 `python -B -X utf8 examples/export_preview.py TS12.html` 可把回放和界面打包到一个 HTML 文件。将文件复制到其他设备后，用浏览器直接打开即可。

回放中，模型把前序飞机晚到从 930 分钟更新为 93 分钟，仍把两个原因列为首位。展开中间结果可看到原始输出。该示例不计入测试成绩。历史规则核验结果单独保留在结构化接口中。

## 自然语言对话接口

`GET /v1/chat/example` 返回两条示例消息。`POST /v1/chat` 接受当前的 `message` 和按时间排列的 `history`，无需服务端会话标识。Python 调用方式如下。

```python
from ts12 import Algorithm, chat_example

service = Algorithm()  # 使用归档回放，也可换成 local 或 refiner 后端
history = []
for message in chat_example()["messages"]:
    result = service.chat(message=message, history=history)
    print(result["reply"])
    history.append({"user": message, "assistant": result["reply"], "raw": result["raw"]})
```

`reply` 是聊天页显示的文字，`raw` 是模型原文。对结构化分析，页面用模型给出的字段组织中文回复，保留 `prediction` 及原文供核对。普通答疑可以直接返回文本。REFINER 的 `refinement.steps` 包含本轮草稿和反馈，后续轮次可传 `human_only=true` 跳过自动评价。

单条用户消息最多 4096 字符，每次请求最多包括 127 轮历史，HTTP 请求体最大 128 KiB。本地模型当前配置的 2048 个 token 包含输入和预留的生成空间，实际可用轮数取决于内容长度。超出上下文时返回 `context_too_long`，不会自动删减先前消息。

## 结构化分析与复核接口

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

结构化复核在实时模式下只传 `session_id` 即可请求独立复核。每次返回新的 `session_id`，继续对话时使用最新值。会话只保存在当前服务进程内，标识有效期 30 分钟，最多保留 128 个标识，满额淘汰最早的标识。该接口每个会话最多 8 轮。聊天页面使用独立的 `/v1/chat` 接口。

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
