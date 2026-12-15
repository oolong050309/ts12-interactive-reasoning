# TS12 对话与复核接口

[返回首页](../README.md) · [Windows 环境与推理](REFINER.md) · [OpenAPI 3.0.3](openapi.json)

网页使用 `/v1/chat` 传递对话历史。程序需要按材料编号逐条提交数据时，可以先调用 `/v1/analyze`，再通过 `/v1/review` 增补证据。服务只监听本机，评价器 V2 使用 `8766` 端口，示例、单独的生成器及双角色重训使用 `8765`。

## 数据示例

数据示例读取实测题 `bts-2243-supersede`。`example_stage=record` 表示第一步，`raw` 是题面提供的原月报记录。`example_stage=review` 表示第二步，`raw` 为 V2 测试记录中的模型答复，`refinement` 为已保存的复核过程。两步均标记 `live=false`。实时服务对新问题重新生成回答。

## 自然语言对话接口

`GET /health` 的 `profiles` 列出可用于聊天的配置。网页将选中配置的 `[backend, model, adapter]` 用 `JSON.stringify` 序列化，再用 `encodeURIComponent` 编码后写入 `X-TS12-Profile` 请求头。找不到完全匹配的配置时返回 409。省略请求头时使用默认配置。结构化分析和复核接口仍使用默认配置。

`GET /v1/chat/example` 返回两条示例消息。`POST /v1/chat` 接受当前的 `message` 和按时间排列的 `history`，无需服务端会话标识。Python 调用方式如下。

```python
from ts12 import Algorithm, chat_example

service = Algorithm()  # 使用已保存的示例，实时配置见下文
history = []
for message in chat_example()["messages"]:
    result = service.chat(message=message, history=history)
    print(result["reply"])
    history.append({"user": message, "assistant": result["reply"], "raw": result["raw"]})
```

`reply` 是接口返回的回复，`raw` 保留相应的原始内容。页面简化了回复中的固定提示语，用表格展示结构化数据。导出记录和后续请求保留原始回复及模型原文。普通答疑可以直接返回文本。REFINER 的 `refinement.steps` 包含本轮草稿和反馈，后续轮次可传 `human_only=true` 跳过自动评价。

单条用户消息最多 4096 字符，每次请求最多包括 127 轮历史，HTTP 请求体最大 128 KiB。本地模型当前配置的 2048 个 token 包含输入和预留的生成空间，实际可用轮数取决于内容长度。超出上下文时返回 `context_too_long`，不会自动删减先前消息。

## 结构化分析与复核接口

### Python

```python
from ts12 import Algorithm, example

service = Algorithm()  # 使用保存的示例，实时配置见下文
sample = example()
first = service.analyze(**sample["analyze"])
second = service.review(session_id=first["session_id"], **sample["review"])
print(second["raw"])
print(second["prediction"])
print(second["audit"])
```

### HTTP

以下以 `start_windows.bat` 的示例服务为例。使用 `serve_critic_windows.bat` 时将端口改为 `8766`。POST 请求使用 UTF-8 JSON。可将 [OpenAPI 3.0.3 文件](openapi.json) 导入接口调试工具。

| 请求 | 用途 | 输入 |
| --- | --- | --- |
| `GET /health` | 查看服务模式和模型配置 | 无 |
| `GET /v1/chat/example` | 获取两轮预设消息 | 无 |
| `POST /v1/chat` | 续接自然语言对话 | `message`、`history`，REFINER 可选 `human_only` |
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
| `raw` | 结果原文。数据示例的第一步为题面原始记录 |
| `prediction` | 解析出的 JSON 对象，解析失败时为 `null`。解析成功也可能有业务错误 |
| `refinement` | REFINER 的初稿、逐轮反馈与修订结果、停止原因 |
| `audit` | REFINER 和数据示例返回处理状态，`answer=null`。生成器单独运行或外部服务模式下，结构化接口单列规则核验结果 |

`minutes` 和 `refs` 固定按航司运营、极端天气、空域系统、安保、前序飞机晚到排列。材料编号、类别编号均从 1 开始。缺报填 `null`，明确为零填 `0`。`check` 列出最大和次大分钟数，缺报时列出 `null` 和缺报类别。`top` 列出最大正值对应的全部类别，有缺报或全零时为空数组。

规则核验只适用于示例中的受控材料模板。每条材料对应一类和一个分钟数，带「正式订正」的后补材料可覆盖同一项。只有分钟和引用均可核实时才重算比较依据及排名。自由文本或实际来源未经确认时，应由人工复核。

输入上限为主题 160 字符，单条材料和意见各 512 字符，累计材料 1–32 条，请求体 128 KiB。错误体含 `error.code` 和 `error.message`。常见状态码有 400 格式无效、404 会话不存在、409 示例或模型配置不匹配、413 请求大小异常、415 内容类型不符、422 字段或上下文超限、500 本地推理失败、502 上游服务或输出异常。

## 用新材料实时推理

### 本地 7B

使用 Windows 版 [REFINER 与评价器 V2](REFINER.md) 时，按训练指南准备基础模型和依赖。在项目根目录启动服务。

```powershell
.\serve_critic_windows.bat
```

### 只运行生成器

启动 `serve_chat_windows.bat`，或在已安装依赖的环境中执行下列命令。此模式只加载 [V2 对照所用的生成器](../baseline/critic-v2/generator)，可单独观察生成器对用户意见的响应。

```powershell
python -B -X utf8 -m ts12.server --backend local --model-dir "..\Qwen2.5-7B-Instruct"
```

### 兼容 Chat Completions 的外部服务

`TS12_ENDPOINT` 指定完整请求地址，`TS12_MODEL` 指定服务端的模型名称。以下示例使用占位值。需要鉴权时，通过环境变量 `TS12_API_KEY` 提供密钥，携带密钥访问远程服务时使用 HTTPS。

```powershell
$env:TS12_ENDPOINT = 'https://service.example.invalid/v1/chat/completions'
$env:TS12_MODEL = 'your-model-id'
python -B -X utf8 -m ts12.server --backend compatible
```

`compatible` 模式将材料和会话历史发送到指定端点，读取响应中的 `choices[0].message.content`。模型由外部服务加载，本地 LoRA 适配器不参与推理。`GET /health` 只报告本地服务状态。

HTTP 接口仅监听 `127.0.0.1`。
