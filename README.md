# 包 2 · 第 12 项　基于思维链的 TS 推理微调算法

输入航班月报材料，模型提取五类延误分钟数、标注材料编号、比较最大值与次大值，给出首要原因。收到补充材料后，调用方可以在同一会话中复核。接口分别返回**模型原文、解析结果和规则核验结果**。

[接口定义](docs/openapi.json) · [两轮 HTTP 示例](examples/smoke.py) · [实验报告](delivery/Report.pdf) · [逐题结果](delivery/cases.csv) · [训练复现](delivery/README.md)

## 快速演示

完整解压后进入仓库根目录。回放只需 Python 标准库，推荐 Python 3.10–3.12。macOS 和 Linux 可用 `python3` 替换 `python`。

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
| `POST /v1/review` | 复核前次输出 | `session_id` 必填，`feedback` 意见和 `add` 新材料数组可选 |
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

### 如何读结果

| 响应字段 | 含义 |
| --- | --- |
| `backend`、`live`、`model`、`adapter` | 后端、是否实时、模型及本地 LoRA 名称。外部服务的适配器为 `null` |
| `session_id`、`turn`、`case` | 下一轮会话标识、当前轮次、合并后的主题与材料 |
| `raw` | 模型返回的完整文本，复核时保留原文 |
| `prediction` | 解析出的 JSON 对象，解析失败时为 `null`。解析成功也可能有业务错误 |
| `audit` | 独立规则核验的 `status` 和 `answer`。需人工核对时 `answer=null`，另附 `reason` |

`minutes` 和 `refs` 固定按航司运营、极端天气、空域系统、安保、前序飞机晚到排列。材料编号、类别编号均从 1 开始。缺报填 `null`，明确为零填 `0`。`check` 列出最大和次大分钟数，缺报时列出 `null` 和缺报类别。`top` 列出最大正值对应的全部类别，有缺报或全零时为空数组。

规则核验只适用于示例中的受控材料模板。每条材料对应一类和一个分钟数，带「正式订正」的后补材料可覆盖同一项。只有分钟和引用均可核实时才重算比较依据及排名。自由文本或实际来源未经确认时，应由人工复核。

输入上限为主题 160 字符，单条材料和意见各 512 字符，累计材料 1–32 条，请求体 128 KiB。错误体含 `error.code` 和 `error.message`。常见状态码有 400 格式无效、404 会话不存在、409 回放不匹配、413 请求大小异常、415 内容类型不符、422 字段或上下文超限、500 本地推理失败、502 上游服务或输出异常。

## 用新材料实时推理

### 本地 7B

仓库包含 LoRA 适配器，需另备 Qwen2.5-7B-Instruct 基础权重。按 [复现说明](delivery/README.md) 的指定版本准备 CUDA、PyTorch 和依赖。回到仓库根目录，在该 Python 环境中运行以下命令，将路径替换为实际模型目录。

```powershell
python -B -X utf8 -m ts12.server --backend local --model-dir "C:\Models\Qwen2.5-7B-Instruct" --adapter round-2
```

切换为 `--adapter sft` 可调用对照组。两组都在加载时使用 INT8。已在 Windows NVIDIA GPU 上用第二轮 STaR 适配器跑通首次分析与补证复核。训练在离线阶段完成，接口调用不会更新权重。

### 现场大模型服务

部署方提供兼容 Chat Completions 的服务时，设置完整端点和部署名。以下域名仅为占位。需要鉴权时，在启动进程的环境中另行设置 `TS12_API_KEY`，远端携带密钥需使用 HTTPS。请勿提交密钥。

```powershell
$env:TS12_ENDPOINT = 'https://service.example.invalid/v1/chat/completions'
$env:TS12_MODEL = '现场部署的模型名'
python -B -X utf8 -m ts12.server --backend compatible
```

该模式会将本轮材料及会话历史发给指定服务，仅读取 `choices[0].message.content`。只对已获授权的端点使用。`/health` 表示本地服务已就绪，上游是否可用需实际请求确认。目前仅用本地模拟服务验证协议，尚未实测现场 Qwen3.6-27B。7B 的 LoRA 不能直接用于 27B。

接口仅监听本机回环地址，用于单机联调。若需跨机器共享，应由部署方配置网络访问控制和鉴权。

## 结果与复现

需求摘录未定义 TS 的全称。本例用公开航班月度统计构造中文材料、订正和交互反馈，采用 [STaR](https://arxiv.org/abs/2203.14465) 的自生成、提示重试、筛选和微调流程。中间结果用分钟、引用和比较依据表示。可查阅 [训练脚本](delivery/project/run.py)、[实验指标](delivery/scores.json) 与 [数据来源](delivery/README.md)。

主实验使用 14 道训练题、6 道验证题和 21 道测试题。SFT 与两轮 STaR 后的模型在同一组测试题上，首答和复核均为 **8/21**，未观察到自主纠错增益。独立的事后规则核验把两组结果都提高到 **11/21**，此成绩只代表规则辅助效果。大样本路线的阶段记录另存于 `delivery/appendix`，该路线的 STaR 训练未完成。

在仓库根目录可独立执行以下检查。两轮 HTTP 测试使用临时本机端口，测试结束自动关闭。

```bash
python -B -X utf8 examples/smoke.py
python -B -X utf8 -m unittest discover -s tests -v
python -B -X utf8 delivery/verify.py
```

需要实测 GPU 时，给 `examples/smoke.py` 追加 `--model-dir` 和基础模型路径。`delivery/` 保留原始交付文件及其摘要。新接口代码、文档和测试分别在 `ts12/`、`docs/` 和 `tests/`。
