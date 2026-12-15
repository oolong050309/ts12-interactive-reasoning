"""Regenerate the API contract from the checked in demonstration and field limits."""
import json
import sys
from pathlib import Path

base = Path(__file__).resolve().parent
sys.path.insert(0, str(base.parent))
from ts12 import chat_example, example

s = {"type": "string"}
n = {"type": "integer"}
nullable = {"type": "integer", "nullable": True}
def obj(props, fields=None):
    return {"type": "object", "properties": props, "required": list(props) if fields is None else fields, "additionalProperties": False}
def arr(item, lo=0, hi=32):
    return {"type": "array", "items": item, "minItems": lo, "maxItems": hi}
def text(limit):
    return {"type":"string", "minLength":1,"maxLength":limit,"pattern":r"\S"}
def ref(name):
    return {"$ref":"#/components/schemas/"+name}
def content(name):
    return {"application/json":{"schema":ref(name)}}
def endpoint(name,summary,output,input_name=None,description=None):
    errors=[400,404,409,413,415,422,500,502] if input_name else []
    if input_name == "Chat":
        errors.remove(404)
    desc={400:"JSON 无效或字段重复",404:"会话不存在或已过期",409:"示例回放不匹配",413:"请求体大小异常",415:"需 application/json",422:"参数或上下文越界",500:"本地推理异常",502:"外部服务异常或生成失败"}
    responses={"200":{"description":"调用成功","content":content(output)}}
    for e in errors:
        responses[str(e)]={"description":desc[e],"content":content("Error")}
    op=dict(operationId=name,summary=summary,responses=responses)
    if input_name == "Chat":
        responses["409"]["description"]="回放不匹配或页面使用的服务配置已变更"
        op["parameters"]=[{"name":"X-TS12-Profile","in":"header","schema":s,
                           "description":"可选。从 /health 的 profiles 中选择一项，将 [backend,model,adapter] "
                                         "按 JSON.stringify 序列化后用 encodeURIComponent 编码。未指定时使用默认配置。"}]
    if description: op["description"]=description
    if input_name: op["requestBody"]=dict(required=True,content=content(input_name))
    return {"post" if input_name else "get":op}

case=obj(dict(subject=text(160),records=arr(text(512),1)))
review=obj(dict(session_id=text(100),feedback=text(512),add=arr(text(512)),
    human_only={"type":"boolean","description":"REFINER 可设为 true，仅按人工意见或补充材料修订一次。"}),["session_id"])
meta=dict(backend={"type":"string","enum":["local","replay","compatible","refiner"]},live={"type":"boolean"},model=s,adapter={"type":"string","nullable":True})
answer=obj(dict(minutes=arr(nullable,5,5),refs=arr(nullable,5,5),top=arr(n,0,5),check=arr(nullable,2,6)))
answer["nullable"]=True
chat_sample = chat_example()
prediction = {"type":"object","nullable":True,"additionalProperties":True,
              "description":"模型返回的 JSON 对象，字段可能有误。纯文本回复或解析失败时为 null。"}
chat_pair = obj(dict(
    user=dict(text(4096), description="该轮发送的用户原文。"),
    assistant=dict(text(16384), description="该轮响应的 reply，保留原文。"),
    raw=dict(text(16384), description="该轮响应的 raw，即使与 reply 相同也需保留。"),
))
chat = obj(dict(
    message=dict(text(4096), description="本轮的自然语言问题、补充材料或复核意见。"),
    history=dict(arr(ref("ChatPair"), 0, 127),
                 description="按时间正序传入此前全部对话，首轮可省略。"),
    human_only={"type":"boolean", "default":False,
                "description":"仅 REFINER 的后续对话可设为 true，按用户意见修订一次并跳过自动评价。"},
), ["message"])
stage = dict(type="string", enum=["record", "review"], description="数据示例的原始记录或 V2 实测复核。")
chat_output = obj(dict(
    **meta,
    turn=dict(n, minimum=1, maximum=128, description="本轮序号，等于历史轮数加一。"),
    reply=dict(text(16384), description="向用户展示的中文回复。"),
    raw=dict(text(16384), description="当前原文。示例第一步为题目提供的原始记录，第二步是 V2 实测结果。"),
    example_stage=stage, prediction=prediction, audit=ref("Audit"), refinement=ref("Refinement"),
), [*meta,"turn","reply","raw","prediction"])
schemas={
    "ChatExample":dict(obj({"messages":arr(text(4096),2,2)}), example=chat_sample),
    "ChatPair":chat_pair,
    "Chat":dict(chat, example={"message":chat_sample["messages"][0]}),
    "ChatOutput":chat_output,
    "Analyze":dict(case,example=example()["analyze"]),
    "Review":dict(review,example=dict(session_id="REPLACE_FROM_ANALYZE",**example()["review"])),
    "Example":obj({"analyze":case,"review":obj({"feedback":s,"add":arr(s)})}),
    "ChatProfile":obj(dict(status=s,**meta)),
    "Health":obj(dict(status=s,**meta,profiles=arr(ref("ChatProfile"),1))),
    "Audit":obj(dict(status=s,answer=answer,reason=s),["status","answer"]),
    "Refinement":obj(dict(first_raw=s,raw=s,revisions=n,human_feedback=dict(s,nullable=True),
        stop={"type":"string","enum":["no_hint","limit","repeated","invalid_feedback","human_only"]},
        steps=arr(obj(dict(draft=s,feedback=dict(s,nullable=True,
            description="评价器的原始回复。预期为可含多处错误的单行中文反馈或 No hint，未调用时为 null。"))),1,6))),
    "Output":obj(dict(**meta,example_stage=stage,session_id=s,turn=n,case=case,raw=s,refinement=ref("Refinement"),
        prediction=prediction,
        audit=ref("Audit")), [*meta,"session_id","turn","case","raw","prediction","audit"]),
    "Error":obj(dict(error=obj(dict(code=s,message=s))))
}
spec={"openapi":"3.0.3","info":{"title":"TS12 · 基于思维链的 TS 推理微调与多轮纠错","version":"1.4.0",
      "description":"支持航班延误分析、自然语言多轮对话与结构化复核。REFINER 返回生成、评价与修订记录，audit.answer 固定为空。"},
      "servers":[{"url":"http://127.0.0.1:8765","description":"数据示例、生成器或双角色 REFINER"},
                 {"url":"http://127.0.0.1:8766","description":"固定生成器与 Learned Critic V2"}],
      "paths":{"/health":endpoint("health","查看模型和运行模式","Health"),
               "/v1/chat/example":endpoint("chatExample","获取原月报和正式订正示例","ChatExample",
                   description="依次使用 messages 数组中的两条消息。数据示例仅接受预设消息及对应的历史记录。"),
               "/v1/chat":endpoint("chat","发送自然语言消息","ChatOutput","Chat",
                   description="由客户端保留对话记录，无需 session_id。继续对话时，将上一轮的 message、reply、raw "
                               "分别作为 user、assistant、raw 追加到 history。实时聊天按用户发言轮次标记材料编号。"
                               "请求体上限为 128 KiB。完整历史超出模型上下文时可新建对话。"),
               "/v1/example":endpoint("example","取两轮示例","Example"),
               "/v1/analyze":endpoint("analyze","分析编号材料","Output","Analyze"),
               "/v1/review":endpoint("review","独立复核或补充材料","Output","Review")},
      "components":{"schemas":schemas}}
if __name__=="__main__":
    (base/"openapi.json").write_text(json.dumps(spec,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
