"""Regenerate the API contract from the checked in demonstration and field limits."""
import json
import sys
from pathlib import Path

base = Path(__file__).resolve().parent
sys.path.insert(0, str(base.parent))
from ts12 import example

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
def endpoint(name,summary,output,input_name=None):
    errors=[400,404,409,413,415,422,500,502] if input_name else []
    desc={400:"JSON 无效或字段重复",404:"会话不存在或已过期",409:"示例回放不匹配",413:"请求体大小异常",415:"需 application/json",422:"参数或上下文越界",500:"本地推理异常",502:"外部服务异常或生成失败"}
    responses={"200":{"description":"调用成功","content":content(output)}}
    for e in errors:
        responses[str(e)]={"description":desc[e],"content":content("Error")}
    op=dict(operationId=name,summary=summary,responses=responses)
    if input_name: op["requestBody"]=dict(required=True,content=content(input_name))
    return {"post" if input_name else "get":op}

case=obj(dict(subject=text(160),records=arr(text(512),1)))
review=obj(dict(session_id=text(100),feedback=text(512),add=arr(text(512)),
    human_only={"type":"boolean","description":"REFINER 可设为 true，仅按人工意见或补充材料修订一次。"}),["session_id"])
meta=dict(backend={"type":"string","enum":["local","replay","compatible","refiner"]},live={"type":"boolean"},model=s,adapter={"type":"string","nullable":True})
answer=obj(dict(minutes=arr(nullable,5,5),refs=arr(nullable,5,5),top=arr(n,0,5),check=arr(nullable,2,6)))
answer["nullable"]=True
schemas={
    "Analyze":dict(case,example=example()["analyze"]),
    "Review":dict(review,example=dict(session_id="REPLACE_FROM_ANALYZE",**example()["review"])),
    "Example":obj({"analyze":case,"review":obj({"feedback":s,"add":arr(s)})}),
    "Health":obj(dict(status=s,**meta)),
    "Audit":obj(dict(status=s,answer=answer,reason=s),["status","answer"]),
    "Refinement":obj(dict(first_raw=s,raw=s,revisions=n,human_feedback=dict(s,nullable=True),
        stop={"type":"string","enum":["no_hint","limit","repeated","invalid_feedback","human_only"]},
        steps=arr(obj(dict(draft=s,feedback=dict(s,nullable=True,
            description="评价器的原始回复。预期为一句中文纠错意见或 No hint，未调用时为 null。"))),1,6))),
    "Output":obj(dict(**meta,session_id=s,turn=n,case=case,raw=s,refinement=ref("Refinement"),
        prediction={"type":"object","nullable":True,"additionalProperties":True,
                    "description":"模型返回的 JSON 对象，字段可能有误。解析失败时为 null。"},
        audit=ref("Audit")), [*meta,"session_id","turn","case","raw","prediction","audit"]),
    "Error":obj(dict(error=obj(dict(code=s,message=s))))
}
spec={"openapi":"3.0.3","info":{"title":"TS12 航班延误归因复核","version":"1.1.0",
      "description":"REFINER 返回生成、评价与修订记录，audit.answer 固定为空。其余模式单列规则核验。"},
      "servers":[{"url":"http://127.0.0.1:8765"}],
      "paths":{"/health":endpoint("health","查看模型和运行模式","Health"),
               "/v1/example":endpoint("example","取两轮示例","Example"),
               "/v1/analyze":endpoint("analyze","分析编号材料","Output","Analyze"),
               "/v1/review":endpoint("review","独立复核或补充材料","Output","Review")},
      "components":{"schemas":schemas}}
if __name__=="__main__":
    (base/"openapi.json").write_text(json.dumps(spec,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
