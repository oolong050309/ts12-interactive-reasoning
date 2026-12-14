"""Single-GPU PyTorch backend for the official Qwen2.5-7B-Instruct model with INT8 weights."""

import json
from contextlib import nullcontext
from pathlib import Path

import torch
from common import conversation
from core import compact
from peft import LoraConfig, TaskType, get_peft_model
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"


def source(local):
    if local:
        return str(Path(local).expanduser().resolve(strict=True)), {"local_files_only": True}
    return BASE, {"revision": REVISION}


def tokenizer(local=None):
    path, kwargs = source(local)
    tok = AutoTokenizer.from_pretrained(path, padding_side="left", **kwargs)
    tok.padding_side = "left"
    if (
        not tok.chat_template
        or tok.pad_token_id is None
        or tok.convert_tokens_to_ids("<|im_end|>") != 151645
    ):
        raise ValueError("缺少官方聊天模板、填充符或 Qwen2.5 对话结束符")
    return tok


def prompt_ids(tok, chat):
    ids = tok.apply_chat_template(chat, tokenize=True, return_dict=False, add_generation_prompt=True)
    if not ids:
        raise ValueError("空对话")
    return ids


def encode(tok, row, target, max_length):
    # Same clean input for SFT and STaR. Never serialize row['gold'] into the prompt.
    prefix = prompt_ids(tok, conversation(row["case"]))
    suffix = tok.encode(compact(target), add_special_tokens=False) + [
        tok.convert_tokens_to_ids("<|im_end|>")
    ]
    if len(prefix) + len(suffix) > max_length:
        raise ValueError(f"{row['id']} 超出 {max_length} token，禁止静默截断")
    return prefix + suffix, len(suffix)


def model_from_hub(local, precision):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError(
            "需要支持原生 BF16 的 NVIDIA CUDA GPU。数据核验请单独运行 python prepare.py --check"
        )
    path, kwargs = source(local)
    import bitsandbytes as bnb
    from transformers import BitsAndBytesConfig

    if precision != "int8":
        raise ValueError("此版本只启用 INT8")
    if local:
        cfg = json.loads((Path(path) / "config.json").read_text(encoding="utf-8-sig"))
        if (
            cfg.get("model_type") != "qwen2"
            or cfg.get("hidden_size") != 3584
            or cfg.get("quantization_config")
        ):
            raise ValueError("请提供未量化的 Qwen2.5-7B-Instruct 官方权重。")
    model, info = AutoModelForCausalLM.from_pretrained(
        path,
        quantization_config=BitsAndBytesConfig(load_in_8bit=True),
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        output_loading_info=True,
        use_safetensors=True,
        **kwargs,
    )
    if info.get("missing_keys") or info.get("mismatched_keys") or info.get("error_msgs"):
        raise RuntimeError(f"权重加载不完整 {str(info)[:500]}")
    layers = [mod for mod in model.modules() if isinstance(mod, bnb.nn.Linear8bitLt)]
    if (
        not getattr(model, "is_loaded_in_8bit", False)
        or len(layers) != 196
        or any(x.weight.dtype != torch.int8 or x.weight.device.type != "cuda" for x in layers)
    ):
        raise RuntimeError("未按预期加载 28 层的 196 个 INT8 投影，终止运行。")
    print(
        "CUDA INT8 projections",
        len(layers),
        "footprint GiB",
        round(model.get_memory_footprint() / 2**30, 3),
        flush=True,
    )
    return model


def lora_targets(base, last_layers):
    depth = base.config.num_hidden_layers
    if not 1 <= last_layers <= depth:
        raise ValueError("LoRA 层数越界")
    targets = []
    for i in range(depth - last_layers, depth):
        prefix = f"model.layers.{i}."
        names = [
            name
            for name, mod in base.named_modules()
            if name.startswith(prefix) and isinstance(mod, torch.nn.Linear)
        ]
        if not names:
            raise RuntimeError(f"没有找到 {prefix} 的线性层")
        targets.extend(names)
    return targets


class Engine:
    def __init__(self, base, tok, config):
        self.tok, self.config = tok, config
        self.batch_limit = config["gen_batch"]
        self.device = base.get_input_embeddings().weight.device
        base.requires_grad_(False)
        torch.manual_seed(config["seed"])
        self.targets = lora_targets(base, config["layers"])
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            target_modules=self.targets,
            r=config["rank"],
            lora_alpha=config["alpha"],
            lora_dropout=0.0,
            bias="none",
        )
        self.model = get_peft_model(base, peft_config)
        self.params = {k: v for k, v in self.model.named_parameters() if v.requires_grad}
        if not self.params or any("lora_" not in k for k in self.params):
            raise RuntimeError("仅允许更新 LoRA 权重")
        self.initial = self.snapshot()

    def snapshot(self):
        return {name: p.detach().cpu().clone() for name, p in self.params.items()}

    @torch.no_grad()
    def restore(self, state=None):
        state = self.initial if state is None else state
        if state.keys() != self.params.keys():
            raise ValueError("LoRA 参数不匹配")
        self.model.zero_grad(set_to_none=True)
        for name, param in self.params.items():
            param.copy_(state[name])

    def load_adapter(self, folder):
        from peft import get_peft_model_state_dict, set_peft_model_state_dict

        saved = load_file(str(folder / "adapter_model.safetensors"))
        if set(saved) != set(get_peft_model_state_dict(self.model, save_embedding_layers=False)):
            raise ValueError("适配器与当前运行的目标模块不一致")
        set_peft_model_state_dict(self.model, saved)
        self.model.eval()

    def amp(self):
        return (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self.device.type == "cuda"
            else nullcontext()
        )

    def loss(self, sample):
        ids, n = sample
        seq = torch.tensor([ids], dtype=torch.long, device=self.device)
        # prefix ends at p-1. The final n logits of seq[:-1] predict precisely the n answer tokens.
        with self.amp():
            out = self.model(input_ids=seq[:, :-1], use_cache=False, logits_to_keep=n)
        return torch.nn.functional.cross_entropy(out.logits[0].float(), seq[0, -n:])

    @torch.inference_mode()
    def generate(self, chats):
        if len(chats) > self.batch_limit:
            chunk = self.batch_limit
            return [
                text
                for i in range(0, len(chats), chunk)
                for text in self.generate(chats[i : i + chunk])
            ]
        try:
            return self._generate(chats)
        except torch.cuda.OutOfMemoryError:
            if len(chats) <= 1:
                raise
        # Release the failed call's traceback and cached tensors before retrying.
        torch.cuda.empty_cache()
        half = len(chats) // 2
        self.batch_limit = half
        print(f"生成时显存不足，将 {len(chats)} 条拆开重试，保留所有样本", flush=True)
        return self.generate(chats[:half]) + self.generate(chats[half:])

    def _generate(self, chats):
        self.model.eval()
        prompts = [prompt_ids(self.tok, c) for c in chats]
        width = max(map(len, prompts))
        new = self.config["new_tokens"]
        if width + new > self.config["max_length"]:
            raise ValueError(f"上下文 {width}+{new} 超过上限，请增加 --max-length")
        padded = [[self.tok.pad_token_id] * (width - len(x)) + x for x in prompts]
        masks = [[0] * (width - len(x)) + [1] * len(x) for x in prompts]
        inputs = torch.tensor(padded, dtype=torch.long, device=self.device)
        mask = torch.tensor(masks, dtype=torch.long, device=self.device)
        with self.amp():
            ids = self.model.generate(
                input_ids=inputs,
                attention_mask=mask,
                do_sample=False,
                top_k=None,
                top_p=None,
                temperature=None,
                use_cache=True,
                max_new_tokens=new,
                pad_token_id=self.tok.pad_token_id,
                eos_token_id=list(
                    dict.fromkeys(
                        [
                            self.tok.convert_tokens_to_ids("<|im_end|>"),
                            self.tok.eos_token_id,
                            self.tok.pad_token_id,
                        ]
                    )
                ),
            )
        return self.tok.batch_decode(
            ids[:, width:].cpu(), skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
