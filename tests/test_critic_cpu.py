"""Optional CPU integration check. Uses only a local tokenizer and random tiny weights."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless

from ts12.api import read
from ts12.refiner_data import critic_pairs, load_split
from ts12.refiner_model import configuration, encode, fit_role, load_role

LOCAL_TOKENIZER = os.environ.get("TS12_TEST_TOKENIZER")


@skipUnless(LOCAL_TOKENIZER, "Set TS12_TEST_TOKENIZER for the offline PyTorch integration check")
class CriticCPU(TestCase):
    def test_token_budget_and_real_lora_updates(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from ts12.engine import Engine, tokenizer
        tok = tokenizer(LOCAL_TOKENIZER)
        cfg = configuration(frozen_generator=True)
        train, valid = load_split("train"), load_split("valid")
        sizes = []
        stub = SimpleNamespace(tok=tok, config=cfg)
        for rows, extra in ((train, True), (valid, False)):
            for chat, target in critic_pairs(rows, cfg["seed"], include_model=extra):
                tokens, n = encode(stub, chat, target)
                self.assertLessEqual(n, cfg["new_tokens"])
                self.assertLessEqual(len(tokens) - n + cfg["new_tokens"], cfg["max_length"])
                sizes.append((len(tokens), n))
        print("token check", len(sizes), "max_total", max(x for x, _ in sizes),
              "max_target_with_eos", max(n for _, n in sizes))
        torch.manual_seed(1)
        base = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=151936, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=True))
        engine = Engine(base, tok, dict(cfg, validation_checks=2))
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            fit_role(engine, dest, "critic", train[-1:], valid[:1])
            selected = engine.snapshot()
            self.assertTrue(any(not torch.equal(selected[k], initial)
                                for k, initial in engine.initial.items()))
            meta = read(dest / "critic/training.json")
            self.assertEqual((meta["optimizer_steps"], meta["validation_pairs"]), (11, 10))
            self.assertEqual(len(meta["validation"]), 2)
            self.assertEqual(meta["selected_step"],
                             min(meta["validation"], key=lambda v: v["nll"])["step"])
            engine.restore()
            load_role(engine, dest, "critic")
            self.assertTrue(all(torch.equal(v, selected[k]) for k, v in engine.snapshot().items()))
            self.assertFalse((dest / "generator").exists())
