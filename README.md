# TS12 · 基于思维链的推理微调与交互复核

Qwen2.5-7B-Instruct · INT8 + LoRA · SFT / 两轮 STaR。采用航班月报延误归因复核作为业务场景。

- [实验报告](delivery/Report.pdf) · [复现实验说明](delivery/README.md) · [逐题结果](delivery/cases.csv)
- 解压后打开 `delivery/index.html` 可离线回放。运行 `python -B -X utf8 delivery/verify.py` 可复算结果。
- 裁剪功能实验中，两组在 21 题上复核均为 8/21，未观察到自主纠错增益。另加事后规则核验均为 11/21。
