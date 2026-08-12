# 中文快速开始（Release）

完整复现说明见 [REPRODUCE.md](REPRODUCE.md)。

## 1. 安装（需要 Python ≥ 3.10）

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --no-build-isolation -e '.[hf,hosted,dev]'
```

## 2. 自检（CPU）

```bash
python scripts/check_env.py --stage smoke
pytest -q
scripts/reproduce.sh smoke
```

## 3. 准备数据与 controlled_sft victim

```bash
scripts/reproduce.sh prep
# 等价于：
# python -m lorasteer.cli prepare-prompts --root data/prompt_sets
# python scripts/prepare_real_task.py --task alpaca --output-dir artifacts/tasks/alpaca
# python scripts/prepare_controlled_sft.py --device cuda:0
```

## 4. 跑论文实验（可中断续跑）

```bash
scripts/reproduce.sh core
scripts/reproduce.sh claim
scripts/reproduce.sh defenses
# 或一次性：
scripts/reproduce.sh all
```

单卡：

```bash
SINGLE_GPU=1 scripts/reproduce.sh core
```

## 5. 汇总

```bash
python -m lorasteer.cli aggregate --output-root outputs_hf
python scripts/render_paper_artifacts.py --output-root outputs_hf --figure-dir paper/generated
```

## 6. 安全

Hosted PoC 默认关闭。仅在自有 endpoint 且已授权时设置：

```bash
export LORASTEER_AUTHORIZED_ENDPOINT=1
```
