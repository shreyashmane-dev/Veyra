# Google Colab Training Guide for VEYRA-LM

This guide covers the custom **VEYRA-LM Transformer** track on Google Colab.
The generated notebook is `scripts/colab_notebook.ipynb`.

> Environment note: Colab GPU training was **not** executed while preparing
> this repository (the development machine has no CUDA GPU). Use the notebook
> logs to verify actual results.

## Steps

1. Open Colab and choose **Runtime -> Change runtime type -> GPU** (T4 is
   sufficient for tiny/125M experiments; larger models need more VRAM or a
   smaller batch/sequence length).
2. Clone the repository and install the package:

   ```python
   !git clone https://github.com/shreyashmane-dev/Veyra.git /content/Veyra
   %cd /content/Veyra
   !pip install -e . -q
   !pip install datasets huggingface_hub -q
   ```

3. Verify the environment:

   ```python
   !python -m veyra.cli.main system
   ```

4. Run a tiny verification job first:

   ```python
   !python scripts/run_kaggle_pipeline.py --model tiny --steps 100 --batch-size 8 --recipe none --max-hours 1
   ```

   With `--recipe none` the runner uses local files in `data/raw/`. For a larger
   run, use `--recipe veyra_mix --num-docs 10000` with Internet enabled.

5. Optional SFT (VEYRA-Instruct) on the trained checkpoint:

   ```python
   !python scripts/run_sft_pipeline.py \
       --base-checkpoint /content/checkpoints/veyra_tiny/best.pt \
       --tokenizer /content/checkpoints/veyra_tiny/tokenizer \
       --dataset all_mix --steps 100 --batch-size 4 \
       --output-dir /content/checkpoints/veyra_instruct_tiny
   ```

The script refuses to train from a randomly initialized model unless
`--allow-random-init` is explicitly passed.

6. Download the produced zip archives from `/content/` (or the Files sidebar)
   and configure `configs/providers.yaml` locally to point at them.

## LoRA / QLoRA path

To train **VEYRA-Adapter** on a Hugging Face base model (for example
Qwen2.5-0.5B-Instruct) on a CUDA runtime:

```python
!pip install -e ".[finetune]"
!python -m veyra.cli.main train prepare --source data/raw/sft.jsonl --output data/processed/sft
!python -m veyra.cli.main train qlora --config configs/finetuning/qlora_qwen_0.5b.yaml --dry-run
!python -m veyra.cli.main train qlora --config configs/finetuning/qlora_qwen_0.5b.yaml
```

That path requires `unsloth`, `transformers`, `peft`, `trl`, `bitsandbytes`,
`datasets` and a CUDA GPU; it was not executed on the development machine.
