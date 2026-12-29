# Training VEYRA-LM on Kaggle GPU

This guide covers the **custom VEYRA-LM Transformer** track on Kaggle's free
NVIDIA GPUs (T4 x2 / P100). It does not describe LoRA/QLoRA on a Hugging Face
base model; for that track use `configs/finetuning/` and
`python -m veyra.cli.main train qlora` on a CUDA environment.

> Environment note: this guide documents the pipeline implemented in the repo.
> The development machine has no CUDA GPU, so a real Kaggle/GPU run was not
> executed while preparing this repository. Check actual logs and metrics from
> your run.

## Prerequisites

1. A Kaggle account with phone verification (needed for GPU and Internet).
2. In the notebook sidebar: **Accelerator = GPU T4 x2 or GPU P100**,
   **Internet = On**.

## Option A: Notebook (recommended)

The repository ships generated notebooks:

- `kings.ipynb` / `scripts/kaggle_notebook.ipynb` — master pretraining + optional
  SFT workflow.
- `kaggle_sft_runner/kings.ipynb` — VEYRA-Instruct SFT only (attach a pretrained
  checkpoint as Kaggle input data).

Regenerate them from source with:

```bash
python scripts/build_kaggle_master_notebook.py
python scripts/build_sft_notebook.py
```

The master notebook verifies the GPU, clones
`https://github.com/shreyashmane-dev/Veyra.git`, installs the package with the
`data` extra, and invokes `scripts/run_kaggle_pipeline.py`.

## Option B: Manual cells

```bash
!git clone https://github.com/shreyashmane-dev/Veyra.git
%cd Veyra
!pip install -e . -q
!pip install datasets huggingface_hub -q
!python -m veyra.cli.main system
```

Pretraining (streams from Hugging Face datasets; requires Internet and the
`datasets` package):

```bash
!python scripts/run_kaggle_pipeline.py \
    --model 125m \
    --steps 2500 \
    --batch-size 8 \
    --num-docs 10000 \
    --save-interval 500 \
    --max-to-keep 2 \
    --max-hours 11.2 \
    --recipe veyra_mix
```

Useful flags:

- `--model tiny|125m|135m_v4|350m|track_a|track_a_max|track_a_moe`
- `--recipe veyra_mix|smollm2_mix|fineweb_edu|cosmopedia|finemath|the_stack|none|auto`
- `--resume-zip-mode full|latest_only|none` (full includes latest + best; `none`
  skips the resume archive while keeping raw checkpoints)
- `--num-docs N` documents to stream per recipe
- `--resume auto` or a checkpoint path to continue training
- `--run-sft` chains `scripts/run_sft_pipeline.py` after pretraining
  (`--sft-steps N`)
- `--hf-repo owner/name` optional Hugging Face push (set `HF_TOKEN` in the
  environment; do not paste tokens into committed files)

If dataset streaming and fallback download both fail and no local files exist,
the runner exits with an error instead of fabricating synthetic data.

## Artifacts

The pretraining runner writes to `/kaggle/working/` (or `checkpoints/` locally):

- `veyra_125m_release/` — clean inference weights (`model.pt`), tokenizer,
  `model_config.yaml`, and `quickstart_inference.py`. Created temporarily and
  removed after zipping unless `--hf-repo` upload is requested (saves disk).
  Training-only MTP blocks are stripped from `model.pt`.
- `veyra_125m_model.zip` — zipped release package for download.
- `veyra_125m_resume_checkpoint.zip` — latest/best checkpoint plus tokenizer
  and model config for resuming training. After the zip is written, raw
  `latest.pt` is removed when it is no longer needed (kept only if SFT will use
  it as a fallback base because no `best.pt` exists).
- `veyra_125m/` — training directory with `metrics.jsonl`, `manifest.json`,
  rolling checkpoints, `latest.pt`/`best.pt`.

With `--run-sft`, `scripts/run_sft_pipeline.py` writes to
`/kaggle/working/checkpoints/veyra_instruct_125m/` and packages
`/kaggle/working/veyra_instruct_125m_model.zip`.

## Using the result locally

Extract the model zip so that files are arranged like:

```text
checkpoints/veyra_125m/model.pt
checkpoints/veyra_125m/tokenizer/...
checkpoints/veyra_125m/model_config.yaml
```

and point `configs/providers.yaml` at those paths, or use the existing
`veyra-lm` / `veyra-instruct` entries. Then verify locally:

```bash
python -m veyra.cli.main models list
python -m veyra.cli.main evaluate --suite smoke
python -m veyra
```

Do not commit checkpoints, zip archives or datasets to Git.

## External data

Use **Add Data** in Kaggle to attach a dataset. The runner discovers directories
under `/kaggle/input/`, stages the first supported text/jsonl/csv file and adds
it as a training source. Only use data whose license/terms permit training.
