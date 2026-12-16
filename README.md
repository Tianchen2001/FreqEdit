# Decomposing Degradation in Multi-Turn Image Editing through FreqEdit

CSE 902 course project, Michigan State University (Tianchen Wang, Joonwoo Kwon, Shen Dong).

This repository is a fork of [FreqEdit](https://github.com/FreqEdit/FreqEdit) (Liao et al., CVPR 2026), a training-free
method for multi-turn editing with FLUX.1 Kontext and Qwen-Image-Edit. We reproduce FreqEdit on our own dataset of real
and generated images, vary which wavelet bands it injects and whether its quality guidance is used, and examine the VAE
round trip between turns, both alone and by removing it from the loop (the *latent chain*). The original FreqEdit README
is kept as [`README_FreqEdit.md`](README_FreqEdit.md); the original demo scripts still work as described there.

## What we changed

| Part | Files | Change |
|---|---|---|
| FreqEdit core | `src/pipelines/freqedit_core.py` | The model-independent FreqEdit logic, factored out of the two pipelines: injection window, choice of injected bands (`D1`, `D2`, `LL`), adaptive weight, path compensation, and quality-guidance window. With default settings it reproduces the released code exactly (see the tests). |
| Pipelines | `src/pipelines/FreqEditKontext_pipeline.py`, `src/pipelines/FreqEditQwen_pipeline.py` | Call the shared core instead of duplicating it. |
| Tests | `src/pipelines/test_freqedit_core.py` | Check that the refactored core matches the released FreqEdit step by step. |
| Experiments | `src/experiments/run_chain.py` | One runner for all chains: native or FreqEdit, band and quality-guidance options, and `--latent-chain` (Kontext only), which passes the sampled latent to the next turn instead of decoding and re-encoding it. |
| | `src/experiments/vae_chain.py` | The VAE round trip alone (encode, 8-bit PNG, decode), repeated without any sampling. |
| Evaluation | `src/evaluation/eval_chain.py` | PSNR, SSIM, LPIPS, and DINO of every turn against the source image. |
| | `src/evaluation/vlm_eval.py` | Instruction following judged by GPT-4o. |
| | `src/evaluation/color_drift.py` | Tone statistics in CIELAB: black point, contrast, chroma. |
| | `src/evaluation/summarize.py` | Tables by model, method, category, and source. |
| Dataset | `src/dataset/`, `data/` | Scripts that built the dataset, and the dataset itself. |

## Installation

```bash
conda create -n freqedit python=3.10 -y
conda activate freqedit
pip install -r requirements.txt
```

FLUX.1 Kontext dev is a gated model on Hugging Face: accept its license and log in with `hf auth login` before the first
run. The instruction-following judge needs an OpenAI key in the shell (`export OPENAI_API_KEY=...`).

## Dataset

```
data/
├── manifest.csv           # one row per image: id, category, source, origin, crop
├── real/images/           # 24 real photographs from GEdit-Bench, center-cropped and resized to 1024x1024
├── generated/images/      # 24 images generated with FLUX.1-dev
└── chains/
    ├── nostyle/<id>.txt   # ten editing instructions per image (no global style changes)
    └── identity/identity.txt   # the no-change instruction used for identity chains
```

Images are named `<category>_<source>_<nn>`, with categories `textured`, `smooth`, `human` and sources `real`, `gen`
(8 images per group). The real images come from [GEdit-Bench](https://huggingface.co/datasets/stepfun-ai/GEdit-Bench);
the editing instructions were generated with Claude Opus 5.5. `src/dataset/` contains the scripts that built the dataset
(`prep_gedit.py` selects GEdit-Bench images, `gen_images.py` generates candidates with FLUX.1-dev, `build_dataset.py`
crops, resizes, and writes the manifest); they are not needed to reproduce the results.

Identity chains use 12 of the images (two per group), listed one per line in `data/chains/identity/images.txt`.

## Reproducing the report

All commands run from `src/`. Each run writes `outputs/<experiment>/<image>/<model>_<method>/turn_00.png ... turn_10.png`
with the exact parameters in `params.json`. Pick the GPU by prefixing `CUDA_VISIBLE_DEVICES=...`.

### 1. Reproduction (Table 1, Fig. 4)

Native editing and FreqEdit with its released settings, on both models and all 48 editing chains.

```bash
cd src
for IMG in ../data/*/images/*.png; do NAME=$(basename $IMG .png)
  for MODEL in kontext qwen; do for METHOD in native freqedit; do
    python experiments/run_chain.py --model $MODEL --method $METHOD --image $IMG --name $NAME \
      --prompt-file ../data/chains/nostyle/$NAME.txt --out-root ../outputs/output_nostyle
  done; done
done
```

### 2. Injected bands and quality guidance (Table 2, Figs. 5 and 6)

Each band setting without quality guidance (`--qg-lambda 0`), on both models; then the two best settings with quality
guidance, on Kontext. Folder suffixes: `A1` both bands, `A2` D1 only, `A3` D2 only, `A3QG` D2 only with guidance.
Both bands with guidance is FreqEdit itself (experiment 1).

```bash
cd src
for IMG in ../data/*/images/*.png; do NAME=$(basename $IMG .png); P=../data/chains/nostyle/$NAME.txt
  for MODEL in kontext qwen; do
    python experiments/run_chain.py --model $MODEL --method freqedit --image $IMG --name $NAME --prompt-file $P --qg-lambda 0 --out-root ../outputs/output_nostyle_A1
    python experiments/run_chain.py --model $MODEL --method freqedit --image $IMG --name $NAME --prompt-file $P --qg-lambda 0 --inject-bands D1 --out-root ../outputs/output_nostyle_A2
    python experiments/run_chain.py --model $MODEL --method freqedit --image $IMG --name $NAME --prompt-file $P --qg-lambda 0 --inject-bands D2 --out-root ../outputs/output_nostyle_A3
  done
  python experiments/run_chain.py --model kontext --method freqedit --image $IMG --name $NAME --prompt-file $P --inject-bands D2 --out-root ../outputs/output_nostyle_A3QG
done
```

On Qwen, FreqEdit has no quality guidance, so `--qg-lambda 0` has no effect there.

### 3. VAE round trip and latent chain (Tables 3 and 4, Fig. 7)

The round trip alone, on all images with both VAEs; the identity chains of native editing and FreqEdit on both models;
and the latent chain on Kontext, on identity and editing chains.

```bash
cd src
for MODEL in kontext qwen; do
  python experiments/vae_chain.py --model $MODEL --images ../data/real/images/*.png ../data/generated/images/*.png --out-root ../outputs/output_vae
done
for NAME in $(cat ../data/chains/identity/images.txt); do IMG=$(ls ../data/*/images/$NAME.png)
  for MODEL in kontext qwen; do for METHOD in native freqedit; do
    python experiments/run_chain.py --model $MODEL --method $METHOD --image $IMG --name $NAME --prompt-file ../data/chains/identity/identity.txt --out-root ../outputs/output_identity
  done; done
  for METHOD in native freqedit; do
    python experiments/run_chain.py --model kontext --method $METHOD --image $IMG --name $NAME --prompt-file ../data/chains/identity/identity.txt --latent-chain --out-root ../outputs/output_identity_LC
  done
done
for IMG in ../data/*/images/*.png; do NAME=$(basename $IMG .png)
  for METHOD in native freqedit; do
    python experiments/run_chain.py --model kontext --method $METHOD --image $IMG --name $NAME --prompt-file ../data/chains/nostyle/$NAME.txt --latent-chain --out-root ../outputs/output_nostyle_LC
  done
done
```

### 4. Evaluation

```bash
cd src
O=../outputs
# similarity to the source, per run (writes metrics.json into every run folder)
for D in $O/output_*; do python evaluation/eval_chain.py "$D/*/*" --no-clip --summary $D/summary.csv; done
# tables by model, method, category, and source (Tables 1, 2, 4 and Figs. 5)
python evaluation/summarize.py $O/output_nostyle $O/output_nostyle_A1 $O/output_nostyle_A2 $O/output_nostyle_A3 $O/output_nostyle_A3QG --out ../tables/nostyle_ablation
python evaluation/summarize.py $O/output_nostyle $O/output_nostyle_LC --out ../tables/nostyle_lc
# instruction following (Instr. in Tables 1 and 4); --dry-run prints the number of calls and the cost first
python evaluation/vlm_eval.py "$O/output_nostyle/*/*" --summary ../tables/vlm_nostyle.csv
python evaluation/vlm_eval.py "$O/output_nostyle_LC/*/kontext_*" --tag LC --summary ../tables/vlm_nostyle_LC.csv
# tone statistics (Tables 3 and 4)
python evaluation/color_drift.py "$O/output_vae/*/*" "$O/output_identity/*/*" "$O/output_nostyle/*/*" --out ../tables/color_drift.csv
python evaluation/color_drift.py "$O/output_identity_LC/*/*" "$O/output_nostyle_LC/*/*" --out ../tables/color_drift_lc.csv
```

### Tests

```bash
cd src/pipelines && python test_freqedit_core.py
```

## Citation

Our work builds on FreqEdit; please cite the original paper (see [`README_FreqEdit.md`](README_FreqEdit.md)):

```bibtex
@misc{liao2026freqeditpreservinghighfrequencyfeatures,
      title={FreqEdit: Preserving High-Frequency Features for Robust Multi-Turn Image Editing},
      author={Yucheng Liao and Jiajun Liang and Kaiqian Cui and Baoquan Zhao and Haoran Xie and Wei Liu and Qing Li and Xudong Mao},
      year={2026},
      eprint={2512.01755},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2512.01755},
}
```
