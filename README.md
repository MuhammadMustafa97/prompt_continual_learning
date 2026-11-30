# Prompt-based continual learning with a frozen Vision Transformer

Course project for *Advanced Programming for Artificial Intelligence* (University of Verona, A.Y. 2025–26).

This repository compares three rehearsal-free, prompt-based continual learning methods (L2P, DualPrompt and CODA-Prompt) against simple baselines in the class-incremental setting. All methods share the same frozen ViT-B/16 backbone; only small prompt modules and a linear classifier are trained, and no data from earlier tasks is stored.

![Pipeline](figures/pipeline.png)

## What is in the repository

| Path | Contents |
|---|---|
| `prompt_continual_learning.ipynb` | All code: data, backbone, the three methods, baselines, training, evaluation and plots. Run it top to bottom, one cell at a time. |
| `results/` | One JSON file per finished run: hyperparameters, class order, the full accuracy matrix, metrics and training time. |
| `figures/` | Figures used in the report |
| `requirements.txt` | Package versions used for the reported runs. |

## Methods

| Method | What is trained |
|---|---|
| L2P (Wang et al., CVPR 2022) | a shared pool of prompts with keys, selected per image by key–query matching |
| DualPrompt (Wang et al., ECCV 2022) | a shared G-prompt and one E-prompt per task, attached as prefixes to the attention keys and values |
| CODA-Prompt (Smith et al., CVPR 2023) | prompt components combined with input-dependent weights; earlier components are frozen |
| NCM | nothing: nearest class mean on frozen features |
| Linear probe | the classifier only, on frozen features |
| Fine-tuning (ViT-B/16, ResNet-50) | the whole network, one task after another |
| Joint training | the whole ViT on all classes at once (upper bound) |

## How to run

1. Open the notebook in Google Colab and select a GPU runtime (a T4 is enough).
2. Run sections 0 to 5. They define everything and include two checks: the ViT weights are compared against `timm` (section 3.2), and every method is run once on random inputs (section 4.6).
3. In section 1.1, `quick_test=True` runs every method on a small subset for one epoch, to check the pipeline. Set it to `False` for real runs.
4. Run the experiment cells in sections 6, 8 and 10 one at a time. Results are written to Google Drive after every task, and an interrupted run resumes from the last finished task when its cell is run again.
5. Sections 7 and 8 rebuild the tables and plots from the saved result files. `python figures/make_result_figures.py results figures` does the same outside Colab.

CIFAR-100, ImageNet-R and the pretrained weights are downloaded automatically.

## Results

All results use one class order (seed 0). Average accuracy is the mean accuracy over all tasks after the last task; forgetting follows the definition used by L2P and DualPrompt.

**Split CIFAR-100, 10 tasks of 10 classes**

| Method | Avg. accuracy (%) | Forgetting | Trainable params |
|---|---|---|---|
| Joint training (upper bound) | 89.04 | – | 85.88 M |
| CODA-Prompt, 20 epochs | 86.91 | 5.37 | 3.92 M |
| DualPrompt | 85.30 | 7.49 | 1.02 M |
| CODA-Prompt, 5 epochs | 84.06 | 6.47 | 3.92 M |
| L2P | 83.60 | 8.77 | 0.12 M |
| NCM (frozen ViT, no training) | 80.15 | 5.91 | 0 |
| Linear probe | 79.93 | 6.11 | 0.08 M |
| ViT fine-tuning, old classes masked | 32.14 | 70.11 | 85.88 M |
| Linear probe, old classes not masked | 12.00 | 93.84 | 0.08 M |
| ViT fine-tuning | 10.61 | 95.27 | 85.88 M |
| ResNet-50 fine-tuning | 9.23 | 93.64 | 23.71 M |

All methods use 5 epochs per task unless stated otherwise.

**Split ImageNet-R, 10 tasks of 20 classes, 10 epochs per task**

| Method | Avg. accuracy (%) | Forgetting | Trainable params |
|---|---|---|---|
| Joint training (upper bound) | 78.84 | – | 85.95 M |
| CODA-Prompt | 71.88 | 5.79 | 3.99 M |
| L2P | 70.25 | 7.45 | 0.64 M |
| DualPrompt | 66.44 | 7.91 | 1.10 M |
| NCM (frozen ViT, no training) | 52.82 | 7.45 | 0 |
| ViT fine-tuning | 9.52 | 86.56 | 85.95 M |

**Number of tasks (Split CIFAR-100, 5 epochs per task), average accuracy (%)**

| Method | 5 tasks | 10 tasks | 20 tasks |
|---|---|---|---|
| L2P | 85.99 | 83.60 | 79.69 |
| DualPrompt | 88.04 | 85.30 | 79.94 |
| CODA-Prompt | 88.38 | 84.06 | 75.28 |

## Differences from the original papers

These choices can change absolute numbers, so methods should be compared within this repository rather than against published tables.

- **Backbone:** `vit_base_patch16_224.augreg_in21k` from `timm`. The papers used other ImageNet-21k or ImageNet-1k checkpoints.
- **Batch size and learning rates:** batch size 64 on one GPU instead of 128. Learning rates are adjusted accordingly (see section 1.2 of the notebook).
- **Epochs:** 5 per task on CIFAR-100 (CODA-Prompt also with the paper's 20). On ImageNet-R, 10 per task instead of the papers' 50, for compute reasons.
- **ImageNet-R split:** a seeded 80/20 train/test split per class, made in the notebook, not the split files used by the papers.
- **Implementation details:** listed in section 9 of the notebook (prompt insertion, prefix lengths, orthogonal initialisation, evaluation).

## References

- Wang et al. *Learning to Prompt for Continual Learning.* CVPR 2022. [arXiv:2112.08654](https://arxiv.org/abs/2112.08654)
- Wang et al. *DualPrompt: Complementary Prompting for Rehearsal-free Continual Learning.* ECCV 2022. [arXiv:2204.04799](https://arxiv.org/abs/2204.04799)
- Smith et al. *CODA-Prompt: COntinual Decomposed Attention-based Prompting for Rehearsal-Free Continual Learning.* CVPR 2023. [arXiv:2211.13218](https://arxiv.org/abs/2211.13218)
- Dosovitskiy et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR 2021. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
- Hendrycks et al. *The Many Faces of Robustness.* ICCV 2021 (ImageNet-R). [arXiv:2006.16241](https://arxiv.org/abs/2006.16241)


