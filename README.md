<div align="center">
  <img src="assets/hybriddr-net-banner.svg" alt="HybridDR-Net animated banner" width="100%" />

  <h1>HybridDR-Net</h1>

  <p><strong>Bidirectional Cross-Attention Fusion of DINOv2 and ConvNeXt for Multi-Stage Diabetic Retinopathy Grading</strong></p>

  <p><strong>Project Team:</strong> Harshit Ravindra Kulkarni and Harshit Aman</p>

  <p>
    <a href="FINAL%20DOC%20REPORT.pdf"><img alt="Report" src="https://img.shields.io/badge/report-PDF-cd5c5c?style=for-the-badge"></a>
    <a href="Architecture.png"><img alt="Architecture" src="https://img.shields.io/badge/architecture-available-2f7d6d?style=for-the-badge"></a>
    <a href="requirements.txt"><img alt="Python" src="https://img.shields.io/badge/python-3.10-254d70?style=for-the-badge"></a>
    <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-research%20prototype-ee6c4d?style=for-the-badge">
    <img alt="Git LFS" src="https://img.shields.io/badge/checkpoints-Git%20LFS-6a4c93?style=for-the-badge">
  </p>
</div>

## What this is

HybridDR-Net is a research prototype for 5-class diabetic retinopathy (DR) grading. It combines a transformer branch, DINOv2-Large, with a convolutional branch, ConvNeXt-Large, then fuses both streams through Bidirectional Cross-Attention Fusion (BCAF). The project studies not only grading accuracy, but also class imbalance, cross-domain transfer to IDRiD, lesion-aware supervision, uncertainty/explainability, and attempted model compression.

This repository contains the full local project artifacts that were available in this workspace: notebooks, visualizations, logs, compressed reports, trained checkpoints, the final PDF report, and the challenge/resolution document.

Important: this is not a clinical device. It is an academic medical-AI research project and should not be used for diagnosis without clinical validation, calibration, regulatory review, and external prospective testing.

## Headline results

| Best result | Value | Where it comes from |
| --- | ---: | --- |
| Best source-domain QWK | 0.9475 | Phase 2 DR_MASTER test |
| Best source-domain accuracy | 92.86% | Phase 2 DR_MASTER test |
| Best source-domain macro F1 | 0.9324 | Phase 2 DR_MASTER test |
| Best deterministic target-domain QWK | 0.8173 | Phase 2/3 IDRiD test |
| Best target-domain Mild F1 | 0.2000 | Phase 4 MC-Dropout IDRiD inference |
| Teacher model size | 517.0M parameters | DINOv2-Large + ConvNeXt-Large + BCAF |
| Student checkpoint size | 85.15 MB | Phase 5 EfficientNet-B4 distillation attempt |
| Student speedup | 1.92x | 11.72 ms vs 22.48 ms on the measured setup |

## Repository map

| Path | Contents |
| --- | --- |
| [`FINAL DOC REPORT.pdf`](FINAL%20DOC%20REPORT.pdf) | Complete 69-page project report. |
| [`Probelms and Solutions.docx`](Probelms%20and%20Solutions.docx) | Challenge and resolution notes from dataset design, architecture, training, paper writing, and limitations. |
| [`Architecture.png`](Architecture.png) | Main architecture diagram. |
| [`Phases/Phase 1`](Phases/Phase%201) | Foundation training on DR_MASTER, logs, checkpoints, visualizations. |
| [`Phases/Phase 2`](Phases/Phase%202) | Cross-domain adaptation with Deep CORAL, IDRiD transfer logs, checkpoints, visualizations. |
| [`Phases/Phase 3`](Phases/Phase%203) | Exploratory lesion-supervision / segmentation branch, logs, checkpoints, visualizations. |
| [`Phases/Phase 4`](Phases/Phase%204) | Explainability, MC-Dropout uncertainty, Grad-CAM-style overlays, compressed clinical reports. |
| [`Phases/Phase 5`](Phases/Phase%205) | Knowledge-distillation experiment, student checkpoint, results, speed plots. |
| [`docs/RESULTS_SUMMARY.md`](docs/RESULTS_SUMMARY.md) | Compact result sheet with per-phase and per-class metrics. |
| [`requirements.txt`](requirements.txt) | Practical Python dependency list inferred from the notebooks. |

Large checkpoint and archive files are intended to be tracked with Git LFS. After cloning, run `git lfs pull` if model files appear as pointer files.

## Architecture

<img src="Architecture.png" alt="HybridDR-Net architecture" width="100%" />

HybridDR-Net keeps each backbone in its natural visual regime:

| Branch | Input | Role |
| --- | ---: | --- |
| DINOv2-Large | 224 x 224 | Global retinal context, vascular layout, broad fundus structure. |
| ConvNeXt-Large | 384 x 384 | Local lesion texture, microaneurysm-scale and exudate-scale detail. |
| BCAF | fused embeddings | Lets the transformer query convolutional evidence and the convolutional branch query global context before final grading. |

The training strategy uses retinal-specific preprocessing, WeightedRandomSampler, Progressive Focal Loss, MixUp/CutMix, Deep CORAL domain alignment, BF16 mixed precision, and checkpoint selection by Quadratic Weighted Kappa (QWK).

## Phase-by-phase results

| Phase | Purpose | Evaluation | QWK | Accuracy | Macro F1 | Key note |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 1 | Foundation training | DR_MASTER test | 0.9417 | 92.14% | 0.9261 | Strong source-domain baseline after 25 epochs. |
| 2 | Cross-domain adaptation | DR_MASTER test | 0.9475 | 92.86% | 0.9324 | Source-domain performance improved after adaptation. |
| 2 | Cross-domain adaptation | IDRiD test | 0.8173 | 71.84% | 0.5724 | Best deterministic target-domain checkpoint. |
| 3 | Lesion-supervision exploration | IDRiD test | 0.8173 | 71.84% | 0.5724 | Grading preserved while segmentation remained weak. |
| 3 | Lesion-supervision exploration | DR_MASTER test | 0.9461 | 92.52% | 0.9291 | Source-domain performance largely retained. |
| 4 | Uncertainty/explainability | IDRiD test, MC-Dropout | 0.7806 | 66.99% | 0.5684 | Mild F1 recovered to 0.2000, but calibration was not deployment-ready. |
| 4 | Uncertainty/explainability | DR_MASTER subset | 0.9380 | n/a | 0.9236 | Evaluated on 2,000 DR_MASTER samples. |
| 5 | Knowledge distillation | IDRiD student | 0.5679 | 25.24% | 0.2381 | Student did not preserve teacher grading quality. |
| 5 | Knowledge distillation | DR_MASTER student | 0.4832 | 35.21% | n/a | Compression attempt documented as a limitation/future-work result. |

### Per-class F1

| Class | Phase 1 DR_MASTER | Phase 2 DR_MASTER | Phase 2/3 IDRiD | Phase 4 IDRiD MC-Dropout | Phase 5 Student IDRiD |
| --- | ---: | ---: | ---: | ---: | ---: |
| No DR | 0.8429 | 0.8566 | 0.8649 | 0.8451 | 0.0571 |
| Mild | 0.9236 | 0.9316 | 0.0000 | 0.2000 | 0.1961 |
| Moderate | 0.9082 | 0.9176 | 0.6761 | 0.6301 | 0.0588 |
| Severe NPDR | 0.9794 | 0.9814 | 0.5517 | 0.5000 | 0.4103 |
| PDR | 0.9762 | 0.9746 | 0.7692 | 0.6667 | 0.4681 |

## Visual results

| Phase | Visual artifact |
| --- | --- |
| Phase 1 | <img src="Phases/Phase%201/visualizations/training_curves_phase1.png" alt="Phase 1 training curves" width="420"> |
| Phase 1 | <img src="Phases/Phase%201/visualizations/confusion_matrix_phase1.png" alt="Phase 1 confusion matrix" width="420"> |
| Phase 2 | <img src="Phases/Phase%202/phase2_visualizations/training_curves_phase2.png" alt="Phase 2 training curves" width="420"> |
| Phase 2 | <img src="Phases/Phase%202/phase2_visualizations/domain_distribution_phase2.png" alt="Phase 2 domain distribution" width="420"> |
| Phase 3 | <img src="Phases/Phase%203/phase3_visualizations/sample_segmentation_phase3.png" alt="Phase 3 segmentation sample" width="420"> |
| Phase 4 | <img src="Phases/Phase%204/phase4_visualizations/worst_uncertain_best_confident_grid.png" alt="Phase 4 confidence and uncertainty grid" width="420"> |
| Phase 4 | <img src="Phases/Phase%204/phase4_visualizations/reliability_diagram.png" alt="Phase 4 reliability diagram" width="420"> |
| Phase 5 | <img src="Phases/Phase%205/phase5_visualizations/phase5_teacher_vs_student_qwk.png" alt="Phase 5 teacher vs student QWK" width="420"> |
| Phase 5 | <img src="Phases/Phase%205/phase5_visualizations/phase5_inference_speed.png" alt="Phase 5 inference speed" width="420"> |

## Dataset and evaluation setup

The project report and challenge notes describe a unified DR_MASTER training corpus built from three public DR sources, with augmentation and rebalancing applied to address severe class imbalance.

| Dataset component | Count noted in project docs | Role |
| --- | ---: | --- |
| EyePACS / Kaggle DR Detection | 35,126 images | Large-scale source-domain retinal grading data. |
| APTOS 2019 | 3,662 images | Additional public grading data. |
| IDRiD | 413 training images used in the project pipeline | Target-domain adaptation and lesion-supervision source. |
| DR_MASTER after augmentation | 98,750 images | Unified training/evaluation corpus. |
| DR_MASTER split | 69,124 / 14,811 / 14,815 | Train / validation / test. |
| IDRiD test set | 103 images | Target-domain disease grading evaluation. |

Raw datasets are not bundled here. The notebooks preserve the original cluster paths used during the experiments; update those paths before rerunning.

## Why the research choices make sense

| Research challenge | Project response |
| --- | --- |
| DR classes are ordinal and imbalanced. | QWK is used for checkpoint selection, while Progressive Focal Loss and WeightedRandomSampler reduce majority-class dominance. |
| Lesions can be tiny while disease context is global. | DINOv2 models broad structure; ConvNeXt preserves local texture; BCAF fuses both before classification. |
| Dataset shift is clinically important. | Deep CORAL and progressive source-target mixing adapt from DR_MASTER to IDRiD. |
| Accuracy alone is not enough for medical AI. | Phase 4 adds uncertainty, reliability analysis, per-image clinical reports, and saliency overlays. |
| Deployment may require smaller models. | Phase 5 tests EfficientNet-B4 distillation and reports the failure honestly. |

## Known limitations

| Limitation | Evidence from results |
| --- | --- |
| Mild NPDR remains the hardest target-domain grade. | Phase 2/3 IDRiD Mild F1 was 0.0000; Phase 4 recovered only 0.2000 under MC-Dropout. |
| Phase 3 segmentation is exploratory, not production-ready. | Best mean Dice was 0.1178 and was driven mainly by Soft Exudates; MA/HE/EX remained near zero. |
| Phase 4 uncertainty needs calibration. | ECE was 0.2543 and 100% of IDRiD test predictions were marked high-uncertainty under the selected threshold. |
| MedSAM refinement did not activate successfully. | Phase 4 lesion Dice/IoU refinement entries are null because the coarse masks were too weak. |
| Distillation did not meet the quality target. | Student IDRiD QWK was 0.5679 versus teacher QWK 0.8173. |
| Checkpoints are heavy. | Most teacher checkpoints are roughly 1.9 GB each and require Git LFS plus substantial storage. |

## Reproducing the notebooks

```bash
git clone https://github.com/kulharshit21/Research-Project-HybridDR-Net-.git
cd Research-Project-HybridDR-Net-
git lfs pull
python -m venv .venv
. .venv/Scripts/activate
pip install -r requirements.txt
jupyter lab
```

Run the notebooks in phase order:

1. `Phases/Phase 1/Phase 1.ipynb`
2. `Phases/Phase 2/phase2.ipynb`
3. `Phases/Phase 3/phase3.ipynb`
4. `Phases/Phase 4/phase4.ipynb`
5. `Phases/Phase 5/phase5.ipynb`

Before rerunning, update dataset, DINOv2, ConvNeXt, and checkpoint paths inside the notebooks. The original experiments used high-memory GPUs, including NVIDIA H200 for Phase 1/2 and NVIDIA H100-class hardware for later work.

## Research sources

This README is grounded in the project report plus the local experiment logs. The main external research foundations are:

| Area | Source |
| --- | --- |
| Self-supervised vision features | [DINOv2: Learning Robust Visual Features without Supervision](https://openreview.net/forum?id=a68SUt6zFt) |
| ConvNeXt backbone | [A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545) |
| Class imbalance objective | [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002) |
| Domain adaptation | [Deep CORAL: Correlation Alignment for Deep Domain Adaptation](https://arxiv.org/abs/1607.01719) |
| Uncertainty estimation | [Dropout as a Bayesian Approximation](https://proceedings.mlr.press/v48/gal16.html) |
| Medical segmentation foundation model | [Segment Anything in Medical Images](https://www.nature.com/articles/s41467-024-44824-z) |
| IDRiD dataset | [IDRiD Grand Challenge](https://idrid.grand-challenge.org/) and [IDRiD data descriptor](https://www.mdpi.com/314170) |
| EyePACS source data | [Kaggle Diabetic Retinopathy Detection](https://www.kaggle.com/c/diabetic-retinopathy-detection) |
| APTOS source data | [Kaggle APTOS 2019 Blindness Detection](https://www.kaggle.com/c/aptos2019-blindness-detection) |

## Citation

If this repository helps your work, cite the report/repository using [`CITATION.cff`](CITATION.cff).

## License

This repository uses the license provided in [`LICENSE`](LICENSE). Dataset usage remains governed by the upstream dataset terms.
