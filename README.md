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

## Overview

HybridDR-Net is a multi-phase research project for five-class diabetic retinopathy (DR) grading from retinal fundus images. It combines a transformer branch, DINOv2-Large, with a convolutional branch, ConvNeXt-Large, and fuses both through Bidirectional Cross-Attention Fusion (BCAF). The project was designed around practical medical-AI issues: severe class imbalance, subtle neighbouring-grade boundaries, domain shift between datasets, uncertainty-aware interpretation, lesion-level grounding, and lightweight deployment attempts.

This repository contains the full project artifacts available in this workspace: final report, notebooks, logs, metrics summaries, visualizations, model checkpoints, compressed clinical reports, challenge-resolution notes, citation metadata, and an expanded result summary.

Important: this is an academic research prototype, not a clinical diagnostic device. It should not be used for medical decision-making without independent clinical validation, calibration, regulatory review, and prospective testing.

## Table of Contents

- [Research Snapshot](#research-snapshot)
- [Abstract](#abstract)
- [Core Contributions](#core-contributions)
- [Problem Statement](#problem-statement)
- [Repository Map](#repository-map)
- [Model Architecture](#model-architecture)
- [Dataset Construction](#dataset-construction)
- [Methodology and Roadmap](#methodology-and-roadmap)
- [Headline Results](#headline-results)
- [Detailed Results](#detailed-results)
- [Visual Evidence](#visual-evidence)
- [Key Findings](#key-findings)
- [Known Limitations](#known-limitations)
- [Future Work](#future-work)
- [Reproduction Guide](#reproduction-guide)
- [Artifact Notes](#artifact-notes)
- [Academic Notes](#academic-notes)
- [Research Sources](#research-sources)
- [Citation](#citation)

## Research Snapshot

| Item | Details |
| --- | --- |
| Project title | HybridDR-Net: Bidirectional Cross-Attention Fusion of DINOv2 and ConvNeXt for Multi-Stage Diabetic Retinopathy Grading |
| Team | Harshit Ravindra Kulkarni and Harshit Aman |
| Guide | Dr. Malathi D, Department of Computing Technologies |
| Institution context | SRM Institute of Science and Technology, 21CSP302L project report, April 2026 |
| Task | Five-class diabetic retinopathy grading: No DR, Mild NPDR, Moderate NPDR, Severe NPDR, PDR |
| Main architecture | DINOv2-Large + ConvNeXt-Large + Bidirectional Cross-Attention Fusion |
| Primary metric | Quadratic Weighted Kappa (QWK), supported by accuracy, macro F1, per-class F1, Dice/IoU, ECE, and latency |
| Main datasets | DR_MASTER, EyePACS/Kaggle DR Detection, APTOS 2019, IDRiD |
| Strongest source-domain result | DR_MASTER QWK 0.9475, accuracy 92.86%, macro F1 0.9324 |
| Strongest target-domain result | IDRiD QWK 0.8173 without target-grade fine-tuning |
| Publication note | Accepted for presentation at HCSET 2026, Paper ID: 2026HCSET4115, according to Appendix B of the report |

## Abstract

Diabetic retinopathy is a leading cause of preventable vision loss, but automated grading remains difficult because retinal datasets are imbalanced, neighbouring disease grades can differ only through subtle lesions, and models trained on one dataset often degrade on another. HybridDR-Net addresses these issues with a dual-encoder architecture that combines DINOv2-Large for global retinal context and ConvNeXt-Large for local lesion texture. The BCAF module lets each branch refine its representation using information from the other before final classification.

The training pipeline uses WeightedRandomSampler, Progressive Focal Loss, MixUp/CutMix, BF16 mixed precision, gradient accumulation, QWK-based checkpointing, and Deep CORAL domain adaptation with progressive source-target mixing. Across the experimental phases, the system achieved strong source-domain grading on DR_MASTER and meaningful transfer to IDRiD. Later phases add exploratory lesion supervision, uncertainty analysis, saliency-style visual reports, and a knowledge-distillation attempt. The final interpretation is intentionally transparent: the grading model is strong, cross-domain transfer is useful, Mild NPDR remains the key target-domain weakness, segmentation is exploratory, calibration needs work, and distillation is future work rather than a completed deployment result.

## Core Contributions

| Contribution | What was done | Why it matters |
| --- | --- | --- |
| Hybrid dual-encoder grading | Combined DINOv2-Large and ConvNeXt-Large in one model. | Captures both global retinal context and local lesion-level texture. |
| Bidirectional Cross-Attention Fusion | Added BCAF instead of simple late concatenation. | Allows global and local branches to exchange information before classification. |
| Large-scale imbalance-aware training | Built DR_MASTER and trained with WeightedRandomSampler plus Progressive Focal Loss. | Reduces majority-class bias and improves severe-grade learning. |
| Cross-domain adaptation | Used Deep CORAL and progressive DR_MASTER-to-IDRiD source-target mixing. | Tests whether the model transfers beyond a single closed benchmark. |
| Exploratory lesion supervision | Added a Phase 3 segmentation decoder for MA, HE, EX, and SE lesion masks. | Studies whether grading features contain spatial lesion information. |
| Trustworthiness analysis | Added uncertainty plots, reliability analysis, confidence-vs-uncertainty views, and per-image reports. | Moves beyond accuracy-only reporting. |
| Honest compression attempt | Tested an EfficientNet-B4 student in Phase 5 and reported the performance gap. | Documents deployment barriers instead of hiding failed experiments. |

## Problem Statement

Automated DR grading is difficult for three connected reasons.

| Challenge | Project interpretation | HybridDR-Net response |
| --- | --- | --- |
| Class imbalance | Public retinal datasets are dominated by No DR and moderate disease, while Severe NPDR and PDR are less common but clinically important. | Weighted sampling, augmentation, class-aware focal weighting, and QWK-based checkpointing. |
| Subtle ordinal boundaries | No DR vs Mild NPDR and Mild vs Moderate NPDR may differ only by faint microaneurysms or small lesion clusters. | Dual-resolution feature extraction using global DINOv2 context and local ConvNeXt texture. |
| Domain shift | Retinal images differ by camera, contrast, acquisition protocol, field of view, and population. | Deep CORAL alignment and progressive source-target mixing from DR_MASTER to IDRiD. |

The project therefore does not treat DR grading as a simple image classification benchmark. It treats it as a medical-imaging research problem where robustness, class-level behaviour, uncertainty, and limitations must be reported together.

## Repository Map

| Path | Contents |
| --- | --- |
| [`FINAL DOC REPORT.pdf`](FINAL%20DOC%20REPORT.pdf) | Complete 69-page project report with abstract, literature survey, sprint methodology, results, conclusion, appendices, and references. |
| [`Probelms and Solutions.docx`](Probelms%20and%20Solutions.docx) | Challenge-resolution document covering dataset issues, architecture design, phase failures, paper corrections, and lessons learned. |
| [`Architecture.png`](Architecture.png) | Main architecture diagram. |
| [`Phases/Phase 1`](Phases/Phase%201) | Foundation training on DR_MASTER, notebook, logs, checkpoints, and visualizations. |
| [`Phases/Phase 2`](Phases/Phase%202) | Cross-domain adaptation with Deep CORAL, logs, checkpoints, and visualizations. |
| [`Phases/Phase 3`](Phases/Phase%203) | Exploratory lesion-supervision notebook, segmentation/grading logs, checkpoints, and visualizations. |
| [`Phases/Phase 4`](Phases/Phase%204) | Explainability and uncertainty analysis, Grad-CAM-style overlays, compact summary, full compressed reports. |
| [`Phases/Phase 5`](Phases/Phase%205) | Knowledge-distillation experiment, student checkpoint, result JSON, and visualizations. |
| [`docs/RESULTS_SUMMARY.md`](docs/RESULTS_SUMMARY.md) | Compact per-phase result sheet extracted from logs and reports. |
| [`assets/hybriddr-net-banner.svg`](assets/hybriddr-net-banner.svg) | Animated README banner. |
| [`CITATION.cff`](CITATION.cff) | Citation metadata for GitHub citation UI. |
| [`requirements.txt`](requirements.txt) | Practical dependency list inferred from the notebooks. |

Large `.pth` checkpoints and the large Phase 4 report archive are tracked with Git LFS. After cloning, run `git lfs pull` if checkpoint files appear as small pointer files.

## Model Architecture

<img src="Architecture.png" alt="HybridDR-Net architecture" width="100%" />

HybridDR-Net keeps each backbone in a resolution regime suited to its design.

| Component | Input / role | Design reason |
| --- | --- | --- |
| DINOv2-Large branch | 224 x 224 input; global retinal structure and long-range dependencies. | Helps model vascular arrangement, optic-disc context, and broad disease distribution. |
| ConvNeXt-Large branch | 384 x 384 input; local lesion and texture evidence. | Preserves spatial detail needed for microaneurysms, haemorrhages, and exudates. |
| BCAF fusion | Bidirectional attention between transformer and convolutional embeddings. | Lets global context modulate local evidence and local lesions refine global interpretation. |
| Classifier head | Regularized multi-layer grading head. | Produces five-class DR prediction with ordinal-aware checkpointing through QWK. |
| Phase 3 decoder | Lightweight lesion decoder over Phase 2 features. | Exploratory test of whether grading features support pixel-level lesion grounding. |

### Training Design

| Training choice | Purpose |
| --- | --- |
| Progressive Focal Loss | Staged emphasis on clinically important minority classes while avoiding unstable early over-weighting. |
| WeightedRandomSampler | Gives minority grades more exposure during optimization. |
| MixUp/CutMix | Improves generalization under limited and imbalanced visual evidence. |
| CLAHE preprocessing | Enhances retinal contrast and lesion visibility. |
| No vertical flips | Avoids anatomically implausible fundus transformations. |
| BF16 mixed precision | Makes the 517M-parameter teacher feasible on high-memory GPUs. |
| Gradient accumulation | Maintains large effective batch size without requiring the full batch in memory at once. |
| QWK checkpoint selection | Selects models for ordinal consistency, not just raw accuracy. |
| Deep CORAL | Aligns second-order source and target feature statistics for domain adaptation. |

## Dataset Construction

The project report and challenge notes describe DR_MASTER as a unified training corpus built from public diabetic-retinopathy datasets and rebalanced for five-class grading.

| Dataset component | Count noted in project docs | Role |
| --- | ---: | --- |
| EyePACS / Kaggle DR Detection | 35,126 images | Large source-domain grading set. |
| APTOS 2019 | 3,662 images | Additional public retinal grading data. |
| IDRiD | 413 training images used in the project pipeline | Target-domain adaptation and lesion-supervision source. |
| DR_MASTER after augmentation | 98,750 images | Unified grading corpus after rebalancing and augmentation. |
| DR_MASTER split | 69,124 / 14,811 / 14,815 | Train / validation / test. |
| IDRiD test set | 103 images | Target-domain disease grading evaluation. |

### Rebalancing Strategy

| Issue | Resolution documented in the project files |
| --- | --- |
| No single dataset was large enough for a 517M-parameter dual-branch teacher. | Combined EyePACS, APTOS 2019, and IDRiD into DR_MASTER. |
| No DR dominated the raw combined pool. | Downsampled No DR and augmented minority grades. |
| Mild NPDR was scarce in IDRiD. | Used oversampling during adaptation phases, but still reported Mild collapse honestly. |
| Standard augmentation could create invalid fundus anatomy. | Excluded vertical flips and kept geometric transforms clinically plausible. |
| Fine retinal details needed stronger contrast. | Applied retinal-specific CLAHE with controlled settings. |

Raw datasets are not bundled in this repository. The notebooks preserve the original cluster paths used during the experiments; update dataset, model, and checkpoint paths before rerunning.

## Methodology and Roadmap

The project was implemented as a staged research pipeline rather than a one-shot classifier.

| Phase | Research goal | Main artifact |
| --- | --- | --- |
| Phase 1 | Build a strong DR_MASTER source-domain baseline. | [`Phases/Phase 1/Phase 1.ipynb`](Phases/Phase%201/Phase%201.ipynb) |
| Phase 2 | Adapt the Phase 1 model to IDRiD using Deep CORAL and progressive source-target mixing. | [`Phases/Phase 2/phase2.ipynb`](Phases/Phase%202/phase2.ipynb) |
| Phase 3 | Explore lesion-level supervision while preserving grading performance. | [`Phases/Phase 3/phase3.ipynb`](Phases/Phase%203/phase3.ipynb) |
| Phase 4 | Analyze uncertainty, reliability, confidence, and per-image visual explanations. | [`Phases/Phase 4/phase4.ipynb`](Phases/Phase%204/phase4.ipynb) |
| Phase 5 | Attempt teacher-student distillation for lighter deployment. | [`Phases/Phase 5/phase5.ipynb`](Phases/Phase%205/phase5.ipynb) |

### Research Objectives

| Objective | Status in this repository |
| --- | --- |
| Develop a five-class DR grading framework combining global and local retinal features. | Completed through DINOv2 + ConvNeXt + BCAF. |
| Reduce class imbalance effects. | Completed through weighted sampling, augmentation, and Progressive Focal Loss. |
| Improve cross-domain transfer from DR_MASTER to IDRiD. | Completed in Phase 2 with QWK 0.8173 on IDRiD. |
| Explore lesion-level supervision. | Attempted in Phase 3; useful insight but not a validated segmentation system. |
| Support explainability, uncertainty, calibration, and deployment extensions. | Partially completed in Phases 4 and 5; several items remain future work. |

### Phase 2 Domain Schedule

| Stage | Source-target mix | Rationale |
| --- | --- | --- |
| Early adaptation | 80/20 DR_MASTER/IDRiD | Preserve source-domain grading stability while introducing target distribution. |
| Middle adaptation | 60/40 DR_MASTER/IDRiD | Increase target influence after the model remains stable. |
| Late adaptation | 40/60 DR_MASTER/IDRiD | Push feature alignment toward IDRiD while monitoring source retention. |

The report interprets this schedule as constructive rather than destructive: Phase 2 improved DR_MASTER QWK while also reaching useful IDRiD transfer.

## Headline Results

| Best result | Value | Where it comes from |
| --- | ---: | --- |
| Best source-domain QWK | 0.9475 | Phase 2 DR_MASTER test |
| Best source-domain accuracy | 92.86% | Phase 2 DR_MASTER test |
| Best source-domain macro F1 | 0.9324 | Phase 2 DR_MASTER test |
| Best deterministic target-domain QWK | 0.8173 | Phase 2/3 IDRiD test |
| Best target-domain Mild F1 | 0.2000 | Phase 4 MC-Dropout IDRiD inference |
| Best Phase 3 mean Dice | 0.1178 | Phase 3 validation history |
| Strongest lesion channel | Soft Exudates, Dice about 0.470 | Phase 3 validation history and report |
| Phase 4 expected calibration error | 0.2543 | Phase 4 uncertainty report |
| Teacher model size | 517.05M parameters | Phase 5 teacher report |
| Student model size | 22.13M parameters | Phase 5 student report |
| Student speedup | 1.92x | 11.72 ms student vs 22.48 ms teacher |

## Detailed Results

### Phase 1: Foundation Training on DR_MASTER

| Metric | Value |
| --- | ---: |
| Train / validation / test size | 69,124 / 14,811 / 14,815 |
| Epochs run | 25 |
| Best validation QWK | 0.9462 |
| Best validation accuracy | 92.54% |
| Best validation macro F1 | 0.9300 |
| Test QWK | 0.9417 |
| Test accuracy | 92.14% |
| Test macro F1 | 0.9261 |
| Training time | 140.11 minutes |

| Class | Test F1 |
| --- | ---: |
| No DR | 0.8429 |
| Mild | 0.9236 |
| Moderate | 0.9082 |
| Severe NPDR | 0.9794 |
| PDR | 0.9762 |

Interpretation: Phase 1 established the main source-domain baseline. The report highlights high performance on Severe NPDR and PDR as clinically relevant because these grades are important for timely referral.

### Phase 2: Cross-Domain Adaptation

| Dataset | QWK | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| DR_MASTER test | 0.9475 | 92.86% | 0.9324 |
| IDRiD test | 0.8173 | 71.84% | 0.5724 |

| Class | DR_MASTER F1 | IDRiD F1 |
| --- | ---: | ---: |
| No DR | 0.8566 | 0.8649 |
| Mild | 0.9316 | 0.0000 |
| Moderate | 0.9176 | 0.6761 |
| Severe NPDR | 0.9814 | 0.5517 |
| PDR | 0.9746 | 0.7692 |

Interpretation: Phase 2 is the strongest research result. DR_MASTER QWK improved from 0.9417 to 0.9475, while IDRiD reached 0.8173 without target-grade fine-tuning. However, Mild NPDR collapsed on IDRiD, showing that domain alignment cannot replace missing class evidence.

### Phase 3: Exploratory Lesion Supervision

| Dataset / task | Metric | Value |
| --- | --- | ---: |
| IDRiD grading | QWK | 0.8173 |
| IDRiD grading | Accuracy | 71.84% |
| IDRiD grading | Macro F1 | 0.5724 |
| IDRiD grading | Mild F1 | 0.0000 |
| DR_MASTER grading | QWK | 0.9461 |
| DR_MASTER grading | Accuracy | 92.52% |
| DR_MASTER grading | Macro F1 | 0.9291 |
| Lesion segmentation | Best mean Dice | 0.1178 |

| Lesion channel | Observed behaviour |
| --- | --- |
| Microaneurysms (MA) | Near-zero Dice; very weak localization. |
| Haemorrhages (HE) | Near-zero Dice; very weak localization. |
| Hard exudates (EX) | Very low Dice; weak and inconsistent activation. |
| Soft exudates (SE) | Strongest lesion channel, about 0.470 Dice at the best tracked point. |

Interpretation: the report treats Phase 3 as a diagnostic extension, not a finished segmentation module. The grading pathway stayed stable, but a frozen grading representation was not enough for reliable multi-class lesion masks.

### Phase 4: Explainability and Uncertainty

| Metric | Value |
| --- | ---: |
| IDRiD QWK with MC-Dropout | 0.7806 |
| IDRiD accuracy | 66.99% |
| IDRiD macro F1 | 0.5684 |
| IDRiD Mild F1 | 0.2000 |
| Expected calibration error | 0.2543 |
| High-uncertainty percentage | 100.00% |
| DR_MASTER subset QWK | 0.9380 |
| DR_MASTER subset macro F1 | 0.9236 |
| DR_MASTER subset size | 2,000 |
| Per-image clinical/explainability reports | 103 |

| Grade | Mean uncertainty |
| --- | ---: |
| No DR | 0.4662 |
| Mild | 0.6032 |
| Moderate | 0.4686 |
| Severe NPDR | 0.4584 |
| PDR | 0.4340 |

| Distribution | No DR | Mild | Moderate | Severe NPDR | PDR |
| --- | ---: | ---: | ---: | ---: | ---: |
| True IDRiD labels | 34 | 5 | 32 | 19 | 13 |
| Phase 4 predictions | 37 | 5 | 41 | 9 | 11 |

Interpretation: Phase 4 shows why uncertainty matters. Mild NPDR had the highest mean uncertainty, matching the report's explanation that Mild is the weakest target-domain boundary. However, the ECE of 0.2543 and 100% high-uncertainty flag rate show that threshold tuning and calibration are still required.

### Phase 5: Knowledge Distillation

| Metric | Teacher | Student |
| --- | ---: | ---: |
| IDRiD QWK | 0.8173 | 0.5679 |
| DR_MASTER QWK | 0.9463 | 0.4832 |
| IDRiD macro F1 | 0.5724 | 0.2381 |
| Mild F1 | 0.0000 | 0.1961 |
| Parameters | 517.05M | 22.13M |
| Inference latency | 22.48 ms | 11.72 ms |
| Speedup | n/a | 1.92x |
| Student checkpoint size | n/a | 85.15 MB |

| Student class | IDRiD F1 |
| --- | ---: |
| No DR | 0.0571 |
| Mild | 0.1961 |
| Moderate | 0.0588 |
| Severe NPDR | 0.4103 |
| PDR | 0.4681 |

Interpretation: the student was smaller and faster, but the grading quality dropped too much. The honest conclusion is that Phase 5 is an attempted deployment direction, not a successful replacement for the teacher.

## Visual Evidence

| Phase | Visual artifact |
| --- | --- |
| Phase 1 | <img src="Phases/Phase%201/visualizations/training_curves_phase1.png" alt="Phase 1 training curves" width="420"> |
| Phase 1 | <img src="Phases/Phase%201/visualizations/confusion_matrix_phase1.png" alt="Phase 1 confusion matrix" width="420"> |
| Phase 2 | <img src="Phases/Phase%202/phase2_visualizations/training_curves_phase2.png" alt="Phase 2 training curves" width="420"> |
| Phase 2 | <img src="Phases/Phase%202/phase2_visualizations/domain_distribution_phase2.png" alt="Phase 2 domain distribution" width="420"> |
| Phase 2 | <img src="Phases/Phase%202/phase2_visualizations/per_class_f1_phase2.png" alt="Phase 2 per-class F1" width="420"> |
| Phase 3 | <img src="Phases/Phase%203/phase3_visualizations/sample_segmentation_phase3.png" alt="Phase 3 segmentation sample" width="420"> |
| Phase 3 | <img src="Phases/Phase%203/phase3_visualizations/lesion_dice_phase3.png" alt="Phase 3 lesion Dice" width="420"> |
| Phase 4 | <img src="Phases/Phase%204/phase4_visualizations/worst_uncertain_best_confident_grid.png" alt="Phase 4 confidence and uncertainty grid" width="420"> |
| Phase 4 | <img src="Phases/Phase%204/phase4_visualizations/reliability_diagram.png" alt="Phase 4 reliability diagram" width="420"> |
| Phase 4 | <img src="Phases/Phase%204/phase4_visualizations/confidence_vs_uncertainty.png" alt="Phase 4 confidence versus uncertainty" width="420"> |
| Phase 5 | <img src="Phases/Phase%205/phase5_visualizations/phase5_teacher_vs_student_qwk.png" alt="Phase 5 teacher vs student QWK" width="420"> |
| Phase 5 | <img src="Phases/Phase%205/phase5_visualizations/phase5_inference_speed.png" alt="Phase 5 inference speed" width="420"> |

## Key Findings

| Finding | Evidence |
| --- | --- |
| Hybrid global-local fusion is effective for source-domain grading. | Phase 1 DR_MASTER QWK 0.9417 and Phase 2 DR_MASTER QWK 0.9475. |
| Cross-domain adaptation helped without destroying source performance. | Phase 2 improved source QWK and achieved IDRiD QWK 0.8173. |
| Severe-grade detection is a strength. | Phase 1/2 F1 for Severe NPDR and PDR remained high on DR_MASTER. |
| Mild NPDR is the hardest target-domain grade. | IDRiD Mild F1 was 0.0000 in Phases 2/3 and had the highest uncertainty in Phase 4. |
| Lesion supervision exposed representation limits. | SE had meaningful activation, but MA/HE/EX remained weak. |
| Calibration is not yet clinical-grade. | Phase 4 ECE was 0.2543 and all IDRiD predictions were flagged high-uncertainty under the selected threshold. |
| Distillation needs stronger design. | Student QWK was much lower than teacher QWK despite smaller size and 1.92x speedup. |

## Known Limitations

| Limitation | Evidence from results | What it means |
| --- | --- | --- |
| IDRiD Mild NPDR scarcity | Phase 2/3 Mild F1 0.0000; only five Mild cases in the Phase 4 true test distribution. | The model lacks enough target-domain evidence for a stable Mild boundary. |
| Segmentation is exploratory | Best mean Dice 0.1178, with useful signal mainly for Soft Exudates. | Phase 3 should not be presented as a validated lesion segmentation system. |
| MedSAM refinement was blocked | Phase 4 lesion Dice/IoU refinement values are null in the compact report. | Coarse masks were too weak to trigger useful prompt refinement. |
| Calibration needs work | ECE 0.2543 and 100% high-uncertainty flag rate. | Confidence scores and uncertainty thresholds need calibration before clinical use. |
| Teacher is too large for easy deployment | Teacher has about 517M parameters and large checkpoints. | Practical deployment needs compression, pruning, distillation, or architectural redesign. |
| Distillation attempt did not meet target | Student IDRiD QWK 0.5679 vs teacher 0.8173. | Phase 5 is a future-work starting point, not a deployable solution. |

## Future Work

The report's future enhancement roadmap is directly tied to observed limitations.

| Future area | Planned enhancement |
| --- | --- |
| Explainability and reliability | GradCAM++, MC-Dropout, ECE tracking, temperature scaling, class-specific threshold tuning. |
| Segmentation | Stronger decoder, Dice-focal or Dice-BCE losses, partially unfrozen backbone, better lesion-specific supervision. |
| Deployment | Improved distillation, pretrained student initialization, feature-level distillation, smaller but stronger student architectures. |
| Validation | Evaluation on external datasets such as MESSIDOR-2, DDR, or other multi-centre cohorts with scanner diversity. |
| Dataset balance | More target-domain Mild NPDR samples and stronger annotation coverage for borderline grades. |

## Reproduction Guide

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

Before rerunning, update dataset paths, pretrained DINOv2 paths, ConvNeXt checkpoint paths, and phase checkpoint paths inside the notebooks. The original experiments used high-memory GPU configurations, including NVIDIA H200 for Phase 1/2 and an 80GB-class setup for later stages as reflected in the notebook/report artifacts.

## Artifact Notes

| Artifact type | Notes |
| --- | --- |
| Checkpoints | Tracked through Git LFS because several `.pth` files are around 1.9 GB. |
| Phase 4 reports | Full per-image report archive is compressed as `phase4_reports.zip`; compact metrics are in `phase4_summary.json`. |
| Extracted logs | Small JSON/CSV summaries are extracted for easier inspection without opening ZIPs. |
| Visualizations | Key plots are extracted so the README can render visual evidence directly. |
| Notebooks | Notebooks preserve original research paths and outputs; path edits are required for another machine. |

## Academic Notes

| Item | Detail |
| --- | --- |
| Conference presentation | Appendix B reports acceptance at the International Conference on Human Centric Solutions for Emerging Technologies (HCSET 2026), Paper ID 2026HCSET4115. |
| Originality check | Appendix C reports Turnitin similarity index of 4%. |
| Integrity flags | Appendix C reports 0 integrity flags. |
| Reporting style | The report explicitly distinguishes validated grading outcomes from exploratory segmentation, calibration, and distillation findings. |

## Research Sources

This README is grounded in the project report plus the local notebooks, JSON logs, CSV histories, and report ZIPs. The main external research foundations are:

| Area | Source |
| --- | --- |
| Self-supervised vision features | [DINOv2: Learning Robust Visual Features without Supervision](https://openreview.net/forum?id=a68SUt6zFt) |
| ConvNeXt backbone | [A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545) |
| Class imbalance objective | [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002) |
| Domain adaptation | [Deep CORAL: Correlation Alignment for Deep Domain Adaptation](https://arxiv.org/abs/1607.01719) |
| Uncertainty estimation | [Dropout as a Bayesian Approximation](https://proceedings.mlr.press/v48/gal16.html) |
| Calibration | [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html) |
| Medical segmentation foundation model | [Segment Anything in Medical Images](https://www.nature.com/articles/s41467-024-44824-z) |
| Knowledge distillation | [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) |
| IDRiD dataset | [IDRiD Grand Challenge](https://idrid.grand-challenge.org/) and [IDRiD data descriptor](https://www.mdpi.com/314170) |
| EyePACS source data | [Kaggle Diabetic Retinopathy Detection](https://www.kaggle.com/c/diabetic-retinopathy-detection) |
| APTOS source data | [Kaggle APTOS 2019 Blindness Detection](https://www.kaggle.com/c/aptos2019-blindness-detection) |

## Citation

If this repository helps your work, cite the report/repository using [`CITATION.cff`](CITATION.cff).

```bibtex
@misc{hybriddrnet2026,
  title = {HybridDR-Net: Bidirectional Cross-Attention Fusion of DINOv2 and ConvNeXt for Multi-Stage Diabetic Retinopathy Grading},
  author = {Harshit Ravindra Kulkarni and Harshit Aman},
  year = {2026},
  url = {https://github.com/kulharshit21/Research-Project-HybridDR-Net-}
}
```

## License

This repository uses the license provided in [`LICENSE`](LICENSE). Dataset usage remains governed by the upstream dataset terms.
