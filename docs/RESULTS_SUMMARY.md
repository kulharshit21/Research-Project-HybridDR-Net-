# HybridDR-Net Results Summary

This document condenses the results read from the local PDF report, notebooks, JSON logs, CSV histories, and ZIP report artifacts.

## Best checkpoints by research question

| Question | Best observed answer | Artifact |
| --- | --- | --- |
| How strong is the source-domain classifier? | Phase 2 DR_MASTER QWK 0.9475, accuracy 92.86%, macro F1 0.9324. | `Phases/Phase 2/logs/phase2_metrics_summary.json` |
| Does IDRiD domain adaptation work? | Phase 2 IDRiD QWK 0.8173, accuracy 71.84%, macro F1 0.5724. | `Phases/Phase 2/logs/phase2_metrics_summary.json` |
| Does segmentation improve grading? | Grading QWK stayed 0.8173, but lesion segmentation remained weak. | `Phases/Phase 3/logs/phase3_metrics_summary.json` |
| Does uncertainty reveal the hard cases? | Mild NPDR had the highest mean uncertainty at 0.6032. | `Phases/Phase 4/phase4_reports/phase4_summary.json` |
| Did distillation succeed? | No. Student IDRiD QWK was 0.5679, below teacher 0.8173. | `Phases/Phase 5/phase5_reports/phase5_results.json` |

## Phase 1: Foundation training on DR_MASTER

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

## Phase 2: Cross-domain adaptation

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

Notes:

- Best combined QWK was 0.8842.
- Best IDRiD QWK was reached early, at the epoch-6 checkpoint according to notebook outputs.
- Mild NPDR collapsed on IDRiD because the target-domain Mild class had very few usable training examples.

## Phase 3: Exploratory lesion supervision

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

Best lesion Dice by validation history:

| Lesion | Best Dice pattern |
| --- | ---: |
| Microaneurysms (MA) | near 0 |
| Hemorrhages (HE) | near 0 |
| Hard exudates (EX) | 0.0016 at best tracked point |
| Soft exudates (SE) | 0.4697 |

Interpretation: the segmentation signal was dominated by Soft Exudates. The frozen-backbone decoder did not reliably learn small, low-contrast MA/HE/EX lesions.

## Phase 4: Explainability and uncertainty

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
| Per-image reports | 103 |

Mean uncertainty per IDRiD grade:

| Grade | Mean uncertainty |
| --- | ---: |
| No DR | 0.4662 |
| Mild | 0.6032 |
| Moderate | 0.4686 |
| Severe NPDR | 0.4584 |
| PDR | 0.4340 |

Prediction distribution from Phase 4 per-image reports:

| Predicted grade | Count |
| --- | ---: |
| No DR | 37 |
| Mild | 5 |
| Moderate | 41 |
| Severe NPDR | 9 |
| PDR | 11 |

True distribution from Phase 4 per-image reports:

| True grade | Count |
| --- | ---: |
| No DR | 34 |
| Mild | 5 |
| Moderate | 32 |
| Severe NPDR | 19 |
| PDR | 13 |

Interpretation: Phase 4 is valuable as an uncertainty and explainability layer, but the selected uncertainty threshold was too aggressive and calibration was not clinical-grade.

## Phase 5: Knowledge distillation

| Metric | Teacher | Student |
| --- | ---: | ---: |
| IDRiD QWK | 0.8173 | 0.5679 |
| DR_MASTER QWK | 0.9463 | 0.4832 |
| IDRiD macro F1 | 0.5724 | 0.2381 |
| Mild F1 | 0.0000 | 0.1961 |
| Parameters | 517.05M | 22.13M |
| Inference latency | 22.48 ms | 11.72 ms |

| Student class | IDRiD F1 |
| --- | ---: |
| No DR | 0.0571 |
| Mild | 0.1961 |
| Moderate | 0.0588 |
| Severe NPDR | 0.4103 |
| PDR | 0.4681 |

Interpretation: the student was smaller and faster, and it recovered some Mild-class signal, but it did not preserve teacher performance. The report frames this as future work rather than a completed deployment result.
