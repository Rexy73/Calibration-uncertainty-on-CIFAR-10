# Does Your Model Know When It's Wrong?
### Calibration and uncertainty on CIFAR-10 with ResNet-18

**Author:** Reyen Lourdes
**Course:** Deep Learning mini project (Project 1 of 3)
**Notebook:** `project1_calibration.ipynb` (Google Colab, T4 GPU)
**Reference paper:** Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017

> Fill in every `TODO` after running the notebook. Numbers in this README must come from your own `results.csv` and `noise_shift.csv`.

---

## 1. Motivation

A classifier that says "95% sure" should be right about 95% of the time. Modern deep networks often are not: they reach high accuracy but report confidence that is higher than their real hit rate. This matters whenever a prediction is acted on, for example deciding whether to trust the model or defer to a human.

This project asks three questions:

1. How badly calibrated is a standard ResNet-18 on CIFAR-10?
2. Which fix helps most: temperature scaling, MC Dropout, or a deep ensemble?
3. Can calibrated confidence be used to make the model say "I'm not sure", and does calibration survive when the input is noisy?

## 2. Setup

| Item | Choice |
|---|---|
| Dataset | CIFAR-10 (10 classes, 32x32 RGB) |
| Split | 45,000 train / 5,000 validation / 10,000 test (fixed split, `RandomState(42)`) |
| Model | ResNet-18 with a CIFAR-style stem (3x3 conv, no max-pool) and `Dropout(p=0.3)` before the final linear layer |
| Training | 20 epochs, SGD with Nesterov momentum 0.9, weight decay 5e-4, OneCycle LR (max 0.1), batch size 128, mixed precision |
| Augmentation | Random crop (padding 4) and horizontal flip |
| Seeds | 0, 1, 2 (seed 0 is the "baseline"; all three form the ensemble) |

**Data discipline:** the 5k validation split is used only to fit the temperature. The test set is never used to fit or select anything.

## 3. Methods compared

| Method | What it does | Inference cost |
|---|---|---|
| **Baseline** | Plain softmax of the seed-0 model | 1x |
| **Temperature scaling** | Divides logits by a single scalar T, fit on the validation set by minimising NLL (LBFGS on log T). Accuracy cannot change. | 1x |
| **MC Dropout** | Keeps dropout active at test time (BatchNorm stays in eval mode) and averages softmax over 20 stochastic passes | 20x |
| **Deep ensemble** | Averages the softmax outputs of 3 independently trained models (seeds 0, 1, 2) | 3x |

## 4. Metrics

- **Accuracy**: fraction of correct top-1 predictions.
- **ECE** (Expected Calibration Error, 15 equal-width bins): weighted average of |accuracy - confidence| per bin. Lower is better.
- **NLL**: negative log-likelihood of the true class. Penalises confident mistakes heavily.
- **Brier score**: mean squared error between the probability vector and the one-hot label (summed over classes). Lower is better.
- **Reliability diagram**: per-bin accuracy against confidence; the diagonal is perfect calibration.
- **Coverage vs accuracy**: if the model only answers when confidence >= threshold, how much accuracy is gained and how many images are refused.

## 5. How to reproduce

1. Open `project1_calibration.ipynb` in Google Colab and set **Runtime > Change runtime type > T4 GPU**.
2. Run the cells top to bottom. The Drive-mount cell saves checkpoints so a disconnect does not lose trained models.
3. Training time on a T4 (approximate, from the notebook): about 10-15 minutes for the baseline and 20-30 minutes for the two extra ensemble members. TODO: replace with your actual times.
4. The last cell downloads `results.csv`, `reliability_diagrams.png`, `coverage_accuracy.png`, `noise_shift.png` and `noise_shift.csv`.

## 6. Results

### 6.1 Main comparison (test set, 10,000 images)

| Method | Accuracy | ECE | NLL | Brier | Cost |
|---|---|---|---|---|---|
| Baseline | TODO | TODO | TODO | TODO | 1x |
| + Temperature scaling (T = TODO) | TODO | TODO | TODO | TODO | 1x |
| MC Dropout (20 passes) | TODO | TODO | TODO | TODO | 20x |
| Ensemble (3 models) | TODO | TODO | TODO | TODO | 3x |

![Reliability diagrams](reliability_diagrams.png)

### 6.2 Baseline overconfidence

- Mean confidence when correct: TODO | when wrong: TODO
- Share of mistakes made with confidence > 0.9: TODO
- Class with the largest overconfidence gap: TODO (see the per-class table in the notebook, section 5)

### 6.3 The "I'm not sure" flag

![Coverage vs accuracy](coverage_accuracy.png)

Ensemble at selected thresholds (from the table in notebook section 11):

| Threshold | Coverage | Accuracy on answered |
|---|---|---|
| 0.5 | TODO | TODO |
| 0.9 | TODO | TODO |
| 0.99 | TODO | TODO |

### 6.4 Calibration under Gaussian noise (optional experiment)

Noise of standard deviation sigma is added to the *normalised* test images.

| sigma | Baseline acc | Baseline ECE | Temp-scaled ECE | Ensemble ECE |
|---|---|---|---|---|
| 0.0 | TODO | TODO | TODO | TODO |
| 0.1 | TODO | TODO | TODO | TODO |
| 0.25 | TODO | TODO | TODO | TODO |
| 0.5 | TODO | TODO | TODO | TODO |

![Noise shift](noise_shift.png)

## 7. Discussion

Write these in your own words using your numbers. Questions to answer:

1. **Is the baseline overconfident?** Compare its ECE and the gap between confidence on correct vs wrong predictions. Guo et al. report that modern networks tend to be overconfident; state whether your run agrees. If T came out above 1, that is the same signal (T > 1 softens overconfident logits).
2. **What did temperature scaling buy for its cost?** It is one parameter, free at inference, and leaves accuracy unchanged. Say how much ECE and NLL moved.
3. **MC Dropout vs ensemble.** Compare calibration against inference cost. Note that dropout is only applied before the final layer, so MC Dropout here captures much less model diversity than three separately trained networks.
4. **Does a better-calibrated model make a better "I'm not sure" flag?** Use the coverage-accuracy curves: which method gives the highest accuracy at, say, 90% coverage?
5. **Under noise,** which methods keep their ECE low, and which degrade? Temperature is fit on clean validation data, so say whether that fit still holds when the input distribution shifts.

## 8. Limitations (be honest about these)

- **One training run for the baseline, temperature scaling and MC Dropout** (seed 0). Small differences between methods may be within seed-to-seed noise; the ensemble is the only method that uses three seeds.
- **Only 20 epochs.** Calibration depends on training length and regularisation, so the results may not transfer to longer schedules.
- **All models train with dropout 0.3**, including the "baseline", which only turns it off at evaluation time.
- **ECE depends on binning** (15 equal-width bins) and can be noisy with few samples per bin.
- **Gaussian noise is a simple synthetic shift**, not natural distribution shift such as CIFAR-10-C.
- Inference cost labels (1x, 20x, 3x) count forward passes, not measured wall-clock time.

## 9. Files

| File | Description |
|---|---|
| `project1_calibration.ipynb` | Full pipeline: data, training, all methods, plots |
| `results.csv` | Main comparison table |
| `reliability_diagrams.png` | Reliability diagrams for the four methods |
| `coverage_accuracy.png` | Selective-prediction curves |
| `noise_shift.csv`, `noise_shift.png` | Gaussian-noise experiment |

## 10. References

- C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. *On Calibration of Modern Neural Networks.* ICML 2017.
- Y. Gal, Z. Ghahramani. *Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning.* ICML 2016.
- B. Lakshminarayanan, A. Pritzel, C. Blundell. *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles.* NeurIPS 2017.
