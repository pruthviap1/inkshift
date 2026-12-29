# Inkshift

**How reliable is a digit classifier when a scanned label slips by one pixel?** This experiment compares clean inputs, noise and horizontal misalignment. It also tests whether a prediction set can flag uncertain cases for review.

![Original model accuracy on 450 images is 95.6% on clean inputs, 86.7% under noise, and 44.9% after a one-pixel shift.](docs/results.svg)

## Try the failure case

Download the repository and open [demo.html](demo.html). Choose a sample digit and select **Shift right**. Change **Training** from **Original** to **Augmented**. Watch the prediction change, then compare the accuracy and review rate across all 450 test cases. Draw a digit to try a new input.

Use Python 3.12 in a clean virtual environment to reproduce the experiment.

```bash
python -m pip install -r requirements.txt
python -m inkshift
python -m unittest discover -v
```

The CLI fits both models and writes [the full evaluation](docs/metrics.json) plus [the parameters used by the browser](model.js). No network access is needed once the dependencies are installed.

## Results

| Input condition | Original accuracy | Augmented accuracy | Original set coverage | Augmented set coverage |
| --- | ---: | ---: | ---: | ---: |
| Clean | 95.6% | 92.2% | 95.6% | 94.7% |
| Gaussian noise | 86.7% | 72.4% | 87.3% | 82.0% |
| One pixel right | 44.9% | 88.7% | 47.8% | 94.4% |

The augmented model recovered **43.8 percentage points** on shifted images, with lower accuracy on clean and noisy inputs. Augmentation was added after observing the shift failure. This comparison is exploratory and uses the same test images. A fresh scan sample would be needed for an independent follow-up.

### Method

1. [Partition](inkshift/model.py) 1,797 images into 898 training, 449 calibration and 450 test rows using fixed random seeds. Scale pixel values by the known maximum of 16.
2. Fit multinomial logistic regression. A second model adds left and right translations of each training row. Both models see exactly the same clean calibration and test indices.
3. Score each calibration row with `1 − probability assigned to its true label`. For target coverage `1 − α`, take the score at rank `ceil((n + 1)(1 − α))`, capped by a fallback threshold of 1. Include each class whose score is at most that threshold.
4. Send empty or multiple-label sets to review. A single label gets an automatic decision. Top-1 accuracy measures all rows. Accepted accuracy measures only automatic decisions.
5. Compare the same test rows under no change, clipped Gaussian noise with standard deviation 0.23 and a right shift with zero padding. The table uses the 98% coverage target.

**Why coverage can miss its target.** Split conformal prediction provides marginal coverage under exchangeability. A particular fixed split can fall short. Image shifts also break the assumption that calibration and deployment data follow the same distribution. The original model still accepted 206 incorrect shifted predictions, so an uncertainty rule alone did not solve the problem.

The ten clickable examples are selected from correctly classified originals for exploration. All rows count in the report. The dataset split is by image, so it cannot isolate performance on unseen writers. Freehand browser input also differs from the dataset.

### Data and reading

E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [scikit-learn subset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) provides the 8×8 images. Changes include rescaling and synthetic perturbations. The small example gallery contains selected copies.

[An introduction to conformal prediction](https://arxiv.org/abs/2107.07511) · [Model tests](tests/test_model.py)
