# Don’t Throw Them Away

**Forgetting-Guided Augmentation of Least-Forgotten Training Examples**

MIS583 Deep Learning final project · Group 6 · National Sun Yat-sen University
Ying-Cheng Wang, Pei-Fang Lin, and Yu-Han Lin

## Project overview

Can training examples that are easy to remove still be useful when augmented? We build on Toneva et al. (ICLR 2019), who used example forgetting to identify training samples that could be removed with relatively little loss in accuracy. We test whether the same ranking can guide **which samples receive additional augmentation and how strong it should be**.

We train ResNet-18 on CIFAR-10 and build a shared forgetting ranking from five Weak baseline runs. We then compare least-forgotten and random removal at five ratios using seed 1. In a separate five-seed experiment, we retain the full training set and compare six augmentation policies. The policies vary the selection of images receiving extra RandAugment and the assignment of its magnitude.

Forgetting-guided removal retained more accuracy than random removal at every tested ratio. Across the five augmentation seeds, using the ranking to target extra augmentation did not consistently improve final test accuracy.

## Method and experimental setup

- **Data and model** · CIFAR-10, with 50,000 training and 10,000 test images, and ResNet-18.
- **Training** · 200 epochs, batch size 128, SGD with Nesterov momentum 0.9, initial learning rate 0.1, and weight decay 0.0005. The learning rate is multiplied by 0.2 after epochs 61, 121, and 161 (one-based).
- **Base augmentation** · Random crop, horizontal flip, and Cutout. Selected images receive two RandAugment operations after crop and flip and before tensor conversion.
- **Evaluation** · Test accuracy at epoch 200. Multi-seed results use mean ± sample standard deviation. Differences in accuracy are reported in percentage points (pp).
- **Hardware** · RTX 4060 Laptop GPU and RTX 3060 desktop GPU. Low Strong, High Strong, and High Graded used the same GPU model within each seed. Some other same-seed comparisons span GPU models.

### Forgetting ranking

A forgetting event occurs when an image goes from correctly classified to incorrectly classified between consecutive presentations. An image never classified correctly in a baseline run receives a score of 200 for that run. The shared ranking sums per-run scores over five Weak runs and sorts the original training IDs in ascending order. The saved ordering resolves ties at the selection boundary.

In these runs, 1,045 images (2.09%) had an aggregate score of zero. The lowest-ranked 20% spans scores 0–8 and the highest-ranked 20% spans 101–224. Both subsets contain exactly 10,000 images.

### Augmentation policies

| Policy | CLI value | Images receiving extra RandAugment | Magnitude |
|---|---|---|---|
| Weak | weak | None | Base augmentation only |
| Low Strong | strong | Lowest-ranked 10,000 | Fixed at 9 |
| Random-Strong | random-strong | 10,000 sampled without replacement using the run seed | Fixed at 9 |
| Low Graded | graded | Lowest-ranked 10,000 | 4–9, decreasing with forgetting score |
| High Strong | high-forgetting-strong | Highest-ranked 10,000 | Fixed at 9 |
| High Graded | high-forgetting-graded | Highest-ranked 10,000 | 4–9, increasing with forgetting score |

For a selected image, let f be its aggregate forgetting score. With the project ranking, the magnitude rules are:

~~~text
Low Graded  = round(9 * (1 - min(f, 14) / 14))
High Graded = round(4 + 5 * (f - 101) / (224 - 101))
~~~

The realized mean magnitude of High Graded is 5.2765. All six policies train on the complete 50,000-image set.

## Results

### Sample removal

Final test accuracy at epoch 200, seed 1. Full-data Weak reaches **96.20%** at this seed.

| Removed | Least-forgotten removal | Random removal | Difference |
|---:|---:|---:|---:|
| 10% | 96.02% | 95.80% | +0.22 pp |
| 20% | 96.15% | 95.42% | +0.73 pp |
| 30% | 95.77% | 94.96% | +0.81 pp |
| 40% | 95.76% | 94.55% | +1.21 pp |
| 50% | 95.11% | 93.51% | +1.60 pp |

### Targeted augmentation

Final test accuracy (%) at epoch 200.

| Seed | Weak | Low Strong | Random-Strong | Low Graded | High Strong | High Graded |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 96.20 | 96.12 | 95.87 | 95.97 | 96.08 | 96.09 |
| 2 | 95.92 | 96.37 | 96.13 | 95.94 | 95.98 | 96.01 |
| 3 | 96.03 | 95.83 | 96.11 | 96.16 | 95.87 | 96.11 |
| 4 | 95.99 | 96.15 | 96.14 | 95.99 | 96.02 | 96.00 |
| 5 | 96.11 | 95.96 | 96.14 | 96.04 | 96.08 | 95.77 |
| **Mean ± sample SD** | **96.050 ± 0.108** | **96.086 ± 0.205** | **96.078 ± 0.117** | **96.020 ± 0.086** | **96.006 ± 0.087** | **95.996 ± 0.135** |

Low Strong averaged **+0.008 pp** relative to Random-Strong, while High Strong averaged **−0.080 pp** relative to Low Strong. High Graded beat High Strong in three seeds and averaged **−0.010 pp**. The fixed-versus-graded comparison changes both the distribution and mean of magnitudes. These findings apply to CIFAR-10, the shared ranking, and 20% augmentation coverage. The removal comparison is based on one seed.

## References and license

- Mariya Toneva et al. (ICLR 2019), [An Empirical Study of Example Forgetting during Deep Neural Network Learning](https://arxiv.org/abs/1812.05159). [Upstream repository](https://github.com/mtoneva/example_forgetting).
- Ekin D. Cubuk et al. (CVPR Workshops 2020), [RandAugment](https://arxiv.org/abs/1909.13719).
- Terrance DeVries and Graham W. Taylor (2017), [Cutout](https://github.com/uoguelph-mlrg/Cutout).
- Kaiming He et al. (CVPR 2016), [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385).
- Alex Krizhevsky (2009), [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html).

See [LICENSE.md](LICENSE.md) for the MIT license.
