<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/deepsplines-logo-dark.png">
    <img alt="DeepSplines" src="assets/deepsplines-logo-light.png" width="480">
  </picture>
</p>

<p align="center">
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776ab?logo=python&logoColor=white">
  <img alt="PyTorch 2.11" src="https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white">
  <img alt="Triton 3.6" src="https://img.shields.io/badge/Triton-3.6-555555">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green"></a>
</p>

Learnable activation functions for PyTorch. A `LinearSpline` layer gives every
neuron, or every channel, its own piecewise-linear activation, trained with the
rest of the network. It replaces `nn.ReLU` in one line, and runs fused GPU
kernels on CUDA.

## Usage

Swap the ReLU for a spline, and add the spline regulariser to the loss:

```diff
 import torch.nn as nn
+from deepsplines.nn import LinearSpline
+from deepsplines.regularizers import tv2

 net = nn.Sequential(
     nn.Linear(2, 40),
-    nn.ReLU(),
+    LinearSpline(40, num_knots=21, x_min=-1., x_max=1.),
     nn.Linear(40, 1),
 )

-loss = loss_fn(net(x), y)
+loss = loss_fn(net(x), y) + 1e-5 * tv2(net)
```

`LinearSpline(40, ...)` learns 40 activations, one per neuron. Each has 21
knots on [−1, 1] and continues linearly outside this range. They start as leaky
ReLUs.

> [!TIP]
> - After a convolution, with inputs of shape `(N, C, H, W)`, `LinearSpline(C, ...)`
>   learns one activation per channel.
> - Leave the spline coefficients out of weight decay: `tv2` regularises them.
> - `slope_min=0., slope_max=1.` constrains the activations to be non-decreasing
>   and 1-Lipschitz.

<details>
<summary>How it works</summary>

Each activation is a linear spline on the uniform knots $t_k = x_\mathrm{min} + kh$,

$$\sigma(x) = \sum_k c_k \, \beta^1\left(\frac{x - t_k}{h}\right),$$

where $\beta^1$ is the hat function and the coefficients $c_k$ are learned. The
regulariser

$$\mathrm{TV}^{(2)}(\sigma) = \sum_k \frac{|c_{k+1} - 2c_k + c_{k-1}|}{h}$$

is the sum of the absolute slope changes at the knots. It favours activations
with few knots [1, 3].

</details>

## Example: 2D classification

[`examples/classification_2d.py`](examples/classification_2d.py) trains small
fully connected networks to tell whether a point of [−1, 1]² lies inside an S
shape (the toy problem of [1]), with ReLU, PReLU and DeepSplines activations:

```bash
python examples/classification_2d.py
```

It prints a table and saves the learned probability maps:

![Probability maps learned by the ReLU, PReLU and DeepSplines networks](assets/classification_maps.png)

Each panel shows the predicted probability that a point lies inside the S
(outlined in orange), for one activation (rows) and one network (columns).
Test accuracy:

| activation | (2, 4, 1) | (2, 40, 1) | (2, 6, 6, 1) |
|---|:---:|:---:|:---:|
| ReLU | 85.29 % | 95.41 % | 98.08 % |
| PReLU | 81.80 % | 93.24 % | 98.30 % |
| **DeepSplines** | **98.51 %** | **98.88 %** | **98.75 %** |

Each network is trained for 500 epochs on 1500 points on one CPU thread, and
tested on a 200 × 200 grid.

## Installation

```bash
git clone https://github.com/kamathabijithj/DeepSplines
cd DeepSplines
pip install -e .
```

On Linux, the PyTorch wheels include Triton, which runs the GPU kernels. Tested
with Python 3.12, PyTorch 2.11 (CUDA 12.6) and Triton 3.6 on an NVIDIA V100.

## References

1. P. Bohra, J. Campos, H. Gupta, S. Aziznejad and M. Unser,
   [“Learning Activation Functions in Deep (Spline) Neural Networks”](https://ieeexplore.ieee.org/document/9264754),
   IEEE Open Journal of Signal Processing, vol. 1, pp. 295–309, 2020.
2. S. Aziznejad, H. Gupta, J. Campos and M. Unser,
   [“Deep Neural Networks With Trainable Activations and Controlled Lipschitz Constant”](https://ieeexplore.ieee.org/document/9163082),
   IEEE Transactions on Signal Processing, vol. 68, pp. 4688–4699, 2020.
3. M. Unser,
   [“A Representer Theorem for Deep Neural Networks”](http://bigwww.epfl.ch/publications/unser1901.html),
   Journal of Machine Learning Research, 2019.

## Authors

DeepSplines is developed at the [Biomedical Imaging Group](https://bigwww.epfl.ch/),
EPFL, Switzerland. The original work was supported in part by the Swiss National
Science Foundation (grant 200020_184646/1) and the European Research Council
(grant 692726-GlobalBioIm).

- **Joaquim Campos**, original author
- **Pakshal Bohra**, original author
- **Harshit Gupta**, contributor
- **Abijith Kamath**, fast modules and GPU kernels
