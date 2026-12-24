"""
Area classification in 2D with ReLU, PReLU and learnable spline activations.

A fully connected network with layer sizes (2, n_1, ..., n_L, 1) learns
whether a point of [-1, 1]^2 lies inside an S shape. This is the toy
problem of P. Bohra, J. Campos et al., "Learning Activation Functions in
Deep (Spline) Neural Networks", IEEE Open Journal of Signal Processing,
2020, Sec. V-A-1, with its training protocol. The script trains and tests
the networks (2, 4, 1), (2, 40, 1) and (2, 6, 6, 1) with each activation,
prints a table of their test accuracy, training time, number of parameters
and memory, and plots the learned probability maps in
classification_maps.png. With few neurons, the spline networks follow the S
shape much more closely.

    python examples/classification_2d.py [--epochs 500] [--device cuda]

(From a clone without installing the package: PYTHONPATH=. python ...)
Training the nine networks takes about 40 minutes on a V100 GPU. Networks
this small train about 2.5 times faster on one CPU thread (--device cpu).
--epochs 50 gives a quick, rougher result.
"""

import argparse
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from deepsplines.nn import LinearSpline
from deepsplines.regularizers import tv2

SIZES = [(2, 4, 1), (2, 40, 1), (2, 6, 6, 1)]
ACTIVATIONS = ['relu', 'prelu', 'spline']
LABELS = {'relu': 'ReLU', 'prelu': 'PReLU', 'spline': 'DeepSplines'}

# Computer Modern Sans (cmss10, shipped with matplotlib): the typeface of
# LaTeX's lmss, without needing LaTeX. It has no minus glyph, hence the
# hyphen in tick labels.
STYLE = {'font.family': 'sans-serif', 'font.sans-serif': ['cmss10'],
         'mathtext.fontset': 'cm', 'axes.unicode_minus': False}


# --------------------------------------------------------------------------
# data

def s_shape(x):
    """ Labels (N,): 1 inside the S shape |x1 - 0.4 sin(-5 x2)| < 0.3,
    |x2| < 0.8, else 0. x: (N, 2). """
    centre = 0.4 * torch.sin(-5 * x[:, 1])
    inside = ((x[:, 0] - centre).abs() < 0.3) & (x[:, 1].abs() < 0.8)
    return inside.float()


def training_set(n=1500, seed=0):
    """ n points uniform in [-1, 1]^2 and their labels. """
    gen = torch.Generator().manual_seed(seed)
    x = 2 * torch.rand(n, 2, generator=gen) - 1
    return x, s_shape(x)


def test_set(step=0.01):
    """ The centres of a grid of cells of width ``step`` on [-1, 1]^2 (40 000
    points), row by row from the top, and their labels. """
    c = torch.arange(-1 + step / 2, 1, step)
    yy, xx = torch.meshgrid(c.flip(0), c, indexing='ij')
    x = torch.stack([xx.reshape(-1), yy.reshape(-1)], 1)
    return x, s_shape(x)


# --------------------------------------------------------------------------
# network, training, test

def make_network(sizes, activation):
    """
    Fully connected network with layer sizes (2, n_1, ..., n_L, 1); it
    returns the logit of P(inside). activation: 'relu', 'prelu' or 'spline'.
    Each spline activation has 21 knots on [-1, 1] and starts as |x| (first
    half of the neurons of a layer) or a soft threshold (second half). As in
    the paper, the hidden layers of spline networks have no bias (the
    splines can shift their output), and the weights are Xavier-initialised.
    """
    layers = []
    for n_in, n_out in zip(sizes[:-2], sizes[1:-1]):
        layers.append(nn.Linear(n_in, n_out, bias=activation != 'spline'))
        if activation == 'relu':
            layers.append(nn.ReLU())
        elif activation == 'prelu':
            layers.append(nn.PReLU(n_out))
        elif activation == 'spline':
            layers.append(LinearSpline(n_out, num_knots=21, x_min=-1.,
                                       x_max=1., init='even_odd'))
        else:
            raise ValueError(f'unknown activation {activation!r}')
    layers.append(nn.Linear(sizes[-2], sizes[-1]))
    net = nn.Sequential(*layers)
    for m in net.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    return net


def train(net, x, y, epochs=500, batch_size=10, lr=1e-3, lmbda=1e-5,
          weight_decay=1e-5, seed=0):
    """
    Minimise the binary cross-entropy + lmbda * TV2(splines) with Adam, the
    learning rate divided by 10 after 88% and 96% of the epochs. Weight
    decay applies to every parameter except the spline coefficients, which
    TV2 regularises instead.
    """
    splines = [m for m in net.modules() if isinstance(m, LinearSpline)]
    spline_params = [p for m in splines for p in m.parameters()]
    ids = {id(p) for p in spline_params}
    groups = [{'params': [p for p in net.parameters() if id(p) not in ids],
               'weight_decay': weight_decay}]
    if splines:
        groups.append({'params': spline_params, 'weight_decay': 0.})
    opt = torch.optim.Adam(groups, lr=lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(
        opt, [int(0.88 * epochs), int(0.96 * epochs)], gamma=0.1)
    order = torch.Generator().manual_seed(seed)
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=order).to(x.device)
        for idx in perm.split(batch_size):
            loss = F.binary_cross_entropy_with_logits(
                net(x[idx]).squeeze(1), y[idx])
            if splines:
                loss = loss + lmbda * tv2(splines)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()


@torch.no_grad()
def test(net, x, y):
    """ Accuracy (%) and predicted P(inside) (N,) on (x, y). """
    net.eval()
    p = torch.sigmoid(net(x).squeeze(1))
    return 100. * ((p > 0.5).float() == y).float().mean().item(), p


def size(net):
    """ Number of parameters (spline coefficients included), and memory in
    bytes of the parameters and buffers (the spline knots). """
    params = sum(p.numel() for p in net.parameters())
    memory = sum(t.numel() * t.element_size()
                 for t in [*net.parameters(), *net.buffers()])
    return params, memory


def print_table(results):
    """ One line per network. results: {(activation, sizes): dict}. """
    print(f'\n{"activation":<13}{"network":<14}{"test accuracy":>14}'
          f'{"train time":>12}{"parameters":>12}{"memory":>10}')
    for (activation, sizes), r in results.items():
        print(f'{LABELS[activation]:<13}{str(sizes):<14}'
              f'{r["accuracy"]:>12.2f} %{r["time"]:>10.0f} s'
              f'{r["parameters"]:>12}{r["memory"]:>8} B')


# --------------------------------------------------------------------------
# figure

def s_shape_outline():
    """ (x, y) polylines of the boundary of the S shape. """
    t = np.linspace(-0.8, 0.8, 400)
    c = 0.4 * np.sin(-5 * t)
    return [(c - 0.3, t), (c + 0.3, t), ([c[0] - 0.3, c[0] + 0.3], [-.8, -.8]),
            ([c[-1] - 0.3, c[-1] + 0.3], [.8, .8])]


@plt.rc_context(STYLE)
def plot_maps(results, path):
    """ One row per activation, one column per network size. results:
    {(activation, sizes): dict with 'accuracy' and 'map' (H, W)}. """
    fig, axs = plt.subplots(len(ACTIVATIONS), len(SIZES), sharex=True,
                            sharey=True, squeeze=False, layout='constrained',
                            figsize=(3.1 * len(SIZES) + 1.4,
                                     3.1 * len(ACTIVATIONS)))
    for i, activation in enumerate(ACTIVATIONS):
        for j, sizes in enumerate(SIZES):
            r = results[activation, sizes]
            ax = axs[i, j]
            im = ax.imshow(r['map'], vmin=0, vmax=1, cmap='GnBu',
                           extent=(-1, 1, -1, 1), interpolation='nearest')
            for xs, ys in s_shape_outline():
                ax.plot(xs, ys, color='chocolate', linewidth=1.2)
            ax.set_xticks([-1, 0, 1])
            ax.set_yticks([-1, 0, 1])
            ax.set_title(f'test accuracy {r["accuracy"]:.2f}%', fontsize=11)
            if i == 0:
                ax.annotate(str(sizes), (0.5, 1.15), xycoords='axes fraction',
                            ha='center', fontsize=13)
            if j == 0:
                ax.set_ylabel(LABELS[activation], fontsize=13)
    fig.colorbar(im, ax=axs)
    fig.suptitle('CLASSIFICATION', fontsize=13)
    fig.savefig(path, dpi=100)
    plt.close(fig)


# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--device',
                        default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='cuda (default, if available) or cpu')
    parser.add_argument('--threads', type=int, default=1,
                        help='CPU threads (default 1: fastest for networks '
                        'this small)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', default='classification_maps.png')
    args = parser.parse_args()
    matplotlib.use('Agg')
    torch.set_num_threads(args.threads)

    x_train, y_train = training_set()
    x_test, y_test = test_set()
    side = int(len(x_test) ** 0.5)
    x_train, y_train, x_test, y_test = (
        t.to(args.device) for t in (x_train, y_train, x_test, y_test))

    results = {}
    for activation in ACTIVATIONS:
        for sizes in SIZES:
            torch.manual_seed(args.seed)
            net = make_network(sizes, activation).to(args.device)
            start = time.perf_counter()
            train(net, x_train, y_train, epochs=args.epochs, seed=args.seed)
            if x_train.is_cuda:
                torch.cuda.synchronize()  # wait for the queued kernels
            train_time = time.perf_counter() - start
            accuracy, prob = test(net, x_test, y_test)
            params, memory = size(net)
            results[activation, sizes] = dict(
                accuracy=accuracy, time=train_time, parameters=params,
                memory=memory, map=prob.view(side, side).cpu().numpy())
            print(f'trained {LABELS[activation]} {sizes} in '
                  f'{train_time:.0f} s', flush=True)
    print_table(results)
    plot_maps(results, args.out)
    print(f'\nfigure: {args.out}')


if __name__ == '__main__':
    main()
