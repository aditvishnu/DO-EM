# Reproducability Guide for DO-EM

## Installing Dependencies

This project uses **[uv](https://github.com/astral-sh/uv)** - a fast, modern Python package manager and virtual environment tool.

### 1. Install `uv`

If you don’t already have `uv`, find install instructions in the [official docs](https://docs.astral.sh/uv/getting-started/installation/).

### 2. Install project dependencies

To install dependencies, run:

```bash
uv sync
```

> **Note** 
> If you are using a non-Nvidia GPU install pytorch related libraries separately using:

```bash
uv pip install torch torchvision pytorch-fid --torch-backend=auto
```

## Gradient Descent vs EM

To generate the Mixture of Bernoulli dataset, run

```bash
uv run exact_computation-datagen
```

To run the baseline [Amin et al., implemented from scratch] and DO-EM, run

```bash
uv run exact_computation
```

## Deep Boltzmann Machines

### Baseline DBM Training

The reference implementation is saved as a git submodule under src/GRBM.
To run the baseline experiments,

```bash
cd src/unbiased_dbm
# Fig 1 (b) DBM (6272 units per hidden layer)
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=8 --gamma=0 --seed=0 --nh=6272 --lr=1e-3 --momentum=0 --epoch=1000 --batch_size=600

# Fig 1 (b) DBM (6273 units per hidden layer)
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=8 --gamma=0 --seed=0 --nh=6273 --lr=1e-3 --momentum=0 --epoch=1000 --batch_size=600

# Fig 1 (c) 1-bit MNIST 
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=1 --gamma=0 --seed=0 --nh=490 --lr=1e-3 --momentum=0 --epoch=100 --batch_size=600
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=1 --gamma=0 --seed=1 --nh=490 --lr=1e-3 --momentum=0 --epoch=100 --batch_size=600
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=1 --gamma=0 --seed=2 --nh=490 --lr=1e-3 --momentum=0 --epoch=100 --batch_size=600
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=1 --gamma=0 --seed=0 --nh=588 --lr=1e-3 --momentum=0 --epoch=100 --batch_size=600
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=1 --gamma=0 --seed=1 --nh=588 --lr=1e-3 --momentum=0 --epoch=100 --batch_size=600
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=1 --gamma=0 --seed=2 --nh=588 --lr=1e-3 --momentum=0 --epoch=100 --batch_size=600
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=1 --gamma=0 --seed=0 --nh=686 --lr=1e-3 --momentum=0 --epoch=100 --batch_size=600
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=1 --gamma=0 --seed=1 --nh=686 --lr=1e-3 --momentum=0 --epoch=100 --batch_size=600
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=1 --gamma=0 --seed=2 --nh=686 --lr=1e-3 --momentum=0 --epoch=100 --batch_size=600
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=1 --gamma=0 --seed=0 --nh=784 --lr=1e-3 --momentum=0 --epoch=100 --batch_size=600
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=1 --gamma=0 --seed=1 --nh=784 --lr=1e-3 --momentum=0 --epoch=100 --batch_size=600
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=1 --gamma=0 --seed=2 --nh=784 --lr=1e-3 --momentum=0 --epoch=100 --batch_size=600
```

#### FID Computation


To compute the FID of generated samples from different epochs of an experiment, run:

```bash
uv run python compute_fid.py --exp-path runs/<run directory>  --save-path results.csv
```

> Note
> Ensure that the current working directory is set to src/unbiased_dbm


### QiDBM Training

To train a qidbm, run

```bash
# Fig 1 (b) QiDBM (6272 units per hidden layer)
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=8 --gamma=0 --seed=0 --nh=6272 --lr=1e-3 --momentum=0 --epoch=1000 --batch_size=600

# Fig 1 (c) 1-bit MNIST 
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=1 --gamma=0 --seed=0 --nh=490 --lr=1e-3 --momentum=0 --epoch=100 --batch_size=600
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=1 --gamma=0 --seed=1 --nh=490 --lr=1e-3 --momentum=0 --epoch=100 --batch_size=600
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=1 --gamma=0 --seed=2 --nh=490 --lr=1e-3 --momentum=0 --epoch=100 --batch_size=600
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=1 --gamma=0 --seed=0 --nh=588 --lr=1e-3 --momentum=0 --epoch=100 --batch_size=600
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=1 --gamma=0 --seed=1 --nh=588 --lr=1e-3 --momentum=0 --epoch=100 --batch_size=600
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=1 --gamma=0 --seed=2 --nh=588 --lr=1e-3 --momentum=0 --epoch=100 --batch_size=600
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=1 --gamma=0 --seed=0 --nh=686 --lr=1e-3 --momentum=0 --epoch=100 --batch_size=600
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=1 --gamma=0 --seed=1 --nh=686 --lr=1e-3 --momentum=0 --epoch=100 --batch_size=600
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=1 --gamma=0 --seed=2 --nh=686 --lr=1e-3 --momentum=0 --epoch=100 --batch_size=600
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=1 --gamma=0 --seed=0 --nh=784 --lr=1e-3 --momentum=0 --epoch=100 --batch_size=600
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=1 --gamma=0 --seed=1 --nh=784 --lr=1e-3 --momentum=0 --epoch=100 --batch_size=600
CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset MNIST --bits=1 --gamma=0 --seed=2 --nh=784 --lr=1e-3 --momentum=0 --epoch=100 --batch_size=600
```

Sample images are available on tensorboard. To run tensorboard,

```bash
uv run tensorboard --logdir exp/<experiment-folder>
```

#### FID Computation

Compute FID across an experiment using,

```bash
uv run qidbm-fid --exp-path runs/<run directory>  --save-path results.csv
```

To recreate the graphs presented in the paper, train the models specified in the paper and run this program to compute FID during training.
Plot the values using a plotting software of choice.


## Guassian RBMs (Replicating Figures 3 and 4)


### Baseline GRBM Training

The reference implementation is saved as a git submodule under src/GRBM.
To run the baseline experiments,

```bash
cd src/GRBM
uv run python main.py -d fashionmnist
uv run python main.py -d celeba
```

#### FID computation

To compute the FID of generated samples from different epochs of an experiment, run:

```bash
uv run python compute_fid.py --config config/fashionmnist.json  --model-dir exp/<exp_dir> --real-img-path data/fmnist_test 
uv run python compute_fid.py --config config/celeba.json  --model-dir exp/<exp_dir> --real-img-path data/celeba_test 
```

> Note
> Ensure that the current working directory is set to src/GRBM



### QGRBM Training

To train QGRBMs to generate images from FashionMNIST and CelebA-32, run

```bash
uv run qgrbm -d fashionmnist 
uv run qgrbm -d celeba
```

The default parameters used in our experiments are available in src/QGRBM/config/fashionmnist.json and src/QGRBM/config/celeba.json

Images generated during training can be found in the exp/ folder in the project root.

> Note:
> This code will download Fashion MNIST and CelebA from torchvision.

#### FID computation

To compute the FID of generated samples from different epochs of an experiment, run:

```bash
uv run qgrbm-fid --config src/QGRBM/config/fashionmnist.json  --model-dir exp/<exp_dir> --real-img-path data/fmnist_test 
uv run qgrbm-fid --config src/QGRBM/config/celeba.json  --model-dir exp/<exp_dir> --real-img-path data/celeba_test 
```


> Note
> This will download test samples to compare with FID into data/\<dataset\>_test

