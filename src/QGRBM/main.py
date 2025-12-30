import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, utils
from tqdm import tqdm

from .grbm import GRBM
from .utils import setup_logging, visualize_sampling

EPS = 1e-7
SEED = 1234
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_default_dtype(torch.float32)


def save(model, results_folder, epoch):
    data = {"epoch": epoch, "model": model.state_dict()}
    torch.save(data, f"{results_folder}/model-{epoch}.pt")


def load(model, results_folder, epoch):
    data = torch.load(f"{results_folder}/model-{epoch}.pt")
    model.load_state_dict(data["model"])


def train(model, train_loader, optimizer, config):
    model.train()
    recon_loss = None
    for ii, (data, _) in enumerate(tqdm(train_loader)):
        if config["cuda"]:
            data = data.cuda()

        optimizer.zero_grad()
        model.CD_grad(data)
        if config["clip_norm"] > 0:
            nn.utils.clip_grad_norm_(model.parameters(), config["clip_norm"])
        optimizer.step()

        if ii == len(train_loader) - 1:
            recon_loss = model.reconstruction(data).item()

    return recon_loss


class Binarize:
    def __init__(self, threshold=0.5):
        self.threshold = threshold

    def __call__(self, tensor):
        # tensor is assumed to be in range [0, 1]
        return (tensor > self.threshold).float()


def create_dataset(config):
    if config["dataset"] == "CelebA":
        train_set = datasets.CelebA(
            "./data",
            split="train",
            download=True,
            transform=transforms.Compose(
                [
                    transforms.CenterCrop(config["crop_size"]),
                    transforms.Resize(config["height"]),
                    transforms.ToTensor(),
                    transforms.Normalize(config["img_mean"], config["img_std"]),
                ]
            ),
        )
    elif config["dataset"] == "FashionMNIST":
        train_set = datasets.FashionMNIST(
            "./data",
            train=True,
            download=True,
            transform=transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize(config["img_mean"], config["img_std"]),
                ]
            ),
        )
    else:
        raise ValueError(f"Invalid Dataset {config['dataset']}")
    config["img_mean"] = torch.tensor(config["img_mean"])
    config["img_std"] = torch.tensor(config["img_std"])

    return train_set


def train_model(args):
    """Let us train a GRBM and see how it performs"""
    pid = os.getpid()
    # Load config
    with open(f"src/QGRBM/config/{args.dataset}.json") as json_file:
        config = json.load(json_file)

    config["exp_folder"] = (
        f"exp/{config['dataset']}_{config['model']}_{pid}_inference={config['inference_method']}_H={config['hidden_size']}_B={config['batch_size']}_CD={config['CD_step']}"
    )

    if not os.path.isdir(config["exp_folder"]):
        os.makedirs(config["exp_folder"])

    log_file = os.path.join(config["exp_folder"], f"log_exp_{pid}.txt")
    logger = setup_logging("INFO", log_file)
    logger.info("Writing log file to {}".format(log_file))

    with open(os.path.join(config["exp_folder"], f"config_{pid}.json"), "w") as outfile:
        json.dump(config, outfile, indent=4)

    config["visible_size"] = config["height"] * config["width"] * config["channel"]
    train_set = create_dataset(config)
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=config["batch_size"], shuffle=True
    )

    model = GRBM(
        config["visible_size"],
        config["hidden_size"],
        CD_step=config["CD_step"],
        CD_burnin=config["CD_burnin"],
        init_var=config["init_var"],
        inference_method=config["inference_method"],
        Langevin_step=config["Langevin_step"],
        Langevin_eta=config["Langevin_eta"],
        is_anneal_Langevin=True,
        Langevin_adjust_step=config["Langevin_adjust_step"],
    )

    if config["cuda"]:
        model.cuda()

    param_wd, param_no_wd = [], []
    for xx, yy in model.named_parameters():
        if "W" in xx:
            param_wd += [yy]
        else:
            param_no_wd += [yy]

    optimizer = optim.SGD(
        [{"params": param_no_wd, "weight_decay": 0}, {"params": param_wd}],
        lr=config["lr"],
        momentum=0.0,
        weight_decay=config["wd"],
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config["epochs"])

    if config["resume"] > 0:
        load(model, config["exp_folder"], config["resume"])

    for epoch in range(config["resume"]):
        scheduler.step()

    is_show_training_data = False
    for epoch in range(config["resume"] + 1, config["epochs"] + 1):
        if epoch <= config["Langevin_adjust_warmup_epoch"]:
            model.set_Langevin_adjust_step(config["CD_step"])
        else:
            model.set_Langevin_adjust_step(config["Langevin_adjust_step"])

        recon_loss = train(model, train_loader, optimizer, config)

        # show samples periodically
        if epoch % config["log_interval"] == 0:

            logger.info(
                f"PID={pid} || {epoch} epoch || var={model.get_var().mean().item()} || Reconstruction Loss = {recon_loss}"
            )

            visualize_sampling(
                model, epoch, config, is_show_gif=config["is_vis_verbose"]
            )

            # visualize one mini-batch of training data
            if not is_show_training_data:
                data, _ = next(iter(train_loader))
                mean = config["img_mean"].view(1, -1, 1, 1).to(data.device)
                std = config["img_std"].view(1, -1, 1, 1).to(data.device)
                vis_data = (data * std + mean).clamp(min=0, max=1)
                utils.save_image(
                    utils.make_grid(
                        vis_data,
                        nrow=config["sampling_nrow"],
                        normalize=False,
                        padding=1,
                        pad_value=1.0,
                    ).cpu(),
                    f"{config['exp_folder']}/training_imgs.png",
                )
                is_show_training_data = True

        # save models periodically
        if epoch % config["save_interval"] == 0:
            save(model, config["exp_folder"], epoch)

        scheduler.step()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-d",
        "--dataset",
        type=str,
        default="mnist",
        help="Dataset name {fashionmnist, celeba}",
    )
    args = parser.parse_args()
    train_model(args)
    return 0
