import random

import numpy as np
import torch
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_deterministic(seed: int) -> None:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def data_load(file, m):
    data = np.loadtxt(file, delimiter=",")
    N = len(data)
    dataprobs = torch.zeros(2**m).to(device)
    for i in range(N):
        k = 0
        for j in range(m):
            k = k + int(pow(2, m - j - 1) * (0.5 - 0.5 * data[i][j]))
        dataprobs[k] = dataprobs[k] + 1
    dataprobs = dataprobs / N
    return (dataprobs, (torch.diag(dataprobs).type(torch.complex64)).to(device))


def sigma_matrices(k):
    sigmaz = torch.tensor([[1, 0], [0, -1]]).type(torch.complex64).to(device)
    sigmax = torch.tensor([[0, 1], [1, 0]]).type(torch.complex64).to(device)
    sigmaiz = []
    sigmaix = []
    for i in range(k):
        a = torch.eye(pow(2, i)).to(device)
        b = torch.eye(pow(2, k - i - 1)).to(device)
        sigmaiz.append(torch.kron(torch.kron(a, sigmaz), b))
        sigmaix.append(torch.kron(torch.kron(a, sigmax), b))
        del a, b
    return (sigmaiz, sigmaix)


def partial_trace(tensor, m, n, string):
    assert string == "L" or string == "V"
    if string == "L":
        axis0 = 1
        axis1 = 3
    else:
        axis0 = 0
        axis1 = 2
    tensor_reshaped = tensor.view(2**m, 2**n, 2**m, 2**n)
    einsum_axes = list(range(1, tensor_reshaped.ndim + 1))
    einsum_axes[axis0] = einsum_axes[axis1] = 0
    output_axes = [ax for ax in einsum_axes if ax > 0]
    return torch.einsum(tensor_reshaped, einsum_axes, output_axes)


def logmh(A):
    """Compute the log of a Symmetric or Hermitian positive definite matrix or batch of matrices"""
    L, Q = torch.linalg.eigh(A)
    lowest = L[torch.searchsorted(L, 0.0, right=True)]
    L = L.where(L > 0, lowest)  # zero out small components
    return (Q * L.log().unsqueeze(-2)) @ Q.mH


def sqrtmh(A):
    """Compute the square root of a Symmetric or Hermitian positive definite matrix or batch of matrices"""
    L, Q = torch.linalg.eigh(A)
    L = L.where(L >= 0, 0)  # zero out small components
    return (Q * L.sqrt().unsqueeze(-2)) @ Q.mH


def VNRE(A, B):
    evs = torch.linalg.eigvalsh(A)
    entropy = torch.sum(torch.special.entr(evs))
    return (-entropy - torch.trace(A @ logmh(B))).cpu().real


def KLD(A, B):
    diag_A = torch.diag(A).real
    diag_B = torch.diag(B).real
    return F.kl_div(torch.log(diag_B), diag_A, reduction="sum").cpu()


def petz(eta_v, rho_vh, rho_v, n):
    rho_v_inv = torch.linalg.inv(rho_v)
    sqrt_rho_v_inv = sqrtmh(rho_v_inv)
    sqrt_rho_vh = sqrtmh(rho_vh)
    return (
        sqrt_rho_vh
        @ torch.kron(
            sqrt_rho_v_inv @ eta_v @ sqrt_rho_v_inv, torch.eye(pow(2, n)).to(device)
        )
        @ sqrt_rho_vh
    )
