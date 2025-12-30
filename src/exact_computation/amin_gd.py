import numpy as np
import pandas as pd
import torch

from . import em_utils

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def random_params(m, n, mean=1, std=0.1):
    b = torch.empty(m + n).normal_(mean=mean, std=std).to(device)
    A = torch.empty((m + n, m + n)).normal_(mean=mean, std=std).to(device)
    g = torch.empty(m + n).normal_(mean=mean, std=std).to(device)
    w = torch.triu(A)
    w = (w + w.t()) / 2
    w[m:, m:] = 0
    for i in range(m):
        w[i][i] = 0
    return (b, w, g)


def density_matrix(m, n, b, w, g, sigmaiz, sigmaix):
    H = (
        torch.zeros(int(pow(2, m + n)), int(pow(2, m + n)))
        .type(torch.complex64)
        .to(device)
    )
    for i in range(m + n):
        H = H + b[i] * sigmaiz[i]
        H = H + g[i] * sigmaix[i]
        if i < m:
            for j in range(i + 1, m + n):
                H = H + (w[i][j] * sigmaiz[i] @ sigmaiz[j])
    rho_vh = torch.matrix_exp(H)
    if torch.isnan(rho_vh).any():
        print("NaN encountered in density matrix computation")
    Z = torch.trace(rho_vh)
    rho_vh = (1 / Z) * rho_vh
    rho_v = em_utils.partial_trace(rho_vh, m, n, "L")
    return (rho_vh, rho_v, H, Z)


def trotter_fast(H, H_r, grid_size=100):
    grid_step = 1 / grid_size
    tau0 = grid_step / 2
    trot_int = 0 * H
    for i in range(int(grid_size / 2)):
        tau = tau0 + i * grid_step
        A = torch.matrix_exp(tau * H)
        B = torch.matrix_exp((1 - tau) * H)
        trot_int += A @ H_r @ B + B @ H_r @ A
    return grid_step * trot_int


def qbm_oracle(m, n, rho_vh, rho_v, H, Z, eta_v, dataprobs, sigmaiz, sigmaix):
    nab_b = torch.zeros(m + n).to(device)
    nab_g = torch.zeros(m + n).to(device)
    nab_w = torch.zeros((m + n, m + n)).to(device)
    diag_rho_v = Z * torch.diag(rho_v)
    for i in range(m + n):
        indices = (
            (torch.tensor(range(2 ** (m + n))) / (2 ** (n))).type(torch.int).to(device)
        )
        scaling = dataprobs / diag_rho_v
        trotter_int = trotter_fast(H, sigmaiz[i])
        vis_proj = (
            torch.zeros(2**m)
            .type(torch.complex64)
            .to(device)
            .index_add(0, indices, torch.diag(trotter_int))
        )
        nab_b[i] = -(
            torch.sum(scaling * vis_proj) - torch.trace(rho_vh @ sigmaiz[i])
        ).real
        trotter_int = trotter_fast(H, sigmaix[i])
        vis_proj = (
            torch.zeros(2**m)
            .type(torch.complex64)
            .to(device)
            .index_add(0, indices, torch.diag(trotter_int))
        )
        nab_g[i] = -(
            torch.sum(scaling * vis_proj) - torch.trace(rho_vh @ sigmaix[i])
        ).real
        if i < m:
            for j in range(i + 1, m + n):
                trotter_int = trotter_fast(H, sigmaiz[i] @ sigmaiz[j])
                vis_proj = (
                    torch.zeros(2**m)
                    .type(torch.complex64)
                    .to(device)
                    .index_add(0, indices, torch.diag(trotter_int))
                )
                nab_w[i][j] = -(
                    torch.sum(scaling * vis_proj)
                    - torch.trace(rho_vh @ sigmaiz[i] @ sigmaiz[j])
                ).real
                nab_w[j][i] = nab_w[i][j]
    return (nab_b, nab_g, nab_w)


def main(m, n, lr, seed, numofepochs, in_file, out_file):
    em_utils.make_deterministic(seed)
    dataprobs, eta_v = em_utils.data_load("data/MBD/" + in_file + ".csv", m)
    sigmaiz, sigmaix = em_utils.sigma_matrices(m + n)
    b, w, g = random_params(m, n)
    numofepochs += 1
    KL_v = np.zeros(numofepochs)
    VN_v = np.zeros(numofepochs)
    epoch = 0
    rho_vh, rho_v, H, Z = density_matrix(m, n, b, w, g, sigmaiz, sigmaix)
    VN_v[epoch] = em_utils.VNRE(eta_v, rho_v).numpy()
    KL_v[epoch] = em_utils.KLD(eta_v, rho_v).numpy()
    while epoch < numofepochs - 1:
        epoch = epoch + 1
        eta_vh = em_utils.petz(eta_v, rho_vh, rho_v, n)
        nab_b, nab_g, nab_w = qbm_oracle(
            m, n, rho_vh, rho_v, H, Z, eta_v, dataprobs, sigmaiz, sigmaix
        )
        b = b - lr * nab_b
        g = g - lr * nab_g
        w = w - lr * nab_w
        del rho_vh, rho_v, eta_vh
        rho_vh, rho_v, H, Z = density_matrix(m, n, b, w, g, sigmaiz, sigmaix)
        VN_v[epoch] = em_utils.VNRE(eta_v, rho_v).numpy()
        KL_v[epoch] = em_utils.KLD(eta_v, rho_v).numpy()
    data = np.array(
        [
            ["Amin"] * numofepochs,
            ["SR-QBM"] * numofepochs,
            [in_file] * numofepochs,
            [m] * numofepochs,
            [n] * numofepochs,
            [lr] * numofepochs,
            [seed] * numofepochs,
            range(numofepochs),
            KL_v,
            VN_v,
        ]
    )
    df = pd.DataFrame(data.T)
    df.to_csv(out_file, mode="a", index=False, header=False)
    print("Done.")
