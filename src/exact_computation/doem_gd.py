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
        if i >= m:
            H = H + g[i] * sigmaix[i]
        for j in range(i + 1, m + n):
            H = H + (w[i][j] * sigmaiz[i] @ sigmaiz[j])
    rho_vh = torch.matrix_exp(H)
    if torch.isnan(rho_vh).any():
        print("NaN encountered in density matrix computation")
    Z = torch.trace(rho_vh)
    rho_vh = (1 / Z) * rho_vh
    rho_v = em_utils.partial_trace(rho_vh, m, n, "L")
    return (rho_vh, rho_v)


def qbm_oracle(m, n, rho_vh, eta_vh, sigmaiz, sigmaix):
    nab_b = torch.zeros(m + n).to(device)
    nab_g = torch.zeros(m + n).to(device)
    nab_w = torch.zeros((m + n, m + n)).to(device)
    for i in range(m + n):
        nab_b[i] = -(
            torch.trace(eta_vh @ sigmaiz[i]) - torch.trace(rho_vh @ sigmaiz[i])
        ).real
        if i >= m:
            nab_g[i] = -(
                torch.trace(eta_vh @ sigmaix[i]) - torch.trace(rho_vh @ sigmaix[i])
            ).real
        for j in range(i + 1, m + n):
            nab_w[i][j] = -(
                torch.trace(eta_vh @ sigmaiz[i] @ sigmaiz[j])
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
    rho_vh, rho_v = density_matrix(m, n, b, w, g, sigmaiz, sigmaix)
    VN_v[epoch] = em_utils.VNRE(eta_v, rho_v).numpy()
    KL_v[epoch] = em_utils.KLD(eta_v, rho_v).numpy()
    while epoch < numofepochs - 1:
        epoch = epoch + 1
        eta_vh = em_utils.petz(eta_v, rho_vh, rho_v, n)
        nab_b, nab_g, nab_w = qbm_oracle(m, n, rho_vh, eta_vh, sigmaiz, sigmaix)
        b = b - lr * nab_b
        g = g - lr * nab_g
        w = w - lr * nab_w
        del rho_vh, rho_v, eta_vh
        rho_vh, rho_v = density_matrix(m, n, b, w, g, sigmaiz, sigmaix)
        VN_v[epoch] = em_utils.VNRE(eta_v, rho_v).numpy()
        KL_v[epoch] = em_utils.KLD(eta_v, rho_v).numpy()
    data = np.array(
        [
            ["DOEM"] * numofepochs,
            ["CQ-QBM"] * numofepochs,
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
