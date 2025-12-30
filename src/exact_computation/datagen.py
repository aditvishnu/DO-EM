from pathlib import Path

import numpy as np


def bin_string(length, index):
    return list(format(index, "b").zfill(length))


def bin_vector(length, i):
    col_vector = np.array([1 - 2 * int(x) for x in bin_string(length, i)]).reshape(
        length, 1
    )
    return col_vector


def hamming_dist(s, v):
    return sum(abs((s - v))) / 2


def accept_probability(v, modes_array, p):
    M = len(modes_array)  # modes
    accept_prob = 0
    N = len(v)
    for mode_index in modes_array:
        mode_vector = bin_vector(N, mode_index)
        d = hamming_dist(mode_vector, v).item()
        accept_prob += p ** (N - d) * (1 - p) ** d / M
    return accept_prob


def amin_datagen(M, N, pr=0.9, num_datapoints=10, seed=0, SaveCsv=False):
    rng = np.random.default_rng(seed=seed)
    modes_array = rng.choice(2**N, M, replace=False)
    print("mode numbers are:", modes_array)

    ap_array = np.zeros(2**N)
    for i in range(2**N):
        v = bin_vector(N, i)
        ap_array[i] = accept_probability(v, modes_array, pr)
    data_indices = rng.choice(2**N, num_datapoints, p=ap_array)
    data = []
    for i in data_indices:
        data.append(bin_vector(N, i).T[0].tolist())
    data = np.array(data)
    if SaveCsv:
        # MBD = Mixture of Bernoulli Distribution
        csv_filename = "data/MBD/seed" + str(seed) + ".csv"
        np.savetxt(csv_filename, data, delimiter=",", fmt="%d")
    return data_indices, modes_array


def main():
    Path("data/MBD").mkdir(exist_ok=True, parents=True)
    for i in range(100):
        amin_datagen(8, 8, 0.9, 1000, i, True)
