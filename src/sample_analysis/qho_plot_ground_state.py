import numpy as np
import os
import importlib
import matplotlib
import matplotlib.pyplot as plt
import os
import sample_getter
import sys


this_directory = os.path.dirname(os.path.abspath(__file__))
src_directory = os.path.abspath(this_directory + "/../")
sys.path.insert(0, src_directory)
helper_methods = importlib.import_module("helper_methods")
parsing = importlib.import_module("base.parsing")
strings = importlib.import_module("base.strings")
matplotlib.rcParams['mathtext.fontset'] = 'cm'


def main(x2_folder, repeats):


    repeats = int(repeats)

    N_data = np.load(os.path.join(x2_folder, "x2_ecmc_0.npy"))[:, 1]

    storage_arr = np.zeros((len(N_data), repeats))
    sorted_N = N_data[np.argsort(N_data)]
    print(sorted_N)

    for index in range(repeats):
        x2_N = np.load(os.path.join(
            x2_folder, f"x2_ecmc_{index}.npy"))
        x2_data = x2_N[:, 0]
        N_data = x2_N[:, 1]
        argsorted_data = np.argsort(N_data)
        N_argsorted = N_data[argsorted_data]
        x2_data = x2_data[argsorted_data]
        storage_arr[:, index] = x2_data

    x2_mean_arr = np.mean(storage_arr, axis=1)

    #x2_mean_arr = x2_mean_arr[sorted_N]
    err = np.std(storage_arr, axis=1)
    #err = err[sorted_N]
    #sorted_N = sorted_N[sorted_N]
    sorted_T = sorted_N * 0.05

    fig, ax = plt.subplots(1,1)

    ax.errorbar(sorted_T, x2_mean_arr, err, fmt='o', capsize=3, markersize=4,
                color ="#0d7d87")

    ax.set_xlabel(r"$T/t_0$", fontsize = 30, weight ="bold")
    ax.set_ylabel(r"$\overline{\langle x^2_j \rangle}$", fontsize = 30, weight ="bold")
    #ax.set_yscale("log")
    #ax.set_xscale("linear")
    
    ax.tick_params(direction="in", left="off",labelleft="off", axis='both', which='both', labelsize=17)

    plt.tight_layout()
    plt.savefig(f"ground_state.pdf")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

        

