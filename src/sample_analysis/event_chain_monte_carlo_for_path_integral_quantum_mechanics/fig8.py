import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import sys
import matplotlib
matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.use('Agg')


def main(active_particle_index_data_symm, active_particle_index_data_asymm, positions_data_symm,
         positions_data_asymm, metrop_data, cutoff):

    """
    Plots fig.8 from "Event-Chain Monte Carlo for Path-Integral Quantum Mechanics".
    Parameters
    ----------
    active_particle_index_data_symm : str
        Filepath for the active particle index data for ECMC with the symmetric lifting scheme.
    active_particle_index_data_asymm : str
        Filepath for the active particle index data for ECMC with the asymmetric lifting scheme.
    positions_data_symm : str
        Filepath for the positions data for ECMC with the symmetric lifting scheme.
    positions_data_asymm : str
        Filepath for the positions data for ECMC with the asymmetric lifting scheme.
    metrop_data : str
        Filepath for the positions data for Metropolis MC.
    cutoff : int
        The sample index at which to cut off the plots.
        
    Returns
    -------
    None
    """
    cutoff = int(cutoff)
    start = 0
    
    active_particle_index_symm = np.load(active_particle_index_data_symm)
    active_particle_index_asymm = np.load(active_particle_index_data_asymm)

    positions_symm = np.load(positions_data_symm)
    positions_asymm = np.load(positions_data_asymm)

    metrop_p = np.load(metrop_data)

    N_t = len(positions_symm[0,:])

    mean_squared_positions_symm = np.mean(np.square(positions_symm), axis=1)
    mean_squared_positions_asymm = np.mean(np.square(positions_asymm), axis =1)
    r_0 = np.sqrt(0.01)


    fig, ax = plt.subplots(2,2, sharey = "row", sharex=True, figsize = (12,6))
    ax[0,0].plot(np.arange(len(mean_squared_positions_symm))[start:cutoff],
                 mean_squared_positions_symm[start:cutoff]/(r_0**2), color="#4a2377",
                 label ="ECMC - \nSymmetric lifting", linewidth=2.0)
    ax[0,1].plot(np.arange(len(mean_squared_positions_asymm))[start:cutoff],
                 mean_squared_positions_asymm[start:cutoff]/(r_0**2), color="#f55f74",
                 label ="ECMC - \nAsymmetric lifting", linewidth=2.0)
    ax[1,0].scatter(np.arange(len(active_particle_index_symm))[:cutoff],
                    active_particle_index_symm[:cutoff], color="#4a2377", label ="Symmetric lifting", s=1.0)
    ax[1,1].scatter(np.arange(len(active_particle_index_asymm))[:cutoff],
                    active_particle_index_symm[:cutoff], color="#f55f74", label ="Asymmetric lifting", s=1.0)

    inset_ax_00 = inset_axes(ax[0,0], width = "40%", height="50%", loc = "lower right", borderpad = 1.7)
    inset_ax_00.plot(np.arange(len(metrop_p))[start:cutoff], metrop_p[start:cutoff]/(r_0**2), color = "#0d7d87",
                     label = "Metropolis", linewidth=2.0)
    lims_00 = ax[0,0].get_ylim()
    print(lims_00)
    inset_ax_00.set_ylim(lims_00[0], lims_00[1])

    for index in range(1,50):
        a = active_particle_index_symm[index]
        a_1 = active_particle_index_symm[index-1]
        if a_1 == 7 and a == 0:
            active_particle_index_symm[index] = 8
        elif a_1 == 0 and a == 7:
            active_particle_index_symm[index] = -1

        elif a_1 > 7 and a != 7:
            active_particle_index_symm[index] += 8
        elif a_1 < 0 and a != 0:
            active_particle_index_symm[index] -= 8

    for index in range(1,50):
            a = active_particle_index_asymm[index]
            a_1 = active_particle_index_asymm[index-1]
            print(a_1, a)
            if a_1 == 7 and a == 0:
                active_particle_index_asymm[index] = 8
            elif a_1 == 0 and a == 7:
                active_particle_index_asymm[index] = -1

            elif a_1 > 7 and a != 7:
                active_particle_index_asymm[index] += 8
            elif a_1 < 0 and a != 0:
                active_particle_index_asymm[index] -= 8

    for index in range(1,50):
        a = active_particle_index_symm[index]
        a_1 = active_particle_index_symm[index-1]
        if a_1 == 15 and a == 0:
            active_particle_index_symm[index] = 16
        elif a_1 == -7 and a == 7:
            active_particle_index_symm[index] = -9

        elif a_1 > 15 and a != 15:
            active_particle_index_symm[index] += 8
        elif a_1 < -7 and a != -7:
            active_particle_index_symm[index] -= 8

    for index in range(1,50):
            a = active_particle_index_asymm[index]
            a_1 = active_particle_index_asymm[index-1]
            print(a_1, a)
            if a_1 == 15 and a == 0:
                active_particle_index_asymm[index] = 16
            elif a_1 == -7 and a == 0:
                active_particle_index_asymm[index] = -9
            elif a_1 == -14 and a == -7:
                active_particle_index_asymm[index] = -17

            elif a_1 > 15 and a != 15:
                active_particle_index_asymm[index] += 8
            elif a_1 < -7 and a != -7:
                active_particle_index_asymm[index] -= 8
            elif a_1 < -14 and a != -14:
                active_particle_index_asymm[index] -= 8

    cutoff = 25
    inset_ax_10 = inset_axes(ax[1,0], width="40%", height="50%", loc="lower right", borderpad=2.5)
    inset_ax_10.plot(np.arange(len(active_particle_index_symm))[:cutoff], active_particle_index_symm[:cutoff],
                     color="#4a2377")
    inset_ax_10.scatter(np.arange(len(active_particle_index_symm))[:cutoff], active_particle_index_symm[:cutoff],
                        color="#4a2377", label =r"$x=100$", s=5.0)
    #inset_ax_10.set_xlim(0,50)

    inset_ax_11 = inset_axes(ax[1,1], width="40%", height="50%", loc="lower right", borderpad=2.5)
    inset_ax_11.plot(np.arange(len(active_particle_index_asymm))[:cutoff], active_particle_index_asymm[:cutoff],
                     color="#f55f74")
    inset_ax_11.scatter(np.arange(len(active_particle_index_asymm))[:cutoff], active_particle_index_asymm[:cutoff],
                        color="#f55f74", label =r"$x=\pm100$", s=5.0)
    #inset_ax_11.set_xlim(0,50)


    ax[1,0].set_ylabel(r"$a$", fontsize =40)
    ax[0,0].set_ylabel(r"$|\mathbf{x}/r_0|^2$", fontsize =30)

    ax[1,0].set_xlabel("Event index", fontsize =20)
    ax[1,1].set_xlabel("Event index", fontsize =20)

    ax[0,0].tick_params(axis="x", direction="in", left=False,labelleft=False, labelsize=16)
    ax[0,1].tick_params(axis="x",direction="in", left=True,labelleft=False, labelsize=16)
    ax[1,0].tick_params(axis="x",direction="in", left=False,labelleft=False, labelsize=16)
    ax[1,1].tick_params(axis="x",direction="in", left=False,labelleft=False, labelsize=16)

    ax[0,0].tick_params(axis="y", direction="in", left=True,labelleft=True, labelsize=18)
    ax[0,1].tick_params(axis="y",direction="in", left=True,labelleft=False, labelsize=18)
    ax[1,0].tick_params(axis="y",direction="in", left=True,labelleft=True, labelsize=18)
    ax[1,1].tick_params(axis="y",direction="in", left=True,labelleft=False, labelsize=18)

    inset_ax_00.tick_params(direction="in", labelsize=15)
    inset_ax_10.tick_params(direction="in", labelsize=16)
    inset_ax_11.tick_params(direction="in", labelsize=16)

    legend_properties = {'size': 14}
    handles, labels = ax[0,0].get_legend_handles_labels()
    inset_handles, inset_labels = inset_ax_00.get_legend_handles_labels()
    legend = ax[0,0].legend(handles+inset_handles, labels+inset_labels, loc='lower left', prop=legend_properties)
    legend.get_frame().set_edgecolor('k')
    legend.get_frame().set_lw(1.5)

    legend = ax[0,1].legend(loc='upper right', prop=legend_properties)
    legend.get_frame().set_edgecolor('k')
    legend.get_frame().set_lw(1.5)

    plt.setp(ax[0,0].spines.values(), lw=2.0, color='black')
    plt.setp(ax[0,1].spines.values(), lw=2.0, color='black')
    plt.setp(ax[1,0].spines.values(), lw=2.0, color='black')
    plt.setp(ax[1,1].spines.values(), lw=2.0, color='black')
    plt.setp(inset_ax_00.spines.values(), lw=1.5, color='black')
    plt.setp(inset_ax_00.spines.values(), lw=1.5, color='black')
    plt.setp(inset_ax_11.spines.values(), lw=1.5, color='black')
 

    plt.tight_layout()
    plt.savefig("active_particle_thermalisation_both.pdf")
    plt.clf()








if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6])