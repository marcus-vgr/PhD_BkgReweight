import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import mplhep as hep
plt.style.use(hep.style.ATLAS)

lumi = {
    "16": 26.4,
    "17": 43.65,
    "18": 57.7,
    "22": 26.07,
    "23": 25.77,
    "all": 179.6,
}


def plot_loss(history, title="", plotname=None):

    fig, ax = plt.subplots(figsize=(5,4))
    
    ax.plot(history['loss'][0:], label='Train', color='blue')
    ax.plot(history['val_loss'][0:], label='Validation', color='orange') 
    
    ax.set_title(title, fontsize=12, loc='right')   
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    #ax.set_yscale("log")
    ax.legend(loc="upper right")
    
    fig.tight_layout()
    if plotname is not None:
        plt.savefig(plotname)
        plt.close()
        
        
        


def weighted_chisquare(f_obs: np.array, f_exp: np.array, f_obs_err: np.array, f_exp_err: np.array, stat_lim: float = 1e-6,):
    """
    Calculate weighted chi^2 between hists using method from arXiv:physics/0605123, ignoring low stat bins
    ### https://gitlab.cern.ch/zhangruiPhysics/hh4b-roosted/-/blob/master/cores/score_distribution_plot.py?ref_type=heads#L126

    Parameters
    ----------
    f_obs : np.array
        Histogram of observed events

    f_exp : np.array
        Histogram of expected events

    f_obs_err : np.array
        Uncertainty in observed histogram

    f_exp_err : np.array
        Uncertainty in expected histogram

    stat_lim : int
        Minimum entries for a bin to be included in the calculation

    return : dict
        Dictionary containing results and info from the chi2 calculation (X2, p_val, ndf, residuals)
    """

    statMask = (f_obs >= stat_lim) | (f_exp >= stat_lim)
    w1, w2 = f_obs[statMask], f_exp[statMask]
    s1, s2 = f_obs_err[statMask], f_exp_err[statMask]  # noqa

    # Calculate weighted chi-square using method in arXiv:physics/0605123
    ndf = len(w1) - 1
    W1, W2 = np.sum(w1), np.sum(w2)  # noqa

    R = np.nan_to_num(
        (W1 * w2 - W2 * w1) ** 2 / (W1 ** 2 * s2 ** 2 + W2 ** 2 * s1 ** 2),
        posinf=0,
        neginf=0,
    )

    chi2 = np.sum(R)
    p_value = stats.chi2.sf(chi2, ndf)
    return {"chi2": chi2, "p_val": p_value, "ndf": ndf}


def PlotKinematicsReweighting(df_target, df_origin, var, bins, target_name, origin_name, xlabel, ntag, reg,yr, 
                            plotname=None, ratiolabel="Ratio", rlabel="", ytop=None, xlow=None, xup=None,
                            ):

    fig, ax = plt.subplots(nrows=2, ncols=1, figsize=(6,6), sharex=True, 
                                  gridspec_kw={'height_ratios': [3, 1]})
    fig.subplots_adjust(hspace=0.01)

     
    htarget, htarget_err = GetHists(df_target[var].values, bins, df_target['final_weight'], normalise=True)
    horigin, horigin_err = GetHists(df_origin[var].values, bins, df_origin['final_weight'], normalise=True)
    horigin_rw, horigin_rw_err = GetHists(df_origin[var].values, bins, df_origin['reweight_Smedian'], normalise=True)
    
    chi2_noRW = weighted_chisquare(htarget, horigin, htarget_err, horigin_err)
    chi2_RW = weighted_chisquare(htarget, horigin_rw, htarget_err, horigin_rw_err)
    title = r"$\chi^2/\mathrm{ndf} : $"+f"{chi2_noRW['chi2']/chi2_noRW['ndf']:.3f}"+r"$\to$"+f"{chi2_RW['chi2']/chi2_RW['ndf']:.3f}"
    

    #ax[0]
    hep.histplot(htarget, bins=bins, yerr=htarget_err, label=target_name, color="black", ax=ax[0], histtype='errorbar', linewidth=2.5)
    hep.histplot(horigin, bins=bins, yerr=horigin_err, label=origin_name, color="#4ad9d9", ax=ax[0], histtype='errorbar', linewidth=2)
    hep.histplot(horigin_rw, bins=bins, yerr=horigin_rw_err, label=f"{origin_name} (RW)", color='#f2385a', ax=ax[0], histtype='errorbar', linewidth=2)


    #ax[1]
    rorigin, rorigin_err = GetRatios(horigin, horigin_err, htarget, htarget_err)
    rorigin_rw, rorigin_rw_err = GetRatios(horigin_rw, horigin_rw_err, htarget, htarget_err)
    r_same, r_same_err = GetRatios(htarget, htarget_err, htarget, np.zeros(len(htarget)))
    hep.histplot(rorigin, bins=bins, yerr=rorigin_err, color="#4ad9d9", ax=ax[1], histtype='errorbar', linewidth=2)
    hep.histplot(rorigin_rw, bins=bins, yerr=rorigin_rw_err, color="#f2385a", ax=ax[1], histtype='errorbar', linewidth=2)
    DrawUncertaintyFillBetween(r_same-r_same_err, r_same+r_same_err, bins, ax[1], label="", color="black")
    ax[1].axhline(y=1.0, color='black', linestyle='--', linewidth=1.2)



    ax[0].text(0.07,0.75, rlabel, fontsize=13, transform=ax[0].transAxes)

    ax[0].set_title(title, loc='right', fontsize=13)
    ax[0].legend(fontsize=13, loc='upper right')
    ax[0].set_ylim(0, np.max(htarget)*1.45)
    ax[0].set_ylabel("Events (normalised)", fontsize=16)
    # ATLAS plot styling
    hep.atlas.label(
        ax=ax[0],
        data=True,
        label="Internal",
        year=yr,
        lumi=lumi[f"{yr}"],
        fontsize=12,
    )
    hep.atlas.text(
        ax=ax[0], loc=2, text=f"\n20{yr} Data {ntag}b {reg} Region", fontsize=12
    )
    ax[1].set_xlim(bins[0],bins[-1])
    ax[1].set_ylim(0.5,1.5)
    ax[1].set_ylabel(ratiolabel, fontsize=16)
    ax[1].set_xlabel(xlabel, fontsize=16)



    fig.tight_layout()
    if plotname is not None:
        plt.savefig(f'plots/{plotname}')
        plt.close()



###### HELPER FUNCTIONS ########## ================================

def GetBinCenter(arr):
    return np.array([arr[i+1]/2 + arr[i]/2 for i in range(len(arr)-1)])

def DrawUncertaintyFillBetween(y_down, y_up, bins, ax, color='#9abaf7', label="Uncertainty", alpha=0.2):
    for i in range(len(y_down)):
        l = label if i==0 else ""
        ax.fill_betweenx(y=[y_down[i], y_up[i]], x1=bins[i], x2=bins[i+1],
                            color='none', alpha=alpha, hatch='///', edgecolor=color, linewidth=0.0, label=l)

def GetHists(arr, bins, weights, normalise=True):
    weights = np.array(weights)
    if normalise:
        weights = weights / sum(weights)  # Normalise weights
    center = np.histogram(arr, bins=bins, weights=weights)[0]
    error = np.sqrt( np.histogram(arr, bins=bins, weights=weights**2)[0] )
    return center, error

def GetRatios(arr1, arr1_err, arr2, arr2_err):  # arr1 / arr2
    arr1, arr2 = np.array(arr1), np.array(arr2)
    arr1 = np.where(arr1 < 1e-8, 1e-8, arr1)
    arr2 = np.where(arr2 < 1e-8, 1e-8, arr2)  # To avoid null-values

    centers = arr1 / arr2
    errors = []
    for i in range(len(arr1)):
        error = centers[i] * np.sqrt( (arr1_err[i]/arr1[i])**2 + (arr2_err[i]/arr2[i])**2  )
        errors.append(error)

    return centers, errors
