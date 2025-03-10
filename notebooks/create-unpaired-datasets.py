#!/usr/bin/env python3

import sys

sys.path.insert(0, '../')
import os
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
from argparse import ArgumentParser
import vector
import uproot

parser = ArgumentParser()
parser.add_argument("-ntag", "--ntag", dest="ntag", type=int,
                  help="Number of b-tagged jets")
args = parser.parse_args()


mcs = {}
mcs[16] = 'mc20a'
mcs[17] = 'mc20d'
mcs[18] = 'mc20e'
mcs[22] = 'mc23a'
mcs[23] = 'mc23d'

ntag=args.ntag
print("ntag: ",ntag)
loose = ntag<3.5
print("loose: ",loose)
sel=[('ntag','==',ntag),('pass_resolved','==',True)]


cols = ['eventNumber','ntag','njets','pass_resolved_CR','pass_resolved_SR','mc_sf','luminosity_resolved',
       'HC_j1_eta','HC_j2_eta','HC_j3_eta','HC_j4_eta',\
       'HC_j1_pt','HC_j2_pt','HC_j3_pt','HC_j4_pt',\
       'HC_j1_phi','HC_j2_phi','HC_j3_phi','HC_j4_phi',\
       'HC_j1_m','HC_j2_m','HC_j3_m','HC_j4_m']

def unpair_variables(df):
    pairings = [(1,2,3,4),(1,3,2,4),(1,4,2,3)]
    for p in range(3):
        i,j,k,l = pairings[p]

        jet1 = vector.zip(
            {
                "pt": df[f'HC_j{i}_pt'],
                "eta": df[f'HC_j{i}_eta'],
                "phi": df[f'HC_j{i}_phi'],
                "mass": df[f'HC_j{i}_m'],
            },
        )

        jet2 = vector.zip(
            {
                "pt": df[f'HC_j{j}_pt'],
                "eta": df[f'HC_j{j}_eta'],
                "phi": df[f'HC_j{j}_phi'],
                "mass": df[f'HC_j{j}_m'],
            },
        )

        jet3 = vector.zip(
            {
                "pt": df[f'HC_j{k}_pt'],
                "eta": df[f'HC_j{k}_eta'],
                "phi": df[f'HC_j{k}_phi'],
                "mass": df[f'HC_j{k}_m'],
            },
        )

        jet4 = vector.zip(
            {
                "pt": df[f'HC_j{l}_pt'],
                "eta": df[f'HC_j{l}_eta'],
                "phi": df[f'HC_j{l}_phi'],
                "mass": df[f'HC_j{l}_m'],
            },
        )

        p_h1 = jet1+jet2
        df[f"pt_p{p}_h1"] = p_h1.pt
        df[f"eta_p{p}_h1"] = p_h1.eta
        df[f"phi_p{p}_h1"] = p_h1.phi
        df[f"m_p{p}_h1"] = p_h1.mass

        p_h2 = jet3+jet4
        df[f"pt_p{p}_h2"] = p_h2.pt
        df[f"eta_p{p}_h2"] = p_h2.eta
        df[f"phi_p{p}_h2"] = p_h2.phi
        df[f"m_p{p}_h2"] = p_h2.mass

        if p==0:
            hh = jet1+jet2+jet3+jet4
            df[f"pt_hh"] = hh.pt
            df[f"eta_hh"] = hh.eta
            df[f"phi_hh"] = hh.phi
            df[f"m_hh"] = hh.mass
    return df

def combined_dfs(mc20,loose):
    if loose:
        fdir='/eos/atlas/atlascerngroupdisk/phys-higp/higgs-pairs/Run3/bbbb/bbbbarista_ntuples/20250114_v03_2b/dataframes/'
    else:
        fdir='/eos/atlas/atlascerngroupdisk/phys-higp/higgs-pairs/Run3/bbbb/bbbbarista_ntuples/20250109_v03/dataframes/'
    start=True
    df=None
    for JZ in range(1,9):
        print(f"{mc20}, JZ {JZ}")
        if start:
            df = pd.read_parquet(f'{fdir}combined_skim_JZ_JZ{JZ}_4jets15_2bjets_{mc20}__Nominal.parquet',
                                filters=sel,columns=cols, engine="pyarrow")
            df = unpair_variables(df)
            start=False
        else:
            df2 = pd.read_parquet(f'{fdir}combined_skim_JZ_JZ{JZ}_4jets15_2bjets_{mc20}__Nominal.parquet',
                                 filters=sel,columns=cols, engine="pyarrow")
            df2 = unpair_variables(df2)
            df = pd.concat([df, df2])
    df2 = pd.read_parquet(f'{fdir}combined_skim_JZ_JZ9incl_4jets15_2bjets_{mc20}__Nominal.parquet',filters=sel,columns=cols, engine="pyarrow")
    df2 = unpair_variables(df2)
    df = pd.concat([df, df2])
    df['mc_sf']*=df['luminosity_resolved']
    return df

def find_dfs(yr,loose):
    print("Starting qcd mc for ",yr)
    df = combined_dfs(mcs[yr],loose)
    print("Saving for year: ",yr)
    df['year'] = yr
    df.to_pickle(f"datasets/unpaired/qcd{yr}_{ntag}b.pkl", compression="gzip")
    if loose:
        fdir = '/data/chlewis/HH4b/NNT/loose/NNT/'
    else:
        fdir = '/data/chlewis/HH4b/NNT/'
    print("starting data for ",yr)
    if (yr!=22) and (yr!=23):
        df2 = pd.read_parquet(f'{fdir}combined_skim_data{yr}__Nominal.parquet',filters=sel,columns=cols, engine="pyarrow")
    else:
        df2 = pd.read_parquet(f'{fdir}combined_skim_data{yr}_vbfdel__Nominal.parquet',filters=sel,columns=cols, engine="pyarrow")
    print("Saving for year: ",yr)
    df2['year'] = yr
    df2.to_pickle(f"datasets/unpaired/data{yr}_{ntag}b.pkl", compression="gzip")
    return 

def all_dfs(loose):
    for yr in [16,17,18,22,23]:
        print("loading year ",yr)
        find_dfs(yr,loose)
    return

all_dfs(loose)

