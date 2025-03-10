#!/usr/bin/env python3

import sys

sys.path.insert(0, '../')
import cores.ReweithingNN as RW
import cores.PlotFunctions as PL
import os
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mplhep as hep
plt.style.use(hep.style.ATLAS)
from argparse import ArgumentParser

parser = ArgumentParser()
parser.add_argument("-ntag", "--ntag", dest="ntag", type=int,
                  help="Number of b-tagged jets")
parser.add_argument("-y","--year", dest="yr", default="")
args = parser.parse_args()


mcs = {}
mcs[16] = 'mc20a'
mcs[17] = 'mc20d'
mcs[18] = 'mc20e'
mcs[22] = 'mc23a'
mcs[23] = 'mc23d'

ntag=args.ntag
lowmass=True
loose = ntag<3.5
yr=args.yr
if yr!='all':
    yr=int(yr)
print("ntag: ",ntag)
print("loose: ",loose)
print("year: ",yr)
sel=[('ntag','==',ntag),('HC_j1_pt','>',0),('HC_j2_pt','>',0),('HC_j3_pt','>',0),('HC_j4_pt','>',0),\
    ('HC_j1_m','>',0),('HC_j2_m','>',0),('HC_j3_m','>',0),('HC_j4_m','>',0)]


cols = ['eventNumber','ntag','njets','pass_resolved','pass_resolved_CR','pass_resolved_SR','mc_sf','luminosity_resolved',
        'm_hh','pt_hh','m_h1','m_h2','pt_h1','pt_h2','eta_h1','eta_h2','phi_h1','phi_h2',\
       'HC_j1_eta','HC_j2_eta','HC_j3_eta','HC_j4_eta',\
       'HC_j1_pt','HC_j2_pt','HC_j3_pt','HC_j4_pt',\
       'HC_j1_phi','HC_j2_phi','HC_j3_phi','HC_j4_phi',\
       'HC_j1_m','HC_j2_m','HC_j3_m','HC_j4_m']

def combined_dfs(mc20,loose,reg):
    pass_reg = [(f'pass_resolved_{reg}','==',True)]
    print(pass_reg)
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
                                filters=sel+pass_reg,columns=cols, engine="pyarrow")
            start=False
        else:
            df2 = pd.read_parquet(f'{fdir}combined_skim_JZ_JZ{JZ}_4jets15_2bjets_{mc20}__Nominal.parquet',
                                 filters=sel+pass_reg,columns=cols, engine="pyarrow")
            df = pd.concat([df, df2])
    df2 = pd.read_parquet(f'{fdir}combined_skim_JZ_JZ9incl_4jets15_2bjets_{mc20}__Nominal.parquet',filters=sel+pass_reg,columns=cols, engine="pyarrow")
    df = pd.concat([df, df2])
    df['mc_sf']*=df['luminosity_resolved']
    return df

def find_dfs(yr,loose,reg):
    pass_reg = [(f'pass_resolved_{reg}','==',True)]
    if not os.path.isfile(f"datasets/qcd{yr}_{reg}_{ntag}b.pkl"):
        print("Starting qcd mc for ",yr)
        df = combined_dfs(mcs[yr],loose,reg)
        print("Saving for year: ",yr)
        df['year'] = yr
        df.to_pickle(f"datasets/qcd{yr}_{reg}_{ntag}b.pkl", compression="gzip")
    else:
        df = pd.read_pickle(f"datasets/qcd{yr}_{reg}_{ntag}b.pkl", compression="gzip")
    if not os.path.isfile(f"datasets/data{yr}_{reg}_{ntag}b.pkl"):
        if loose:
            fdir = '/data/chlewis/HH4b/NNT/loose/NNT/'
        else:
            fdir = '/data/chlewis/HH4b/NNT/'
        print("starting data for ",yr)
        if (yr!=22) and (yr!=23):
            df2 = pd.read_parquet(f'{fdir}combined_skim_data{yr}__Nominal.parquet',filters=sel+pass_reg,columns=cols, engine="pyarrow")
        else:
            df2 = pd.read_parquet(f'{fdir}combined_skim_data{yr}_vbfdel__Nominal.parquet',filters=sel+pass_reg,columns=cols, engine="pyarrow")
        print("Saving for year: ",yr)
        df2['year'] = yr
        df2.to_pickle(f"datasets/data{yr}_{reg}_{ntag}b.pkl", compression="gzip")
    else:
        df2 = pd.read_pickle(f"datasets/data{yr}_{reg}_{ntag}b.pkl", compression="gzip")
    return df, df2

def all_dfs(loose,reg):
    for yr in [16,17,18,22,23]:
        print("loading year ",yr, f" for {reg} region ")
        if yr==16:
            qcd1,data1=find_dfs(yr,loose,reg)
        else:
            qcd2,data2=find_dfs(yr,loose,reg)
            qcd1 = pd.concat([qcd1, qcd2])
            data1 = pd.concat([data1,data2])
    return qcd1,data1


if yr!='all':
    qcd,data = find_dfs(yr,loose,'CR')
else:
    qcd,data = all_dfs(loose,'CR')
if yr!='all':
    qcd2,data2 = find_dfs(yr,loose,'SR')
else:
    qcd2,data2 = all_dfs(loose,'SR')
def AddExtraVarsDF(df):

    vars_to_log = ['m_hh','m_h1','m_h2','pt_hh','pt_h1','pt_h2','HC_j1_pt','HC_j2_pt','HC_j3_pt','HC_j4_pt','HC_j1_m','HC_j2_m','HC_j3_m','HC_j4_m']
    for var in vars_to_log:
        df[f"log_{var}"] = np.log(df[var])

    df["dphi_hh"] = np.arccos(
        np.cos(df["phi_h1"] - df["phi_h2"])
    )

    eps = 1e-6
    df["log_dphi_hh"] = np.log(np.pi - df["dphi_hh"] + eps)



    df['final_weight'] = df['mc_sf']
    return df


if lowmass:
    qcd = qcd[qcd['m_hh']<431]
    data = data[data['m_hh']<431]
    qcd2 = qcd2[qcd2['m_hh']<431]
    data2 = data2[data2['m_hh']<431]
    lmstring = '_lowmass'
else:
    lmstring=''
if ntag==4:
    qcd2=qcd
    data2=data

qcd = AddExtraVarsDF(qcd)
data = AddExtraVarsDF(data)
qcd2 = AddExtraVarsDF(qcd2)
data2 = AddExtraVarsDF(data2)


importlib.reload(RW)
importlib.reload(PL)

vars_to_log = ['m_hh','m_h1','m_h2','pt_hh','pt_h1','pt_h2','dphi_hh','HC_j1_pt','HC_j2_pt','HC_j3_pt','HC_j4_pt','HC_j1_m','HC_j2_m','HC_j3_m','HC_j4_m']

training_vars = ['log_'+var for var in vars_to_log]

training_vars += ['eta_h1','eta_h2',\
                              'HC_j1_phi','HC_j2_phi','HC_j3_phi','HC_j4_phi',\
                              'HC_j1_eta','HC_j2_eta','HC_j3_eta','HC_j4_eta']

print("Starting reweighting")
reweighter = RW.BkgReweighting(df_train_target=data[(data['pass_resolved_CR'])],#dataframes['modCR_2Pass'],
                               df_train_origin=qcd[qcd['pass_resolved_CR']],#dataframes['modCR_1Pass'],
                               df_validation_target=data2[data2['pass_resolved_SR']],#dataframes['modVR_2Pass'],
                               df_validation_origin=qcd2[qcd2['pass_resolved_SR']],#dataframes['modVR_1Pass'],
                               outputname=f"qcd-rw-{ntag}b-3-1-25",
                               nseeds=1,
                               training_vars=training_vars,
                               )

reweighter.train_or_load_reweight(nnode=10,nhid=2)
reweighter.apply_reweighting_dataframe("df_train_origin")
#reweighter.apply_reweighting_dataframe("df_validation_origin")

print("Finished reweighting")

bins_list = {
'm_hh' : np.linspace(250,1000,41),
'm_h1' : np.linspace(50,200,41),
'm_h2' : np.linspace(50,200,41),
'pt_hh' : np.linspace(0,300,41),
'pt_h1' : np.linspace(0,300,41),
'pt_h2' : np.linspace(0,300,41),
'dphi_hh' : np.linspace(0,np.pi,31),
'eta_h1' : np.linspace(-4,4,41),
'eta_h2' : np.linspace(-4,4,41),
'HC_j1_pt' : np.linspace(0,300,41),
'HC_j2_pt' : np.linspace(0,200,41),
'HC_j3_pt' : np.linspace(0,200,41),
'HC_j4_pt' : np.linspace(0,200,41),
'HC_j1_eta' : np.linspace(-3,3,41),
'HC_j2_eta' : np.linspace(-3,3,41),
'HC_j3_eta' : np.linspace(-3,3,41),
'HC_j4_eta' : np.linspace(-3,3,41),
}

labels_list = {
'm_hh' : r"$m_{HH}$ [GeV]",
'm_h1' : r"$m_{H1}$ [GeV]",
'm_h2' : r"$m_{H2}$ [GeV]",
'pt_hh' : r"$p_{T}$ [GeV], HH",
'pt_h1' : r"$p_{T}$ [GeV], H1",
'pt_h2' : r"$p_{T}$ [GeV], H2",
'dphi_hh' : r"$\Delta phi_{HH}$",
'eta_h1' : r"$\eta$, H 1",
'eta_h2' : r"$\eta$, H 2",
'HC_j1_pt' : r"$p_{T}$ [GeV], Jet 1",
'HC_j2_pt' : r"$p_{T}$ [GeV], Jet 2",
'HC_j3_pt' : r"$p_{T}$ [GeV], Jet 3",
'HC_j4_pt' : r"$p_{T}$ [GeV], Jet 4",
'HC_j1_eta' : r"$\eta$, Jet 1",
'HC_j2_eta' : r"$\eta$, Jet 2",
'HC_j3_eta' : r"$\eta$, Jet 3",
'HC_j4_eta' : r"$\eta$, Jet 4",
}

vars_to_plot = ['m_hh','m_h1','m_h2','pt_hh','pt_h1','pt_h2','dphi_hh','HC_j1_pt','HC_j2_pt','HC_j3_pt','HC_j4_pt','HC_j1_eta','HC_j2_eta','HC_j3_eta','HC_j4_eta']
for var in vars_to_plot:
    print("plotting ",var)
    PL.PlotKinematicsReweighting(df_target=reweighter.df_train_target, df_origin=reweighter.df_train_origin,
                                 var=var, bins=bins_list[var],
                                 xlabel=labels_list[var],
                                 target_name="CR Data", origin_name="CR QCD",ntag=ntag,reg='Control',yr=yr,plotname=f'{var}_CR_{ntag}b_{yr}{lmstring}.pdf')
'''    PL.PlotKinematicsReweighting(df_target=reweighter.df_validation_target, df_origin=reweighter.df_validation_origin,
                                 var=var, bins=bins_list[var],
                                 xlabel=labels_list[var],
                                 target_name="SR Data", origin_name="SR QCD",ntag=ntag,reg='Signal',yr=yr,plotname=f'{var}_SR_{ntag}b_{yr}{lmstring}.pdf')

'''
