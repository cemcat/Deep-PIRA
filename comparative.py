from lifelines import CoxPHFitter
import pandas as pd
import os
import numpy as np
from pycox.evaluation import EvalSurv
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn_pandas import DataFrameMapper
import torchtuples as tt
import torch
import random
from pycox.models import CoxTime, CoxCC
from pycox.models.cox_time import MLPVanillaCoxTime

from pycox.models import CoxPH


if __name__ == '__main__':
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    # variables
    vars = pd.read_csv('/home/research/Documents/survival_models/pira_vars.csv')

    # folds model to compare with
    for f in range(5):
        fold = 'fold_%i' % f
        globals()[fold] = pd.read_csv('/home/research/Documents/survival_models/foldv9_pira_%i.csv' % f)

    # CoxPH (DeepSurv)
    print('\n -------- CoxPH (DeepSurv) --------')
    # initialize variables mapping
    variables = ['sex', 'age', 'cis_topography', 'bands_results', 'spinal_cord',
                 # 'vent_vol', 'les_load', 'wm_vol', 'gm_vol', 'brain_vol'
                 ]
    get_target = lambda df: (df['time_to'].values, df['event'].values)
    leave = [(col, None) for col in variables]
    x_mapper = DataFrameMapper(leave)

    # MLP Vanilla
    in_features = len(variables)
    num_nodes = [32, 32]
    out_features = 1
    batch_norm = True
    dropout = 0.2
    output_bias = False
    batch_size = 64
    lr = 0.00001
    epochs = 25
    callbacks = [tt.callbacks.EarlyStopping()]

    net = tt.practical.MLPVanilla(in_features, num_nodes, out_features, batch_norm,
                                  dropout, output_bias=output_bias)

    for f in range(5):
        print('\n -------- Fold %i --------' % f)
        if f == (5 - 1):
            vv = 0
        else:
            vv = f + 1
        test_set = locals()['fold_%i' % f]
        val_set = locals()['fold_%i' % vv]

        rest = []
        trtr = [i for i in range(5) if i not in [f, vv]]
        for i in trtr:
            rest.append(locals()['fold_%i' % i])
        train_set = pd.concat(rest)

        # get data
        df_train = vars[vars.sap_vh.isin(train_set.sap_vh.values.tolist())]
        df_val = vars[vars.sap_vh.isin(val_set.sap_vh.values.tolist())]
        df_test = vars[vars.sap_vh.isin(test_set.sap_vh.values.tolist())]

        # map data
        x_train = x_mapper.fit_transform(df_train).astype('float32')
        x_val = x_mapper.fit_transform(df_val).astype('float32')
        x_test = x_mapper.fit_transform(df_test).astype('float32')

        y_train = get_target(df_train)
        y_val = get_target(df_val)
        t_test, e_test = get_target(df_test)
        val = x_val, y_val

        # model
        model = CoxPH(net, tt.optim.Adam)
        model.optimizer.set_lr(lr)

        # train
        model.fit(x_train, y_train, batch_size, epochs, val_data=val, val_batch_size=batch_size, verbose=False)
        # test
        model.compute_baseline_hazards()
        surv = model.predict_surv_df(x_test)
        mean_surv = surv.mean(axis=1)
        mean_surv.plot()
        plt.ylabel('S(t | x)')
        plt.xlabel('Time')

        # evaluate
        # censoring distribution by kaplan-meier on the test set
        ev = EvalSurv(surv, t_test, e_test, censor_surv='km')
        ci = ev.concordance_td()

        time_grid = np.linspace(t_test.min(), t_test.max(), 100)
        # ev.brier_score(time_grid).plot()
        ibs = ev.integrated_brier_score(time_grid)
        print('c-index: %4f' % ci)
        print('ibs: %4f' % ibs)

    print('\n -------- CoxTime --------')
    labtrans = CoxTime.label_transform()

    # MLP Vanilla
    in_features = len(variables)
    num_nodes = [32, 32]
    out_features = 1
    batch_norm = True
    dropout = 0.2
    output_bias = False
    batch_size = 64
    lr = 0.00001
    epochs = 25
    callbacks = [tt.callbacks.EarlyStopping()]

    net = MLPVanillaCoxTime(in_features, num_nodes, batch_norm, dropout)

    for f in range(5):
        print('\n -------- Fold %i --------' % f)
        if f == (5 - 1):
            vv = 0
        else:
            vv = f + 1
        test_set = locals()['fold_%i' % f]
        val_set = locals()['fold_%i' % vv]

        rest = []
        trtr = [i for i in range(5) if i not in [f, vv]]
        for i in trtr:
            rest.append(locals()['fold_%i' % i])
        train_set = pd.concat(rest)

        # get data
        df_train = vars[vars.sap_vh.isin(train_set.sap_vh.values.tolist())]
        df_val = vars[vars.sap_vh.isin(val_set.sap_vh.values.tolist())]
        df_test = vars[vars.sap_vh.isin(test_set.sap_vh.values.tolist())]

        # map data
        x_train = x_mapper.fit_transform(df_train).astype('float32')
        x_val = x_mapper.fit_transform(df_val).astype('float32')
        x_test = x_mapper.fit_transform(df_test).astype('float32')

        y_train = labtrans.fit_transform(*get_target(df_train))
        y_val = labtrans.transform(*get_target(df_val))
        ti_test, ev_test = get_target(df_test)
        val = tt.tuplefy(x_val, y_val)

        # model
        model = CoxTime(net, tt.optim.Adam, labtrans=labtrans)
        model.optimizer.set_lr(lr)

        # train
        _ = model.fit(x_train, y_train, batch_size, epochs, callbacks, verbose=False, val_data=val.repeat(10).cat())
        # test
        model.compute_baseline_hazards()
        survt = model.predict_surv_df(x_test)
        mean_surv = survt.mean(axis=1)
        mean_surv.plot()
        plt.ylabel('S(t | x)')
        plt.xlabel('Time')

        # evaluate
        # censoring distribution by kaplan-meier on the test set
        ev = EvalSurv(survt, ti_test, ev_test, censor_surv='km')
        ci = ev.concordance_td()

        time_grid = np.linspace(ti_test.min(), ti_test.max(), 100)
        # ev.brier_score(time_grid).plot()
        ibs = ev.integrated_brier_score(time_grid)
        print('c-index: %4f' % ci)
        print('ibs: %4f' % ibs)
