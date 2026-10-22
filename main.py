"""
Survival models

Llucia Coll - July 2022
"""
from torchsummary import summary
import torch.nn.functional
import numpy as np
import pandas as pd
from utils import FoldExperiment, parseargs, read_yaml, AttrDict, save_cfg_params
from network import EncoderForLight, RiskPrediction3D, TimeToPredictor, TimeTo2D, EfficientNetV23D
from dataset import dataloader_timeto, dataloader_2dax, dataloader_2d_v2
import random
import sys
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

if __name__ == '__main__':
    pars = parseargs()
    cfg = read_yaml(pars.cfg_file)
    opts = AttrDict(cfg)
    opts.ps = tuple(opts.ps)
    opts.center = tuple(opts.center)
    if opts.loss_type != 'focal':
        opts.gamma = None
    save_cfg_params(opts, 'hparams_%s.yaml' % opts.base_out)
    print('\n ----------------- %s -----------------' % opts.base_out)
    for f in range(opts.n_folds):
        fold = 'fold_%i' % f
        globals()[fold] = pd.read_csv('%s_%i.csv' % (opts.fold_base, f))

    for exp in range(opts.n_folds):
        print('\n ------------- Starting experiment %i ... -------------' % exp)
        opts.o = '%s_%i' % (opts.base_out, exp)

        # Reproducibility and determinism
        torch.manual_seed(0)
        random.seed(0)
        np.random.seed(0)
        #torch.use_deterministic_algorithms(True)  # Feature in development, we should comment it if things get funky
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        # Set fold to use
        if exp == (opts.n_folds - 1):
            vv = 0
        else:
            vv = exp + 1
        test_set = locals()['fold_%i' % exp]
        val_set = locals()['fold_%i' % vv]

        rest = []
        trtr = [i for i in range(opts.n_folds) if i not in [exp, vv]]
        for i in trtr:
            rest.append(locals()['fold_%i' % i])
        train_set = pd.concat(rest)
        all_ = pd.concat([train_set, test_set, val_set]).reset_index(drop=True)
        opts.labels = [(t, e) for t, e in zip(all_.time.values.tolist(), all_.event.values.tolist())] # time_to (v4)

        if opts.dims == 3:
            print('\n ------------ 3D model ------------')
            # Create model
            if opts.arch == 'resnet':
                encoder = EncoderForLight(opts.n_ch, opts.n_filters)
                risk_pred = RiskPrediction3D(opts.n_cls, opts.n_filters)
                # fc = LSFeatures(k_filters=opts.n_filters * 8)
            elif opts.arch == 'myeffi':
                encoder = EfficientNetV23D(opts.n_ch, opts.n_filters, opts.dims)
                risk_pred = RiskPrediction3D(opts.n_cls, 640)
            network = TimeToPredictor(opts, encoder, risk_pred).to(opts.device)
            #summary(network, (opts.n_ch,) + opts.ps)

            print('\n ----------------- Building dataloaders ... -------------------')
            train_gen = dataloader_timeto(opts, train_set, use_da=True)
            val_gen = dataloader_timeto(opts, val_set)

        elif opts.dims == 2.5:
            print('\n ------------ 2.5D model with 3 encoders one for each view ------------')
            # create model
            network = TimeTo2D(opts).to(opts.device)
            #summary(network, (opts.n_ch,) + opts.ps[:2])

            print('\n ----------------- Building dataloaders ... -------------------')
            """
            train_ax = dataset_2d_timeto(opts, train_set, 'axial', opts.center[:2], opts.ps[:2], True)
            train_sag = dataset_2d_timeto(opts, train_set, 'sagittal', opts.center[1:], opts.ps[1:], True)
            train_cor = dataset_2d_timeto(opts, train_set, 'coronal', (opts.center[0], opts.center[-1]),
                                          (opts.ps[0], opts.ps[-1]), True)
            train_dset = [train_ax, train_sag, train_cor]
            train_gen = dataloader_2d_timeto(opts, train_dset)
            val_ax = dataset_2d_timeto(opts, val_set, 'axial', opts.center[:2], opts.ps[:2])
            val_sag = dataset_2d_timeto(opts, val_set, 'sagittal', opts.center[1:], opts.ps[1:])
            val_cor = dataset_2d_timeto(opts, val_set, 'coronal', (opts.center[0], opts.center[-1]),
                                        (opts.ps[0], opts.ps[-1]))
            val_dset = [val_ax, val_sag, val_cor]
            val_gen = dataloader_2d_timeto(opts, val_dset)
            """
            train_gen = dataloader_2d_v2(opts, train_set, use_da=True)
            val_gen = dataloader_2d_v2(opts, val_set, use_da=False)
        elif opts.dims == 2:
            print('\n ------------ 2D model from axial view ------------')
            # create model
            network = TimeTo2D(opts).to(opts.device)
            #summary(network, (opts.n_ch, ) + opts.ps[:2])
            print('\n ----------------- Building dataloaders ... -------------------')
            train_gen = dataloader_2dax(opts, train_set, use_da=True)
            val_gen = dataloader_2dax(opts, val_set, use_da=False)

        else:
            print('\n ------------ 2.5D model with 1 encoder taking an ''RGB '' view ------------')
            sys.exit('Not implemented yet')

        # Train
        experiment = FoldExperiment(opts, network)
        experiment.training(train_gen, val_gen, exp)
