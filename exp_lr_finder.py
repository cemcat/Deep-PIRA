from torch_lr_finder import LRFinder
from dataset import dataloader_2d_timeto, dataset_2d_timeto, dataloader_timeto, dataloader_2dax
from network import TimeTo2D, TimeToPredictor, EncoderForLight, RiskPrediction
from utils import Loss, read_yaml, AttrDict, parseargs
import numpy as np
import torch
import random
import pandas as pd
import matplotlib
import warnings
matplotlib.use('TkAgg')
warnings.filterwarnings("ignore", category=UserWarning)

if __name__ == '__main__':
    # reproducibility and determinism
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.cuda.manual_seed_all(0)

    pars = parseargs()
    cfg = read_yaml(pars.cfg_file)
    opts = AttrDict(cfg)
    opts.ps = tuple(opts.ps)
    opts.center = tuple(opts.center)

    # Data
    fold = pd.read_csv(pars.fold)
    val_fold = pd.read_csv(pars.val_fold)

    if opts.dims == 3:
        # 3D
        train_gen = dataloader_timeto(opts, fold)
        # Model
        encoder = EncoderForLight(opts.n_ch, opts.n_filters)
        risk_pred = RiskPrediction(opts.n_cls, opts.n_filters)
        network = TimeToPredictor(opts, encoder, risk_pred).to(opts.device)
    elif opts.dims == 2.5:
        # 2.5D
        train_ax = dataset_2d_timeto(opts, fold, 'axial', opts.center[:2], opts.ps[:2])
        train_sag = dataset_2d_timeto(opts, fold, 'sagittal', opts.center[1:], opts.ps[1:])
        train_cor = dataset_2d_timeto(opts, fold, 'coronal', (opts.center[0], opts.center[-1]),
                                      (opts.ps[0], opts.ps[-1]))
        train_dset = [train_ax, train_sag, train_cor]
        train_gen = dataloader_2d_timeto(opts, train_dset)

        # Model
        network = TimeTo2D(opts).to(opts.device)
    elif opts.dims == 2:
        # 2D
        train_gen = dataloader_2dax(opts, fold, use_da=True)
        val_gen = dataloader_2dax(opts, val_fold)
        network = TimeTo2D(opts).to(opts.device)


    criterion = Loss(opts.weights, type_loss=opts.loss_type, gamma=opts.gamma)
    #optimizer = torch.optim.Adadelta(filter(lambda p: p.requires_grad, network.parameters()), rho=0.9)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, network.parameters()), betas=(0.5, 0.999), eps=1e-7,
                                 weight_decay=1e-5)
    lr_finder = LRFinder(network, optimizer, criterion, device=opts.device, n_intervals=opts.n_intervals)
    # with default parameters
    lr_finder.range_test(train_gen, val_loader=val_gen, end_lr=1e-2)
    lr_finder.plot()
