"""
Survival models - pytorch lightning implementation
- DeepSurv approximation - pycox (Katzman 2018)

Llucia Coll - March 2023
"""
import psutil
#psutil.cpu_count()
#p = psutil.Process()
#print(p.cpu_affinity())  # get
#p.cpu_affinity([19, 18, 17, 16])  # set; from now on, process will run on CPU # only
#print(p.cpu_affinity())
import os.path
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from pytorch_lightning import LightningModule, Trainer, seed_everything
from pytorch_lightning.callbacks.progress import TQDMProgressBar
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from dataset import dataloader_2dax, dataloader_2dax_inflig
from collections import OrderedDict
from utils import parseargs, read_yaml, AttrDict, _predictions_to_surv_probs, predictions_to_pandas, \
    save_predictions_for_km, _convert_to_survival
import pandas as pd
from pytorch_lightning.loggers import CSVLogger
#from pytorch_lightning.loggers.logger import DummyLogger
from network import freeze_layers_effi
from pycox.evaluation import EvalSurv
from pycox.models.utils import pad_col, make_subgrid, log_softplus
from pycox.models.cox import CoxPH


class EfficientNetPre2D(nn.Module):
    def __init__(self, opts):
        super(EfficientNetPre2D, self).__init__()
        self.model = models.efficientnet_b0(weights="DEFAULT")
        # Change first convolution to go from 3 channels to 2 (T2-FLAIR + T1)
        fst_layer = self.model.features[0][0]
        new_fst = nn.Conv2d(in_channels=opts.n_ch, out_channels=fst_layer.out_channels,
                            kernel_size=fst_layer.kernel_size, stride=fst_layer.stride, padding=fst_layer.padding,
                            bias=fst_layer.bias)
        reweight = fst_layer.weight[:, :new_fst.in_channels, :, :].clone()
        new_fst.weight = nn.Parameter(reweight)
        self.model.features[0][0] = new_fst
        # Freeze layers
        freeze_layers_effi(self.model, up_to_layer='6', firsts=None)  # because we have a layer less # 6
        self.n_features = self.model.classifier[1].in_features
        # Subsitue AdaptiveAvgPooling2d --> AdaptiveMaxPooling2d
        #self.model.avgpool = nn.AdaptiveMaxPool2d(1)
        # Remove classifier (last layer)
        self.model = nn.Sequential(*(list(self.model.children())[:-1]))

    def forward(self, x):
        out = self.model(x)
        return out


class Predictor(nn.Module):
    def __init__(self, opts):
        super().__init__()
        #self.embedding = nn.Embedding(opts.n_cls, 1)
        self.add_clin = opts.add_clin

        self.feature_extractor = EfficientNetPre2D(opts)

        self.num_img_features = self.feature_extractor.n_features
        if self.add_clin:
            self.num_img_features = self.num_img_features + 1
            self.conv = nn.Sequential(nn.Conv2d(in_channels=self.num_img_features, out_channels=self.num_img_features,
                                                kernel_size=1, padding=0), nn.ReLU())

        self.predictor = nn.Sequential(
            nn.Sequential(  # nn.Dropout(0.3), nn.LeakyReLU(0.2),
                # nn.Linear(int(self.num_img_features), int(self.num_img_features)),
                #nn.Dropout(0.3), nn.ReLU(),
                nn.Linear(int(self.num_img_features), opts.n_cls), nn.SELU())  # , nn.Sigmoid() --> for LRP
        )

    def forward(self, z, clin=None):
        conv_vec = self.feature_extractor(z)
        if self.add_clin:
            v = torch.squeeze(conv_vec)
            clin = torch.unsqueeze(clin, 1)
            vec = torch.cat([v, clin], dim=1)
            vec_exp = torch.unsqueeze(torch.unsqueeze(vec, 2), 3)
            conv_vec = self.conv(vec_exp)
        conv_vec = torch.squeeze(conv_vec)
        out_probs = self.predictor(conv_vec)

        return out_probs


class Loss(torch.nn.Module):
    def __init__(self, weights=None, type_loss='neg_log_like', gamma=None, reduce=None):
        super(Loss, self).__init__()
        self.type_loss = type_loss
        self.weights = weights
        # Only for focal loss
        if gamma is not None:
            assert gamma >= 0.0
            self.g = gamma

    def _reduction(self, loss, reduction):
        if reduction == 'none':
            return loss
        elif reduction == 'mean':
            return loss.mean()
        elif reduction == 'sum':
            return loss.sum()
        raise ValueError(f'"reduction" must be "none", "mean" or "sum".')

    def cox_ph_loss_sorted(self, log_h, events, eps=1e-7):
        """Requires the input to be sorted by descending duration time.
        See DatasetDurationSorted.

        We calculate the negative log of $(\frac{h_i}{\sum_{j \in R_i} h_j})^d$,
        where h = exp(log_h) are the hazards and R is the risk set, and d is event.

        We just compute a cumulative sum, and not the true Risk sets. This is a
        limitation, but simple and fast.
        """
        if events.dtype is torch.bool:
            events = events.float()
        events = events.view(-1)
        log_h = log_h.view(-1)
        gamma = log_h.max()
        log_cumsum_h = log_h.sub(gamma).exp().cumsum(0).add(eps).log().add(gamma)
        return - log_h.sub(log_cumsum_h).mul(events).sum().div(events.sum())

    def cox_ph_loss(self, log_h, durations, events, eps=1e-7):
        """Loss for CoxPH model. If data is sorted by descending duration, see `cox_ph_loss_sorted`.

        We calculate the negative log of $(\frac{h_i}{\sum_{j \in R_i} h_j})^d$,
        where h = exp(log_h) are the hazards and R is the risk set, and d is event.

        We just compute a cumulative sum, and not the true Risk sets. This is a
        limitation, but simple and fast.
        """
        idx = durations.sort(descending=True)[1]
        events = events[idx]
        log_h = log_h[idx]
        return self.cox_ph_loss_sorted(log_h, events, eps)


class MyTQDMProgressBar(TQDMProgressBar):
    def __init__(self, opts):
        super().__init__()
        self.enable = True
        TQDMProgressBar(refresh_rate=opts.bs)

    def get_metrics(self, trainer, model):
        # don't show version number and "default" loss
        items = super().get_metrics(trainer, model)
        items.pop("v_num", None)
        items.pop("loss", None)
        return items


# Custom pycox functions needed for lightning, adaptive to everything implementation
def surv2df(preds, s_size, duration_index): # s_size,
    """
    Create dataframe with Survival function (S(t|x)) for each evaluated subject interpolating over 's_size' 'intervals'.
    'duration_index' can be set to None (is just giving the index column name, needed for plotting afterwards).
    """
    #s_size = len(duration_index) - 1
    n = preds.shape[0]
    hazard = torch.sigmoid(preds).view(-1, 1).repeat(1, s_size).view(n, -1).div(s_size) # torch.sigmoid F.softplus
    hazard = pad_col(hazard, where='start')
    surv = hazard.cumsum(1).mul(-1).exp()
    surv = surv.cpu().numpy()

    index = None
    if duration_index is not None:
        index = make_subgrid(duration_index, s_size) # index = duration_index  #
    return pd.DataFrame(surv.transpose(), index)


def get_durations_cols(df_train):
    df_times = df_train[['time', 'event']].groupby('time').agg({'event': 'sum'}).sort_index(ascending=False).fillna(0.).iloc[::-1]
    return df_times.index


class CoxPHSurvModel(LightningModule):
    def __init__(self, opts):
        super().__init__()
        self.save_hyperparameters()
        self.dev = opts.device
        self.add_clin = opts.add_clin
        self.lr = opts.lr
        # define loss
        self.criteria = Loss(opts.weights, type_loss=opts.loss_type)
        # define model
        self.model = Predictor(opts)
        self.intervals = opts.n_intervals
        #self.durations_index = opts.tr_idx

    def forward(self, x, clin=None):
        return self.model(x, clin)

    def training_step(self, batch, batch_idx):
        # batch forward
        if self.add_clin:
            x, event, time, age = batch
            x = torch.squeeze(x, dim=4)
            age = age.type(torch.FloatTensor).to(self.device)
            risk_preds = self.model(x, clin=age)
        else:
            x, event, time = batch
            x = torch.squeeze(x, dim=4)
            risk_preds = self.model(x)

        loss = self.criteria(risk_preds, time, event)

        self.running_risks = torch.cat((self.running_risks, torch.squeeze(risk_preds).detach()))
        self.running_periods = torch.cat((self.running_periods, time.data.float()))
        self.running_events = torch.cat((self.running_events, event.long().data))

        self.epoch_losses.append(loss.cpu().detach().numpy())
        return loss

    def on_train_epoch_start(self):
        self.epoch_losses = []
        # training
        self.running_risks = torch.FloatTensor().to(self.dev)
        self.running_periods = torch.FloatTensor().to(self.dev)
        self.running_events = torch.LongTensor().to(self.dev)

    def on_train_epoch_end(self):
        surv_df = surv2df(self.running_risks.cpu(), s_size=self.intervals, duration_index=None) # self.durations_index)
        periods = self.running_periods.cpu().numpy()
        events = self.running_events.cpu().numpy()
        ci_tr = EvalSurv(surv_df, periods, events, censor_surv='km').concordance_td()
        self.log_dict(OrderedDict({'tr_loss': torch.tensor(np.mean(self.epoch_losses)), 'ci_tr': torch.tensor(ci_tr)}),
                      prog_bar=True, on_epoch=True, on_step=False)

    def configure_optimizers(self):
        # particular call from the lightning module. Output: optimizers, lr_scheduler
        # optimizer (and lr scheduler)
        opt = torch.optim.Adam(filter(lambda p: p.requires_grad, self.model.parameters()), lr=self.lr,
                               betas=(0.5, 0.999))
        # opt = torch.optim.Adadelta(filter(lambda p: p.requires_grad, self.model.parameters()), lr=lr, rho=0.9)

        #lambda_sq = lambda epoch: (0.99 ** epoch)
        #lr_sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda_sq)
        lr_sch = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=1, T_mult=2, eta_min=1e-7)

        return {"optimizer": opt, "lr_scheduler": lr_sch}

    def validation_step(self, batch, batch_idx):
        # batch forward
        if self.add_clin:
            x, event, time, age = batch
            x = torch.squeeze(x, dim=4)
            age = age.type(torch.FloatTensor).to(self.device)
            risk_preds = self.model(x, clin=age)
        else:
            x, event, time = batch
            x = torch.squeeze(x, dim=4)
            risk_preds = self.model(x)

        val_loss = self.criteria(risk_preds, time, event)

        self.running_risks_val = torch.cat((self.running_risks_val, torch.squeeze(risk_preds).detach()))
        self.running_periods_val = torch.cat((self.running_periods_val, time.data.float()))
        self.running_events_val = torch.cat((self.running_events_val, event.long().data))

        self.epoch_losses_val.append(val_loss.cpu().detach().numpy())

        return val_loss

    def on_validation_epoch_start(self):
        self.epoch_losses_val = []
        # validation
        self.running_risks_val = torch.FloatTensor().to(self.dev)
        self.running_periods_val = torch.FloatTensor().to(self.dev)
        self.running_events_val = torch.LongTensor().to(self.dev)

    def on_validation_epoch_end(self):
        surv_df = surv2df(self.running_risks_val.cpu(),  s_size=self.intervals, duration_index=None) # self.durations_index)
        periods = self.running_periods_val.cpu().numpy()
        events = self.running_events_val.cpu().numpy()
        ci_val = EvalSurv(surv_df, periods, events, censor_surv='km').concordance_td()
        self.log_dict(
            OrderedDict({'val_loss': torch.tensor(np.mean(self.epoch_losses_val)), 'ci_val': torch.tensor(ci_val)}),
            prog_bar=True, on_epoch=True, on_step=False)

    def test_step(self, batch, batch_idx):
        # batch forward
        if self.add_clin:
            x, event, time, age, idsb = batch
            x = torch.squeeze(x, dim=4)
            age = age.type(torch.FloatTensor).to(self.device)
            risk_preds = self.forward(x, clin=age)
        else:
            x, event, time, idsb = batch
            x = torch.squeeze(x, dim=4)
            risk_preds = self.forward(x)

        # metrics
        med_pred = torch.median(risk_preds, dim=0)
        med_pred_val = torch.tensor([med_pred[0]]).to(self.dev)
        event = torch.tensor([event[0]]).to(self.dev)
        time = torch.tensor([time[0]]).to(self.dev)
        sap = torch.tensor([idsb[0]]).to(self.dev)

        self.running_risks_test = torch.cat((self.running_risks_test, med_pred_val.data.float()))
        self.running_events_test = torch.cat((self.running_events_test, event.long().data))
        self.running_periods_test = torch.cat((self.running_periods_test, time.data.float()))

        return [sap.cpu(), time.cpu(), event.cpu()] # , med_pred_val.cpu()

    def on_test_start(self):
        # testing
        self.running_risks_test = torch.FloatTensor().to(self.dev)
        self.running_periods_test = torch.FloatTensor().to(self.dev)
        self.running_events_test = torch.FloatTensor().to(self.dev)
        self.id_sap, self.timeto, self.event = [], [], [] # , self.med_preds, []

    def on_test_batch_end(self, outputs, batch, batch_idx, dataloader_idx):
        # save probabilities dataframe
        self.id_sap.append(outputs[0][0].item())
        self.timeto.append(outputs[1][0].item())
        self.event.append(outputs[2][0].item())
        #self.med_preds.extend(torch.squeeze(outputs[3]))

    def on_test_epoch_end(self):
        surv_df = surv2df(self.running_risks_test,  s_size=self.intervals, duration_index=None) # self.durations_index)
        periods = self.running_periods_test.cpu().numpy()
        events = self.running_events_test.cpu().numpy()
        ev = EvalSurv(surv_df, periods, events, censor_surv='km')
        ci_test = ev.concordance_td()

        # IBS (Integrated brier score)
        time_grid = np.linspace(periods.min(), periods.max(), 100)
        # drop last times (25), since the metric becomes unstable
        time_grid = time_grid[:-25]
        ibs = ev.integrated_brier_score(time_grid)
        self.log_dict({'ci_test': torch.tensor(ci_test), 'ibs_test': torch.tensor(ibs)}, on_epoch=True)

        df = surv_df.transpose()
        df['sap_vh'] = self.id_sap
        df['time'] = self.timeto
        df['event'] = self.event

        df.to_csv('./coxph/%s/pred_%s.csv' % (self.hparams.opts.base_out, self.hparams.opts.o), index=False)

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x, _, _ = batch
        probs = self.forward(x)
        return probs

    def get_progress_bar_dict(self):
        tqdm_dict = super().get_progress_bar_dict()
        tqdm_dict.pop("v_num", None)
        return tqdm_dict


if __name__ == '__main__':
    torch.set_num_threads(4)
    pars = parseargs()
    cfg = read_yaml(pars.cfg_file)
    args = AttrDict(cfg)
    args.ps = tuple(args.ps)
    args.center = tuple(args.center)

    print('\n ----------------- %s -----------------' % args.base_out)
    for f in range(args.n_folds):
        fold = 'fold_%i' % f
        globals()[fold] = pd.read_csv('%s_%i.csv' % (args.fold_base, f))

    for exp in range(args.n_folds):
        print('\n ------------- Starting experiment %i ... -------------' % exp)
        args.o = '%s_%i' % (args.base_out, exp)

        # Reproducibility and determinism

        seed_everything(0, workers=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        # Set fold to use
        if exp == (args.n_folds - 1):
            vv = 0
        else:
            vv = exp + 1
        test_set = locals()['fold_%i' % exp]
        val_set = locals()['fold_%i' % vv]

        rest = []
        trtr = [i for i in range(args.n_folds) if i not in [exp, vv]]
        for i in trtr:
            rest.append(locals()['fold_%i' % i])
        train_set = pd.concat(rest)
        get_target = lambda df: (df['time'].values, df['event'].values)
        times_indices = get_durations_cols(train_set)
        if args.n_intervals is None:
            args.n_intervals = len(times_indices) - 1
        # Callbacks
        early_stop_callback = EarlyStopping(monitor='val_loss', mode='min', patience=args.patience, verbose=True)
        tqdm_progress = MyTQDMProgressBar(args)  # by number of batches not epochs
        checkpoint = ModelCheckpoint(dirpath='./coxph/', filename=args.o, monitor='val_loss', mode='min',
                                     every_n_epochs=args.val_step, save_on_train_epoch_end=False, verbose=True)
        logger = CSVLogger('./coxph/', name=args.base_out, flush_logs_every_n_steps=int(args.bs * args.val_step))

        lr_monitor = LearningRateMonitor(logging_interval='epoch')
        # Training
        experiment = Trainer(logger=logger, enable_checkpointing=True, enable_progress_bar=True,  #
                             callbacks=[early_stop_callback, checkpoint, tqdm_progress, lr_monitor],  #
                             max_epochs=args.epochs, accelerator='gpu', devices=1, num_sanity_val_steps=0,
                             check_val_every_n_epoch=args.val_step)

        # create model
        print('\n ------------ 2D CoxPH (DeepSurv adapted to images) ------------')
        if os.path.isfile('./coxph/%s.ckpt' % args.o):
            path_model = './coxph/%s.ckpt' % args.o
            print('\n ---- Model already trained.')

            network = CoxPHSurvModel(args)
            model = network.load_from_checkpoint(path_model)

            # inference
            test_gen = dataloader_2dax_inflig(args, test_set)
            print('\n ------------------------ Testing ... --------------------------')
            experiment.test(model, dataloaders=test_gen)
        else:
            network = CoxPHSurvModel(args).to(args.device)

            # summary(network, (opts.n_ch, ) + opts.ps[:2])
            # Build dataloader
            print('\n ---------------- Building dataloaders ... ---------------------')
            train_gen = dataloader_2dax(args, train_set, use_da=True)
            val_gen = dataloader_2dax(args, val_set, use_da=False)
            print('\n ------------------------ Training ... -------------------------')
            #pycoxnet = CoxPH(network, torch.optim.Adam(filter(lambda p: p.requires_grad, network.parameters()),
            #                                           lr=args.lr, betas=(0.5, 0.999)), )
            #base_h = pycoxnet.compute_baseline_hazards(*train_gen, get_target(train_set), batch_size=args.bs, set_hazards=False, num_workers=4)
            experiment.fit(network, train_dataloaders=train_gen, val_dataloaders=val_gen)
            print('\n ------------------------ Testing ... --------------------------')
            # inference
            test_gen = dataloader_2dax_inflig(args, test_set)
            experiment.test(dataloaders=test_gen, ckpt_path='best')
