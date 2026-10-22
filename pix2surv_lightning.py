"""
Approximation of Pix2Surv:
- Conditional GAN (by class, event=[0,1])
- pix2pix-based model (input: baseline MRI --> time to event)

    - Pytorch lightning implementation
Llucia Coll - February 2023

"""
import os.path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from pytorch_lightning import LightningModule, Trainer, seed_everything
from pytorch_lightning.callbacks.progress import TQDMProgressBar, ProgressBarBase
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from dataset import dataloader_2dax
from collections import OrderedDict
from utils import parseargs, read_yaml, AttrDict, load_model
import pandas as pd
from torchsummary import summary
from torchmetrics import MeanAbsoluteError
from pytorch_lightning.loggers import CSVLogger
from lifelines.utils import concordance_index
from monai.losses import FocalLoss


def rae(censored, true_time, pred_time, relative=False):
    predicted_median = np.median(pred_time) # , axis=1
    diffs = []
    for i in range(len(censored)):
        if censored[i] == 0:
            diffs.append(np.minimum(0, predicted_median - true_time[i]))
        else:
            diffs.append(predicted_median - true_time[i])
    if relative:
        return np.median(diffs)
    else:
        return np.median([abs(dif) for dif in diffs])


class Generator(nn.Module):
    def __init__(self, latent_dim, image_shape, n_classes):
        super().__init__()
        self.embedding = nn.Embedding(n_classes, 1)

        def block_g(in_features, out_features, kernel_size, stride, padding, normalize=True):
            layers = [nn.Conv2d(in_features, out_features, kernel_size=kernel_size, stride=stride, padding=padding)]
            if normalize:
                layers.append(nn.BatchNorm2d(out_features))
            layers.append(nn.LeakyReLU(0.2))
            return layers

        self.model = nn.Sequential(
            *block_g(latent_dim, 64, kernel_size=4, stride=2, padding=1, normalize=False),
            *block_g(64, 128, 4, 2, 1),
            *block_g(128, 256, 4, 2, 1),
            *block_g(256, 512, 4, 1, 1),
            nn.AdaptiveAvgPool2d(1))
        self.regressor = nn.Sequential(
            nn.Sequential(nn.Dropout(0.3), nn.LeakyReLU(0.2),
                          nn.Linear(512, 512), nn.Dropout(0.3), nn.LeakyReLU(0.2),
                          nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 1), nn.ReLU())
        )

    def forward(self, x, y=None):
        if y is not None:
            emb_labels = self.embedding(y)
            uzq_emb_labels = torch.unsqueeze(torch.unsqueeze(emb_labels, 2), 3)
            z = torch.mul(uzq_emb_labels, x)
        else:
            z = x
        conv_vec = self.model(z)
        conv_vec = torch.squeeze(conv_vec)
        time_est = self.regressor(conv_vec)

        return time_est


class Discriminator(nn.Module):
    def __init__(self, latent_dim, act=False):
        super().__init__()

        def block_d(in_features, out_features, kernel_size, stride, padding, normalize=True):
            layers = [nn.Conv2d(in_features, out_features, kernel_size, stride, padding)]
            if normalize:
                layers.append(nn.BatchNorm2d(out_features))
            layers.append(nn.LeakyReLU(0.2))
            return layers

        self.model = nn.Sequential(
            *block_d(latent_dim, 32, 4, 2, 1, normalize=False),
            *block_d(32, 64, 4, 2, 1),
            *block_d(64, 128, 4, 2, 1),
            *block_d(128, 256, 4, 2, 1),
            nn.Conv2d(256, 1, 4, 1, 1),
            nn.AdaptiveAvgPool2d(1)
        )
        self.activate = act

    def forward(self, x):
        validity = self.model(x)
        # [64, 1, 8, 10] --> GAP added
        if self.activate:
            act = nn.Sigmoid()
            validity = act(validity)
        return validity


class CPix2TimeGEN(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.generator = Generator(args.n_ch, (args.bs, ) + args.ps[:2], args.n_cls)

    def forward(self, x):
        return self.generator(x)


class CPix2Time(LightningModule):
    def __init__(self, opts):
        super().__init__()
        self.save_hyperparameters()

        self.generator = Generator(opts.n_ch, (opts.bs, ) + opts.ps[:2], opts.n_cls)
        self.discriminator = Discriminator(int(opts.n_ch + 1), opts.shuffle)
        self.lmbda0 = opts.lmbda0
        self.lmbda1 = opts.lmbda1

    def forward(self, x, y=None):
        return self.generator(x, y)

    def adversarial_loss(self, pred, tru):
        return F.binary_cross_entropy(pred, tru)

    def focal_loss(self, pred, tru, weights):
        loss = FocalLoss(to_onehot_y=True, weight=weights)
        return loss(pred, tru)

    def training_step(self, batch, batch_idx, optimizer_idx):
        x, event, time_r = batch
        x = torch.squeeze(x, dim=4)
        # set real time as array (image shape)
        time_r = torch.unsqueeze(time_r, 1).type_as(x)
        # train generator
        if optimizer_idx == 0:
            # "generate" estimated time
            self.time_e = self.forward(x, event)
            # output must be an array of the same dimensions of the input filling every voxel with the time estimated
            im_time_e = torch.unsqueeze(torch.unsqueeze(self.time_e, 2), 3) * torch.ones((1, ) + opts.ps[:2]).type_as(x)
            # fake discriminator
            input_dis_fake = torch.cat((x, im_time_e), dim=1)
            dis_fake = self.discriminator(input_dis_fake)
            dis_fake = torch.unsqueeze(torch.squeeze(dis_fake), dim=1)
            # Create array to label as ok (valid pair)
            valid = (torch.ones(x.size(0), 1) * 0.9).type_as(x) #torch.ones(x.size(0), 1)
            valid = valid.type_as(x)
            # adversarial loss (G/D): has the generated time (fake) been correctly discriminated as a valid pair?
            g_loss = self.adversarial_loss(dis_fake, valid)

            # min-max objective function
            loss_e0 = torch.max(torch.zeros((1, 1)).type_as(x), torch.subtract(time_r, self.time_e))  # e0 --> censored data
            loss_e1 = torch.abs(torch.subtract(time_r, self.time_e))  # e1 --> non-censored data
            total_loss = g_loss + self.lmbda0 * torch.mean(loss_e0) + self.lmbda1 * torch.mean(loss_e1)

            # RAE
            rae_tr = rae(event.detach().cpu().numpy(), time_r.detach().cpu().numpy(), self.time_e.detach().cpu().numpy())
            ci_tr = concordance_index(time_r.detach().cpu().numpy(), self.time_e.detach().cpu().numpy(),
                                      event.detach().cpu().numpy())
            self.log_dict(OrderedDict({'g_loss': total_loss.cpu(), 'rae_tr': torch.tensor(rae_tr), 'ci_tr': torch.tensor(ci_tr)}), prog_bar=True,
                          on_epoch=True, on_step=False)
            return total_loss

        # train discriminator
        if optimizer_idx == 1:
            # how well is the estimated time?
            # create inputs to discriminator: baseline image + its corresponding time (real or generated)
            im_time_r = torch.unsqueeze(torch.unsqueeze(time_r, 2), 3) * torch.ones((1, ) + opts.ps[:2]).type_as(x)
            time_e = self.forward(x, event)
            im_time_e = torch.unsqueeze(torch.unsqueeze(time_e, 2), 3) * torch.ones((1, ) + opts.ps[:2]).type_as(x)

            input_dis_real = torch.cat((x, im_time_r), dim=1)
            input_dis_fake = torch.cat((x, im_time_e.detach()), dim=1)
            # discriminate
            real_pred = self.discriminator(input_dis_real)
            fake_pred = self.discriminator(input_dis_fake)
            real_pred = torch.unsqueeze(torch.squeeze(real_pred), dim=1)
            fake_pred = torch.unsqueeze(torch.squeeze(fake_pred), dim=1)
            # discriminator loss
            fake = (torch.ones(x.size(0), 1) * 0.1).type_as(x) #torch.zeros(x.size(0), 1).type_as(x)
            valid = (torch.ones(x.size(0), 1) * 0.9).type_as(x) #torch.ones(x.size(0), 1).type_as(x)
            real_loss = self.adversarial_loss(real_pred, valid)
            fake_loss = self.adversarial_loss(fake_pred, fake)
            d_loss = real_loss + fake_loss
            self.log('d_loss', d_loss, prog_bar=False, on_epoch=True, on_step=False)
            return d_loss

    def configure_optimizers(self):
        # particular call from the lightning module. Output: optimizers, lr_scheduler
        lr_g = self.hparams.opts.lr_g
        lr_d = self.hparams.opts.lr_d

        # generator optimizer (and lr scheduler)
        opt_g = torch.optim.Adam(self.generator.parameters(), lr=lr_g, betas=(0.5, 0.99))
        lr_sch_g = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt_g, T_0=1, T_mult=2, eta_min=1e-7)
        # discriminator optimizer (and lr scheduler)
        opt_d = torch.optim.Adam(self.discriminator.parameters(), lr=lr_d, betas=(0.5, 0.99))
        lr_sch_d = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt_d, T_0=1, T_mult=2, eta_min=1e-7)

        return [opt_g, opt_d], [lr_sch_g, lr_sch_d]

    def validation_step(self, batch, batch_idx):
        x, event, time_r = batch
        x = torch.squeeze(x, dim=4)
        # set real time as array (image shape)
        time_r = torch.unsqueeze(time_r, 1).type_as(x)
        # Create array to label as ok (valid pair)
        valid = torch.ones(x.size(0), 1)
        valid = valid.type_as(x)
        adversarial_loss = nn.BCELoss()

        # Generator
        time_e = self.forward(x)
        # output must be an array of the same dimensions of the input filling every voxel with the time estimated
        self.im_time_e = torch.unsqueeze(torch.unsqueeze(time_e, 2), 3) * torch.ones((1,) + opts.ps[:2]).type_as(x)
        # fake discriminator
        input_dis_fake = torch.cat((x, self.im_time_e), dim=1)
        dis_fake = self.discriminator(input_dis_fake)
        dis_fake = torch.unsqueeze(torch.squeeze(dis_fake), dim=1)
        # adversarial loss (G/D): has the generated time (fake) been correctly discriminated as a valid pair?
        g_loss = adversarial_loss(dis_fake, valid)

        # min-max objective function
        loss_e0 = torch.max(torch.zeros((1, 1)).type_as(x), torch.subtract(time_r, time_e))  # e0 --> censored data
        loss_e1 = torch.abs(torch.subtract(time_r, time_e))  # e1 --> non-censored data
        val_loss = g_loss + self.lmbda0 * torch.mean(loss_e0) + self.lmbda1 * torch.mean(loss_e1)
        rae_val = rae(event.detach().cpu().numpy(), time_r.detach().cpu().numpy(), time_e.detach().cpu().numpy())
        #mae = MeanAbsoluteError()
        #metrics_mae = mae(self.time_e.cpu(), time_r.cpu())

        return [val_loss.detach().cpu().numpy(), time_r.detach().cpu().numpy(), time_e.detach().cpu().numpy(), event.detach().cpu().numpy(), rae_val]

    def validation_epoch_end(self, validation_step_outputs):
        ar_val_outputs = np.array(validation_step_outputs, dtype=object)
        # unpack validation outputs
        val_loss = ar_val_outputs[:, 0]
        times_r = [t[0][0] for t in ar_val_outputs[:, 1]]
        times_e = [np.median(t) for t in ar_val_outputs[:, 2]]
        events = [e[0] for e in ar_val_outputs[:, 3]]
        rae_val = ar_val_outputs[:, 4]
        # calculate c-index
        ci_val = concordance_index(times_r, times_e, events)

        self.log_dict(OrderedDict({'g_loss_val': torch.tensor(np.mean(val_loss)),
                                   'rae_val': torch.tensor(np.mean(rae_val)), 'ci_val': torch.tensor(ci_val)}),
                      prog_bar=True, on_epoch=True)

    def test_step(self, batch, batch_idx):
        x, event, time_r = batch
        x = torch.squeeze(x, dim=4)
        # set real time as array (image shape)
        time_r = torch.unsqueeze(time_r, 1).type_as(x)
        time_e = self.forward(x)
        mae = MeanAbsoluteError()
        metrics_mae = mae(time_e.cpu(), time_r.cpu())
        self.log_dict({'event': event[0].cpu(), 'time_t': time_r[0].cpu(), 'time_e': torch.median(time_e).cpu(),
                       'mae': metrics_mae}, on_step=True)
        return [time_r.detach().cpu().numpy(), time_e.detach().cpu().numpy(), event.detach().cpu().numpy(),
                metrics_mae.detach().cpu().numpy()]

    def test_epoch_end(self, outputs):
        ar_outputs = np.array(outputs, dtype=object)
        # unpack test outputs
        times_r = [t[0][0] for t in ar_outputs[:, 0]]
        times_e = [np.median(t) for t in ar_outputs[:, 1]]
        events = [e[0] for e in ar_outputs[:, 2]]
        mae_ = np.mean(ar_outputs[:, 3])
        # calculate c-index
        ci_test = concordance_index(times_r, times_e, events)
        self.log_dict(OrderedDict({'c_index': torch.tensor(ci_test), 'mae': torch.tensor(mae_)}), prog_bar=False,
                      on_epoch=True)

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x, _, _ = batch
        time = self.forward(x)
        return time

    def get_progress_bar_dict(self):
        tqdm_dict = super().get_progress_bar_dict()
        tqdm_dict.pop("v_num", None)
        return tqdm_dict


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


if __name__ == '__main__':
    pars = parseargs()
    cfg = read_yaml(pars.cfg_file)
    opts = AttrDict(cfg)
    opts.ps = tuple(opts.ps)
    opts.center = tuple(opts.center)

    print('\n ----------------- %s -----------------' % opts.base_out)
    for f in range(opts.n_folds):
        fold = 'fold_%i' % f
        globals()[fold] = pd.read_csv('%s_%i.csv' % (opts.fold_base, f))

    for exp in range(opts.n_folds):
        print('\n ------------- Starting experiment %i ... -------------' % exp)
        opts.o = '%s_%i' % (opts.base_out, exp)

        # Reproducibility and determinism
        seed_everything(0, workers=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        """
        torch.manual_seed(0)
        np.random.seed(0)
        """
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
        opts.labels = [(t, e) for t, e in zip(all_.time.values.tolist(), all_.event.values.tolist())]

        # Callbacks
        early_stop_callback = EarlyStopping(monitor='ci_val', mode='max', patience=opts.patience, verbose=True)
        tqdm_progress = MyTQDMProgressBar(opts)  # by number of batches not epochs
        checkpoint = ModelCheckpoint(dirpath='./cpix2time/', filename=opts.o, monitor='ci_val', mode='max',
                                     every_n_epochs=5, save_on_train_epoch_end=False, verbose=True)
        logger = CSVLogger('./cpix2time/', name=opts.base_out, flush_logs_every_n_steps=opts.slcs)
        lr_monitor = LearningRateMonitor(logging_interval='epoch')
        # Training
        experiment = Trainer(logger=logger, enable_checkpointing=True, enable_progress_bar=True,  # defaults
                             callbacks=[early_stop_callback, tqdm_progress, checkpoint, lr_monitor],  # callbacks previously defined
                             max_epochs=opts.epochs, accelerator='gpu', devices=1, num_sanity_val_steps=0,
                             check_val_every_n_epoch=5)  # others
        # create model
        print('\n ------------ 2D CPix2Time (Conditional GAN pix2pix-based model) ------------')
        if os.path.isfile('./cpix2time/%s.ckpt' % opts.o):
            path_model = './cpix2time/%s.ckpt' % opts.o
            print('\n ---- Model already trained.')
            print('\n ------------------------ Testing ... --------------------------')
            network = CPix2Time(opts)
            model = network.load_from_checkpoint(path_model)
            # inference
            test_gen = dataloader_2dax(opts, test_set, use_da=False)
            experiment.test(model, dataloaders=test_gen)
        else:
            network = CPix2Time(opts).to(opts.device)
            # summary(network, (opts.n_ch, ) + opts.ps[:2])
            # Build dataloader
            print('\n ---------------- Building dataloaders ... ---------------------')
            train_gen = dataloader_2dax(opts, train_set, use_da=True)
            val_gen = dataloader_2dax(opts, val_set, use_da=False)
            print('\n ------------------------ Training ... -------------------------')
            experiment.fit(network, train_gen, val_gen)
            print('\n ------------------------ Testing ... --------------------------')
            # inference
            #test_gen = dataloader_2dax(opts, test_set, use_da=False)
            experiment.test(dataloaders=val_gen, ckpt_path='best')
