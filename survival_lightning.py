"""
Survival models - pytorch lightning implementation
- MultiSurv approximation (Vale-Silva, 2021)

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
from torchvision import models
from pytorch_lightning import LightningModule, Trainer, seed_everything
from pytorch_lightning.callbacks.progress import TQDMProgressBar
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from dataset import dataloader_2dax, dataloader_2dax_inflig, dataloader_timeto, dataloader_timeto_inf, dataloader_2dax_inflig_maps
from collections import OrderedDict
from utils import parseargs, read_yaml, AttrDict, _predictions_to_surv_probs, Loss, predictions_to_pandas, \
    save_predictions_for_km, _convert_to_survival
import pandas as pd
from pytorch_lightning.loggers import CSVLogger
#from pytorch_lightning.loggers.logger import DummyLogger
from network import freeze_layers_effi, freeze_layers, MedicalNet, EncoderForLight, EfficientNetV23D
from pycox.evaluation import EvalSurv
from torchsummary import summary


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
        # Subsitue AdaptiveAvgPooling2d --> AdaptiveMaxPooling2d
        #self.model.avgpool = nn.AdaptiveMaxPool2d(1)

        # Freeze layers
        freeze_layers_effi(self.model, up_to_layer=str(opts.upto_layer), firsts=None)  # because we have a layer less # 6
        self.n_features = self.model.classifier[1].in_features

        # Remove classifier (last layer)
        self.model = nn.Sequential(*(list(self.model.children())[:-1]))

    def forward(self, x):
        out = self.model(x)
        return out


class ResNetPre2D(nn.Module):
    def __init__(self, opts):
        super(ResNetPre2D, self).__init__()
        self.model = models.resnet18(pretrained=True)
        # Change first convolution to go from 3 channels to 2 (T2-FLAIR + T1)
        fst_layer = self.model.conv1
        new_fst = nn.Conv2d(in_channels=opts.n_ch, out_channels=fst_layer.out_channels,
                            kernel_size=fst_layer.kernel_size, stride=fst_layer.stride, padding=fst_layer.padding,
                            bias=fst_layer.bias)
        reweight = fst_layer.weight[:, :new_fst.in_channels, :, :].clone()
        new_fst.weight = nn.Parameter(reweight)
        self.model.conv1 = new_fst
        # Freeze layers
        freeze_layers(self.model, up_to_layer='layer4', middle=True)  # because we have a layer less
        self.n_features = self.model.fc.in_features

        # Remove classifier (last layer)
        self.model = nn.Sequential(
            *(list(self.model.children())[:-1]))

    def forward(self, x):
        out = self.model(x)
        return out


class Predictor(nn.Module):
    def __init__(self, opts, probabilities=True, classifier=False): # , activation=False
        super().__init__()
        self.add_clin = opts.add_clin
        self.loss_type = opts.loss_type
        #self.embedding = nn.Embedding(opts.n_cls, 1)
        if opts.dims == 2:
            if opts.arch == 'effi':
                self.feature_extractor = EfficientNetPre2D(opts)
            elif opts.arch == 'resnet':
                self.feature_extractor = ResNetPre2D(opts)
            else:
                print('Not implemented')

            self.num_img_features = self.feature_extractor.n_features
            if self.add_clin:
                self.num_img_features = self.num_img_features + 1
                #self.conv = nn.Sequential(nn.Conv2d(in_channels=self.num_img_features, out_channels=self.num_img_features,
                #                                    kernel_size=1, padding=0), nn.ReLU())

            self.predictor = nn.Sequential(
                nn.Sequential(  # nn.Dropout(0.3), nn.LeakyReLU(0.2),
                    # nn.Linear(int(self.num_img_features), int(self.num_img_features)),
                    # nn.Dropout(0.3), nn.LeakyReLU(0.2),
                    nn.Linear(int(self.num_img_features), opts.n_cls), nn.Sigmoid())
            )
        else:
            if opts.pre_m:
                self.feature_extractor = MedicalNet(opts)
            elif opts.arch == 'resnet':
                self.feature_extractor = EncoderForLight(opts.n_ch, opts.n_filters)
            else:
                self.feature_extractor = EfficientNetV23D(opts.n_ch, opts.n_filters)
            self.num_img_features = self.feature_extractor.n_features
            self.predictor = nn.Sequential(nn.Linear(int(self.num_img_features), opts.n_cls), nn.Sigmoid())

        if self.loss_type == 'triple':
            self.class_predictor = nn.Linear(int(self.num_img_features), 2)
        #elif self.loss_type == 'double':
            #self.predictor1 = nn.Sequential(nn.Linear(int(self.num_img_features), 1), nn.SELU())  # nn.SELU / nn.Sigmoid

        self.probabilities = probabilities
        self.classifier = classifier

    def forward(self, z, clin=None):  # y=None,
        """
        if y is not None:
            emb_labels = self.embedding(y)
            uzq_emb_labels = torch.unsqueeze(torch.unsqueeze(emb_labels, 2), 3)
            z = torch.mul(uzq_emb_labels, x)
        else:
            z = x
        """
        conv_vec = self.feature_extractor(z)
        if self.add_clin:
            v = torch.squeeze(conv_vec)
            clin = torch.unsqueeze(clin, 1)
            vec = torch.cat([v, clin], dim=1)
            vec_exp = torch.unsqueeze(torch.unsqueeze(vec, 2), 3)
            conv_vec = vec_exp #self.conv(vec_exp)
        conv_vec = torch.squeeze(conv_vec)
        # only classifier (for maps)
        if self.classifier:
            return self.class_predictor(conv_vec)
        # all outputs for 3 losses

        if self.probabilities and self.loss_type == 'triple':
            out_probs = self.predictor(conv_vec)
            class_probs = self.class_predictor(conv_vec)
            unq_risk = self.predictor1(conv_vec)
            return out_probs, unq_risk, class_probs
        elif self.probabilities and self.loss_type == 'double':
            out_probs = self.predictor(conv_vec)
            #unq_risk = self.predictor1(conv_vec)
            #acum_risk = torch.sum(-torch.log(out_probs), axis=1)
            if len(out_probs.shape) < 2:
                first_risk = -torch.log(out_probs[0])
            else:
                first_risk = -torch.log(out_probs[:, 0])
            return out_probs, first_risk #acum_risk #unq_risk
        elif self.probabilities:
            out_probs = self.predictor(conv_vec)
            return out_probs
        else:
            out_probs = self.predictor(conv_vec)
            if len(out_probs.shape) < 2:
                out_probs = torch.unsqueeze(out_probs, dim=0)
            first_risk = -torch.log(out_probs[:, 0])
            first_risk = torch.unsqueeze(first_risk, dim=1)
            return first_risk

            #unq_risk = self.predictor1(conv_vec)
            # only cox risk (for maps)
            #return unq_risk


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


class SurvivalProb(LightningModule):
    def __init__(self, opts):
        super().__init__()
        self.save_hyperparameters()
        self.dev = opts.device
        self.add_clin = opts.add_clin
        self.lr = opts.lr
        # define loss
        self.criteria = Loss(opts.weights, type_loss=opts.loss_type, gamma=opts.gamma)
        self.loss_type = opts.loss_type
        # define model
        self.model = Predictor(opts)
        self.dims = opts.dims
        # define intervals
        #to_months = int(365/12)
        #self.intervals = torch.arange(opts.start_point, opts.n_intervals*to_months, opts.int_step*to_months)
        self.intervals = torch.arange(opts.start_point, opts.n_intervals, opts.int_step)

    def forward(self, x, clin=None):
        return self.model(x, clin)

    def training_step(self, batch, batch_idx):
        # batch forward
        if self.add_clin:
            x, event, time, age = batch
            x = torch.squeeze(x, dim=4)
            age = age.type(torch.FloatTensor).to(self.device)
            risk_preds, u_risk = self.model(x, clin=age)  # y=event,
            cls_pr = None
        else:
            x, event, time = batch
            x = torch.squeeze(x, dim=4)
            if self.loss_type == 'triple':
                risk_preds, u_risk, cls_pr = self.model(x)
            elif self.loss_type == 'double':
                risk_preds, u_risk = self.model(x)
                cls_pr = None
            else:
                risk_preds = self.model(x)
                cls_pr, u_risk = None, None

        intervals = self.intervals.type(torch.DoubleTensor).to(self.dev)
        loss = self.criteria(risk_preds, time, event, intervals, self.dev, u_risk, cls_pr)

        self.running_risks = torch.cat((self.running_risks, risk_preds.detach()))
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
        surv_probs = _predictions_to_surv_probs(self.running_risks, self.intervals)
        periods = self.running_periods.cpu().numpy()
        events = self.running_events.cpu().numpy()
        ci_tr = EvalSurv(surv_probs, periods, events, censor_surv='km').concordance_td()
        self.log_dict(OrderedDict({'tr_loss': torch.tensor(np.mean(self.epoch_losses)), 'ci_tr': torch.tensor(ci_tr)}),
                      prog_bar=True, on_epoch=True, on_step=False)

    def configure_optimizers(self):
        # particular call from the lightning module. Output: optimizers, lr_scheduler
        # optimizer (and lr scheduler)
        opt = torch.optim.Adam(filter(lambda p: p.requires_grad, self.model.parameters()), lr=self.lr,
                               betas=(0.5, 0.999))
        # opt = torch.optim.Adadelta(filter(lambda p: p.requires_grad, self.model.parameters()), lr=lr, rho=0.9)
        lr_sch = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=1, T_mult=2, eta_min=1e-7)
        #lambda_sq = lambda epoch: (0.99 ** epoch)
        #lr_sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda_sq)
        #lr_sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'min', patience=2)

        return {"optimizer": opt, "lr_scheduler": lr_sch}

    def validation_step(self, batch, batch_idx):
        # batch forward
        if self.add_clin:
            x, event, time, age = batch
            x = torch.squeeze(x, dim=4)
            age = age.type(torch.FloatTensor).to(self.device)
            risk_preds , u_risk= self.model(x, clin=age)
            cls_pr = None
        else:
            x, event, time = batch
            x = torch.squeeze(x, dim=4)
            if self.loss_type == 'triple':
                risk_preds, u_risk, cls_pr = self.model(x)
            elif self.loss_type == 'double':
                risk_preds, u_risk = self.model(x)
                cls_pr = None
            else:
                risk_preds = self.model(x)
                cls_pr, u_risk = None, None

        intervals = self.intervals.type(torch.DoubleTensor).to(self.dev)
        val_loss = self.criteria(risk_preds, time, event, intervals, self.dev, u_risk, cls_pr)

        self.running_risks_val = torch.cat((self.running_risks_val, risk_preds.detach()))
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

    def on_validation_epoch_end(self):  # , validation_step_outputs
        surv_probs_val = _predictions_to_surv_probs(self.running_risks_val, self.intervals)
        periods = self.running_periods_val.cpu().numpy()
        events = self.running_events_val.cpu().numpy()
        ci_val = EvalSurv(surv_probs_val, periods, events, censor_surv='km').concordance_td()
        self.log_dict(
            OrderedDict({'val_loss': torch.tensor(np.mean(self.epoch_losses_val)), 'ci_val': torch.tensor(ci_val)}),
            prog_bar=True, on_epoch=True, on_step=False)

    def test_step(self, batch, batch_idx):
        # batch forward
        if self.add_clin:
            x, event, time, age, idsb = batch
            x = torch.squeeze(x, dim=4)
            age = age.type(torch.FloatTensor).to(self.device)
            risk_preds, u_risk = self.forward(x, clin=age)
            med_cls_0, med_cls_1 = None, None
        else:
            x, event, time, idsb = batch
            x = torch.squeeze(x, dim=4)
            if self.loss_type == 'triple':
                risk_preds, u_risk, cls_pr = self.forward(x)
                med_hrisk = torch.median(u_risk).cpu().detach().numpy()
                act_cls = torch.nn.functional.softmax(cls_pr, 1)
                med_cls = torch.median(act_cls, dim=0)[0]
                med_cls_0 = med_cls[0].cpu().detach().numpy()
                med_cls_1 = med_cls[1].cpu().detach().numpy()

            elif self.loss_type == 'double':
                risk_preds, u_risk = self.forward(x)
                #med_hrisk = torch.median(u_risk).cpu().detach().numpy()
                med_cls_0, med_cls_1 = None, None

            else:
                risk_preds = self.forward(x)
                med_hrisk, med_cls_0, med_cls_1 = None, None, None

        # metrics
        if self.dims == 2:
            med_pred = torch.median(risk_preds, dim=0)
            med_pred_val = torch.unsqueeze(med_pred[0], dim=0)
            risk_preds = med_pred_val
            med_hrisk = -torch.log(med_pred_val[:, 0])[0].detach().cpu().numpy() #torch.sum(-torch.log(med_pred_val), axis=1)[0].detach().cpu().numpy()
        else:
            risk_preds = torch.unsqueeze(risk_preds, dim=0)
            med_hrisk = risk_preds[0][0].detach().cpu().numpy()

        event = torch.tensor([event[0]]).to(self.dev)
        time = torch.tensor([time[0]]).to(self.dev)
        sap = torch.tensor([idsb[0]]).to(self.dev)

        self.running_risks_test = torch.cat((self.running_risks_test, risk_preds.detach()))
        self.running_events_test = torch.cat((self.running_events_test, event.long().data))
        self.running_periods_test = torch.cat((self.running_periods_test, time.data.float()))

        return [sap.cpu(), time.cpu(), event.cpu(), risk_preds.cpu(), med_hrisk, med_cls_0, med_cls_1]

    def on_test_start(self):
        # testing
        self.running_risks_test = torch.FloatTensor().to(self.dev)
        self.running_periods_test = torch.FloatTensor().to(self.dev)
        self.running_events_test = torch.FloatTensor().to(self.dev)
        self.id_sap, self.timeto, self.event, self.survprobs, self.hrisk, self.prob_0, self.prob_1 = [], [], [], [], [], [], []

    def on_test_batch_end(self, outputs, batch, batch_idx, dataloader_idx):
        # save probabilities dataframe
        self.id_sap.append(outputs[0])
        self.timeto.append(outputs[1])
        self.event.append(outputs[2])
        med_preds = outputs[3]
        self.survprobs.append(_convert_to_survival(med_preds))
        if outputs[4] is not None:
            self.hrisk.append(outputs[4])
        if outputs[5] is not None:
            self.prob_0.append(outputs[5])
            self.prob_1.append(outputs[6])

    def on_test_epoch_end(self):
        survpr = _predictions_to_surv_probs(self.running_risks_test.cpu(), self.intervals)
        periods = self.running_periods_test.cpu().numpy()
        events = self.running_events_test.cpu().numpy()
        ev = EvalSurv(survpr, periods, events, censor_surv='km')
        ci_test = ev.concordance_td()

        # IBS (Integrated brier score)
        time_grid = np.linspace(periods.min(), periods.max(), 100)
        # drop last times (25), since the metric becomes unstable
        time_grid = time_grid[:-25]
        ibs = ev.integrated_brier_score(time_grid)
        self.log_dict({'ci_test': torch.tensor(ci_test), 'ibs_test': torch.tensor(ibs)}, on_epoch=True)

        dicto = save_predictions_for_km(self.id_sap, self.timeto, self.event, self.survprobs)
        df = predictions_to_pandas(dicto)
        if self.loss_type == 'triple':
            df['haz_risk'] = self.hrisk
            df['probs_nopira'] = self.prob_0
            df['probs_pira'] = self.prob_1
        #elif self.loss_type == 'double':
        df['haz_risk'] = self.hrisk

        df.to_csv('./survival/%s/pred_%s.csv' % (self.hparams.opts.base_out, self.hparams.opts.o), index=False)

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x, _, _ = batch
        probs, _ = self.forward(x)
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
    #save_cfg_params(args, './survival/%s_hparams.yaml' % args.base_out)
    if pars.only_test is not None:
        print('\n ------------------------ Test set %s --------------------------' % pars.only_test)
        args.fold_base = pars.only_test
        #args.base_out = '%s_%s' % (args.base_out, os.path.basename(args.fold_base))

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
        """
        torch.manual_seed(0)
        np.random.seed(0)
        """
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
        #all_ = pd.concat([train_set, test_set, val_set]).reset_index(drop=True)

        # Callbacks
        early_stop_callback = EarlyStopping(monitor='val_loss', mode='min', patience=args.patience, verbose=True)
        tqdm_progress = MyTQDMProgressBar(args)  # by number of batches not epochs
        checkpoint = ModelCheckpoint(dirpath='./survival/', filename=args.o, monitor='val_loss', mode='min',
                                     every_n_epochs=args.val_step, save_on_train_epoch_end=False, verbose=True)
        logger = CSVLogger('./survival/', name=args.base_out, flush_logs_every_n_steps=int(args.bs * args.val_step))

        lr_monitor = LearningRateMonitor(logging_interval='epoch')
        # Training
        experiment = Trainer(logger=logger, enable_checkpointing=True, enable_progress_bar=True,  #
                             callbacks=[early_stop_callback, checkpoint, tqdm_progress, lr_monitor],  #
                             max_epochs=args.epochs, accelerator='gpu', devices=1, num_sanity_val_steps=0,
                             check_val_every_n_epoch=args.val_step)
        # create model
        if args.dims == 2:
            print('\n ------------ 2D Survival Probability Predictor ------------')
            if os.path.isfile('./survival/%s.ckpt' % args.o):
                path_model = './survival/%s.ckpt' % args.o
                print('\n ---- Model already trained.')

                network = SurvivalProb(args)
                model = network.load_from_checkpoint(path_model)

                # inference
                test_gen, _ = dataloader_2dax_inflig(args, test_set)
                print('\n ------------------------ Testing ... --------------------------')
                experiment.test(model, dataloaders=test_gen)
            else:
                network = SurvivalProb(args).to(args.device)
                #summary(network, (args.n_ch, ) + args.ps[:2])
                # Build dataloader
                print('\n ---------------- Building dataloaders ... ---------------------')
                train_gen = dataloader_2dax(args, train_set, use_da=True)
                val_gen = dataloader_2dax(args, val_set, use_da=False)
                print('\n ------------------------ Training ... -------------------------')
                experiment.fit(network, train_dataloaders=train_gen, val_dataloaders=val_gen)
                print('\n ------------------------ Testing ... --------------------------')
                # inference
                test_gen, _ = dataloader_2dax_inflig(args, test_set)
                experiment.test(dataloaders=test_gen, ckpt_path='best')

        else:
            print('\n ------------ 3D Survival Probability Predictor ------------')
            if os.path.isfile('./survival/%s.ckpt' % args.o):
                path_model = './survival/%s.ckpt' % args.o
                print('\n ---- Model already trained.')
                # load trained model
                network = SurvivalProb(args)
                model = network.load_from_checkpoint(path_model)

                # inference
                test_gen, _ = dataloader_timeto_inf(args, test_set)
                print('\n ------------------------ Testing ... --------------------------')
                experiment.test(model, dataloaders=test_gen)

            else:
                network = SurvivalProb(args).to(args.device)
                #summary(network, (args.n_ch, ) + args.ps)
                print('\n ---------------- Building dataloaders ... ---------------------')
                train_gen = dataloader_timeto(args, train_set, use_da=True)
                val_gen = dataloader_timeto(args, val_set, use_da=False)
                print('\n ------------------------ Training ... -------------------------')
                experiment.fit(network, train_dataloaders=train_gen, val_dataloaders=val_gen)
                print('\n ------------------------ Testing ... --------------------------')
                # inference
                test_gen, _ = dataloader_timeto_inf(args, test_set)
                experiment.test(dataloaders=test_gen, ckpt_path='best')
