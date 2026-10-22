import numpy as np
import torch
import argparse
import logging
from tqdm import tqdm
import sys
import torch.nn as nn
import yaml
from lifelines import KaplanMeierFitter
import pandas as pd
from pycox.evaluation import EvalSurv
from monai.losses import FocalLoss


# Basics
def parseargs():
    parser = argparse.ArgumentParser(description='Cross-validation time-to-event model')
    parser.add_argument('-cfg_file', required=True, type=str)
    parser.add_argument('-only_test', required=False, type=str, help='For only testing with different folds already '
                                                                     'trained lightning model')
    parser.add_argument('-slcs', required=False, type=int, help='For inference')
    parser.add_argument('-step', required=False, type=int, help='For inference')
    parser.add_argument('-bs', required=False, type=int, help='Batch size for inference')
    parser.add_argument('-n_folds', required=False, type=int, help='Number of folds to compute inference')
    parser.add_argument('-side', required=False, type=int, help='Performance of class 0/1/Both')
    parser.add_argument('-fold', required=False, type=str, help='Required for lr finder')
    parser.add_argument('-val_fold', required=False, type=str, help='Validation set for lr finder')
    return parser.parse_args()


def read_yaml(file_path):
    with open(file_path, 'r') as f:
        return yaml.safe_load(f)


def full_load_yaml(yaml_file):
    with open(yaml_file, 'r') as f:
        for i in range(2):
            _ = f.readline()
        data = yaml.full_load(f)
    opts = AttrDict(data)
    return opts


def save_cfg_params(args, out_file):
    with open(out_file, 'w') as file:
        yaml.dump(args, file)


class Logger:
    def __init__(self, name):
        logging.basicConfig(filename=name, level=logging.INFO)
        self.logger = logging.getLogger(name)
        self.history = {}

    def log_message(self, message):
        self.logger.info(message)

    def log_value(self, key, value, step):
        self.logger.info('%s: %.4f' % (key, value))

    def shutdown(self):
        logging.shutdown()


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super(AttrDict, self).__init__(*args, **kwargs)
        self.__dict__ = self


class EarlyStopping:
    # Early stops the training if the validation loss doesn't improve after a given patience
    def __init__(self, patience=5, verbose=False, scheduler=None):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.scheduler = scheduler

    def __call__(self, val_loss, model, epoch, optimizer, loss, PTH):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, epoch, optimizer, loss, PTH)
        elif score < self.best_score:  # <
            self.counter += 1
            #if self.counter in [3, 5]:  # round(self.patience / 3):
            print('Learning rate decay')
            self.scheduler.step()
            print('Early Stopping Counter: ', self.counter, '/', self.patience)
            if self.counter >= self.patience:
                self.early_stop = True

        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, epoch, optimizer, loss, PTH)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, epoch, optimizer, loss, path):
        # Saves the model when the validation loss decreases
        if self.verbose:
            print('Validation loss decreased: ', self.val_loss_min, ' --> ', val_loss, 'Saving model ...')

        # ckpoint = {'model': model, 'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict()}
        torch.save(model.state_dict(), path)


def load_model(path_model, modelclass, device='cuda'):
    model = modelclass
    model.load_state_dict(torch.load(path_model), strict=False)
    model.to(device)
    model.eval()

    return model


# Losses
class NegativeLogLikelihood(nn.Module):
    def __init__(self, device):
        super(NegativeLogLikelihood, self).__init__()
        self.L2_reg = 0.05
        self.reg = Regularization(order=2, weight_decay=self.L2_reg)
        self.device = device

    def forward(self, risk_pred, y, e, model):
        mask = torch.ones(y.shape[0], y.shape[0]).to(self.device)
        mask[(y.T - y) > 0] = 0
        log_loss = torch.exp(risk_pred) * mask
        log_loss = torch.sum(log_loss, dim=0) / torch.sum(mask, dim=0)
        log_loss = torch.log(log_loss).reshape(-1, 1)
        neg_log_loss = -torch.sum((risk_pred - log_loss) * e) / torch.sum(e)
        l2_loss = self.reg(model)
        loss = neg_log_loss + l2_loss
        return loss


class Regularization(object):
    def __init__(self, order, weight_decay):
        """ The initialization of Regularization class
        :param order: (int) norm order number
        :param weight_decay: (float) weight decay rate
        """
        super(Regularization, self).__init__()
        self.order = order
        self.weight_decay = weight_decay

    def __call__(self, model):
        """ Performs calculates regularization(self.order) loss for model.
        :param model: (torch.nn.Module object)
        :return reg_loss: (torch.Tensor) the regularization(self.order) loss
        """
        reg_loss = 0
        for name, w in model.named_parameters():
            if 'weight' in name:
                reg_loss = reg_loss + torch.norm(w, p=self.order)
        reg_loss = self.weight_decay * reg_loss
        return reg_loss


class Loss(torch.nn.Module):
    def __init__(self,  weights=None, type_loss='neg_log_like', gamma=None, reduce=None):
        super(Loss, self).__init__()
        self.type_loss = type_loss
        self.weights = weights
        # Only for focal loss
        if gamma is not None:
            assert gamma >= 0.0
            self.g = gamma
            #self.reduce_fns = {'mean': torch.mean, 'sum': torch.sum, 'none': lambda x: x}
            #assert reduce in self.reduce_fns.keys()
            #self.reduce = self.reduce_fns[reduce]

    def _convert_labels(self, time, event, breaks):
        """Convert event and time labels to label array.

        Each patient label array has dimensions number of intervals x 2:
            * First half is 1 if patient survived interval, 0 if not.
            * Second half is for non-censored times and is 1 for time interval
            in which event time falls and 0 for other intervals.
        """
        n_intervals = len(breaks) - 1
        timegap = breaks[1:] - breaks[:-1]
        breaks_midpoint = breaks[:-1] + 0.5 * timegap

        out = torch.zeros(len(time), n_intervals * 2)

        for i, (t, e) in enumerate(zip(time, event)):
            #t = torch.round(t * 365/12)  # From years to months

            if e:  # if not censored
                # survived time intervals where time >= upper limit
                out[i, 0:n_intervals] = 1.0 * (t >= breaks[1:])
                # if time is greater than end of last time interval, no
                # interval is marked
                if t < breaks[-1]:
                    # Mark first bin where survival time < upper break-point
                    idx = torch.nonzero(t < breaks[1:]).squeeze()
                    if idx.shape:  # t not in last interval
                        idx = idx[0]
                    """
                    if self.weights:
                        out[i, n_intervals + idx] = 1 * self.weights[0]
                    """
                    out[i, n_intervals + idx] = 1
            else:  # if censored
                # if lived more than half-way through interval, give credit for
                # surviving the interval
                out[i, 0:n_intervals] = 1.0 * (t >= breaks_midpoint)
                # if time is greater than end of last time interval, no
                # interval is marked
                """
                if self.weights:
                    if t < breaks[-1]:
                        # Mark first bin where survival time < upper break-point
                        idx = torch.nonzero(t < breaks[1:]).squeeze()
                        if idx.shape:  # t not in last interval
                            idx = idx[0]
                            out[i, n_intervals + idx] = self.weights[1]
                            
                """

        return out

    def _reduction(self, loss, reduction):
        if reduction == 'none':
            return loss
        elif reduction == 'mean':
            return loss.mean()
        elif reduction == 'sum':
            return loss.sum()
        raise ValueError(f'"reduction" must be "none", "mean" or "sum".')

    def _neg_log_likelihood(self, risk, label, break_list, event, reduction='mean'): # 'sum'
        n_intervals = len(break_list) - 1
        all_patients = 1. + label[:, 0:n_intervals] * (risk - 1.)
        noncensored = 1. - label[:, n_intervals:2 * n_intervals] * risk

        neg_log_like = -torch.log(
            torch.clamp(torch.cat((all_patients, noncensored), dim=1),
                        1e-07, None))
        if self.weights:
            for i in range(neg_log_like.shape[0]):
                neg_log_like[i] *= self.weights[event[i]]
        return self._reduction(neg_log_like, reduction)

    def focal_loss(self, risk, label, break_list, event, reduction='mean'):  # 'sum'
        n_intervals = len(break_list) - 1
        all_patients = 1. + label[:, 0:n_intervals] * (risk - 1.)
        noncensored = 1. - label[:, n_intervals:2 * n_intervals] * risk

        pt = torch.clamp(torch.cat((all_patients, noncensored), dim=1), 1e-07, None)
        pt_log = torch.log(pt)

        fl = -1.0 * torch.pow(torch.sub(1.0, pt), self.g) * pt_log

        if self.weights:
            for i in range(fl.shape[0]):
                fl[i] *= self.weights[event[i]]

        return self._reduction(fl, reduction)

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

    def partial_log_likelihood(self, logits, fail_indicator):
        '''
        fail_indicator: 1 if the sample fails, 0 if the sample is censored.
        logits: raw output from model
        ties: 'noties' or 'efron' or 'breslow'
        '''
        # pre-calculate cumsum
        #cumsum_y_pred = torch.cumsum(logits, 0)
        hazard_ratio = torch.exp(logits)
        cumsum_hazard_ratio = torch.cumsum(hazard_ratio, 0)

        log_risk = torch.log(cumsum_hazard_ratio)
        likelihood = logits - log_risk
        # dimension for E: np.array -> [None, 1]
        uncensored_likelihood = likelihood * fail_indicator
        logL = -torch.sum(uncensored_likelihood)

        # negative average log-likelihood
        observations = torch.sum(fail_indicator, 0)
        return 1.0 * logL / observations

    def forward(self, risk, times=None, events=None, breaks=None, device=None, risk_unq=None, pred_class=None):
        label_array = self._convert_labels(times, events, breaks).to(device)
        if self.type_loss == 'neg_log_like':
            loss = self._neg_log_likelihood(risk, label_array, breaks, events)
        elif self.type_loss == 'focal':
            loss = self.focal_loss(risk, label_array, breaks, events)
        elif self.type_loss == 'double':
            loss_probs = self._neg_log_likelihood(risk, label_array, breaks, events)
            loss_cph = self.cox_ph_loss(risk_unq, times, events) #self.partial_log_likelihood(risk_unq, events) #
            loss = loss_probs #* 15 + loss_cph * 0.1
        else:
            loss_probs = self._neg_log_likelihood(risk, label_array, breaks, events)
            loss_cph = self.cox_ph_loss(risk_unq, times, events)
            fl = FocalLoss(weights=[1, 2])
            ce = nn.CrossEntropyLoss(weight=torch.tensor([0.5, 1.5]).to(device))
            loss_class = fl(pred_class, events)
            #loss_class = fl(pred_class, events)
            loss = loss_probs * 15 + loss_cph * 0.1 + loss_class
        return loss


# Actions
class FoldExperiment:
    def __init__(self, opts, network):
        self.network = network
        self.device = opts.device
        self.o = opts.o
        self.learning_rate = opts.lr
        self.max_fold = opts.n_folds
        self.criteria = Loss(opts.weights, type_loss=opts.loss_type, gamma=opts.gamma)
        self.n_epochs = opts.epochs
        self.patience = opts.patience
        if opts.outvec == 'uniform':
            self.intervals = torch.arange(opts.start_point, opts.n_intervals, opts.int_step)
        elif opts.outvec == 'mix_from0':
            self.intervals = torch.cat((torch.arange(0, 6, 0.5), torch.arange(6, opts.max_cls, 1)), 0)
        else:
            durations = [t for t, _ in opts.labels]
            events = [e for _, e in opts.labels]
            self.intervals = torch.from_numpy(discretize_time_by_duration_quantiles(durations, events, n=opts.n_intervals))
        #self.logger_name = opts.log_name
        self.dims = opts.dims
        self.n_cls = opts.n_cls
        self.add_clin = opts.add_clin

    def training(self, train_gen, valid_gen, num_fold):
        """
            Trains a DeepSurv network on the provided training data and evaluates
                it on the validation data.
            Parameters:
                train_gen: train dataloader, containing
                    'x' : (n,c,h,w,d) array of scans (dtype = float32).
                    't' : (n) array of observed time events (dtype = float32).
                    'e' : (n) array of observed time indicators (dtype = int32).
                valid_gen: validation dataloader, containing
                    'x' : (n,c,h,w,d) array of scans
                    't' : (n) array of observed time events.
                    'e' : (n) array of observed time indicators.

                n_epochs: integer for the maximum number of epochs the network will
                    train for.
                patience: minimum number of epochs to train for. Once patience is
                    reached, looks at validation improvement to increase patience or
                    early stop.
            Returns:

            """

        # Initialize logger
        #logger = Logger(self.logger_name)
        # Initialize Training Parameters
        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, self.network.parameters()), lr=self.learning_rate, betas=(0.5, 0.999))
        #optimizer = torch.optim.Adadelta(filter(lambda p: p.requires_grad, self.network.parameters()), lr=self.learning_rate, rho=0.9)
        #lambda_sq = lambda epoch: (0.99 ** epoch)
        #lr_decay = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda_sq)
        lr_decay = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=1, T_mult=2, eta_min=1e-7)
        early_stopping = EarlyStopping(self.patience, verbose=False, scheduler=lr_decay)
        # Initialize Metrics
        #best_validation_loss = np.inf
        #best_params = None
        #best_params_idx = -1
        #start = time.time()
        ttr = tqdm(range(self.n_epochs))
        for epoch in ttr:
            print('Training epoch %i' % epoch)
            #logger.log_message('Training epoch %i:' % epoch)
            # Power-Learning Rate Decay
            lr = lr_decay.get_last_lr()[-1]
            #logger.log_value('lr', lr, epoch)
            if self.dims == 3:
                loss, risks, ci_train = self.train(train_gen, optimizer)
            elif self.dims == 2.5:
                loss, risks, ci_train = self.train2d(train_gen, optimizer)
            elif self.dims == 2:
                loss, risks, ci_train = self.train2dax(train_gen, optimizer)
            avg_loss = np.mean(loss)
            #ttr.set_postfix(tr_loss=avg_loss, tr_ci=ci_train)
            #logger.log_value('loss', avg_loss, epoch)
            #logger.log_value('c-index', ci_train, epoch)

            if epoch > 3:
                if self.dims == 3:
                    val_loss, val_risks, ci_val = self.validate(valid_gen)
                elif self.dims == 2.5:
                    val_loss, val_risks, ci_val = self.validate2d(valid_gen)
                elif self.dims == 2:
                    val_loss, val_risks, ci_val = self.validate2dax(valid_gen)
                avg_vl_loss = np.mean(val_loss)

                ttr.set_postfix(tr_loss=avg_loss, val_loss=avg_vl_loss, tr_ci=ci_train, val_ci=ci_val)
                #logger.log_value('val_loss', avg_vl_loss, epoch)
                #logger.log_value('c-index_val', ci_val, epoch)

                # test for early stopping
                early_stopping(avg_vl_loss, self.network, epoch, optimizer, avg_loss, self.o)
                if early_stopping.early_stop:
                    print('\n Patience Reached - Early Stopping Activated at epoch %s' % epoch)
                    """
                    logger.log_message('Finished Training with %d epochs in %0.2fs' % (
                       epoch + 1, time.time() - start))
                    logger.shutdown()
                    logger.history['best_valid_loss'] = best_validation_loss
                    logger.history['best_params'] = best_params
                    logger.history['best_params_idx'] = best_params_idx
                    """
                    if num_fold == self.max_fold:
                        sys.exit('End of experiment. Have a nice day!')
                    else:
                        break

                elif epoch == self.n_epochs:
                    print('Finished Training', flush=True)
                    print('Saving the model', flush=True)
                    # save model
                    torch.save(self.network.state_dict(), self.o)
                    """
                    logger.log_message('Finished Training with %d epochs in %0.2fs' % (
                        epoch + 1, time.time() - start))
                    logger.shutdown()
                    logger.history['best_valid_loss'] = best_validation_loss
                    logger.history['best_params'] = best_params
                    logger.history['best_params_idx'] = best_params_idx
                    """

    def train(self, data, optim):
        self.network.train()
        losses = []
        running_risks = torch.FloatTensor().to(self.device)
        running_periods = torch.FloatTensor().to(self.device)
        running_events = torch.LongTensor().to(self.device)
        labels, likelihoods, periods, ids = [], [], [], []

        for batch, inp in enumerate(tqdm(data)):

            if self.add_clin:
                x, e, t, idx, a = inp
                a = a.type(torch.FloatTensor).to(self.device)
            else:
                x, e, t, idx = inp
            x = x.type(torch.FloatTensor).to(self.device)
            e = e.type(torch.LongTensor).to(self.device)
            t = t.type(torch.FloatTensor).to(self.device)
            # forward
            if self.add_clin:
                risk_preds = self.network(x, a)
            else:
                risk_preds = self.network(x)
            intervals = self.intervals.type(torch.DoubleTensor).to(self.device)
            loss_negli = self.criteria(risk_preds, t, e, intervals, self.device)

            loss_negli.backward()
            optim.step()
            optim.zero_grad()
            losses.append(loss_negli.item())
            # keep for metrics
            #labels.append(e.to('cpu').detach().numpy().copy())
            likelihoods.append(loss_negli.item())
            #periods.append(t.to('cpu').detach().numpy().copy())
            ids.append(idx.to('cpu'))
            running_risks = torch.cat((running_risks, risk_preds.detach()))
            running_events = torch.cat((running_events, e.long().data))
            running_periods = torch.cat((running_periods, t.data.float()))

        # convert risk predictions to survival probabilities
        surv_probs = _predictions_to_surv_probs(running_risks, self.intervals) # 0.5
        # change device other variables
        periods = running_periods.cpu().numpy()
        events = running_events.cpu().numpy()
        # c-index by kaplan-meier (km)
        c_index = EvalSurv(surv_probs, periods, events, censor_surv='km').concordance_td()
        #df_ = pd.DataFrame({'idx': ids, 'label': labels, 'period': periods, 'risk_pred': risks})
        #c_index = concordance_index(df_ci.period.values, (-1) * df_ci.risk_pred.values, df_ci.label.values)

        return losses, running_risks, c_index

    def validate(self, data):
        self.network.eval()
        losses = []
        running_risks = torch.FloatTensor().to(self.device)
        running_periods = torch.FloatTensor().to(self.device)
        running_events = torch.LongTensor().to(self.device)
        likelihoods, ids = [], []
        with torch.no_grad():
            for batch, inp in enumerate(tqdm(data)):
                if self.add_clin:
                    x, e, t, idx, a = inp
                    a = a.type(torch.FloatTensor).to(self.device)
                else:
                    x, e, t, idx = inp
                x = x.type(torch.FloatTensor).to(self.device)
                e = e.type(torch.LongTensor).to(self.device)
                t = t.type(torch.FloatTensor).to(self.device)
                # forward
                if self.add_clin:
                    risk_preds = self.network(x, a)
                else:
                    risk_preds = self.network(x)

                intervals = self.intervals.type(torch.DoubleTensor).to(self.device)
                loss = self.criteria(risk_preds, t, e, intervals, self.device)
                
                losses.append(loss.item())
                
                # keep for metrics
                running_events = torch.cat((running_events, e.long().data))
                running_periods = torch.cat((running_periods, t.data.float()))
                likelihoods.append(loss.item())
                ids.append(idx.to('cpu'))
                running_risks = torch.cat((running_risks, risk_preds.detach()))
        # convert risk predictions to survival probabilities
        surv_probs = _predictions_to_surv_probs(running_risks, self.intervals) # 0.5
        # change device other variables
        periods = running_periods.cpu().numpy()
        events = running_events.cpu().numpy()
        # c-index by kaplan-meier (km)
        c_index = EvalSurv(surv_probs, periods, events, censor_surv='km').concordance_td()

        return losses, running_risks, c_index

    def train2d(self, data, optim):
        self.network.train()
        losses = []
        running_risks = torch.FloatTensor().to(self.device)
        running_periods = torch.FloatTensor().to(self.device)
        running_events = torch.LongTensor().to(self.device)
        labels, likelihoods, periods = [], [], []

        #data_ax, data_sag, data_cor = data
        #for xeti, xs, xc in zip(tqdm(data_ax), data_sag, data_cor):
        for x in tqdm(data):
            if self.add_clin:
                xa, xs, xc, e, t, a = x
                a = a.type(torch.FloatTensor).to(self.device)
            else:
                xa, xs, xc, e, t = x
            #xa, e, t = xeti
            x_a = torch.squeeze(xa, dim=4)
            x_s = torch.squeeze(xs, dim=2)
            x_c = torch.squeeze(xc, dim=3)
            x_all = [x_a.type(torch.FloatTensor).to(self.device),
                     x_s.type(torch.FloatTensor).to(self.device),
                     x_c.type(torch.FloatTensor).to(self.device)]

            e = e.type(torch.LongTensor).to(self.device)
            t = t.type(torch.FloatTensor).to(self.device)
            # forward
            if self.add_clin:
                risk_preds = self.network(x_all, clin=a)
            else:
                risk_preds = self.network(x_all)
            intervals = self.intervals.type(torch.DoubleTensor).to(self.device)
            loss_negli = self.criteria(risk_preds, t, e, intervals, self.device)

            loss_negli.backward()
            optim.step()
            optim.zero_grad()
            losses.append(loss_negli.item())
            # keep for metrics
            likelihoods.append(loss_negli.item())

            running_risks = torch.cat((running_risks, risk_preds.detach()))
            running_events = torch.cat((running_events, e.long().data))
            running_periods = torch.cat((running_periods, t.data.float()))

        # convert risk predictions to survival probabilities
        surv_probs = _predictions_to_surv_probs(running_risks, self.intervals) # 0.5
        # change device other variables
        periods = running_periods.cpu().numpy()
        events = running_events.cpu().numpy()
        # c-index by kaplan-meier (km)
        c_index = EvalSurv(surv_probs, periods, events, censor_surv='km').concordance_td()

        return losses, running_risks, c_index

    def validate2d(self, data):
        self.network.eval()
        losses = []
        running_risks = torch.FloatTensor().to(self.device)
        running_periods = torch.FloatTensor().to(self.device)
        running_events = torch.LongTensor().to(self.device)
        likelihoods = []
        with torch.no_grad():
            #data_ax, data_sag, data_cor = data
            #for xeti, xs, xc in zip(tqdm(data_ax), data_sag, data_cor):
            for x in tqdm(data):
                if self.add_clin:
                    xa, xs, xc, e, t, a = x
                    a = a.type(torch.FloatTensor).to(self.device)
                else:
                    xa, xs, xc, e, t = x
                # xa, e, t = xeti
                x_a = torch.squeeze(xa, dim=4)
                x_s = torch.squeeze(xs, dim=2)
                x_c = torch.squeeze(xc, dim=3)
                x_all = [x_a.type(torch.FloatTensor).to(self.device),
                         x_s.type(torch.FloatTensor).to(self.device),
                         x_c.type(torch.FloatTensor).to(self.device)]
                e = e.type(torch.LongTensor).to(self.device)
                t = t.type(torch.FloatTensor).to(self.device)
                # forward
                if self.add_clin:
                    risk_preds = self.network(x_all, clin=a)
                else:
                    risk_preds = self.network(x_all)

                intervals = self.intervals.type(torch.DoubleTensor).to(self.device)
                loss = self.criteria(risk_preds, t, e, intervals, self.device)

                losses.append(loss.item())

                # keep for metrics
                running_events = torch.cat((running_events, e.long().data))
                running_periods = torch.cat((running_periods, t.data.float()))
                likelihoods.append(loss.item())
                running_risks = torch.cat((running_risks, risk_preds.detach()))
        # convert risk predictions to survival probabilities
        surv_probs = _predictions_to_surv_probs(running_risks, self.intervals)  # 0.5
        # change device other variables
        periods = running_periods.cpu().numpy()
        events = running_events.cpu().numpy()
        # c-index by kaplan-meier (km)
        c_index = EvalSurv(surv_probs, periods, events, censor_surv='km').concordance_td()

        return losses, running_risks, c_index

    def train2dax(self, data, optim):
        self.network.train()
        losses = []
        running_risks = torch.FloatTensor().to(self.device)
        running_periods = torch.FloatTensor().to(self.device)
        running_events = torch.LongTensor().to(self.device)

        # data_ax, data_sag, data_cor = data
        # for xeti, xs, xc in zip(tqdm(data_ax), data_sag, data_cor):
        for x in tqdm(data):
            if self.add_clin:
                xa, e, t, age = x
                age = age.type(torch.FloatTensor).to(self.device)
            else:
                xa, e, t = x
            x_a = torch.squeeze(xa, dim=4).to(self.device)
            e = e.type(torch.LongTensor).to(self.device)
            t = t.type(torch.FloatTensor).to(self.device)
            # forward
            if self.add_clin:
                risk_preds = self.network(x_a, view='axial', clin=age)
            else:
                risk_preds = self.network(x_a, view='axial')
            intervals = self.intervals.type(torch.DoubleTensor).to(self.device)
            loss_negli = self.criteria(risk_preds, t, e, intervals, self.device)

            loss_negli.backward()
            optim.step()
            optim.zero_grad()
            losses.append(loss_negli.item())

            running_risks = torch.cat((running_risks, risk_preds.detach()))
            running_events = torch.cat((running_events, e.long().data))
            running_periods = torch.cat((running_periods, t.data.float()))

        # convert risk predictions to survival probabilities
        surv_probs = _predictions_to_surv_probs(running_risks, self.intervals)  # 0.5
        # change device other variables
        periods = running_periods.cpu().numpy()
        events = running_events.cpu().numpy()
        # c-index by kaplan-meier (km)
        c_index = EvalSurv(surv_probs, periods, events, censor_surv='km').concordance_td()

        return losses, running_risks, c_index

    def validate2dax(self, data):
        self.network.eval()
        losses = []
        running_risks = torch.FloatTensor().to(self.device)
        running_periods = torch.FloatTensor().to(self.device)
        running_events = torch.LongTensor().to(self.device)

        with torch.no_grad():
            #data_ax, data_sag, data_cor = data
            #for xeti, xs, xc in zip(tqdm(data_ax), data_sag, data_cor):
            for x in tqdm(data):
                if self.add_clin:
                    xa, e, t, age = x
                    age = age.type(torch.FloatTensor).to(self.device)
                else:
                    xa, e, t = x
                x_a = torch.squeeze(xa, dim=4).to(self.device)

                e = e.type(torch.LongTensor).to(self.device)
                t = t.type(torch.FloatTensor).to(self.device)
                # forward
                if self.add_clin:
                    risk_preds = self.network(x_a, view='axial', clin=age)
                else:
                    risk_preds = self.network(x_a, view='axial')

                intervals = self.intervals.type(torch.DoubleTensor).to(self.device)
                loss = self.criteria(risk_preds, t, e, intervals, self.device)

                losses.append(loss.item())

                # keep for metrics
                running_events = torch.cat((running_events, e.long().data))
                running_periods = torch.cat((running_periods, t.data.float()))
                running_risks = torch.cat((running_risks, risk_preds.detach()))
        # convert risk predictions to survival probabilities
        surv_probs = _predictions_to_surv_probs(running_risks, self.intervals)  # 0.5
        # change device other variables
        periods = running_periods.cpu().numpy()
        events = running_events.cpu().numpy()
        # c-index by kaplan-meier (km)
        c_index = EvalSurv(surv_probs, periods, events, censor_surv='km').concordance_td()

        return losses, running_risks, c_index


# Metrics
def accuracy(output, target):
    """Accuracy. Output and target must contain integer labels."""
    output, target, was_numpy = _convert_to_torch(output, target)
    result = torch.mean(torch.eq(output, target).float())
    return _convert_to_scalar(result, was_numpy)


def _convert_to_scalar(result, was_numpy):
    if was_numpy:
        if isinstance(result, torch.Tensor):
            result = result.detach().cpu().numpy().item()
    return result


def _convert_to_torch(output, target):
    was_numpy = False
    if isinstance(output, np.ndarray):
        output = torch.from_numpy(output)
        was_numpy = True
    if isinstance(target, np.ndarray):
        target = torch.from_numpy(target)
        was_numpy = True
    return output, target, was_numpy


def _predictions_to_surv_probs(preds, time_points):
    #act_preds = torch.sigmoid_(preds)
    # Convert to survival probabilities
    surv_probs = torch.cumprod(preds, 1)
    #prediction_year = None
    #df = np.interp(
    #    prediction_year * 365, time_points,
    #    # Add probability 1.0 at t0 to match number of intervals
    #    torch.cat((torch.tensor([1]).float(), surv_probs)))

    # Add probability 1.0 at t0 to match number of intervals
    ones = torch.ones((surv_probs.shape[0], 1))
    surv_probs = torch.cat((ones, surv_probs.cpu()), dim=1)
    df = pd.DataFrame(torch.transpose(surv_probs, 0, 1).numpy())

    # Replace automatic index by time points
    df.insert(0, 'time', time_points) # [1:]
    df = df.set_index('time')

    return df


class WeightedFocalLoss(nn.Module):
    def __init__(self, alpha=.25, gamma=2):
        super(WeightedFocalLoss, self).__init__()
        self.alpha = torch.tensor([alpha, 1-alpha]).cuda()  # [alpha, 1-alpha] [1., 1 - alpha]
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        at = self.alpha.gather(0, targets.data.view(-1))
        pt = torch.exp(-ce_loss)
        F_loss = at * (1 - pt) ** self.gamma * ce_loss
        return F_loss.mean()


class FocalLoss(nn.Module):
    """Focal loss for multi-class segmentation [Lin2017]_.

    This loss is a difficulty weighted version of the crossentropy loss where more accurate predictions
    have a diminished loss output.

    :param gamma: the *focusing* parameter (where :math:`\\gamma > 0`). A higher gamma will give less weight to confidently
        predicted samples.
    :param list weights: channel-wise weights to multiply before reducing the output.

    .. rubric:: Usage

    :param output: tensor with dimensions :math:`(\\text{BS}, \\text{CH}, \\ast)` containing the output **logits** of the network.
        :math:`\\text{BS}` is the batch size, :math:`\\text{CH}` the number of channels and :math:`\\ast` can be any
        number of additional dimensions with any size.
    :param target: tensor with dimensions :math:`(\\text{BS}, \\ast)` (of type long) containing integer label targets.
    :param reduce: one of ``'none'``, ``'mean'``, ``'sum'`` (default: ``'mean'``)

    .. rubric:: References

    .. [Lin2017] Lin, Tsung-Yi, et al. "Focal loss for dense object detection." Proceedings of the IEEE international conference on computer vision. 2017. (https://arxiv.org/abs/1708.02002)
    """

    def __init__(self, gamma=2.0, weights=None, reduce='mean'):
        super().__init__()
        assert gamma >= 0.0
        self.g = gamma
        self.w = weights

        self.reduce_fns = {'mean': torch.mean, 'sum': torch.sum, 'none': lambda x: x}
        assert reduce in self.reduce_fns.keys()
        self.reduce = self.reduce_fns[reduce]

    def forward(self, output, target, reduce=None):
        pt_mask = torch.stack([target == l for l in torch.arange(output.size(1))], dim=1).float()
        pt_softmax = nn.functional.softmax(output, dim=1) * pt_mask # torch.sum( , dim=1)
        pt_log_softmax = torch.nn.functional.log_softmax(output, dim=1) * pt_mask # torch.sum( , dim=1)
        fl = -1.0 * torch.pow(torch.sub(1.0, pt_softmax), self.g) * pt_log_softmax

        if self.w is not None:
            w_mask = torch.stack([self.w[n] * pt_mask[:, l, ...] for n, l in enumerate(torch.arange(pt_mask.size(1)))],
                                 dim=1)
            fl *= w_mask

        if reduce is not None:
            assert reduce in self.reduce_fns.keys()
            self.reduce = self.reduce_fns[reduce]
        return self.reduce(fl)


def discretize_time_by_duration_quantiles(t, e, n):
    """Discretize time by equidistant survival probabilities.
    Based on the distribution of the event times. Estimate the survival
    function using the Kaplan-Meier estimator and make a grid of equidistant
    estimates (corresponding to quantiles of the input times). The result is a
    grid with cuts determined by event density.
    Proposed in Kvamme and Borgan, 2019 (arXiv:1910.06724).
    Parameters
    ----------
    t: list
        Patient times in the dataset.
    e: list
        Patient events in the dataset.
    n: int
        Number of intervals.
    Returns
    -------
    Time interval cuts (as numpy array).
    """
    kmf = KaplanMeierFitter()
    kmf.fit(durations=t, event_observed=e)
    km_estimates = kmf.survival_function_.values[:, 0]
    km_times = kmf.survival_function_.index.values
    s_cuts = np.linspace(km_estimates.min(), km_estimates.max(), n)
    cuts_idx = np.searchsorted(km_estimates[::-1], s_cuts)[::-1]
    cuts = km_times[::-1][cuts_idx]
    cuts = np.unique(cuts)
    cuts[0] = 0
    # Convert from years to days
    #cuts *= 365

    return cuts


def predictions_to_pandas(data):
    predictions = np.stack([x[0] for x in data['patient_data'].values()])

    # Add prediction 1 at time 0 (patients still alive)
    ones = np.ones((predictions.shape[0], 1))
    predictions = np.concatenate((ones, predictions), axis=1)

    predictions = pd.DataFrame(predictions, columns=[str(i) for i in range(predictions.shape[-1])])
    predictions['time'] = [x[1].detach().numpy()[0] for x in data['patient_data'].values()]
    predictions['event'] = [x[2].detach().numpy()[0] for x in data['patient_data'].values()]
    saps_keys = list(data['patient_data'].keys())
    saps_ = [ss.detach().numpy()[0] for ss in saps_keys]
    predictions['sap_vh'] = saps_

    return predictions


def save_predictions_for_km(pids, times, events, probabilities):
    result = {}
    result['patient_data'] = {}
    for i, pid in enumerate(pids):
        result['patient_data'][pid] = (probabilities[i], times[i], events[i])
    return result


def _convert_to_survival(conditional_probabilities):
    return np.cumprod(conditional_probabilities)


if __name__ == '__main__':
    print('ei')