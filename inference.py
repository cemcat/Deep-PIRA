import numpy as np
import pandas as pd
import torch
from utils import load_model, read_yaml, AttrDict, _predictions_to_surv_probs, parseargs
from dataset import dataset_2d_timeto_inf, dataloader_2d_timeto_inf
from network import TimeTo2D
from pycox.evaluation import EvalSurv
import os
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test


def _convert_to_survival(conditional_probabilities):
    return np.cumprod(conditional_probabilities)


def save_predictions_for_km(pids, times, events, probabilities):
    result = {}
    result['patient_data'] = {}
    for i, pid in enumerate(pids):
        result['patient_data'][pid] = (probabilities[i], times[i], events[i])
    return result


def predictions_to_pandas(data):
    predictions = np.stack([x[0] for x in data['patient_data'].values()])

    # Add prediction 1 at time 0 (patients still alive)
    ones = np.ones((predictions.shape[0], 1))
    predictions = np.concatenate((ones, predictions), axis=1)

    predictions = pd.DataFrame(predictions, columns=[str(i) for i in range(predictions.shape[-1])])
    predictions['time'] = [x[1].detach().numpy()[0] for x in data['patient_data'].values()]
    predictions['event'] = [x[2].detach().numpy()[0] for x in data['patient_data'].values()]

    return predictions


def run_inference(opts, num_pths, side=None):
    cis, ibss = [], []
    survival_probs = []
    idxs, times, events_r = [], [], []
    for ii in range(num_pths):
        # get model and data to test
        model = '%s_%i' % (opts.base_out, ii)
        print(model)
        data_path = '%s_%i.csv' % (opts.fold_base, ii)
        print(data_path)

        # load model
        network = TimeTo2D(opts)
        model_to_test = load_model(model, network)

        # load data
        test_data = pd.read_csv(data_path)
        if side == 0:
            print('Only evaluating 0s')
            test_data = test_data[test_data.event == 0].reset_index(drop=True)
        elif side == 1:
            print('Only evaluating 1s')
            test_data = test_data[test_data.event == 1].reset_index(drop=True)

        data_ax = dataset_2d_timeto_inf(opts, test_data, 'axial', opts.center[:2], opts.ps[:2])
        data_sag = dataset_2d_timeto_inf(opts, test_data, 'sagittal', opts.center[1:], opts.ps[1:])
        data_cor = dataset_2d_timeto_inf(opts, test_data, 'coronal', (opts.center[0], opts.center[-1]),
                                         (opts.ps[0], opts.ps[-1]))
        test_dset = [data_ax, data_sag, data_cor]
        test_gen = dataloader_2d_timeto_inf(opts, test_dset)
        # predict
        running_risks = torch.FloatTensor().to(opts.device)
        running_periods = torch.FloatTensor().to(opts.device)
        running_events = torch.LongTensor().to(opts.device)
        with torch.no_grad():
            for x in test_gen:
                xeti, xs, xc = x
                xa, e, t, idx = xeti
                x_a = torch.squeeze(xa, dim=4)
                x_s = torch.squeeze(xs, dim=4)
                x_c = torch.squeeze(xc, dim=4)
                x_all = [x_a.type(torch.FloatTensor).to(opts.device),
                         x_s.type(torch.FloatTensor).to(opts.device),
                         x_c.type(torch.FloatTensor).to(opts.device)]
                e = torch.tensor([e[0]]).type(torch.LongTensor).to(opts.device)
                t = torch.tensor([t[0]]).type(torch.FloatTensor).to(opts.device)

                # forward
                pred = model_to_test(x_all)
                med_pred = torch.median(pred, dim=0)
                med_pred_val = torch.unsqueeze(med_pred[0], dim=0)
                running_risks = torch.cat((running_risks, med_pred_val.detach()))
                running_events = torch.cat((running_events, e.long().data))
                running_periods = torch.cat((running_periods, t.data.float()))

                # save results
                idxs.append(idx.cpu().detach())
                survprobs = _convert_to_survival(med_pred_val.cpu())
                survival_probs.append(survprobs.numpy())
                times.append(t.cpu().detach())
                events_r.append(e.cpu().detach())

        # metrics
        # convert risk predictions to survival probabilities
        surv_probs = _predictions_to_surv_probs(running_risks, torch.arange(0.5, 14, 1))
        # change device other variables
        periods = running_periods.cpu().numpy()
        events = running_events.cpu().numpy()
        ev = EvalSurv(surv_probs, periods, events, censor_surv='km')
        # c-index by kaplan-meier (km)
        if not side == 0:
            c_index_td = ev.concordance_td()
            print('Fold %i c-index td: %.4f' % (ii, c_index_td))
            cis.append(c_index_td)
        else:
            cis = 'Not possible'
        # IBS (Integrated brier score)
        time_grid = np.linspace(periods.min(), periods.max(), 100)
        # drop last times (25), since the metric becomes unstable
        time_grid = time_grid[:-25]
        ibs = ev.integrated_brier_score(time_grid)
        print('Fold %i IBS: %.4f' % (ii, ibs))
        ibss.append(ibs)

    dicto = save_predictions_for_km(idxs, times, events_r, survival_probs)
    df_pred = predictions_to_pandas(dicto)

    print('-------------------- Final results --------------------')
    print('Survival Model : %s' % os.path.basename(model))
    if not side == 0:
        print('c-index td avg: %f' % np.mean(cis))
        print('std: %f' % np.std(cis))
    else:
        print(cis)
    print('IBS (mean, SD): %f , %f' % (np.mean(ibss), np.std(ibss)))

    return cis, df_pred


if __name__ == '__main__':
    # reproducibility and determinism
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Set configuration
    pars = parseargs()
    cfg = read_yaml(pars.cfg_file)
    opts = AttrDict(cfg)
    opts.ps = tuple(opts.ps)
    opts.center = tuple(opts.center)
    opts.bs = pars.bs
    opts.step = pars.step
    opts.slcs = pars.slcs
    opts.n_folds = pars.n_folds
    opts.side = pars.side

    _, df = run_inference(opts, opts.n_folds, opts.side)
