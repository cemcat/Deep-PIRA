"""
Baseline MRI classifier
Have a 1st PIRA event at any time vs no PIRA up to last contact (with a FU time of at least 3 years)
Using same folds that Survival model (v5) without the 0s that do not agree with the above criteria
3D (from scratch) and 2D (pretrained weights from ImageNet) models

Llucia Coll - February 2023
"""
from torchsummary import summary
import torch.nn.functional
import numpy as np
import pandas as pd
from utils import parseargs, read_yaml, AttrDict, FocalLoss, EarlyStopping, tqdm, accuracy
from network import EncoderForLight, LightClassifier, LightClassification, Classifier2DPreTr
from dataset import dataloader_classifier_3d, dataloader_classifier_2d
import random
import sys
import warnings

warnings.filterwarnings("ignore", category=UserWarning)


class FoldClassification:
    def __init__(self, opts, network):
        self.network = network
        self.device = opts.device
        self.o = opts.o
        self.n_cls = opts.n_cls
        self.learning_rate = opts.lr
        self.max_fold = opts.n_folds
        self.n_epochs = opts.epochs
        self.criteria = FocalLoss(gamma=opts.gamma) # , weights=opts.weights
        self.patience = opts.patience
        self.dims = opts.dims
        self.add_clin = opts.add_clin

    def training(self, train_gen, valid_gen, num_fold):
        # Initialize training parameters
        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, self.network.parameters()),
                                     lr=self.learning_rate, betas=(0.5, 0.9), weight_decay=1e-5)
        lambda_sq = lambda epoch: (0.9 ** epoch)
        lr_decay = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda_sq)
        early_stopping = EarlyStopping(self.patience, verbose=False, scheduler=lr_decay)

        ttr = tqdm(range(self.n_epochs))
        for epoch in ttr:
            print('Trainig epoch %i' % epoch)

            loss, acc = self.train(train_gen, optimizer)

            avg_loss = np.mean(loss)
            avg_acc = np.mean(acc)
            if epoch > 3:
                val_loss, val_acc = self.validate(valid_gen)
                avg_vl_loss = np.mean(val_loss)
                avg_vl_acc = np.mean(val_acc)
                ttr.set_postfix(tr_loss=avg_loss, tr_acc=avg_acc, val_loss=avg_vl_loss, val_acc=avg_vl_acc)

                # test for early stopping
                early_stopping(avg_vl_loss, self.network, epoch, optimizer, avg_loss, self.o)
                if early_stopping.early_stop:
                    print('\n Patience Reached - Early Stopping Activated at epoch %s' % epoch)
                    if num_fold == self.max_fold:
                        sys.exit('End of experiment. Have a nice day!')
                    else:
                        break

                elif epoch == self.n_epochs:
                    print('Finished Training', flush=True)
                    print('Saving the model', flush=True)
                    # save model
                    torch.save(self.network.state_dict(), self.o)

    def train(self, data, optim):
        self.network.train()
        losses, accs = [], []

        for batch, inp in enumerate(tqdm(data)):
            optim.zero_grad()
            if self.add_clin:
                x, cls, age = inp
                age = age.type(torch.FloatTensor).to(self.device)
            else:
                x, cls = inp
            if self.dims == 2:
                x = torch.squeeze(x, dim=4)

            x = x.type(torch.FloatTensor).to(self.device)
            cls = cls.type(torch.LongTensor).to(self.device)

            if self.add_clin:
                pred = network(x, age)
            else:
                pred = network(x)

            loss = self.criteria(pred, cls)
            loss.backward()
            out_sqz = torch.argmax(torch.nn.functional.softmax(pred, 1), 1)
            accs.append(accuracy(out_sqz, cls).item())
            losses.append(loss.item())
            optim.step()

        return losses, accs

    def validate(self, data):
        self.network.eval()
        losses, accs = [], []
        with torch.no_grad():
            for batch, inp in enumerate(tqdm(data)):
                if self.add_clin:
                    x, cls, age = inp
                    age = age.type(torch.FloatTensor).to(self.device)
                else:
                    x, cls = inp

                if self.dims == 2:
                    x = torch.squeeze(x, dim=4)

                x = x.type(torch.FloatTensor).to(self.device)
                cls = cls.type(torch.LongTensor).to(self.device)

                if self.add_clin:
                    print('Not set hehe, will crash')
                else:
                    pred = network(x)

                loss = self.criteria(pred, cls)
                out_sqz = torch.argmax(torch.nn.functional.softmax(pred, 1), 1)
                accs.append(accuracy(out_sqz, cls).item())
                losses.append(loss.item())

        return losses, accs


if __name__ == '__main__':
    pars = parseargs()
    cfg = read_yaml(pars.cfg_file)
    opts = AttrDict(cfg)
    opts.ps = tuple(opts.ps)
    opts.center = tuple(opts.center)

    # x fold cross validation experiment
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
        # torch.use_deterministic_algorithms(True)  # Feature in development, we should comment it if things get funky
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
        opts.labels = [(t, e) for t, e in zip(all_.time.values.tolist(), all_.event.values.tolist())]

        if opts.dims == 3:
            print('\n ------------ 3D model ------------')
            # Create model
            encoder = EncoderForLight(opts.n_ch, opts.n_filters)
            classifier = LightClassifier(opts.n_cls, opts.n_filters * 8)
            network = LightClassification(encoder, classifier).to(opts.device)
            summary(network, (opts.n_ch, ) + opts.ps)

            print('\n ----------------- Building dataloaders ... -------------------')
            train_gen = dataloader_classifier_3d(opts, train_set, use_da=True)
            val_gen = dataloader_classifier_3d(opts, val_set)

        else:
            print('\n ------------ 2D model from axial view ------------')
            # create model
            network = Classifier2DPreTr(opts).to(opts.device)
            summary(network, (opts.n_ch,) + opts.ps[:2])

            print('\n ----------------- Building dataloaders ... -------------------')
            train_gen = dataloader_classifier_2d(opts, train_set, use_da=True)
            val_gen = dataloader_classifier_2d(opts, val_set)

        experiment = FoldClassification(opts, network)
        experiment.training(train_gen, val_gen, exp)
