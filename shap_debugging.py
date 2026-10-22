import shap
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import pandas as pd
import torch
from utils import load_model, full_load_yaml
from dataset import dataloader_2dax_inflig_maps, dataloader_2dax_maps_refs
from survival_lightning import Predictor
import numpy as np
import nibabel as nib
import argparse
from captum.attr import ShapleyValueSampling, KernelShap
from skimage.segmentation import slic


def parseargs():
    parser = argparse.ArgumentParser(description='Interpretability time-to-event model')
    parser.add_argument('-base_experiment', required=True, type=str)
    parser.add_argument('-mode', default='shap', type=str, help='Available modes: shap (by pixel) or svs '
                                                                '(parcellation mask is used as feature_mask)')
    parser.add_argument('-nfolds', default=5, type=int, help='Number of folds to run on')

    return parser.parse_args()


def consecutive_range(mask):
    for i, value in enumerate(torch.unique(mask)):
        mask[mask == value] = i
    return mask


def save_map(args, array, aff, sub_idx):
    ch_ = array[0, :, :, :]
    oimg = nib.Nifti1Image(ch_, aff)
    oimgc = nib.as_closest_canonical(oimg)
    nib.save(oimgc, 'survival/%s/shap_maps/%i_%s.nii.gz' % (args.base_experiment, sub_idx, args.mode))


def compute_shap_byslc(args, data, model):
    args.bs = len(data)
    full_stack = np.zeros((args.bs, args.ps[0], args.ps[1], args.slcs))
    for i, slc in enumerate(range(75, 115)):
        gen, affines = dataloader_2dax_inflig_maps(args, data, slc)
        for x in gen:
            xa, _, _, _ = x
            x_a = torch.squeeze(xa, dim=4)
            x_a = x_a.type(torch.FloatTensor).to(opts.device)
            ee = shap.DeepExplainer(model, x_a)
            for j, ss in enumerate(range(x_a.shape[0])):
                sapx = torch.unsqueeze(x_a[ss, :, :, :], dim=0)
                shap_values = ee.shap_values(sapx)
                # reorient
                shap_numpy = np.expand_dims(np.moveaxis(shap_values, 1, -1)[:, :, :, 0], -1)
                #test_numpy = np.expand_dims(np.moveaxis(sapx.cpu().numpy(), 1, -1)[:, :, :, 0], -1)

                full_stack[j, :, :, i] = np.squeeze(shap_numpy, axis=-1)
    del gen, ee
    return full_stack, affines[0]


def compute_shap_byslc_unqref(opts, args, data, model):
    gen, affines = dataloader_2dax_maps_refs(opts, data)
    for bb, x in enumerate(gen):
        xa, parc, idd = x
        x_a = torch.squeeze(xa, dim=4)
        parc = torch.squeeze(parc, dim=4).to(opts.device)
        x_a = x_a.type(torch.FloatTensor).to(opts.device)
        case = np.zeros_like(x_a.cpu().numpy())
        for slc in range(x_a.shape[0]):
            xslc = torch.unsqueeze(x_a[slc], dim=0)
            norm_parc = consecutive_range(parc[slc])
            pslc = torch.unsqueeze(norm_parc, dim=0).type(torch.LongTensor).to(opts.device)
            pslc_2ch = torch.zeros_like(xslc)
            pslc_2ch[:, 0, :, :] = pslc
            pslc_2ch[:, 1, :, :] = pslc
            ee = shap.DeepExplainer(model, pslc_2ch)
            shap_values = ee.shap_values(xslc)
            case[slc, :, :, :] = shap_values
        # reorient
        case = np.moveaxis(case, 0, -1)
        save_map(args, case, affines[0], idd[0])


def compute_shapleyvalues_sampling(opts, args, data, model):
    gen, affines = dataloader_2dax_maps_refs(opts, data)
    if args.mode == 'svs':
        captum_shap = ShapleyValueSampling(model)
    elif args.mode == 'kernel':
        captum_shap = KernelShap(model)

    for bb, x in enumerate(gen):
        xa, parc, idd = x
        x_a = torch.squeeze(xa, dim=4)
        parc = torch.squeeze(parc, dim=4).to(opts.device)
        x_a = x_a.type(torch.FloatTensor).to(opts.device)
        case = np.zeros_like(x_a.cpu().numpy())
        for slc in range(x_a.shape[0]):
            xslc = torch.unsqueeze(x_a[slc], dim=0)
            norm_parc = consecutive_range(parc[slc])
            pslc = torch.unsqueeze(norm_parc, dim=0).type(torch.LongTensor).to(opts.device)
            svs = captum_shap.attribute(xslc, target=None, feature_mask=pslc)
            case[slc, :, :, :] = svs.cpu().numpy()
        # reorient
        case = np.moveaxis(case, 0, -1)
        save_map(args, case, affines[0], idd[0])


if __name__ == '__main__':
    pars = parseargs()
    opts = full_load_yaml('survival/%s/version_0/hparams.yaml' % pars.base_experiment)

    for ii in range(pars.nfolds): #, pars.nfolds+1):
        # get model and data to test
        model_file = 'survival/%s_%i.ckpt' % (opts.base_out, ii)
        print(model_file)
        data_path = '%s_%i.csv' % (opts.fold_base, ii)
        print(data_path)

        # load model
        network = Predictor(opts, False, classifier=False)
        model_to_test = load_model(model_file, network)

        # load data
        test_data = pd.read_csv(data_path)
        idxs = test_data.sap_vh.values.tolist()

        if pars.mode == 'shap':
            shap_maps, affine = compute_shap_byslc(opts, test_data, model_to_test)

            # save 3d image
            for sap in range(shap_maps.shape[0]):
                sap_3d = shap_maps[sap, :, :, :]
                oimg = nib.Nifti1Image(sap_3d, affine)
                oimgc = nib.as_closest_canonical(oimg)
                sub = idxs[sap]
                nib.save(oimgc, 'survival/%s/shap_maps/%i_%s.nii.gz' % (pars.base_experiment, sub, pars.mode))

        elif pars.mode == 'shap_v2':
            compute_shap_byslc_unqref(opts, pars, test_data, model_to_test)

        else:
            compute_shapleyvalues_sampling(opts, pars, test_data, model_to_test)
