import numpy as np
import nibabel as nib
from data_utils import PatchSetPad, ZipSet, ListSet, make_generator, DataSet2D, DataLoader, PatchSetPad2D, \
    get_augment_functions, PatchSetPad2DSlc


# basics
def normalize_data(im, quantile=(1, 99)):
    qmax = np.percentile(im, quantile[1])
    qmin = np.percentile(im, quantile[0])
    #im[im > qmax] = qmax
    #im[im < qmin] = qmin
    im_norm = 1 * (im - qmin) / (qmax - qmin)

    return im_norm


def noramalize_mean_sd(im, vars):
    im_norm = (im - vars[0]) / vars[1]
    return im_norm


# dataloader
def new_image(args, ims, idx):
    ch_im = []
    for i in range(args.n_ch):
        im = nib.load(ims.iloc[idx, i])
        im = nib.as_closest_canonical(im)
        im_dat = im.get_fdata().astype('float16')
        norm_im = normalize_data(im_dat)
        if args.norm:
            norm_im = noramalize_mean_sd(norm_im, args.norm[i])
        ch_im.append(norm_im)
    return np.array(ch_im), im.affine


def new_mask(file_path):
    im = nib.load(file_path)
    im = nib.as_closest_canonical(im)
    im_dat = im.get_fdata()
    im4d = np.expand_dims(im_dat, axis=0)
    return im4d


def load_data(args, data):
    ims, events, timesto, ids, age, affines = [], [], [], [], [], []
    for ii in range(len(data.iloc[:, 0])):
        ch, aff = new_image(args, data, ii)
        ims.append(ch)
        events.append(data.iloc[ii, 2])
        timesto.append(data.iloc[ii, 3])
        ids.append(data.iloc[ii, 4])
        age.append(float(data.iloc[ii, -2]))
        affines.append(aff)
    return ims, events, timesto, ids, age, affines


def load_data_ext(args, data):
    ims, events, timesto, ids, parcs, affines = [], [], [], [], [], []
    for ii in range(len(data.iloc[:, 0])):
        ch, aff = new_image(args, data, ii)
        ims.append(ch)
        events.append(data.iloc[ii, 2])
        timesto.append(data.iloc[ii, 3])
        ids.append(data.iloc[ii, 4])
        mask = new_mask(data.iloc[ii, -1])
        parcs.append(mask)
        affines.append(aff)
    return ims, events, timesto, ids, parcs, affines


def load_scan(csv_file, dtype='intensity'):
    ims = []
    for im in csv_file.iloc[:, 0]:
        img = nib.load(im)
        img = nib.as_closest_canonical(img)
        im_dat = img.get_fdata().astype('float16')
        if dtype == 'intensity':
            norm_im = normalize_data(im_dat)
        elif dtype == 'bin_mask':
            norm_im = im_dat
            norm_im[norm_im > 0] = 1
        else:
            norm_im = im_dat
        norm_im = np.expand_dims(norm_im, axis=0)
        ims.append(norm_im)

    return ims, img.affine


def dataloader_timeto(args, setdata, use_da=False):
    # load data
    ims, classes, timesto, ids, age, _ = load_data(args, setdata)
    # centers
    centers = [[args.center] for _ in ims]
    events = [[classes[i] for _ in range(0, len(ce))] for i, ce in enumerate(centers)]
    events = [j for i in events for j in i]
    times = [[timesto[i] for _ in range(len(ce))] for i, ce in enumerate(centers)]
    times = [j for i in times for j in i]
    ages = [[age[i] for _ in range(len(ce))] for i, ce in enumerate(centers)]
    ages = [j for i in ages for j in i]

    # patch set
    if use_da:
        da = get_augment_functions()
        scan_patch = PatchSetPad(ims, args.ps, normalize='none', sampling=None, centers=centers, transf_func=da)
    else:
        scan_patch = PatchSetPad(ims, args.ps, normalize='none', sampling=None, centers=centers)

    if args.add_clin:
        patch_set = ZipSet([scan_patch, ListSet(events), ListSet(times), ListSet(ids), ListSet(ages)])
    else:
        patch_set = ZipSet([scan_patch, ListSet(events), ListSet(times)]) #, ListSet(ids)])

    # make generator
    generator = make_generator(patch_set, batch_size=args.bs, shuffle=args.shuffle, drop_last=args.shuffle)

    return generator


def dataloader_timeto_inf(args, setdata):
    # load data
    ims, classes, timesto, ids, _, affines = load_data(args, setdata)
    # centers
    centers = [[args.center] for _ in ims]
    events = [[classes[i] for _ in range(0, len(ce))] for i, ce in enumerate(centers)]
    events = [j for i in events for j in i]
    times = [[timesto[i] for _ in range(len(ce))] for i, ce in enumerate(centers)]
    times = [j for i in times for j in i]

    # patch set
    scan_patch = PatchSetPad(ims, args.ps, normalize='none', sampling=None, centers=centers)

    patch_set = ZipSet([scan_patch, ListSet(events), ListSet(times), ListSet(ids)])

    # make generator
    generator = make_generator(patch_set, batch_size=1, shuffle=False, drop_last=False)

    return generator, affines


def dataloader_classifier_3d(args, setdata, use_da=False):
    # load data
    ims, classes, _, _, age = load_data(args, setdata)
    # centers
    centers = [[args.center] for _ in ims]
    events = [[classes[i] for _ in range(0, len(ce))] for i, ce in enumerate(centers)]
    events = [j for i in events for j in i]
    ages = [[age[i] for _ in range(len(ce))] for i, ce in enumerate(centers)]
    ages = [j for i in ages for j in i]

    # patch set
    if use_da:
        da = get_augment_functions()
        scan_patch = PatchSetPad(ims, args.ps, normalize='none', sampling=None, centers=centers, transf_func=da)
    else:
        scan_patch = PatchSetPad(ims, args.ps, normalize='none', sampling=None, centers=centers)
    if args.add_clin:
        patch_set = ZipSet([scan_patch, ListSet(events), ListSet(ages)])
    else:
        patch_set = ZipSet([scan_patch, ListSet(events)])

    # make generator
    generator = make_generator(patch_set, batch_size=args.bs, shuffle=args.shuffle, drop_last=args.shuffle)
    return generator


def load_data_2d(args, data, vview):
    ims, events, timesto, ids = [], [], [], []

    if vview == 'axial':
        for ii in range(len(data.iloc[:, 0])):
            fls, ts = new_image_2d(args, data, ii, vview)
            n_ptch = min([len(fls), len(ts)])
            chs = [np.array([fls[i], ts[i]]) for i in range(n_ptch)]
            ims.extend(chs)

            events.extend([data.iloc[ii, 2]] * n_ptch)
            timesto.extend([data.iloc[ii, 3]] * n_ptch)
            ids.extend([ii] * n_ptch)
    else:
        for ii in range(len(data.iloc[:, 0])):
            fls, ts = new_image_2d(args, data, ii, vview)
            n_ptch = min([len(fls), len(ts)])
            chs = [np.array([fls[i], ts[i]]) for i in range(n_ptch)]
            ims.extend(chs)

    return ims, events, timesto, ids


def new_image_2d(args, ims, idx, vview):
    ch_im = []
    for i in range(args.n_ch):
        im = nib.load(ims.iloc[idx, i])
        im = nib.as_closest_canonical(im)
        im_dat = im.get_fdata().astype('float16')
        norm_im = normalize_data(im_dat)
        sstep = args.step if ims.iloc[idx, 2] == 1 else args.step * 2
        if vview == 'axial':
            first, last = int(args.center[2] - args.slcs / 2), int(args.center[2] + args.slcs / 2)  # 50,130 // 19,171
            for ss in range(first, last, sstep):
                patch_2d = norm_im[:, :, ss]
                if not np.max(patch_2d) == 0:
                    ch_im.append(patch_2d)
        elif vview == 'sagittal':
            first, last = int(args.center[0] - args.slcs / 2), int(args.center[0] + args.slcs / 2)  # 60, 140 // 27, 171
            for ss in range(first, last, sstep):
                patch_2d = norm_im[ss, :, :]
                if not np.max(patch_2d) == 0:
                    ch_im.append(patch_2d)
        elif vview == 'coronal':
            first, last = int(args.center[1] - args.slcs / 2), int(args.center[1] + args.slcs / 2)  # 50, 170 // 25, 209
            for ss in range(first, last, sstep):
                patch_2d = norm_im[:, ss, :]
                if not np.max(patch_2d) == 0:
                    ch_im.append(patch_2d)
        if i == 0:
            flairs = ch_im
            ch_im = []
        else:
            t1s = ch_im

    return flairs, t1s


def dataset_2d_timeto(args, setdata, vview, view_center, ptch_view, use_da=False):
    # load data
    if vview == 'axial':
        ims, classes, timesto, ids = load_data_2d(args, setdata, vview)
        centers = [[view_center + (1,)] for _ in ims]
        events = [[classes[i] for _ in range(0, len(ce))] for i, ce in enumerate(centers)]
        events = [j for i in events for j in i]
        times = [[timesto[i] for _ in range(len(ce))] for i, ce in enumerate(centers)]
        times = [j for i in times for j in i]
    else:
        ims, _, _, _ = load_data_2d(args, setdata, vview)
        centers = [[view_center + (1,)] for _ in ims]
    # reformat for PatchSetPad (needs to be like for 3D)
    ims = [np.expand_dims(im, axis=-1) for im in ims]
    out_shape = ptch_view + (1,)

    if use_da:
        da = get_augment_functions()
        # patch set
        scan_patch = PatchSetPad(ims, out_shape, normalize='none', sampling=None, centers=centers, transf_func=da)
    else:
        scan_patch = PatchSetPad(ims, out_shape, normalize='none', sampling=None, centers=centers)
    if vview == 'axial':
        patch_set = ZipSet([scan_patch, ListSet(events), ListSet(times), ListSet(ids)])
    else:
        patch_set = scan_patch
    del ims
    # make generator
    # generator = make_generator(patch_set, batch_size=args.bs, shuffle=args.shuffle, drop_last=args.shuffle)

    return patch_set


def dataloader_2d_v2(args, setdata, use_da=False):
    # load 3D volume
    ims, classes, timesto, _, age = load_data(args, setdata)
    # list of centers depending on class (number of slices to create)
    centers, events, times, ages = [], [], [], []
    if use_da:
        da = get_augment_functions()
        for ii, cls in enumerate(classes):
            if cls == 1:
                centers.append([args.center for _ in range(int(args.slcs / args.step))])
                events.extend(cls for _ in range(int(args.slcs / args.step)))
                times.extend(timesto[ii] for _ in range(int(args.slcs / args.step)))
                ages.extend(age[ii] for _ in range(int(args.slcs / args.step)))
            else:
                centers.append([args.center for _ in range(int(args.slcs / args.cls_rate))])
                events.extend(cls for _ in range(int(args.slcs / args.cls_rate)))
                times.extend(timesto[ii] for _ in range(int(args.slcs / args.cls_rate)))
                ages.extend(age[ii] for _ in range(int(args.slcs / args.cls_rate)))

    else:
        da = get_augment_functions(prob=0.0)
        for cls, tims, ags in zip(classes, timesto, age):
            centers.append([args.center for _ in range(int(args.slcs / args.step))])
            events.extend(cls for _ in range(int(args.slcs / args.step)))
            times.extend(tims for _ in range(int(args.slcs / args.step)))
            ages.extend(ags for _ in range(int(args.slcs / args.step)))

    # patch_axial
    axial_shape = args.ps[:2] + (1,)
    axial_patch = PatchSetPad2D(ims, axial_shape, view='axial', normalize='none', sampling=None, centers=centers,
                                transf_func=da)
    # patch sagittal
    sag_shape = (1,) + args.ps[1:]
    sag_patch = PatchSetPad2D(ims, sag_shape, view='sagittal', normalize='none', sampling=None, centers=centers,
                              transf_func=da)
    # patch coronal
    cor_shape = (args.ps[0], 1, args.ps[-1])
    cor_patch = PatchSetPad2D(ims, cor_shape, view='coronal', normalize='none', sampling=None, centers=centers,
                              transf_func=da)

    if args.add_clin:
        patch_set = ZipSet([axial_patch, sag_patch, cor_patch, ListSet(events), ListSet(times), ListSet(ages)])
    else:
        patch_set = ZipSet([axial_patch, sag_patch, cor_patch, ListSet(events), ListSet(times)])

    generator = make_generator(patch_set, batch_size=args.bs, shuffle=args.shuffle, drop_last=args.shuffle)

    return generator


def dataloader_2dax(args, setdata, use_da=False, inference=False):
    # load 3D volume
    ims, classes, timesto, _, age, _ = load_data(args, setdata)
    # list of centers depending on class (number of slices to create)
    centers, events, times, ages = [], [], [], []
    if use_da:
        da = get_augment_functions()
        for ii, cls in enumerate(classes):
            if cls == 1:
                centers.append([args.center for _ in range(int(args.slcs / args.step))])
                events.extend(cls for _ in range(int(args.slcs / args.step)))
                times.extend(timesto[ii] for _ in range(int(args.slcs / args.step)))  # * 12
                ages.extend(age[ii] for _ in range(int(args.slcs / args.step)))

            else:
                centers.append([args.center for _ in range(int(args.slcs / args.cls_rate))])
                events.extend(cls for _ in range(int(args.slcs / args.cls_rate)))
                times.extend(timesto[ii] for _ in range(int(args.slcs / args.cls_rate))) # * 12
                ages.extend(age[ii] for _ in range(int(args.slcs / args.cls_rate)))

    else:
        da = get_augment_functions(prob=0.0)
        for cls, tims, ags in zip(classes, timesto, age):
            centers.append([args.center for _ in range(int(args.slcs / args.step))])
            events.extend(cls for _ in range(int(args.slcs / args.step)))
            times.extend(tims for _ in range(int(args.slcs / args.step))) # * 12
            ages.extend(ags for _ in range(int(args.slcs / args.step)))
    # patch_axial
    axial_shape = args.ps[:2] + (1,)
    patch = PatchSetPad2D(ims, axial_shape, view='axial', normalize='none', sampling=None, centers=centers,
                          transf_func=da)
    if args.add_clin:
        patch_set = ZipSet([patch, ListSet(events), ListSet(times), ListSet(ages)])
    else:
        patch_set = ZipSet([patch, ListSet(events), ListSet(times)])
    if inference:
        generator = make_generator(patch_set, batch_size=args.slcs, shuffle=False, drop_last=False)
    else:
        generator = make_generator(patch_set, batch_size=args.bs, shuffle=args.shuffle, drop_last=args.shuffle)

    return generator


def dataloader_2dax_inflig(args, setdata):
    ims, classes, timesto, ids, age, affs = load_data(args, setdata)
    centers, events, times, idss, ages, affines = [], [], [], [], [], []
    for ii, cls in enumerate(classes):
        centers.append([args.center for _ in range(int(args.slcs / args.step))])
        events.extend(cls for _ in range(int(args.slcs / args.step)))
        times.extend(timesto[ii] for _ in range(int(args.slcs / args.step))) # * 12
        idss.extend(ids[ii] for _ in range(int(args.slcs / args.step)))
        ages.extend(age[ii] for _ in range(int(args.slcs / args.step)))
        affines.extend(affs[ii] for _ in range(int(args.slcs / args.step)))

    axial_shape = args.ps[:2] + (1,)
    patch = PatchSetPad2D(ims, axial_shape, view='axial', normalize='none', sampling=None, centers=centers)
    if args.add_clin:
        patch_set = ZipSet([patch, ListSet(events), ListSet(times), ListSet(ages), ListSet(idss)])
    else:
        patch_set = ZipSet([patch, ListSet(events), ListSet(times), ListSet(idss)])
    generator = make_generator(patch_set, batch_size=int(args.slcs / args.step), shuffle=False, drop_last=False) #

    return generator, affines


def dataloader_2dax_inflig_maps(args, setdata, slc):
    ims, classes, timesto, ids, age, affs = load_data(args, setdata)
    """
    centers, events, times, idss, ages, affines = [], [], [], [], [], []
    
    for ii, cls in enumerate(classes):
        centers.append([args.center for _ in range(int(args.slcs / args.step))])
        events.extend(cls for _ in range(int(args.slcs / args.step)))
        times.extend(timesto[ii] for _ in range(int(args.slcs / args.step))) # * 12
        idss.extend(ids[ii] for _ in range(int(args.slcs / args.step)))
        ages.extend(age[ii] for _ in range(int(args.slcs / args.step)))
        affines.extend(affs[ii] for _ in range(int(args.slcs / args.step)))
    
    axial_shape = args.ps[:2] + (1,)
    patch = PatchSetPad2D(ims, axial_shape, view='axial', normalize='none', sampling=None, centers=centers)
    if args.add_clin:
        patch_set = ZipSet([patch, ListSet(events), ListSet(times), ListSet(ages), ListSet(idss)])
    else:
        patch_set = ZipSet([patch, ListSet(events), ListSet(times), ListSet(idss)])
    generator = make_generator(patch_set, batch_size=args.bs, shuffle=False, drop_last=False) #
    
    return generator, affines
    """
    axial_shape = args.ps[:2] + (1,)
    centers = [args.center[:2] + (slc, ) for _ in range(len(ims))]

    patch = PatchSetPad2DSlc(ims, axial_shape, normalize='none', sampling=None, centers=centers)
    patch_set = ZipSet([patch, ListSet(classes), ListSet(timesto), ListSet(ids)])
    generator = make_generator(patch_set, batch_size=args.bs, shuffle=False, drop_last=False)

    return generator, affs


def dataloader_2dax_maps_refs(args, setdata):
    ims, classes, timesto, ids, parcs, affs = load_data_ext(args, setdata)
    axial_shape = args.ps[:2] + (1,)
    centers, affines, idss = [], [], []
    for ii, cls in enumerate(classes):
        centers.append([args.center for _ in range(int(args.slcs / args.step))])
        idss.extend(ids[ii] for _ in range(int(args.slcs / args.step)))
        affines.extend(affs[ii] for _ in range(int(args.slcs / args.step)))

    patch = PatchSetPad2D(ims, axial_shape, normalize='none', sampling=None, centers=centers, view='axial')
    patch_parc = PatchSetPad2D(parcs, axial_shape, normalize='none', sampling=None, centers=centers, view='axial')

    patch_set = ZipSet([patch, patch_parc, ListSet(idss)])
    generator = make_generator(patch_set, batch_size=int(args.slcs / args.step), shuffle=False, drop_last=False)

    return generator, affs


def dataloader_2dax_save(args, setdata, dtype):
    ims, affine = load_scan(setdata, dtype)
    axial_shape = args.ps[:2] + (1,)
    centers = []
    for _ in enumerate(ims):
        centers.append([args.center for _ in range(int(args.slcs / args.step))])

    patch = PatchSetPad2D(ims, axial_shape, view='axial', normalize='none', sampling=None, centers=centers)

    generator = make_generator(patch, batch_size=args.slcs, shuffle=False, drop_last=False)

    return generator, affine


def dataloader_2d_timeto(args, datasets):
    dataset_a, dataset_s, dataset_c = datasets
    dataset = DataSet2D(dataset_a, dataset_s, dataset_c)
    generator = DataLoader(dataset, batch_size=args.bs, shuffle=args.shuffle, drop_last=args.shuffle, num_workers=4)

    return generator


def dataloader_2d_timeto_inf(args, datasets):
    dataset_a, dataset_s, dataset_c = datasets
    dataset = DataSet2D(dataset_a, dataset_s, dataset_c)
    generator = DataLoader(dataset, batch_size=args.bs, shuffle=False, drop_last=False, num_workers=4)

    return generator


def new_image_2d_inf(args, ims, idx, vview):
    ch_im = []
    for i in range(args.n_ch):
        im = nib.load(ims.iloc[idx, i])
        im = nib.as_closest_canonical(im)
        im_dat = im.get_fdata().astype('float16')
        norm_im = normalize_data(im_dat)
        sstep = args.step
        if vview == 'axial':
            first, last = int(args.center[2] - args.slcs / 2), int(args.center[2] + args.slcs / 2)  # 50,130 // 19,171
            for ss in range(first, last, sstep):
                patch_2d = norm_im[:, :, ss]
                if not np.max(patch_2d) == 0:
                    ch_im.append(patch_2d)
        elif vview == 'sagittal':
            first, last = int(args.center[0] - args.slcs / 2), int(args.center[0] + args.slcs / 2)  # 60, 140 // 27, 171
            for ss in range(first, last, sstep):
                patch_2d = norm_im[ss, :, :]
                if not np.max(patch_2d) == 0:
                    ch_im.append(patch_2d)
        elif vview == 'coronal':
            first, last = int(args.center[1] - args.slcs / 2), int(args.center[1] + args.slcs / 2)  # 50, 170 // 25, 209
            for ss in range(first, last, sstep):
                patch_2d = norm_im[:, ss, :]
                if not np.max(patch_2d) == 0:
                    ch_im.append(patch_2d)
        if i == 0:
            flairs = ch_im
            ch_im = []
        else:
            t1s = ch_im

    return flairs, t1s


def load_data_2d_inf(args, data, vview):
    ims, events, timesto, ids = [], [], [], []

    if vview == 'axial':
        for ii in range(len(data.iloc[:, 0])):
            fls, ts = new_image_2d_inf(args, data, ii, vview)
            n_ptch = min([len(fls), len(ts)])
            chs = [np.array([fls[i], ts[i]]) for i in range(n_ptch)]
            ims.extend(chs)

            events.extend([data.iloc[ii, 2]] * n_ptch)
            timesto.extend([data.iloc[ii, 3]] * n_ptch)
            ids.extend([ii] * n_ptch)
    else:
        for ii in range(len(data.iloc[:, 0])):
            fls, ts = new_image_2d_inf(args, data, ii, vview)
            n_ptch = min([len(fls), len(ts)])
            chs = [np.array([fls[i], ts[i]]) for i in range(n_ptch)]
            ims.extend(chs)

    return ims, events, timesto, ids


def dataset_2d_timeto_inf(args, setdata, vview, view_center, ptch_view):
    # load data
    if vview == 'axial':
        ims, classes, timesto, ids = load_data_2d_inf(args, setdata, vview)
        centers = [[view_center + (1,)] for _ in ims]
        events = [[classes[i] for _ in range(0, len(ce))] for i, ce in enumerate(centers)]
        events = [j for i in events for j in i]
        times = [[timesto[i] for _ in range(len(ce))] for i, ce in enumerate(centers)]
        times = [j for i in times for j in i]
    else:
        ims, _, _, _ = load_data_2d_inf(args, setdata, vview)
        centers = [[view_center + (1,)] for _ in ims]
    # reformat for PatchSetPad (needs to be like for 3D)
    ims = [np.expand_dims(im, axis=-1) for im in ims]
    out_shape = ptch_view + (1,)

    # patch set
    scan_patch = PatchSetPad(ims, out_shape, normalize='none', sampling=None, centers=centers)
    if vview == 'axial':
        patch_set = ZipSet([scan_patch, ListSet(events), ListSet(times), ListSet(ids)])
    else:
        patch_set = scan_patch

    return patch_set


def dataloader_classifier_2d(args, setdata, use_da=False):
    # load 3D volume
    ims, classes, _, _, age = load_data(args, setdata)
    # list of centers depending on class (numer of slices to create)
    centers, events, ages = [], [], []
    if use_da:
        da = get_augment_functions()
        for ii, cls in enumerate(classes):
            if cls == 1:
                centers.append([args.center for _ in range(int(args.slcs / args.step))])
                events.extend(cls for _ in range(int(args.slcs / args.step)))
                ages.extend(age[ii] for _ in range(int(args.slcs / args.step)))

            else:
                centers.append([args.center for _ in range(int(args.slcs / args.cls_rate))])
                events.extend(cls for _ in range(int(args.slcs / args.cls_rate)))
                ages.extend(age[ii] for _ in range(int(args.slcs / args.cls_rate)))

    else:
        da = get_augment_functions(prob=0.0)
        for cls, ags in zip(classes, age):
            centers.append([args.center for _ in range(int(args.slcs / args.step))])
            events.extend(cls for _ in range(int(args.slcs / args.step)))
            ages.extend(ags for _ in range(int(args.slcs / args.step)))
    # patch_axial
    axial_shape = args.ps[:2] + (1,)
    patch = PatchSetPad2D(ims, axial_shape, view='axial', normalize='none', sampling=None, centers=centers,
                          transf_func=da)
    if args.add_clin:
        patch_set = ZipSet([patch, ListSet(events),  ListSet(ages)])
    else:
        patch_set = ZipSet([patch, ListSet(events)])
    generator = make_generator(patch_set, batch_size=args.bs, shuffle=args.shuffle, drop_last=args.shuffle)

    return generator


if __name__ == '__main__':
    print('ei')