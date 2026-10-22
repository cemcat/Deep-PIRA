import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import medicalnet


# MLP (Multi-Layer Perceptron --> Fully connected neural network) for the clinical data models
class MLPNet(nn.Module):
    def __init__(self, n_inp, n_features=32, n_out=2):
        super(MLPNet).__init__()

        self.fc1 = nn.Sequential(nn.Linear(in_features=n_inp, out_features=n_features),
                                 nn.ReLU(),
                                 nn.Dropout(0.1))
        self.fc2 = nn.Sequential(nn.Linear(in_features=n_features, out_features=n_features),
                                 nn.ReLU(),
                                 nn.Dropout(0.1))
        self.out = nn.Linear(in_features=n_features, out_features=n_out)

    def forward(self, vars):
        x = self.fc1(vars)
        x = self.fc2(x)
        o = self.out(x)

        return o


class EncoderForLight(nn.Module):
    def __init__(self, in_ch, base_filters, ndims=3):
        super().__init__()
        self.first_conv = nn.Conv3d(in_ch, base_filters, kernel_size=7, stride=2)
        self.enc_res1 = ResCoreElement(base_filters, base_filters, ndims=ndims)
        self.enc_res2 = ResCoreElement(1 * base_filters, 2 * base_filters, ndims=ndims)
        self.enc_res22 = ResCoreElement(2 * base_filters, 2 * base_filters, ndims=ndims)
        self.enc_res3 = ResCoreElement(2 * base_filters, 4 * base_filters, ndims=ndims)
        self.enc_res33 = ResCoreElement(4 * base_filters, 4 * base_filters, ndims=ndims)
        self.enc_res4 = ResCoreElement(4 * base_filters, 8 * base_filters, ndims=ndims)
        self.enc_res44 = ResCoreElement(8 * base_filters, 8 * base_filters, ndims=ndims)

        self.pool1 = nn.MaxPool2d(2) if ndims == 2 else nn.MaxPool3d(2)
        self.pool2 = nn.MaxPool2d(2) if ndims == 2 else nn.MaxPool3d(2)
        self.pool3 = nn.MaxPool2d(2) if ndims == 2 else nn.MaxPool3d(2)
        self.gap = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.n_features = self.enc_res4.conv2.out_channels

    def forward(self, x):
        x1 = self.first_conv(x)
        x1 = self.enc_res1(x1)
        x1 = self.enc_res1(x1)
        x = self.pool1(x1)
        x2 = self.enc_res2(x)
        x2 = self.enc_res22(x2)
        x = self.pool2(x2)
        x3 = self.enc_res3(x)
        x3 = self.enc_res33(x3)
        x = self.pool3(x3)
        x4 = self.enc_res4(x)
        x = self.gap(x4)

        return x


class ResCoreElement(nn.Module):
    """
    Residual Core element used inside the NN. Control the number of filters
    and normalization.
    """

    def __init__(self,
                 input_size,
                 num_filters,
                 ndims=3):
        super(ResCoreElement, self).__init__()
        conv = nn.Conv2d if ndims == 2 else nn.Conv3d
        norm = nn.BatchNorm2d if ndims == 2 else nn.BatchNorm3d
        self.conv1 = conv(input_size,
                          num_filters,
                          kernel_size=3,
                          padding=1)
        self.conv2 = conv(input_size,
                          num_filters,
                          kernel_size=1,  # 1 3
                          padding=0)  # 0 1
        self.bn_add = norm(num_filters) if ndims == 2 else norm(num_filters)  # norm(2, num_filters)

    def forward(self, x):
        """

        """
        x_1 = self.conv1(x)
        x_2 = self.conv2(x)
        x_sum = self.bn_add(x_1 + x_2)  # if self.use_bn is True else x_1 + x_2
        return F.leaky_relu_(x_sum)


class LightClassifier(nn.Module):
    """
    Convolutional layers for classification
    """

    def __init__(self, o_ch, k_filters, activation=False):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv3d(in_channels=k_filters, out_channels=int(k_filters / 4), kernel_size=1,
                                             stride=1), nn.ReLU())
        self.conv2 = nn.Sequential(
            nn.Conv3d(in_channels=int(k_filters / 4), out_channels=int(k_filters / 8), kernel_size=1,
                      stride=1), nn.ReLU())
        self.conv3 = nn.Conv3d(in_channels=int(k_filters / 8), out_channels=o_ch, kernel_size=1, stride=1)

        self.activation = activation

    def forward(self, x):
        c1 = self.conv1(x)
        c2 = self.conv2(c1)
        o = self.conv3(c2)
        if self.activation:
            act = nn.Softmax()
            o = act(o)
        else:
            o = torch.squeeze(o)
        return o


class LightClassification(nn.Module):
    def __init__(self, encoder, classifier):
        super().__init__()
        self.enc = encoder
        self.clsf = classifier

    def forward(self, x):
        ls_gap = self.enc(x)
        pred = self.clsf(ls_gap)

        return pred


class RiskPrediction3D(nn.Module):
    def __init__(self, o_ch, k_filters):
        super().__init__()
        self.conv = nn.Sequential(nn.Linear(in_features=int(k_filters * 8), out_features=o_ch),
                                  nn.Sigmoid()) # 2 # * 8 (k_filters * 2 if reducing 1 layer of the model)

    def forward(self, x):
        flat = x.view(x.size(0), -1)
        risk = self.conv(flat)

        return risk


class RiskPrediction(nn.Module):
    def __init__(self, o_ch, k_filters):
        super().__init__()
        self.conv = nn.Sequential(nn.Linear(in_features=int(k_filters), out_features=o_ch),
                                  nn.Sigmoid())  # * 8 (k_filters * 2 if reducing 1 layer of the model)

    def forward(self, x):
        flat = x.view(x.size(0), -1)
        risk = self.conv(flat)

        return risk


class LSFeatures(nn.Module):
    def __init__(self, k_filters, add_clin):
        super(LSFeatures, self).__init__()
        self.add_clin = add_clin
        if add_clin:
            in_ch_ = k_filters * 8 + 1
        else:
            in_ch_ = k_filters * 8
        self.conv1 = nn.Sequential(nn.Conv3d(in_channels=in_ch_, out_channels=int(k_filters * 4), kernel_size=1,
                                             stride=1), nn.ReLU()) #
        self.conv2 = nn.Sequential(
            nn.Conv3d(in_channels=int(k_filters * 4), out_channels=in_ch_, kernel_size=1,
                      stride=1), nn.ReLU()) # int(k_filters * 2)

    def forward(self, x, clin=None):
        if self.add_clin:
            clin = torch.unsqueeze(torch.unsqueeze(torch.unsqueeze(torch.unsqueeze(clin, 1), 2), 3), 4)
            x = torch.cat([x, clin], dim=1)
        c1 = self.conv1(x)
        ls_vec = self.conv2(c1)

        return ls_vec


class TimeToPredictor(nn.Module):
    def __init__(self, opts, encoder, predictor):
        super().__init__()
        self.enc = encoder
        self.add_clin = opts.add_clin
        if opts.arch == 'resnet':
            self.fc = LSFeatures(k_filters=opts.n_filters, add_clin=self.add_clin)
        elif opts.arch == 'myeffi':
            self.fc = LSFeatures(k_filters=160, add_clin=self.add_clin)
        self.pred = predictor

    def forward(self, x, clin=None):
        ls_gap = self.enc(x)
        if self.add_clin:
            ls_fcs = self.fc(ls_gap, clin)
        #else:
            #ls_fcs = self.fc(ls_gap)
        pred = self.pred(ls_gap) #ls_fcs)

        return pred


class ResNetPre2D(nn.Module):
    def __init__(self, opts):
        super(ResNetPre2D, self).__init__()
        self.model = models.resnet18(pretrained=True)
        #self.model = models.resnet50(pretrained=False)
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
            *(list(self.model.children())[:-1]))  # [:-3]), list(self.model.children())[-2])  # [:-1]
        #self.model = self.model.load_state_dict(torch.load('RadImageNet-ResNet50_notop.h5'))

    def forward(self, x):
        out = self.model(x)
        return out


class ResNet2DInf(nn.Module):
    def __init__(self, opts):
        super(ResNet2DInf, self).__init__()
        self.model = models.resnet18(pretrained=False)  # resnext50_32x4d
        # Change first convolution to go from 3 channels to 2 (T2-FLAIR + T1)
        fst_layer = self.model.conv1
        new_fst = nn.Conv2d(in_channels=opts.n_ch, out_channels=fst_layer.out_channels,
                            kernel_size=fst_layer.kernel_size, stride=fst_layer.stride, padding=fst_layer.padding,
                            bias=fst_layer.bias)

        self.model.conv1 = new_fst
        self.n_features = self.model.fc.in_features

        # Remove classifier (last layer)
        self.model = nn.Sequential(*(list(self.model.children())[:-3]), list(self.model.children())[-2])  # [:-1]

    def forward(self, x):
        out = self.model(x)
        return out


class Vector2D(nn.Module):
    def __init__(self, o_features, in_features):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(in_features=in_features, out_features=o_features),
                                nn.ReLU())

    def forward(self, x):
        flat = x.view(x.size(0), -1)
        vec = self.fc(flat)

        return vec


class Classifier2DPreTr(nn.Module):
    def __init__(self, opts, act=False):
        super().__init__()
        if opts.arch == 'effi_v2':
            print('Required: effi_venv to run EfficientNet V2')
            self.feature_extractor = EfficientNetV2Pre2D(opts)
        elif opts.arch == 'resnet':
            self.feature_extractor = ResNetPre2D(opts)
        else:
            self.feature_extractor = EfficientNetPre2D(opts)

        self.num_img_features = self.feature_extractor.n_features
        self.add_clin = opts.add_clin
        if self.add_clin:
            self.num_img_features = self.num_img_features + 1  # *3 if 2.5D concat
            self.conv = nn.Sequential(nn.Conv2d(in_channels=self.num_img_features, out_channels=self.num_img_features,
                                                kernel_size=1, padding=0), nn.ReLU())
        self.classify = nn.Sequential(nn.Linear(in_features=self.num_img_features, out_features=opts.n_cls))
        self.activation = act

    def forward(self, x, clin=None):
        v = self.feature_extractor(x)
        if self.add_clin:
            v = torch.squeeze(v)
            clin = torch.unsqueeze(clin, 1)
            vec = torch.cat([v, clin], dim=1)
            vec_exp = torch.unsqueeze(torch.unsqueeze(vec, 2), 3)
            v = self.conv(vec_exp)
        v = torch.squeeze(v)
        out = self.classify(v)
        if self.activation:
            act = nn.Softmax()
            out = act(out)

        return out


class TimeTo2D(nn.Module):
    def __init__(self, opts):
        super().__init__()
        self.add_clin = opts.add_clin
        if opts.arch == 'effi_v2':
            print('Required: effi_venv to run EfficientNet V2')
            self.feature_extractor = EfficientNetV2Pre2D(opts)
        elif opts.arch == 'resnet':
            self.feature_extractor = ResNetPre2D(opts)
        else:
            self.feature_extractor = EfficientNetPre2D(opts)
        self.num_img_features = self.feature_extractor.n_features
        if self.add_clin:
            self.num_img_features = self.num_img_features + 1  # *3 if 2.5D concat
            self.conv = nn.Sequential(nn.Conv2d(in_channels=self.num_img_features, out_channels=self.num_img_features,
                                                kernel_size=1, padding=0), nn.ReLU())
        # self.fc = Vector2D(self.num_img_features, output_vector_size)
        self.predict = RiskPrediction(opts.n_cls, int(self.num_img_features))  # /2

    def forward(self, x, view='axial', clin=None):
        view_pool = []
        # extract features from each patch

        # use if you want to see summary print
        if len(x) == 2 or view == 'axial':
            v = self.feature_extractor(x)
            if self.add_clin:
                v = torch.squeeze(v)
                clin = torch.unsqueeze(clin, 1)
                vec = torch.cat([v, clin], dim=1)
                vec_exp = torch.unsqueeze(torch.unsqueeze(vec, 2), 3)
                v = self.conv(vec_exp)
            # v = self.fc(v)
            out = self.predict(v)
        else:
            for v in x:
                v = self.feature_extractor(v)
                # v = self.fc(v)
                view_pool.append(v)
            # stack features from all views
            all_views = torch.stack(view_pool).max(dim=0)[0]
            # all_views = torch.cat(view_pool, dim=1)
            if self.add_clin:
                max_view = torch.squeeze(all_views)
                clin = torch.unsqueeze(clin, 1)
                vec = torch.cat([max_view, clin], dim=1)
                vec_exp = torch.unsqueeze(torch.unsqueeze(vec, 2), 3)
                all_views = self.conv(vec_exp)
            out = self.predict(all_views)

        return out


def freeze_layers(model, up_to_layer=None, middle=False):
    if up_to_layer is not None:
        # Freeze all layers
        for i, param in model.named_parameters():
            param.requires_grad = False
        # Release all layers after chosen layer
        frozen_layers = []
        for name, child in model.named_children():
            if up_to_layer in frozen_layers:
                for params in child.parameters():
                    params.requires_grad = True
            else:
                frozen_layers.append(name)
        if middle:
            for _, param in model.layer4[1].named_parameters():
                param.requires_grad = True


class EfficientNetPre2D(nn.Module):
    def __init__(self, opts):
        super(EfficientNetPre2D, self).__init__()
        self.model = models.efficientnet_b0(pretrained=True)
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
        layer = str(opts.upto_layer)
        freeze_layers_effi(self.model, up_to_layer=layer, firsts=None)  # because we have a layer less # 6
        self.n_features = self.model.classifier[1].in_features

        # Remove classifier (last layer)
        self.model = nn.Sequential(*(list(self.model.children())[:-1]))

    def forward(self, x):
        out = self.model(x)
        return out


class EfficientNetV2Pre2D(nn.Module):
    def __init__(self, opts):
        super(EfficientNetV2Pre2D, self).__init__()
        self.model = models.efficientnet_v2_s(pretrained=True)
        # Change first convolution to go from 3 channels to 2 (T2-FLAIR + T1)
        fst_layer = self.model.features[0][0]
        new_fst = nn.Conv2d(in_channels=opts.n_ch, out_channels=fst_layer.out_channels,
                            kernel_size=fst_layer.kernel_size, stride=fst_layer.stride, padding=fst_layer.padding,
                            bias=fst_layer.bias)
        reweight = fst_layer.weight[:, :new_fst.in_channels, :, :].clone()
        new_fst.weight = nn.Parameter(reweight)
        self.model.features[0][0] = new_fst
        # Freeze layers
        freeze_layers_effiv2(self.model, up_to_layer='4') # up_to_layer='6', firsts=None, midblock='14')
        self.n_features = self.model.classifier[1].in_features

        # Remove classifier (last layer)
        self.model = nn.Sequential(*(list(self.model.children())[:-1]))

    def forward(self, x):
        out = self.model(x)
        return out


def freeze_layers_effiv2(model, up_to_layer=None, firsts=None, midblock=None):
    if up_to_layer is not None:
        # Freeze all layers
        for i, param in model.named_parameters():
            param.requires_grad = False
        # Release all layers after chosen layer in feature extraction block
        frozen_layers = []
        for name, child in model.features.named_children():
            if firsts == name:
                for params in child.parameters():
                    params.requires_grad = True
            if up_to_layer in frozen_layers:
                for params in child.parameters():
                    params.requires_grad = True
            else:
                frozen_layers.append(name)
        if midblock is not None:
            for _, param in model.features[int(up_to_layer)][int(midblock)].named_parameters():
                param.requires_grad = True


def freeze_layers_effi(model, up_to_layer=None, firsts=None):
    if up_to_layer is not None:
        # Freeze all layers
        for i, param in model.named_parameters():
            param.requires_grad = False
        # Release all layers after chosen layer in feature extraction block
        frozen_layers = []
        for name, child in model.features.named_children():
            if firsts == name:
                for params in child.parameters():
                    params.requires_grad = True
            if up_to_layer in frozen_layers:
                for params in child.parameters():
                    params.requires_grad = True
            else:
                frozen_layers.append(name)


class EfficientNetV23D(nn.Module):
    def __init__(self, in_ch, n_filters, ndims=3):
        super().__init__()
        conv = nn.Conv2d if ndims == 2 else nn.Conv3d

        # First layer to get desired initial channels
        self.conv1 = conv(in_ch, out_channels=n_filters, kernel_size=3, stride=2, bias=False)
        self.bn = nn.BatchNorm2d(num_features=n_filters) if ndims == 2 else nn.BatchNorm3d(num_features=n_filters)
        self.act = nn.SiLU()

        # "EfficientNet v2-s" --> 1 time per block until 4th layer (3 fused MBConv + 1 MBConv)
        self.fmbc_1 = MBConvBlock(n_filters, n_filters, expand_ratio=1, stride=1, ndims=ndims)
        self.fmbc_2 = MBConvBlock(n_filters, n_filters * 2, expand_ratio=4, stride=2, ndims=ndims)
        self.fmbc_3 = MBConvBlock(n_filters * 2, 64, expand_ratio=4, stride=2, ndims=ndims)
        self.mbc_1 = MBConvBlock(64, 128, expand_ratio=4, stride=2, ndims=ndims)
        self.mbc_2 = MBConvBlock(128, 160, expand_ratio=4, stride=1, ndims=ndims)
        # Last feature extraction convolution --> how many features we want to feed in the risk predictor + GAP
        self.conv2 = conv(160, 1280, kernel_size=1, stride=1, bias=False)
        self.gap = nn.AdaptiveMaxPool3d((1, 1, 1))
        self.n_features = self.conv2.out_channels

    def forward(self, x):
        x_1 = self.act(self.bn(self.conv1(x)))
        x_2 = self.fmbc_1(x_1)
        x_3 = self.fmbc_2(x_2)
        x_4 = self.fmbc_3(x_3)
        x_5 = self.mbc_1(x_4)
        x_6 = self.mbc_2(x_5)
        x_7 = self.conv2(x_6)

        out = self.gap(x_7)

        return out


class FusedMBConvBlock(nn.Module):
    """
    Fused-MBConv Block (EfficientNet-V2)
    Fuse first and second layers from MBConv Block (inverted residual block)
    Residual serial convolution layers (ResCoreElemnt is in parallel)
    """

    def __init__(self, in_ch, out_ch, expand_ratio, stride, ndims=3, se=False):
        super().__init__()
        self.residual = stride == 1 and in_ch == out_ch
        mid_out_filters = in_ch * expand_ratio
        conv = nn.Conv2d if ndims == 2 else nn.Conv3d
        norm = nn.BatchNorm2d if ndims == 2 else nn.BatchNorm3d
        # fused
        self.conv1 = conv(in_channels=in_ch, out_channels=mid_out_filters,
                          kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = norm(mid_out_filters, eps=0.001)
        # out
        self.conv2 = conv(in_channels=mid_out_filters, out_channels=out_ch,
                          kernel_size=1, padding=0, bias=False)
        self.bn2 = norm(out_ch, eps=0.001)
        self.act = nn.SiLU()

    def forward(self, x):
        x_1 = self.act(self.bn1(self.conv1(x)))
        x_2 = self.bn2(self.conv2(x_1))
        if self.residual == 1:
            out = self.act(x + x_2)
        else:
            out = self.act(x_2)

        return out


class MBConvBlock(nn.Module):
    """
    MBConv Block: inverted residual block
    """

    def __init__(self, in_ch, out_ch, expand_ratio, stride, ndims=3, se=False):
        super().__init__()
        self.residual = stride == 1 and in_ch == out_ch
        mid_out_filters = in_ch * expand_ratio
        conv = nn.Conv2d if ndims == 2 else nn.Conv3d
        norm = nn.BatchNorm2d if ndims == 2 else nn.BatchNorm3d
        # expansion phase
        self.expand_conv = conv(in_channels=in_ch, out_channels=mid_out_filters,
                                kernel_size=1, padding=0, bias=False)
        self.bn0 = norm(num_features=mid_out_filters, eps=0.001)

        # depth-wise convolution phase
        self.depthwise = conv(in_channels=mid_out_filters, out_channels=mid_out_filters, kernel_size=3,
                              groups=mid_out_filters, stride=stride, padding=1, bias=False)
        self.bn1 = norm(num_features=mid_out_filters, eps=0.001)

        # if squeeze

        # output phase
        self.proj_conv = conv(in_channels=mid_out_filters, out_channels=out_ch,
                              kernel_size=1, padding=0, bias=False)
        self.bn2 = norm(num_features=out_ch, eps=0.001)

        # activation
        self.act = nn.SiLU()

    def forward(self, x):
        # expand dims
        x_1 = self.act(self.bn0(self.expand_conv(x)))
        # depthwise
        x_2 = self.act(self.bn1(self.depthwise(x_1)))
        # SE
        # output + residual
        x_3 = self.bn2(self.proj_conv(x_2))
        if self.residual == 1:
            out = self.act(x_3 + x)
        else:
            out = self.act(x_3)

        return out


class MedicalNet(nn.Module):
    def __init__(self, opts):
        super().__init__()
        d, h, w = opts.ps

        self.model_ = medicalnet.resnet10(sample_input_D=d, sample_input_H=h, sample_input_W=w, shortcut_type='B', num_seg_classes=2)
        self.model_.load_state_dict(torch.load(opts.pre_m), strict=False)
        layer = self.model_.conv1
        new_layer = nn.Conv3d(in_channels=opts.n_ch, out_channels=layer.out_channels, kernel_size=layer.kernel_size,
                              stride=layer.stride, padding=layer.padding, bias=layer.bias)

        with torch.no_grad():
            reweight = layer.weight[:, 0, :, :, :].clone()
            new_layer.weight[:, 0, :, :, :] = nn.Parameter(reweight, requires_grad=False)
            new_layer.weight[:, 1, :, :, :] = nn.Parameter(reweight, requires_grad=False)

        self.model_.conv1 = new_layer
        self.n_features = self.model_.conv_seg[0].in_channels
        freeze_layers(self.model_, up_to_layer='layer3')

        # Remove classifier (last layer) and add GAP
        self.model = nn.Sequential(*(list(self.model_.children())[:-1]),
                                   nn.AdaptiveAvgPool3d(1))

    def forward(self, x):
        out = self.model(x)

        return out
