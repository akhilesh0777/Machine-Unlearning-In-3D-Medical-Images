"""
Direct Med3D Segmentation Unlearning — ALL 7 Strategies

Takes a pre-trained Med3D ResNet-50 (110-epoch checkpoint) and applies
unlearning methods directly to the segmentation task — no diffusion.

Methods:
    1. retain_label    — Negate CE loss for forget subjects
    2. noisy_label     — Replace forget labels with random class labels
    3. random_encoder  — Replace forget encoder features with random noise
    4. fix_decoder     — Freeze conv_seg, teacher-student distillation
    5. learn_others    — Replace forget features with retain features
    6. max_loss        — Maximise loss on forget subjects (gradient ascent)
    7. learn_noise     — Train forget features towards random noise

Usage:
    python unlearn_med3d_all.py --method retain_label --forget_alpha 0.5 --n_epochs 20
    python unlearn_med3d_all.py --method learn_others --forget_alpha 1.0 --n_epochs 20
    python unlearn_med3d_all.py --method max_loss --forget_alpha 0.5 --n_epochs 20
"""

import argparse, os, sys, time, copy
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from scipy import ndimage

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from models import resnet
from datasets.brains18_unlearn import BrainS18UnlearnDataset
from utils.logger import log


# ===================== HELPERS ===================== #

def build_model(args):
    model = resnet.resnet50(
        sample_input_W=args.input_W, sample_input_H=args.input_H,
        sample_input_D=args.input_D, shortcut_type=args.resnet_shortcut,
        no_cuda=args.no_cuda, num_seg_classes=args.n_seg_classes)
    if not args.no_cuda:
        model = model.cuda()
        model = nn.DataParallel(model, device_ids=None)
    return model


def _get_inner(model):
    """Unwrap DataParallel to get the raw ResNet module."""
    return model.module if isinstance(model, nn.DataParallel) else model


def _encoder_forward(im, vol):
    """Run only the encoder portion of the ResNet, returns feature tensor."""
    x = im.relu(im.bn1(im.conv1(vol)))
    x = im.maxpool(x)
    x = im.layer1(x)
    x = im.layer2(x)
    x = im.layer3(x)
    x = im.layer4(x)
    return x


def _resize_labels(label_masks, out_shape):
    n, d, h, w = out_shape
    new_labels = np.zeros([n, d, h, w])
    for i in range(n):
        lm = label_masks[i].numpy()
        if lm.ndim == 4:
            lm = lm.reshape(lm.shape[1], lm.shape[2], lm.shape[3])
        scale = [d / lm.shape[0], h / lm.shape[1], w / lm.shape[2]]
        new_labels[i] = ndimage.interpolation.zoom(lm, scale, order=0)
    return new_labels


def _save_ckpt(model, optimizer, epoch, save_folder, method):
    path = f'{save_folder}_{method}_epoch_{epoch}.pth.tar'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    log.info(f'Saving: {path}')
    torch.save({'epoch': epoch, 'method': method,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict()}, path)


def load_ckpt(model, ckpt_path):
    print(f'Loading checkpoint: {ckpt_path}')
    ckpt = torch.load(ckpt_path, map_location='cpu')
    sd = ckpt.get('state_dict', ckpt)
    net_dict = model.state_dict()
    matched = {k: v for k, v in sd.items() if k in net_dict}
    print(f'  Matched: {len(matched)}/{len(sd)} keys')
    net_dict.update(matched)
    model.load_state_dict(net_dict)
    if 'epoch' in ckpt: print(f'  Pretrained epoch: {ckpt["epoch"]}')
    return model


# ===================== METHOD 1: RETAIN LABEL ===================== #

def unlearn_retain_label(dl, model, opt, sched, epochs, si, sf, args, fa=0.5):
    """Negate CE loss for forget subjects — model learns to UN-predict them."""
    loss_fn = nn.CrossEntropyLoss(ignore_index=-1)
    if not args.no_cuda: loss_fn = loss_fn.cuda()
    model.train()
    for ep in range(epochs):
        log.info(f'[retain_label] Epoch {ep}/{epochs}'); sched.step()
        for bid, (vol, lm, fl, sn) in enumerate(dl):
            if not args.no_cuda: vol = vol.cuda()
            opt.zero_grad()
            out = model(vol)
            n = out.shape[0]
            nl = _resize_labels(lm, (n, out.shape[2], out.shape[3], out.shape[4]))
            nl = torch.tensor(nl).to(torch.int64)
            if not args.no_cuda: nl = nl.cuda()
            loss = torch.tensor(0.0, device=out.device, requires_grad=True)
            for i in range(n):
                sl = loss_fn(out[i:i+1], nl[i:i+1])
                loss = loss + sl if fl[i].item() > 0 else loss - fa * sl
            loss = loss / n; loss.backward(); opt.step()
            if bid % 5 == 0:
                log.info(f'  {ep}-{bid} loss={loss.item():.4f} subj={list(sn)}')
        if (ep+1) % si == 0 or ep == epochs-1: _save_ckpt(model, opt, ep, sf, 'retain_label')
    print('Done: retain_label')


# ===================== METHOD 2: NOISY LABEL ===================== #

def unlearn_noisy_label(dl, model, opt, sched, epochs, si, sf, args, nc=2):
    """Replace forget subject labels with random class labels."""
    loss_fn = nn.CrossEntropyLoss(ignore_index=-1)
    if not args.no_cuda: loss_fn = loss_fn.cuda()
    model.train()
    for ep in range(epochs):
        log.info(f'[noisy_label] Epoch {ep}/{epochs}'); sched.step()
        for bid, (vol, lm, fl, sn) in enumerate(dl):
            if not args.no_cuda: vol = vol.cuda()
            opt.zero_grad()
            out = model(vol)
            n = out.shape[0]
            nl = _resize_labels(lm, (n, out.shape[2], out.shape[3], out.shape[4]))
            for i in range(n):
                if fl[i].item() < 0:
                    nl[i] = np.random.randint(0, nc, size=nl[i].shape)
            nl = torch.tensor(nl).to(torch.int64)
            if not args.no_cuda: nl = nl.cuda()
            loss = loss_fn(out, nl); loss.backward(); opt.step()
            if bid % 5 == 0:
                log.info(f'  {ep}-{bid} loss={loss.item():.4f}')
        if (ep+1) % si == 0 or ep == epochs-1: _save_ckpt(model, opt, ep, sf, 'noisy_label')
    print('Done: noisy_label')


# ===================== METHOD 3: RANDOM ENCODER ===================== #

def unlearn_random_encoder(dl, model, opt, sched, epochs, si, sf, args):
    """Replace forget-subject encoder features with statistics-matched noise."""
    loss_fn = nn.CrossEntropyLoss(ignore_index=-1)
    if not args.no_cuda: loss_fn = loss_fn.cuda()
    model.train()
    im = _get_inner(model)
    for ep in range(epochs):
        log.info(f'[random_encoder] Epoch {ep}/{epochs}'); sched.step()
        for bid, (vol, lm, fl, sn) in enumerate(dl):
            if not args.no_cuda: vol = vol.cuda()
            opt.zero_grad()
            x = _encoder_forward(im, vol)
            x = x.clone()
            for i in range(x.shape[0]):
                if fl[i].item() < 0:
                    std, mean = x[i].std().item(), x[i].mean().item()
                    x[i] = torch.randn_like(x[i]) * std + mean
            out = im.conv_seg(x)
            n = out.shape[0]
            nl = _resize_labels(lm, (n, out.shape[2], out.shape[3], out.shape[4]))
            nl = torch.tensor(nl).to(torch.int64)
            if not args.no_cuda: nl = nl.cuda()
            loss = loss_fn(out, nl); loss.backward(); opt.step()
            if bid % 5 == 0:
                log.info(f'  {ep}-{bid} loss={loss.item():.4f}')
        if (ep+1) % si == 0 or ep == epochs-1: _save_ckpt(model, opt, ep, sf, 'random_encoder')
    print('Done: random_encoder')


# ===================== METHOD 4: FIX DECODER ===================== #

def unlearn_fix_decoder(dl, model, teacher, opt, sched, epochs, si, sf, args, fa=0.5):
    """Freeze decoder (conv_seg), apply teacher-student distillation on outputs."""
    im = _get_inner(model)
    for p in im.conv_seg.parameters(): p.requires_grad = False
    enc_params = [p for n, p in im.named_parameters() if p.requires_grad]
    opt = torch.optim.Adam(enc_params, lr=args.unlearn_lr)
    model.train(); teacher.eval()
    for ep in range(epochs):
        log.info(f'[fix_decoder] Epoch {ep}/{epochs}')
        for bid, (vol, lm, fl, sn) in enumerate(dl):
            if not args.no_cuda: vol = vol.cuda()
            opt.zero_grad()
            s_out = model(vol)
            with torch.no_grad(): t_out = teacher(vol)
            n = s_out.shape[0]
            loss = torch.tensor(0.0, device=s_out.device, requires_grad=True)
            for i in range(n):
                d = F.mse_loss(s_out[i], t_out[i])
                loss = loss + d if fl[i].item() > 0 else loss - fa * d
            loss = loss / n; loss.backward(); opt.step()
            if bid % 5 == 0:
                log.info(f'  {ep}-{bid} loss={loss.item():.4f}')
        if (ep+1) % si == 0 or ep == epochs-1: _save_ckpt(model, opt, ep, sf, 'fix_decoder')
    for p in im.conv_seg.parameters(): p.requires_grad = True
    print('Done: fix_decoder')


# ===================== METHOD 5: LEARN OTHERS ===================== #

def unlearn_learn_others(dl, model, teacher, opt, sched, epochs, si, sf, args, fa=1.0):
    """
    Replace teacher features for forget subjects with tiled retain features.
    Forces forget subjects to adopt retain-subject representations.
    """
    model.train(); teacher.eval()
    im_s = _get_inner(model)
    im_t = _get_inner(teacher)
    for ep in range(epochs):
        log.info(f'[learn_others] Epoch {ep}/{epochs}'); sched.step()
        for bid, (vol, lm, fl, sn) in enumerate(dl):
            if not args.no_cuda: vol = vol.cuda()
            opt.zero_grad()

            # Get student and teacher encoder features
            s_feat = _encoder_forward(im_s, vol)
            with torch.no_grad():
                t_feat = _encoder_forward(im_t, vol)

            n = s_feat.shape[0]
            # Build target: for retain → teacher features; for forget → tiled retain features
            target_feat = t_feat.clone()

            retain_mask = torch.tensor([fl[i].item() > 0 for i in range(n)])
            forget_mask = ~retain_mask

            if retain_mask.any() and forget_mask.any():
                # Get mean retain features from teacher
                retain_feats = t_feat[retain_mask]
                mean_retain = retain_feats.mean(dim=0, keepdim=True)
                # Replace forget targets with mean retain features
                for i in range(n):
                    if fl[i].item() < 0:
                        target_feat[i] = mean_retain.squeeze(0)
            elif forget_mask.any():
                # No retain samples in batch — use random noise with matching stats
                for i in range(n):
                    if fl[i].item() < 0:
                        std = t_feat[i].std().item()
                        mean = t_feat[i].mean().item()
                        target_feat[i] = torch.randn_like(t_feat[i]) * std + mean

            # Compute weighted MSE loss across all samples
            loss = torch.tensor(0.0, device=s_feat.device, requires_grad=True)
            for i in range(n):
                d = F.mse_loss(s_feat[i], target_feat[i])
                if fl[i].item() > 0:
                    loss = loss + d          # retain: align with teacher
                else:
                    loss = loss + fa * d     # forget: align with retain features

            loss = loss / n; loss.backward(); opt.step()
            if bid % 5 == 0:
                log.info(f'  {ep}-{bid} loss={loss.item():.4f} subj={list(sn)}')
        if (ep+1) % si == 0 or ep == epochs-1: _save_ckpt(model, opt, ep, sf, 'learn_others')
    print('Done: learn_others')


# ===================== METHOD 6: MAX LOSS ===================== #

def unlearn_max_loss(dl, model, opt, sched, epochs, si, sf, args, fa=0.5):
    """
    Maximise CE loss on forget subjects (gradient ascent) while
    minimising CE loss on retain subjects (normal training).
    """
    loss_fn = nn.CrossEntropyLoss(ignore_index=-1)
    if not args.no_cuda: loss_fn = loss_fn.cuda()
    model.train()
    for ep in range(epochs):
        log.info(f'[max_loss] Epoch {ep}/{epochs}'); sched.step()
        for bid, (vol, lm, fl, sn) in enumerate(dl):
            if not args.no_cuda: vol = vol.cuda()
            opt.zero_grad()
            out = model(vol)
            n = out.shape[0]
            nl = _resize_labels(lm, (n, out.shape[2], out.shape[3], out.shape[4]))
            nl = torch.tensor(nl).to(torch.int64)
            if not args.no_cuda: nl = nl.cuda()

            retain_loss = torch.tensor(0.0, device=out.device, requires_grad=True)
            forget_loss = torch.tensor(0.0, device=out.device, requires_grad=True)
            n_r, n_f = 0, 0

            for i in range(n):
                sl = loss_fn(out[i:i+1], nl[i:i+1])
                if fl[i].item() > 0:
                    retain_loss = retain_loss + sl
                    n_r += 1
                else:
                    forget_loss = forget_loss + sl
                    n_f += 1

            # Minimise retain loss, MAXIMISE forget loss (negate it)
            loss = torch.tensor(0.0, device=out.device, requires_grad=True)
            if n_r > 0:
                loss = loss + retain_loss / n_r
            if n_f > 0:
                loss = loss - fa * (forget_loss / n_f)

            loss.backward(); opt.step()
            if bid % 5 == 0:
                log.info(f'  {ep}-{bid} loss={loss.item():.4f} '
                         f'r_loss={retain_loss.item()/max(n_r,1):.4f} '
                         f'f_loss={forget_loss.item()/max(n_f,1):.4f}')
        if (ep+1) % si == 0 or ep == epochs-1: _save_ckpt(model, opt, ep, sf, 'max_loss')
    print('Done: max_loss')


# ===================== METHOD 7: LEARN NOISE ===================== #

def unlearn_learn_noise(dl, model, teacher, opt, sched, epochs, si, sf, args, fa=1.0):
    """
    For forget subjects, replace teacher features with statistics-matched
    random noise. Model learns to produce uninformative features for
    forgotten subjects while staying aligned with teacher on retain subjects.
    """
    model.train(); teacher.eval()
    im_s = _get_inner(model)
    im_t = _get_inner(teacher)
    for ep in range(epochs):
        log.info(f'[learn_noise] Epoch {ep}/{epochs}'); sched.step()
        for bid, (vol, lm, fl, sn) in enumerate(dl):
            if not args.no_cuda: vol = vol.cuda()
            opt.zero_grad()

            s_feat = _encoder_forward(im_s, vol)
            with torch.no_grad():
                t_feat = _encoder_forward(im_t, vol)

            n = s_feat.shape[0]
            target_feat = t_feat.clone()

            # Replace forget targets with statistics-matched noise
            for i in range(n):
                if fl[i].item() < 0:
                    std = s_feat[i].detach().std().item()
                    mean = s_feat[i].detach().mean().item()
                    target_feat[i] = torch.randn_like(t_feat[i]) * std + mean

            # Weighted MSE loss
            loss = torch.tensor(0.0, device=s_feat.device, requires_grad=True)
            for i in range(n):
                d = F.mse_loss(s_feat[i], target_feat[i])
                if fl[i].item() > 0:
                    loss = loss + d
                else:
                    loss = loss + fa * d

            loss = loss / n; loss.backward(); opt.step()
            if bid % 5 == 0:
                log.info(f'  {ep}-{bid} loss={loss.item():.4f}')
        if (ep+1) % si == 0 or ep == epochs-1: _save_ckpt(model, opt, ep, sf, 'learn_noise')
    print('Done: learn_noise')


# ===================== MAIN ===================== #

ALL_METHODS = ['retain_label', 'noisy_label', 'random_encoder',
               'fix_decoder', 'learn_others', 'max_loss', 'learn_noise']

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Med3D Direct Unlearning — All 7 Strategies')
    parser.add_argument('--data_root', default=os.path.join(SCRIPT_DIR, 'datasets', 'data'))
    parser.add_argument('--img_list', default=os.path.join(SCRIPT_DIR, 'datasets', 'data', 'train.txt'))
    parser.add_argument('--n_seg_classes', default=2, type=int)
    parser.add_argument('--input_D', default=56, type=int)
    parser.add_argument('--input_H', default=448, type=int)
    parser.add_argument('--input_W', default=448, type=int)
    parser.add_argument('--resnet_shortcut', default='B', type=str)
    parser.add_argument('--no_cuda', action='store_true')
    parser.add_argument('--gpu_id', nargs='+', type=int, default=[0])
    parser.add_argument('--batch_size', default=1, type=int)
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--manual_seed', default=1, type=int)
    parser.add_argument('--method', default='retain_label', choices=ALL_METHODS)
    parser.add_argument('--forget_alpha', type=float, default=0.5)
    parser.add_argument('--forget_subjects', nargs='+', default=['74.nii.gz', '75.nii.gz'])
    parser.add_argument('--ckpt', type=str, default=None)
    parser.add_argument('--unlearn_lr', type=float, default=0.0001)
    parser.add_argument('--n_epochs', type=int, default=20)
    parser.add_argument('--save_interval', type=int, default=5)
    args = parser.parse_args()

    if not args.no_cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id[0])
    if args.ckpt is None:
        args.ckpt = os.path.join(SCRIPT_DIR, 'trails', 'models',
                                 'resnet_50_epoch_110_batch_0.pth.tar')
    args.phase = 'train'

    print(f'\n{"="*65}')
    print(f'  Med3D Direct Unlearning — ALL STRATEGIES')
    print(f'  Method={args.method}  alpha={args.forget_alpha}  lr={args.unlearn_lr}')
    print(f'  Forget={args.forget_subjects}  epochs={args.n_epochs}')
    print(f'  Checkpoint={args.ckpt}')
    print(f'{"="*65}\n')

    torch.manual_seed(args.manual_seed)
    model = build_model(args)
    model = load_ckpt(model, args.ckpt)

    opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                           lr=args.unlearn_lr, weight_decay=1e-4)
    sched = lr_scheduler.ExponentialLR(opt, gamma=0.99)

    ds = BrainS18UnlearnDataset(args.data_root, args.img_list, args,
                                 forget_subjects=args.forget_subjects)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    num_workers=args.num_workers, pin_memory=not args.no_cuda)

    sf = os.path.join(SCRIPT_DIR, 'trails', 'models', 'resnet_50')

    # Dispatch to the selected method
    if args.method == 'retain_label':
        unlearn_retain_label(dl, model, opt, sched, args.n_epochs,
                             args.save_interval, sf, args, args.forget_alpha)

    elif args.method == 'noisy_label':
        unlearn_noisy_label(dl, model, opt, sched, args.n_epochs,
                            args.save_interval, sf, args, args.n_seg_classes)

    elif args.method == 'random_encoder':
        unlearn_random_encoder(dl, model, opt, sched, args.n_epochs,
                               args.save_interval, sf, args)

    elif args.method == 'fix_decoder':
        teacher = copy.deepcopy(model); teacher.eval()
        for p in teacher.parameters(): p.requires_grad = False
        unlearn_fix_decoder(dl, model, teacher, opt, sched, args.n_epochs,
                            args.save_interval, sf, args, args.forget_alpha)

    elif args.method == 'learn_others':
        teacher = copy.deepcopy(model); teacher.eval()
        for p in teacher.parameters(): p.requires_grad = False
        unlearn_learn_others(dl, model, teacher, opt, sched, args.n_epochs,
                             args.save_interval, sf, args, args.forget_alpha)

    elif args.method == 'max_loss':
        unlearn_max_loss(dl, model, opt, sched, args.n_epochs,
                         args.save_interval, sf, args, args.forget_alpha)

    elif args.method == 'learn_noise':
        teacher = copy.deepcopy(model); teacher.eval()
        for p in teacher.parameters(): p.requires_grad = False
        unlearn_learn_noise(dl, model, teacher, opt, sched, args.n_epochs,
                            args.save_interval, sf, args, args.forget_alpha)

    print(f'\nUnlearning complete! Method={args.method}')
