"""
Direct Med3D Segmentation Unlearning Script

Takes a pre-trained Med3D ResNet-50 (110-epoch checkpoint) and applies
unlearning methods directly to the segmentation task — no diffusion.

Methods: retain_label, noisy_label, random_encoder, fix_decoder

Usage:
    python unlearn_med3d.py --method retain_label --forget_alpha 0.5 --n_epochs 20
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


def build_model(args):
    model = resnet.resnet50(
        sample_input_W=args.input_W, sample_input_H=args.input_H,
        sample_input_D=args.input_D, shortcut_type=args.resnet_shortcut,
        no_cuda=args.no_cuda, num_seg_classes=args.n_seg_classes)
    if not args.no_cuda:
        model = model.cuda()
        model = nn.DataParallel(model, device_ids=None)
    return model


def _resize_labels(label_masks, out_shape):
    n, d, h, w = out_shape
    new_labels = np.zeros([n, d, h, w])
    for i in range(n):
        lm = label_masks[i].numpy()
        if lm.ndim == 4:
            lm = lm.reshape(lm.shape[1], lm.shape[2], lm.shape[3])
        scale = [d/lm.shape[0], h/lm.shape[1], w/lm.shape[2]]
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
    if 'ecpoch' in ckpt: print(f'  Pretrained epoch: {ckpt["ecpoch"]}')
    return model


# ===================== UNLEARNING METHODS ===================== #

def unlearn_retain_label(dl, model, opt, sched, epochs, si, sf, args, fa=0.5):
    loss_fn = nn.CrossEntropyLoss(ignore_index=-1)
    if not args.no_cuda: loss_fn = loss_fn.cuda()
    model.train()
    for ep in range(epochs):
        log.info(f'Epoch {ep}'); sched.step()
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
            log.info(f'  {ep}-{bid} loss={loss.item():.4f} subj={list(sn)}')
        if (ep+1) % si == 0 or ep == epochs-1: _save_ckpt(model, opt, ep, sf, 'retain_label')
    print('Done: retain_label')


def unlearn_noisy_label(dl, model, opt, sched, epochs, si, sf, args, nc=2):
    loss_fn = nn.CrossEntropyLoss(ignore_index=-1)
    if not args.no_cuda: loss_fn = loss_fn.cuda()
    model.train()
    for ep in range(epochs):
        log.info(f'Epoch {ep}'); sched.step()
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
            log.info(f'  {ep}-{bid} loss={loss.item():.4f}')
        if (ep+1) % si == 0 or ep == epochs-1: _save_ckpt(model, opt, ep, sf, 'noisy_label')
    print('Done: noisy_label')


def unlearn_random_encoder(dl, model, opt, sched, epochs, si, sf, args):
    loss_fn = nn.CrossEntropyLoss(ignore_index=-1)
    if not args.no_cuda: loss_fn = loss_fn.cuda()
    model.train()
    im = model.module if isinstance(model, nn.DataParallel) else model
    for ep in range(epochs):
        log.info(f'Epoch {ep}'); sched.step()
        for bid, (vol, lm, fl, sn) in enumerate(dl):
            if not args.no_cuda: vol = vol.cuda()
            opt.zero_grad()
            x = im.relu(im.bn1(im.conv1(vol)))
            x = im.maxpool(x)
            x = im.layer4(im.layer3(im.layer2(im.layer1(x))))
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
            log.info(f'  {ep}-{bid} loss={loss.item():.4f}')
        if (ep+1) % si == 0 or ep == epochs-1: _save_ckpt(model, opt, ep, sf, 'random_encoder')
    print('Done: random_encoder')


def unlearn_fix_decoder(dl, model, teacher, opt, sched, epochs, si, sf, args, fa=0.5):
    im = model.module if isinstance(model, nn.DataParallel) else model
    for p in im.conv_seg.parameters(): p.requires_grad = False
    enc_params = [p for n, p in im.named_parameters() if p.requires_grad]
    opt = torch.optim.Adam(enc_params, lr=args.unlearn_lr)
    model.train(); teacher.eval()
    for ep in range(epochs):
        log.info(f'Epoch {ep}')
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
            log.info(f'  {ep}-{bid} loss={loss.item():.4f}')
        if (ep+1) % si == 0 or ep == epochs-1: _save_ckpt(model, opt, ep, sf, 'fix_decoder')
    for p in im.conv_seg.parameters(): p.requires_grad = True
    print('Done: fix_decoder')


# ===================== MAIN ===================== #

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Med3D Direct Unlearning')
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
    parser.add_argument('--method', default='retain_label',
                        choices=['retain_label','noisy_label','random_encoder','fix_decoder'])
    parser.add_argument('--forget_alpha', type=float, default=0.5)
    parser.add_argument('--forget_subjects', nargs='+', default=['74.nii.gz','75.nii.gz'])
    parser.add_argument('--ckpt', type=str, default=None)
    parser.add_argument('--unlearn_lr', type=float, default=0.0001)
    parser.add_argument('--n_epochs', type=int, default=20)
    parser.add_argument('--save_interval', type=int, default=5)
    args = parser.parse_args()

    if not args.no_cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id[0])
    if args.ckpt is None:
        args.ckpt = os.path.join(SCRIPT_DIR, 'trails','models','resnet_50_epoch_110_batch_0.pth.tar')
    args.phase = 'train'

    print(f'\n{"="*60}')
    print(f'  Method={args.method}  alpha={args.forget_alpha}  lr={args.unlearn_lr}')
    print(f'  Forget={args.forget_subjects}  epochs={args.n_epochs}')
    print(f'  Checkpoint={args.ckpt}')
    print(f'{"="*60}\n')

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

    print(f'\nUnlearning complete! Method={args.method}')
