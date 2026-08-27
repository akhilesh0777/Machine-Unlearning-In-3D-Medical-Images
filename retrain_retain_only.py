"""
Retrain from Scratch on Retain-Only Data (Gold Standard Baseline)

Trains a fresh Med3D ResNet-50 from the Med3D pretrained weights
on ONLY the retain subjects (excluding 74.nii.gz, 75.nii.gz).
This serves as the gold standard for unlearning comparison.

Usage:
    python retrain_retain_only.py --n_epochs 110 --gpu_id 0
"""

import argparse, os, sys, time
import torch, torch.nn as nn, numpy as np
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


def load_pretrain(model, pretrain_path):
    """Load Med3D pretrained weights (NOT the 110-epoch finetuned ckpt)."""
    if not os.path.isfile(pretrain_path):
        print(f'  [WARN] Pretrain not found: {pretrain_path}')
        print(f'  Training from random init.')
        return model
    print(f'Loading Med3D pretrain: {pretrain_path}')
    ckpt = torch.load(pretrain_path, map_location='cpu')
    sd = ckpt.get('state_dict', ckpt)
    net_dict = model.state_dict()
    matched = {k: v for k, v in sd.items()
               if k in net_dict and v.shape == net_dict[k].shape}
    print(f'  Matched: {len(matched)}/{len(sd)} keys')
    net_dict.update(matched)
    model.load_state_dict(net_dict)
    return model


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


def train_retain(dl, model, opt, sched, epochs, save_folder, args):
    loss_fn = nn.CrossEntropyLoss(ignore_index=-1)
    if not args.no_cuda:
        loss_fn = loss_fn.cuda()
    model.train()
    start_time = time.time()

    for ep in range(epochs):
        log.info(f'[retrain] Epoch {ep}/{epochs}')
        sched.step()
        epoch_loss = 0.0
        n_batches = 0
        for bid, (vol, lm, fl, sn) in enumerate(dl):
            if not args.no_cuda:
                vol = vol.cuda()
            opt.zero_grad()
            out = model(vol)
            n = out.shape[0]
            nl = _resize_labels(lm, (n, out.shape[2], out.shape[3], out.shape[4]))
            nl = torch.tensor(nl).to(torch.int64)
            if not args.no_cuda:
                nl = nl.cuda()
            loss = loss_fn(out, nl)
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
            n_batches += 1
            if bid % 5 == 0:
                log.info(f'  {ep}-{bid} loss={loss.item():.4f} subj={list(sn)}')

        avg_loss = epoch_loss / max(n_batches, 1)
        elapsed = time.time() - start_time
        log.info(f'  Epoch {ep} avg_loss={avg_loss:.4f} elapsed={elapsed:.1f}s')

        # Save at intervals
        if (ep + 1) % args.save_interval == 0 or ep == epochs - 1:
            path = f'{save_folder}_retrain_epoch_{ep}.pth.tar'
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save({'epoch': ep, 'method': 'retrain',
                        'state_dict': model.state_dict(),
                        'optimizer': opt.state_dict()}, path)
            log.info(f'  Saved: {path}')

    total_time = time.time() - start_time
    print(f'\nRetrain complete! Total time: {total_time:.1f}s ({total_time/60:.1f}min)')
    return total_time


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Retrain from Scratch (Retain Only)')
    parser.add_argument('--data_root', default=os.path.join(SCRIPT_DIR, 'datasets', 'data'))
    parser.add_argument('--img_list', default=os.path.join(SCRIPT_DIR, 'datasets', 'data', 'train_retain_only.txt'))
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
    parser.add_argument('--pretrain_path', default=os.path.join(SCRIPT_DIR, 'datasets', 'pretrain', 'resnet_50.pth'))
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--n_epochs', type=int, default=110)
    parser.add_argument('--save_interval', type=int, default=10)
    parser.add_argument('--forget_subjects', nargs='+', default=['74.nii.gz', '75.nii.gz'])
    args = parser.parse_args()

    if not args.no_cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id[0])
    args.phase = 'train'

    print(f'\n{"="*65}')
    print(f'  RETRAIN FROM SCRATCH — Retain Only (Gold Standard)')
    print(f'  Pretrain: {args.pretrain_path}')
    print(f'  Data list: {args.img_list}')
    print(f'  Epochs: {args.n_epochs}  LR: {args.learning_rate}')
    print(f'  Excluded (forget): {args.forget_subjects}')
    print(f'{"="*65}\n')

    torch.manual_seed(args.manual_seed)
    model = build_model(args)
    model = load_pretrain(model, args.pretrain_path)

    opt = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=1e-3)
    sched = lr_scheduler.ExponentialLR(opt, gamma=0.99)

    # Load retain-only data
    ds = BrainS18UnlearnDataset(args.data_root, args.img_list, args,
                                 forget_subjects=args.forget_subjects)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    num_workers=args.num_workers, pin_memory=not args.no_cuda)

    sf = os.path.join(SCRIPT_DIR, 'trails', 'models', 'resnet_50')
    total_time = train_retain(dl, model, opt, sched, args.n_epochs, sf, args)

    # Save timing info
    time_file = os.path.join(SCRIPT_DIR, 'outputs', 'timing_retrain.txt')
    os.makedirs(os.path.dirname(time_file), exist_ok=True)
    with open(time_file, 'w') as f:
        f.write(f'method=retrain\nepochs={args.n_epochs}\ntotal_seconds={total_time:.2f}\n')
    print(f'Timing saved to: {time_file}')
