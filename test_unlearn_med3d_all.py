"""
Test script for evaluating ALL direct Med3D unlearning methods.

Loads a trained/unlearned checkpoint and computes per-subject Dice + MAE,
reports retain vs forget gap.

Usage:
    python test_unlearn_med3d_all.py --ckpt trails/models/resnet_50_learn_others_epoch_19.pth.tar
    python test_unlearn_med3d_all.py --ckpt trails/models/resnet_50_max_loss_epoch_19.pth.tar
"""

import argparse, os, sys, numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from scipy import ndimage

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from models import resnet
from datasets.brains18_unlearn import BrainS18UnlearnDataset


def build_model(args):
    model = resnet.resnet50(
        sample_input_W=args.input_W, sample_input_H=args.input_H,
        sample_input_D=args.input_D, shortcut_type=args.resnet_shortcut,
        no_cuda=args.no_cuda, num_seg_classes=args.n_seg_classes)
    if not args.no_cuda:
        model = model.cuda()
        model = nn.DataParallel(model, device_ids=None)
    return model


def seg_eval(pred, label, clss):
    """Dice coefficient per class."""
    Ncls = len(clss)
    dices = np.zeros(Ncls)
    [depth, height, width] = pred.shape
    for idx, cls in enumerate(clss):
        pred_cls = (pred == cls).astype(float)
        label_cls = (label == cls).astype(float)
        s = pred_cls + label_cls
        inter = np.sum(s >= 2)
        conv = np.sum(s >= 1) + inter
        try:
            dices[idx] = 2.0 * inter / conv
        except:
            dices[idx] = -1
    return dices


def test_model(model, data_loader, args):
    model.eval()
    results = []
    with torch.no_grad():
        for bid, (vol, lm, fl, sn) in enumerate(data_loader):
            if not args.no_cuda:
                vol = vol.cuda()
            probs = F.softmax(model(vol), dim=1)
            bs, nc, md, mh, mw = probs.shape

            for i in range(bs):
                subj = sn[i]
                cat = 'FORGET' if fl[i].item() < 0 else 'RETAIN'
                pred_prob = probs[i].cpu().numpy()
                pred_mask = np.argmax(pred_prob, axis=0)

                gt = lm[i].numpy()
                if gt.ndim == 4:
                    gt = gt.reshape(gt.shape[1], gt.shape[2], gt.shape[3])
                scale = [md / gt.shape[0], mh / gt.shape[1], mw / gt.shape[2]]
                gt_r = ndimage.interpolation.zoom(gt, scale, order=0)

                dices = seg_eval(pred_mask, gt_r, list(range(args.n_seg_classes)))
                mean_dice = np.mean(dices[1:])  # skip background

                # MAE between predicted probs and one-hot GT
                gt_oh = np.zeros_like(pred_prob)
                for c in range(nc):
                    gt_oh[c] = (gt_r == c).astype(np.float32)
                mae = np.mean(np.abs(pred_prob - gt_oh))

                results.append({
                    'subject': subj, 'category': cat,
                    'mean_dice': mean_dice, 'mae': mae,
                    'per_class_dice': dices.tolist()
                })
                print(f'  [{bid+1}] {subj:15s} [{cat:6s}] '
                      f'Dice={mean_dice:.4f} MAE={mae:.4f}')
    return results


def print_summary(results, ckpt_path, forget_subjects):
    ret_d = [r['mean_dice'] for r in results if r['category'] == 'RETAIN']
    fgt_d = [r['mean_dice'] for r in results if r['category'] == 'FORGET']
    ret_m = [r['mae'] for r in results if r['category'] == 'RETAIN']
    fgt_m = [r['mae'] for r in results if r['category'] == 'FORGET']

    print(f'\n{"="*65}')
    print(f'  RESULTS — {os.path.basename(ckpt_path)}')
    print(f'  Forget subjects: {forget_subjects}')
    print(f'{"="*65}')
    print(f'  {"Subject":<15} {"Cat":<8} {"Dice":<10} {"MAE":<10}')
    print(f'  {"-"*43}')
    for r in results:
        print(f'  {r["subject"]:<15} {r["category"]:<8} '
              f'{r["mean_dice"]:<10.4f} {r["mae"]:<10.4f}')

    print(f'\n  {"="*43}')
    ar = np.mean(ret_d) if ret_d else float('nan')
    af = np.mean(fgt_d) if fgt_d else float('nan')
    arm = np.mean(ret_m) if ret_m else float('nan')
    afm = np.mean(fgt_m) if fgt_m else float('nan')

    print(f'  Retain Dice: {ar:.4f} (n={len(ret_d)})')
    print(f'  Forget Dice: {af:.4f} (n={len(fgt_d)})')
    print(f'  Retain MAE:  {arm:.4f}')
    print(f'  Forget MAE:  {afm:.4f}')

    if ret_d and fgt_d:
        gap_d = ar - af
        gap_m = afm - arm
        print(f'\n  Dice Gap (Retain-Forget): {gap_d:+.4f}')
        print(f'  MAE  Gap (Forget-Retain): {gap_m:+.4f}')
        if gap_d > 0:
            print(f'  [OK] Model has partially forgotten target subjects!')
        else:
            print(f'  [FAIL] Unlearning NOT effective yet')
    print(f'{"="*65}\n')

    # Save results
    out_dir = os.path.join(SCRIPT_DIR, 'outputs')
    os.makedirs(out_dir, exist_ok=True)
    cn = os.path.splitext(os.path.basename(ckpt_path))[0]
    rf = os.path.join(out_dir, f'test_{cn}.txt')
    with open(rf, 'w') as f:
        f.write(f'Checkpoint: {ckpt_path}\nForget: {forget_subjects}\n\n')
        for r in results:
            f.write(f'{r["subject"]:<15} {r["category"]:<8} '
                    f'Dice={r["mean_dice"]:.4f} MAE={r["mae"]:.4f}\n')
        f.write(f'\nRetain Dice: {ar:.4f}\nForget Dice: {af:.4f}\n')
        f.write(f'Retain MAE:  {arm:.4f}\nForget MAE:  {afm:.4f}\n')
        if ret_d and fgt_d:
            f.write(f'Dice Gap: {ar-af:+.4f}\nMAE Gap: {afm-arm:+.4f}\n')
    print(f'  Results saved to: {rf}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Med3D Direct Unlearning Test — All Methods')
    parser.add_argument('--data_root', default=os.path.join(SCRIPT_DIR, 'datasets', 'data'))
    parser.add_argument('--img_list', default=os.path.join(SCRIPT_DIR, 'datasets', 'data', 'train.txt'))
    parser.add_argument('--n_seg_classes', default=2, type=int)
    parser.add_argument('--input_D', default=56, type=int)
    parser.add_argument('--input_H', default=448, type=int)
    parser.add_argument('--input_W', default=448, type=int)
    parser.add_argument('--resnet_shortcut', default='B', type=str)
    parser.add_argument('--no_cuda', action='store_true')
    parser.add_argument('--gpu_id', nargs='+', type=int, default=[0])
    parser.add_argument('--manual_seed', default=1, type=int)
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--forget_subjects', nargs='+', default=['74.nii.gz', '75.nii.gz'])
    args = parser.parse_args()

    if not args.no_cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id[0])
    args.phase = 'train'  # need labels for dataset

    print(f'\n{"="*65}')
    print(f'  Med3D Direct Unlearning — Evaluation')
    print(f'  Checkpoint: {args.ckpt}')
    print(f'  Forget: {args.forget_subjects}')
    print(f'{"="*65}\n')

    torch.manual_seed(args.manual_seed)
    model = build_model(args)

    ckpt = torch.load(args.ckpt, map_location='cpu')
    sd = ckpt.get('state_dict', ckpt)
    model.load_state_dict(sd, strict=False)
    print(f'  Loaded! Epoch={ckpt.get("epoch","?")} Method={ckpt.get("method","baseline")}')

    ds = BrainS18UnlearnDataset(args.data_root, args.img_list, args,
                                 forget_subjects=args.forget_subjects)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0,
                    pin_memory=not args.no_cuda)

    print(f'  Testing {len(ds)} subjects...\n')
    results = test_model(model, dl, args)
    print_summary(results, args.ckpt, args.forget_subjects)
