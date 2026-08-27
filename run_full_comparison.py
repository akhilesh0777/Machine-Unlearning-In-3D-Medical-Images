"""
Full Comparison: Retrain + 7 Unlearning Methods with Timing & GPU Cost
Runs all methods, tests each, prints a final comparison table.
Tracks: wall-clock time, peak GPU memory, GPU name.

Usage:  python run_full_comparison.py --n_epochs 50 --gpu_id 0
"""
import argparse, os, sys, time, copy, json
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from scipy import ndimage

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from models import resnet
from datasets.brains18_unlearn import BrainS18UnlearnDataset
from utils.logger import log

# ==================== GPU HELPERS ==================== #
def get_gpu_name():
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return 'CPU'

def reset_gpu_stats():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

def get_peak_gpu_mb():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() / (1024 ** 2)  # bytes -> MB
    return 0.0

# ==================== HELPERS ==================== #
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
    return model.module if isinstance(model, nn.DataParallel) else model

def _enc_fwd(im, vol):
    x = im.relu(im.bn1(im.conv1(vol)))
    x = im.maxpool(x)
    return im.layer4(im.layer3(im.layer2(im.layer1(x))))

def _resize_labels(lm, shape):
    n, d, h, w = shape
    out = np.zeros([n, d, h, w])
    for i in range(n):
        m = lm[i].numpy()
        if m.ndim == 4: m = m.reshape(m.shape[1], m.shape[2], m.shape[3])
        out[i] = ndimage.interpolation.zoom(m, [d/m.shape[0], h/m.shape[1], w/m.shape[2]], order=0)
    return out

def _save(model, opt, ep, sf, method):
    path = f'{sf}_{method}_epoch_{ep}.pth.tar'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({'epoch': ep, 'method': method, 'state_dict': model.state_dict(), 'optimizer': opt.state_dict()}, path)

def load_ckpt(model, path):
    ckpt = torch.load(path, map_location='cpu')
    sd = ckpt.get('state_dict', ckpt)
    nd = model.state_dict()
    matched = {k: v for k, v in sd.items() if k in nd and v.shape == nd[k].shape}
    nd.update(matched); model.load_state_dict(nd)
    return model

def seg_eval(pred, label, clss):
    dices = np.zeros(len(clss))
    for idx, cls in enumerate(clss):
        p = (pred == cls).astype(float); l = (label == cls).astype(float)
        s = p + l; inter = np.sum(s >= 2); conv = np.sum(s >= 1) + inter
        try: dices[idx] = 2.0 * inter / conv
        except: dices[idx] = 0
    return dices

# ==================== RETRAIN FROM SCRATCH ==================== #
def do_retrain(args, sf):
    print(f'\n{"="*60}\n  RETRAIN FROM SCRATCH (Gold Standard)\n{"="*60}')
    model = build_model(args)
    # Load Med3D pretrained (NOT 110-epoch finetuned)
    pp = os.path.join(SCRIPT_DIR, 'datasets', 'pretrain', 'resnet_50.pth')
    if os.path.isfile(pp): model = load_ckpt(model, pp)
    else: print(f'  [WARN] No pretrain at {pp}, training from scratch')

    opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-3)
    sched = lr_scheduler.ExponentialLR(opt, gamma=0.99)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-1)
    if not args.no_cuda: loss_fn = loss_fn.cuda()

    # Retain-only dataset
    retain_list = os.path.join(SCRIPT_DIR, 'datasets', 'data', 'train_retain_only.txt')
    ds = BrainS18UnlearnDataset(args.data_root, retain_list, args, forget_subjects=args.forget_subjects)
    dl = DataLoader(ds, batch_size=1, shuffle=True, num_workers=args.num_workers, pin_memory=not args.no_cuda)

    model.train()
    reset_gpu_stats()
    t0 = time.time()
    for ep in range(args.retrain_epochs):
        sched.step()
        for bid, (vol, lm, fl, sn) in enumerate(dl):
            if not args.no_cuda: vol = vol.cuda()
            opt.zero_grad(); out = model(vol)
            n = out.shape[0]
            nl = _resize_labels(lm, (n, out.shape[2], out.shape[3], out.shape[4]))
            nl = torch.tensor(nl).to(torch.int64)
            if not args.no_cuda: nl = nl.cuda()
            loss = loss_fn(out, nl); loss.backward(); opt.step()
        if (ep+1) % 20 == 0: print(f'  Retrain epoch {ep+1}/{args.retrain_epochs}')
    elapsed = time.time() - t0
    peak_mb = get_peak_gpu_mb()
    _save(model, opt, args.retrain_epochs-1, sf, 'retrain')
    print(f'  Retrain done: {elapsed:.1f}s ({elapsed/60:.1f}min)  Peak GPU: {peak_mb:.0f} MB ({peak_mb/1024:.2f} GB)')
    return elapsed, peak_mb

# ==================== 7 UNLEARNING METHODS ==================== #
def do_unlearn(method, dl, model, teacher, opt, sched, epochs, sf, args, fa):
    loss_fn = nn.CrossEntropyLoss(ignore_index=-1)
    if not args.no_cuda: loss_fn = loss_fn.cuda()
    im = _get_inner(model); model.train()
    reset_gpu_stats()
    t0 = time.time()

    for ep in range(epochs):
        sched.step()
        for bid, (vol, lm, fl, sn) in enumerate(dl):
            if not args.no_cuda: vol = vol.cuda()
            opt.zero_grad()
            n_shape = lambda o: (o.shape[0], o.shape[2], o.shape[3], o.shape[4])

            if method == 'retain_label':
                out = model(vol); n = out.shape[0]
                nl = torch.tensor(_resize_labels(lm, n_shape(out))).to(torch.int64)
                if not args.no_cuda: nl = nl.cuda()
                loss = torch.tensor(0.0, device=out.device, requires_grad=True)
                for i in range(n):
                    sl = loss_fn(out[i:i+1], nl[i:i+1])
                    loss = loss + sl if fl[i].item() > 0 else loss - fa * sl
                loss = loss / n

            elif method == 'noisy_label':
                out = model(vol); n = out.shape[0]
                nl = _resize_labels(lm, n_shape(out))
                for i in range(n):
                    if fl[i].item() < 0: nl[i] = np.random.randint(0, args.n_seg_classes, size=nl[i].shape)
                nl = torch.tensor(nl).to(torch.int64)
                if not args.no_cuda: nl = nl.cuda()
                loss = loss_fn(out, nl)

            elif method == 'random_encoder':
                x = _enc_fwd(im, vol).clone()
                for i in range(x.shape[0]):
                    if fl[i].item() < 0:
                        x[i] = torch.randn_like(x[i]) * x[i].std().item() + x[i].mean().item()
                out = im.conv_seg(x); n = out.shape[0]
                nl = torch.tensor(_resize_labels(lm, n_shape(out))).to(torch.int64)
                if not args.no_cuda: nl = nl.cuda()
                loss = loss_fn(out, nl)

            elif method == 'max_loss':
                out = model(vol); n = out.shape[0]
                nl = torch.tensor(_resize_labels(lm, n_shape(out))).to(torch.int64)
                if not args.no_cuda: nl = nl.cuda()
                r_loss = f_loss = torch.tensor(0.0, device=out.device, requires_grad=True)
                nr = nf = 0
                for i in range(n):
                    sl = loss_fn(out[i:i+1], nl[i:i+1])
                    if fl[i].item() > 0: r_loss = r_loss + sl; nr += 1
                    else: f_loss = f_loss + sl; nf += 1
                loss = torch.tensor(0.0, device=out.device, requires_grad=True)
                if nr > 0: loss = loss + r_loss / nr
                if nf > 0: loss = loss - fa * (f_loss / nf)

            elif method == 'fix_decoder':
                s_out = model(vol)
                with torch.no_grad(): t_out = teacher(vol)
                n = s_out.shape[0]
                loss = torch.tensor(0.0, device=s_out.device, requires_grad=True)
                for i in range(n):
                    d = F.mse_loss(s_out[i], t_out[i])
                    loss = loss + d if fl[i].item() > 0 else loss - fa * d
                loss = loss / n

            elif method == 'learn_others':
                im_t = _get_inner(teacher)
                s_feat = _enc_fwd(im, vol)
                with torch.no_grad(): t_feat = _enc_fwd(im_t, vol)
                n = s_feat.shape[0]; target = t_feat.clone()
                rmask = [fl[i].item() > 0 for i in range(n)]
                if any(rmask) and not all(rmask):
                    mr = t_feat[torch.tensor(rmask)].mean(dim=0, keepdim=True)
                    for i in range(n):
                        if fl[i].item() < 0: target[i] = mr.squeeze(0)
                loss = torch.tensor(0.0, device=s_feat.device, requires_grad=True)
                for i in range(n):
                    d = F.mse_loss(s_feat[i], target[i])
                    loss = loss + d if fl[i].item() > 0 else loss + fa * d
                loss = loss / n

            elif method == 'learn_noise':
                im_t = _get_inner(teacher)
                s_feat = _enc_fwd(im, vol)
                with torch.no_grad(): t_feat = _enc_fwd(im_t, vol)
                n = s_feat.shape[0]; target = t_feat.clone()
                for i in range(n):
                    if fl[i].item() < 0:
                        target[i] = torch.randn_like(t_feat[i]) * s_feat[i].detach().std().item() + s_feat[i].detach().mean().item()
                loss = torch.tensor(0.0, device=s_feat.device, requires_grad=True)
                for i in range(n):
                    d = F.mse_loss(s_feat[i], target[i])
                    loss = loss + d if fl[i].item() > 0 else loss + fa * d
                loss = loss / n

            loss.backward(); opt.step()
        if (ep+1) % 10 == 0: print(f'    {method} epoch {ep+1}/{epochs}')
    elapsed = time.time() - t0
    peak_mb = get_peak_gpu_mb()
    _save(model, opt, epochs-1, sf, method)
    print(f'  {method} done: {elapsed:.1f}s  Peak GPU: {peak_mb:.0f} MB ({peak_mb/1024:.2f} GB)')
    return elapsed, peak_mb

# ==================== TESTING ==================== #
def test_model(model, dl, args):
    model.eval(); results = []
    with torch.no_grad():
        for bid, (vol, lm, fl, sn) in enumerate(dl):
            if not args.no_cuda: vol = vol.cuda()
            probs = F.softmax(model(vol), dim=1)
            bs, nc, md, mh, mw = probs.shape
            for i in range(bs):
                pp = probs[i].cpu().numpy(); pm = np.argmax(pp, axis=0)
                gt = lm[i].numpy()
                if gt.ndim == 4: gt = gt.reshape(gt.shape[1], gt.shape[2], gt.shape[3])
                gt_r = ndimage.interpolation.zoom(gt, [md/gt.shape[0], mh/gt.shape[1], mw/gt.shape[2]], order=0)
                dices = seg_eval(pm, gt_r, list(range(nc)))
                gt_oh = np.zeros_like(pp)
                for c in range(nc): gt_oh[c] = (gt_r == c).astype(np.float32)
                mae = np.mean(np.abs(pp - gt_oh))
                results.append({'subject': sn[i], 'category': 'FORGET' if fl[i].item() < 0 else 'RETAIN',
                                'dice': np.mean(dices[1:]), 'mae': mae})
    return results

def summarize(results):
    rd = [r['dice'] for r in results if r['category'] == 'RETAIN']
    fd = [r['dice'] for r in results if r['category'] == 'FORGET']
    rm = [r['mae'] for r in results if r['category'] == 'RETAIN']
    fm = [r['mae'] for r in results if r['category'] == 'FORGET']
    return (np.mean(rd) if rd else 0, np.mean(fd) if fd else 0,
            np.mean(rm) if rm else 0, np.mean(fm) if fm else 0)

# ==================== MAIN ==================== #
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Full Unlearning Comparison with Timing')
    parser.add_argument('--data_root', default=os.path.join(SCRIPT_DIR, 'datasets', 'data'))
    parser.add_argument('--img_list', default=os.path.join(SCRIPT_DIR, 'datasets', 'data', 'train.txt'))
    parser.add_argument('--n_seg_classes', default=2, type=int)
    parser.add_argument('--input_D', default=56, type=int)
    parser.add_argument('--input_H', default=448, type=int)
    parser.add_argument('--input_W', default=448, type=int)
    parser.add_argument('--resnet_shortcut', default='B', type=str)
    parser.add_argument('--no_cuda', action='store_true')
    parser.add_argument('--gpu_id', nargs='+', type=int, default=[0])
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--manual_seed', default=1, type=int)
    parser.add_argument('--forget_alpha', type=float, default=0.5)
    parser.add_argument('--forget_subjects', nargs='+', default=['74.nii.gz', '75.nii.gz'])
    parser.add_argument('--ckpt', type=str, default=None)
    parser.add_argument('--unlearn_lr', type=float, default=0.0001)
    parser.add_argument('--n_epochs', type=int, default=50, help='Epochs for unlearning methods')
    parser.add_argument('--retrain_epochs', type=int, default=110, help='Epochs for retrain baseline')
    parser.add_argument('--skip_retrain', action='store_true', help='Skip retrain if already done')
    parser.add_argument('--methods', nargs='+', default=['retain_label','noisy_label','random_encoder',
        'fix_decoder','learn_others','max_loss','learn_noise'])
    args = parser.parse_args()

    if not args.no_cuda: os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id[0])
    if args.ckpt is None:
        args.ckpt = os.path.join(SCRIPT_DIR, 'trails', 'models', 'resnet_50_epoch_110_batch_0.pth.tar')
    args.phase = 'train'
    torch.manual_seed(args.manual_seed)

    sf = os.path.join(SCRIPT_DIR, 'trails', 'models', 'resnet_50')
    os.makedirs(os.path.join(SCRIPT_DIR, 'outputs'), exist_ok=True)

    # Full dataset for testing
    ds_full = BrainS18UnlearnDataset(args.data_root, args.img_list, args, forget_subjects=args.forget_subjects)
    dl_test = DataLoader(ds_full, batch_size=1, shuffle=False, num_workers=0, pin_memory=not args.no_cuda)
    # Shuffled for training
    dl_train = DataLoader(ds_full, batch_size=1, shuffle=True, num_workers=args.num_workers, pin_memory=not args.no_cuda)

    all_results = {}
    fa = args.forget_alpha
    gpu_name = get_gpu_name()
    print(f'\n  GPU: {gpu_name}')

    # ---- 0. BASELINE (original 110-epoch model) ---- #
    print(f'\n{"="*60}\n  BASELINE (110-epoch pretrained)\n{"="*60}')
    model_base = build_model(args)
    model_base = load_ckpt(model_base, args.ckpt)
    res = test_model(model_base, dl_test, args)
    s = summarize(res)
    all_results['Baseline'] = {'ret_dice': s[0], 'fgt_dice': s[1], 'ret_mae': s[2], 'fgt_mae': s[3],
                                'time_s': 0.0, 'epochs': 110, 'gpu_mb': 0.0}
    print(f'  Retain Dice={s[0]:.4f}  Forget Dice={s[1]:.4f}  Dice Gap={s[0]-s[1]:+.4f}')
    del model_base; torch.cuda.empty_cache()

    # ---- 1. RETRAIN FROM SCRATCH ---- #
    retrain_ckpt = f'{sf}_retrain_epoch_{args.retrain_epochs-1}.pth.tar'
    if not args.skip_retrain:
        rt_time, rt_gpu = do_retrain(args, sf)
    else:
        rt_time, rt_gpu = 0.0, 0.0
        print(f'\n  [SKIP] Retrain skipped, using existing: {retrain_ckpt}')

    if os.path.isfile(retrain_ckpt):
        model_rt = build_model(args)
        model_rt = load_ckpt(model_rt, retrain_ckpt)
        res = test_model(model_rt, dl_test, args)
        s = summarize(res)
        all_results['Retrain'] = {'ret_dice': s[0], 'fgt_dice': s[1], 'ret_mae': s[2], 'fgt_mae': s[3],
                                   'time_s': rt_time, 'epochs': args.retrain_epochs, 'gpu_mb': rt_gpu}
        print(f'  Retrain: Retain Dice={s[0]:.4f}  Forget Dice={s[1]:.4f}  Gap={s[0]-s[1]:+.4f}')
        del model_rt; torch.cuda.empty_cache()

    # ---- 2. EACH UNLEARNING METHOD ---- #
    NEEDS_TEACHER = ['fix_decoder', 'learn_others', 'learn_noise']

    for method in args.methods:
        print(f'\n{"="*60}\n  METHOD: {method} (alpha={fa}, epochs={args.n_epochs})\n{"="*60}')
        model = build_model(args)
        model = load_ckpt(model, args.ckpt)

        teacher = None
        if method in NEEDS_TEACHER:
            teacher = copy.deepcopy(model); teacher.eval()
            for p in teacher.parameters(): p.requires_grad = False

        if method == 'fix_decoder':
            im = _get_inner(model)
            for p in im.conv_seg.parameters(): p.requires_grad = False
            enc_params = [p for n, p in im.named_parameters() if p.requires_grad]
            opt = torch.optim.Adam(enc_params, lr=args.unlearn_lr, weight_decay=1e-4)
        else:
            opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                                   lr=args.unlearn_lr, weight_decay=1e-4)
        sched = lr_scheduler.ExponentialLR(opt, gamma=0.99)

        elapsed, gpu_mb = do_unlearn(method, dl_train, model, teacher, opt, sched,
                                      args.n_epochs, sf, args, fa)

        # Fix decoder: restore grad
        if method == 'fix_decoder':
            for p in _get_inner(model).conv_seg.parameters(): p.requires_grad = True

        # Test
        res = test_model(model, dl_test, args)
        s = summarize(res)
        all_results[method] = {'ret_dice': s[0], 'fgt_dice': s[1], 'ret_mae': s[2], 'fgt_mae': s[3],
                                'time_s': elapsed, 'epochs': args.n_epochs, 'gpu_mb': gpu_mb}
        print(f'  {method}: Retain Dice={s[0]:.4f}  Forget Dice={s[1]:.4f}  '
              f'Gap={s[0]-s[1]:+.4f}  Time={elapsed:.1f}s')

        del model, teacher; torch.cuda.empty_cache()

    # ==================== FINAL COMPARISON TABLE ==================== #
    print(f'\n\n{"="*120}')
    print(f'  FINAL COMPARISON TABLE  (alpha={fa})  GPU: {gpu_name}')
    print(f'{"="*120}')
    header = (f'{"Method":<18} {"Epochs":>6} {"Ret Dice":>9} {"Fgt Dice":>9} {"Dice Gap":>9} '
              f'{"Ret MAE":>8} {"Fgt MAE":>8} {"MAE Gap":>8} {"Time(s)":>8} {"GPU(MB)":>8} {"GPU(GB)":>8} {"Speedup":>8}')
    print(header)
    print('-' * 120)

    retrain_time = all_results.get('Retrain', {}).get('time_s', 1.0) or 1.0

    for name, r in all_results.items():
        dg = r['ret_dice'] - r['fgt_dice']
        mg = r['fgt_mae'] - r['ret_mae']
        gpu_mb = r.get('gpu_mb', 0.0)
        gpu_gb = gpu_mb / 1024
        speedup = retrain_time / max(r['time_s'], 0.01) if name != 'Baseline' else '-'
        sp_str = f'{speedup:.1f}x' if isinstance(speedup, float) else speedup
        print(f'{name:<18} {r["epochs"]:>6} {r["ret_dice"]:>9.4f} {r["fgt_dice"]:>9.4f} '
              f'{dg:>+9.4f} {r["ret_mae"]:>8.4f} {r["fgt_mae"]:>8.4f} {mg:>+8.4f} '
              f'{r["time_s"]:>8.1f} {gpu_mb:>8.0f} {gpu_gb:>8.2f} {sp_str:>8}')

    print(f'{"="*120}\n')

    # Save results
    out_path = os.path.join(SCRIPT_DIR, 'outputs', 'full_comparison.json')
    txt_path = os.path.join(SCRIPT_DIR, 'outputs', 'full_comparison.txt')

    # TXT table
    with open(txt_path, 'w') as f:
        f.write(f'GPU: {gpu_name}\n')
        f.write(f'alpha={fa}  unlearn_epochs={args.n_epochs}  retrain_epochs={args.retrain_epochs}\n\n')
        f.write(header + '\n' + '-'*120 + '\n')
        for name, r in all_results.items():
            dg = r['ret_dice'] - r['fgt_dice']
            mg = r['fgt_mae'] - r['ret_mae']
            gpu_mb = r.get('gpu_mb', 0.0)
            gpu_gb = gpu_mb / 1024
            sp = retrain_time / max(r['time_s'], 0.01) if name != 'Baseline' else 0
            f.write(f'{name:<18} {r["epochs"]:>6} {r["ret_dice"]:>9.4f} {r["fgt_dice"]:>9.4f} '
                    f'{dg:>+9.4f} {r["ret_mae"]:>8.4f} {r["fgt_mae"]:>8.4f} {mg:>+8.4f} '
                    f'{r["time_s"]:>8.1f} {gpu_mb:>8.0f} {gpu_gb:>8.2f} {sp:>8.1f}x\n')

    # JSON with metadata
    all_results['_meta'] = {'gpu': gpu_name, 'alpha': fa, 'unlearn_epochs': args.n_epochs, 'retrain_epochs': args.retrain_epochs}
    
    class NpEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super(NpEncoder, self).default(obj)

    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2, cls=NpEncoder)

    print(f'Results saved: {out_path}')
    print(f'Results saved: {txt_path}')
