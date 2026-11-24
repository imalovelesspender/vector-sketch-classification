#!/usr/bin/env python
"""Depth / attention-head ablation runner for the stroke-3 Transformer.

Code reuse: HASH-CHECKED IMPORT. The model, data audit, cached batching,
make_model(), model_checks(), run_epoch() and train_local() are executed
directly from the archived notebook
    notebooks/archive/transformer_stroke3_local_completed_10epochs.ipynb
after verifying the SHA-256 of the notebook file and of every cell used.
The notebook itself is never modified.

Only two textual substitutions are applied, both inside train_local() (cell 11),
and both are recorded in run_info.json:
  1. the output directory: a timestamped folder under ROOT/results is replaced
     by --output-dir (which must not exist yet; train_local keeps exist_ok=False);
  2. the hard-coded architecture label '4x128-h4' is replaced by one built from
     the actual CFG, so provenance.json is correct for every ablation setting.

CFG is updated (layers, heads, seed) after cell 1 and BEFORE cell 7 derives
MODEL_CFG and builds the model. RUN_FINAL_TEST is False; the test-evaluation cell
(17) is never executed. Every run starts from fresh weights and a fresh optimizer
(RESUME_DIR=None).

Modes:
  synthetic  notebook's synthetic model checks + parameter count (no data needed)
  smoke      data audit, a few train batches, one valid batch, checkpoint round-trip
  train      data audit + full 10-epoch train_local()
"""
import argparse, hashlib, io, json, os, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / 'notebooks/archive/transformer_stroke3_local_completed_10epochs.ipynb'
NOTEBOOK_SHA256 = 'd0fe53818ae78d36c94b7df278186a8e954b3803f0cda3fec3903db0fb8b814d'
CELL_SHA256 = {
    1: '237e390f1a77518c17ee1dbb3084536fc225ede2b458dba4c5dd619b8f68540f',   # setup, CFG
    3: '7615e527a1ec313b1f0502e342ee541d4665aded96d997bf401b15f3b2dce93d',   # audit_data
    5: 'ad088d6b4461d0b160344bf7e1d0a328b63dc97cbef3cbe056426f54cc516809',   # CachedSplit
    7: '68dbf09a2572444db4a86c5f451b8d9733d786c974d48b9ae3c7504cd23a94b7',   # model, make_model
    9: '14d15dcd73f7d9c7b0b9ebe8eadfe57548ef785eec58d884d60f4e9ddc95551e',   # model_checks
    11: 'b46fa744f3f68c5efb288294c5fac52caf272c526e41e5fc29118e249381b8a3',  # run_epoch, train_local
}
SUBSTITUTIONS = [
    ("ROOT/'results'/('transformer_stroke3_local_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')))",
     "OUTPUT_DIR)"),
    ("architecture='stroke3-sinusoidal-cls-4x128-h4-ff384',",
     "architecture=f\"stroke3-sinusoidal-cls-{CFG['layers']}x{CFG['dim']}-h{CFG['heads']}-ff{CFG['ff_dim']}\","),
]
FIXED = dict(epochs=10, batch_size=128, lr=3e-4, weight_decay=0.01, warmup_fraction=0.05,
             grad_clip=1.0, dim=128, ff_dim=384, dropout=0.1, max_length=250)
RUN_FINAL_TEST = False  # held-out test evaluation stays disabled
RESUME_DIR = None       # fresh weights and optimizer for every run


def sha(b):
    return hashlib.sha256(b).hexdigest()


def load_cells():
    raw = NOTEBOOK.read_bytes()
    if sha(raw) != NOTEBOOK_SHA256:
        raise RuntimeError(f'Notebook hash mismatch: {sha(raw)}')
    nb = json.loads(raw)
    cells = {}
    for i, expected in CELL_SHA256.items():
        src = ''.join(nb['cells'][i]['source'])
        if sha(src.encode()) != expected:
            raise RuntimeError(f'Cell {i} hash mismatch')
        cells[i] = src
    for old, new in SUBSTITUTIONS:
        if cells[11].count(old) != 1:
            raise RuntimeError(f'Substitution target not found exactly once: {old}')
        cells[11] = cells[11].replace(old, new)
    return cells


def git_commit():
    if os.environ.get('GIT_COMMIT'):
        return dict(commit=os.environ['GIT_COMMIT'], source='GIT_COMMIT env',
                    dirty=os.environ.get('GIT_DIRTY'))
    try:
        c = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
        d = subprocess.check_output(['git', '-C', str(REPO), 'status', '--porcelain'], text=True)
        return dict(commit=c, source='git', dirty=bool(d.strip()))
    except Exception as e:
        return dict(commit=None, source=f'unavailable: {e}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['synthetic', 'smoke', 'train'], required=True)
    ap.add_argument('--layers', type=int, required=True)
    ap.add_argument('--heads', type=int, required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--dim', type=int, default=128,
                    help='d_model; width ablation only. ff_dim is scaled to 3*dim (128 -> 384).')
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--project-root', default='.',
                    help='folder holding data/experiment_345_seed42, data/processed_full, results/, src/')
    ap.add_argument('--smoke-train-batches', type=int, default=5)
    args = ap.parse_args()

    out = Path(args.output_dir).resolve()
    if out.exists():
        raise FileExistsError(f'Refusing to reuse existing output directory: {out}')
    os.environ.setdefault('TQDM_DISABLE', '1')
    os.environ.setdefault('MPLBACKEND', 'Agg')

    cells = load_cells()
    root = Path(args.project_root).resolve()
    os.chdir(root)  # cell 1 locates ROOT from the working directory
    ns = {'__name__': '__notebook__', 'In': [cells[i] for i in sorted(cells)]}

    exec(compile(cells[1], 'nb_cell_1', 'exec'), ns)
    if Path(ns['ROOT']).resolve() != root:
        raise RuntimeError(f"Notebook ROOT {ns['ROOT']} != --project-root {root}")
    CFG = ns['CFG']
    for k, v in FIXED.items():
        if CFG[k] != v:
            raise RuntimeError(f'Notebook CFG[{k}]={CFG[k]} differs from fixed {v}')
    CFG.update(layers=args.layers, heads=args.heads, seed=args.seed,
               dim=args.dim, ff_dim=3 * args.dim)                     # before MODEL_CFG
    ns['seed_all'](CFG['seed'])
    ns['OUTPUT_DIR'] = out
    ns['RUN_FINAL_TEST'] = RUN_FINAL_TEST

    torch = ns['torch']
    if args.mode != 'synthetic':
        exec(compile(cells[3], 'nb_cell_3', 'exec'), ns)   # audit_data(); raises on any mismatch
        exec(compile(cells[5], 'nb_cell_5', 'exec'), ns)   # memory-mapped train/valid splits
    exec(compile(cells[7], 'nb_cell_7', 'exec'), ns)       # MODEL_CFG from CFG; builds model
    assert ns['MODEL_CFG']['layers'] == args.layers and ns['MODEL_CFG']['heads'] == args.heads
    assert ns['MODEL_CFG']['dim'] == args.dim and ns['MODEL_CFG']['ff_dim'] == 3 * args.dim
    exec(compile(cells[9], 'nb_cell_9', 'exec'), ns)       # synthetic checks, then fresh model
    exec(compile(cells[11], 'nb_cell_11', 'exec'), ns)     # run_epoch, train_local

    params = sum(p.numel() for p in ns['model'].parameters() if p.requires_grad)
    dev = ns['DEVICE']
    info = dict(
        mode=args.mode, layers=args.layers, heads=args.heads, dim=args.dim, ff_dim=3 * args.dim, seed=args.seed,
        cache_sampling_seed=42, cfg=dict(CFG), model_cfg=dict(ns['MODEL_CFG']),
        trainable_parameters=params, git=git_commit(),
        code_reuse='hash-checked import (exec of archived notebook cells 1,3,5,7,9,11)',
        notebook=str(NOTEBOOK.relative_to(REPO)), notebook_sha256=NOTEBOOK_SHA256,
        cell_sha256=CELL_SHA256, substitutions_in_cell_11=SUBSTITUTIONS,
        run_final_test=RUN_FINAL_TEST, resume_dir=RESUME_DIR,
        device=str(dev), gpu=torch.cuda.get_device_name(0) if dev.type == 'cuda' else None,
        precision='bfloat16 autocast' if ns['USE_BF16'] else 'float32',
        torch=torch.__version__, python=sys.version.split()[0],
        project_root=str(root), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
        slurm_array_task_id=os.environ.get('SLURM_ARRAY_TASK_ID'),
    )
    print(json.dumps({k: info[k] for k in ['mode', 'layers', 'heads', 'dim', 'trainable_parameters',
                                            'device', 'gpu', 'precision', 'git']}), flush=True)

    if args.mode == 'synthetic':
        out.mkdir(parents=True)
        ns['save_json'](out / 'run_info.json', info)
        return

    if args.mode == 'smoke':
        F = ns['F']
        out.mkdir(parents=True)
        ns['seed_all'](CFG['seed'])
        model = ns['make_model']()
        opt = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=CFG['weight_decay'])
        model.train()
        losses = []
        for i, (x, lengths, labels) in enumerate(ns['train_data'].batches(CFG['batch_size'], shuffle=True, seed=CFG['seed'] + 1)):
            if i >= args.smoke_train_batches:
                break
            opt.zero_grad(set_to_none=True)
            with ns['autocast_context']():
                logits = model(x, lengths)
                loss = F.cross_entropy(logits, labels)
            assert logits.shape == (len(labels), 345), logits.shape
            assert torch.isfinite(loss), loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG['grad_clip'], error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss))
        model.eval()
        x, lengths, labels = next(ns['valid_data'].batches(CFG['batch_size']))
        with torch.inference_mode(), ns['autocast_context']():
            v_logits = model(x, lengths).float()
            v_loss = float(F.cross_entropy(v_logits, labels))
        assert v_logits.shape == (len(labels), 345) and torch.isfinite(torch.tensor(v_loss))
        ckpt = out / 'smoke.pt'
        ns['save_checkpoint'](ckpt, dict(model_state=model.state_dict(), optimizer_state=opt.state_dict(), config=CFG))
        restored = ns['make_model']()
        restored.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=False)['model_state'])
        restored.eval()
        with torch.inference_mode(), ns['autocast_context']():
            r_logits = restored(x, lengths).float()
        max_abs_diff = float((v_logits - r_logits).abs().max())
        torch.testing.assert_close(v_logits, r_logits, atol=1e-5, rtol=1e-5)
        info.update(smoke=dict(train_batches=len(losses), train_losses=losses, valid_batch_loss=v_loss,
                               valid_logits_shape=list(v_logits.shape), checkpoint_reload_match=True, reload_max_abs_logit_diff=max_abs_diff,
                               peak_gpu_memory_bytes=torch.cuda.max_memory_allocated() if dev.type == 'cuda' else None),
                    data_audit_passed=True)
        ns['save_json'](out / 'run_info.json', info)
        print('SMOKE PASS', json.dumps(info['smoke']), flush=True)
        return

    # train
    start = time.perf_counter()
    run_dir = ns['train_local'](RESUME_DIR)
    assert Path(run_dir).resolve() == out
    history = ns['read_json'](out / 'history.json')
    info.update(
        data_audit_passed=True,
        wall_seconds=time.perf_counter() - start,
        training_seconds=sum(r['train']['seconds'] for r in history),
        validation_seconds=sum(r['valid']['seconds'] for r in history),
        peak_gpu_memory_bytes=max((r['peak_gpu_memory_bytes'] or 0) for r in history) if history else None,
        best_valid_top1=max(r['valid']['acc'] for r in history),
        best_epoch=max(history, key=lambda r: r['valid']['acc'])['epoch'],
        per_epoch=[dict(epoch=r['epoch'], train_loss=r['train']['loss'], train_top1=r['train']['acc'],
                        train_top5=r['train']['top5_acc'], valid_loss=r['valid']['loss'],
                        valid_top1=r['valid']['acc'], valid_top5=r['valid']['top5_acc'],
                        train_seconds=r['train']['seconds']) for r in history],
    )
    ns['save_json'](out / 'run_info.json', info)
    print('DONE', out, 'best valid top-1', info['best_valid_top1'], flush=True)


if __name__ == '__main__':
    main()
