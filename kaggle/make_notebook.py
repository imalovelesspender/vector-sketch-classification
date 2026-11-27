#!/usr/bin/env python
"""Build the self-contained Kaggle/Colab notebook for the stroke-3 Transformer ablations.

Reuse, not rewrite: the notebook embeds VERBATIM source of
  * notebooks/archive/transformer_stroke3_local_completed_10epochs.ipynb cells 1,5,7,9,11
    (setup/CFG, CachedSplit, model, model checks, run_epoch/train_local), and
  * data_preprocessing/preprocess.ipynb (branch data-preprocessing) cell 7 functions
    pack_sequences / uniform_scale,
together with their SHA-256 hashes, which are re-checked at runtime before exec.
The seed-42 sampling replicates psc_run/run_processed.py PreparedDataset exactly.
Usage: make_notebook.py PREPROCESS_IPYNB OUT_IPYNB
"""
import hashlib, json, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TNB = REPO / 'notebooks/archive/transformer_stroke3_local_completed_10epochs.ipynb'
TCELLS = {1: '237e390f1a77518c17ee1dbb3084536fc225ede2b458dba4c5dd619b8f68540f',
          5: 'ad088d6b4461d0b160344bf7e1d0a328b63dc97cbef3cbe056426f54cc516809',
          7: '68dbf09a2572444db4a86c5f451b8d9733d786c974d48b9ae3c7504cd23a94b7',
          9: '14d15dcd73f7d9c7b0b9ebe8eadfe57548ef785eec58d884d60f4e9ddc95551e',
          11: 'b46fa744f3f68c5efb288294c5fac52caf272c526e41e5fc29118e249381b8a3'}
PCELL7 = 'c55188a04376ea7800a121d62d04298f4ef316482523e35dbe4247ea1c0ec980'
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()

tnb = json.loads(TNB.read_text())
cells = {}
for i, h in TCELLS.items():
    src = ''.join(tnb['cells'][i]['source'])
    assert sha(src) == h, i
    cells[str(i)] = src
pnb = json.loads(Path(sys.argv[1]).read_text())
p7 = ''.join(pnb['cells'][7]['source'])
assert sha(p7) == PCELL7
cells['prep7'] = p7
categories = json.loads((REPO / 'experiments/lstm_baseline_reference/baseline_config.json').read_text())['data']['categories']
assert len(categories) == 345 and categories == sorted(categories)

EMBED = json.dumps(dict(cells=cells, hashes={**{str(k): v for k, v in TCELLS.items()}, 'prep7': PCELL7},
                        categories=categories))

md = lambda s: dict(cell_type='markdown', metadata={}, source=s.strip('\n').splitlines(True))
code = lambda s: dict(cell_type='code', metadata={}, execution_count=None, outputs=[],
                      source=s.strip('\n').splitlines(True))

C = []
C.append(md(r'''
# Stroke-3 (point-based) Transformer: depth / heads / width ablation — Kaggle or Colab

Owner: Mae Cui (Team 21, 11-785). Branch `mae/transformer-depth-heads`.

**What this notebook does, top to bottom ("Save & Run All" runs everything):**
1. Rebuilds the original 345-class point-based dataset from the official Sketch-RNN `.full.npz`
   archives (Google's public bucket) using Sihui's preprocessing code (embedded verbatim, hash-checked),
   and the seed-42 BiLSTM-baseline sampler (5,000 train / 500 valid per class, length ≤ 250).
2. **Verifies** against the earlier experiments and stops on any mismatch: training-fit coordinate scale,
   total split counts, and the SHA-256 of the exact ordered train/valid sample-ID lists used by
   the BiLSTM-256 baseline. **The test split is never loaded.**
3. Smoke test on GPU (model checks, real-data steps, checkpoint round trip, speed estimate).
4. Trains the runs on every visible GPU in parallel with the archived notebook's own
   `train_local()` (AdamW 3e-4, wd 0.01, batch 128, 10 epochs, 5% warmup + cosine, clip 1.0, seed 42,
   bf16 autocast when supported, best.pt by validation top-1). `last.pt`, `best.pt` and `history.json`
   (loss, top-1, top-5, seconds) are written after **every** epoch.
5. Resumes automatically from `last.pt` (same session, or a previous Kaggle version attached as input).

Original five runs: 4L/4H (baseline), 2L/4H, 6L/4H, 4L/2H, 4L/8H, all d_model 128, FFN 384.
**Additional** width runs (separate `width_extra_*` names): d_model 64 (FFN 192) and 192 (FFN 576).
'''))

C.append(code(r'''
# ---- Settings -------------------------------------------------------------------------
import os, sys, json, time, glob, gzip, hashlib, shutil, subprocess, base64, math
from pathlib import Path
PLATFORM = 'kaggle' if Path('/kaggle').is_dir() else ('colab' if Path('/content').is_dir() else 'local')
RUNS = [  # (name, layers, heads, d_model) in priority order
    ('L4_H4_D128', 4, 4, 128),   # baseline, ~parameter-matched to BiLSTM-256
    ('L2_H4_D128', 2, 4, 128),
    ('L6_H4_D128', 6, 4, 128),
    ('L4_H2_D128', 4, 2, 128),
    ('L4_H8_D128', 4, 8, 128),
]
RUN_WIDTH_EXTRA = True           # ADDITIONAL width ablation, reported separately
WIDTH_EXTRA = [('width_extra_L4_H4_D64', 4, 4, 64), ('width_extra_L4_H4_D192', 4, 4, 192)]
PRECISION = 'notebook'           # 'notebook' = archived rule (bf16 autocast iff supported); 'fp32' forces float32
WALL_BUDGET_HOURS = 11.4 if PLATFORM == 'kaggle' else 23.0   # stop cleanly before Kaggle's 12 h limit
USE_DRIVE = True                 # Colab only: keep runs on Google Drive so they survive disconnects
SOURCE_GIT = dict(branch='mae/transformer-depth-heads', generated_from='660c3df+kaggle notebook',
                  preprocessing_branch='data-preprocessing@a2153dd')

if PLATFORM == 'kaggle':
    WORK = Path('/kaggle/working/vsc')
elif PLATFORM == 'colab':
    if USE_DRIVE:
        from google.colab import drive; drive.mount('/content/drive')
        WORK = Path('/content/drive/MyDrive/vsc_transformer_ablation')
    else:
        WORK = Path('/content/vsc')
else:
    WORK = Path.cwd() / 'vsc'
SRC_DIR = Path('/tmp/sketchrnn')             # raw archives: scratch disk, not saved output
CACHE = WORK / 'data/experiment_345_seed42'
RUNS_DIR = WORK / 'runs'
for p in (WORK / 'src', RUNS_DIR / 'logs', SRC_DIR):
    p.mkdir(parents=True, exist_ok=True)
import torch, numpy as np
NGPU = torch.cuda.device_count()
print('Platform:', PLATFORM, '| work dir:', WORK, '| GPUs:', NGPU,
      [torch.cuda.get_device_name(i) for i in range(NGPU)], '| torch', torch.__version__, '| numpy', np.__version__)
assert NGPU >= 1, 'No GPU visible. Kaggle: Settings -> Accelerator -> GPU T4 x2. Colab: Runtime -> Change runtime type -> GPU.'
'''))

C.append(md('## 1. Embedded, hash-checked source from the repository (not rewritten)'))
C.append(code('EMBEDDED = json.loads(base64.b64decode(\n"' +
              __import__('base64').b64encode(EMBED.encode()).decode() + '"\n).decode())\n' + r'''
for key, expected in EMBEDDED['hashes'].items():
    got = hashlib.sha256(EMBEDDED['cells'][key].encode()).hexdigest()
    assert got == expected, f'Embedded source {key} hash mismatch'
CATEGORIES = EMBEDDED['categories']
(WORK / 'embedded_sources.json').write_text(json.dumps(EMBEDDED))
print('Verified', len(EMBEDDED['hashes']), 'embedded source cells;', len(CATEGORIES), 'categories')
'''))

C.append(md(r'''
## 2. Rebuild and verify the 345-class point-based data (train + valid only)

Reuses a verified cache if one exists in the work dir or in an attached Kaggle input
(e.g. the output of a previous version of this notebook). Otherwise downloads 345 `.full.npz`
archives (6.45 GiB, MD5-checked) and builds it (~20-40 min, CPU-bound). Any mismatch stops the notebook.
'''))
C.append(code(r'''
EXPECTED = dict(  # from the earlier 345-class experiments (directionality preflight report)
    scale=0.12035210854952101,               # Sihui's training-fit coordinate std (manifest)
    train_total=43988874, valid_total=862500,  # full-archive split sizes
    train_ids_sha256='67e6b8afdbd1d09ece950dd56fa1f03e1495aa12423763a3e6baf9165552bf0b',
    valid_ids_sha256='97160becfbfc1101c3a212d64ff5b57d3ce90b337091de026a7a0565e4e21da7')
PER_CLASS = {'train': 5000, 'valid': 500}; MAX_LEN = 250; SEED = 42

def cache_ok(folder):
    try:
        for split in PER_CLASS:
            meta = json.loads((Path(folder) / split / 'metadata.json').read_text())
            if meta['sample_ids_json_sha256'] != EXPECTED[f'{split}_ids_sha256'] or meta['categories'] != CATEGORIES:
                return False
            for n in ('points.npy', 'offsets.npy', 'labels.npy'):
                if not (Path(folder) / split / n).is_file(): return False
        return True
    except Exception:
        return False

if not cache_ok(CACHE):
    found = [Path(p).parents[1] for p in glob.glob('/kaggle/input/**/experiment_345_seed42/train/metadata.json', recursive=True)]
    found = [f for f in found if cache_ok(f)]
    if found:
        if CACHE.is_symlink() or CACHE.exists():
            shutil.rmtree(CACHE) if CACHE.is_dir() and not CACHE.is_symlink() else CACHE.unlink()
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.symlink_to(found[0], target_is_directory=True)
        print('Using verified cache from input:', found[0])

if cache_ok(CACHE):
    print('Verified cache present:', CACHE)
else:
    from urllib.parse import urlencode, quote
    from urllib.request import urlopen
    from concurrent.futures import ThreadPoolExecutor
    ns_prep = {'np': np}
    p7 = EMBEDDED['cells']['prep7']
    exec(p7[:p7.index('points, offsets, lengths = pack_sequences([example')], ns_prep)   # pack_sequences
    exec(p7[p7.index('def uniform_scale'):p7.index('# Geometrically identical')], ns_prep)  # uniform_scale
    pack_sequences, uniform_scale = ns_prep['pack_sequences'], ns_prep['uniform_scale']

    inventory, token = [], None
    while True:
        q = {'prefix': 'sketchrnn/', 'maxResults': 1000}
        if token: q['pageToken'] = token
        page = json.load(urlopen('https://storage.googleapis.com/storage/v1/b/quickdraw_dataset/o?' + urlencode(q), timeout=120))
        inventory += [i for i in page.get('items', []) if i['name'].endswith('.npz')]
        token = page.get('nextPageToken')
        if not token: break
    full = {Path(i['name']).name[:-len('.full.npz')]: i for i in inventory if i['name'].endswith('.full.npz')}
    standard = sorted(Path(i['name']).name[:-len('.npz')] for i in inventory if not i['name'].endswith('.full.npz'))
    assert standard == CATEGORIES and sorted(full) == CATEGORIES, 'Category list differs from the baseline'

    def md5b64(path):
        h = hashlib.md5()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
        return base64.b64encode(h.digest()).decode()
    def download(cat):
        item, path = full[cat], SRC_DIR / f'{cat}.full.npz'
        if path.exists() and path.stat().st_size == int(item['size']) and md5b64(path) == item['md5Hash']:
            return
        for attempt in range(4):
            try:
                tmp = path.with_suffix('.part')
                with urlopen('https://storage.googleapis.com/quickdraw_dataset/' + quote(item['name']), timeout=300) as r, open(tmp, 'wb') as f:
                    shutil.copyfileobj(r, f, 1 << 22)
                assert tmp.stat().st_size == int(item['size']) and md5b64(tmp) == item['md5Hash'], 'checksum'
                tmp.replace(path); return
            except Exception as e:
                if attempt == 3: raise
                time.sleep(3)
    t0 = time.time()
    with ThreadPoolExecutor(16) as pool:
        for k, _ in enumerate(pool.map(download, CATEGORIES), 1):
            if k % 50 == 0 or k == 345: print(f'downloaded {k}/345 ({time.time()-t0:.0f}s)', flush=True)

    def load_category(cat):  # Sihui's per-split processing, minus the final division by the global scale
        out = {}
        with np.load(SRC_DIR / f'{cat}.full.npz', allow_pickle=True, encoding='latin1') as archive:
            for split in ('train', 'valid'):              # the test split is never read
                points, offsets, lengths = pack_sequences(archive[split])
                points = uniform_scale(points, offsets)
                out[split] = (points, offsets, lengths)
        xy = out['train'][0][:, :2]
        stats = (xy.size, float(np.sum(xy, dtype=np.float64)), float(np.einsum('ij,ij->', xy, xy, dtype=np.float64)))
        return out, stats

    rngs = {s: np.random.default_rng(SEED) for s in PER_CLASS}   # one generator per split, as in PreparedDataset
    sel = {s: dict(points=[], lengths=[], ids=[], labels=[]) for s in PER_CLASS}
    count = total = square = 0.0; count = 0; totals = {s: 0 for s in PER_CLASS}; min_eligible = {s: 10**9 for s in PER_CLASS}
    t0 = time.time()
    with ThreadPoolExecutor(4) as pool:
        futures = {}
        for idx in range(min(4, 345)): futures[idx] = pool.submit(load_category, CATEGORIES[idx])
        for idx, cat in enumerate(CATEGORIES):
            data, (n, s1, s2) = futures.pop(idx).result()
            if idx + 4 < 345: futures[idx + 4] = pool.submit(load_category, CATEGORIES[idx + 4])
            count += n; total += s1; square += s2          # same order/precision as preprocess.ipynb
            for split, limit in PER_CLASS.items():
                points, offsets, lengths = data[split]
                totals[split] += len(lengths)
                selected = np.flatnonzero(lengths > 0)
                selected = selected[lengths[selected] <= MAX_LEN]
                min_eligible[split] = min(min_eligible[split], len(selected))
                if len(selected) > limit:
                    selected = np.sort(rngs[split].choice(selected, limit, replace=False))
                assert len(selected) == limit, (cat, split, len(selected))
                l_sel, s_sel = lengths[selected], offsets[selected]
                gidx = np.repeat(s_sel - np.concatenate(([0], np.cumsum(l_sel)[:-1])), l_sel) + np.arange(int(l_sel.sum()))
                sel[split]['points'].append(points[gidx])      # copy; frees the full category arrays
                sel[split]['lengths'].append(lengths[selected])
                sel[split]['ids'] += [f'{cat}/full/{split}/{i}' for i in selected]
                sel[split]['labels'].append(np.full(limit, idx, dtype=np.int64))
            del data
            if (idx + 1) % 25 == 0 or idx == 344: print(f'processed {idx+1}/345 ({time.time()-t0:.0f}s)', flush=True)
    variance = square / count - (total / count) ** 2
    scale = float(np.sqrt(max(variance, 0)))
    report = dict(scale=scale, scale_expected=EXPECTED['scale'], scale_exact_match=scale == EXPECTED['scale'],
                  train_total=totals['train'], valid_total=totals['valid'], min_eligible=min_eligible)
    print(json.dumps(report, indent=1))
    assert abs(scale - EXPECTED['scale']) <= 1e-12 * EXPECTED['scale'], 'Training-fit scale differs from earlier preprocessing'
    assert totals['train'] == EXPECTED['train_total'] and totals['valid'] == EXPECTED['valid_total'], 'Split sizes differ'
    for split, limit in PER_CLASS.items():
        ids = sel[split]['ids']
        ids_sha = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        assert ids_sha == EXPECTED[f'{split}_ids_sha256'], f'{split}: ordered sample IDs differ from the BiLSTM-256 baseline'
        assert len(ids) == len(set(ids)) == 345 * limit
        points = np.concatenate(sel[split]['points']).astype(np.float32)
        points[:, :2] /= scale                                       # Sihui's normalization step
        lengths = np.concatenate(sel[split]['lengths']).astype(np.int64)
        offsets = np.concatenate(([0], np.cumsum(lengths))).astype(np.int64)
        labels = np.concatenate(sel[split]['labels'])
        assert np.isfinite(points).all() and np.isin(points[:, 2], [0, 1]).all() and lengths.max() <= MAX_LEN
        assert np.all(np.bincount(labels, minlength=345) == limit)
        folder = CACHE / split; folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / 'points.npy', points); np.save(folder / 'offsets.npy', offsets); np.save(folder / 'labels.npy', labels)
        with gzip.open(folder / 'sample_ids.txt.gz', 'wt', encoding='utf-8') as f: f.write(''.join(x + '\n' for x in ids))
        meta = dict(split=split, per_class=limit, max_length=MAX_LEN, seed=SEED, categories=CATEGORIES,
                    samples=len(ids), points=int(len(points)), sample_ids_json_sha256=ids_sha,
                    sample_ids_txt_sha256=hashlib.sha256(''.join(x + '\n' for x in ids).encode()).hexdigest(),
                    coordinate_scale=scale, verification=report,
                    source='sketchrnn *.full.npz (MD5-checked) + preprocess.ipynb v2 + run_processed.py sampling')
        (folder / 'metadata.json').write_text(json.dumps(meta, indent=1))
        print(f'{split}: {len(ids):,} sketches, {len(points):,} points; EXACT baseline sample IDs verified', flush=True)
        del points, lengths, offsets, labels
    del sel
    shutil.rmtree(SRC_DIR, ignore_errors=True)
    assert cache_ok(CACHE)

DATA_AUDIT = {s: {k: v for k, v in json.loads((CACHE / s / 'metadata.json').read_text()).items() if k != 'categories'}
              for s in PER_CLASS}
(WORK / 'data_audit.json').write_text(json.dumps(DATA_AUDIT, indent=1))
print('Data ready and verified. Test split: not loaded.')
'''))

RUNNER = r'''
"""One training run. Executes the archived notebook cells verbatim (hash-checked) with CFG overrides."""
import argparse, json, hashlib, math, os, sys, time
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True); ap.add_argument('--layers', type=int, required=True)
ap.add_argument('--heads', type=int, required=True); ap.add_argument('--dim', type=int, required=True)
ap.add_argument('--work', required=True); ap.add_argument('--mode', choices=['smoke', 'train'], default='train')
ap.add_argument('--precision', default='notebook'); ap.add_argument('--source-git', default='{}')
args = ap.parse_args()
os.environ.setdefault('TQDM_DISABLE', '1'); os.environ.setdefault('MPLBACKEND', 'Agg')
WORK = Path(args.work).resolve()
E = json.loads((WORK / 'embedded_sources.json').read_text())
for k, h in E['hashes'].items():
    assert hashlib.sha256(E['cells'][k].encode()).hexdigest() == h, k
SUBS = [("ROOT/'results'/('transformer_stroke3_local_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')))", "OUTPUT_DIR)"),
        ("architecture='stroke3-sinusoidal-cls-4x128-h4-ff384',",
         "architecture=f\"stroke3-sinusoidal-cls-{CFG['layers']}x{CFG['dim']}-h{CFG['heads']}-ff{CFG['ff_dim']}\",")]
c11 = E['cells']['11']
for old, new in SUBS:
    assert c11.count(old) == 1; c11 = c11.replace(old, new)
FIXED = dict(seed=42, epochs=10, batch_size=128, lr=3e-4, weight_decay=0.01, warmup_fraction=0.05,
             grad_clip=1.0, dim=128, heads=4, layers=4, ff_dim=384, dropout=0.1, max_length=250)
os.chdir(WORK)   # cell 1 finds ROOT = folder with data/experiment_345_seed42 and src/
ns = {'__name__': '__notebook__', 'In': [E['cells'][k] for k in ('1', '5', '7', '9')] + [c11]}
exec(compile(E['cells']['1'], 'nb_cell_1', 'exec'), ns)
CFG = ns['CFG']; torch = ns['torch']
assert all(CFG[k] == v for k, v in FIXED.items()), 'archived CFG changed'
CFG.update(layers=args.layers, heads=args.heads, dim=args.dim, ff_dim=3 * args.dim)
ns['seed_all'](CFG['seed'])
if args.precision == 'fp32': ns['USE_BF16'] = False
ns['CATEGORIES'] = E['categories']
ns['DATA_AUDIT'] = json.loads((WORK / 'data_audit.json').read_text())
exec(compile(E['cells']['5'], 'nb_cell_5', 'exec'), ns)
exec(compile(E['cells']['7'], 'nb_cell_7', 'exec'), ns)
assert ns['MODEL_CFG'] == {k: CFG[k] for k in ['dim', 'heads', 'layers', 'ff_dim', 'dropout', 'max_length']}
exec(compile(E['cells']['9'], 'nb_cell_9', 'exec'), ns)   # synthetic model checks
exec(compile(c11, 'nb_cell_11', 'exec'), ns)
params = sum(p.numel() for p in ns['model'].parameters() if p.requires_grad)
F = ns['F']; dev = ns['DEVICE']
info = dict(name=args.name, layers=args.layers, heads=args.heads, d_model=args.dim, ff_dim=3 * args.dim,
            extra_width_ablation=args.name.startswith('width_extra'), trainable_parameters=params, cfg=dict(CFG),
            precision='bfloat16 autocast' if ns['USE_BF16'] else 'float32', precision_setting=args.precision,
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', torch=torch.__version__, source_git=json.loads(args.source_git),
            data_audit=ns['DATA_AUDIT'], test_split_used=False, code='archived notebook cells 1,5,7,9,11 (hash-checked)')
print(json.dumps({k: info[k] for k in ('name', 'layers', 'heads', 'd_model', 'trainable_parameters', 'precision', 'gpu')}), flush=True)

sync = lambda: torch.cuda.synchronize() if torch.cuda.is_available() else None
if args.mode == 'smoke':
    out = WORK / 'runs' / 'smoke'; out.mkdir(parents=True, exist_ok=True)
    res = {}
    for prec in ('bf16', 'fp32'):
        ns['USE_BF16'] = prec == 'bf16' and torch.cuda.is_bf16_supported()
        if prec == 'bf16' and not ns['USE_BF16']: continue
        ns['seed_all'](CFG['seed']); model = ns['make_model']()
        opt = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=CFG['weight_decay'])
        model.train(); losses = []; t = None
        for i, (x, lengths, labels) in enumerate(ns['train_data'].batches(CFG['batch_size'], shuffle=True, seed=CFG['seed'] + 1)):
            if i == 5: sync(); t = time.perf_counter()
            if i >= 45: break
            opt.zero_grad(set_to_none=True)
            with ns['autocast_context']():
                logits = model(x, lengths); loss = F.cross_entropy(logits, labels)
            assert logits.shape == (len(labels), 345) and torch.isfinite(loss)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True); opt.step()
            losses.append(float(loss))
        sync(); sps = (time.perf_counter() - t) / 40
        model.eval(); x, lengths, labels = next(ns['valid_data'].batches(CFG['batch_size']))
        with torch.inference_mode(), ns['autocast_context']():
            v = model(x, lengths).float()
        ns['save_checkpoint'](out / f'smoke_{prec}.pt', dict(model_state=model.state_dict()))
        r = ns['make_model'](); r.load_state_dict(torch.load(out / f'smoke_{prec}.pt', map_location='cpu', weights_only=False)['model_state']); r.eval()
        with torch.inference_mode(), ns['autocast_context']():
            torch.testing.assert_close(v, r(x, lengths).float(), atol=1e-5, rtol=1e-5)
        steps = math.ceil(len(ns['train_data']) / CFG['batch_size'])
        res[prec] = dict(sec_per_step=sps, est_train_minutes_per_epoch=sps * steps / 60, first_losses=losses[:3], last_loss=losses[-1])
    info['smoke'] = res
    (out / 'smoke_info.json').write_text(json.dumps(info, indent=1))
    print('SMOKE PASS', json.dumps(res), flush=True)
    sys.exit(0)

out = WORK / 'runs' / args.name
resume = None
if (out / 'last.pt').exists():
    resume = out
    print('RESUMING from', out / 'last.pt', flush=True)
elif out.exists():
    out.rename(out.parent / f'{args.name}_incomplete_{int(time.time())}')
ns['OUTPUT_DIR'] = out
start = time.time()
info.update(status='running', started_unix=start, resumed=resume is not None)
run_dir = ns['train_local'](resume)
hist = ns['read_json'](out / 'history.json')
info.update(status='completed' if len(hist) == CFG['epochs'] else 'stopped', epochs_completed=len(hist),
            best_valid_top1=max(r['valid']['acc'] for r in hist),
            best_epoch=max(hist, key=lambda r: r['valid']['acc'])['epoch'],
            training_seconds=sum(r['train']['seconds'] for r in hist))
(out / 'run_info.json').write_text(json.dumps(info, indent=1))
print('DONE', args.name, info['best_valid_top1'], flush=True)
'''

C.append(md('## 3. Training runner (executes the archived notebook cells verbatim)'))
C.append(code("RUNNER = r'''" + RUNNER.replace("'''", '"""') + "'''\n" + r'''
(WORK / 'run_one.py').write_text(RUNNER)
# Previous Kaggle version attached as input? Bring its run folders back so training resumes.
for last in glob.glob('/kaggle/input/**/runs/*/last.pt', recursive=True):
    src = Path(last).parent; dst = RUNS_DIR / src.name
    if not (dst / 'last.pt').exists():
        if dst.exists(): shutil.rmtree(dst)
        shutil.copytree(src, dst); print('Restored for resume:', dst)
def runner_cmd(name, L, H, D, mode='train'):
    return [sys.executable, '-u', str(WORK / 'run_one.py'), '--name', name, '--layers', str(L), '--heads', str(H),
            '--dim', str(D), '--work', str(WORK), '--mode', mode, '--precision', PRECISION, '--source-git', json.dumps(SOURCE_GIT)]
print('runner written')
'''))

C.append(md('## 4. GPU smoke test (diagnostic only, 40 real training steps; not a result)'))
C.append(code(r'''
r = subprocess.run(runner_cmd('L4_H4_D128', 4, 4, 128, 'smoke'), capture_output=True, text=True,
                   env={**os.environ, 'CUDA_VISIBLE_DEVICES': '0'})
print(r.stdout[-4000:]); print(r.stderr[-4000:])
assert r.returncode == 0 and 'SMOKE PASS' in r.stdout, 'Smoke test failed: fix before training'
'''))

C.append(md('## 5. Launch training on all GPUs (background; one run per GPU at a time)'))
C.append(code(r'''
plan = RUNS + (WIDTH_EXTRA if RUN_WIDTH_EXTRA else [])
def done(name):
    f = RUNS_DIR / name / 'history.json'
    return f.exists() and len(json.loads(f.read_text())) >= 10
todo = [r for r in plan if not done(r[0])]
queues = [todo[g::NGPU] for g in range(NGPU)]
procs = []
for g, q in enumerate(queues):
    if not q: continue
    script = ' && '.join(' '.join(f"'{a}'" for a in runner_cmd(*r)) + f" >> '{RUNS_DIR}/logs/{r[0]}.log' 2>&1" for r in q)
    p = subprocess.Popen(['bash', '-c', script], env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(g)}, start_new_session=True)
    procs.append(p); print(f'GPU {g}:', [r[0] for r in q], 'pid', p.pid)
LAUNCH_TIME = time.time()
'''))

C.append(md('## 6. Monitor (keeps the session alive; prints status every 10 min; stops cleanly at the wall budget)'))
C.append(code(r'''
import signal, csv
def status_rows():
    rows = []
    for name, L, H, D in plan:
        d = RUNS_DIR / name; h = json.loads((d / 'history.json').read_text()) if (d / 'history.json').exists() else []
        info = json.loads((d / 'run_info.json').read_text()) if (d / 'run_info.json').exists() else {}
        params = json.loads((d / 'provenance.json').read_text())['parameters'] if (d / 'provenance.json').exists() else None
        best = max(h, key=lambda r: r['valid']['acc']) if h else None
        st = 'completed' if len(h) >= 10 else ('running/queued' if any(p.poll() is None for p in procs) else ('stopped' if h else 'not started'))
        rows.append(dict(run=name, group='additional width' if name.startswith('width_extra') else 'original five',
                         layers=L, heads=H, d_model=D, ff_dim=3 * D, params=params, epochs_done=len(h), status=st,
                         best_valid_top1=round(100 * best['valid']['acc'], 2) if best else None,
                         best_valid_top5=round(100 * best['valid']['top5_acc'], 2) if best else None,
                         best_epoch=best['epoch'] if best else None,
                         last_valid_top1=round(100 * h[-1]['valid']['acc'], 2) if h else None,
                         train_minutes=round(sum(r['train']['seconds'] for r in h) / 60, 1) if h else 0.0,
                         checkpoint=str(d / 'best.pt') if h else '', log=str(RUNS_DIR / 'logs' / f'{name}.log')))
    return rows
def write_summary():
    rows = status_rows()
    with open(WORK / 'summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (WORK / 'summary.json').write_text(json.dumps(rows, indent=1))
    print(time.strftime('%H:%M:%S'), '| elapsed %.2f h' % ((time.time() - START_TIME) / 3600))
    for r in rows:
        print(f"{r['run']:<24} {r['status']:<15} ep {r['epochs_done']:>2}/10  best top1 {r['best_valid_top1']}  top5 {r['best_valid_top5']}  train {r['train_minutes']} min")
    sys.stdout.flush()
START_TIME = globals().get('START_TIME', LAUNCH_TIME)
while any(p.poll() is None for p in procs):
    if time.time() - START_TIME > WALL_BUDGET_HOURS * 3600:
        print('Wall budget reached: stopping runs; last.pt of each finished epoch is kept for resume.')
        for p in procs:
            if p.poll() is None: os.killpg(p.pid, signal.SIGTERM)
        time.sleep(30); break
    write_summary(); time.sleep(600)
write_summary()
'''))

C.append(md(r'''
## 7. Results table (validation only)
`status`: completed = 10/10 epochs; stopped = has checkpoints but < 10 epochs (**incomplete**, resume it);
not started = queued behind other runs. BiLSTM-256 reference: 711,513 params, 75.19% validation top-1.
'''))
C.append(code(r'''
import pandas as pd
df = pd.DataFrame(status_rows()); display(df)
for name, *_ in plan:
    log = RUNS_DIR / 'logs' / f'{name}.log'
    if log.exists(): print('====', name); print(''.join(log.read_text().splitlines(True)[-6:]))
'''))

nb = dict(cells=C, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                 language_info=dict(name='python')), nbformat=4, nbformat_minor=5)
Path(sys.argv[2]).write_text(json.dumps(nb, indent=1))
print('wrote', sys.argv[2])
