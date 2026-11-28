"""One held-out test evaluation of the validation-selected reduced-study model.

Selection is frozen before opening test archives. No fitting, tuning or model
ranking uses test. This file is outside the frozen training source directory.
"""
import ast
import base64
from contextlib import nullcontext
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
WORKSPACE=ROOT.parents[1]
sys.path.insert(0,str(WORKSPACE/'work/stroke-gpu-runtime'))
import torch
from torch.nn import functional as F
from .geometry_ablation.data import geometry5
from .geometry_followup.models import Classifier
from .geometry_followup.run import Split,epoch,digest,save

OUT=WORKSPACE/'outputs'
TRAIN_CACHE=OUT/'geometry5_full_cache_20261118'
RUNS=OUT/'geometry5_transformer_reduced_20261127'
CACHE=OUT/'geometry5_test_cache_20261128'
RESULT=OUT/'geometry5_selected_test_20261128'
PREPROCESS=WORKSPACE/'work/sihui-data-20261118'


def freeze_selection():
    summary=json.loads((RUNS/'summary.json').read_text())
    if len(summary)!=4 or not all(x['checkpoint_reload_verified'] and x['epochs']==15 for x in summary):
        raise ValueError('Reduced validation study incomplete')
    winner=max(summary,key=lambda r:r['valid']['top1'])
    checkpoint=RUNS/winner['name']/'best.pt'
    selection=dict(model=winner['name'],rule='maximum validation top1 among four retained 15-epoch configurations',
                   validation=winner['valid'],best_epoch=winner['best_epoch'],parameters=winner['parameters'],
                   checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),
                   validation_summary_sha256=digest(RUNS/'summary.json'),
                   test_used_for_selection=False,created_utc=datetime.now(timezone.utc).isoformat())
    RESULT.mkdir(exist_ok=True)
    file=RESULT/'selection_before_test.json'
    if file.exists():
        original=json.loads(file.read_text())
        for key in ['model','checkpoint_sha256','validation_summary_sha256']:
            if selection[key]!=original[key]: raise ValueError('Frozen selection changed')
        return original
    save(file,selection)
    print('SELECTION FROZEN BEFORE TEST ACCESS: '+winner['name'],flush=True)
    return selection


def prepare_test():
    meta=json.loads((TRAIN_CACHE/'manifest.json').read_text())
    raw=(PREPROCESS/'data_preprocessing/preprocess.ipynb').read_text(encoding='utf-8')
    if hashlib.sha256(raw.encode()).hexdigest()!=meta['preprocessing_notebook_sha256']:
        raise ValueError('Preprocessing notebook source differs from training')
    notebook=json.loads(raw);tree=ast.parse(''.join(notebook['cells'][7]['source']))
    functions=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef)],type_ignores=[])
    ns=dict(np=np);exec(compile(functions,'verified_preprocessing_functions','exec'),ns)
    categories=meta['categories'];sigma=meta['coordinate_scale']
    manifest_file=CACHE/'manifest.json'
    if manifest_file.exists():
        ready=json.loads(manifest_file.read_text())
        if ready['coordinate_scale']!=sigma or ready['categories']!=categories or ready['test_per_class']!=500:
            raise ValueError('Existing test cache differs')
        return ready
    download=json.loads((PREPROCESS/'data/sketchrnn/download_manifest.json').read_text())
    # The official downloader manifest records object metadata and MD5s.
    print('Official download manifest type:',type(download).__name__,flush=True)
    selections=[]; rng=np.random.default_rng(42);total_points=0;total_samples=0
    hashes={}
    for label,category in enumerate(categories):
        file=PREPROCESS/'data/sketchrnn'/f'{category}.full.npz'
        h=hashlib.md5()
        with file.open('rb') as f:
            for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
        hashes[file.name]=base64.b64encode(h.digest()).decode()
        record=next((r for r in download if r.get('name')=='sketchrnn/'+file.name),None) if isinstance(download,list) else None
        # Field layout is checked separately below before any test archive opens.
        if isinstance(download,dict):
            record=download.get(file.name) or download.get(category)
        expected=None
        if isinstance(record,dict): expected=record.get('md5Hash') or record.get('md5_hash') or record.get('md5')
        if expected is None: raise ValueError('Cannot locate official MD5 in manifest for '+file.name)
        if expected not in (hashes[file.name],h.hexdigest()):raise ValueError('Archive MD5 mismatch: '+file.name)
        with np.load(file,allow_pickle=True,encoding='latin1') as archive:
            sequences=archive['test']
            lengths=np.fromiter((len(s) for s in sequences),dtype=np.int64,count=len(sequences))
            eligible=np.flatnonzero((lengths>0)&(lengths<=250))
            chosen=np.sort(rng.choice(eligible,500,replace=False)) if len(eligible)>500 else eligible
            if len(chosen)!=500: raise ValueError('Not enough eligible test sketches: '+category)
            selections.append(chosen);total_points+=int(lengths[chosen].sum());total_samples+=500
        if (label+1)%30==0:print(f'TEST SELECTION / ARCHIVE MD5 VERIFIED {label+1}/345',flush=True)
    CACHE.mkdir(exist_ok=True);folder=CACHE/'test';folder.mkdir(exist_ok=True)
    points=np.lib.format.open_memmap(folder/'points.npy',mode='w+',dtype=np.float32,shape=(total_points,5))
    offsets=np.lib.format.open_memmap(folder/'offsets.npy',mode='w+',dtype=np.int64,shape=(total_samples+1,))
    labels=np.lib.format.open_memmap(folder/'labels.npy',mode='w+',dtype=np.int64,shape=(total_samples,))
    ids=np.lib.format.open_memmap(folder/'ids.npy',mode='w+',dtype='<U100',shape=(total_samples,))
    cursor=row=0;offsets[0]=0
    for label,category in enumerate(categories):
        with np.load(PREPROCESS/'data/sketchrnn'/f'{category}.full.npz',allow_pickle=True,encoding='latin1') as z:
            # Exactly the training procedure: scale the original complete shard, then select.
            packed,all_offsets,_=ns['pack_sequences'](z['test'])
            packed=ns['uniform_scale'](packed,all_offsets);packed[:,:2]/=sigma
            for idx in selections[label]:
                features=geometry5(packed[all_offsets[idx]:all_offsets[idx+1]],sigma)
                n=len(features);points[cursor:cursor+n]=features;cursor+=n
                offsets[row+1]=cursor;labels[row]=label;ids[row]=f'{category}/full/test/{int(idx)}';row+=1
        if (label+1)%30==0 or label==344: print(f'TEST CACHE {label+1}/345',flush=True)
    if cursor!=total_points or row!=172500:raise ValueError('Test cache counts differ')
    for a in [points,offsets,labels,ids]:a.flush()
    del points,offsets,labels,ids
    result=dict(categories=categories,coordinate_scale=sigma,test_per_class=500,seed=42,
                samples=172500,input_columns=meta['input_columns'],
                normalization_fit='unchanged full training normalization; never fitted on test',
                train_manifest_sha256=digest(TRAIN_CACHE/'manifest.json'),
                preprocessing_notebook_sha256=meta['preprocessing_notebook_sha256'],
                source_split='official .full.npz test only',archive_md5_base64=hashes,
                source_ids='category/full/test/original_row',selection='seed42 independently for test, sorted categories, lengths1..250',
                cache_sha256={p.name:digest(p) for p in sorted(folder.glob('*.npy'))})
    save(manifest_file,result)
    return result


def evaluate(selection,cache_meta):
    torch.set_num_threads(4);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    protocol=json.loads((RUNS/'protocol.json').read_text())
    bf16=protocol['train']['precision']=='bfloat16 autocast'
    if bf16 and (device.type!='cuda' or not torch.cuda.is_bf16_supported()):
        raise RuntimeError('Matching validation precision requires BF16 CUDA')
    for name,expected in protocol['source_sha256'].items():
        if digest(ROOT/'experiments/geometry_followup'/name)!=expected:
            raise ValueError('Frozen model/training source changed: '+name)
    if digest(selection['checkpoint'])!=selection['checkpoint_sha256']:raise ValueError('Selected weights changed')
    selected=torch.load(selection['checkpoint'],map_location='cpu',weights_only=False)
    original=OUT/'geometry5_transformer_followup_20261127/protocol.json'
    if selected['protocol_sha256'] not in {digest(RUNS/'protocol.json'),digest(original)}:
        raise ValueError('Checkpoint training protocol hash does not match preserved provenance')
    if selected['classes']!=cache_meta['categories'] or selected['coordinate_scale']!=cache_meta['coordinate_scale']:
        raise ValueError('Test normalization/classes mismatch checkpoint')
    model=Classifier(selected['config']).to(device);model.load_state_dict(selected['model_state'],strict=True);model.eval()
    valid=Split(TRAIN_CACHE,'valid',audit=False)
    verified,_=epoch(model,valid,device,128,bf16)
    if verified['top1']!=selection['validation']['top1']: raise ValueError('Selected validation accuracy no longer reproduces')
    test=Split(CACHE,'test',audit=True)
    ids=np.load(CACHE/'test/ids.npy',mmap_mode='r')
    if len(set(map(str,ids)))!=172500:raise ValueError('Test IDs duplicate')
    for split in ['train','valid']:
        earlier=np.load(TRAIN_CACHE/split/'ids.npy',mmap_mode='r')
        # Every identifier is tagged by its official split; verify tags before relying on disjointness.
        for start in range(0,len(earlier),10000):
            if not all(f'/full/{split}/' in str(x) and '/full/test/' not in str(x) for x in earlier[start:start+10000]):
                raise ValueError('Train/validation split ID malformed')
        del earlier
    confusion=np.zeros((345,345),dtype=np.int64)
    top5_all=np.empty((len(test),5),dtype=np.int64)
    scores_all=np.empty((len(test),5),dtype=np.float32)
    loss_sum=correct=correct5=0;start=time.perf_counter()
    print('TEST EVALUATION BEGIN: selected='+selection['model']+' samples=172500',flush=True)
    with torch.inference_mode():
        for b,i in enumerate(range(0,len(test),128),1):
            indices=np.arange(i,min(i+128,len(test)));x,lengths,y=test.batch(indices,device)
            with torch.autocast('cuda',dtype=torch.bfloat16) if bf16 else nullcontext():
                logits=model(x,lengths);loss=F.cross_entropy(logits,y)
            if not torch.isfinite(logits).all() or not torch.isfinite(loss):raise FloatingPointError('Nonfinite test output')
            top=logits.topk(5,dim=1).indices
            scores=logits.float().softmax(-1).gather(1,top)
            target=y.cpu().numpy();prediction=top[:,0].cpu().numpy()
            np.add.at(confusion,(target,prediction),1)
            top5_all[indices]=top.cpu().numpy();scores_all[indices]=scores.cpu().numpy()
            correct+=(top[:,0]==y).sum().item();correct5+=(top==y[:,None]).any(1).sum().item()
            loss_sum+=loss.item()*len(y)
            if b%500==0:print(f'TEST BATCH {b}/1348',flush=True)
    if confusion.sum()!=172500 or not np.all(confusion.sum(1)==500):raise ValueError('Test confusion counts differ')
    if int(np.trace(confusion))!=correct:raise ValueError('Confusion accuracy mismatch')
    np.save(RESULT/'confusion_counts.npy',confusion)
    np.savez_compressed(RESULT/'predictions.npz',ids=np.asarray(ids),labels=np.asarray(test.labels),
                        top5_labels=top5_all,top5_scores=scores_all)
    per_class=[dict(category=category,label=i,samples=500,correct=int(confusion[i,i]),
                    top1=float(confusion[i,i]/500)) for i,category in enumerate(cache_meta['categories'])]
    save(RESULT/'per_class.json',per_class)
    result=dict(model=selection['model'],selected_epoch=selection['best_epoch'],samples=172500,classes=345,
                test_per_class=500,correct=correct,top5_correct=correct5,top1=correct/172500,top5=correct5/172500,
                loss=loss_sum/172500,seconds=time.perf_counter()-start,device=str(device),
                precision=protocol['train']['precision'],parameters=selection['parameters'],
                validation_top1=selection['validation']['top1'],
                checkpoint_sha256=selection['checkpoint_sha256'],test_manifest_sha256=digest(CACHE/'manifest.json'),
                selected_validation_reproduced=True,test_used_for_model_selection=False,
                note='One validation-selected checkpoint tested; no other models ranked using test.',
                evaluated_utc=datetime.now(timezone.utc).isoformat())
    save(RESULT/'metrics_test.json',result)
    print(json.dumps(result,indent=2),flush=True)
    return result


def main():
    selection=freeze_selection()
    if (RESULT/'metrics_test.json').exists():
        print('ALREADY EVALUATED; retaining first saved test results',flush=True);return
    meta=prepare_test();evaluate(selection,meta)


if __name__=='__main__':main()
