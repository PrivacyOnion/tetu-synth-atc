"""Average the weights of several saved checkpoints (uniform model soup).

    python asr/avg_ckpt.py --out /content/runs/run19/avg /content/runs/run19/step1500 /content/runs/run19/step1800 ...

Config and processor files are copied from the first checkpoint (or --processor-from).
Only floating-point tensors are averaged; integer buffers are taken from the first checkpoint.
"""
import argparse
import glob
import os
import shutil

import torch
from safetensors.torch import load_file, save_file


def shard_files(d):
    fs = sorted(glob.glob(os.path.join(d, '*.safetensors')))
    if not fs:
        raise SystemExit(f'no safetensors in {d}')
    return fs


def average(dirs, weights=None):
    weights = weights or [1.0] * len(dirs)
    tot = float(sum(weights))
    names = [os.path.basename(f) for f in shard_files(dirs[0])]
    out = {}
    for name in names:
        acc = None
        for d, w in zip(dirs, weights):
            sd = load_file(os.path.join(d, name))
            if acc is None:
                acc = {k: (v.float() * (w / tot) if v.is_floating_point() else v.clone()) for k, v in sd.items()}
                dtypes = {k: v.dtype for k, v in sd.items()}
            else:
                for k, v in sd.items():
                    if v.is_floating_point():
                        acc[k] += v.float() * (w / tot)
        out[name] = {k: v.to(dtypes[k]) for k, v in acc.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--weights', default='', help='comma list, one per dir (default uniform)')
    ap.add_argument('--processor-from', default='', help='dir holding processor files (default: first dir)')
    a = ap.parse_args()
    weights = [float(x) for x in a.weights.split(',')] if a.weights else None
    if weights and len(weights) != len(a.dirs):
        raise SystemExit('--weights must match the number of dirs')
    shards = average(a.dirs, weights)
    os.makedirs(a.out, exist_ok=True)
    for src in (a.dirs[0], a.processor_from):
        if not src:
            continue
        for f in os.listdir(src):
            p = os.path.join(src, f)
            if os.path.isfile(p) and not f.endswith('.safetensors'):
                shutil.copy(p, os.path.join(a.out, f))
    for name, sd in shards.items():
        save_file(sd, os.path.join(a.out, name), metadata={'format': 'pt'})
    print('averaged', len(a.dirs), 'checkpoints ->', a.out)


if __name__ == '__main__':
    main()
