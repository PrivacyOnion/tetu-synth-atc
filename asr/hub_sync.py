"""Move a generated corpus between Colab VMs through a PRIVATE Hugging Face dataset repo.

  python asr/hub_sync.py push /content/synth/v2 tetu-AI/tsa-synth-v2      # pack tar shards (~1 GB) + upload
  python asr/hub_sync.py pull /content/synth/v2 tetu-AI/tsa-synth-v2      # download + extract (same paths)

Paths inside the manifest are absolute (/content/synth/<name>/audio/...), so pulling to the same directory on
another VM keeps the manifest valid. Needs HF_TOKEN in the environment.
"""
import json
import os
import sys
import tarfile


def push(src, repo, shard_bytes=1 << 30):
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo, repo_type='dataset', private=True, exist_ok=True)
    rows = []
    for fn in sorted(os.listdir(src)):
        if fn.startswith('manifest.w'):
            with open(os.path.join(src, fn), encoding='utf-8') as f:
                rows += [json.loads(l) for l in f if l.strip()]
    with open(os.path.join(src, 'manifest.jsonl'), 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    files = sorted({p for r in rows for p in (r['audio_filepath'], r.get('clean')) if p and os.path.exists(p)})
    out = os.path.join(os.path.dirname(src.rstrip('/')), os.path.basename(src.rstrip('/')) + '_tars')
    os.makedirs(out, exist_ok=True)
    k, size, tf = 0, 0, None
    for p in files:
        if tf is None or size > shard_bytes:
            if tf:
                tf.close()
            tf = tarfile.open(os.path.join(out, f'audio_{k:03d}.tar'), 'w')
            k, size = k + 1, 0
        tf.add(p, arcname=os.path.relpath(p, '/'))
        size += os.path.getsize(p)
    if tf:
        tf.close()
    api.upload_file(path_or_fileobj=os.path.join(src, 'manifest.jsonl'), path_in_repo='manifest.jsonl', repo_id=repo, repo_type='dataset')
    api.upload_folder(folder_path=out, path_in_repo='tars', repo_id=repo, repo_type='dataset')
    print(f'pushed {len(rows)} rows, {len(files)} files in {k} tars to {repo}')


def pull(dst, repo):
    from huggingface_hub import snapshot_download
    d = snapshot_download(repo, repo_type='dataset', local_dir=dst + '_hub')
    for fn in sorted(os.listdir(os.path.join(d, 'tars'))):
        with tarfile.open(os.path.join(d, 'tars', fn)) as tf:
            tf.extractall('/', filter='data')
        os.remove(os.path.join(d, 'tars', fn))
    os.makedirs(dst, exist_ok=True)
    os.replace(os.path.join(d, 'manifest.jsonl'), os.path.join(dst, 'manifest.jsonl'))
    print('pulled', repo, '->', dst)


if __name__ == '__main__':
    {'push': push, 'pull': pull}[sys.argv[1]](sys.argv[2], sys.argv[3])
