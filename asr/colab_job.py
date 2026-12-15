"""Tiny detached-job helper for Colab VMs driven by `colab exec -f` (each exec must return quickly).

  JOB=name CMD='python asr/make_synth.py ...' colab exec -s S -f asr/colab_job.py   -> start detached, log /content/logs/name.log
  JOB=name colab exec -s S -f asr/colab_job.py                                       -> status + log tail
"""
import os
import subprocess

job = os.environ.get('JOB', 'job')
cmd = os.environ.get('CMD')
n = int(os.environ.get('TAIL', '12'))
os.makedirs('/content/logs', exist_ok=True)
log = f'/content/logs/{job}.log'
pidf = f'/content/logs/{job}.pid'
if cmd:
    wrapped = f'cd /content/tetu-synth-atc && ( {cmd} ) > {log} 2>&1; echo "EXIT $?" >> {log}'
    p = subprocess.Popen(['bash', '-c', wrapped], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    open(pidf, 'w').write(str(p.pid))
    print(f'started {job} pid {p.pid}')
else:
    alive = False
    if os.path.exists(pidf):
        alive = os.path.exists(f'/proc/{open(pidf).read().strip()}')
    print(f'{job}: {"RUNNING" if alive else "STOPPED"}')
    print(subprocess.run(f'tail -n {n} {log}', shell=True, capture_output=True, text=True).stdout)
