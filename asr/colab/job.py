"""Detached jobs on a Colab VM driven by the `colab` CLI.

`colab exec` must return quickly, so long jobs (generation, training, evaluation) run in their own process
group, log to /content/logs/<job>.log and keep running after the exec returns. Options come from environment
variables because `colab exec -f` cannot pass argv:

    colab exec -s gpu -f asr/colab/job.py --env JOB=run1 --env "CMD=python asr/train_nemotron.py ..."   # start
    colab exec -s gpu -f asr/colab/job.py --env JOB=run1                                               # status + log tail
    colab exec -s gpu -f asr/colab/job.py --env JOB=run1 --env TAIL=50                                 # longer tail
    colab exec -s gpu -f asr/colab/job.py --env JOB=run1 --env STOP=1                                  # stop the whole job

Optional AFTER=<job>[,<job>...] queues the command until those jobs have exited (checked by PID, so a job never
waits on itself). Variables are popped: `--env` values persist in the notebook kernel and would otherwise leak
into the next call.
"""
import os
import signal
import subprocess

LOG_DIR = '/content/logs'
REPO = '/content/tetu-synth-atc'


def _env(name, default=None):
    return os.environ.pop(name, default)


def _pid(job):
    try:
        return int(open(os.path.join(LOG_DIR, f'{job}.pid')).read().strip())
    except (OSError, ValueError):
        return None


def _alive(pid):
    return pid is not None and os.path.exists(f'/proc/{pid}')


def start(job, cmd, after):
    log = os.path.join(LOG_DIR, f'{job}.log')
    wait = ''
    pids = [p for p in (_pid(j) for j in after) if p]
    if pids:   # poll the PIDs of the jobs we depend on; no pattern matching on command lines
        wait = 'while ' + ' || '.join(f'[ -e /proc/{p} ]' for p in pids) + '; do sleep 30; done; '
    wrapped = f'{wait}cd {REPO} && ( {cmd} ) > {log} 2>&1; echo "EXIT $?" >> {log}'
    p = subprocess.Popen(['bash', '-c', wrapped], start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    open(os.path.join(LOG_DIR, f'{job}.pid'), 'w').write(str(p.pid))
    print(f'started {job} pid {p.pid}' + (f' (after {",".join(after)})' if pids else ''))


def stop(job):
    pid = _pid(job)
    if not _alive(pid):
        print(f'{job}: not running')
        return
    os.killpg(pid, signal.SIGTERM)       # the job owns its process group (start_new_session=True)
    print(f'{job}: stopped (process group {pid})')


def status(job, n):
    print(f'{job}: {"RUNNING" if _alive(_pid(job)) else "STOPPED"}')
    log = os.path.join(LOG_DIR, f'{job}.log')
    if os.path.exists(log):
        print(subprocess.run(['tail', '-n', str(n), log], capture_output=True, text=True).stdout)


def main():
    job, cmd = _env('JOB', 'job'), _env('CMD')
    n, kill = int(_env('TAIL', '12')), _env('STOP') == '1'
    after = [a for a in _env('AFTER', '').split(',') if a]
    os.makedirs(LOG_DIR, exist_ok=True)
    if kill:
        stop(job)
    elif cmd:
        start(job, cmd, after)
    else:
        status(job, n)


if __name__ == '__main__':
    main()
