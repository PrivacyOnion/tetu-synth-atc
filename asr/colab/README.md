# Running the ASR pipeline on Colab

Helpers for driving Colab GPU/CPU VMs with the [`colab` CLI](https://github.com/googlecolab/colab-cli) instead of a notebook.

| File | Purpose |
|---|---|
| `setup.sh` | Prepares a fresh VM: clones the `asr-nemotron` branch, installs dependencies and OmniVoice, downloads the Piper voices and the three real evaluation sets. |
| `run_setup.py` | Runs `setup.sh` in the background from a `colab exec` call. |
| `job.py` | Starts long jobs detached from `colab exec`, shows their status and log, chains them, and stops them. |

## Typical session

```bash
colab new -s gpu --gpu A100
colab exec -s gpu -f asr/colab/run_setup.py              # runs setup.sh detached, log in /content/setup.log

# generation, then training queued behind it
colab exec -s gpu -f asr/colab/job.py --env JOB=omni \
  --env "CMD=python asr/omni_synth.py --out /content/synth/omni --num 12000 --prompts /content/omni_prompts"
colab exec -s gpu -f asr/colab/job.py --env JOB=train --env AFTER=omni \
  --env "CMD=TSA_EN_ONLY=1 python asr/train_nemotron.py --train '/content/synth/omni/manifest.jsonl' --out /content/runs/r1"

colab exec -s gpu -f asr/colab/job.py --env JOB=train --env TAIL=40   # status + last 40 log lines
colab exec -s gpu -f asr/colab/job.py --env JOB=train --env STOP=1    # stop the job and all its children
```

Notes:
- Logs are in `/content/logs/<job>.log`; the last line is `EXIT <code>` when the job ends.
- `AFTER` waits on the PIDs of the named jobs, so a queued job can never wait on itself.
- `STOP` kills the job's own process group only. Never kill jobs by matching command-line text: a training command contains its data paths, which can match other jobs.
- On Windows Git Bash, set `MSYS_NO_PATHCONV=1` so that `/content/...` paths inside `--env` values are not rewritten.
- Colab can reclaim a VM at any time and its disk goes with it. Copy the checkpoints you care about off the VM, e.g. `colab download` in parts of ≤ 200 MB.
