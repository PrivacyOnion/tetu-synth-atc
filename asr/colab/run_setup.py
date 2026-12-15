"""Run setup.sh on a fresh Colab VM in the background:  colab exec -s gpu -f asr/colab/run_setup.py

Prints the VM's hardware, then fetches setup.sh from the branch and runs it detached (log: /content/setup.log,
last line SETUP_OK when done). Check progress with:  tail /content/setup.log
"""
import subprocess

URL = 'https://raw.githubusercontent.com/PrivacyOnion/tetu-synth-atc/asr-nemotron/asr/colab/setup.sh'

print(subprocess.run('nproc; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null; '
                     'free -g | sed -n 2p; df -h /content | tail -1', shell=True, capture_output=True, text=True).stdout)
subprocess.Popen(f"curl -sL {URL} | sed 's/\\r$//' > /content/setup.sh && bash /content/setup.sh > /content/setup.log 2>&1",
                 shell=True, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print('setup started, see /content/setup.log')
