"""Real, unlabelled ATC radio from the US National Archives (FAA position recordings, Record Group 237).

Source: "Open Files Relating to the September 11, 2001 Terrorist Attacks on the United States", FAA, catalog.archives.gov.
The catalogue marks the use of these items as unrestricted; some recordings contain redactions. Section 5 holds routine
traffic of many facilities on that day, section 6 (N47BA) recordings of October 1999. The frequencies that worked the
hijacked flights, telephone lines, supervisors and intercom positions are left out on purpose.

Keep the audio private anyway: these are real people at work. Only this script belongs in the repository.

Output: OUT/audio/*.flac (16 kHz), OUT/manifest.jsonl (one row per transmission: id, facility, position, speaker, duration),
OUT/prompts.jsonl (speakers with enough speech to be kNN-VC targets, format of asr/knnvc_convert.py).

usage: python asr/faa_corpus.py --out faa [--max-files 5]
"""
import argparse
import json
import os
import re
import subprocess
import time
import urllib.parse
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SR = 16000
BASE = 'https://catalog.archives.gov/medialz/dc-metro/rg-237/7419198-9-11-faa/'
MISC, N47, IAD = '5-Miscellaneous/b-Voice-Recordings/', '6-N47BA/b-Voice-Recordings/', '1-AAL-77/b-Voice-Recordings/1-IAD/'
FILES = [(MISC, t) for t in '''
5 ACY 13 CD 1257-1318 UTC, GC 1302-1318 UTC
5 ADW 7 Pos T-1, GRND CNTL 1200-1330 UTC
5 ADW 8 Pos T-1, GRND CNTL 1330-1500 UTC
5 ADW 9 Pos T-1, GRND CNTL 1500-1600 UTC
5 ADW 16 Pos T-4, LCN 1200-1330 UTC
5 ADW 17 Pos T-4, LCN 1330-1500 UTC
5 ADW 18 Pos T-4, LCN 1500-1600 UTC
5 ADW 19 Pos T-5 CD 1200-1330 UTC
5 ADW 20 Pos T-5 CD 1330-1500 UTC
5 ADW 28 Pos T-8 AR-1 1200-1330 UTC
5 ADW 29 Pos T-8 AR-1 1330-1500 UTC
5 ADW 31 Pos T-9 RHO 1200-1330 UTC
5 ADW 32 Pos T-9 RHO 1330-1500 UTC
5 ADW 34 Pos T-10 AR-2 1200-1330 UTC
5 ADW 35 Pos T-10 AR-2 1330-1500 UTC
5 AEA 2301 ACY ATCT CD 1257-1318, 1302-1318 UTC
5 AEA 2311 ACY ATCT GC 1425-1525 UTC
5 AEA 2877 LGA ATCT 1246-1303 UTC
5 AEA 3121 Caldwell ATCT LC 1500-1630 UTC
5 AEA 3122 Caldwell ATCT GC 1500-1630 UTC
5 AEA 3123 Caldwell ATCT LC 1630-1700 UTC
5 AEA 3124 Caldwell ATCT GC 1630-1700 UTC
5 AWA 390 ZA--IOW, PLANO, EON BEARZ Radar Positons
5 AWA 391 SRQ GC 1314-1351 LC 1351-1355
5 AWA 392 ZME Sector R22 1748.12-1807.45 UTC
5 AWA 393 ZMP Sector 38R 2034-2116Z
5 AWA 394 ZMP Sector 38R 1832-1900Z
5 AWA 395 EWR GC 1230-1330 UTC
5 AWA 396 EWR LC 1230-1330 UTC
5 AWA 397 EWR CD 1230-1330 UTC
5 AWA 399 ZJX 11-8-01
5 AWA 400 ZJX R17 FPY 1415-1427 UTC, R11 BTN 1427-1449 UTC
5 AWA 401 ZJX 11-8-01
5 AWA 402 ZJX R14 CDK 1358-1404 UTC, R16 MAYO 1403-1415 UTC
5 AWA 407 DCA LCW 2204-2229 UTC NWA36, DC10
5 AWA 410 A1 ZOB SHB R 2130-2139 35 UTC
5 AWA 411 ZOB A1 LTL R 2128-2144 38 UTC
5 AWA 416 ZBW Sec17T AG Ch31 1722-1736 UTC
5 AWA 417 ZBW Sec16T AG Ch17 1735-1747 UTC
5 AWA 419 ZBW Sec18R AG Ch27 1245-1330 UTC
5 JFK 1 Local Control 1243-1327 UTC
5 JFK 2 Class B 1253-1337 UTC
5 K90 39 High AR 1230-1400 UTC
5 K90 40 High AR 1400-1538 UTC
5 K90 41 High AR 1540-1600 UTC
5 LGA 36 CBA South 1241-1343 UTC
5 LGA 39 LC 1303-1328 UTC, ATIS X 1337 UTC
5 LGA 42 ZC 1258-1313 UTC
5 N90 33 JFK ROBER 1259-1600 UTC
5 N90 34 JFK Departure 1354-1600 UTC
5 ORF 40 Local Control 1323-1348 UTC
5 ORF 41 Ground Control 1304-1315, 1336-1347, 1503-1514 UTC
5 ORF 42 Clearance Delivery 1335-1356, 1503-1513 UTC
5 ORF 44 Arrival Radar 1 1324-1335, 1446-1504 UTC
5 ORF 45 Peninsula Radar 1253-1401, 1424-1435 UTC
5 ORF 46 West Feeder Radar 1334-1404 UTC
5 ORF 47 East Feeder Radar 1318-1401, 1424-1500 UTC
5 ORF 48 South Feeder Radar 1348-1400 UTC
5 ORF 49 Departure Radar 1 1323-1403, 1412-1506 UTC
5 ORF 50 Departure Radar 1 1506-1526, 1554-1605 UTC
5 ZBW 136 SEC18RA 1240-1405 UTC
5 ZBW 137 SEC18RA 1401-1535 UTC
5 ZBW 139 SEC31R 1240-1358 UTC
5 ZBW 140 SEC31R 1357-1525 UTC
5 ZBW 141 SEC31R 1524-1600 UTC
5 ZID 239 PKB R 2144-2157 UTC
5 ZNY 227 R74 1254-1323 UTC SS
5 ZNY 230 R74 1322-1350 UTC SS
5 ZNY 231 R93 1304-1519 UTC SS
5 ZNY 232 R93 1518-1602 UTC SS
5 ZNY 234 R75 1335-1407 UTC SS
5 ZNY 235 R75 1419-1446 UTC SS
5 ZNY 236 R75 1456-1550 UTC SS
5 ZNY 239 R92 1345-1355 UTC SS
5 ZNY 252 R35 1330-1359 UTC SS
5 ZNY 254 R25 1317-1443 UTC SS
5 ZNY 263 R86 1240-1321 UTC SS
5 ZNY 267 R86 1509-1542 UTC SS
5 ZNY 268 R10 1251-1301 UTC SS
5 ZNY 274 R09 1438-1556 UTC SS
5 ZNY 281 R66 1449-1555 UTC SS
5 ZNY 290 R51 1322-1332 UTC SS
5 ZNY 291 R50 1307-1509 UTC SS
5 ZNY 299 R68 1255-1515 UTC SS
5 ZOB 106 DET-R 1416-1449 UTC N4
'''.strip().split('\n')] + [(N47, t) for t in '''
6 MCO 10 STN 1151-1210 UTC, DRW 1146-1218 UTC, LC1 1156-1219 UTC, GC1 1201-1217 UTC
6 MCO 11 CD 1211-1322 UTC, GC1 1305-1320 UTC, LC1 1304-1326 UTC
6 MCO 12 DRW 1304-1343 UTC
6 SFB 15 GC 1142-1158 UTC, LC 1148-1202 UTC
6 ZJX 18 R11 BTN 1355-1429 UTC
6 ZJX 19 R15 1316-1332 UTC, R16 1322-1345 UTC
6 ZJX 20 R17 FPY 1332-1403, R34 1336-1405 UTC
6 ZJX 88 R53 1210-1224, R68 1213-1234, R66 1224-1247 UTC
6 ZKC 42 R29 1501-1540 UTC, D29 1501-1545 UTC
6 ZKC 43 R67 1519-1601 UTC and D67 1550-1607 UTC
6 ZKC 44 D67 1607-1616, R72 1529-1548, R26 1532-1622 UTC
6 ZKC 46 R48 1522-1550 UTC
6 ZKC 47 R30 1541-1606 UTC, D30 1541-1606 UTC
6 ZKC 48 R92 1534-1617, D92 1534-1617 UTC
6 ZKC 49 R41- 1557-1620 UTC
6 ZME 29 R31 1431-1458 UTC, R30 1427-1501 UTC
6 ZME 30 D30 1430-1458 UTC, R23 1451-1514 UTC
6 ZME 31 R24 1503-1525 UTC, D24 1501-1523 UTC, R25 1508-1525 UTC
6 ZTL 26 RO8 (3B-19) 1352-1435 UTC, DO8 (3B-17) 1409-1439 UTC
6 ZTL 27 RO2 (5A-17) 1409-1449 UTC, DO2 (5A-15) 1427-1449 UTC
6 ZTL 28 R15 2139-2201, R28 2200-2220, R28 1236-1251, R15 1250-1309 UTC
'''.strip().split('\n')] + [
    (IAD + 'b-Ground-Control-West/', '1 IAD 27 Ground Control West 1200 - 1342 UTC'),
    (IAD + 'c-Local-Control-West/', '1 IAD 27 Local Control West 1200 - 1352 UTC'),
    (IAD + 'd-North-Departure-Radar/', '1 IAD 27 North Departure 1200 - 1303 UTC'),
    (IAD + 'e-North-High-Radar/', '1 IAD 27 North High 1221 - 1417 UTC')]


def url(folder, title):
    return BASE + folder + urllib.parse.quote(title.replace(' ', '-') + '.mp3')


def facility(title):
    """'5 AWA 395 EWR GC ...' -> ('EWR', 'GC 1230-1330 UTC'): AWA / AEA are headquarters folders, the facility follows."""
    w = title.split()
    if w[1] in ('AWA', 'AEA') and len(w) > 3:
        m = re.search(r'\b(Z[A-Z]{1,2}|[A-Z]{3}|Caldwell)\b', ' '.join(w[3:]))
        return (m.group(1) if m else w[1]), ' '.join(w[3:])
    return w[1], ' '.join(w[3:])


def fetch(folder, title, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(url(folder, title), headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=300) as r:
                b = r.read()
            if len(b) < 10000 or b[:1] == b'<':
                raise ValueError(f'not audio ({len(b)} bytes)')
            pcm = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', 'pipe:0', '-ac', '1', '-ar', str(SR), '-f', 's16le', 'pipe:1'],
                                 input=b, capture_output=True, check=True).stdout
            return np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
        except Exception as e:
            err = repr(e)[:120]
            time.sleep(3 * (k + 1))
    print(f'MISSING {title}: {err}', flush=True)
    return None


def condition(y):
    """Keep the radio passband. Many re-recordings carry a mains hum that holds 99 % of the energy below 200 Hz and hides
    the speech from the voice activity detector."""
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, (200, 3800), 'bandpass', fs=SR, output='sos'), y).astype(np.float32)


def level(y, win=0.5, target=0.1, floor=0.03, max_gain=10.0):
    """Slow gain for the detector only: quiet transmissions next to a loud spoken certificate are brought up; the gain is
    bounded relative to the loud parts, so silence is not blown up to speech level."""
    n = int(win * SR)
    k = len(y) // n
    if k < 2:
        return y
    e = np.sqrt((y[:k * n].reshape(k, n) ** 2).mean(1) + 1e-12)
    ref = max(float(np.percentile(e, 99)), 1e-6)
    g = np.minimum(target / np.maximum(e, ref * floor), target / ref * max_gain)
    g = np.interp(np.arange(len(y)), (np.arange(k) + 0.5) * n, g)
    return np.clip(y * g, -1, 1).astype(np.float32)


def merge(spans, gap=0.35, max_len=15.0, sr=SR):
    """Join VAD spans separated by less than `gap` seconds (one transmission), never beyond max_len."""
    out = []
    for a, b in spans:
        if out and a - out[-1][1] < gap * sr and b - out[-1][0] <= max_len * sr:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def cluster(E, thr):
    from sklearn.cluster import AgglomerativeClustering
    if len(E) < 2:
        return np.zeros(len(E), int)
    return AgglomerativeClustering(None, metric='cosine', linkage='average', distance_threshold=thr).fit(E).labels_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-files', type=int, default=0)
    ap.add_argument('--only', default='', help='regular expression on the recording titles')
    ap.add_argument('--spk-thr', type=float, default=0.6, help='cosine distance to join two transmissions into one speaker')
    ap.add_argument('--min-spk-sec', type=float, default=30.0, help='speech needed for a speaker to be a kNN-VC target')
    ap.add_argument('--max-hours', type=float, default=11.0, help='stop cleanly before the session limit')
    a = ap.parse_args()
    import soundfile as sf
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad
    from speechbrain.inference.speaker import EncoderClassifier
    t0 = time.time()
    torch.set_num_threads(os.cpu_count())
    vad, enc = load_silero_vad(), EncoderClassifier.from_hparams('speechbrain/spkrec-ecapa-voxceleb', savedir='/tmp/ecapa')
    os.makedirs(os.path.join(a.out, 'audio'), exist_ok=True)
    files = [f for f in FILES if re.search(a.only, f[1])]
    files = files[:a.max_files] if a.max_files else files
    n, sec, tape, voices = 0, 0.0, 0.0, 0
    with open(os.path.join(a.out, 'manifest.jsonl'), 'w') as man, open(os.path.join(a.out, 'prompts.jsonl'), 'w') as pro, ThreadPoolExecutor(3) as pool:
        for k0 in range(0, len(files), 6):                    # small groups: bounded memory, polite to the archive
            group = files[k0:k0 + 6]
            for (folder, title), y in zip(group, pool.map(lambda f: fetch(*f), group)):
                if y is None:
                    continue
                y = condition(y)
                # max_speech_duration_s splits long runs at their best pause: nothing is dropped for being long
                spans = merge([(s['start'], s['end']) for s in get_speech_timestamps(torch.from_numpy(level(y)), vad, sampling_rate=SR,
                                                                                     min_silence_duration_ms=250, speech_pad_ms=120, max_speech_duration_s=15)])
                peak = max(float(np.abs(y).max()), 1e-6)
                spans = [(s, e) for s, e in spans if e - s >= 0.6 * SR and np.abs(y[s:e]).max() > 0.003 * peak]
                if not spans:
                    continue
                with torch.inference_mode():
                    E = np.stack([enc.encode_batch(torch.from_numpy(y[s:min(e, s + 6 * SR)].copy())[None])[0, 0].numpy() for s, e in spans])
                E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
                lab = cluster(E, a.spk_thr)
                fac, pos = facility(title)
                tag = f'{fac}_{zlib.crc32(title.encode()):08x}'
                dur = np.array([(e - s) / SR for s, e in spans])
                tot = {c: dur[lab == c].sum() for c in set(lab)}
                for (s, e), c, d in zip(spans, lab, dur):
                    uid = f'faa_{tag}_{s // 16}'
                    p = os.path.join('audio', uid + '.flac')
                    sf.write(os.path.join(a.out, p), y[s:e], SR, subtype='PCM_16')
                    man.write(json.dumps(dict(id=uid, audio_filepath=p, duration=round(float(d), 3), start=round(s / SR, 2), facility=fac, position=pos,
                                              recording=tag, speaker=f'{tag}_{c}', source='NARA RG 237, FAA', year=1999 if title[0] == '6' else 2001)) + '\n')
                    if tot[c] >= a.min_spk_sec and d >= 1.0:
                        pro.write(json.dumps(dict(lang='faa', speaker=f'{tag}_{c}', wav=p, dur=round(float(d), 3))) + '\n')
                good = sum(v >= a.min_spk_sec for v in tot.values())
                n, sec, tape, voices = n + len(spans), sec + dur.sum(), tape + len(y) / SR, voices + good
                print(f'[{(time.time() - t0) / 60:.0f} min] {title}: {len(y) / SR / 60:.0f} min tape, {dur.sum() / 60:.1f} min speech, {len(spans)} transmissions, {len(tot)} voices ({good} long)', flush=True)
                man.flush(), pro.flush()
            if (time.time() - t0) / 3600 > a.max_hours:
                print('time limit, stopping', flush=True)
                break
    print(f'TOTAL {tape / 3600:.1f} h tape, {sec / 3600:.2f} h speech, {n} transmissions, {voices} voices with >= {a.min_spk_sec:.0f} s', flush=True)


if __name__ == '__main__':
    main()
