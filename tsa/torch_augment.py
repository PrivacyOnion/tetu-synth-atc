"""On-the-fly physical VHF AM radio augmentation for PyTorch / Hugging Face ASR training.

Applies tsa.radio4.Channel dynamically per epoch on clean TTS waveforms (saved via --save-clean) so
50 hours of clean speech become 500+ hours of unique radio realizations (varying CNR, cockpit/room noise,
ALC pumping, fading, squelch, ATCO2 16 kHz / UWB 8 kHz G.711 A-law / Wild OOD) at zero additional TTS cost.
"""
import numpy as np

try:
    from . import radio4 as R4
except ImportError:
    import radio4 as R4


class RadioAugment:
    """Callable on-the-fly VHF AM radio channel transform for 16 kHz mono float32 speech."""

    def __init__(
        self,
        styles=('atco2', 'uwb', 'wild'),
        weights=(0.4, 0.4, 0.2),
        p_apply=0.95,
        fr_shelf_db=-2.5,
        seed=None,
    ):
        if not styles:
            raise ValueError('styles must be non-empty')
        if len(weights) != len(styles) or any(w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError(f'Invalid weights {weights} for styles {styles}')
        self.styles = tuple(styles)
        w = np.array(weights, dtype=np.float64)
        self.probs = w / w.sum()
        self.p_apply = float(p_apply)
        self.fr_shelf_db = float(fr_shelf_db)
        self.channels = {s: R4.Channel(style=s) for s in self.styles}
        self._rng = np.random.default_rng(seed)

    def __call__(self, speech, role='pilot', lang='en', rng=None, return_info=False, interferer=None):
        r = rng if rng is not None else self._rng
        x = np.asarray(speech, dtype=np.float32)
        if x.size == 0:
            raise ValueError('speech must be non-empty')
        if r.random() >= self.p_apply:
            info = {'style': 'clean', 'applied': False}
            return (x, info) if return_info else x
        if lang == 'fr' and self.fr_shelf_db != 0.0:
            x = R4._shelf(x, 2000, self.fr_shelf_db, True).astype(np.float32)
        st = self.styles[int(r.choice(len(self.styles), p=self.probs))]
        z, info = self.channels[st](x, r, role=role, interferer=interferer)
        info['applied'] = True
        return (z, info) if return_info else z

    def noise_only(self, dur_s=2.0, rng=None, return_info=False):
        r = rng if rng is not None else self._rng
        st = self.styles[int(r.choice(len(self.styles), p=self.probs))]
        z, info = self.channels[st].noise_only(dur_s, r)
        return (z, info) if return_info else z


class ATCRadioCollator:
    """Hugging Face / PyTorch CTC data collator applying RadioAugment on-the-fly during training."""

    def __init__(self, processor, augment=None, sampling_rate=16000, pad_to_multiple_of=None):
        self.processor = processor
        self.augment = augment
        self.sampling_rate = sampling_rate
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features):
        import torch

        wavs = []
        texts = []
        n_f = len(features)
        for idx, f in enumerate(features):
            w = np.asarray(f['audio'], dtype=np.float32)
            if self.augment is not None:
                inter = np.asarray(features[(idx + 1) % n_f]['audio'], dtype=np.float32) if n_f > 1 else None
                w = self.augment(w, role=f.get('role', 'pilot'), lang=f.get('lang', 'en'), interferer=inter)
            # Peak-normalize into [-0.9, 0.9] with brief edge silence matching ASR inference
            pk = float(np.abs(w).max())
            if pk > 1e-9:
                w = w / pk * 0.9
            wavs.append(w)
            texts.append(f['text'])

        batch = self.processor(
            wavs,
            sampling_rate=self.sampling_rate,
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors='pt',
        )
        labels_batch = self.processor(text=texts, padding=True, return_tensors='pt')
        labels = labels_batch['input_ids'].masked_fill(labels_batch['attention_mask'].ne(1), -100)
        batch['labels'] = labels
        return batch
