"""Model-free checks for VC sampling, lineage and resume."""
import json
import random
import tempfile
import unittest
from pathlib import Path

from asr import vc_convert as vc


PROMPTS = [dict(lang=lang, speaker=str(i), gender=g, wav=f'{i}.wav')
           for i, (lang, g) in enumerate([('cs', 'female'), ('cs', 'male'), ('pl', 'female'),
                                          ('pl', 'female'), ('pl', 'male')])]


class TestConversion(unittest.TestCase):
    def test_gender(self):
        pool = vc.Targets(PROMPTS, {})
        rng = random.Random(42)
        for src in [{'gender': 'F'}, {'voice': 'design:female, elderly'},
                    {'voice': 'clone:cs:0'}, {'voice': 'kokoro:af_bella+ff_siwis:0.6'}]:
            self.assertEqual(pool.pick(src, rng, 1)['gender'], 'female')
            self.assertEqual(pool.pick(src, rng, 0)['gender'], 'male')
        self.assertIsNone(pool.source_gender({'voice': 'kokoro:am_adam+af_bella:0.5'}))
        self.assertEqual({pool.pick({}, rng, 1)['gender'] for _ in range(50)}, {'female', 'male'})
        self.assertEqual(vc.Targets(PROMPTS[:1], {}).pick({'gender': 'male'}, rng, 1), PROMPTS[0])

    def test_seed_and_language_mass_independent_of_speaker_count(self):
        pool = vc.Targets(PROMPTS, vc.lang_weights('cs:4.5,pl:1.5'))

        def draw(seed):
            rng = random.Random(seed)
            return [pool.pick({'gender': 'female'}, rng, 1)['lang'] for _ in range(1000)]

        langs = draw(12)
        self.assertEqual(langs, draw(12))
        self.assertNotEqual(langs, draw(13))
        self.assertTrue(700 < langs.count('cs') < 800)

    def test_manifest_and_completed_resume(self):
        src = dict(uid='p1', text='climb flight level two zero zero', audio_filepath='radio.flac',
                   clean='dry.flac', qc_wer=0.5, duration=3, role='atco')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'input.jsonl'
            path.write_text(''.join(json.dumps(r) + '\n' for r in
                                    [src, dict(src, audio_filepath='radio2.flac'), dict(src, uid='p2', clean=None)]))
            (uid, row, _, audio), = vc.sources(str(path), 11)
            self.assertEqual(audio, Path('dry.flac'))
            out = vc.manifest_row(row, uid, PROMPTS[0], 'new.flac', 24000, 0.125)
            self.assertEqual(out, dict(src, src_uid='p1', uid=uid, engine='piper+vc', vc_target='cs/0',
                                       audio_filepath='new.flac', clean='new.flac', always_fly=True,
                                       duration=1.5, qc_wer=0.125))
            self.assertEqual(row, src)
            self.assertNotEqual(uid, src['uid'])
            kokoro = vc.manifest_row(dict(src, engine='kokoro'), uid, PROMPTS[2], 'k.flac', 16000, None)
            self.assertEqual((kokoro['engine'], kokoro['qc_wer']), ('kokoro+vc', None))
            (Path(tmp) / 'manifest.jsonl').write_text(json.dumps(out) + '\n')
            vc.main(['--in-manifest', str(path), '--num', '1', '--prompts', tmp, '--out', tmp])
