import json
from pathlib import Path
import statistics
import tempfile
import unittest

from checkpoints import CATALOG, DEFAULT, ROOT, SUFFIX, fetch, spec


class ReleaseTests(unittest.TestCase):
    def test_reference_data(self):
        self.assertEqual(len(CATALOG), 12)
        for name, digest in CATALOG.items():
            with self.subTest(model=name):
                data = json.loads((ROOT.parent / 'results/kodak' / (name+'.json')).read_text())
                self.assertEqual(data['release_sha256'], digest)
                self.assertEqual(data['quality'], spec(name)[2])
                self.assertEqual(len(data['scenarios']), 6)
                self.assertTrue((ROOT.parent / 'configs' / (name+'.yaml')).is_file())
                for key, row in data['scenarios'].items():
                    values = row['trial_psnrs']
                    self.assertEqual(len(values), 1 if key == 'clean_0pct' else 10)
                    self.assertAlmostEqual(row['psnr_mean'], statistics.mean(values))
                    self.assertAlmostEqual(row['psnr_var'], statistics.pvariance(values))

    def test_bad_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            (src / (DEFAULT + SUFFIX)).write_bytes(b'incomplete')
            with self.assertRaises(ValueError):
                fetch(DEFAULT, src, src / 'dest')
            self.assertFalse(list((src / 'dest').iterdir()))

    def test_roundtrip(self):
        import torch
        from PIL import Image
        from codec import encode, decode, unpack, load_model, serialized_bitstream_bytes
        torch.set_num_threads(1)
        names = [n for n in CATALOG if (ROOT / (n + SUFFIX)).is_file()]
        self.assertTrue(names, 'Download at least one checkpoint first')
        image = Image.new('RGB', (247, 193), (70, 140, 210))
        for name in names:
            with self.subTest(model=name):
                net = load_model(name)
                data = encode(net, name, image)
                model, size, shape, packets = unpack(data)
                self.assertEqual(model, name)
                self.assertEqual(len(data), serialized_bitstream_bytes(size, shape, packets))
                self.assertLessEqual(max(len(p[0]) for p in packets[:-1]), 900)
                for drops in [[], [1]]:
                    self.assertEqual(decode(net, name, size, shape, packets, drops).size, image.size)
                print('Roundtrip OK:', name)
