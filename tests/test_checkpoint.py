import hashlib
import json
from pathlib import Path
import statistics
import tempfile
import unittest

from checkpoints import CATALOG, DEFAULT, PAIRED, ROOT, SUFFIX, U20_RATES, download_url, fetch, spec


class ReleaseTests(unittest.TestCase):
    def test_reference_data(self):
        self.assertEqual(len(CATALOG), 18)
        for name, digest in CATALOG.items():
            with self.subTest(model=name):
                data = json.loads((ROOT.parent / 'results/kodak' / (name+'.json')).read_text())
                self.assertEqual(data['release_sha256'], digest)
                self.assertEqual(data['quality'], spec(name)[2])
                paired = spec(name)[1] in PAIRED
                self.assertEqual(len(data['scenarios']), 4 if paired else 6)
                version = 'v1.1.0' if paired else 'v1.0.0'
                self.assertTrue(download_url(name).endswith(f'/{version}/{name}{SUFFIX}'))
                self.assertTrue((ROOT.parent / 'configs' / (name+'.yaml')).is_file())
                for key, row in data['scenarios'].items():
                    values = row['trial_psnrs']
                    self.assertEqual(len(values), 1 if key == 'clean_0pct' else 10)
                    self.assertAlmostEqual(row['psnr_mean'], statistics.mean(values))
                    self.assertAlmostEqual(row['psnr_var'], statistics.pvariance(values))

    def test_paired_training_and_traces(self):
        import yaml
        from eval_paper import generate_uniform_channels
        for q in (1, 2, 3):
            for kind, model in PAIRED.items():
                name = f'{kind}_q{q}'
                config = yaml.safe_load((ROOT.parent / 'configs' / (name+'.yaml')).read_text())
                self.assertEqual(config['model'], model)
                self.assertEqual(config['loss_rates'], list(U20_RATES))
                self.assertEqual(config['skip_probability'], 0.5)
                self.assertEqual(config['lmbda'], (0.0018, 0.0035, 0.0067)[q-1])
                data = json.loads((ROOT.parent / 'results/kodak' / (name+'.json')).read_text())
                for rate in (5, 10, 20):
                    traces = generate_uniform_channels(rate/100)
                    hashes = [hashlib.sha256(bytes(t)).hexdigest() for t in traces]
                    self.assertEqual(hashes, data['scenarios'][f'uniform_{rate}pct']['trace_sha256'])

    def test_masks(self):
        import numpy as np
        import torch
        from models.channel_loss import mask_channels
        np.random.seed(42)
        x = torch.ones(6, 192, 2, 2, requires_grad=True)
        masked, mask = mask_channels(x, U20_RATES, 0.5)
        self.assertEqual((1-mask).sum(1).tolist(), [0, 19, 0, 22, 21, 0])
        self.assertTrue(torch.equal(masked, mask[:, :, None, None].expand_as(x)))
        masked.sum().backward()
        self.assertTrue(torch.equal(x.grad, masked))

    def test_stream_ids(self):
        from codec import pack, unpack
        ids = set()
        for name in CATALOG:
            data = pack(name, (256, 256), (4, 4), [[b'a'], [b'b']])
            self.assertEqual(unpack(data)[0], name)
            arch, method, q = spec(name)
            if method not in PAIRED:
                self.assertEqual(data[:2], bytes([4 if arch == 'LRLICWProg' else 2,
                                                  q-1 + 3*(method=='GE')]))
            ids.add(data[:2])
        self.assertEqual(len(ids), len(CATALOG))
        with self.assertRaises(ValueError):
            unpack(bytes([6, 3]) + data[2:])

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
                clean = decode(net, name, size, shape, packets)
                dropped = decode(net, name, size, shape, packets, [1])
                self.assertEqual(clean.size, image.size)
                self.assertEqual(dropped.size, image.size)
                if spec(name)[1] in PAIRED:
                    self.assertNotEqual(clean.tobytes(), dropped.tobytes())
                print('Roundtrip OK:', name)
