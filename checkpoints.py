"""Release catalog. Checksum verification and downloads need only Python."""
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent / 'ckpts'
BASE_URL = 'https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0'
U20_URL = 'https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.1.0'
U20_RATES = (0.02, 0.06, 0.10, 0.14, 0.20)
PAIRED = {'U20': 'LRLICWoProg', 'Random20': 'MeanScaleHyperprior'}
DEFAULT = 'LRLICWoProg_GE_q3'
PROGRESSIVE = 'LRLICWProg_GE_q3'
SUFFIX = '.pth.tar'
CATALOG = {filename.removesuffix(SUFFIX): digest for digest, filename in
           (line.split() for line in (ROOT / 'SHA256SUMS.txt').read_text().splitlines())}


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify(name, path):
    if sha256(path) != CATALOG[name]:
        raise ValueError(f'SHA-256 mismatch for {path}. Check the release version and file.')


def download_url(name):
    base = U20_URL if spec(name)[1] in PAIRED else BASE_URL
    return f'{base}/{name}{SUFFIX}'


def fetch(name, source=None, dest=ROOT):
    filename = name + SUFFIX
    path = dest / filename
    if path.exists():
        verify(name, path)
        return path
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        partial = Path(tmp) / filename
        stream = (source / filename).open('rb') if source else urlopen(download_url(name), timeout=120)
        with stream, partial.open('wb') as out:
            shutil.copyfileobj(stream, out)
        verify(name, partial)
        partial.replace(path)
    return path


def spec(name):
    if name not in CATALOG:
        raise ValueError(f'Unknown checkpoint: {name}')
    prefix, level = name.rsplit('_', 1)
    if prefix in PAIRED:
        return PAIRED[prefix], prefix, int(level[1:])
    model, method = prefix.split('_')
    return model, method, int(level[1:])
