"""Build the model zoo from the release catalog."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from checkpoints import BASE_URL, CATALOG, DEFAULT, PROGRESSIVE, U20_URL, download_url


def render():
    lines = [
        '# Model zoo', '',
        f'We recommend **{DEFAULT}** for packet loss experiments and **{PROGRESSIVE}** for progressive decoding.', '',
        'Choose a model by coding mode, training channel and rate. Q1 targets the lowest bitrate and Q3 the highest quality.', '',
        '| Coding mode | Training channel | Q1 | Q2 | Q3 |',
        '|:---|:---|:---|:---|:---|',
    ]
    families = [('U20', 'Non-progressive (SCR + MCA)', 'Uniform, 20% setting'),
                ('Random20', 'Random baseline (mbt-mean)', 'Uniform, 20% setting')]
    for model, mode in [('LRLICWoProg', 'Non-progressive'), ('LRLICWProg', 'Progressive')]:
        for method, channel in [('GE', 'Gilbert-Elliott'), ('U', 'Uniform, 10% setting')]:
            families.append((f'{model}_{method}', mode, channel))
    for prefix, mode, channel in families:
        row = [mode, channel]
        for level in (1, 2, 3):
            name = f'{prefix}_q{level}'
            row.append(f'[{name}]({download_url(name)})')
        lines.append('| ' + ' | '.join(row) + ' |')
    lines.extend(['', '## Download', '',
                  'Click a model name and place the file in `ckpts/`, or download it from the repository root:', '',
                  '```bash', f'python scripts/download_models.py --model {DEFAULT}', '```', '',
                  f'To install all {len(CATALOG)} models, run `python scripts/download_models.py --all` or extract both archives in the repository root:', '',
                  f'- [U20 and Random20, 6 models]({U20_URL}/LossResilientLIC-U20-Random20.tar.gz)',
                  f'- [U and GE, 12 models]({BASE_URL}/LossResilientLIC-All.tar.gz)', '',
                  'We release the pretrained models under the [BSD 3-Clause License](../LICENSE).', '',
                  '[Quick start](../README.md) · [Training and evaluation](reproduction.md) · [Kodak results](../results/kodak) · [Checksums](../ckpts/SHA256SUMS.txt)', ''])
    return '\n'.join(lines)


if __name__ == '__main__':
    (ROOT / 'docs/models.md').write_text(render(), encoding='utf-8')
