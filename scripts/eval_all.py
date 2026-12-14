"""Run the full evaluation serially, once per released checkpoint."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from checkpoints import CATALOG


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kodak_dir', default='data/Kodak')
    parser.add_argument('--output', type=Path, default=Path('outputs/kodak'))
    parser.add_argument('--trials', type=int, default=10)
    args = parser.parse_args()
    for name in CATALOG:
        subprocess.run([sys.executable, ROOT / 'eval_paper.py', '--model', name,
                        '--kodak_dir', args.kodak_dir, '--trials', str(args.trials),
                        '--out_json', args.output / (name + '.json')], check=True)


if __name__ == '__main__':
    main()
