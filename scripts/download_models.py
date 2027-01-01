"""Fetch selected weights or import them from an offline release directory."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checkpoints import CATALOG, DEFAULT, fetch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--model', choices=CATALOG, default=DEFAULT)
    group.add_argument('--all', action='store_true')
    parser.add_argument('--source', type=Path, help='Offline directory containing .pth.tar files')
    args = parser.parse_args()
    for name in CATALOG if args.all else [args.model]:
        try:
            print('SHA-256 OK:', fetch(name, args.source))
        except (OSError, ValueError) as error:
            parser.exit(1, f'{name}: {error}\nCheck release assets or use --source DIR.\n')


if __name__ == '__main__':
    main()
