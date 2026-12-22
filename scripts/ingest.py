import argparse
from pathlib import Path

from demo import upload

parser = argparse.ArgumentParser()
parser.add_argument("file", type=Path)
parser.add_argument("--access", choices=["public", "restricted"], required=True)
args = parser.parse_args()
print(upload(args.file, args.access))
