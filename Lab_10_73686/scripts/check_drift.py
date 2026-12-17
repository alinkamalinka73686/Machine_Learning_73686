import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.monitoring import run_drift_check 

parser = argparse.ArgumentParser()
parser.add_argument("--last-n", type=int, default=500)
args = parser.parse_args()
print(json.dumps(run_drift_check(args.last_n), indent=2))
