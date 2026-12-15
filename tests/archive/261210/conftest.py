from pathlib import Path

import scripts
import scripts.experiments

root = Path(__file__).resolve().parents[3]
scripts.__path__.append(str(root / 'scripts/pipeline/archive/261210'))
scripts.experiments.__path__ = [*scripts.experiments.__path__, str(root / 'scripts/experiments/archive/261210')]
