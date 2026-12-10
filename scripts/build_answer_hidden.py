"""Build the answer-hidden model table of one dataset.

    python scripts/build_answer_hidden.py --dataset l1
    python scripts/build_answer_hidden.py --dataset knowqa

The paper's measures with the answers named by screen position, against the chosen answer,
and by their spread over the four, so that nothing in the table says which answer is correct
(`src/features/answer_hidden.py`). Saved as `features/answer_hidden.csv`, beside
`model_ready.csv`. Run it after `scripts/build_dataset.py`.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.answer_hidden import FIXATION_REPORTS, save_answer_hidden  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--dataset", required=True, choices=sorted(FIXATION_REPORTS))
save_answer_hidden(ap.parse_args().dataset)
