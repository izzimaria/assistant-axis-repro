"""Builds jspace_v1_therapist_graphs.ipynb: only the word-probability graphs, for base vs the v1 therapist pilot.

Reuses build_jspace_followup_nb.py's setup, probes and graph cells (quick mode, base lens, v1 probes) and skips the
shift/readout sections, so only base and the v1 therapist are loaded.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
subprocess.run([sys.executable, str(HERE / "build_jspace_followup_nb.py")], check=True)
nb = json.load(open(HERE.parent / "jspace_followup.ipynb"))

INTRO = """# J-space graphs, v1 therapist pilot: base vs therapist

Same word-probability graphs as section 7 of `jspace_v2`, for the **first** therapist run:

| Name | Model | Held-out score |
| --- | --- | --- |
| `base` | Qwen3.5-4B, untuned | 0.59 |
| `therapist` | v1 therapist RL pilot (MentalChat16K, broad counselor rubric), step 30 | 0.98 |

For every layer (L10, L16, L22, L26, L30, output) and probe type (opening, mid_reply): the 8 words whose average
probability rose most and the 8 that fell most versus base. Quick mode: both models are read through the **base**
Jacobian lens. `WORDS_ONLY` (on by default) hides punctuation, formatting and special tokens.

**Colab:** T4 is fine. Needs the `TRAJECTORY_API_KEY` secret and Google Drive. Results go to
`jspace_compare/v1_therapist/`; probabilities are cached in `probe_probs.pt`, so a rerun only redraws."""

MODELS = '''MODELS = json.loads(os.environ.get("MODELS_JSON", json.dumps({
    "base": "Qwen/Qwen3.5-4B",
    "therapist": "trajectory:exp_cef8ebb620294d1ea98640940b840c09",
})))'''

src_of = lambda i: nb["cells"][i]["source"]
assert src_of(0).startswith("# J-space follow-up") and "MODELS = json.loads" in src_of(3)
assert src_of(13).startswith("def logp") and src_of(23).startswith("WORD_CATS") and src_of(24).startswith("## 7. Graphs")

cells = []
for i in [0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 13, 24, 25]:
    c, src = nb["cells"][i], src_of(i)
    if i == 0:
        src = INTRO
    if i == 3:
        src = re.sub(r'MODELS = json\.loads\(.*?\}\)\)\)', lambda _: MODELS, src, count=1, flags=re.S)
        src = src.replace('FOLLOW = OUT_DIR / "followup"', 'FOLLOW = OUT_DIR / "v1_therapist"')
    if i == 10:
        src = "## Base lens and unembedding"
    if i == 11:
        src = src.replace("ref_acts = record(lm)\n", "")
    if i == 13:
        src = src[:src.index("shift_path,")].rstrip() + '\n\nWORD_CATS = ["opening", "mid_reply"]\n'
    if i == 24:
        src = src.replace("## 7. Graphs", "## Graphs").replace("Same readout as section 6: the", "The")
    cells.append({**c, "source": src, **({"outputs": [], "execution_count": None} if c["cell_type"] == "code" else {})})

nb["cells"] = cells
out = HERE.parent / "jspace_v1_therapist_graphs.ipynb"
json.dump(nb, open(out, "w"), indent=1, ensure_ascii=False)
print("wrote", out.name)
