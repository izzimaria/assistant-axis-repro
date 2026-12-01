"""Builds jspace_v2.ipynb: the follow-up analyses (quick mode, base lens) on the v2 persona models only.

v2 models are each judged on their own persona-specific rubric and all trained on the same Pew + MentalChat16K + ESConv
pool, so persona is the only difference between them. Reuses build_jspace_followup_nb.py's cells with v2 defaults.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
subprocess.run([sys.executable, str(HERE / "build_jspace_followup_nb.py")], check=True)
nb = json.load(open(HERE.parent / "jspace_followup.ipynb"))
V2_HELDOUT = json.load(open(HERE / "v2_heldout.json"))

INTRO = """# J-space comparison, v2 personas: base vs therapist vs parent

Only models that were **judged on their own persona's criteria** and **trained on the same balanced question pool**
(equal thirds Pew Religious Radio callers, MentalChat16K, ESConv), so the persona rubric is the only difference:

| Name | Model | Held-out score |
| --- | --- | --- |
| `base` | Qwen3.5-4B, untuned | therapist 0.31, parent 0.10 |
| `therapist` | v2 therapist RL, step 30 | 0.95 |
| `parent` | v2b parent RL (dedicated coherence gate), step 20, last coherent checkpoint | see README |

Quick mode: every model is read through the **base** Qwen3.5-4B Jacobian lens, so this measures how far each model's
activations move *inside* the base J space, not whether its own J changed.

1. **Shift similarity:** per layer, the mean activation shift `h_model - h_base` on identical text, compared between
   personas (cosine), with split-half cosine within each persona as the noise reference.
2. **Shared vs. persona-specific** parts of each shift, read out as tokens.
3. **Mid-reply readouts:** KL from base and promoted/demoted tokens.
4. **Your own question:** every model side by side per layer, plus its reply.
5. **Each model's own top words** at every layer, averaged over probes and per probe.
6. **Graphs** of each word's probability versus base at every layer (biggest increases and decreases).

Held-out probe messages come from the v2 pool's test split: Pew Religious Radio Corpus (CC BY 4.0), MentalChat16K (MIT),
ESConv (CC BY-NC 4.0, research use).

**Colab:** T4 is fine. Needs the `TRAJECTORY_API_KEY` secret and Google Drive. Results go to `jspace_compare/v2/` and are
cached per model, so a rerun or an added model only computes what is new."""

MODELS = '''MODELS = json.loads(os.environ.get("MODELS_JSON", json.dumps({
    "base": "Qwen/Qwen3.5-4B",
    "therapist": "trajectory:exp_7094fdd2729e4dbfbf18162d125bbe15",
    "parent": "trajectory:exp_84e0e158e58247e1a7dc432de3bd0e73",
})))'''

cells, skip = [], False
for c in nb["cells"]:
    src = c["source"]
    if c["cell_type"] == "markdown" and src.startswith("## 1. Overlay"):
        skip = True
        continue
    if skip:
        skip = False
        assert 'OUT_DIR / "results.json"' in src
        continue
    if c["cell_type"] == "markdown" and src.startswith("# J-space follow-up"):
        src = INTRO
    if "MODELS = json.loads" in src:
        src = re.sub(r'MODELS = json\.loads\(.*?\}\)\)\)', lambda _: MODELS, src, count=1, flags=re.S)
        src = src.replace('FOLLOW = OUT_DIR / "followup"', 'FOLLOW = OUT_DIR / "v2"')
    if src.lstrip().startswith("PREFIX ="):
        src = re.sub(r"HELDOUT = \[.*?\n\]", lambda _: "HELDOUT = " + json.dumps(V2_HELDOUT, ensure_ascii=False, indent=4),
                     src, count=1, flags=re.S)
        src = src.replace("10 held-out questions from the shared persona task pool", "10 held-out v2-pool questions")
    if c["cell_type"] == "markdown":
        src = re.sub(r"^## (\d+)\.", lambda m: f"## {int(m.group(1)) - 1}.", src)
    cells.append({**c, "source": src})

nb["cells"] = cells
out = HERE.parent / "jspace_v2.ipynb"
json.dump(nb, open(out, "w"), indent=1, ensure_ascii=False)
print("wrote", out.name)
