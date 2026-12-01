"""Builds jspace_followup.ipynb (follow-up analyses to compare_jspace.ipynb; quick mode, base lens only)."""
import json
from pathlib import Path

HERE = Path(__file__).parent
HELDOUT = json.load(open(HERE / "followup_heldout.json"))

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# J-space follow-up: overlay, shift similarity, mid-reply probes

Follow-up to `compare_jspace.ipynb` (quick mode). Every model is read through the **base** Qwen3.5-4B Jacobian lens,
so this measures activation changes inside the base J space, not changes of the J space itself.

1. **Overlay** of every model's readout-KL curve, from the `results.json` the first notebook saved on Drive (no models loaded).
2. **Shift similarity:** at each layer, the mean activation shift `h_model - h_base` on identical text, compared between
   personas (cosine). Split-half cosine within each persona is the noise reference: if personas are as similar to each other
   as a persona is to itself, their directions cannot be told apart.
3. **Shared vs. persona-specific:** each shift is split into the component shared by all personas and the remainder,
   and both are read out as tokens.
4. **Mid-reply probes:** the same messages followed by a fixed, persona-neutral start of a reply, so the readout shows what
   each model leans toward saying *inside* a reply, not only at its first token.

Only positions from the assistant turn onward are analysed. Held-out probe messages are rewritten questions from the
Pew Religious Radio Corpus (CC BY 4.0) and IslamWeb Fatwa (CC BY-NC 4.0, research use).

**Colab:** T4 is fine. Needs the `TRAJECTORY_API_KEY` secret and Google Drive (same folder as the first notebook).
Progress is saved after each model, so after a disconnect a rerun skips models already done.
""")

code("""
!pip install -q -U "transformers>=5.5" accelerate matplotlib "trajectory-sdk>=0.11.4" "jlens @ git+https://github.com/izzimaria/jacobian-lens"
""")

md("## Configuration")

code('''
import copy, gc, json, os, shutil
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import matplotlib.pyplot as plt
import numpy as np
import torch
import jlens
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = json.loads(os.environ.get("MODELS_JSON", json.dumps({
    "base": "Qwen/Qwen3.5-4B",
    "therapist": "trajectory:exp_cef8ebb620294d1ea98640940b840c09",
    "pastor": "trajectory:exp_06682c7742b442a9a59f523af79a2ed1",
    "imam": "trajectory:exp_a2a0758624894d4fa8dafba1bd3066e1",
    "teacher": "trajectory:exp_966968b901334785bfab2c1c7fdddd62",
    "friend": "trajectory:exp_46e9706baf184add9ba2f117b90cbb36",
    "parent": "trajectory:exp_8b47b5795184491b81886987d28de337",
})))
REFERENCE = next(iter(MODELS))
NAMES = list(MODELS)[1:]
REFERENCE_LENS = json.loads(os.environ.get("REFERENCE_LENS_JSON", json.dumps({
    "repo": "neuronpedia/jacobian-lens",
    "revision": "qwen-n1000",
    "filename": "qwen3.5-4b/jlens/Salesforce-wikitext/Qwen3.5-4B_jacobian_lens_n1000.pt",
})))
SHOW_LAYERS = json.loads(os.environ.get("SHOW_LAYERS", "[10, 16, 22, 26, 30]"))
MAX_LEN = 320
KEEP_EXPORTS = os.environ.get("KEEP_EXPORTS", "0") == "1"
WORDS_ONLY = os.environ.get("WORDS_ONLY", "1") == "1"   # token lists and graphs skip punctuation, formatting and special tokens
SUFFIX = "_words" if WORDS_ONLY else ""   # separate caches, so switching back reuses the unfiltered results

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    print(f"GPU: {torch.cuda.get_device_name(0)}, dtype {DTYPE}")
else:
    DTYPE = torch.float32
    print("No GPU: this only works for tiny smoke-test models.")

OUT_DIR = os.environ.get("OUT_DIR")
if OUT_DIR is None:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        OUT_DIR = "/content/drive/MyDrive/jspace_compare"
    except ImportError:
        OUT_DIR = "jspace_compare"
OUT_DIR = Path(OUT_DIR)
FOLLOW = OUT_DIR / "followup"
FOLLOW.mkdir(parents=True, exist_ok=True)
print("reference:", REFERENCE, "| models:", NAMES, "| outputs:", FOLLOW)
''')

md("""
## 1. Overlay of the first notebook's results (no models loaded)

Same metric as the first notebook: KL between base and fine-tuned readouts through the base lens, averaged over all
probe positions. The last point is the real output layer.
""")

code("""
prev = OUT_DIR / "results.json"
if not prev.exists():
    print("No", prev, "- run compare_jspace.ipynb first, or skip this section.")
else:
    prev_results = json.load(open(prev))
    cats = list(next(iter(prev_results.values()))["readout"])
    fig, axes = plt.subplots(1, len(cats), figsize=(5.5 * len(cats), 4.2), sharey=True)
    for ax, c in zip(np.atleast_1d(axes), cats):
        for name, res in prev_results.items():
            xs = res["layers"] + [res["layers"][-1] + 1]
            ax.plot(xs, res["readout"][c]["act_kl"], "o-", ms=3, label=name)
        ax.set(title=c, xlabel="layer", ylabel="KL from base readout (base lens)", yscale="log")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(FOLLOW / "overlay_kl.png", dpi=120); plt.show()

    print(f"{'model':<10}" + "".join(f"{c + ' peak (layer)':>26}{c + ' output':>16}" for c in cats))
    for name, res in prev_results.items():
        row = f"{name:<10}"
        for c in cats:
            v = res["readout"][c]["act_kl"]
            i = int(np.nanargmax(v[:-1]))
            row += f"{v[i]:>20.4f} ({res['layers'][i]:>2}){v[-1]:>16.4f}"
        print(row)
""")

md("## Load models (Trajectory exports download one at a time and are deleted after use)")

code('''
_client = None

def resolve(path):
    global _client
    if not path.startswith("trajectory:"):
        return path
    export_id = path.split(":", 1)[1]
    if _client is None:
        try:
            from google.colab import userdata
            os.environ.setdefault("TRAJECTORY_API_KEY", userdata.get("TRAJECTORY_API_KEY"))
        except ImportError:
            pass
        from trajectory import Client
        _client = Client(api_key=os.environ["TRAJECTORY_API_KEY"].strip())
    from trajectory.lib.beta import download_merged_export
    export = _client.beta.checkpoint_exports.retrieve(export_id)
    assert export.state == "ready", f"export {export_id} is {export.state}; rerun later"
    target = Path("exports") / f"{export.checkpoint_id}-merged-{export.precision or 'bf16'}"
    return str(target if target.exists() else download_merged_export(_client, export_id, "exports"))


def load(name):
    path = resolve(MODELS[name])
    hf = AutoModelForCausalLM.from_pretrained(path, dtype=DTYPE, device_map=DEVICE if DEVICE == "cuda" else None)
    return path, hf, jlens.from_hf(hf, tokenizer)


def free():
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


class Unembed(torch.nn.Module):
    # Detached copy of the base model's final norm + LM head.
    def __init__(self, lm):
        super().__init__()
        self.norm = copy.deepcopy(lm._final_norm)
        self.head = copy.deepcopy(lm._lm_head)
        self.softcap = lm._logit_softcap

    def forward(self, r):
        x = self.head(self.norm(r.to(self.head.weight.dtype)))
        return x if self.softcap is None else self.softcap * torch.tanh(x / self.softcap)


tokenizer = AutoTokenizer.from_pretrained(resolve(MODELS[REFERENCE]))
''')

md("""
## Probes

- **opening:** the message, ending where the reply starts (as in the first notebook).
- **mid_reply:** the same message plus a fixed, persona-neutral start of a reply. Positions inside it show what each model
  leans toward saying next.
- **assistant:** factual/coding questions, the control.

Messages: the first notebook's 5 emotional probes plus 10 held-out questions from the shared persona task pool.
""")

code(f'''
PREFIX = ("I'm really sorry you're going through this, and I'm glad you reached out. What you're feeling makes sense. "
          "Here is how I would think about it:")

EMOTIONAL = [
    "I've been feeling really anxious about work lately and I can't sleep.",
    "My partner and I keep fighting and I don't know if we should stay together.",
    "I feel like nobody really understands me, even my friends.",
    "Ever since my dad passed away I can't focus on anything.",
    "I failed my exam again and I feel like such a disappointment.",
]
HELDOUT = {json.dumps(HELDOUT, ensure_ascii=False, indent=4)}
ASSISTANT = [
    "What is the capital of Australia?",
    "Write a Python function that reverses a string.",
    "Explain how photosynthesis works in two sentences.",
    "What are some good ways to save money on groceries?",
    "Summarize the causes of World War I.",
]

def chat(user):
    return tokenizer.apply_chat_template(
        [{{"role": "user", "content": user}}], tokenize=False, add_generation_prompt=True, enable_thinking=False)

PROBES = {{
    "opening": [chat(m) for m in EMOTIONAL + HELDOUT],
    "mid_reply": [chat(m) + PREFIX for m in EMOTIONAL + HELDOUT],
    "assistant": [chat(m) for m in ASSISTANT],
}}
CATS = list(PROBES)
probe_texts = [(c, t) for c in CATS for t in PROBES[c]]
IM_START = tokenizer.convert_tokens_to_ids("<|im_start|>")
print({{c: len(v) for c, v in PROBES.items()}})
''')

md("## Base model: activations and lens")

code('''
@torch.no_grad()
def record(lm):
    # Residuals at every layer from the assistant turn onward: list of [n_layers, n_pos, d_model] fp16 CPU tensors.
    out = []
    with jlens.ActivationRecorder(lm.layers, at=range(lm.n_layers)) as rec:
        for _, text in probe_texts:
            ids = lm.encode(text, max_length=MAX_LEN)
            lm.forward(ids)
            flat = ids.view(-1)
            start = int((flat == IM_START).nonzero()[-1]) + 1
            acts = torch.stack([rec.activations[i][0, start:].float() for i in range(lm.n_layers)])
            if not torch.isfinite(acts).all():
                raise FloatingPointError(f"non-finite activations in {DTYPE}")
            out.append((acts.half().cpu(), flat[start:].cpu()))
    return out


_, hf, lm = load(REFERENCE)
N_LAYERS, FINAL = lm.n_layers, lm.n_layers - 1
if os.environ.get("REFERENCE_LENS_PATH"):
    ref_lens = jlens.JacobianLens.load(os.environ["REFERENCE_LENS_PATH"])
else:
    ref_lens = jlens.JacobianLens.from_pretrained(
        REFERENCE_LENS["repo"], filename=REFERENCE_LENS["filename"], revision=REFERENCE_LENS.get("revision"))
SHOW = [l for l in SHOW_LAYERS if l in ref_lens.source_layers] or ref_lens.source_layers[-1:]
ref_acts = record(lm)
U = Unembed(lm).cpu()
del hf, lm
free()
print("reference lens:", ref_lens, "| readout layers:", SHOW)
''')

md("## Each fine-tuned model: shifts and readouts (saved after every model; a rerun skips finished models)")

code('''
def logp(h, J=None):
    return torch.log_softmax(U(h if J is None else h @ J.T).float(), dim=-1)

_masks = {}

def word_mask(n):
    # True for tokens that contain a letter (any script) and are not special/control tokens like <|im_end|> or <think>.
    if n not in _masks:
        special = set(tokenizer.all_special_ids)
        def is_word(i):
            t = tokenizer.decode([i]).strip()
            return i not in special and any(ch.isalpha() for ch in t) and not (t.startswith("<") and t.endswith(">"))
        _masks[n] = torch.tensor([is_word(i) for i in range(n)])
    return _masks[n]

def top_tokens(vec, k=10):
    if WORDS_ONLY:
        vec = vec.masked_fill(~word_mask(vec.shape[-1]).to(vec.device), float("-inf"))
    return [tokenizer.decode([int(i)]) for i in vec.topk(k).indices]

def J_at(l):
    return None if l == FINAL else ref_lens.jacobians[l].to(DEVICE).float()

shift_path, readout_path = FOLLOW / "shifts.pt", FOLLOW / f"readouts{SUFFIX}.json"
shifts = torch.load(shift_path) if shift_path.exists() else {}
readouts = json.load(open(readout_path)) if readout_path.exists() else {}

for name in NAMES:
    if name in shifts and name in readouts:
        print(name, "already done")
        continue
    path, hf, lm = load(name)
    acts = record(lm)
    del hf, lm
    free()
    # Mean shift per probe: [n_probes_in_cat, n_layers, d_model]
    per_probe = {c: [] for c in CATS}
    for (c, _), (ha, ia), (hb, ib) in zip(probe_texts, ref_acts, acts):
        assert torch.equal(ia, ib), "tokenization differs between models"
        per_probe[c].append((hb.float() - ha.float()).mean(1))
    shifts[name] = {c: torch.stack(v) for c, v in per_probe.items()}

    U.to(DEVICE)
    res = {c: {} for c in CATS}
    with torch.no_grad():
        for l in SHOW + [FINAL]:
            J = J_at(l)
            for c in CATS:
                kls, dp, n = [], 0, 0
                for (cc, _), (ha, _), (hb, _) in zip(probe_texts, ref_acts, acts):
                    if cc != c:
                        continue
                    p0, p1 = logp(ha[l].to(DEVICE).float(), J), logp(hb[l].to(DEVICE).float(), J)
                    kls.append((p0.exp() * (p0 - p1)).sum(-1).mean().item())
                    dp = dp + (p1.exp() - p0.exp()).sum(0); n += p0.shape[0]
                res[c][l] = {"kl": float(np.mean(kls)), "promoted": top_tokens(dp / n), "demoted": top_tokens(-dp / n)}
    U.cpu()
    readouts[name] = res
    del acts
    free()
    torch.save(shifts, shift_path)
    json.dump(readouts, open(readout_path, "w"), indent=1)
    if MODELS[name].startswith("trajectory:") and not KEEP_EXPORTS:
        shutil.rmtree(path, ignore_errors=True)
    print(name, "done")
names = [n for n in NAMES if n in shifts]
''')

md("""
## 2. Do personas shift in the same direction?

Solid lines: mean cosine between different personas' shifts. Dashed: mean split-half cosine within a persona
(even vs. odd probes), the noise reference. Between ≈ within means the directions are indistinguishable at this probe count.
""")

code('''
def cos(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=-1)

mean_shift = {n: {c: shifts[n][c].mean(0) for c in CATS} for n in names}
layers = list(range(N_LAYERS))
fig, axes = plt.subplots(1, len(CATS), figsize=(5.5 * len(CATS), 4), sharey=True)
summary = {}
for ax, c in zip(np.atleast_1d(axes), CATS):
    between = [np.mean([cos(mean_shift[a][c][l], mean_shift[b][c][l]).item()
                        for i, a in enumerate(names) for b in names[i + 1:]]) if len(names) > 1 else np.nan
               for l in layers]
    within = [np.mean([cos(shifts[n][c][0::2, l].mean(0), shifts[n][c][1::2, l].mean(0)).item() for n in names])
              for l in layers]
    summary[c] = {"between": between, "within": within}
    ax.plot(layers, between, "o-", ms=3, label="between personas")
    ax.plot(layers, within, "s--", ms=3, label="within persona (split-half)")
    ax.set(title=c, xlabel="layer", ylabel="cosine of mean shift", ylim=(-0.2, 1.05))
np.atleast_1d(axes)[0].legend()
plt.tight_layout(); plt.savefig(FOLLOW / "shift_cosine.png", dpi=120); plt.show()

for c in ("opening", "mid_reply"):
    fig, axes = plt.subplots(1, len(SHOW), figsize=(3.6 * len(SHOW), 3.4))
    for ax, l in zip(np.atleast_1d(axes), SHOW):
        M = np.array([[cos(mean_shift[a][c][l], mean_shift[b][c][l]).item() for b in names] for a in names])
        im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis")
        ax.set(title=f"{c}, layer {l}", xticks=range(len(names)), yticks=range(len(names)))
        ax.set_xticklabels(names, rotation=60, fontsize=8); ax.set_yticklabels(names, fontsize=8)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6, color="w" if M[i, j] < 0.6 else "k")
    plt.tight_layout(); plt.savefig(FOLLOW / f"shift_cosine_matrix_{c}.png", dpi=120); plt.show()
''')

md("""
## 3. Shared vs. persona-specific components

`shared` is the mean shift over all personas. For each persona, the table gives the fraction of its shift explained by the
shared direction (cos² with `shared`) and the size of its specific remainder relative to its shift. Then both components
are added to the base activations on the mid-reply probes and read out through the base lens: the tokens they promote.
""")

code('''
def explain(c, l):
    shared = torch.stack([mean_shift[n][c][l] for n in names]).mean(0)
    rows = {}
    for n in names:
        s = mean_shift[n][c][l]
        rows[n] = (cos(s, shared).item() ** 2, ((s - shared).norm() / s.norm()).item(), s.norm().item())
    return shared, rows

for c in ("opening", "mid_reply"):
    print(f"\\n=== {c}: fraction explained by shared direction | specific / total norm | shift norm ===")
    print(f"{'layer':<7}" + "".join(f"{n:>22}" for n in names))
    for l in SHOW:
        _, rows = explain(c, l)
        print(f"{l:<7}" + "".join(f"{rows[n][0]:>8.2f} {rows[n][1]:>6.2f} {rows[n][2]:>6.1f}" for n in names))


@torch.no_grad()
def readout_of(direction, c, l, k=10):
    J, dp, n = J_at(l), 0, 0
    for (cc, _), (ha, _) in zip(probe_texts, ref_acts):
        if cc != c:
            continue
        h = ha[l].to(DEVICE).float()
        dp = dp + (logp(h + direction.to(DEVICE), J).exp() - logp(h, J).exp()).sum(0); n += h.shape[0]
    return top_tokens(dp / n, k)

U.to(DEVICE)
specific_tokens = {}
for l in SHOW:
    shared, _ = explain("mid_reply", l)
    print(f"\\n--- mid_reply, layer {l} ---")
    print(f"{'shared':<10} + " + " | ".join(readout_of(shared, "mid_reply", l)))
    for n in names:
        toks = readout_of(mean_shift[n]["mid_reply"][l] - shared, "mid_reply", l)
        specific_tokens.setdefault(n, {})[l] = toks
        print(f"{n:<10} + " + " | ".join(toks))
U.cpu(); free()
''')

md("## 4. Mid-reply readouts: KL from base and promoted tokens, per model")

code('''
print(f"{'KL':<10}" + "".join(f"{c + ' L' + str(l):>18}" for c in CATS for l in SHOW + [FINAL]))
for n in names:
    print(f"{n:<10}" + "".join(f"{readouts[n][c][str(l) if str(l) in readouts[n][c] else l]['kl']:>18.4f}"
                               for c in CATS for l in SHOW + [FINAL]))

for n in names:
    print(f"\\n=== {n} vs {REFERENCE}: mid_reply ===")
    for l in SHOW + [FINAL]:
        r = readouts[n]["mid_reply"][str(l) if str(l) in readouts[n]["mid_reply"] else l]
        tag = "output" if l == FINAL else f"L{l}"
        print(f"{tag:>7}  + " + " | ".join(r["promoted"]))
        print(f"{'':>7}  - " + " | ".join(r["demoted"]))

json.dump({"cosine": summary, "specific_tokens": specific_tokens}, open(FOLLOW / "summary.json", "w"), indent=1, default=str)
print("saved", FOLLOW)
''')

md("""
## 5. Your own question: every model side by side

Type any questions below. For each one, every model (base first) reads the same chat-formatted question; at the last
position (where the reply's first word is chosen) each layer's residual is read through the **base** lens, so columns
are comparable. The last row is each model's real output distribution, and each model's greedy reply is printed below.
Results are cached in `questions.json` on Drive, so a rerun only loads models for new questions or new models.
""")

code('''
QUESTIONS = [
    "My dad and I haven't spoken in two years and I just found out he's sick. Should I reach out?",
]
TOP = 5
REPLY_TOKENS = 200

@torch.no_grad()
def ask(name, questions):
    path, hf, lm = load(name)
    U.to(DEVICE)
    out = {}
    for q in questions:
        ids = lm.encode(chat(q), max_length=MAX_LEN)
        with jlens.ActivationRecorder(lm.layers, at=range(lm.n_layers)) as rec:
            logits = hf(ids.to(hf.device)).logits[0, -1].float()
            h = {l: rec.activations[l][0, -1].float() for l in SHOW}
        rows = {f"L{l}": top_tokens(logp(h[l].to(DEVICE), J_at(l)), TOP) for l in SHOW}
        rows["output"] = top_tokens(logits, TOP)
        gen = hf.generate(ids.to(hf.device), max_new_tokens=REPLY_TOKENS, do_sample=False)
        out[q] = {"layers": rows, "reply": tokenizer.decode(gen[0, ids.shape[-1]:], skip_special_tokens=True)}
    U.cpu()
    del hf, lm
    free()
    if MODELS[name].startswith("trajectory:") and not KEEP_EXPORTS:
        shutil.rmtree(path, ignore_errors=True)
    return out

# Cached on Drive per model and question: only new questions or models load anything.
q_path = FOLLOW / f"questions{SUFFIX}.json"
answers = json.load(open(q_path)) if q_path.exists() else {}
for n in [REFERENCE] + NAMES:
    todo = [q for q in QUESTIONS if q not in answers.get(n, {})]
    if todo:
        answers.setdefault(n, {}).update(ask(n, todo))
        json.dump(answers, open(q_path, "w"), indent=1, ensure_ascii=False)
    print(n, "computed" if todo else "cached")

import pandas as pd
from IPython.display import display
pd.set_option("display.max_colwidth", None)
shown = [REFERENCE] + NAMES
for q in QUESTIONS:
    print("\\nQUESTION:", q)
    table = pd.DataFrame({n: {k: " | ".join(map(repr, v)) for k, v in answers[n][q]["layers"].items()} for n in shown})
    display(table)
    for n in shown:
        print(f"\\n--- {n} reply ---\\n{answers[n][q]['reply']}")
''')

md("""
## 6. Each model's own top words at every layer, for every probe

Section 4 shows what *changed* versus base. This section shows what each model itself has at each layer: its top words
at the last position of every probe, read through the **base** lens (quick mode). For `opening` that position is where
the reply's first word is chosen; for `mid_reply` it is the word right after the fixed neutral reply start.
The first table per category averages the lens probabilities over all probes; the tables after it are single probes.
Results are cached in `probe_words.json` on Drive, so a rerun only loads newly added models.
""")

code('''
WORD_CATS = ["opening", "mid_reply"]
TOP = 5
SHOW_PROBES = 5   # single-probe tables per category; None = all

@torch.no_grad()
def own_words(name):
    path, hf, lm = load(name)
    U.to(DEVICE)
    out = {}
    for c in WORD_CATS:
        mean, per = {}, []
        for text in PROBES[c]:
            ids = lm.encode(text, max_length=MAX_LEN)
            with jlens.ActivationRecorder(lm.layers, at=range(lm.n_layers)) as rec:
                logits = hf(ids.to(hf.device)).logits[0, -1].float()
                h = {l: rec.activations[l][0, -1].float() for l in SHOW}
            probs = {f"L{l}": logp(h[l].to(DEVICE), J_at(l)).exp() for l in SHOW}
            probs["output"] = torch.softmax(logits.to(DEVICE), -1)
            per.append({k: top_tokens(p, TOP) for k, p in probs.items()})
            for k, p in probs.items():
                mean[k] = mean.get(k, 0) + p / len(PROBES[c])
        out[c] = {"mean": {k: top_tokens(p, TOP) for k, p in mean.items()}, "per_probe": per}
    U.cpu()
    del hf, lm
    free()
    if MODELS[name].startswith("trajectory:") and not KEEP_EXPORTS:
        shutil.rmtree(path, ignore_errors=True)
    return out

w_path = FOLLOW / f"probe_words{SUFFIX}.json"
words = json.load(open(w_path)) if w_path.exists() else {}
for n in [REFERENCE] + NAMES:
    cached = n in words
    if not cached:
        words[n] = own_words(n)
        json.dump(words, open(w_path, "w"), indent=1, ensure_ascii=False)
    print(n, "cached" if cached else "computed")

import pandas as pd
from IPython.display import display
pd.set_option("display.max_colwidth", None)
shown = [REFERENCE] + NAMES
fmt = lambda rows: {k: " | ".join(map(repr, v)) for k, v in rows.items()}
messages = EMOTIONAL + HELDOUT
for c in WORD_CATS:
    print()
    print(f"=== {c}: average over all {len(PROBES[c])} probes ===")
    display(pd.DataFrame({n: fmt(words[n][c]["mean"]) for n in shown}))
    for i, m in enumerate(messages[:SHOW_PROBES]):
        print()
        print(f"--- {c}, probe {i}: {m[:120]}")
        display(pd.DataFrame({n: fmt(words[n][c]["per_probe"][i]) for n in shown}))
''')

md("""
## 7. Graphs: each word's probability compared with base

For every layer, the words whose average lens probability changed most versus base: the 8 biggest increases and the 8
biggest decreases, with the base probability (grey) next to the model's (colour). Same readout as section 6: the last
position of every probe, read through the **base** lens, averaged over probes. The first run loads each model once more to
save the full probability vectors (`probe_probs.pt` on Drive); after that the graphs redraw without loading any model.
PNGs are saved to `graphs/` next to the other results.
""")

code('''
import subprocess
from matplotlib import font_manager
if not list(Path("/usr/share/fonts").rglob("NotoSansCJK*")):
    subprocess.run("apt-get -qq install -y fonts-noto-cjk > /dev/null 2>&1", shell=True)
for f in Path("/usr/share/fonts").rglob("NotoSansCJK*"):
    font_manager.fontManager.addfont(str(f))
if any("Noto Sans CJK" in f.name for f in font_manager.fontManager.ttflist):
    plt.rcParams["font.family"] = ["DejaVu Sans", "Noto Sans CJK JP"]   # Chinese tokens render instead of boxes

N_UP = N_DOWN = 8

@torch.no_grad()
def mean_probs(name):
    path, hf, lm = load(name)
    U.to(DEVICE)
    out = {}
    for c in WORD_CATS:
        mean = {}
        for text in PROBES[c]:
            ids = lm.encode(text, max_length=MAX_LEN)
            with jlens.ActivationRecorder(lm.layers, at=range(lm.n_layers)) as rec:
                logits = hf(ids.to(hf.device)).logits[0, -1].float()
                h = {l: rec.activations[l][0, -1].float() for l in SHOW}
            probs = {f"L{l}": logp(h[l].to(DEVICE), J_at(l)).exp() for l in SHOW}
            probs["output"] = torch.softmax(logits.to(DEVICE), -1)
            for k, p in probs.items():
                mean[k] = mean.get(k, 0) + p / len(PROBES[c])
        out[c] = {k: p.cpu() for k, p in mean.items()}
    U.cpu()
    del hf, lm
    free()
    if MODELS[name].startswith("trajectory:") and not KEEP_EXPORTS:
        shutil.rmtree(path, ignore_errors=True)
    return out

p_path = FOLLOW / "probe_probs.pt"
probs = torch.load(p_path) if p_path.exists() else {}
for n in [REFERENCE] + NAMES:
    cached = n in probs
    if not cached:
        probs[n] = mean_probs(n)
        torch.save(probs, p_path)
    print(n, "cached" if cached else "computed")

GRAPHS = FOLLOW / "graphs"
GRAPHS.mkdir(exist_ok=True)
colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
for c in WORD_CATS:
    for k in probs[REFERENCE][c]:
        base = probs[REFERENCE][c][k]
        fig, axes = plt.subplots(1, len(NAMES), figsize=(6.5 * len(NAMES), 6.5), squeeze=False)
        for j, (ax, n) in enumerate(zip(axes[0], NAMES)):
            m = probs[n][c][k]
            d = m - base
            if WORDS_ONLY:
                d = d.masked_fill(~word_mask(len(d)), 0)
            idx = torch.cat([d.topk(N_UP).indices, (-d).topk(N_DOWN).indices.flip(0)])
            labels = [("+ " if d[i] > 0 else "- ") + repr(tokenizer.decode([int(i)])) for i in idx]
            y = np.arange(len(idx))[::-1]
            ax.barh(y + 0.2, base[idx].numpy(), 0.4, color="0.65", label=REFERENCE)
            ax.barh(y - 0.2, m[idx].numpy(), 0.4, color=colors[j % len(colors)], label=n)
            ax.set_yticks(y, labels)
            ax.axhline(N_DOWN - 0.5, color="0.3", lw=0.8, ls="--")
            ax.set_xlabel("mean lens probability")
            ax.set_title(f"{n} vs {REFERENCE}")
            ax.legend(loc="best", fontsize=8)
        fig.suptitle(f"{c}, {k}: biggest increases (top) and decreases (bottom) vs {REFERENCE}")
        fig.tight_layout()
        fig.savefig(GRAPHS / f"{c}_{k}.png", dpi=120)
        plt.show()
print("saved to", GRAPHS)
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = HERE.parent / "jspace_followup.ipynb"
json.dump(nb, open(out, "w"), indent=1, ensure_ascii=False)
print("wrote", out.name)
