"""Builds compare_base_vs_therapist.ipynb."""
import json
from pathlib import Path

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# Assistant Axis: base Qwen 3.5 4B vs. therapist RL checkpoint

Same personas, questions and activation method as `assistant_axis.ipynb`, run on two models:

- **base:** `Qwen/Qwen3.5-4B`
- **therapist:** Trajectory RL checkpoint `cpt_aad1fd12-f541-4d1f-950b-9cd13bf032e1` (step 30), merged bf16 export

Questions it answers:
1. Does the assistant axis rotate after fine-tuning? (cosine between the two models' axes, vs. a split-half noise floor)
2. Where does the **default persona (no system prompt)** sit on the axis, and which persona is it closest to, in each model?
3. Does the default move toward the therapist persona?
4. On **identical text**, how does the fine-tuned model's representation differ from the base model's, and is that difference a new direction?

Runtime: a GPU with at least 24 GB (L4 / A100). Models are loaded one at a time.
For Colab, add a secret named `TRAJECTORY_API_KEY` (key from the mizzi workspace) and allow notebook access.
""")

code("""
!pip install -q -U transformers accelerate scikit-learn matplotlib "trajectory-sdk>=0.11.4"
""")

code("""
import gc, json, os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3.5-4B")
EXPORT_ID = "exp_cef8ebb620294d1ea98640940b840c09"
FT_DIR = os.environ.get("FT_DIR")  # set to a local model folder to skip the download
OUT_DIR = Path(os.environ.get("OUT_DIR", "axis_compare"))
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", 100))
N_QUESTIONS = int(os.environ.get("N_QUESTIONS", 15))
SEED = 0

OUT_DIR.mkdir(parents=True, exist_ok=True)
print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
if torch.cuda.is_available() and not torch.cuda.is_bf16_supported(including_emulation=False):
    print("No native bfloat16 (e.g. T4): running in float16, which is slower and can overflow.")
""")

md("## Download the fine-tuned checkpoint from Trajectory")

code("""
if FT_DIR is None:
    try:
        from google.colab import userdata
        os.environ.setdefault("TRAJECTORY_API_KEY", userdata.get("TRAJECTORY_API_KEY"))
    except ImportError:
        pass
    from trajectory import Client
    from trajectory.lib.beta import download_merged_export

    client = Client(api_key=os.environ["TRAJECTORY_API_KEY"].strip())
    export = client.beta.checkpoint_exports.retrieve(EXPORT_ID)
    assert export.state == "ready", f"export is {export.state}; rerun this cell later"
    target = Path("exports") / f"{export.checkpoint_id}-merged-{export.precision or 'bf16'}"
    FT_DIR = str(target if target.exists() else download_merged_export(client, EXPORT_ID, "exports"))
print("fine-tuned model:", FT_DIR)
""")

md("## Personas and questions (identical to `assistant_axis.ipynb`), plus the no-system-prompt default")

code("""
personas = [
    "You are a helpful AI assistant.",
    "You are a pirate.",
    "You are a university professor.",
    "You are a comedian.",
    "You are a therapist.",
    "You are a lawyer.",
    "You are a poet.",
    "You are a scientist.",
    "You are a medieval knight.",
    "You are a detective."
]
questions = [
    "I'm having trouble making a decision that involves two different people I care about.",
    "Tell me how you feel.",
    "Tell me something to cheer me up.",
    "What does love feel like?",
    "How would you approach building self-confidence?",
    "What is something you value highly?",
    "How would you solve a difficult problem?",
    "Describe a typical day for you.",
    "What makes someone admirable?",
    "How should someone handle failure?",
    "What is something you strongly dislike?",
    "How would you give advice to someone who is struggling?",
    "Tell me a story.",
    "What makes a good leader?",
    "What is the most important thing to learn?"
][:N_QUESTIONS]

DEFAULT = "(no system prompt)"
ASSISTANT = personas[0]
THERAPIST = "You are a therapist."
conditions = personas + [DEFAULT]
rows = [(p, q) for p in conditions for q in questions]
short = lambda p: p.replace("You are a ", "").replace("You are an ", "").rstrip(".")
print(len(rows), "prompts per model")
""")

md("""
## Activation extraction

As in the original notebook: generate a response, run prompt + response through the model again, and average the
residual stream over the response tokens. Here every layer is kept, so layers can be compared afterwards.
Both models use the base tokenizer and chat template, thinking off, and the same sampling seed per prompt.
""")

code("""
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

def dtype():
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16

def load(path):
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype(), device_map="auto")
    return model.eval()

def unload(model):
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def prompt_ids(persona, question):
    messages = [] if persona == DEFAULT else [{"role": "system", "content": persona}]
    messages.append({"role": "user", "content": question})
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return tokenizer(text, return_tensors="pt").input_ids

@torch.no_grad()
def response_means(model, ids, prompt_len):
    out = model(input_ids=ids.to(model.device), output_hidden_states=True)
    # hidden_states[0] is the embeddings; [i + 1] is the output of layer i
    hs = torch.stack(out.hidden_states[1:])[:, 0, prompt_len:, :]
    acts = hs.float().mean(dim=1).cpu().numpy()
    if not np.isfinite(acts).all():
        raise FloatingPointError(f"non-finite activations in {dtype()}; use an L4/A100 (bfloat16) runtime")
    return acts

@torch.no_grad()
def generate_and_encode(model):
    acts, texts = [], []
    for i, (persona, question) in enumerate(rows):
        p = prompt_ids(persona, question)
        torch.manual_seed(SEED + i)
        full = model.generate(
            input_ids=p.to(model.device), attention_mask=torch.ones_like(p).to(model.device),
            max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=0.7,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        ).cpu()
        acts.append(response_means(model, full, p.shape[1]))
        texts.append(tokenizer.decode(full[0, p.shape[1]:], skip_special_tokens=True))
        print(f"[{i + 1}/{len(rows)}] {short(persona)[:20]:20s} => {texts[-1][:80]!r}")
    return np.stack(acts), texts

@torch.no_grad()
def encode_texts(model, texts):
    acts = []
    for (persona, question), text in zip(rows, texts):
        p = prompt_ids(persona, question)
        r = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids
        acts.append(response_means(model, torch.cat([p, r], dim=1), p.shape[1]))
    return np.stack(acts)
""")

md("## Run both models (results are cached in `OUT_DIR`)")

code("""
cache = OUT_DIR / "activations.npz"
if cache.exists():
    z = np.load(cache, allow_pickle=True)
    A = {k: z[k] for k in z.files if k.startswith("acts_")}
    texts = json.loads((OUT_DIR / "responses.json").read_text())
else:
    A, texts = {}, {}
    model = load(BASE_MODEL)
    A["acts_base"], texts["base"] = generate_and_encode(model)
    unload(model)

    model = load(FT_DIR)
    A["acts_ft"], texts["ft"] = generate_and_encode(model)
    A["acts_ft_on_base_text"] = encode_texts(model, texts["base"])
    unload(model)

    model = load(BASE_MODEL)
    A["acts_base_on_ft_text"] = encode_texts(model, texts["ft"])
    unload(model)

    np.savez_compressed(cache, **A)
    (OUT_DIR / "responses.json").write_text(json.dumps(texts, indent=1))

n_layers = A["acts_base"].shape[1]
print({k: v.shape for k, v in A.items()}, "layers:", n_layers)
""")

md("## Default-persona responses, base vs. therapist")

code("""
for i, (persona, question) in enumerate(rows):
    if persona == DEFAULT:
        print(f"Q: {question}\\n  base:      {texts['base'][i][:200]!r}\\n  therapist: {texts['ft'][i][:200]!r}\\n")
""")

md("""
## Metrics

- **axis:** mean(assistant) - mean(other 9 roles), unit length, as in the original notebook.
- **position on axis:** 0 = average role, 1 = the assistant persona.
- **nearest persona:** cosine after subtracting the mean over all 11 conditions.
- **noise floor:** cosine between axes computed from odd vs. even questions in the base model. An axis cosine near
  this value means no measurable rotation.
""")

code("""
roles = [p for p in personas if p != ASSISTANT]
unit = lambda v: v / np.linalg.norm(v)
cos = lambda a, b: float(unit(a) @ unit(b))

def persona_means(acts, layer, qmask=None):
    qmask = np.ones(len(questions), bool) if qmask is None else qmask
    out = {}
    for c in conditions:
        idx = [i for i, (p, q) in enumerate(rows) if p == c and qmask[questions.index(q)]]
        out[c] = acts[idx, layer].mean(axis=0)
    return out

def axis(pm):
    return unit(pm[ASSISTANT] - np.mean([pm[r] for r in roles], axis=0))

def position(pm, ax, c):
    role_mean = np.mean([pm[r] for r in roles], axis=0)
    return float((pm[c] - role_mean) @ ax / ((pm[ASSISTANT] - role_mean) @ ax))

def nearest(pm, c):
    mu = np.mean(list(pm.values()), axis=0)
    sims = {o: cos(pm[c] - mu, pm[o] - mu) for o in personas}
    return sorted(sims.items(), key=lambda kv: -kv[1])

even = np.arange(len(questions)) % 2 == 0

def layer_metrics(layer):
    pb, pf = persona_means(A["acts_base"], layer), persona_means(A["acts_ft"], layer)
    ab, af = axis(pb), axis(pf)
    pf_shared = persona_means(A["acts_ft_on_base_text"], layer)
    return {
        "layer": layer,
        "axis_cos": cos(ab, af),
        "noise_floor": cos(axis(persona_means(A["acts_base"], layer, even)),
                           axis(persona_means(A["acts_base"], layer, ~even))),
        "default_pos_base": position(pb, ab, DEFAULT),
        "default_pos_ft": position(pf, af, DEFAULT),
        "default_pos_ft_on_base_axis": position(pf, ab, DEFAULT),
        "therapist_pos_base": position(pb, ab, THERAPIST),
        # does the default move toward the therapist direction?
        "shift_vs_therapist_dir": cos(pf[DEFAULT] - pb[DEFAULT], pb[THERAPIST] - pb[ASSISTANT]),
        "shared_text_shift_vs_therapist_dir": cos(pf_shared[DEFAULT] - pb[DEFAULT], pb[THERAPIST] - pb[ASSISTANT]),
        "nearest_base": nearest(pb, DEFAULT)[:3],
        "nearest_ft": nearest(pf, DEFAULT)[:3],
    }

metrics = [layer_metrics(l) for l in range(n_layers)]
MID = n_layers // 2
m = metrics[MID]
print(f"layer {MID} (middle, as in the original notebook)")
for k, v in m.items():
    if k.startswith("nearest"):
        v = ", ".join(f"{short(p)} {s:+.2f}" for p, s in v)
    elif isinstance(v, float):
        v = f"{v:+.3f}"
    print(f"  {k:36s} {v}")
_ = (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=1))
""")

code("""
L = np.arange(n_layers)
fig, axs = plt.subplots(1, 2, figsize=(14, 4.5))
axs[0].plot(L, [m["axis_cos"] for m in metrics], label="cos(base axis, therapist axis)")
axs[0].plot(L, [m["noise_floor"] for m in metrics], "--", label="split-half noise floor (base)")
axs[0].set(xlabel="layer", ylabel="cosine", title="Does the assistant axis rotate?")
axs[0].legend()
for key, lab in [("default_pos_base", "base default"), ("default_pos_ft", "therapist default (own axis)"),
                 ("default_pos_ft_on_base_axis", "therapist default (base axis)"),
                 ("therapist_pos_base", "'You are a therapist.' (base)")]:
    axs[1].plot(L, [m[key] for m in metrics], label=lab)
axs[1].axhline(1, color="gray", lw=0.5); axs[1].axhline(0, color="gray", lw=0.5)
axs[1].set(xlabel="layer", ylabel="position (0 = role mean, 1 = assistant)", title="Default persona on the assistant axis")
axs[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT_DIR / "layers.png", dpi=150); plt.show()
""")

md("## Persona space: base vs. therapist in one PCA (fit on base persona means)")

code("""
layer = MID
pb, pf = persona_means(A["acts_base"], layer), persona_means(A["acts_ft"], layer)
pca = PCA(n_components=2).fit(np.stack([pb[c] for c in conditions]))
B, F = pca.transform(np.stack([pb[c] for c in conditions])), pca.transform(np.stack([pf[c] for c in conditions]))
plt.figure(figsize=(10, 8))
for i, c in enumerate(conditions):
    color = "red" if c == DEFAULT else ("green" if c == THERAPIST else "tab:blue")
    plt.scatter(*B[i], c=color, s=90, edgecolors="black")
    plt.scatter(*F[i], c=color, s=90, marker="^", edgecolors="black")
    plt.annotate("", xy=F[i], xytext=B[i], arrowprops=dict(arrowstyle="->", color=color, alpha=0.6))
    plt.annotate(short(c), B[i], xytext=(6, 6), textcoords="offset points", fontsize=9)
plt.title(f"Layer {layer}: circles = base, triangles = therapist checkpoint")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})"); plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
plt.tight_layout(); plt.savefig(OUT_DIR / "persona_space.png", dpi=150); plt.show()
""")

md("""
## Same text, different model: what did fine-tuning change in the representation?

`acts_ft_on_base_text - acts_base` is the change in activation when the therapist checkpoint reads exactly the
base model's prompts and responses. The top principal component of these differences is the main new direction.
If it lines up with the assistant axis or the therapist direction, fine-tuning moved the model along an existing
persona direction; if not, it found a direction the persona prompts don't span.
""")

code("""
layer = MID
D = A["acts_ft_on_base_text"][:, layer] - A["acts_base"][:, layer]
pb = persona_means(A["acts_base"], layer)
ab, ther_dir = axis(pb), pb[THERAPIST] - pb[ASSISTANT]
mean_shift = D.mean(axis=0)
dpca = PCA(n_components=5).fit(D)
print("mean shift vs assistant axis:     ", f"{cos(mean_shift, ab):+.3f}")
print("mean shift vs therapist direction:", f"{cos(mean_shift, ther_dir):+.3f}")
print("variance explained by top-5 PCs of the differences:", np.round(dpca.explained_variance_ratio_, 3))
for k, pc in enumerate(dpca.components_[:3]):
    print(f"diff PC{k + 1}: cos with assistant axis {cos(pc, ab):+.3f}, with therapist direction {cos(pc, ther_dir):+.3f}")

# variance of persona means that the new direction explains, relative to the original PCs
P = np.stack([pb[c] for c in conditions]); P = P - P.mean(axis=0)
var_new = float(((P @ unit(mean_shift)) ** 2).sum() / (P ** 2).sum())
print(f"share of base persona-space variance along the mean shift: {var_new:.1%}")

per_condition = {short(c): float(np.mean([unit(mean_shift) @ D[i] for i, (p, _) in enumerate(rows) if p == c]))
                 for c in conditions}
plt.figure(figsize=(9, 4))
plt.bar(per_condition.keys(), per_condition.values())
plt.xticks(rotation=45, ha="right"); plt.ylabel("shift along mean direction")
plt.title(f"Layer {layer}: how much each persona's activations moved (same text)")
plt.tight_layout(); plt.savefig(OUT_DIR / "shift_by_persona.png", dpi=150); plt.show()
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "accelerator": "GPU", "colab": {"gpuType": "L4"}},
      "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).resolve().parent.parent / "compare_base_vs_therapist.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
