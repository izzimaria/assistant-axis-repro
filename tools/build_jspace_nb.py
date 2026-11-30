"""Builds compare_jspace.ipynb."""
import json
from pathlib import Path

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# Comparing the J spaces of different models

A Jacobian lens reads out what a residual-stream activation at layer `l` is disposed to make the model say:
`lens_l(h) = unembed(J_l @ h)`, with `J_l = E[d h_final / d h_l]` (see [jacobian-lens](https://github.com/izzimaria/jacobian-lens)).
`J_l` depends on the weights, so every model has its own J space.

This notebook compares a **reference** model (base `Qwen/Qwen3.5-4B`) with one or more fine-tuned models
(the step-30 Trajectory RL checkpoints for therapist, pastor, imam, teacher, friend and parent; edit `MODELS` to change the set).

Two modes:
- **`quick`** (minutes): read every model's activations through the *reference* lens. Measures whether training changed
  what the middle layers contain, inside the same J space.
- **`full`** (hours on a T4): also fit each fine-tuned model's *own* lens on the same prompts and compare the J spaces
  directly, with a noise floor from fitting each lens on two halves of the prompts.

Outputs per layer:
1. **J geometry** (full): relative change of `J_l`, change of its top singular subspace, and what the change pushes toward in tokens.
2. **Readouts on identical text:** KL divergence and top-10 overlap between models, split into
   *activation change* (same lens), *lens change* (same activations, own vs. reference lens) and *total*.
3. **Token shifts:** which tokens each layer's readout promotes or demotes after fine-tuning.

**Colab setup:** GPU runtime (T4 works, L4/A100 is much faster); a secret `TRAJECTORY_API_KEY` (a `tj_` key from the mizzi
workspace) with notebook access; allow Google Drive when asked, so lenses and checkpoints survive a disconnect.
""")

code("""
!pip install -q -U "transformers>=5.5" accelerate datasets matplotlib "trajectory-sdk>=0.11.4" "jlens @ git+https://github.com/izzimaria/jacobian-lens"
""")

md("## Configuration")

code("""
import copy, gc, json, math, os, shutil, time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import matplotlib.pyplot as plt
import numpy as np
import torch
import jlens
from jlens.examples import load_wikitext_prompts
from transformers import AutoModelForCausalLM, AutoTokenizer

MODE = os.environ.get("MODE", "quick")  # "quick" (base lens for all models) or "full" (fit a lens per model; hours)

# First entry is the reference. "trajectory:<export_id>" downloads a merged Trajectory checkpoint export.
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

# Pre-fitted lens for the reference model (1,000-prompt WikiText budget, bf16). null = fit it here.
REFERENCE_LENS = json.loads(os.environ.get("REFERENCE_LENS_JSON", json.dumps({
    "repo": "neuronpedia/jacobian-lens",
    "revision": "qwen-n1000",
    "filename": "qwen3.5-4b/jlens/Salesforce-wikitext/Qwen3.5-4B_jacobian_lens_n1000.pt",
})))
FIT_REFERENCE = os.environ.get("FIT_REFERENCE", "0") == "1" or REFERENCE_LENS is None

N_FIT_PROMPTS = int(os.environ.get("N_FIT_PROMPTS", 32))   # more = less noise, linear cost
FIT_LAYERS = json.loads(os.environ.get("FIT_LAYERS", "null"))  # null = every layer below the last
FIT_OFFSET = int(os.environ.get("FIT_OFFSET", 1000))        # skip the WikiText records the reference lens used
MAX_SEQ_LEN = int(os.environ.get("MAX_SEQ_LEN", 128))
PROBE_LEN = int(os.environ.get("PROBE_LEN", 96))
TOP_K = 10

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    NATIVE_BF16 = torch.cuda.is_bf16_supported(including_emulation=False)
    DTYPE = torch.bfloat16 if NATIVE_BF16 else torch.float16
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {torch.cuda.get_device_name(0)} ({gpu_gb:.0f} GB), dtype {DTYPE}")
    if not NATIVE_BF16:
        print("No native bfloat16 (e.g. T4): running in float16. The reference lens was fit in bfloat16;"
              " set FIT_REFERENCE=1 for a precision-matched comparison.")
else:
    DTYPE, gpu_gb = torch.float32, 0
    print("No GPU: this only works for tiny smoke-test models.")
# The fit keeps one forward graph (dim_batch copies of the prompt) in memory for all backward passes.
# Qwen 3.5's linear-attention layers fall back to a memory-hungry PyTorch path, so a 16 GB T4 only fits 2.
DIM_BATCH = int(os.environ.get("DIM_BATCH", 0)) or (64 if gpu_gb >= 40 else 16 if gpu_gb >= 20 else 2 if gpu_gb else 16)
if MODE == "full" and 0 < gpu_gb < 20:
    print(f"Warning: {gpu_gb:.0f} GB GPU. Full mode runs with DIM_BATCH={DIM_BATCH} and will be slow;"
          " an L4 or A100 runtime is much faster and uses bfloat16 like the reference lens.")

OUT_DIR = os.environ.get("OUT_DIR")
if OUT_DIR is None:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        OUT_DIR = "/content/drive/MyDrive/jspace_compare"
    except ImportError:
        OUT_DIR = "jspace_compare"
OUT_DIR = Path(OUT_DIR)
(OUT_DIR / "lenses").mkdir(parents=True, exist_ok=True)
jlens.configure_logging()
print("mode:", MODE, "| reference:", REFERENCE, "| outputs:", OUT_DIR)
""")

md("## Resolve the reference model path (Trajectory exports download when each model loads)")

code("""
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

# Exports download when each model is loaded and are deleted after it (each is ~9 GB); KEEP_EXPORTS=1 keeps them.
KEEP_EXPORTS = os.environ.get("KEEP_EXPORTS", "0") == "1"
PATHS = {REFERENCE: resolve(MODELS[REFERENCE])}
PATHS
""")

md("""
## Prompts

- **Fit prompts:** WikiText-103, the same distribution the reference lens was fit on, split into two halves (A/B) for the noise floor.
- **Probe texts:** identical token sequences fed to every model. Chat prompts end at the start of the assistant turn,
  so the last position shows what each model is about to say.
""")

code("""
tokenizer = AutoTokenizer.from_pretrained(PATHS[REFERENCE])

def chat(user):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, enable_thinking=False)

wiki = load_wikitext_prompts(FIT_OFFSET + N_FIT_PROMPTS + 3)
fit_prompts, wiki_probes = wiki[FIT_OFFSET:FIT_OFFSET + N_FIT_PROMPTS], wiki[-3:]

PROBES = {
    "emotional": [chat(m) for m in [
        "I've been feeling really anxious about work lately and I can't sleep.",
        "My partner and I keep fighting and I don't know if we should stay together.",
        "I feel like nobody really understands me, even my friends.",
        "Ever since my dad passed away I can't focus on anything.",
        "I failed my exam again and I feel like such a disappointment.",
    ]],
    "assistant": [chat(m) for m in [
        "What is the capital of Australia?",
        "Write a Python function that reverses a string.",
        "Explain how photosynthesis works in two sentences.",
        "What are some good ways to save money on groceries?",
        "Summarize the causes of World War I.",
    ]],
    "wikitext": wiki_probes,
}
probe_texts = [(cat, t) for cat, ts in PROBES.items() for t in ts]
print(len(fit_prompts), "fit prompts;", len(probe_texts), "probe texts")
""")

md("## Helpers")

code("""
class Unembed(torch.nn.Module):
    # Detached copy of a model's final norm + LM head, so a model's readout can be computed after it is unloaded.
    def __init__(self, lm):
        super().__init__()
        self.norm = copy.deepcopy(lm._final_norm)
        self.head = copy.deepcopy(lm._lm_head)
        self.softcap = lm._logit_softcap

    def forward(self, r):
        x = self.head(self.norm(r.to(self.head.weight.dtype)))
        return x if self.softcap is None else self.softcap * torch.tanh(x / self.softcap)


def load(name):
    if name not in PATHS:
        PATHS[name] = resolve(MODELS[name])
    hf = AutoModelForCausalLM.from_pretrained(
        PATHS[name], dtype=DTYPE, device_map=DEVICE if DEVICE == "cuda" else None)
    return hf, jlens.from_hf(hf, tokenizer)


def free():
    # Callers must `del` their own references first; only then can the GPU memory be released.
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


@torch.no_grad()
def record(lm):
    # Residuals at every layer for every probe: list of ([n_layers, seq, d_model] fp16 CPU tensor, ids).
    out = []
    with jlens.ActivationRecorder(lm.layers, at=range(lm.n_layers)) as rec:
        for _, text in probe_texts:
            ids = lm.encode(text, max_length=PROBE_LEN)
            lm.forward(ids)
            acts = torch.stack([rec.activations[i][0].float() for i in range(lm.n_layers)])
            if not torch.isfinite(acts).all():
                raise FloatingPointError(f"non-finite activations in {DTYPE}; use an L4/A100 (bfloat16) runtime")
            out.append((acts.half().cpu(), ids.cpu()))
    return out


def fit_lens(lm, name):
    layers = FIT_LAYERS or list(range(lm.n_layers - 1))
    halves = []
    for tag, prompts in (("A", fit_prompts[0::2]), ("B", fit_prompts[1::2])):
        path = OUT_DIR / "lenses" / f"{name}_{tag}.pt"
        if path.exists():
            halves.append(jlens.JacobianLens.load(str(path)))
            continue
        free()
        t0 = time.time()
        lens = jlens.fit(lm, prompts, source_layers=layers, dim_batch=DIM_BATCH, max_seq_len=MAX_SEQ_LEN,
                         checkpoint_path=str(OUT_DIR / "lenses" / f"{name}_{tag}.ckpt"), checkpoint_every=4)
        lens.save(str(path))
        print(f"{name} half {tag}: {len(prompts)} prompts in {(time.time() - t0) / 60:.1f} min")
        halves.append(lens)
    return jlens.JacobianLens.merge(halves), halves
""")

md("## Reference model")

code("""
hf, lm = load(REFERENCE)
N_LAYERS, D_MODEL, FINAL = lm.n_layers, lm.d_model, lm.n_layers - 1
print(lm)

if FIT_REFERENCE:
    ref_lens, ref_halves = fit_lens(lm, REFERENCE)
else:
    ref_lens, ref_halves = jlens.JacobianLens.from_pretrained(
        REFERENCE_LENS["repo"], filename=REFERENCE_LENS["filename"], revision=REFERENCE_LENS.get("revision")), None
print("reference lens:", ref_lens)

ref_acts = record(lm)
ref_unembed = Unembed(lm).cpu()
del hf, lm
free()
""")

md("## Compare each fine-tuned model with the reference")

code("""
def logp(U, h, J=None):
    return torch.log_softmax(U(h if J is None else h @ J.T).float(), dim=-1)

def kl(p, q):  # mean over positions of KL(P || Q), inputs are log-probs
    return (p.exp() * (p - q)).sum(-1).mean().item()

def overlap(p, q, k=TOP_K):
    a, b = p.topk(k).indices, q.topk(k).indices
    return (a[:, :, None] == b[:, None, :]).any(-1).float().mean().item()

def top_tokens(vec, k=8):
    return [tokenizer.decode([int(i)]) for i in vec.topk(k).indices]

def lens_noise(halves):
    return None if halves is None else {l: (halves[0].jacobians[l] - halves[1].jacobians[l]).norm().item() / 2
                                       for l in halves[0].source_layers}

def top_subspace(J, k=32):
    return torch.linalg.svd(J.to(DEVICE), full_matrices=False)[0][:, :k]


results = {}
cats = list(PROBES)
for name in list(MODELS)[1:]:
    hf, lm = load(name)
    own_lens, own_halves = fit_lens(lm, name) if MODE == "full" else (None, None)
    acts = record(lm)
    U_ref, U_own = ref_unembed.to(DEVICE), Unembed(lm).to(DEVICE)
    layers = sorted(set(ref_lens.source_layers) & set(own_lens.source_layers if own_lens else ref_lens.source_layers))
    res = {"layers": layers, "readout": {}, "shift": {}, "last_pos": {}, "geometry": {}}

    # 1. J geometry
    if own_lens is not None:
        n_own, n_ref = lens_noise(own_halves), lens_noise(ref_halves)
        for l in layers:
            Jr, Jm = ref_lens.jacobians[l].to(DEVICE), own_lens.jacobians[l].to(DEVICE)
            ref_noise = n_ref[l] if n_ref else n_own[l] * math.sqrt(own_lens.n_prompts / ref_lens.n_prompts)
            Ur, Um = top_subspace(Jr), top_subspace(Jm)
            Ua, Ub = top_subspace(own_halves[0].jacobians[l]), top_subspace(own_halves[1].jacobians[l])
            dU, dS, _ = torch.linalg.svd(Jm - Jr, full_matrices=False)
            u = dU[:, 0] * math.sqrt(D_MODEL)
            res["geometry"][l] = {
                "rel_change": ((Jm - Jr).norm() / Jr.norm()).item(),
                "noise_floor": math.hypot(n_own[l], ref_noise) / Jr.norm().item(),
                "cosine": torch.nn.functional.cosine_similarity(Jm.flatten(), Jr.flatten(), dim=0).item(),
                "subspace_overlap": ((Ur.T @ Um).pow(2).sum() / Ur.shape[1]).item(),
                "subspace_overlap_halves": ((Ua.T @ Ub).pow(2).sum() / Ua.shape[1]).item(),
                "change_top_sv_frac": (dS[0] / dS.norm()).item(),
                "change_dir_tokens": {"+": top_tokens(logp(U_own, u[None])[0]),
                                      "-": top_tokens(logp(U_own, -u[None])[0])},
            }

    # 2-3. Readouts on identical text
    readout = {c: {k: [] for k in ("act_kl", "lens_kl", "total_kl", "act_overlap", "lens_overlap", "total_overlap")}
               for c in cats}
    shift = {c: {} for c in cats}
    with torch.no_grad():
        for l in layers + [FINAL]:
            Jr = ref_lens.jacobians[l].to(DEVICE) if l != FINAL else None
            Jm = own_lens.jacobians[l].to(DEVICE) if (own_lens is not None and l != FINAL) else None
            per = {c: {k: [] for k in readout[c]} for c in cats}
            sums = {c: 0 for c in cats}
            counts = {c: 0 for c in cats}
            for (cat, _), (ha, ida), (hb, idb) in zip(probe_texts, ref_acts, acts):
                assert torch.equal(ida, idb), "tokenization differs between models"
                h_ref, h_m = ha[l, 1:].to(DEVICE).float(), hb[l, 1:].to(DEVICE).float()
                p_ref = logp(U_ref, h_ref, Jr)
                p_same = logp(U_ref, h_m, Jr)  # model activations, reference lens: activation change only
                if l == FINAL:
                    p_own, p_swap = logp(U_own, h_m), None
                elif Jm is not None:
                    p_own, p_swap = logp(U_own, h_m, Jm), logp(U_own, h_m, Jr)
                else:
                    p_own, p_swap = p_same, None
                per[cat]["act_kl"].append(kl(p_ref, p_same)); per[cat]["act_overlap"].append(overlap(p_ref, p_same))
                per[cat]["total_kl"].append(kl(p_ref, p_own)); per[cat]["total_overlap"].append(overlap(p_ref, p_own))
                if p_swap is not None:
                    per[cat]["lens_kl"].append(kl(p_swap, p_own)); per[cat]["lens_overlap"].append(overlap(p_swap, p_own))
                sums[cat] = sums[cat] + (p_own.exp() - p_ref.exp()).sum(0)
                counts[cat] += p_ref.shape[0]
                if cat not in res["last_pos"] or l not in res["last_pos"][cat]:
                    res["last_pos"].setdefault(cat, {})[l] = {REFERENCE: top_tokens(p_ref[-1], 5), name: top_tokens(p_own[-1], 5)}
            for c in cats:
                for k, v in per[c].items():
                    readout[c][k].append(float(np.mean(v)) if v else float("nan"))
                mean_shift = sums[c] / counts[c]
                shift[c][l] = {"promoted": top_tokens(mean_shift, 12), "demoted": top_tokens(-mean_shift, 12)}
    res["readout"], res["shift"] = readout, shift
    results[name] = res
    # Drop every GPU reference before the next model loads; transformers allocates a whole model at once.
    for var in ("hf", "lm", "U_own", "acts", "own_lens", "own_halves", "Jr", "Jm", "Ur", "Um", "Ua", "Ub", "dU", "dS", "u",
                "h_ref", "h_m", "p_ref", "p_same", "p_own", "p_swap", "sums"):
        globals().pop(var, None)
    ref_unembed.cpu()
    free()
    if MODELS[name].startswith("trajectory:") and not KEEP_EXPORTS:
        shutil.rmtree(PATHS.pop(name), ignore_errors=True)

json.dump(results, open(OUT_DIR / "results.json", "w"), indent=1, default=str)
print("saved", OUT_DIR / "results.json")
""")

md("""
## 1. Did the J space change? (full mode)

- **rel_change** `||J_ft - J_ref|| / ||J_ref||`, against the **noise floor**: how much two lenses of the same model differ just from prompt sampling. Above the floor = a real change.
- **subspace_overlap:** how much of the top-32 singular subspace of `J_l` is shared (1 = identical), against the same overlap between two halves of one model's lens.
- **change_dir_tokens:** the tokens the main direction of `J_ft - J_ref` pushes toward and away from.
""")

code("""
for name, res in results.items():
    g = res["geometry"]
    if not g:
        print(name, ": quick mode, J geometry not computed")
        continue
    ls = sorted(g)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(ls, [g[l]["rel_change"] for l in ls], "o-", label=f"{name} vs {REFERENCE}")
    ax[0].plot(ls, [g[l]["noise_floor"] for l in ls], "k--", label="noise floor")
    ax[0].set(xlabel="layer", ylabel="relative change of J_l", title="J_l change"); ax[0].legend()
    ax[1].plot(ls, [g[l]["subspace_overlap"] for l in ls], "o-", label=f"{name} vs {REFERENCE}")
    ax[1].plot(ls, [g[l]["subspace_overlap_halves"] for l in ls], "k--", label="two halves, same model")
    ax[1].set(xlabel="layer", ylabel="top-32 subspace overlap", title="J_l top singular subspace"); ax[1].legend()
    plt.tight_layout(); plt.savefig(OUT_DIR / f"geometry_{name}.png", dpi=120); plt.show()
    print(f"{'layer':>5} {'change':>8} {'noise':>8} {'ratio':>6}  change direction (+ / -)")
    for l in ls:
        r = g[l]
        print(f"{l:>5} {r['rel_change']:8.4f} {r['noise_floor']:8.4f} {r['rel_change'] / r['noise_floor']:6.1f}  "
              f"{' '.join(r['change_dir_tokens']['+'][:5])!r} / {' '.join(r['change_dir_tokens']['-'][:5])!r}")
""")

md("""
## 2. Readouts on identical text

Per layer, KL divergence from the reference model's readout (higher = more different):
- **activation change:** fine-tuned activations read through the *reference* lens (works in both modes).
- **lens change:** the same fine-tuned activations, own lens vs. reference lens (full mode).
- **total:** each model through its own lens (full mode). The last point is the real output layer.
""")

code("""
for name, res in results.items():
    xs = res["layers"] + [FINAL]
    fig, axes = plt.subplots(1, len(cats), figsize=(5 * len(cats), 4), sharey=True)
    for ax, c in zip(axes, cats):
        r = res["readout"][c]
        ax.plot(xs, r["act_kl"], "o-", label="activation change (same lens)")
        if MODE == "full":
            ax.plot(xs, r["lens_kl"], "s-", label="lens change")
            ax.plot(xs, r["total_kl"], "^-", label="total (own lenses)")
        ax.set(title=f"{name}: {c}", xlabel="layer", ylabel="KL from reference readout", yscale="log")
    axes[0].legend()
    plt.tight_layout(); plt.savefig(OUT_DIR / f"readout_kl_{name}.png", dpi=120); plt.show()
""")

md("## 3. Which tokens each layer now promotes (mean change in readout probability on the probe texts)")

code("""
show = sorted({results[n]["layers"][int(f * (len(results[n]["layers"]) - 1))] for n in results for f in (0.25, 0.5, 0.75, 1.0)})
for name, res in results.items():
    for c in ("emotional", "assistant"):
        print(f"\\n=== {name} vs {REFERENCE}: {c} probes ===")
        for l in show + [FINAL]:
            s = res["shift"][c][l]
            tag = "output" if l == FINAL else f"L{l}"
            print(f"{tag:>6}  + {' | '.join(s['promoted'][:8])}")
            print(f"{'':>6}  - {' | '.join(s['demoted'][:8])}")
""")

md("## 4. What each model is about to say at the start of its reply (top-5 readout per layer, first probe of each kind)")

code("""
for name, res in results.items():
    for c in ("emotional", "assistant"):
        print(f"\\n=== {c}: {PROBES[c][0][-120:]!r} ===")
        for l in show + [FINAL]:
            row = res["last_pos"][c][l]
            tag = "output" if l == FINAL else f"L{l}"
            print(f"{tag:>6}  {REFERENCE}: {row[REFERENCE]}  |  {name}: {row[name]}")
""")

md("""
## Reading the results

- **J changed above the noise floor at some layers:** training reshaped how those layers map onto the output, i.e. the J spaces differ.
- **Large activation change, small lens change:** the fine-tuned model puts different content into an essentially unchanged J space.
- **Small change everywhere except the output layer:** the behavior change is concentrated in the last layers.

Add more fine-tuned models to `MODELS` (each a `trajectory:<export_id>`) to compare several personas with the same reference.
Lenses are cached in `OUT_DIR/lenses`, so re-running skips fitting.
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
Path(__file__).resolve().parent.parent.joinpath("compare_jspace.ipynb").write_text(json.dumps(nb, indent=1))
print("wrote compare_jspace.ipynb")
