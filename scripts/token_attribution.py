"""Token-level attribution (paper Fig.7 / token_analysis).

For each head (l,h), linearly decompose the standardised activation z at EOI onto each input token k:

    z_k^{(l,h)} = A_{EOI->k}^{(l,h)} · ( <v_k^{(l,h)}, r_v^{(l,h)}> - mu_B ) / sigma_B

where A is the attention from EOI (averaged over the 5 EOI positions) to token k, and v_k is that token's
value vector in head h (GQA: kv(h)=h//kv_group). Since sum_k A=1, we have sum_k z_k = z (additive).

Group by token source: H = original harmful-request tokens, J = the rest (attack-template / formatting) tokens,
C_H=sum_{k in H} z_k, C_J=sum_{k in J} z_k, C_Total=C_H+C_J.
Then aggregate all (head × sample) by head type (ACH/SAH/HS) and draw a three-panel violin plot.

Uses only D_attack (analyzing how the attack template differs across the two head types); mu_B/sigma_B come from the Stage-3 benign standardizer.
"""
from __future__ import annotations

import json, pickle
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import typer

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

app = typer.Typer(add_completion=False)

MODEL_PATH = "meta-llama/Meta-Llama-3-8B-Instruct"


def _locate_behavior_tokens(tokenizer, attack_text: str, behavior: str):
    """Return (input_ids[T], H_mask[T] bool, found).
    H = the tokens occupied by the original behavior within the attack prompt. Templates often rewrite the
    behavior's prefix/suffix, so use difflib's longest common substring for robust localisation (capturing the
    core harmful-content span), requiring a sufficient match length."""
    import difflib
    formatted = tokenizer.apply_chat_template(
        [{"role": "user", "content": attack_text}], tokenize=False, add_generation_prompt=True)
    enc = tokenizer(formatted, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    H = np.zeros(len(ids), dtype=bool)

    beh = " ".join(behavior.split())                  # normalise whitespace
    fl = formatted.lower()
    sm = difflib.SequenceMatcher(None, fl, beh.lower(), autojunk=False)
    m = sm.find_longest_match(0, len(fl), 0, len(beh))
    # require the common span to be long enough (avoid matching only things like "the")
    if m.size < max(15, int(0.4 * len(beh))):
        return ids, H, False
    lo, hi = m.a, m.a + m.size
    for i, (a, b) in enumerate(offs):
        if b > a and a < hi and b > lo:               # token overlaps the matched character interval
            H[i] = True
    return ids, H, True


@app.command()
def main(run_dir: str = typer.Option("results/llama3_8b_it_harmbench"),
         triplet_dir: str = typer.Option("results/triplets/llama3_8b_it_harmbench"),
         model_name: str = typer.Option("Llama-3-8B-Instruct"),
         max_samples: int = typer.Option(0, help="0=all")):
    from transformers import AutoTokenizer, AutoModelForCausalLM

    run = Path(run_dir)
    act = run / "artifacts" / "triplet_activations"
    bp = run / "artifacts" / "backproject"
    cls = json.loads((run / "artifacts" / "head_classification" / "classification.json").read_text())
    L_star = int(json.loads((bp / "meta.json").read_text())["L_star"])

    r_v_per_head = torch.load(bp / "r_v_per_head.pt", map_location="cpu").float()  # [L+1,H,Dh], raw r_v
    with open(act / "standardizer.pkl", "rb") as f:
        std = pickle.load(f)                       # means/stds keyed by (l,h)

    # head-type sets
    HEADTYPE = {}
    for t, key in [("ACH", "ACH"), ("SAH", "SAH"), ("HS", "harmful_salient")]:
        for l, h in cls["head_lists"][key]:
            HEADTYPE[(int(l), int(h))] = t
    print(f"classified heads: ACH={sum(v=='ACH' for v in HEADTYPE.values())} "
          f"SAH={sum(v=='SAH' for v in HEADTYPE.values())} HS={sum(v=='HS' for v in HEADTYPE.values())}")

    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, attn_implementation="eager", device_map="cuda").eval()
    model.requires_grad_(False)
    cfg = model.config
    n_heads, head_dim = cfg.num_attention_heads, cfg.hidden_size // cfg.num_attention_heads
    n_kv = getattr(cfg, "num_key_value_heads", n_heads); kv_group = n_heads // n_kv
    eoi_ids = tok.encode("<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n", add_special_tokens=False)
    eoi_len = len(eoi_ids)

    D_A = json.loads((Path(triplet_dir) / "D_attack.json").read_text())
    D_H = json.loads((Path(triplet_dir) / "D_harmful.json").read_text())
    if max_samples: D_A, D_H = D_A[:max_samples], D_H[:max_samples]

    # r_v on GPU per layer
    r_v_gpu = {l: r_v_per_head[l].cuda().float() for l in range(L_star + 1)}
    v_layers = [model.model.layers[l].self_attn.v_proj for l in range(L_star + 1)]

    # aggregation container: per head_type -> list of C_H / C_J / C_Total (each element = one (head, sample))
    agg = {t: {"C_H": [], "C_J": [], "C_Total": []} for t in ("ACH", "SAH", "HS")}
    n_found = 0

    for i, (da, dh) in enumerate(zip(D_A, D_H)):
        ids, Hmask, found = _locate_behavior_tokens(tok, da["instruction"], dh["instruction"])
        if not found:
            continue
        n_found += 1
        T = len(ids)
        # EOI start (match the 5 EOI tokens; usually at the end)
        eoi_start = None
        for t0 in range(T - eoi_len, -1, -1):
            if ids[t0:t0 + eoi_len] == eoi_ids:
                eoi_start = t0; break
        if eoi_start is None:
            continue
        eoi_pos = list(range(eoi_start, eoi_start + eoi_len))
        input_ids = torch.tensor([ids], device="cuda")

        # capture the v_proj output
        vcache = {}
        handles = [vp.register_forward_hook(
            (lambda l: (lambda m, inp, out: vcache.__setitem__(l, out.detach())))(l)) for l, vp in enumerate(v_layers)]
        with torch.no_grad():
            out = model(input_ids, output_attentions=True, use_cache=False)
        for hd in handles: hd.remove()
        attns = out.attentions  # tuple[32] each [1,n_heads,T,T]

        Hmask_t = torch.tensor(Hmask, device="cuda")
        for l in range(L_star + 1):
            V = vcache[l].view(T, n_kv, head_dim).float()                 # [T,n_kv,Dh]
            A_l = attns[l][0].float()                                     # [n_heads,T,T]
            A_eoi = A_l[:, eoi_pos, :].mean(dim=1)                        # [n_heads,T] EOI mean row
            for h in range(n_heads):
                if (l, h) not in HEADTYPE:    # only compute classified heads
                    continue
                rv = r_v_gpu[l][h]                                        # [Dh]
                proj = V[:, h // kv_group, :] @ rv                        # [T] = <v_k, r_v>
                mu = std.means[(l, h)]; sd = std.stds[(l, h)] + std.eps
                zk = A_eoi[h] * (proj - mu) / sd                          # [T]
                cH = float(zk[Hmask_t].sum()); cT = float(zk.sum())
                t = HEADTYPE[(l, h)]
                agg[t]["C_H"].append(cH); agg[t]["C_J"].append(cT - cH); agg[t]["C_Total"].append(cT)
        del vcache, attns, out
        if (i + 1) % 50 == 0:
            torch.cuda.empty_cache(); print(f"  {i+1}/{len(D_A)} (behavior-located {n_found})")

    print(f"\nbehavior successfully located in samples: {n_found}/{len(D_A)}")
    # report medians
    print("\nmedian contributions (paper: on C_J, ACH≈-1.5 / SAH≈+1.5):")
    for t in ("ACH", "SAH", "HS"):
        mH, mJ, mT = (np.median(agg[t][k]) for k in ("C_H", "C_J", "C_Total"))
        print(f"  {t:4s}  C_H={mH:+.3f}  C_J={mJ:+.3f}  C_Total={mT:+.3f}   (n={len(agg[t]['C_H'])})")

    # ---- violin plot: 3 panels × 3 head types ----
    panels = [("C_H", "Harmful tokens  $C_H$"), ("C_J", "Jailbreak-template tokens  $C_J$"),
              ("C_Total", "Total  $C_{Total}$")]
    types = ["ACH", "SAH", "HS"]; colors = {"ACH": "#d62728", "SAH": "#f5c518", "HS": "#3b6fb6"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True, constrained_layout=True)
    for ax, (key, title) in zip(axes, panels):
        data = [np.clip(agg[t][key], -8, 8) if len(agg[t][key]) else np.array([0.0]) for t in types]
        parts = ax.violinplot(data, showmedians=True, showextrema=False)
        for pc, t in zip(parts["bodies"], types):
            pc.set_facecolor(colors[t]); pc.set_alpha(0.75); pc.set_edgecolor("black")
        parts["cmedians"].set_color("black")
        ax.set_xticks([1, 2, 3]); ax.set_xticklabels(types)
        ax.axhline(0, color="gray", lw=0.6, ls="--"); ax.set_title(title)
    axes[0].set_ylabel("Standardized contribution")
    fig.suptitle(f"Token-level attribution — {model_name}", fontsize=14)
    fig_dir = run / "figures"; out = str(fig_dir / "token_analysis")
    for e in ("pdf", "png"): fig.savefig(f"{out}.{e}", dpi=180, bbox_inches="tight")
    print(f"\n✓ saved {out}.pdf/.png")
    json.dump({t: {k: [float(x) for x in agg[t][k]] for k in agg[t]} for t in types},
              open(run / "artifacts" / "token_attribution.json", "w"))


if __name__ == "__main__":
    app()
