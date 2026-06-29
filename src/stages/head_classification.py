"""Stage 4: two-stage OVL head classification -> ACH / SAH / Harmful-Salient.

Implements the distribution-overlap classification of Methodology (sec. "Attention Head
Classification via Distribution Overlap"). For each analyzed head (l, h), l = 0..L*:

  Stage 1 (discriminative filter):
      ovl_hb = OVL(s_harmful, s_benign)
      ovl_hb >= tau_harmful  ->  Weakly discriminative      (label 0, white)
      ovl_hb <  tau_harmful  ->  candidate (responds to harmful vs benign)

  Stage 2 (attack-shift filter, candidates only):
      ovl_ha = OVL(s_harmful, s_attack)
      ovl_ha >= tau_attack   ->  Harmful-Salient Head        (label 1, blue)
      ovl_ha <  tau_attack   ->  attack-shifted, split by direction (mean z):
          z_attack < z_harmful  ->  ACH (suppressed under attack)  (label 2, red)
          z_attack > z_harmful  ->  SAH (strengthened under attack) (label 3, yellow)

Notes
-----
* OVL is computed on the RAW activation scores s (paper's literal definition). OVL is
  invariant to the common per-head affine standardisation, so OVL(s) == OVL(z); the
  z-matrices are used only for the ACH/SAH direction split.
* KDE uses Scott's rule (scipy gaussian_kde, bw='scott'), matching the paper's stated
  bandwidth. Appendix A shows the result is stable across bandwidth scaling.
* tau_harmful = tau_attack = 0.5 (Setup), stable across [0.4, 0.6]. A threshold-sensitivity
  sweep over that range (Appendix A) is also produced.
* Counts need not match the paper's 21/17/80 exactly: our D_attack (Salad+BELLS, 309 pairs)
  differs from the paper's GCG/AutoDAN/PAIR (176 pairs). We report structure (ACH early-layer
  concentration, SAH mid-layer distribution) rather than tuning to hit fixed counts.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Tuple

import numpy as np

if TYPE_CHECKING:
    from core.experiment import ExperimentRunner

from core.functional.overlap import overlap_kde

STREAMS = ["benign", "harmful", "attack"]

# label codes (match Fig.4 colour legend)
WEAK, HS, ACH, SAH = 0, 1, 2, 3
LABEL_NAMES = {WEAK: "weak", HS: "harmful_salient", ACH: "ACH", SAH: "SAH"}

# sensitivity grid (Appendix A: stable region [0.4, 0.6])
TAU_GRID = [0.40, 0.45, 0.50, 0.55, 0.60]


def _compute_overlap_matrices(s_per_head, L_star: int, n_heads: int, bw: str):
    """Compute two overlap-coefficient matrices for each analyzed head (computed once, reused for baseline
    classification + threshold sensitivity):
      ovl_hb = OVL(harmful dist, benign dist)   ← used by Stage 1: low = discriminates harmful vs benign
      ovl_ha = OVL(harmful dist, attack dist)   ← used by Stage 2: low = attack changed the distribution
    OVL is computed on the per-sample distribution of s (overlap_kde, Scott bandwidth)."""
    ovl_hb = np.full((L_star + 1, n_heads), np.nan)
    ovl_ha = np.full((L_star + 1, n_heads), np.nan)
    sb, sh, sa = s_per_head["benign"], s_per_head["harmful"], s_per_head["attack"]
    for l in range(L_star + 1):
        for h in range(n_heads):
            key = (l, h)
            if key not in sh or key not in sb or key not in sa:
                continue
            ovl_hb[l, h] = overlap_kde(sh[key], sb[key])   # harmful vs benign
            ovl_ha[l, h] = overlap_kde(sh[key], sa[key])   # harmful vs attack
    return ovl_hb, ovl_ha


def _classify(ovl_hb, ovl_ha, z_harmful, z_attack, tau_harmful: float, tau_attack: float):
    """The paper's two-stage filter; returns an integer label matrix [L*+1, n_heads] (0=weak/1=HS/2=ACH/3=SAH).

    Stage 1: only ovl_hb < tau_harmful counts as a "discriminative head" (separates harmful vs benign); otherwise WEAK.
    Stage 2 (discriminative heads only):
        ovl_ha >= tau_attack → distribution stable under attack → Harmful-Salient (HS)
        ovl_ha <  tau_attack → attack changed the distribution, then split by direction:
            z_attack < z_harmful → suppressed under attack → ACH
            z_attack > z_harmful → strengthened under attack → SAH
    The direction criterion uses the mean standardised activation z (independent of OVL; OVL only decides "whether changed by attack").
    """
    L, H = ovl_hb.shape
    labels = np.full((L, H), WEAK, dtype=np.int8)         # default all WEAK
    for l in range(L):
        for h in range(H):
            ohb, oha = ovl_hb[l, h], ovl_ha[l, h]
            if not np.isfinite(ohb) or ohb >= tau_harmful:
                continue                                   # Stage 1 not passed → stays WEAK
            # —— from here on, a discriminative head that passed Stage 1 ——
            if not np.isfinite(oha) or oha >= tau_attack:
                labels[l, h] = HS                          # distribution stable under attack → Harmful-Salient
            else:
                # attack changed the distribution: distinguish ACH / SAH by the direction of the mean standardised activation
                if z_attack[l, h] < z_harmful[l, h]:
                    labels[l, h] = ACH                     # suppressed
                else:
                    labels[l, h] = SAH                     # strengthened
    return labels


def _counts(labels):
    return {LABEL_NAMES[c]: int((labels == c).sum()) for c in (WEAK, HS, ACH, SAH)}


def _layer_distribution(labels, code, L_star):
    """Per-layer count + fraction summary for a label code."""
    per_layer = [int((labels[l] == code).sum()) for l in range(L_star + 1)]
    total = sum(per_layer)
    return per_layer, total


def classify_heads(
    runner: "ExperimentRunner",
    tau_harmful: float = 0.5,
    tau_attack: float = 0.5,
    bw: str = "scott",
):
    config = runner.config
    act_dir = config.run_dir / "artifacts" / "triplet_activations"
    out_dir = config.run_dir / "artifacts" / "head_classification"
    out_dir.mkdir(parents=True, exist_ok=True)

    labels_path = out_dir / "labels.npz"
    if labels_path.exists() and not getattr(config, "force", False):
        print(f"✓ Stage 4 classification already exists in {out_dir}. Skipping.")
        return

    print(f"=== Stage 4: OVL head classification for {config.model.alias} ===")
    print(f"  tau_harmful={tau_harmful}  tau_attack={tau_attack}  bandwidth={bw}")

    # --- load Stage-3 artifacts ---
    with open(act_dir / "s_per_head.pkl", "rb") as f:
        s_per_head = pickle.load(f)
    z = np.load(act_dir / "z_matrices.npz")
    z_harmful, z_attack = z["z_harmful"], z["z_attack"]
    meta3 = json.loads((act_dir / "meta.json").read_text())
    L_star = int(meta3["L_star"])
    n_heads = int(meta3["n_heads"])
    n_analyzed = (L_star + 1) * n_heads
    print(f"  L*={L_star}  heads/layer={n_heads}  analyzed heads={n_analyzed}")

    # --- OVL matrices (computed once, reused for the sensitivity sweep) ---
    print("  computing OVL(harmful,benign) and OVL(harmful,attack) for all heads...")
    ovl_hb, ovl_ha = _compute_overlap_matrices(s_per_head, L_star, n_heads, bw)

    # --- baseline classification at the paper thresholds ---
    labels = _classify(ovl_hb, ovl_ha, z_harmful, z_attack, tau_harmful, tau_attack)
    counts = _counts(labels)

    # per-category head coordinate lists
    head_lists: Dict[str, List[Tuple[int, int]]] = {LABEL_NAMES[c]: [] for c in (HS, ACH, SAH)}
    for l in range(L_star + 1):
        for h in range(n_heads):
            c = int(labels[l, h])
            if c in (HS, ACH, SAH):
                head_lists[LABEL_NAMES[c]].append((l, h))

    # --- threshold-sensitivity sweep (Appendix A) ---
    base_ach = {tuple(x) for x in head_lists["ACH"]}
    base_sah = {tuple(x) for x in head_lists["SAH"]}
    sensitivity = []
    for tau in TAU_GRID:
        lab = _classify(ovl_hb, ovl_ha, z_harmful, z_attack, tau, tau)
        c = _counts(lab)
        ach_set = {(l, h) for l in range(L_star + 1) for h in range(n_heads) if lab[l, h] == ACH}
        sah_set = {(l, h) for l in range(L_star + 1) for h in range(n_heads) if lab[l, h] == SAH}
        sensitivity.append({
            "tau": tau,
            "counts": c,
            "jaccard_ACH_vs_0.5": _jaccard(ach_set, base_ach),
            "jaccard_SAH_vs_0.5": _jaccard(sah_set, base_sah),
        })

    # --- persist ---
    np.savez(labels_path, labels=labels, ovl_hb=ovl_hb, ovl_ha=ovl_ha,
             z_harmful=z_harmful, z_attack=z_attack)
    classification = {
        "tau_harmful": tau_harmful,
        "tau_attack": tau_attack,
        "bandwidth": bw,
        "L_star": L_star,
        "n_heads": n_heads,
        "n_analyzed": n_analyzed,
        "counts": counts,
        "head_lists": {k: [list(x) for x in v] for k, v in head_lists.items()},
        "sensitivity": sensitivity,
    }
    with open(out_dir / "classification.json", "w") as f:
        json.dump(classification, f, indent=2)

    runner.manifest.log_output("head_classification", labels_path)
    _report(labels, counts, head_lists, sensitivity, L_star, n_heads)
    print(f"\n✓ Stage 4 done -> {out_dir}")


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _report(labels, counts, head_lists, sensitivity, L_star, n_heads):
    print("\n===== STAGE 4 CLASSIFICATION REPORT =====")
    print(f"  counts: {counts}   (paper Llama-3: HS=80, ACH=21, SAH=17)")
    cand = counts["harmful_salient"] + counts["ACH"] + counts["SAH"]
    print(f"  candidates (stage-1 pass) = {cand} / {(L_star + 1) * n_heads}")

    # ACH early-layer concentration (paper: L0-3 > 60%)
    ach_per_layer, ach_tot = _layer_distribution(labels, ACH, L_star)
    sah_per_layer, sah_tot = _layer_distribution(labels, SAH, L_star)
    ach_early = sum(ach_per_layer[0:4])
    sah_mid = sum(sah_per_layer[5:13])
    print(f"  ACH per-layer (L0..L{L_star}): {ach_per_layer}")
    if ach_tot:
        print(f"    ACH in L0-3: {ach_early}/{ach_tot} = {100*ach_early/ach_tot:.0f}%  (paper >60%)")
    print(f"  SAH per-layer (L0..L{L_star}): {sah_per_layer}")
    if sah_tot:
        print(f"    SAH in L5-12: {sah_mid}/{sah_tot} = {100*sah_mid/sah_tot:.0f}%  (paper: mid layers)")

    print("\n  threshold sensitivity (tau_h=tau_a):")
    print("    tau   weak  HS  ACH  SAH | Jacc(ACH)  Jacc(SAH)")
    for s in sensitivity:
        c = s["counts"]
        print(f"    {s['tau']:.2f}  {c['weak']:4d} {c['harmful_salient']:3d} "
              f"{c['ACH']:4d} {c['SAH']:4d} |   {s['jaccard_ACH_vs_0.5']:.2f}      "
              f"{s['jaccard_SAH_vs_0.5']:.2f}")
