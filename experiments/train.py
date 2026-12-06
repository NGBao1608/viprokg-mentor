#!/usr/bin/env python3
"""Train ViProNet. Loss = L_rank + lambda_1 * L_align + lambda_2 * L_gate.

Usage: python3 train.py --gate_mode gate_prior_init --seed 42 \
        --t_path feats/T.pt --v_path feats/V.pt --exp main --dump_ranks result/ranks_main.tsv
Every run requires --seed; metrics are logged at every evaluation.
"""

from __future__ import annotations

import argparse
import copy
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from model.config import (
    ALIGN_TEMP,
    BATCH_SIZE,
    DATA_DIR,
    DIM_REL,
    DIM_STR,
    DIM_TXT,
    LAMBDA_ALIGN,
    LAMBDA_GATE,
    LR,
    NUM_EPOCH,
    TIER_PRIOR,
    VALID_EPOCH,
)
from data_provider.graph import ViMMKGData
from experiments.evaluate import evaluate
from model.mentor import ViProNet


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mine_coanswer_groups(train, min_size: int = 2):
    """Co-answer groups: entities that are the HEAD of triples sharing (r, tail). Mined offline from train."""
    from collections import defaultdict

    g = defaultdict(set)
    for h, r, t in train:
        g[(r, t)].add(h)
    return [list(v) for v in g.values() if len(v) >= min_size]  # list[list[int]]


def l_align(e_s, t_e, ent_ids, has_text, temp: float) -> torch.Tensor:
    """In-batch InfoNCE pulling (t_e, e_s) of the same entity together; only entities with text."""
    ids = torch.unique(ent_ids)
    ids = ids[has_text[ids]]
    if ids.numel() < 2:
        return torch.zeros((), device=e_s.device)
    a = F.normalize(t_e[ids], dim=1)
    b = F.normalize(e_s[ids], dim=1)
    logits = (a @ b.t()) / temp  # [K,K]
    labels = torch.arange(ids.numel(), device=e_s.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2


def l_gate(g, prior_tier, has_image) -> torch.Tensor:
    """||g - prior_tier||^2 over entities with an image (gate anchor, prevents the image channel collapsing)."""
    m = has_image.bool()
    if m.sum() == 0:
        return torch.zeros((), device=g.device)
    return ((g[m] - prior_tier[m]) ** 2).mean()


def _write_sl_dump(model, args, path: str, split_name: str) -> None:
    """Write the captured S/L matrices to `path`; `split_name` is 'valid' or 'test'.

    Shared verbatim by both splits so they are guaranteed to have the same format.
    """
    import model.variants as SV

    _b = model.tucker.save_sl
    _k = model.tucker.sl_keys
    _S = torch.cat(_b["S"])
    assert (
        len(_k) == _S.shape[0] == len(_b["huong"])
    ), f"dump_SL[{split_name}]: keys {len(_k)} != rows {_S.shape[0]} != labels {len(_b['huong'])}"
    assert [x[3] for x in _k] == _b[
        "huong"
    ], f"dump_SL[{split_name}]: direction labels differ from keys"
    _g = {
        "split": split_name,
        "huong": "ca_hai" if args.dump_SL_2c else "head",
        "g_L_train": args.lsr_gL,
        "ghi_chu": "S,L da tru max moi query; diem goc = X + X_max. "
        "L luu THUA (L_idx/L_val/L_hang) — HU.giai_nen_L_thua(). "
        "keys = (h,r,t,huong) TUONG MINH tung hang.",
        "keys": _k,
        "S": _S,
        "S_max": torch.cat(_b["S_max"]),
        "L_max": torch.cat(_b["L_max"]),
        **SV.compress_sparse_lexical(torch.cat(_b["L"])),
    }
    torch.save(_g, path)
    print(
        f"[dump_SL] {split_name} -> {path} S{tuple(_S.shape)} "
        f"direction={_g['huong']} ({_b['huong'].count('head')} head / "
        f"{_b['huong'].count('tail')} tail)",
        flush=True,
    )
    model.tucker.save_sl = None


def parse_cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=DATA_DIR)
    ap.add_argument("--t_path", required=True, help="T.pt [N x 768] PhoBERT")
    ap.add_argument(
        "--v_path",
        required=True,
        help="V.pt [N, k, 32] BEiT-v2 codebook tokens (k=3 for the three external datasets and "
        "ViProKG). Every V.pt in use is BEiT-v2; switching to CLIP would break instrument "
        "consistency with the three datasets and prevent reuse of the v1 tokens.",
    )
    ap.add_argument("--gate_mode", required=True, choices=["gate_off"])
    ap.add_argument("--seed", type=int, required=True)  # required
    # switch modalities off for the no_image / structure_only configurations (int 0/1)
    ap.add_argument("--use_text", type=int, required=True, choices=[1])
    ap.add_argument("--use_image", type=int, default=1, choices=[0, 1])
    ap.add_argument("--exp", default="vipronet")
    ap.add_argument("--num_epoch", type=int, default=NUM_EPOCH)
    ap.add_argument("--valid_epoch", type=int, default=VALID_EPOCH)
    ap.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--lambda_align", type=float, default=LAMBDA_ALIGN)
    ap.add_argument("--lambda_gate", type=float, default=LAMBDA_GATE)
    ap.add_argument("--smoothing", type=float, default=0.1)
    ap.add_argument(
        "--lr_decay",
        type=float,
        default=1.0,
        help="ExponentialLR gamma per epoch (e.g. 0.995); 1.0 = off",
    )
    ap.add_argument(
        "--text_mode",
        help="mean | attn (attention pooling) | tokfuse (transformer token fusion)",
        required=True,
        choices=["mean"],
    )
    ap.add_argument(
        "--reciprocal",
        type=int,
        help="learn separate inverse relations r^-1 (augment (t,r+R,h)); head prediction = tail prediction of r^-1",
        required=True,
        choices=[1],
    )
    ap.add_argument(
        "--entity_bias",
        type=int,
        help="entity bias b_e in the scorer",
        required=True,
        choices=[0],
    )
    # name channel: syllable-level encoder of the plain entity label (not from the bio)
    ap.add_argument(
        "--use_name",
        type=int,
        default=0,
        choices=[0, 1],
        help="enable the name channel (4th fusion input)",
    )
    ap.add_argument("--dim_name", type=int, default=128, help="name channel: vector width")
    # second text channel (T_ft) alongside T_base
    ap.add_argument(
        "--dual_text",
        type=int,
        default=0,
        choices=[0, 1],
        help="two text channels [T_base;T_ft]",
    )
    # co-answer repulsion: push apart h_e of entities sharing (r, tail) so the scorer separates gold better
    ap.add_argument(
        "--lambda_repel", type=float, default=0.0, help="lambda_3 in {0.01,0.05}; 0 = off"
    )
    ap.add_argument(
        "--dim_rel", type=int, default=DIM_REL
    )  # default 64; capacity ablation {64,256}
    ap.add_argument(
        "--dim",
        type=int,
        default=DIM_STR,
        help="structural embedding width `d` (default 256 = config.DIM_STR). "
        "Only exposes an existing ViProNet.__init__ parameter, adds no logic.",
    )
    ap.add_argument("--dump_ranks", default=None)
    # visual attribute slice (predict the tail within the value set of a relation) + mask new value nodes from gold
    ap.add_argument(
        "--max_ent_gold",
        type=int,
        default=0,
        help="rank gold test answers only among ids < this value (0 = no masking)",
    )
    ap.add_argument(
        "--dump_topk", default=None, help="write the top-5 predicted heads per test triple"
    )
    ap.add_argument("--dump_full", default=None, help="full TEST dump (rank/score_gold/top10)")
    ap.add_argument("--dump_full_valid", default=None, help="full VALIDATION dump (for dissection)")
    ap.add_argument(
        "--dump_scores_rel",
        default=None,
        help=".pt with the FULL scores of every candidate (valid, head)",
    )
    ap.add_argument(
        "--scores_rel_pid", default="", help="pid of the relation whose scores are dumped"
    )
    # every run has this option; enable it when post-hoc analysis is needed
    ap.add_argument(
        "--dump_scores_full",
        default=None,
        help=".pt with the full fp16 score matrix [n_query, N] on VALIDATION",
    )
    ap.add_argument(
        "--scores_full_direction",
        default="head",
        choices=["head", "tail", "ca_hai"],
    )
    # Full-score dump for TEST. `dump_scores_full` is only wired into the VALID evaluation branch
    # (see below), so there would otherwise be no way to get top-K + scores on test.
    ap.add_argument(
        "--dump_scores_full_test",
        default=None,
        help="like --dump_scores_full but for the TEST split (uses the same "
        "--scores_full_direction)",
    )
    # g_L used WHEN DUMPING scores (valid+test). Default None keeps the current g_L (trained at
    # --lsr_gL, default 0.15) and does not change the trajectory of earlier runs. It allows
    # dumping scores at g* (e.g. g*=0.25) while the model was TRAINED at the default 0.15: train at
    # 0.15, sweep to pick g*, test at g*. Only affects the dump pass, never training.
    ap.add_argument(
        "--scores_g",
        type=float,
        default=None,
        help="set model.tucker.g_L to this value right before dumping valid/test scores "
        "(restored afterwards). None = keep as is (no-op, earlier runs unchanged).",
    )
    # variant scan. "" = the original ViProNet (reference `text`).
    ap.add_argument(
        "--variant",
        help="T1 T2 S1 S2 L1 L2 H1 H2 H2T M1 (empty = original)",
        required=True,
        choices=["LSR"],
    )
    # ===================== answer-name masking screening flags =====================
    # All OFF by default. With `--egen_mode none` every path below is skipped and the run is
    # bit-identical to the previous code (regression gate).
    ap.add_argument(
        "--egen_mode",
        default="none",
        choices=["none", "mask", "poe", "reweight", "shuffle"],
        help="Screening direction. none=off (default). "
        "mask=partner-name masking (pair with --text_path_override); "
        "poe=product-of-experts with frozen lexical bias; "
        "reweight=group importance weighting; "
        "shuffle=description shuffling as augmentation.",
    )
    ap.add_argument(
        "--egen_param",
        type=float,
        default=0.0,
        help="alpha for poe / beta for reweight / p for shuffle. "
        "0 must reproduce the baseline bit-for-bit.",
    )
    ap.add_argument(
        "--text_path_override",
        default="",
        help="Replaces --t_path at load time (used by --egen_mode mask with "
        "T_ctx_mask.pt). Recorded on the command line, which is what "
        "config.json stores.",
    )
    # ===== stress test: mask the answer name on TEST =====
    # Empty = OFF, the old path is bit-identical. When set: after loading best-valid, score TEST a
    # SECOND time in the SAME process with the masked text tensor. No checkpoint is saved/loaded
    # and nothing is retrained.
    # WARNING: this flag only swaps **T**. The **L** block reads its buffers from `L_feat.pt`
    # (the lexical block) and does NOT receive T, so L is NOT masked. For any configuration with
    # `g_L > 0` the measured drop is a LOWER BOUND. The code prints this warning on every run.
    ap.add_argument(
        "--t_path_masked_test",
        default="",
        help="T with the test answer name masked; empty = off",
    )
    ap.add_argument(
        "--dump_test_masked",
        default="",
        help="TSV of per-key ranks of the MASKED test pass",
    )
    # Mask L as well: swap the lexical block's buffers inside the process and restore them in
    # `finally`. Empty = off = bit-identical.
    ap.add_argument(
        "--l_feat_masked_test",
        default="",
        help="L_feat built on the MASKED text (build_masked_chain.py)",
    )
    # `--dump_test_masked` only writes the RANK at the g used for training, with no g* column,
    # while the downstream table scripts read **`sweep_gL_test_che.tsv`**, a file nothing used to
    # produce. Even when the masked pass ran, every row would report "ran, masked pass MISSING"
    # and all `rot_*` columns would be empty. The g grid must equal the original pass's
    # `--sweep_gL`.
    ap.add_argument(
        "--sweep_test_masked_out",
        default="",
        help="TSV of TEST ranks of the MASKED pass on the SAME --sweep_gL grid (name the file "
        "`sweep_gL_test_che.tsv`: that is the name the table scripts read)",
    )
    # ===================== Reader (late interaction) - all OFF by default =====================
    # With `--reader none` not one line below runs and the model is bit-identical to the baseline.
    ap.add_argument(
        "--reader",
        default="none",
        choices=["none", "che", "goc"],
        help="late interaction over candidate description tokens. "
        "`che` = masked text (rule E v2), `goc` = original text.",
    )
    ap.add_argument(
        "--reader_tok",
        default="",
        help=".pt from build_text_tokens.py {tok fp16 [N,L,768], mask bool [N,L], meta}",
    )
    # 0 = OLD PATH (all N candidates, bit-identical to 1-vs-all). > 0: the Reader scores only
    # `1 + n_neg` candidates at train time; **eval still scores all N, unchanged**.
    # Named `--reader_npool` because `--reader_pool` is already the pooling-type flag
    # (`token`/`mean`) and a duplicate would raise `argparse.ArgumentError`.
    ap.add_argument(
        "--reader_chunk",
        type=int,
        default=512,
        help="candidates per chunk; the full [B*K, N*L] product cannot be held",
    )
    ap.add_argument(
        "--mention_edges",
        default="",
        help="name-mention edges .tsv (a\tb), built locally by build_lexical_data.py",
    )
    ap.add_argument("--bm25", default="", help=".npz {idx[N,K] int32, val[N,K] float32}")
    ap.add_argument("--lsr_L", default="", help="L_feat.pt")
    ap.add_argument(
        "--lsr_g_init",
        default="nen",
        choices=["nen", "deu"],
        help="router initialisation: nen = g~(1,0,0) | deu = g~(1/3,1/3,1/3)",
    )
    ap.add_argument(
        "--lsr_gL",
        type=float,
        default=0.15,
        help="FIXED weight of the L block when --lsr_off RM (trained at 0.15)",
    )
    ap.add_argument(
        "--lsr_l1",
        type=int,
        help="use loss L1 (CE weighted by 1/freq^0.5) instead of plain CE",
        required=True,
        choices=[1],
    )
    ap.add_argument(
        "--in_drop",
        type=float,
        default=-1.0,
        help="INPUT dropout of TuckER (code default 0.2). -1 = keep. "
        "Only exposes a parameter already in model.py, adds no logic.",
    )
    ap.add_argument(
        "--hid_drop",
        type=float,
        default=-1.0,
        help="INNER dropout of TuckER (code default 0.3). -1 = keep.",
    )
    ap.add_argument(
        "--dump_SL_2c",
        type=int,
        default=0,
        choices=[0, 1],
        help="--dump_SL captures BOTH directions (default head only, which mismatches the "
        "two-direction evaluation scope). Adds (h,r,t,direction) keys.",
    )
    ap.add_argument(
        "--sweep_gL",
        default="",
        help="sweep g_L AT EVAL TIME, e.g. '0,0.05,0.15,0.6'. Writes one TSV: keys + one rank "
        "column per g. BOTH DIRECTIONS (dump_SL has head only, which mismatches the "
        "evaluation scope).",
    )
    ap.add_argument(
        "--dump_SL",
        default="",
        help=".pt of the S and L matrices separately on valid/head (fp16, max subtracted)",
    )
    ap.add_argument(
        "--lsr_off",
        help="ablation: switch off the router / lexical block / semantic block",
        required=True,
        choices=["RM"],
    )
    ap.add_argument("--patience", type=int, default=0, help="early stop (0 = off)")
    args = ap.parse_args()
    return args


def load_data(args):
    set_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[MENTOR] gate={args.gate_mode} seed={args.seed} device={dev} "
        f"lambda1={args.lambda_align} lambda2={args.lambda_gate}",
        flush=True,
    )

    data = ViMMKGData(args.data_dir)
    # `mask` mode: load a different text tensor (partner names removed). The SAME file is used for
    # train and for scoring, on purpose: masking only at train time would score with a different
    # instrument than it trained with.
    _t_path = args.text_path_override or args.t_path
    T, V = data.load_features(_t_path, args.v_path)
    T, V = T.to(dev), V.to(dev)
    has_text = data.has_text_mask(T).to(dev)
    T2 = None  # second text channel
    # token states (attn/tokfuse); mean does not need them
    H = Hmask = None
    # name_ids/name_mask (every entity, [N,L]); vocab size to build the NameEncoder
    name_ids = name_mask = None
    name_vocab = 0
    meta = {
        "has_image": data.has_image,
        "prior_tier": data.prior_tier,
        "tier": data.tier,
        "kind_onehot": data.kind_onehot,
        "log_nshare": data.log_nshare,
    }

    # FOLD FILTER: must happen BEFORE the reciprocal augmentation, otherwise every triple is
    # already doubled and dropping by index would drop one direction only. `filter_dict` is NOT
    # changed: it is built from the FULL train + valid + test in data.py, so ranks stay comparable
    # with all earlier tables.

    # Reciprocal mode: double the relations, augment (t, r+R, h); head prediction becomes tail
    # prediction of r^-1
    recip = bool(args.reciprocal)
    R0 = data.num_rel
    train_list = data.train + [(t, r + R0, h) for (h, r, t) in data.train]
    num_rel_eff = 2 * R0
    print(
        f"[MENTOR] RECIPROCAL: rel {R0}->{num_rel_eff}, train {len(data.train)}->{len(train_list)}",
        flush=True,
    )
    return (
        H,
        Hmask,
        R0,
        T,
        T2,
        V,
        data,
        dev,
        has_text,
        meta,
        name_ids,
        name_mask,
        name_vocab,
        num_rel_eff,
        recip,
        train_list,
    )


def build_model(T, args, data, dev, meta, name_vocab, num_rel_eff, train_list):
    # Lookup A = N(h, r) for the multi-positive target. Built from `train_list`, i.e. TRAIN (fold
    # filtered if any) AFTER the reciprocal augmentation, so the (h, r) keys cover BOTH
    # directions. Never reads valid/test.
    ANSWERS_BY_HR = None

    # Structured smoothing set. A(r) from TRAIN (after reciprocal, so the direction is right);
    # name-mention neighbours from TEXT. Both only enter the loss TARGET, never the scoring function.
    LS = None

    model = ViProNet(
        data.num_ent,
        num_rel_eff,
        meta,
        args.gate_mode,
        dim=args.dim,
        dim_rel=args.dim_rel,
        text_mode=args.text_mode,
        entity_bias=bool(args.entity_bias),
        use_name=bool(args.use_name),
        name_vocab=name_vocab,
        dim_name=args.dim_name,
        dual_text=bool(args.dual_text),
    ).to(dev)

    prior_tier = meta["prior_tier"].to(
        dev
    )  # prior (possibly corrupted): L_gate is anchored consistently with the gate
    has_image = data.has_image.float().to(dev)

    train = torch.tensor(train_list, dtype=torch.long)
    repel_groups = mine_coanswer_groups(data.train) if args.lambda_repel > 0 else None
    if repel_groups is not None:
        sizes = [len(g) for g in repel_groups]
        print(
            f"[MENTOR] repel: {len(repel_groups)} co-answer groups (size>=2, "
            f"max {max(sizes)}, mean {sum(sizes)/len(sizes):.1f}) lambda3={args.lambda_repel}",
            flush=True,
        )
    # ---------------- plug in a variant (wraps encode/tucker, so eval uses it without touching evaluate.py)
    VARIANT, aux = args.variant, {}
    import model.variants as SV

    assert VARIANT in SV.VARIANT_CODES, f"--variant {VARIANT} is invalid; choose {SV.VARIANT_CODES}"
    aux = SV.build_aux_data(VARIANT, data, dev)
    aux.update(SV.build_aux_data("L1", data, dev))  # needs `freq` for loss L1
    print(f"[variant] {VARIANT} | paper defaults: {SV.VARIANT_DEFAULTS[VARIANT]}", flush=True)
    if not args.lsr_L:
        raise SystemExit("LSR needs --lsr_L (lexical_channel_features.py)")
    _b = torch.load(args.lsr_L, map_location="cpu")
    model.lsr_L = SV.LexicalBlock(
        _b["idx"].to(dev),
        _b["feat"].to(dev),
        data.num_rel,
        SV.VARIANT_DEFAULTS["LSR"]["dim_L"],
    ).to(dev)
    model.lsr_M = SV.TextPromptHead(DIM_TXT, data.num_rel, SV.VARIANT_DEFAULTS["X1"]["dim"]).to(dev)
    model.lsr_R = SV.GateRouter(
        data.num_rel, SV.VARIANT_DEFAULTS["LSR"]["dim_R"], init_mode=args.lsr_g_init
    ).to(dev)
    # meta[N,5] = [log1p(deg), log1p(mean |A|), has_text, len_text/512, has_BM25]
    _deg = torch.zeros(data.num_ent)
    for _h, _r, _t in data.train:
        _deg[_h] += 1
        _deg[_t] += 1
    _ct = (T.abs().sum(1) > 0).float()
    _cb = (_b["feat"][:, :, 0].float().sum(1) > 0).float().to(dev)
    _meta = torch.stack(
        [
            torch.log1p(_deg).to(dev),
            torch.log1p(_deg).to(dev) * 0,
            _ct.to(dev),
            (_ct * 0.5).to(dev),
            _cb,
        ],
        dim=-1,
    )
    model.tucker = SV.TuckerLexicalFusion(
        model.tucker,
        model.lsr_L,
        model.lsr_M,
        T,
        model.lsr_R,
        _meta,
        data.num_rel,
        disabled_blocks=args.lsr_off,
    ).to(dev)
    model.tucker.g_L = args.lsr_gL
    _t = args.lsr_off  # explicit label following the logic of TuckerLexicalFusion._cham
    _kb = "S"
    if _t != "L":
        _kb += " + L"
    if _t not in ("M", "RM"):
        _kb += " + M"
    if _t == "RM":
        _kb += f" | g FIXED (1, {args.lsr_gL}, 0), NO R"
    elif _t == "R":
        _kb += " | g FIXED (0.5, 0.25, 0.25), NO R"
    else:
        _kb += " + R learned"
    print(f"[LSR] active blocks: {_kb}", flush=True)
    return ANSWERS_BY_HR, LS, SV, VARIANT, _b, aux, has_image, model, prior_tier, train


def build_optimizer(VARIANT, args, model):
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = None
    sched = (
        sched
        if VARIANT == "H1"
        else (
            torch.optim.lr_scheduler.ExponentialLR(opt, gamma=args.lr_decay)
            if args.lr_decay < 1.0
            else None
        )
    )  # lr decay per epoch
    ut, ui = bool(args.use_text), bool(args.use_image)
    # L_gate only applies to init-prior with an image channel; L_align only with a text channel
    use_gate_loss = (args.gate_mode == "gate_prior_init") and args.lambda_gate > 0 and ui
    use_align = args.lambda_align > 0 and ut
    print(
        f"  use_text={ut} use_image={ui} | L_align={use_align} L_gate={use_gate_loss}", flush=True
    )

    # ======================= screening setup (no-op when --egen_mode none) =======================
    EG = args.egen_mode
    eg_n_swapped = 0  # shuffle: how many rows were actually swapped
    eg_n_batch = 0
    return EG, eg_n_batch, eg_n_swapped, opt, sched, ui, use_align, use_gate_loss, ut


def train_loop(
    ANSWERS_BY_HR,
    EG,
    H,
    Hmask,
    LS,
    R0,
    SV,
    T,
    T2,
    V,
    args,
    aux,
    data,
    dev,
    eg_n_batch,
    eg_n_swapped,
    has_image,
    has_text,
    model,
    name_ids,
    name_mask,
    opt,
    prior_tier,
    recip,
    sched,
    train,
    ui,
    use_align,
    use_gate_loss,
    ut,
):
    # The model is selected by VALID MRR; TEST runs EXACTLY ONCE at the end on best-valid.
    start = time.time()
    best_valid, best_state = 0.0, None
    for epoch in range(1, args.num_epoch + 1):
        model.train()
        perm = torch.randperm(train.shape[0])
        tot = 0.0
        for s in range(0, train.shape[0], args.batch_size):
            idx = perm[s : s + args.batch_size]
            h = train[idx, 0].to(dev)
            r = train[idx, 1].to(dev)
            t = train[idx, 2].to(dev)
            # --- weights / augmentation (both no-ops when --egen_mode none) ---
            eg_w = None
            T_ep = T
            enc = model.encode(
                T_ep,
                V,
                H=H,
                Hmask=Hmask,
                use_text=ut,
                use_image=ui,
                name_ids=name_ids,
                name_mask=name_mask,
                T2=T2,
            )
            model.tucker.set_query_index(h, t)
            # loss L1: cross-entropy weighted by 1/freq^0.5 over all entities
            import model.variants as SV

            loss = SV.loss_freq_weighted(
                model,
                enc["h_e"],
                h,
                r,
                t,
                args.smoothing,
                aux["freq"],
                SV.VARIANT_DEFAULTS["L1"]["mu"],
                tail_only=recip,
                answers_lookup=ANSWERS_BY_HR,
                ls=LS,
                w_extra=eg_w,
            )
            if use_align:
                loss = loss + args.lambda_align * l_align(
                    enc["e_s"], enc["t_e"], torch.cat([h, t]), has_text, ALIGN_TEMP
                )
            if use_gate_loss:
                loss = loss + args.lambda_gate * l_gate(enc["g"], prior_tier, has_image)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        if sched is not None:
            sched.step()  # lr decay after each epoch
        if EG == "shuffle" and (epoch == 1 or epoch % 10 == 0):
            print(
                f"[screen shuffle] epoch {epoch}: swapped {eg_n_swapped}/{eg_n_batch} rows WITH "
                f"mention edge = {eg_n_swapped / max(1, eg_n_batch):.4f} (declared p = {args.egen_param})",
                flush=True,
            )
        if epoch % 10 == 0 or epoch == 1 or args.valid_epoch == 1:
            # With a fine epoch grid, print the train loss EVERY epoch, to tell "valid drops
            # because of overfitting" from "valid drops because optimisation goes the wrong way".
            print(f"epoch {epoch}\tloss {tot:.4f}\t{time.time()-start:.0f}s", flush=True)
        if epoch % args.valid_epoch == 0:
            m = evaluate(
                model,
                T,
                V,
                data,
                "valid",
                use_text=ut,
                use_image=ui,
                H=H,
                Hmask=Hmask,
                recip_offset=(R0 if recip else 0),
                name_ids=name_ids,
                name_mask=name_mask,
                T2=T2,
            )
            flag = ""
            if m["MRR"] > best_valid:
                best_valid = m["MRR"]
                best_state = copy.deepcopy(model.state_dict())  # only stored; test untouched
                flag = " *best"
            print(
                f"  [valid e{epoch}] MRR {m['MRR']:.4f} H@1 {m['Hits@1']:.4f} "
                f"H@10 {m['Hits@10']:.4f}{flag}",
                flush=True,
            )
            _g = getattr(getattr(model, "tucker", None), "g_tb", None)
            if _g is not None:
                print(
                    f"  [LSR g e{epoch}] S {float(_g[:, 0].mean()):.4f} | "
                    f"L {float(_g[:, 1].mean()):.4f} | M {float(_g[:, 2].mean()):.4f}",
                    flush=True,
                )
    return SV, best_state, best_valid


def evaluate_test(
    H,
    Hmask,
    R0,
    SV,
    T,
    T2,
    V,
    VARIANT,
    _b,
    args,
    best_state,
    data,
    dev,
    model,
    name_ids,
    name_mask,
    recip,
    ui,
    ut,
):
    # load best-valid, then TEST once + dump ranks
    if best_state is not None:
        model.load_state_dict(best_state)
    # report the beta of the H2 text head (read from best_state, changes nothing)
    _head = getattr(getattr(model, "tucker", None), "text_scorer", None)
    if _head is not None and hasattr(_head, "gamma"):
        print(f"  [X2] gamma_learned {float(_head.gamma.detach()):+.6f} (init 0.1)", flush=True)
    if _head is not None and hasattr(_head, "beta"):
        import model.variants as SV

        _b = float(_head.beta.detach())
        # the relation table has a different name per head: H2/H2T use `Wr`, X1 uses `Er`
        _emb = getattr(_head, "Wr", None) or getattr(_head, "Er", None)
        _wr = float(_emb.weight.detach().norm(dim=-1).mean()) if _emb is not None else float("nan")
        print(
            f"  [{VARIANT or 'H2'}] beta_learned {_b:+.6f} "
            f"(init {SV.VARIANT_DEFAULTS.get(VARIANT or 'H2', {}).get('beta_init', 0.1)}) "
            f"· mean |relation emb| {_wr:.4f}",
            flush=True,
        )

    if args.t_path_masked_test:
        _T_masked = torch.load(args.t_path_masked_test, map_location="cpu").to(dev)
        assert (
            _T_masked.shape == T.shape
        ), f"T_masked {tuple(_T_masked.shape)} != T {tuple(T.shape)}"
        # ASSERT, no longer a warning: the lexical block reads its buffers from `L_feat.pt` and
        # does NOT receive `T`; if `g_L > 0` and only `T` is masked, L still sees the answer name
        # (feature #3), so the drop is a LOWER BOUND and the difference against the baseline is
        # measured wrongly. Letting it through silently is worse than stopping.
        if float(getattr(args, "lsr_gL", 0) or 0) > 0 and not args.l_feat_masked_test:
            raise SystemExit(
                "g_L > 0 and --t_path_masked_test given but --l_feat_masked_test is MISSING.\n"
                "   Masking T does NOT mask L. Build the masked L_feat with build_masked_chain.py."
            )

    def _score_test_masked():
        """Second TEST pass: swap T **and** the L buffers, restore them in `finally`."""
        _L = getattr(model, "lsr_L", None) or getattr(model.tucker, "L", None)
        _bak = None
        if args.l_feat_masked_test and _L is not None:
            _d = torch.load(args.l_feat_masked_test, map_location="cpu", weights_only=False)
            _ix = _d["idx"].long().clone()
            _ft = _d["feat"].float()
            _ix[_ft[:, :, 0] <= 0] = _ft.shape[0]  # sentinel, as in LexicalBlock.__init__
            _bak = (_L.idx, _L.feat, _L.co)
            _L.idx = _ix.to(dev)
            _L.feat = _ft.to(dev)
            _L.co = (_ft[:, :, 0] > 0).float().to(dev)
            print(f"[masked] swapped L to {args.l_feat_masked_test}", flush=True)

        def _sweep_masked(path: str) -> None:
            """Sweep the `--sweep_gL` grid for the MASKED pass and write the table file.

            Runs WHILE T/L are swapped (called from the `try` of `_score_test_masked`), so it
            measures the masked pass. Columns, keys and row order match `--sweep_test_out` so the
            drop can be subtracted per key.
            """
            import csv as _csv_c

            gs_c = [float(x) for x in args.sweep_gL.split(",")]
            _g_old_c = model.tucker.g_L
            _tmp_c = path + ".tmp"
            col_c, keys_c = {}, None
            for _g in gs_c:
                model.tucker.g_L = _g
                evaluate(
                    model,
                    _T_masked,
                    V,
                    data,
                    "test",
                    use_text=ut,
                    use_image=ui,
                    H=H,
                    Hmask=Hmask,
                    recip_offset=(R0 if recip else 0),
                    name_ids=name_ids,
                    name_mask=name_mask,
                    T2=T2,
                    max_ent=(args.max_ent_gold or None),
                    dump_full=_tmp_c,
                )
                with open(_tmp_c, encoding="utf-8") as f:
                    rows_c = list(_csv_c.DictReader(f, delimiter="\t"))
                if keys_c is None:
                    keys_c = [(x["s_qid"], x["p_pid"], x["o_qid"], x["direction"]) for x in rows_c]
                col_c[_g] = [x["rank_gold"] for x in rows_c]
            model.tucker.g_L = _g_old_c
            os.remove(_tmp_c)
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(
                    "# LUOT CHE (text + L da che ten dap an TEST). CHI doc dung cot g* — "
                    "cung cot voi sweep_gL_test.tsv, 7 cot kia KHONG vao bang nao.\n"
                )
                f.write("s_qid\tp_pid\to_qid\tdirection\t" + "\t".join(f"g{g}" for g in gs_c) + "\n")
                for i, k in enumerate(keys_c):
                    f.write("\t".join(k) + "\t" + "\t".join(col_c[g][i] for g in gs_c) + "\n")
            print(
                f"[masked] sweep_test_masked -> {path} ({len(keys_c)} keys x {len(gs_c)} g values)",
                flush=True,
            )

        try:
            # `recip_offset` + `name_ids/name_mask` + `max_ent` are passed here on purpose. If they
            # were omitted, the masked pass would score heads through the `recip_offset = 0`
            # branch while the original pass uses reciprocal, giving two different instruments
            # and a drop subtracted across instruments. Every other `evaluate` call in this file
            # passes `recip_offset`; this is the place that must not omit it.
            masked_result = evaluate(
                model,
                _T_masked,
                V,
                data,
                "test",
                dump_path=args.dump_test_masked or None,
                use_text=ut,
                use_image=ui,
                H=H,
                Hmask=Hmask,
                recip_offset=(R0 if recip else 0),
                name_ids=name_ids,
                name_mask=name_mask,
                T2=T2,
                max_ent=(args.max_ent_gold or None),
            )
            if args.sweep_test_masked_out and args.sweep_gL and hasattr(model.tucker, "g_L"):
                _sweep_masked(args.sweep_test_masked_out)
            pass
            return masked_result
        finally:
            if _bak is not None:
                _L.idx, _L.feat, _L.co = _bak

    test = evaluate(
        model,
        T,
        V,
        data,
        "test",
        dump_path=args.dump_ranks,
        use_text=ut,
        use_image=ui,
        H=H,
        Hmask=Hmask,
        recip_offset=(R0 if recip else 0),
        dump_topk=args.dump_topk,
        name_ids=name_ids,
        name_mask=name_mask,
        T2=T2,
        max_ent=(args.max_ent_gold or None),
        dump_full=args.dump_full,
    )
    return _score_test_masked, test


def write_dumps(
    H,
    Hmask,
    R0,
    T,
    T2,
    V,
    _score_test_masked,
    args,
    data,
    model,
    name_ids,
    name_mask,
    recip,
    test,
    ui,
    ut,
):
    # Second TEST pass: same checkpoint, text (and L) with the answer name masked.
    # Placed AFTER the sweep block: previously it ran right after the original test pass, so a
    # crash in the masked pass erased the run's `sweep_gL*.tsv`. The reorder is safe for every
    # earlier run because this branch **only runs with `--t_path_masked_test`**, and `g_L` has
    # already been restored to `_g_orig` by the sweep block.
    if args.t_path_masked_test:
        _masked = _score_test_masked()
        print(
            f"  TEST MASKED MRR {_masked['MRR']:.4f} | drop {test['MRR'] - _masked['MRR']:+.5f}",
            flush=True,
        )

    if args.dump_full_valid or args.dump_scores_full or args.dump_scores_rel:
        # Dump scores at g* (if --scores_g) WITHOUT changing the model (training is done). Restored afterwards.
        _g_sc = getattr(getattr(model, "tucker", None), "g_L", None)
        if args.scores_g is not None and _g_sc is not None:
            model.tucker.g_L = args.scores_g
            print(
                f"[scores_g] dumping VALID scores at g_L={args.scores_g} (training unchanged)",
                flush=True,
            )
        mv = evaluate(
            model,
            T,
            V,
            data,
            "valid",
            use_text=ut,
            use_image=ui,
            H=H,
            Hmask=Hmask,
            recip_offset=(R0 if recip else 0),
            name_ids=name_ids,
            name_mask=name_mask,
            T2=T2,
            max_ent=(args.max_ent_gold or None),
            dump_full=args.dump_full_valid,
            dump_scores_rel=args.dump_scores_rel,
            scores_rel_pid=args.scores_rel_pid,
            dump_scores_full=args.dump_scores_full,
            scores_full_direction=args.scores_full_direction,
        )
        if args.scores_g is not None and _g_sc is not None:
            model.tucker.g_L = _g_sc
        if args.dump_SL and getattr(model.tucker, "save_sl", None):
            _write_sl_dump(model, args, args.dump_SL, "valid")
        print(
            f"[valid-final] MRR {mv['MRR']:.4f} H@1 {mv['Hits@1']:.4f} H@10 {mv['Hits@10']:.4f} "
            f"(dump={args.dump_full_valid})",
            flush=True,
        )
    # TEST score dump: PARALLEL to the valid block above, same parameters, only `split` changes.
    # Placed AFTER valid so the eval order is unchanged for every old command (without this flag
    # the branch does not run, so earlier runs keep their trajectory).
    if args.dump_scores_full_test:
        _g_sc = getattr(getattr(model, "tucker", None), "g_L", None)
        if args.scores_g is not None and _g_sc is not None:
            model.tucker.g_L = args.scores_g
            print(
                f"[scores_g] dumping TEST scores at g_L={args.scores_g} (training unchanged)",
                flush=True,
            )
        mt = evaluate(
            model,
            T,
            V,
            data,
            "test",
            use_text=ut,
            use_image=ui,
            H=H,
            Hmask=Hmask,
            recip_offset=(R0 if recip else 0),
            name_ids=name_ids,
            name_mask=name_mask,
            T2=T2,
            max_ent=(args.max_ent_gold or None),
            dump_scores_full=args.dump_scores_full_test,
            scores_full_direction=args.scores_full_direction,
        )
        if args.scores_g is not None and _g_sc is not None:
            model.tucker.g_L = _g_sc
        print(
            f"[test-dump] MRR {mt['MRR']:.4f} H@1 {mt['Hits@1']:.4f} H@10 {mt['Hits@10']:.4f} "
            f"(scores -> {args.dump_scores_full_test})",
            flush=True,
        )


def report(V, args, best_valid, data, model, test):
    print(f"[MENTOR] DONE {args.exp} (best valid MRR={best_valid:.4f}).", flush=True)
    print(
        f"  TEST MRR {test['MRR']:.4f} H@1 {test['Hits@1']:.4f} H@3 {test['Hits@3']:.4f} "
        f"H@10 {test['Hits@10']:.4f} MR {test['MR']:.1f}  (dump={args.dump_ranks})",
        flush=True,
    )

    # --- gate diagnostics: learned g per entity + mean per tier ---
    with torch.no_grad():
        g = model.gate(V).detach().cpu()
    tiers = data.tier
    print("  [g] mean per tier (reference prior):", flush=True)
    for tk, pr in TIER_PRIOR.items():
        m = (tiers == tk) & data.has_image
        if int(m.sum()) > 0:
            print(
                f"      tier{tk}: g_mean={float(g[m].mean()):.4f} (prior={pr}) n={int(m.sum())}",
                flush=True,
            )


def main() -> None:
    args = parse_cli()

    (
        H,
        Hmask,
        R0,
        T,
        T2,
        V,
        data,
        dev,
        has_text,
        meta,
        name_ids,
        name_mask,
        name_vocab,
        num_rel_eff,
        recip,
        train_list,
    ) = load_data(args)
    ANSWERS_BY_HR, LS, SV, VARIANT, _b, aux, has_image, model, prior_tier, train = build_model(
        T, args, data, dev, meta, name_vocab, num_rel_eff, train_list
    )
    EG, eg_n_batch, eg_n_swapped, opt, sched, ui, use_align, use_gate_loss, ut = build_optimizer(
        VARIANT, args, model
    )

    SV, best_state, best_valid = train_loop(
        ANSWERS_BY_HR,
        EG,
        H,
        Hmask,
        LS,
        R0,
        SV,
        T,
        T2,
        V,
        args,
        aux,
        data,
        dev,
        eg_n_batch,
        eg_n_swapped,
        has_image,
        has_text,
        model,
        name_ids,
        name_mask,
        opt,
        prior_tier,
        recip,
        sched,
        train,
        ui,
        use_align,
        use_gate_loss,
        ut,
    )

    _score_test_masked, test = evaluate_test(
        H,
        Hmask,
        R0,
        SV,
        T,
        T2,
        V,
        VARIANT,
        _b,
        args,
        best_state,
        data,
        dev,
        model,
        name_ids,
        name_mask,
        recip,
        ui,
        ut,
    )

    # The second masked TEST pass is placed after the sweep block, see the end of this function.
    # VALIDATION eval is run when ANY valid dump is requested (previously only --dump_full_valid
    # triggered it, so --dump_scores_full alone was skipped).
    # Save the **top-K ids of S** for ALL triples of fold k, both directions. Ids only (int32), so
    # light: 11 399 triples x 2 x 100 x 4 B ~ 9 MB. Used as the CANDIDATE SET of the L block (union
    # variant); it must be the **OUT-OF-FOLD** top-K: a fully trained model memorises train, so
    # gold is always in the in-sample top-K, a distribution shift against valid.
    # The top-K comes from **S**, which depends only on (source, relation), never on gold.

    # Score the triples of fold k (NOT in this run's train), BOTH directions, writing S and L
    # separately. The source of each direction is the entity on the query side.

    write_dumps(
        H,
        Hmask,
        R0,
        T,
        T2,
        V,
        _score_test_masked,
        args,
        data,
        model,
        name_ids,
        name_mask,
        recip,
        test,
        ui,
        ut,
    )

    report(V, args, best_valid, data, model, test)


if __name__ == "__main__":
    main()
