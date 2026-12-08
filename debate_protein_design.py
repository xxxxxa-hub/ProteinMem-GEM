#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import re
import random
import json
import copy
import time
import hashlib
from collections import Counter
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import torch
import tqdm

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"), override=False)

from reward_model import batch_encode, load_reward_mlp
from mcts_proteinmem.llm_backend import (OPENROUTER_MODELS, create_client,
                                         request_text)
from mcts_proteinmem.search import (additive_surrogate_context,
                                    build_slots as build_mcts_slots,
                                    archive_surrogate_candidate,
                                    deterministic_fallback as mcts_fallback,
                                    fit_additive_surrogate,
                                    ordered_proposer_designs,
                                    parse_mutations,
                                    predict_additive_reward,
                                    mutation_distance as mcts_mutation_distance,
                                    signature as mcts_signature,
                                    validate_slot as validate_mcts_slot)
from mcts_proteinmem.ek_patch import (apply_ek_patch, ek_contents_for_reasoning,
                                     normalize_ek_entries)
from mcts_proteinmem.debate_summary import (direct_critic_memory_records,
                                            extract_critic_summaries,
                                            extract_debate_summaries,
                                            extract_proposal_summaries)
from mcts_proteinmem.kernel_acquisition import (expand_slots_for_kernel_options,
                                                select_slot_stratified_ucb)
from mcts_proteinmem.additive_posterior import select_slot_additive_thompson
from mcts_proteinmem.additive_expected_improvement import select_prompt_preserving_ei
from mcts_proteinmem.archive_bayesian_ei import select_archive_bayesian_ei
from mcts_proteinmem.proposal_bandit import allocate_exp3_slots
from mcts_proteinmem.dpp_parent_selection import build_dpp_parent_slots
from mcts_proteinmem.run_provenance import require_exact_resume_config

# `display` is injected by IPython/Jupyter; define a plain-text fallback so the
# script also runs under `python` (prints DataFrames without column truncation).
try:
    display  # type: ignore[name-defined]  # noqa: F821
except NameError:
    def display(*objs):
        for obj in objs:
            print(obj.to_string() if hasattr(obj, "to_string") else obj)


# ===================== PROTEIN CONFIG REGISTRY =========================
# Hints (target_score, good_example, bad_example, diversity_strategies) are extracted
# verbatim from the corresponding baseline chatgpt_<protein>_JSON.ipynb so that the
# Proposer prompt matches the "example" mode of baselines for apples-to-apples comparison.

PROTEIN_CONFIGS = {
    "gfp": {
        "wt": ("MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAE"
               "VKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK"),
        "display_name": "avGFP (Green fluorescent protein, Aequorea victoria)",
        "uniprot_id": "P42212",
        "function": "fluorescence brightness",
        "priorities": ["brightness", "folding stability", "chromophore maturation time"],
        "protected_positions": {65, 66, 67},
        "protected_text": "chromophore residues S65, Y66, G67",
        "reward_model_dir": "reward_models/gfp_reward_models",
        "results_subdir": "gfp_results/debate",
        "dms_train_csv": "data/train_df.csv",
        # === Baseline-equivalent hints (from chatgpt_avgfp_JSON.ipynb) ===
        "target_score": "Generate mutants with a predicted score of 3.8 or greater (WT is ~3.45).",
        "good_example": "F64L, V68M, N146I, V163A, T230S",
        "bad_example":  "F65L, V66M, N132I, V161A, T231S",
        "diversity_strategies": [
            "maturation-focused",
            "folding-stability-focused",
            "monomerization-focused",
            "surface-solubility-focused",
            "conservative-literature-inspired",
        ],
    },
    "ube4b": {
        "wt": "IEKFKLLAEKVEEIVAKNARAEIDYSDAPDEFRDPLMDTLMTDPVRLPSGTVMDRSIILRHLLNSPTDPFNRQMLTESMLEPVPELKEQIQAWMREKQSSDH",
        "display_name": "Ube4b U-box domain (mouse Ube4b E3 ubiquitin ligase fragment)",
        "uniprot_id": "Q9ES00",
        "function": "ubiquitin ligase activity (E4 polyubiquitination)",
        "priorities": ["E2-binding affinity", "fold stability", "ubiquitin transfer efficiency"],
        "protected_positions": set(),
        "protected_text": "(none specified — please review U-box E2-binding residues)",
        "reward_model_dir": "reward_models/ube4b_reward_models",
        "results_subdir": "ube4b_results/debate",
        "dms_train_csv": None,
        "target_score": "Generate mutants with a predicted ligase-activity score significantly higher than WT (WT ≈ -0.8546); aim for ≥ -0.20 or better.",
        "good_example": "L6I, L40I, M53L, V52I, L47I",
        "bad_example":  "V6I, M41I, M52L, V53I, L49I",
        "diversity_strategies": [],
    },
    "bgl3": {
        "wt": ("MVPAAQQTAMAPDAALTFPEGFLWGSATASYQIEGAAAEDGRTPSIWDTYARTPGRVRNGDTGDVATDHYHRWREDVALMAELGLGAYRFSLAWPRIQPTGRGPALQKGLDFYRRLADELLAKGIQPVATLYHWDL"
               "PQELENAGGWPERATAERFAEYAAIAADALGDRVKTWTTLNEPWCSAFLGYGSGVHAPGRTDPVAALRAAHHLNLGHGLAVQALRDRLPADAQCSVTLNIHHVRPLTDSDADADAVRRIDALANRVFTGPMLQGAYPED"
               "LVKDTAGLTDWSFVRDGDLRLAHQKLDFLGVNYYSPTLVSEADGSGTHNSDGHGRSAHSPWPGADRVAFHQPPGETTAMGWAVDPSGLYELLRRLSSDFPALPLVITENGAAFHDYADPEGNVNDPERIAYVRDHLAAVHRAI"
               "KDGSDVRGYFLWSLLDNFEWAHGYSKRFGAVYVDYPTGTRIPKASARWYAEVARTGVLPTAGDPNSSSVDKLAAALEHHHHHH"),
        "display_name": "Bgl3 (β-glucosidase, GH1 family)",
        "function": "β-glucosidase enzymatic activity / thermostability",
        "priorities": ["enzymatic activity", "thermostability", "substrate binding"],
        "protected_positions": set(),
        "protected_text": "(none specified — please review GH1 catalytic glutamate residues)",
        "reward_model_dir": "reward_models/bgl3_reward_models",
        "results_subdir": "bgl3_results/debate",
        "dms_train_csv": None,
        "target_score": "Generate mutants with a predicted hydrolysis score > 3.0 (WT ≈ -0.4778).",
        "good_example": "G338A, A339V, V342I, H345Y, A353V",
        "bad_example":  "G337A, M339V, V343I, H344Y, Q353V",
        "diversity_strategies": [],
    },
    "gb1": {
        "wt": "MQYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE",
        "display_name": "Protein G B1 domain (GB1, Streptococcus, IgG-binding)",
        "function": "IgG-Fc binding affinity",
        "priorities": ["IgG binding affinity", "fold stability"],
        "protected_positions": set(),
        "protected_text": "(none specified — please review IgG-binding interface residues)",
        "reward_model_dir": "reward_models/gb1_reward_models",
        "results_subdir": "gb1_results/debate",
        "dms_train_csv": None,
        "target_score": "Generate mutants with a predicted binding score greater than 2.5 (WT score is approximately -2.59).",
        "good_example": "D36R, D40R, E42R, D46R, D47R",
        "bad_example":  "R36D, D41R, Q42R, D47V, Q47M",
        "diversity_strategies": [],
    },
}

# ===================== COMMAND-LINE ARGUMENTS =========================
# These let the script run unattended in parallel (e.g. 6 jobs at once).
# Defaults reproduce the previous hard-coded behaviour (gfp, CAI enabled).
import argparse


def _parse_three_branch_counts(value):
    from mcts_proteinmem.principled_three_branch import normalize_strategy_counts
    try:
        return list(normalize_strategy_counts(value, batch_size=4))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _parse_args():
    parser = argparse.ArgumentParser(description="Debate-based protein design run.")
    parser.add_argument("--protein", default="gfp", choices=sorted(PROTEIN_CONFIGS),
                        help="Protein config to use (default: gfp).")
    parser.add_argument("--use-cai", action=argparse.BooleanOptionalAction, default=True,
                        help="Cai two-stage pipeline (default: on; use --no-use-cai to disable).")
    parser.add_argument("--rep", type=int, default=None,
                        help="Replicate number controlling output filenames (rep{N}.csv ...). "
                             "Set this for parallel runs so they do not overwrite each other; "
                             "if omitted it auto-increments from existing files.")
    parser.add_argument("--results-dir", default=None,
                        help="Override output directory (default derived from protein + CAI flag).")
    parser.add_argument("--n-rounds", type=int, default=None,
                        help="Override number of debate rounds (default 5). Autoresearch knob.")
    parser.add_argument("--n-designs", type=int, default=None,
                        help="Designs (proposals) per round (default 5). Propagates to prompts + "
                             "validation + judge/reflector. Autoresearch knob.")
    parser.add_argument("--n-mutations", type=int, default=None,
                        help="Fixed mutations per design (default 5). Used as the count when "
                             "--min/--max-mutations are not given. Autoresearch knob.")
    parser.add_argument("--min-mutations", type=int, default=None,
                        help="Min mutations per design (variable-length designs). With "
                             "--max-mutations enables a range, e.g. --min-mutations 3 --max-mutations 8.")
    parser.add_argument("--max-mutations", type=int, default=None,
                        help="Max mutations per design (see --min-mutations).")
    parser.add_argument("--all-gpt55", action="store_true",
                        help="Use gpt-5.5 for every role (overrides the gpt-5.4-mini roles). "
                             "Autoresearch knob; materially more expensive.")
    parser.add_argument("--all-gpt54-mini", action="store_true",
                        help="Use gpt-5.4-mini for EVERY role (proposer/defender/attacker/judge/"
                             "reflector/summarizer/library_editor). Cheapest; takes precedence over --all-gpt55.")
    parser.add_argument("--all-gpt56-luna", action="store_true",
                        help="Use gpt-5.6-luna for every LLM role. Takes precedence over other model flags.")
    parser.add_argument("--openrouter-model", choices=OPENROUTER_MODELS,
                        help="Use one supported OpenRouter model for every LLM role.")
    parser.add_argument("--llm-max-tokens", type=int, default=8192,
                        help="Maximum completion tokens for OpenRouter Chat Completions (default 8192).")
    parser.add_argument("--search-mode", choices=("original", "mcts", "unified"), default="original",
                        help="Proposal allocation policy. mcts uses five explicit multi-root branches; "
                             "unified asks one proposer for all five designs without hand-assigned slots.")
    parser.add_argument("--esm-audit", action=argparse.BooleanOptionalAction, default=True,
                        help="Record post-score ESM pseudo-likelihood (default on). It never affects search.")
    parser.add_argument("--cross-root", action="store_true",
                        help="Replace the UCB frontier slot with explicit recombination of two roots.")
    parser.add_argument("--adaptive-beam", action="store_true",
                        help="After 25 scored designs, allocate all five slots to one-hop children "
                             "of the current top-5 unique archive members.")
    parser.add_argument("--balanced-portfolio", action="store_true",
                        help="Use two top-root local, two relocation, and one cross-root slot; "
                             "removes the low-yield late global slot.")
    parser.add_argument("--archive-surrogate", action="store_true",
                        help="With --balanced-portfolio, replace cross-root by an in-run ridge "
                             "surrogate recombination of already observed mutations.")
    parser.add_argument("--archive-bayesian-ei", action="store_true",
                        help="Select the archive-surrogate candidate by unit-prior/unit-noise "
                             "Bayesian expected improvement over the unchanged archive pool.")
    parser.add_argument("--archive-cross-root-hybrid", action="store_true",
                        help="With U3-style archive search, replace only counterfactual slot 3 "
                             "with Luna cross-root recombination while retaining the archive.")
    parser.add_argument("--unrestricted-slot-chemistry", action="store_true",
                        help="With U3-style archive search, remove residue-class restrictions "
                             "from ordinary adaptive slots while preserving anchor targets.")
    parser.add_argument("--unified-parent-acquisition", action="store_true",
                        help="Select parents for balanced-portfolio slots 1--4 with one "
                             "reward/visit/position-diversity acquisition family.")
    parser.add_argument("--unified-parent-visit-weight", type=float, default=0.35,
                        help="Slot-4 visit-bonus weight for unified parent acquisition "
                             "(default: 0.35).")
    parser.add_argument("--unified-parent-position-weight", type=float, default=0.20,
                        help="Slot-4 position-diversity weight for unified parent acquisition "
                             "(default: 0.20).")
    parser.add_argument("--unified-parent-slot2-visit-weight", type=float, default=0.0,
                        help="Slot-2 visit-bonus weight for unified parent acquisition.")
    parser.add_argument("--unified-parent-slot2-position-weight", type=float, default=0.0,
                        help="Slot-2 position-diversity weight for unified parent acquisition.")
    parser.add_argument("--unified-parent-slot3-visit-weight", type=float, default=0.0,
                        help="Slot-3 visit-bonus weight for unified parent acquisition.")
    parser.add_argument("--unified-parent-slot3-position-weight", type=float, default=0.0,
                        help="Slot-3 position-diversity weight for unified parent acquisition.")
    parser.add_argument("--unified-parent-strong-frontier-first", action="store_true",
                        help="Select the slot-4 frontier before the slot-3 parent so slot-3 "
                             "diversification cannot change the slot-4 root.")
    parser.add_argument("--unified-slot2-max-distance", type=int, choices=(1, 2), default=1,
                        help="Maximum parent distance for unified slot 2 (default: 1).")
    parser.add_argument("--unified-slot2-wide-until-round", type=int, default=0,
                        help="Use slot-2 distance 2 through this round, then distance 1; "
                             "zero disables the schedule.")
    parser.add_argument("--unified-slot2-forced-wide-until-round", type=int, default=0,
                        help="Require slot-2 distance exactly 2 through this round, then "
                             "distance 1; zero disables the schedule.")
    parser.add_argument("--chemistry-stratified-portfolio", action="store_true",
                        help="Assign amino-acid chemistry classes by edit role instead of "
                             "rotating every class through every slot.")
    parser.add_argument("--chemistry-bandit-portfolio", action="store_true",
                        help="After the configured chemistry warmup, allocate classes with "
                             "slot-wise UCB1 under joint all-class coverage.")
    parser.add_argument("--chemistry-bandit-start-round", type=int, default=5,
                        help="First round using chemistry-bandit allocation (default: 5).")
    parser.add_argument("--hierarchical-thompson", action="store_true",
                        help="Use one fine-class hierarchical Thompson policy for proposal "
                             "slots 1--4 while retaining the archive proposal.")
    parser.add_argument("--hierarchical-ucb", action="store_true",
                        help="Use one fine-class hierarchical linear-UCB policy for proposal "
                             "slots 1--4 while retaining the archive proposal.")
    parser.add_argument("--hierarchical-coarse-classes", action="store_true",
                        help="Use three broad chemistry classes in hierarchical UCB.")
    parser.add_argument("--hierarchical-posterior-residue", action="store_true",
                        help="Use shared reward-conditioned UCB to select the concrete "
                             "residue within each hierarchical class.")
    parser.add_argument("--hierarchical-five-exchangeable", action="store_true",
                        help="Use five exchangeable hierarchical proposals and no archive slot.")
    parser.add_argument("--kernel-ucb-select", action="store_true",
                        help="Generate multiple legal alternatives for each non-archive MCTS slot "
                             "and select one per slot using an in-run Hamming-RBF GP-UCB.")
    parser.add_argument("--kernel-options-per-slot", type=int, default=3,
                        help="Legal LLM alternatives generated per non-archive slot when kernel "
                             "selection is enabled (default: 3).")
    parser.add_argument("--kernel-ucb-beta", type=float, default=2.0,
                        help="Posterior-SD coefficient for Hamming-RBF GP-UCB (default: 2.0).")
    parser.add_argument("--additive-thompson-select", action="store_true",
                        help="Generate two legal alternatives per U3 non-archive slot and select "
                             "one with a shared in-run additive Bayesian posterior draw.")
    parser.add_argument("--prompt-preserving-ei", action="store_true",
                        help="Keep one ordinary U3 Luna proposal per channel, construct an "
                             "observed-code alternative, and select the joint batch by additive EI.")
    parser.add_argument("--exp3-proposal-allocation", action="store_true",
                        help="Allocate four non-archive measurements among U3 proposal mechanisms "
                             "with direct-feedback EXP3 sampling.")
    parser.add_argument("--exp3-gamma", type=float, default=0.20,
                        help="EXP3 uniform-exploration mixture (default: 0.20).")
    parser.add_argument("--exp3-eta", type=float, default=0.05,
                        help="EXP3 log-weight learning rate (default: 0.05).")
    parser.add_argument("--dpp-parent-portfolio", action="store_true",
                        help="Select four exchangeable measured parents with one quality-weighted "
                             "Hamming-DPP objective and apply a shared distance-1--2 edit rule.")
    parser.add_argument("--exchangeable-epsilon-portfolio", action="store_true",
                        help="Use four label-exchangeable stratified epsilon-greedy parents with "
                             "one shared randomized distance/class edit kernel.")
    parser.add_argument("--exchangeable-bounded-portfolio", action="store_true",
                        help="Use four label-exchangeable epsilon-greedy parents with one shared "
                             "parent-distance-one-to-two edit kernel.")
    parser.add_argument("--iid-joint-epsilon-portfolio", action="store_true",
                        help="Draw every adaptive LLM candidate independently from one joint "
                             "epsilon-greedy parent, topology, and chemistry policy.")
    parser.add_argument("--topology-thompson-portfolio", action="store_true",
                        help="Use one epsilon-greedy parent law and one Beta-Bernoulli Thompson "
                             "distribution over legal edit-set topologies for every candidate.")
    parser.add_argument("--topology-thompson-ess-portfolio", action="store_true",
                        help="Use U49 ESS/diversity parents and one shared Beta-Bernoulli "
                             "Thompson distribution over feasible edit-set topologies.")
    parser.add_argument("--tempered-diversity-portfolio", action="store_true",
                        help="Use one reward-temperature/diversity epsilon parent mixture and "
                             "one uniform-feasible topology/distance edit kernel.")
    parser.add_argument("--ess-tempered-diversity-portfolio", action="store_true",
                        help="Use ESS-calibrated reward/diversity parent sampling with the "
                             "same uniform-feasible topology/distance edit kernel.")
    parser.add_argument("--reserved-ess-portfolio", action="store_true",
                        help="Use ESS-calibrated parent/edit sampling with one protected "
                             "legal fallback reservation per adaptive slot.")
    parser.add_argument("--reward-gated-diversity-portfolio", action="store_true",
                        help="Restrict diversity-frontier exploration to an adaptive "
                             "top-reward set while preserving U49 edits and reservations.")
    parser.add_argument("--three-objective-diversity-portfolio", action="store_true",
                        help="Explore a reward/coverage/diversity Pareto frontier while "
                             "preserving U49 exploitation, edits, and reservations.")
    parser.add_argument("--joint-ess-edit-portfolio", action="store_true",
                        help="Use one joint ESS/diversity parent and feasibility-derived "
                             "local/new-position edit distribution for every candidate.")
    parser.add_argument("--shared-new-position-portfolio", action="store_true",
                        help="Use ESS/diversity parent sampling and one shared legal "
                             "new-position edit contract for every candidate.")
    parser.add_argument("--lineage-momentum-portfolio", action="store_true",
                        help="Use lineage-momentum ESS exploitation with the shared "
                             "legal new-position edit contract.")
    parser.add_argument("--isotonic-headroom-portfolio", action="store_true",
                        help="Use isotonic expected-child ESS exploitation with the shared "
                             "legal new-position edit contract.")
    parser.add_argument("--incumbent-exceedance-portfolio", action="store_true",
                        help="Use incumbent-exceedance ESS exploitation with the shared "
                             "legal new-position edit contract.")
    parser.add_argument("--empirical-ei-portfolio", action="store_true",
                        help="Use empirical expected-improvement ESS exploitation with the "
                             "shared legal new-position edit contract.")
    parser.add_argument("--lexicographic-exceedance-portfolio", action="store_true",
                        help="Use maximum record-probability exploitation with reward-ESS "
                             "tie resolution and the shared new-position edit contract.")
    parser.add_argument("--geometry-conditioned-portfolio", action="store_true",
                        help="Use exact U56 parent draws and one mutation-geometry and "
                             "acquisition-mode conditioned edit contract.")
    parser.add_argument("--no-parent-exploration-portfolio", action="store_true",
                        help="Use U60 with parent exploration probability fixed to zero.")
    parser.add_argument("--soft-pareto-geometry-portfolio", action="store_true",
                        help="Use U60 edits with reward/coverage/diversity Pareto exploration.")
    parser.add_argument("--topology-semantic-prompt-portfolio", action="store_true",
                        help="Use U60 with one shared instruction defining edit topologies.")
    parser.add_argument("--median-maxmin-geometry-portfolio", action="store_true",
                        help="Use U60 edits with median-gated max-min Hamming exploration.")
    parser.add_argument("--quartile-maxmin-geometry-portfolio", action="store_true",
                        help="Use U60 edits with lower-quartile-gated max-min Hamming exploration.")
    parser.add_argument("--ess-exploit-geometry-portfolio", action="store_true",
                        help="Use U60 exploration/edits with ESS-four reward exploitation.")
    parser.add_argument("--mode-conditioned-max-geometry-portfolio", action="store_true",
                        help="Use U60 parents and refine exploit parents whenever the "
                             "mutation-count maximum is reached.")
    parser.add_argument("--single-residue-refinement-portfolio", action="store_true",
                        help="Use U60 decisions with exact distance-one refinement.")
    parser.add_argument("--active-topology-instruction-portfolio", action="store_true",
                        help="Use U60 decisions with only the active topology clause.")
    parser.add_argument("--joint-action-beta-ucb-portfolio", action="store_true",
                        help="Select every adaptive parent/action token with one local "
                             "Beta-UCB acquisition.")
    parser.add_argument("--task-calibrated-stratified", action="store_true",
                        help="Use the preregistered U102 incumbent-core F/R/D policy.")
    parser.add_argument("--task-relocation-share", type=float, default=None,
                        help="Task-level relocation share for U102 reward-weighted capacity.")
    parser.add_argument("--continuous-stagnation-tempering", action="store_true",
                        help="Use U103 continuous strict-record ESS tempering for all "
                             "task-calibrated F/R parent draws.")
    parser.add_argument("--protected-core-residual-tempering", action="store_true",
                        help="Protect one incumbent F and R draw, then use the U104 "
                             "tempered law only for residual same-action capacity.")
    parser.add_argument("--stagnation-ess-min", type=float, default=1.1,
                        help="U103 target ESS immediately after a strict record.")
    parser.add_argument("--stagnation-ess-max", type=float, default=2.5,
                        help="U103 asymptotic target ESS under stagnation.")
    parser.add_argument("--stagnation-ess-scale", type=float, default=3.0,
                        help="U103 exponential stagnation scale in completed rounds.")
    parser.add_argument("--task-diverse-visit-weight", type=float, default=0.35,
                        help="Visit coefficient for task-calibrated diverse relocation.")
    parser.add_argument("--task-diverse-position-weight", type=float, default=0.20,
                        help="Position-novelty coefficient for task-calibrated diverse relocation.")
    parser.add_argument("--dynamic-three-branch-portfolio", action="store_true",
                        help="Sample adaptive refinement/relocation strategies from one "
                             "quality-updated categorical policy.")
    parser.add_argument("--annealed-core-bridge", action="store_true",
                        help="Use the preregistered U101 annealed F/R/D/A policy.")
    parser.add_argument("--fixed-three-branch-coverage", action="store_true",
                        help="Ablate dynamic allocation by fixing U87 branch counts to 2:1:1.")
    parser.add_argument("--covered-residual-three-branch-allocation", action="store_true",
                        help="Guarantee one token per branch and sample only residual capacity.")
    parser.add_argument("--refinement-stagnation-three-branch-controller",
                        action="store_true",
                        help="Give the residual adaptive token to refinement until four "
                             "post-record refinement failures, then give it to elite relocation.")
    parser.add_argument("--three-branch-counts", type=_parse_three_branch_counts,
                        default=None, metavar="R,L,D",
                        help="Covered static counts for refine, reward-relocate, and "
                             "diverse-relocate; must be positive and sum to four.")
    parser.add_argument("--ess2-three-branch-parents", action="store_true",
                        help="Ablate reward-parent concentration by using target ESS two.")
    parser.add_argument("--action-conditional-parent-reuse", action="store_true",
                        help="Allow one parent to receive different three-branch actions.")
    parser.add_argument("--soft-three-branch-edits", action="store_true",
                        help="Use U3-like soft topology preferences with hard branch distance "
                             "and legality bounds.")
    parser.add_argument("--esm2-diverse-parent", action="store_true",
                        help="Replace only the fixed-coverage diverse branch's position "
                             "novelty with frozen mutation-local ESM2 novelty.")
    parser.add_argument("--action-exceedance-reward-parents", action="store_true",
                        help="Reweight fixed-coverage ESS-four reward parents with a "
                             "Beta-smoothed, action-specific probability of exceeding "
                             "the current incumbent.")
    parser.add_argument("--randomized-u3-order", action="store_true",
                        help="Preserve U3's four complete ordinary proposal specifications but "
                             "present them in a deterministic randomized order each round.")
    parser.add_argument("--factorial-parent-edit-portfolio", action="store_true",
                        help="Cross U3's incumbent/frontier parent strata with refinement and "
                             "relocation actions in a canonical 2-by-2 batch.")
    parser.add_argument("--u3-parent-bounded-edit", action="store_true",
                        help="Keep U3 parent/class/anchor assignments but give all four LLM "
                             "proposals one shared parent-distance-one-to-two edit rule.")
    parser.add_argument("--u3-soft-depth-balance", action="store_true",
                        help="Keep U3 parents and one legal distance-one-to-two edit rule while "
                             "randomly assigning two soft depth-one and two soft depth-two targets.")
    parser.add_argument("--u3-soft-topology-balance", action="store_true",
                        help="Keep U3 parents and one bounded edit rule while randomly assigning "
                             "two soft same-site and two soft relocation targets.")
    parser.add_argument("--u3-hard-relocation-balance", action="store_true",
                        help="Keep U3 parents and randomly assign two proposals per batch a hard "
                             "one-for-one relocation contract within parent distance two.")
    parser.add_argument("--explicit-edit-contracts", action="store_true",
                        help="Require same-site residue substitutions in slots 1--2 and exact "
                             "one-for-one position relocations in slots 3--4.")
    parser.add_argument("--council-select", action="store_true",
                        help="Reward-aware constrained council: generate two legal options for each "
                             "LLM MCTS slot, expose historical rewards to the debate, and let the "
                             "Judge select one option per slot before the five-query reward batch.")
    parser.add_argument("--direct-reward-memory", action="store_true",
                        help="Skip reward-blind Defender/Attacker/Judge/Summarizer calls. Commit the "
                             "validated search portfolio directly, then update EK from proposal "
                             "rationales and the observed reward batch.")
    parser.add_argument("--reward-aware-revision", action="store_true",
                        help="Expose the same paid historical reward and additive-surrogate context "
                             "to all debate roles, then let the Judge directly revise each current "
                             "candidate subject to its original MCTS slot constraints.")
    parser.add_argument("--reward-aware-advisory", action="store_true",
                        help="Expose the same paid historical reward and additive-surrogate context "
                             "as reward-aware revision, but keep the validated proposer portfolio "
                             "unchanged; the Judge is advisory and affects only the next-round EK.")
    parser.add_argument("--judge-revision-min-history", type=int, default=15,
                        help="Minimum number of paid archive rows before Judge-authored mutation "
                             "revisions can replace proposer candidates (default: 15).")
    parser.add_argument("--local-position-widening", action="store_true",
                        help="Constrain the best-root counterfactual to an under-visited position "
                             "within +/-16 residues of the current parent motif.")
    parser.add_argument("--prior-anchor-widening", action="store_true",
                        help="Assign the best-root counterfactual one least-visited position parsed "
                             "from the supplied good-example prior.")
    parser.add_argument("--prior-anchor-warmup", action="store_true",
                        help="Assign the counterfactual an unvisited good-example position until "
                             "every supplied prior anchor has been scored once, then release it "
                             "back to unconstrained counterfactual exploration.")
    parser.add_argument("--prior-anchor-exact-targets", action="store_true",
                        help="At an unvisited prior anchor, require the target amino acid from "
                             "the supplied good example.")
    parser.add_argument("--slot2-count-expansion", action="store_true",
                        help="When slot 2 is below the mutation-count maximum, retain its parent "
                             "and add exactly one new mutation.")
    # --- in-context demonstration knobs (TF-GRPO / CAI proposer) ---
    parser.add_argument("--n-demos", type=int, default=None,
                        help="Number of best_so_far demonstrations shown to the proposer (default 3).")
    parser.add_argument("--demo-rationale", action="store_true",
                        help="Include each demonstration's rationale in best_so_far (default off).")
    parser.add_argument("--no-demos", action="store_true",
                        help="ABLATION: drop the top5/bottom5 demonstrations from the proposer prompt; "
                             "the proposer then relies ONLY on experiential_knowledge (Cai) / lessons (original).")
    parser.add_argument("--shuffle-demos", action="store_true",
                        help="ABLATION-2: keep the top5/bottom5 demo FORMAT identical (same buckets, sizes, "
                             "mutation sets and multiset of score labels) but randomly re-pair each design with "
                             "a (round, score) label and re-bucket by the shuffled score — destroying the "
                             "good/bad signal while preserving structure. Seeded, so reproducible + resume-safe. "
                             "Requires the Cai pipeline; mutually exclusive with --no-demos.")
    parser.add_argument("--ek-max", type=int, default=None,
                        help="Max entries in the experiential-knowledge library (default 8).")
    parser.add_argument("--ek-edit-patch", action="store_true",
                        help="Update stable-ID EK entries with localized add/replace/delete operations "
                             "instead of asking the Library Editor to rewrite the full library.")
    parser.add_argument("--disable-experiential-knowledge", action="store_true",
                        help="ABLATION: keep experiential knowledge empty and skip the Library "
                             "Editor while preserving debate and measured history.")
    parser.add_argument("--deterministic-debate-summaries", action="store_true",
                        help="Replace five reward-blind Summarizer LLM calls with deterministic, "
                             "bounded extraction of proposer and debate evidence for the EK editor.")
    parser.add_argument("--skip-advisory-judge", action="store_true",
                        help="Ablate the rank-only Judge in reward-aware advisory MCTS; Defender and "
                             "Attacker evidence still reaches the reward-grounded EK editor.")
    parser.add_argument("--skip-advisory-debate", action="store_true",
                        help="Ablate Defender, Attacker, rebuttal, and Judge in reward-aware advisory "
                             "MCTS; proposer rationale and observed reward still reach the EK editor.")
    parser.add_argument("--skip-advisory-rebuttal", action="store_true",
                        help="Ablate only the Defender rebuttal in reward-aware advisory MCTS; "
                             "Defender opening and Attacker evidence still reach the EK editor.")
    parser.add_argument("--single-balanced-critic", action="store_true",
                        help="Replace Defender, Attacker, rebuttal, and Judge with one uniform, "
                             "reward-blind balanced Critic call per round.")
    parser.add_argument("--direct-critic-memory", action="store_true",
                        help="Pass native structured Critic evidence directly to the EK editor "
                             "without the compressed debate-summary adapter.")
    parser.add_argument("--advisory-debate-warmup-rounds", type=int, default=0,
                        help="With --skip-advisory-debate, retain Defender, Attacker, and rebuttal "
                             "for this many initial rounds before switching to proposal-only evidence.")
    # --- LLM beam search knobs ---
    parser.add_argument("--llm-beam", action="store_true",
                        help="Beam search: proposer EXTENDS the top-B designs (carry mutations "
                             "forward + add/swap) instead of proposing fresh sets from WT.")
    parser.add_argument("--beam-size", type=int, default=None,
                        help="Beam width = #top designs shown as parents in --llm-beam (default 5).")
    parser.add_argument("--beam-max-mut", type=int, default=None,
                        help="Max mutations a beam design may grow to (default 10).")
    # parse_known_args so the script still imports cleanly under Jupyter/nbconvert.
    args, _ = parser.parse_known_args()
    if args.annealed_core_bridge and any((
            args.task_calibrated_stratified,
            args.dynamic_three_branch_portfolio,
            args.fixed_three_branch_coverage,
            args.covered_residual_three_branch_allocation,
            args.refinement_stagnation_three_branch_controller,
            args.three_branch_counts is not None,
            args.ess2_three_branch_parents,
            args.action_conditional_parent_reuse,
            args.soft_three_branch_edits,
            args.esm2_diverse_parent,
            args.action_exceedance_reward_parents,
            args.randomized_u3_order,
            args.factorial_parent_edit_portfolio,
            args.u3_parent_bounded_edit,
            args.u3_soft_depth_balance,
            args.u3_soft_topology_balance,
            args.u3_hard_relocation_balance,
    )):
        parser.error("--annealed-core-bridge excludes older proposal-policy flags")
    if args.task_calibrated_stratified and any((
            args.dynamic_three_branch_portfolio,
            args.randomized_u3_order,
            args.factorial_parent_edit_portfolio,
    )):
        parser.error("--task-calibrated-stratified excludes other proposal-policy modes")
    if args.task_calibrated_stratified and args.task_relocation_share is None:
        parser.error("--task-calibrated-stratified requires --task-relocation-share")
    if (args.task_relocation_share is not None
            and not args.task_calibrated_stratified):
        parser.error("--task-relocation-share requires --task-calibrated-stratified")
    if (args.task_relocation_share is not None
            and not 0.0 < args.task_relocation_share < 1.0):
        parser.error("--task-relocation-share must lie strictly between zero and one")
    if args.continuous_stagnation_tempering and not args.task_calibrated_stratified:
        parser.error("--continuous-stagnation-tempering requires "
                     "--task-calibrated-stratified")
    if (args.protected_core_residual_tempering
            and not args.continuous_stagnation_tempering):
        parser.error("--protected-core-residual-tempering requires "
                     "--continuous-stagnation-tempering")
    if not 1.0 <= args.stagnation_ess_min <= args.stagnation_ess_max:
        parser.error("stagnation ESS bounds must satisfy 1 <= min <= max")
    if args.stagnation_ess_scale <= 0.0:
        parser.error("--stagnation-ess-scale must be positive")
    if min(args.task_diverse_visit_weight,
           args.task_diverse_position_weight) < 0.0:
        parser.error("task-calibrated diverse weights must be nonnegative")
    if args.hierarchical_thompson and args.hierarchical_ucb:
        parser.error("choose only one hierarchical acquisition policy")
    if args.fixed_three_branch_coverage and not args.dynamic_three_branch_portfolio:
        parser.error("--fixed-three-branch-coverage requires --dynamic-three-branch-portfolio")
    if (args.covered_residual_three_branch_allocation and
            not args.dynamic_three_branch_portfolio):
        parser.error("--covered-residual-three-branch-allocation requires "
                     "--dynamic-three-branch-portfolio")
    if (args.refinement_stagnation_three_branch_controller and
            not args.dynamic_three_branch_portfolio):
        parser.error("--refinement-stagnation-three-branch-controller requires "
                     "--dynamic-three-branch-portfolio")
    if args.three_branch_counts is not None and not args.dynamic_three_branch_portfolio:
        parser.error("--three-branch-counts requires --dynamic-three-branch-portfolio")
    if sum((
            bool(args.fixed_three_branch_coverage),
            bool(args.covered_residual_three_branch_allocation),
            bool(args.refinement_stagnation_three_branch_controller),
            args.three_branch_counts is not None,
    )) > 1:
        parser.error("choose only one explicit three-branch allocation mode")
    if args.ess2_three_branch_parents and not (
            args.dynamic_three_branch_portfolio and args.fixed_three_branch_coverage):
        parser.error("--ess2-three-branch-parents requires fixed three-branch coverage")
    if args.action_conditional_parent_reuse and not (
            args.dynamic_three_branch_portfolio and (
                args.fixed_three_branch_coverage
                or args.refinement_stagnation_three_branch_controller
                or args.three_branch_counts is not None
            )):
        parser.error("--action-conditional-parent-reuse requires an explicit "
                     "three-branch allocation")
    if (args.refinement_stagnation_three_branch_controller
            and not args.action_conditional_parent_reuse):
        parser.error("--refinement-stagnation-three-branch-controller requires "
                     "--action-conditional-parent-reuse")
    if (args.three_branch_counts is not None
            and not args.action_conditional_parent_reuse):
        parser.error("--three-branch-counts requires "
                     "--action-conditional-parent-reuse")
    if args.soft_three_branch_edits and not (
            args.dynamic_three_branch_portfolio and args.fixed_three_branch_coverage):
        parser.error("--soft-three-branch-edits requires fixed three-branch coverage")
    if args.esm2_diverse_parent and not (
            args.dynamic_three_branch_portfolio and args.fixed_three_branch_coverage):
        parser.error("--esm2-diverse-parent requires fixed three-branch coverage")
    if args.action_exceedance_reward_parents and not (
            args.dynamic_three_branch_portfolio
            and args.fixed_three_branch_coverage
            and args.action_conditional_parent_reuse):
        parser.error("--action-exceedance-reward-parents requires fixed three-branch "
                     "coverage with action-conditional parent reuse")
    if args.action_exceedance_reward_parents and (
            args.ess2_three_branch_parents
            or args.soft_three_branch_edits
            or args.esm2_diverse_parent):
        parser.error("--action-exceedance-reward-parents is the source-locked U97 "
                     "intervention and excludes ESS2, soft edits, and ESM2 diversity")
    if args.hierarchical_coarse_classes and not args.hierarchical_ucb:
        parser.error("--hierarchical-coarse-classes requires --hierarchical-ucb")
    if args.hierarchical_posterior_residue and not (
            args.hierarchical_ucb and args.hierarchical_coarse_classes):
        parser.error("--hierarchical-posterior-residue requires coarse hierarchical UCB")
    if args.hierarchical_five_exchangeable and not (
            args.hierarchical_ucb and args.hierarchical_coarse_classes
            and args.hierarchical_posterior_residue):
        parser.error("--hierarchical-five-exchangeable requires the U21 hierarchy")
    if args.hierarchical_five_exchangeable and args.archive_surrogate:
        parser.error("--hierarchical-five-exchangeable excludes --archive-surrogate")
    if args.kernel_options_per_slot < 2:
        parser.error("--kernel-options-per-slot must be at least 2")
    if args.kernel_ucb_beta <= 0:
        parser.error("--kernel-ucb-beta must be positive")
    if args.kernel_ucb_select and (
            args.council_select or args.additive_thompson_select or args.prompt_preserving_ei
            or args.hierarchical_thompson or args.hierarchical_ucb):
        parser.error("--kernel-ucb-select excludes council, additive Thompson, and hierarchy modes")
    if args.additive_thompson_select and (
            args.council_select or args.exp3_proposal_allocation or args.dpp_parent_portfolio
            or args.prompt_preserving_ei or args.hierarchical_thompson or args.hierarchical_ucb):
        parser.error("--additive-thompson-select excludes council, EXP3, DPP, and hierarchy modes")
    if args.prompt_preserving_ei and (
            args.council_select or args.kernel_ucb_select or args.additive_thompson_select
            or args.exp3_proposal_allocation or args.dpp_parent_portfolio
            or args.hierarchical_thompson or args.hierarchical_ucb):
        parser.error("--prompt-preserving-ei excludes other acquisition and allocation modes")
    if not 0 < args.exp3_gamma < 1:
        parser.error("--exp3-gamma must lie strictly between zero and one")
    if args.exp3_eta <= 0:
        parser.error("--exp3-eta must be positive")
    if args.exp3_proposal_allocation and (
            args.council_select or args.kernel_ucb_select or args.additive_thompson_select
            or args.prompt_preserving_ei
            or args.hierarchical_thompson or args.hierarchical_ucb):
        parser.error("--exp3-proposal-allocation excludes council, kernel, and hierarchy modes")
    if args.dpp_parent_portfolio and (
            args.council_select or args.kernel_ucb_select or args.additive_thompson_select
            or args.prompt_preserving_ei
            or args.exp3_proposal_allocation
            or args.hierarchical_thompson or args.hierarchical_ucb):
        parser.error("--dpp-parent-portfolio excludes council, kernel, EXP3, and hierarchy modes")
    if (args.exchangeable_epsilon_portfolio or args.exchangeable_bounded_portfolio
            or args.iid_joint_epsilon_portfolio
            or args.topology_thompson_portfolio
            or args.topology_thompson_ess_portfolio
            or args.tempered_diversity_portfolio
            or args.ess_tempered_diversity_portfolio
            or args.reserved_ess_portfolio
            or args.reward_gated_diversity_portfolio
            or args.three_objective_diversity_portfolio
            or args.joint_ess_edit_portfolio
            or args.shared_new_position_portfolio
            or args.lineage_momentum_portfolio
            or args.isotonic_headroom_portfolio
            or args.incumbent_exceedance_portfolio
            or args.empirical_ei_portfolio
            or args.lexicographic_exceedance_portfolio
            or args.geometry_conditioned_portfolio
            or args.no_parent_exploration_portfolio
            or args.soft_pareto_geometry_portfolio
            or args.topology_semantic_prompt_portfolio
            or args.median_maxmin_geometry_portfolio
            or args.quartile_maxmin_geometry_portfolio
            or args.ess_exploit_geometry_portfolio
            or args.mode_conditioned_max_geometry_portfolio
            or args.single_residue_refinement_portfolio
            or args.active_topology_instruction_portfolio
            or args.joint_action_beta_ucb_portfolio
            or args.dynamic_three_branch_portfolio
            or args.annealed_core_bridge) and (
            args.council_select or args.kernel_ucb_select or args.additive_thompson_select
            or args.prompt_preserving_ei or args.exp3_proposal_allocation
            or args.dpp_parent_portfolio or args.hierarchical_thompson
            or args.hierarchical_ucb):
        parser.error("exchangeable portfolios exclude other acquisition modes")
    if sum((args.exchangeable_epsilon_portfolio,
            args.exchangeable_bounded_portfolio,
            args.iid_joint_epsilon_portfolio,
            args.topology_thompson_portfolio,
            args.topology_thompson_ess_portfolio,
            args.tempered_diversity_portfolio,
            args.ess_tempered_diversity_portfolio,
            args.reserved_ess_portfolio,
            args.reward_gated_diversity_portfolio,
            args.three_objective_diversity_portfolio,
            args.joint_ess_edit_portfolio,
            args.shared_new_position_portfolio,
            args.lineage_momentum_portfolio,
            args.isotonic_headroom_portfolio,
            args.incumbent_exceedance_portfolio,
            args.empirical_ei_portfolio,
            args.lexicographic_exceedance_portfolio,
            args.geometry_conditioned_portfolio,
            args.no_parent_exploration_portfolio,
            args.soft_pareto_geometry_portfolio,
            args.topology_semantic_prompt_portfolio,
            args.median_maxmin_geometry_portfolio,
            args.quartile_maxmin_geometry_portfolio,
            args.ess_exploit_geometry_portfolio,
            args.mode_conditioned_max_geometry_portfolio,
            args.single_residue_refinement_portfolio,
            args.active_topology_instruction_portfolio,
            args.joint_action_beta_ucb_portfolio,
            args.dynamic_three_branch_portfolio,
            args.annealed_core_bridge)) > 1:
        parser.error("choose only one exchangeable portfolio")
    if args.u3_parent_bounded_edit and (
            args.exchangeable_epsilon_portfolio or args.exchangeable_bounded_portfolio
            or args.iid_joint_epsilon_portfolio or args.topology_thompson_portfolio
            or args.topology_thompson_ess_portfolio
            or args.tempered_diversity_portfolio
            or args.ess_tempered_diversity_portfolio
            or args.reserved_ess_portfolio
            or args.reward_gated_diversity_portfolio
            or args.three_objective_diversity_portfolio
            or args.joint_ess_edit_portfolio
            or args.shared_new_position_portfolio
            or args.lineage_momentum_portfolio
            or args.isotonic_headroom_portfolio
            or args.incumbent_exceedance_portfolio
            or args.empirical_ei_portfolio
            or args.lexicographic_exceedance_portfolio
            or args.geometry_conditioned_portfolio
            or args.no_parent_exploration_portfolio
            or args.soft_pareto_geometry_portfolio
            or args.topology_semantic_prompt_portfolio
            or args.median_maxmin_geometry_portfolio
            or args.quartile_maxmin_geometry_portfolio
            or args.ess_exploit_geometry_portfolio
            or args.mode_conditioned_max_geometry_portfolio
            or args.single_residue_refinement_portfolio
            or args.active_topology_instruction_portfolio
            or args.joint_action_beta_ucb_portfolio
            or args.dynamic_three_branch_portfolio):
        parser.error("--u3-parent-bounded-edit excludes exchangeable portfolio modes")
    if args.u3_soft_depth_balance and (
            args.exchangeable_epsilon_portfolio or args.exchangeable_bounded_portfolio
            or args.iid_joint_epsilon_portfolio or args.topology_thompson_portfolio
            or args.topology_thompson_ess_portfolio
            or args.tempered_diversity_portfolio
            or args.ess_tempered_diversity_portfolio
            or args.reserved_ess_portfolio or args.reward_gated_diversity_portfolio
            or args.three_objective_diversity_portfolio
            or args.joint_ess_edit_portfolio
            or args.shared_new_position_portfolio
            or args.lineage_momentum_portfolio
            or args.isotonic_headroom_portfolio
            or args.incumbent_exceedance_portfolio
            or args.empirical_ei_portfolio
            or args.lexicographic_exceedance_portfolio
            or args.geometry_conditioned_portfolio
            or args.no_parent_exploration_portfolio
            or args.soft_pareto_geometry_portfolio
            or args.topology_semantic_prompt_portfolio
            or args.median_maxmin_geometry_portfolio
            or args.quartile_maxmin_geometry_portfolio
            or args.ess_exploit_geometry_portfolio
            or args.mode_conditioned_max_geometry_portfolio
            or args.single_residue_refinement_portfolio
            or args.active_topology_instruction_portfolio
            or args.joint_action_beta_ucb_portfolio
            or args.dynamic_three_branch_portfolio
            or args.u3_parent_bounded_edit):
        parser.error("--u3-soft-depth-balance excludes other bounded portfolio modes")
    if args.u3_soft_topology_balance and (
            args.exchangeable_epsilon_portfolio or args.exchangeable_bounded_portfolio
            or args.iid_joint_epsilon_portfolio or args.topology_thompson_portfolio
            or args.topology_thompson_ess_portfolio
            or args.tempered_diversity_portfolio
            or args.ess_tempered_diversity_portfolio
            or args.reserved_ess_portfolio or args.reward_gated_diversity_portfolio
            or args.three_objective_diversity_portfolio
            or args.joint_ess_edit_portfolio
            or args.shared_new_position_portfolio
            or args.lineage_momentum_portfolio
            or args.isotonic_headroom_portfolio
            or args.incumbent_exceedance_portfolio
            or args.empirical_ei_portfolio
            or args.lexicographic_exceedance_portfolio
            or args.geometry_conditioned_portfolio
            or args.no_parent_exploration_portfolio
            or args.soft_pareto_geometry_portfolio
            or args.topology_semantic_prompt_portfolio
            or args.median_maxmin_geometry_portfolio
            or args.quartile_maxmin_geometry_portfolio
            or args.ess_exploit_geometry_portfolio
            or args.mode_conditioned_max_geometry_portfolio
            or args.single_residue_refinement_portfolio
            or args.active_topology_instruction_portfolio
            or args.joint_action_beta_ucb_portfolio
            or args.dynamic_three_branch_portfolio
            or args.u3_parent_bounded_edit
            or args.u3_soft_depth_balance):
        parser.error("--u3-soft-topology-balance excludes other bounded portfolio modes")
    if args.u3_hard_relocation_balance and (
            args.exchangeable_epsilon_portfolio or args.exchangeable_bounded_portfolio
            or args.iid_joint_epsilon_portfolio or args.topology_thompson_portfolio
            or args.topology_thompson_ess_portfolio
            or args.tempered_diversity_portfolio
            or args.ess_tempered_diversity_portfolio
            or args.reserved_ess_portfolio or args.reward_gated_diversity_portfolio
            or args.three_objective_diversity_portfolio
            or args.joint_ess_edit_portfolio
            or args.shared_new_position_portfolio
            or args.lineage_momentum_portfolio
            or args.isotonic_headroom_portfolio
            or args.incumbent_exceedance_portfolio
            or args.empirical_ei_portfolio
            or args.lexicographic_exceedance_portfolio
            or args.geometry_conditioned_portfolio
            or args.no_parent_exploration_portfolio
            or args.soft_pareto_geometry_portfolio
            or args.topology_semantic_prompt_portfolio
            or args.median_maxmin_geometry_portfolio
            or args.quartile_maxmin_geometry_portfolio
            or args.ess_exploit_geometry_portfolio
            or args.mode_conditioned_max_geometry_portfolio
            or args.single_residue_refinement_portfolio
            or args.active_topology_instruction_portfolio
            or args.joint_action_beta_ucb_portfolio
            or args.dynamic_three_branch_portfolio
            or args.u3_parent_bounded_edit
            or args.u3_soft_depth_balance
            or args.u3_soft_topology_balance):
        parser.error("--u3-hard-relocation-balance excludes other bounded portfolio modes")
    return args


_ARGS = _parse_args()

PROTEIN = _ARGS.protein
USE_CAI_PIPELINE = _ARGS.use_cai

CONFIG = PROTEIN_CONFIGS[PROTEIN]
WT = CONFIG["wt"]
PROTECTED_POSITIONS = CONFIG["protected_positions"]
RESULTS_DIR = _ARGS.results_dir or (CONFIG["results_subdir"] + ("_cai" if USE_CAI_PIPELINE else ""))
os.makedirs(RESULTS_DIR, exist_ok=True)


def numbered_seq(seq: str, per_line: int = 10) -> str:
    triples = [f"{i:>3}{aa}" for i, aa in enumerate(seq, 1)]
    lines = [" ".join(triples[i:i + per_line]) for i in range(0, len(triples), per_line)]
    return "\n".join(lines)


# ------------------ DEBATE + REFLEXION CONFIG ------------------------
#
# FAIRNESS PRINCIPLE: reward MLP queried ONCE per round, at end, only for the final 5 designs.
# The debate is fully LLM-internal — Defender/Attacker/Judge see NO ESM/BLOSUM/novelty.
#
# Per-round budget: 7 LLM calls + 1 MLP call.

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
LLM_PROVIDER = "openrouter" if _ARGS.openrouter_model else "openai"
llm_client = create_client(LLM_PROVIDER, REPO_ROOT)
WT_MAP = numbered_seq(WT, per_line=10)
N_ROUNDS = _ARGS.n_rounds if _ARGS.n_rounds is not None else 5
N_DESIGNS_PER_ROUND = _ARGS.n_designs if _ARGS.n_designs is not None else 5
N_MUTATIONS_PER_DESIGN = _ARGS.n_mutations if _ARGS.n_mutations is not None else 5
# Per-design mutation-count range. Defaults to EXACTLY N_MUTATIONS_PER_DESIGN (back-compat);
# pass --min-mutations/--max-mutations for a variable range (e.g. 3-8 mutations per design).
MIN_MUT = _ARGS.min_mutations if _ARGS.min_mutations is not None else N_MUTATIONS_PER_DESIGN
MAX_MUT = _ARGS.max_mutations if _ARGS.max_mutations is not None else N_MUTATIONS_PER_DESIGN
MUT_COUNT_PHRASE = f"exactly {MIN_MUT}" if MIN_MUT == MAX_MUT else f"between {MIN_MUT} and {MAX_MUT}"
MAX_RETRIES = 5

# ---- Cai-style two-stage pipeline (Training-Free GRPO) toggle ----
# When True: per-round flow becomes
#   debate -> Stage 1 (per-design reward-blind summary) -> Stage 2 (library editor rewrites EK)
#   Proposer next round sees compressed context: top-3 best + EK list + avoid-list.
# When False: original path (Reflector accumulates lessons).
EK_MAX_ENTRIES   = _ARGS.ek_max if _ARGS.ek_max is not None else 8   # bounded rolling library size
DISABLE_EXPERIENTIAL_KNOWLEDGE = _ARGS.disable_experiential_knowledge

# ---- in-context demonstration + LLM beam-search knobs (autoresearch) ----
N_DEMOS        = _ARGS.n_demos if _ARGS.n_demos is not None else 3   # best_so_far demos shown to proposer
DEMO_RATIONALE = _ARGS.demo_rationale                               # include rationale in those demos
NO_DEMOS       = _ARGS.no_demos                                     # ablation: hide top5/bottom5 demos from proposer
SHUFFLE_DEMOS  = _ARGS.shuffle_demos                                # ablation-2: scramble demo (round,score) labels
if SHUFFLE_DEMOS and NO_DEMOS:
    raise SystemExit("--shuffle-demos and --no-demos are mutually exclusive (there is nothing to shuffle "
                     "once the demonstrations are removed).")
if SHUFFLE_DEMOS and not USE_CAI_PIPELINE:
    raise SystemExit("--shuffle-demos requires the Cai pipeline (default; do not pass --no-use-cai). The "
                     "original path also shows each demo's judge verdict/rationale text, which would leak the "
                     "design's true quality and make the label shuffle unclean.")
LLM_BEAM       = _ARGS.llm_beam                                     # proposer extends top-B instead of fresh-from-WT
BEAM_SIZE      = _ARGS.beam_size if _ARGS.beam_size is not None else 5
BEAM_MAX_MUT   = _ARGS.beam_max_mut if _ARGS.beam_max_mut is not None else 10
SEARCH_MODE    = _ARGS.search_mode
ESM_AUDIT      = _ARGS.esm_audit
COUNCIL_SELECT = _ARGS.council_select
KERNEL_UCB_SELECT = _ARGS.kernel_ucb_select
KERNEL_OPTIONS_PER_SLOT = _ARGS.kernel_options_per_slot
KERNEL_UCB_BETA = _ARGS.kernel_ucb_beta
ADDITIVE_THOMPSON_SELECT = _ARGS.additive_thompson_select
PROMPT_PRESERVING_EI = _ARGS.prompt_preserving_ei
ARCHIVE_BAYESIAN_EI = _ARGS.archive_bayesian_ei
EXP3_PROPOSAL_ALLOCATION = _ARGS.exp3_proposal_allocation
EXP3_GAMMA = _ARGS.exp3_gamma
EXP3_ETA = _ARGS.exp3_eta
DPP_PARENT_PORTFOLIO = _ARGS.dpp_parent_portfolio
EXCHANGEABLE_EPSILON_PORTFOLIO = _ARGS.exchangeable_epsilon_portfolio
EXCHANGEABLE_BOUNDED_PORTFOLIO = _ARGS.exchangeable_bounded_portfolio
IID_JOINT_EPSILON_PORTFOLIO = _ARGS.iid_joint_epsilon_portfolio
TOPOLOGY_THOMPSON_PORTFOLIO = _ARGS.topology_thompson_portfolio
TOPOLOGY_THOMPSON_ESS_PORTFOLIO = _ARGS.topology_thompson_ess_portfolio
TEMPERED_DIVERSITY_PORTFOLIO = _ARGS.tempered_diversity_portfolio
ESS_TEMPERED_DIVERSITY_PORTFOLIO = _ARGS.ess_tempered_diversity_portfolio
RESERVED_ESS_PORTFOLIO = _ARGS.reserved_ess_portfolio
REWARD_GATED_DIVERSITY_PORTFOLIO = _ARGS.reward_gated_diversity_portfolio
THREE_OBJECTIVE_DIVERSITY_PORTFOLIO = _ARGS.three_objective_diversity_portfolio
JOINT_ESS_EDIT_PORTFOLIO = _ARGS.joint_ess_edit_portfolio
SHARED_NEW_POSITION_PORTFOLIO = _ARGS.shared_new_position_portfolio
LINEAGE_MOMENTUM_PORTFOLIO = _ARGS.lineage_momentum_portfolio
ISOTONIC_HEADROOM_PORTFOLIO = _ARGS.isotonic_headroom_portfolio
INCUMBENT_EXCEEDANCE_PORTFOLIO = _ARGS.incumbent_exceedance_portfolio
EMPIRICAL_EI_PORTFOLIO = _ARGS.empirical_ei_portfolio
LEXICOGRAPHIC_EXCEEDANCE_PORTFOLIO = _ARGS.lexicographic_exceedance_portfolio
GEOMETRY_CONDITIONED_PORTFOLIO = _ARGS.geometry_conditioned_portfolio
NO_PARENT_EXPLORATION_PORTFOLIO = _ARGS.no_parent_exploration_portfolio
SOFT_PARETO_GEOMETRY_PORTFOLIO = _ARGS.soft_pareto_geometry_portfolio
TOPOLOGY_SEMANTIC_PROMPT_PORTFOLIO = _ARGS.topology_semantic_prompt_portfolio
MEDIAN_MAXMIN_GEOMETRY_PORTFOLIO = _ARGS.median_maxmin_geometry_portfolio
QUARTILE_MAXMIN_GEOMETRY_PORTFOLIO = _ARGS.quartile_maxmin_geometry_portfolio
ESS_EXPLOIT_GEOMETRY_PORTFOLIO = _ARGS.ess_exploit_geometry_portfolio
MODE_CONDITIONED_MAX_GEOMETRY_PORTFOLIO = (
    _ARGS.mode_conditioned_max_geometry_portfolio
)
SINGLE_RESIDUE_REFINEMENT_PORTFOLIO = _ARGS.single_residue_refinement_portfolio
ACTIVE_TOPOLOGY_INSTRUCTION_PORTFOLIO = (
    _ARGS.active_topology_instruction_portfolio
)
JOINT_ACTION_BETA_UCB_PORTFOLIO = _ARGS.joint_action_beta_ucb_portfolio
TASK_CALIBRATED_STRATIFIED = _ARGS.task_calibrated_stratified
TASK_RELOCATION_SHARE = _ARGS.task_relocation_share
CONTINUOUS_STAGNATION_TEMPERING = _ARGS.continuous_stagnation_tempering
PROTECTED_CORE_RESIDUAL_TEMPERING = _ARGS.protected_core_residual_tempering
STAGNATION_ESS_MIN = _ARGS.stagnation_ess_min
STAGNATION_ESS_MAX = _ARGS.stagnation_ess_max
STAGNATION_ESS_SCALE = _ARGS.stagnation_ess_scale
TASK_DIVERSE_VISIT_WEIGHT = _ARGS.task_diverse_visit_weight
TASK_DIVERSE_POSITION_WEIGHT = _ARGS.task_diverse_position_weight
DYNAMIC_THREE_BRANCH_PORTFOLIO = _ARGS.dynamic_three_branch_portfolio
ANNEALED_CORE_BRIDGE = _ARGS.annealed_core_bridge
FIXED_THREE_BRANCH_COVERAGE = _ARGS.fixed_three_branch_coverage
COVERED_RESIDUAL_THREE_BRANCH_ALLOCATION = (
    _ARGS.covered_residual_three_branch_allocation
)
REFINEMENT_STAGNATION_THREE_BRANCH_CONTROLLER = (
    _ARGS.refinement_stagnation_three_branch_controller
)
THREE_BRANCH_COUNTS = _ARGS.three_branch_counts
ESS2_THREE_BRANCH_PARENTS = _ARGS.ess2_three_branch_parents
ACTION_CONDITIONAL_PARENT_REUSE = _ARGS.action_conditional_parent_reuse
SOFT_THREE_BRANCH_EDITS = _ARGS.soft_three_branch_edits
ESM2_DIVERSE_PARENT = _ARGS.esm2_diverse_parent
ACTION_EXCEEDANCE_REWARD_PARENTS = _ARGS.action_exceedance_reward_parents
U97_TRACE_FIELDS = (
    "u97_action_exceedance_reward_parents",
    "u97_action",
    "u97_transition_count",
    "u97_neighbor_count",
    "u97_successes",
    "u97_incumbent_gap",
    "u97_exceedance_probability",
    "u97_reward_prior_probability",
    "u97_conditional_reward_prior_probability",
    "u97_raw_utility",
    "u97_power_gamma",
    "u97_pre_exclusion_target_ess",
    "u97_pre_exclusion_achieved_ess",
    "u97_conditional_ess",
    "u97_exceedance_fallback",
    "u97_constant_evidence",
    "u99_refinement_stagnation_controller",
    "u99_controller_state",
    "u99_failed_refinements_since_record",
    "u99_latest_record_round",
    "u99_refinement_failure_threshold",
    "u100_fixed_strategy_counts",
)
U101_TRACE_FIELDS = (
    "u101_phase", "u101_action", "u101_action_ordinal", "u101_component",
    "u101_parent_signature", "u101_parent_probability", "u101_parent_ess",
    "u101_incumbent_gap", "u101_bridge_transition_count",
    "u101_bridge_neighbor_count", "u101_bridge_score", "u101_bridge_fallback",
    "u101_chemistry_class", "u101_requested_topology",
    "u101_realized_topology", "u101_edit_distance", "u101_fallback_status",
    "u101_diverse_reward_weight", "u101_diverse_visit_weight",
    "u101_diverse_position_weight", "u101_diverse_max_candidates",
    "u101_diverse_pool_size",
)
RANDOMIZED_U3_ORDER = _ARGS.randomized_u3_order
FACTORIAL_PARENT_EDIT_PORTFOLIO = _ARGS.factorial_parent_edit_portfolio
U3_PARENT_BOUNDED_EDIT = _ARGS.u3_parent_bounded_edit
U3_SOFT_DEPTH_BALANCE = _ARGS.u3_soft_depth_balance
U3_SOFT_TOPOLOGY_BALANCE = _ARGS.u3_soft_topology_balance
U3_HARD_RELOCATION_BALANCE = _ARGS.u3_hard_relocation_balance
DIRECT_REWARD_MEMORY = _ARGS.direct_reward_memory
REWARD_AWARE_REVISION = _ARGS.reward_aware_revision
REWARD_AWARE_ADVISORY = _ARGS.reward_aware_advisory
JUDGE_REVISION_MIN_HISTORY = _ARGS.judge_revision_min_history
LOCAL_POSITION_WIDENING = _ARGS.local_position_widening
PRIOR_ANCHOR_WIDENING = _ARGS.prior_anchor_widening
PRIOR_ANCHOR_WARMUP = _ARGS.prior_anchor_warmup
PRIOR_ANCHOR_EXACT_TARGETS = _ARGS.prior_anchor_exact_targets
EK_EDIT_PATCH = _ARGS.ek_edit_patch
DETERMINISTIC_DEBATE_SUMMARIES = _ARGS.deterministic_debate_summaries
SKIP_ADVISORY_JUDGE = _ARGS.skip_advisory_judge
SKIP_ADVISORY_DEBATE = _ARGS.skip_advisory_debate
SKIP_ADVISORY_REBUTTAL = _ARGS.skip_advisory_rebuttal
SINGLE_BALANCED_CRITIC = _ARGS.single_balanced_critic
DIRECT_CRITIC_MEMORY = _ARGS.direct_critic_memory
ADVISORY_DEBATE_WARMUP_ROUNDS = _ARGS.advisory_debate_warmup_rounds
PRIOR_ANCHOR_POSITIONS = [
    int(match.group(1))
    for match in re.finditer(r"[A-Z](\d+)[A-Z]", CONFIG.get("good_example", ""))
] if (PRIOR_ANCHOR_WIDENING or PRIOR_ANCHOR_WARMUP) else []
PRIOR_ANCHOR_TARGETS = {
    int(match.group(2)): match.group(3)
    for match in re.finditer(r"([A-Z])(\d+)([A-Z])", CONFIG.get("good_example", ""))
} if PRIOR_ANCHOR_EXACT_TARGETS else {}
if SEARCH_MODE == "mcts" and N_DESIGNS_PER_ROUND != 5:
    raise SystemExit("--search-mode mcts currently requires --n-designs 5 (five fixed search branches).")
if SEARCH_MODE == "mcts" and LLM_BEAM:
    raise SystemExit("--search-mode mcts and --llm-beam are mutually exclusive.")
if _ARGS.adaptive_beam and _ARGS.balanced_portfolio:
    raise SystemExit("--adaptive-beam and --balanced-portfolio are mutually exclusive.")
if _ARGS.archive_surrogate and not _ARGS.balanced_portfolio:
    raise SystemExit("--archive-surrogate requires --balanced-portfolio.")
if _ARGS.archive_cross_root_hybrid and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--archive-cross-root-hybrid requires U3-style balanced MCTS with "
                     "archive surrogate and unified parent acquisition.")
if _ARGS.unrestricted_slot_chemistry and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--unrestricted-slot-chemistry requires U3-style balanced MCTS with "
                     "archive surrogate and unified parent acquisition.")
if COUNCIL_SELECT and not (SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio):
    raise SystemExit("--council-select requires --search-mode mcts --balanced-portfolio.")
if KERNEL_UCB_SELECT and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio and
        _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--kernel-ucb-select requires U3-style balanced MCTS with archive "
                     "surrogate and unified parent acquisition.")
if EXP3_PROPOSAL_ALLOCATION and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio and
        _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--exp3-proposal-allocation requires U3-style balanced MCTS with archive "
                     "surrogate and unified parent acquisition.")
if ADDITIVE_THOMPSON_SELECT and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio and _ARGS.archive_surrogate
        and _ARGS.unified_parent_acquisition):
    raise SystemExit("--additive-thompson-select requires U3-style balanced MCTS with archive "
                     "surrogate and unified parent acquisition.")
if PROMPT_PRESERVING_EI and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio and _ARGS.archive_surrogate
        and _ARGS.unified_parent_acquisition):
    raise SystemExit("--prompt-preserving-ei requires U3-style balanced MCTS with archive "
                     "surrogate and unified parent acquisition.")
if ARCHIVE_BAYESIAN_EI and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio and _ARGS.archive_surrogate
        and _ARGS.unified_parent_acquisition):
    raise SystemExit("--archive-bayesian-ei requires U3-style balanced MCTS with archive "
                     "surrogate and unified parent acquisition.")
if DPP_PARENT_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio and _ARGS.archive_surrogate):
    raise SystemExit("--dpp-parent-portfolio requires balanced MCTS with archive surrogate.")
if EXCHANGEABLE_EPSILON_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--exchangeable-epsilon-portfolio requires U3-style balanced MCTS "
                     "with archive surrogate and unified parent acquisition.")
if EXCHANGEABLE_BOUNDED_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--exchangeable-bounded-portfolio requires U3-style balanced MCTS "
                     "with archive surrogate and unified parent acquisition.")
if IID_JOINT_EPSILON_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--iid-joint-epsilon-portfolio requires U3-style balanced MCTS "
                     "with archive surrogate and unified parent acquisition.")
if TOPOLOGY_THOMPSON_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--topology-thompson-portfolio requires U3-style balanced MCTS "
                     "with archive surrogate and unified parent acquisition.")
if TOPOLOGY_THOMPSON_ESS_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--topology-thompson-ess-portfolio requires U3-style balanced MCTS "
                     "with archive surrogate and unified parent acquisition.")
if TEMPERED_DIVERSITY_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--tempered-diversity-portfolio requires U3-style balanced MCTS "
                     "with archive surrogate and unified parent acquisition.")
if ESS_TEMPERED_DIVERSITY_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--ess-tempered-diversity-portfolio requires U3-style balanced MCTS "
                     "with archive surrogate and unified parent acquisition.")
if RESERVED_ESS_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--reserved-ess-portfolio requires U3-style balanced MCTS "
                     "with archive surrogate and unified parent acquisition.")
if REWARD_GATED_DIVERSITY_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--reward-gated-diversity-portfolio requires U3-style balanced "
                     "MCTS with archive surrogate and unified parent acquisition.")
if THREE_OBJECTIVE_DIVERSITY_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--three-objective-diversity-portfolio requires U3-style balanced "
                     "MCTS with archive surrogate and unified parent acquisition.")
if JOINT_ESS_EDIT_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--joint-ess-edit-portfolio requires U3-style balanced MCTS "
                     "with archive surrogate and unified parent acquisition.")
if SHARED_NEW_POSITION_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--shared-new-position-portfolio requires U3-style balanced MCTS "
                     "with archive surrogate and unified parent acquisition.")
if LINEAGE_MOMENTUM_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--lineage-momentum-portfolio requires U3-style balanced MCTS "
                     "with archive surrogate and unified parent acquisition.")
if ISOTONIC_HEADROOM_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--isotonic-headroom-portfolio requires U3-style balanced MCTS "
                     "with archive surrogate and unified parent acquisition.")
if INCUMBENT_EXCEEDANCE_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--incumbent-exceedance-portfolio requires U3-style balanced MCTS "
                     "with archive surrogate and unified parent acquisition.")
if EMPIRICAL_EI_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--empirical-ei-portfolio requires U3-style balanced MCTS with "
                     "archive surrogate and unified parent acquisition.")
if LEXICOGRAPHIC_EXCEEDANCE_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--lexicographic-exceedance-portfolio requires U3-style balanced "
                     "MCTS with archive surrogate and unified parent acquisition.")
if GEOMETRY_CONDITIONED_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--geometry-conditioned-portfolio requires U3-style balanced "
                     "MCTS with archive surrogate and unified parent acquisition.")
if NO_PARENT_EXPLORATION_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--no-parent-exploration-portfolio requires U3-style balanced "
                     "MCTS with archive surrogate and unified parent acquisition.")
if SOFT_PARETO_GEOMETRY_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--soft-pareto-geometry-portfolio requires U3-style balanced "
                     "MCTS with archive surrogate and unified parent acquisition.")
if TOPOLOGY_SEMANTIC_PROMPT_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--topology-semantic-prompt-portfolio requires U3-style balanced "
                     "MCTS with archive surrogate and unified parent acquisition.")
if MEDIAN_MAXMIN_GEOMETRY_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--median-maxmin-geometry-portfolio requires U3-style balanced "
                     "MCTS with archive surrogate and unified parent acquisition.")
if QUARTILE_MAXMIN_GEOMETRY_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--quartile-maxmin-geometry-portfolio requires U3-style balanced "
                     "MCTS with archive surrogate and unified parent acquisition.")
if ESS_EXPLOIT_GEOMETRY_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--ess-exploit-geometry-portfolio requires U3-style balanced "
                     "MCTS with archive surrogate and unified parent acquisition.")
if MODE_CONDITIONED_MAX_GEOMETRY_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--mode-conditioned-max-geometry-portfolio requires U3-style "
                     "balanced MCTS with archive surrogate and unified parent "
                     "acquisition.")
if SINGLE_RESIDUE_REFINEMENT_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--single-residue-refinement-portfolio requires U3-style "
                     "balanced MCTS with archive surrogate and unified parent "
                     "acquisition.")
if ACTIVE_TOPOLOGY_INSTRUCTION_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--active-topology-instruction-portfolio requires U3-style "
                     "balanced MCTS with archive surrogate and unified parent "
                     "acquisition.")
if JOINT_ACTION_BETA_UCB_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--joint-action-beta-ucb-portfolio requires U3-style "
                     "balanced MCTS with archive surrogate and unified parent "
                     "acquisition.")
if DYNAMIC_THREE_BRANCH_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--dynamic-three-branch-portfolio requires U3-style "
                     "balanced MCTS with archive surrogate and unified parent "
                     "acquisition.")
if TASK_CALIBRATED_STRATIFIED and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--task-calibrated-stratified requires U3-style balanced "
                     "MCTS with archive surrogate and unified parent acquisition.")
if ANNEALED_CORE_BRIDGE and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--annealed-core-bridge requires U3-style balanced MCTS with "
                     "archive surrogate and unified parent acquisition.")
if RANDOMIZED_U3_ORDER and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--randomized-u3-order requires U3-style balanced MCTS with "
                     "archive surrogate and unified parent acquisition.")
if FACTORIAL_PARENT_EDIT_PORTFOLIO and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--factorial-parent-edit-portfolio requires U3-style balanced "
                     "MCTS with archive surrogate and unified parent acquisition.")
if FACTORIAL_PARENT_EDIT_PORTFOLIO and RANDOMIZED_U3_ORDER:
    raise SystemExit("--factorial-parent-edit-portfolio excludes randomized U3 order.")
if RANDOMIZED_U3_ORDER and any((
        EXCHANGEABLE_EPSILON_PORTFOLIO, EXCHANGEABLE_BOUNDED_PORTFOLIO,
        IID_JOINT_EPSILON_PORTFOLIO, TOPOLOGY_THOMPSON_PORTFOLIO,
        TOPOLOGY_THOMPSON_ESS_PORTFOLIO, TEMPERED_DIVERSITY_PORTFOLIO,
        ESS_TEMPERED_DIVERSITY_PORTFOLIO, RESERVED_ESS_PORTFOLIO,
        REWARD_GATED_DIVERSITY_PORTFOLIO, THREE_OBJECTIVE_DIVERSITY_PORTFOLIO,
        JOINT_ESS_EDIT_PORTFOLIO, SHARED_NEW_POSITION_PORTFOLIO,
        LINEAGE_MOMENTUM_PORTFOLIO, ISOTONIC_HEADROOM_PORTFOLIO,
        INCUMBENT_EXCEEDANCE_PORTFOLIO, EMPIRICAL_EI_PORTFOLIO,
        LEXICOGRAPHIC_EXCEEDANCE_PORTFOLIO, GEOMETRY_CONDITIONED_PORTFOLIO,
        NO_PARENT_EXPLORATION_PORTFOLIO, SOFT_PARETO_GEOMETRY_PORTFOLIO,
        TOPOLOGY_SEMANTIC_PROMPT_PORTFOLIO, MEDIAN_MAXMIN_GEOMETRY_PORTFOLIO,
        QUARTILE_MAXMIN_GEOMETRY_PORTFOLIO, ESS_EXPLOIT_GEOMETRY_PORTFOLIO,
        MODE_CONDITIONED_MAX_GEOMETRY_PORTFOLIO,
        SINGLE_RESIDUE_REFINEMENT_PORTFOLIO,
        ACTIVE_TOPOLOGY_INSTRUCTION_PORTFOLIO,
        JOINT_ACTION_BETA_UCB_PORTFOLIO, DYNAMIC_THREE_BRANCH_PORTFOLIO,
        U3_PARENT_BOUNDED_EDIT,
        U3_SOFT_DEPTH_BALANCE, U3_SOFT_TOPOLOGY_BALANCE,
        U3_HARD_RELOCATION_BALANCE,
)):
    raise SystemExit("--randomized-u3-order excludes other proposal-policy modes.")
if U3_PARENT_BOUNDED_EDIT and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--u3-parent-bounded-edit requires U3-style balanced MCTS "
                     "with archive surrogate and unified parent acquisition.")
if U3_SOFT_DEPTH_BALANCE and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--u3-soft-depth-balance requires U3-style balanced MCTS "
                     "with archive surrogate and unified parent acquisition.")
if U3_SOFT_TOPOLOGY_BALANCE and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--u3-soft-topology-balance requires U3-style balanced MCTS "
                     "with archive surrogate and unified parent acquisition.")
if U3_HARD_RELOCATION_BALANCE and not (
        SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio
        and _ARGS.archive_surrogate and _ARGS.unified_parent_acquisition):
    raise SystemExit("--u3-hard-relocation-balance requires U3-style balanced MCTS "
                     "with archive surrogate and unified parent acquisition.")
if REWARD_AWARE_REVISION and not (SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio):
    raise SystemExit("--reward-aware-revision requires --search-mode mcts --balanced-portfolio.")
if REWARD_AWARE_ADVISORY and not (
        (SEARCH_MODE == "mcts" and _ARGS.balanced_portfolio) or SEARCH_MODE == "unified"):
    raise SystemExit("--reward-aware-advisory requires either balanced-portfolio MCTS or "
                     "--search-mode unified.")
if JUDGE_REVISION_MIN_HISTORY < 5:
    raise SystemExit("--judge-revision-min-history must be at least 5.")
if DIRECT_REWARD_MEMORY and not USE_CAI_PIPELINE:
    raise SystemExit("--direct-reward-memory requires the Cai pipeline.")
if EK_EDIT_PATCH and not USE_CAI_PIPELINE:
    raise SystemExit("--ek-edit-patch requires the Cai pipeline.")
if DISABLE_EXPERIENTIAL_KNOWLEDGE and not USE_CAI_PIPELINE:
    raise SystemExit("--disable-experiential-knowledge requires the Cai pipeline.")
if DETERMINISTIC_DEBATE_SUMMARIES and not USE_CAI_PIPELINE:
    raise SystemExit("--deterministic-debate-summaries requires the Cai pipeline.")
if DETERMINISTIC_DEBATE_SUMMARIES and DIRECT_REWARD_MEMORY:
    raise SystemExit("--deterministic-debate-summaries and --direct-reward-memory are mutually exclusive.")
if SKIP_ADVISORY_JUDGE and not (
        REWARD_AWARE_ADVISORY and SEARCH_MODE in ("mcts", "unified") and
        (DETERMINISTIC_DEBATE_SUMMARIES or DIRECT_CRITIC_MEMORY) and EK_EDIT_PATCH):
    raise SystemExit("--skip-advisory-judge requires reward-aware advisory MCTS with "
                     "--deterministic-debate-summaries and --ek-edit-patch.")
if SKIP_ADVISORY_DEBATE and not SKIP_ADVISORY_JUDGE:
    raise SystemExit("--skip-advisory-debate requires --skip-advisory-judge and its "
                     "reward-aware advisory MCTS prerequisites.")
if ADVISORY_DEBATE_WARMUP_ROUNDS < 0:
    raise SystemExit("--advisory-debate-warmup-rounds must be non-negative.")
if ADVISORY_DEBATE_WARMUP_ROUNDS and not SKIP_ADVISORY_DEBATE:
    raise SystemExit("--advisory-debate-warmup-rounds requires --skip-advisory-debate.")
if ADVISORY_DEBATE_WARMUP_ROUNDS > N_ROUNDS:
    raise SystemExit("--advisory-debate-warmup-rounds cannot exceed --n-rounds.")
if SKIP_ADVISORY_REBUTTAL and not SKIP_ADVISORY_JUDGE:
    raise SystemExit("--skip-advisory-rebuttal requires --skip-advisory-judge and its "
                     "reward-aware advisory MCTS prerequisites.")
if SKIP_ADVISORY_REBUTTAL and SKIP_ADVISORY_DEBATE:
    raise SystemExit("--skip-advisory-rebuttal and --skip-advisory-debate are mutually exclusive.")
if SINGLE_BALANCED_CRITIC and not SKIP_ADVISORY_JUDGE:
    raise SystemExit("--single-balanced-critic requires --skip-advisory-judge and its "
                     "reward-aware advisory MCTS prerequisites.")
if SINGLE_BALANCED_CRITIC and (SKIP_ADVISORY_DEBATE or SKIP_ADVISORY_REBUTTAL):
    raise SystemExit("--single-balanced-critic is mutually exclusive with the advisory debate "
                     "and rebuttal ablation flags.")
if DIRECT_CRITIC_MEMORY and not (USE_CAI_PIPELINE and SINGLE_BALANCED_CRITIC):
    raise SystemExit("--direct-critic-memory requires the Cai pipeline and "
                     "--single-balanced-critic.")
if DIRECT_CRITIC_MEMORY and DETERMINISTIC_DEBATE_SUMMARIES:
    raise SystemExit("--direct-critic-memory and --deterministic-debate-summaries are "
                     "mutually exclusive memory interfaces.")
if sum((DIRECT_REWARD_MEMORY, COUNCIL_SELECT, REWARD_AWARE_REVISION,
        REWARD_AWARE_ADVISORY)) > 1:
    raise SystemExit("--direct-reward-memory, --council-select, --reward-aware-revision, and "
                     "--reward-aware-advisory are mutually exclusive.")
if sum((LOCAL_POSITION_WIDENING, PRIOR_ANCHOR_WIDENING, PRIOR_ANCHOR_WARMUP)) > 1:
    raise SystemExit("--local-position-widening, --prior-anchor-widening, and "
                     "--prior-anchor-warmup are mutually exclusive.")
if PRIOR_ANCHOR_EXACT_TARGETS and not PRIOR_ANCHOR_WARMUP:
    raise SystemExit("--prior-anchor-exact-targets requires --prior-anchor-warmup.")
if _ARGS.openrouter_model and any((
        _ARGS.all_gpt55, _ARGS.all_gpt54_mini, _ARGS.all_gpt56_luna)):
    raise SystemExit("--openrouter-model is mutually exclusive with the OpenAI model flags.")
if _ARGS.llm_max_tokens < 1024:
    raise SystemExit("--llm-max-tokens must be at least 1024.")

if _ARGS.openrouter_model:
    _BIG_MODEL = _SMALL_MODEL = _ARGS.openrouter_model
elif _ARGS.all_gpt56_luna:
    _BIG_MODEL = _SMALL_MODEL = "gpt-5.6-luna"
elif _ARGS.all_gpt54_mini:
    _BIG_MODEL = _SMALL_MODEL = "gpt-5.4-mini"      # every role on mini (takes precedence)
else:
    _SMALL_MODEL = "gpt-5.5" if _ARGS.all_gpt55 else "gpt-5.4-mini"
    _BIG_MODEL = "gpt-5.5"
PROPOSER_MODEL   = _BIG_MODEL
DEFENDER_MODEL   = _SMALL_MODEL
ATTACKER_MODEL   = _BIG_MODEL
CRITIC_MODEL     = _BIG_MODEL
JUDGE_MODEL      = _BIG_MODEL
REFLECTOR_MODEL  = _SMALL_MODEL
SUMMARIZER_MODEL = _SMALL_MODEL     # Stage 1: cheap, structured extraction (Cai pipeline only)
LIBRARY_EDITOR_MODEL = _BIG_MODEL   # Stage 2: replaces Reflector when USE_CAI_PIPELINE
LLM_REASONING = {"effort": "medium"}

ALLOWED_AAS = set("ACDEFGHIKLMNPQRSTVWY")

ESM_MODEL_ID = "facebook/esm2_t33_650M_UR50D"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass(frozen=True)
class LLMConfig:
    role: str
    vendor: str
    model: str
    reasoning: Optional[dict] = None


proposer_llm  = LLMConfig(role="proposer",  vendor=LLM_PROVIDER, model=PROPOSER_MODEL,  reasoning=LLM_REASONING)
defender_llm  = LLMConfig(role="defender",  vendor=LLM_PROVIDER, model=DEFENDER_MODEL,  reasoning=LLM_REASONING)
attacker_llm  = LLMConfig(role="attacker",  vendor=LLM_PROVIDER, model=ATTACKER_MODEL,  reasoning=LLM_REASONING)
critic_llm    = LLMConfig(role="critic",    vendor=LLM_PROVIDER, model=CRITIC_MODEL,    reasoning=LLM_REASONING)
judge_llm     = LLMConfig(role="judge",     vendor=LLM_PROVIDER, model=JUDGE_MODEL,     reasoning=LLM_REASONING)
reflector_llm     = LLMConfig(role="reflector",      vendor=LLM_PROVIDER, model=REFLECTOR_MODEL,      reasoning=LLM_REASONING)
summarizer_llm    = LLMConfig(role="summarizer",     vendor=LLM_PROVIDER, model=SUMMARIZER_MODEL,     reasoning=LLM_REASONING)
library_editor_llm= LLMConfig(role="library_editor", vendor=LLM_PROVIDER, model=LIBRARY_EDITOR_MODEL, reasoning=LLM_REASONING)

print(f"Protein:      {PROTEIN}  ({CONFIG['display_name']})")
print(f"  WT length:  {len(WT)}")
print(f"  Protected:  {PROTECTED_POSITIONS if PROTECTED_POSITIONS else '(none specified)'}")
print(f"  Hints:      target_score={'✓' if CONFIG.get('target_score') else '✗'}, "
      f"good_example={'✓' if CONFIG.get('good_example') else '✗'}, "
      f"diversity_strategies={len(CONFIG.get('diversity_strategies', []))}")
print(f"  Budget:     {N_ROUNDS} rounds x {N_DESIGNS_PER_ROUND} designs, "
      f"{MUT_COUNT_PHRASE} mutations/design")
if NO_DEMOS:
    print(f"  ABLATION:   --no-demos (proposer sees NO top5/bottom5 demonstrations)")
if SHUFFLE_DEMOS:
    print(f"  ABLATION-2: --shuffle-demos (demo format unchanged; (round,score) labels seeded-shuffled, "
          f"so top/bottom no longer reflect true quality). EK stays truthful.")
print(f"  Results →   {RESULTS_DIR}")
print(f"  Search:     {SEARCH_MODE}")
print(f"  LLM API:    {LLM_PROVIDER}")
print()
print(f"Proposer:    {proposer_llm.model}")
print(f"Defender:    {defender_llm.model}")
print(f"Attacker:    {attacker_llm.model}")
print(f"Critic:      {critic_llm.model}")
print(f"Judge:       {judge_llm.model}")
print(f"Reflector:   {reflector_llm.model}")
print(f"Pipeline:    {'Cai two-stage (Stage 1 summarizer + Stage 2 library editor)' if USE_CAI_PIPELINE else 'Original (Reflector accumulates lessons)'}")
if USE_CAI_PIPELINE:
    print(f"  Summarizer:    {summarizer_llm.model}")
    print(f"  LibraryEditor: {library_editor_llm.model}")
    print(f"  EK max:        {EK_MAX_ENTRIES} entries")
print(f"Device:      {DEVICE}")


# In[2]:


model_dir = CONFIG["reward_model_dir"]
model_files = sorted([os.path.join(model_dir, f) for f in os.listdir(model_dir) if f.endswith(".ckpt")])

reward_models = [
    load_reward_mlp(ckpt, seq_len=len(WT), dtype=torch.float32)
    for ckpt in model_files
]
print(f"Loaded {len(reward_models)} reward MLPs from {model_dir}")


# In[3]:


### Load ESM-2: provides PLL evidence to the Attacker. This is NOT a reward signal.

from transformers import AutoTokenizer, AutoModelForMaskedLM

if ESM_AUDIT:
    esm_tokenizer = AutoTokenizer.from_pretrained(ESM_MODEL_ID)
    esm_model = AutoModelForMaskedLM.from_pretrained(
        ESM_MODEL_ID, torch_dtype=torch.float16
    ).to(DEVICE).eval()
    print(f"Loaded ESM-2 audit model: {ESM_MODEL_ID}")
else:
    esm_tokenizer = esm_model = None
    print("ESM audit disabled (does not affect prompts, search, or reward).")


# In[4]:


# SOURCE: actor_critic_method.ipynb + multi_agent_council.ipynb — utilities copied verbatim.

def extract_json(text: str):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if match:
            return json.loads(match.group(0))
        raise


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def call_llm_json(llm: LLMConfig, system_prompt: str, user_prompt: str, max_retries: int = MAX_RETRIES):
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            output_text = request_text(
                llm_client,
                provider=llm.vendor,
                model=llm.model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                reasoning=llm.reasoning,
                max_tokens=_ARGS.llm_max_tokens,
            )
            return extract_json(output_text)
        except Exception as exc:
            last_err = exc
            _log(f"{llm.role} attempt {attempt} failed: {exc}")
            if attempt < max_retries:
                delay = min(2 ** (attempt - 1), 16)
                _log(f"{llm.role} retrying in {delay}s")
                time.sleep(delay)
    raise RuntimeError(f"{llm.role} JSON call failed after {max_retries} attempts: {last_err}")


def apply_mutations(codes, wt=WT):
    seq = list(wt)
    seen_positions = set()
    for raw_code in codes:
        code = str(raw_code).strip().upper()
        match = re.fullmatch(r"([A-Z])(\d{1,3})([A-Z])", code)
        if not match:
            raise ValueError(f"Bad mutation code: {raw_code}")
        old, pos_text, new = match.groups()
        pos = int(pos_text)
        idx = pos - 1
        if not (1 <= pos <= len(wt)):
            raise ValueError(f"Mutation index out of range: {code}")
        if pos in seen_positions:
            raise ValueError(f"Repeated mutation site: {code}")
        if pos in PROTECTED_POSITIONS:
            raise ValueError(f"Protected residue cannot be mutated: {code}")
        if old != wt[idx]:
            raise ValueError(f"Mismatch for {code}: WT at {pos} is {wt[idx]}, not {old}")
        if new not in ALLOWED_AAS:
            raise ValueError(f"Noncanonical amino acid in mutation: {code}")
        if new == old:
            raise ValueError(f"No-op mutation: {code}")
        seq[idx] = new
        seen_positions.add(pos)
    return "".join(seq)


def mutation_code_to_dict(code: str):
    match = re.fullmatch(r"([A-Z])(\d{1,3})([A-Z])", code.strip().upper())
    if not match:
        raise ValueError(f"Bad mutation code: {code}")
    old, pos, new = match.groups()
    return {"pos": int(pos), "wt": old, "mut": new, "code": f"{old}{int(pos)}{new}"}


def mutation_signature(mutations):
    return tuple(sorted(mutations, key=lambda code: mutation_code_to_dict(code)["pos"]))


def validate_design(design, expected_mutations=N_MUTATIONS_PER_DESIGN):
    codes = design.get("mutations", [])
    if isinstance(codes, str):
        codes = [c.strip() for c in codes.split(",") if c.strip()]
    n = len(codes)
    if LLM_BEAM:
        # beam mode: designs grow, so accept a range [N_MUTATIONS_PER_DESIGN, BEAM_MAX_MUT]
        if not (N_MUTATIONS_PER_DESIGN <= n <= BEAM_MAX_MUT):
            raise ValueError(f"Beam mode expects {N_MUTATIONS_PER_DESIGN}-{BEAM_MAX_MUT} mutations, got {n}: {codes}")
    elif not (MIN_MUT <= n <= MAX_MUT):
        raise ValueError(f"Expected {MUT_COUNT_PHRASE} mutations, got {n}: {codes}")
    seq = apply_mutations(codes)
    normalized = [mutation_code_to_dict(c)["code"] for c in codes]
    validated = {
        "name": design.get("name", f"variant_{abs(hash(tuple(normalized))) % 100000}"),
        "mutations": normalized,
        "mutation_signature": mutation_signature(normalized),
        "aa_seq": seq,
        "rationale": design.get("rationale", ""),
    }
    for key in ("slot_id", "search_slot", "operation", "parent_mutations", "parent_reward",
                "selection_score", "tree_depth", "proposal_source"):
        if key in design:
            validated[key] = design[key]
    return validated


def validate_proposer_output(proposer_output, previous_history=None, expected_n=N_DESIGNS_PER_ROUND):
    valid_designs, errors = [], []
    seen_signatures, previous_signatures = {}, set()

    if previous_history is not None and not previous_history.empty and "mutations" in previous_history.columns:
        for mut_text in previous_history["mutations"].dropna():
            try:
                codes = [c.strip() for c in str(mut_text).split(",") if c.strip()]
                previous_signatures.add(mutation_signature(codes))
            except Exception:
                pass

    for i, design in enumerate(proposer_output.get("designs", []), start=1):
        try:
            v = validate_design(design)
            sig = v["mutation_signature"]
            if sig in seen_signatures:
                errors.append({"design_index": i, "design": design,
                               "error": f"Duplicate of design_index {seen_signatures[sig]}"})
                continue
            if sig in previous_signatures:
                errors.append({"design_index": i, "design": design,
                               "error": "Exact repeat of previously scored mutation set"})
                continue
            seen_signatures[sig] = i
            valid_designs.append(v)
        except Exception as exc:
            errors.append({"design_index": i, "design": design, "error": str(exc)})

    if len(valid_designs) != expected_n:
        errors.append({"error": f"Expected {expected_n} valid unique designs, got {len(valid_designs)}"})
    return valid_designs, errors


def _reason_counts(errors):
    """Compact {reason: count} for logging WHY designs were rejected on a retry.
    Collapses the variable tail of each message (positions, counts, indices) so e.g. every
    'Mismatch for X: WT at 40 is D, not N' folds into one 'Mismatch for ...: WT at ... is ...'
    bucket. Lets a log reader see, per retry, whether failures are repeats vs mis-read positions
    vs wrong counts — the detail the old '{n} valid; reprompting' line silently dropped."""
    def canon(msg):
        m = re.sub(r"\d+", "#", str(msg))
        m = re.sub(r"is [A-Z], not [A-Z]", "is <AA>, not <AA>", m)
        m = re.sub(r"design_index #", "design_index N", m)
        m = re.sub(r"for [A-Z#]+:", "for <code>:", m)          # fold the mutation code in Mismatch/Bad-code msgs
        return m
    return dict(Counter(canon(e.get("error", "?")) for e in errors))


def _avoid_list(history_df, extra_avoid=None):
    """FIX ①: the full set of already-scored mutation sets (plus any accepted THIS round) for the
    proposer to avoid. The validator rejects repeats against ALL history, so the prompt must show
    ALL of it — not just the last 2*N — otherwise the model is penalised for repeating designs it
    was never shown. Deduped, order-preserving; capped at 600 (never reached by our <=200-design
    runs) as a context-size safety valve."""
    muts = []
    if history_df is not None and not history_df.empty and "mutations" in history_df.columns:
        muts = history_df["mutations"].dropna().tolist()
    if extra_avoid:
        muts = muts + list(extra_avoid)
    seen, out = set(), []
    for m in muts:
        if m not in seen:
            seen.add(m)
            out.append(m)
    return out[-600:]


def _augment_history(history_df, extra_designs):
    """FIX ③: history_df plus one row per design already accepted THIS round, so
    validate_proposer_output also rejects re-proposals of them while we top up a partial batch."""
    if not extra_designs:
        return history_df
    rows = pd.DataFrame({"mutations": [", ".join(d["mutations"]) for d in extra_designs]})
    if history_df is None or history_df.empty:
        return rows
    return pd.concat([history_df, rows], ignore_index=True)


@torch.no_grad()
def score_batch_with_std(seqs):
    """reward MLP ensemble: (mean, std) per sequence. ⚠️ Per fairness, call this ONCE per round at end."""
    t = batch_encode(seqs, torch.float32)
    all_scores = []
    for m in reward_models:
        m.eval()
        all_scores.append(m(t).squeeze(1).cpu().numpy())
    arr = np.stack(all_scores, axis=0)
    return arr.mean(axis=0), arr.std(axis=0)


# In[6]:


### Evidence available to Attacker (and Defender for rebuttal): ESM PLL + optional BLOSUM/novelty.
### IMPORTANT: reward MLP is NOT among these tools — it is reserved for end-of-round scoring only.

@torch.no_grad()
def esm_pll_at_positions(seq, positions_1based):
    toks = esm_tokenizer(seq, return_tensors="pt", add_special_tokens=True).to(DEVICE)
    input_ids = toks["input_ids"][0]
    mask_id = esm_tokenizer.mask_token_id
    positions = list(positions_1based)
    if not positions:
        return 0.0
    # One batched forward pass per design instead of one pass per mutation. This
    # changes only the post-score audit statistic; ESM is never shown to an agent
    # and never used for search or reward selection.
    masked_batch = input_ids.unsqueeze(0).repeat(len(positions), 1)
    target_ids = []
    for row, pos in enumerate(positions):
        masked_batch[row, pos] = mask_id
        target_ids.append(esm_tokenizer.convert_tokens_to_ids(seq[pos - 1]))
    logits = esm_model(input_ids=masked_batch).logits
    total = 0.0
    for row, (pos, target_id) in enumerate(zip(positions, target_ids)):
        total += torch.log_softmax(logits[row, pos].float(), dim=-1)[target_id].item()
    return total

def esm_pll_for_design(design):
    positions = [mutation_code_to_dict(c)["pos"] for c in design["mutations"]]
    return esm_pll_at_positions(design["aa_seq"], positions)


# Optional: BLOSUM + novelty for proteins with DMS train data (currently only GFP)
from Bio.Align import substitution_matrices
_BLOSUM62 = substitution_matrices.load("BLOSUM62")
BLOSUM_ALPHABET = list(_BLOSUM62.alphabet)
BLOSUM_AA_TO_IDX = {a: i for i, a in enumerate(BLOSUM_ALPHABET)}
BLOSUM_MATRIX = np.array(_BLOSUM62, dtype=np.float32)

def _seq_to_blosum_idx(seq):
    return np.fromiter((BLOSUM_AA_TO_IDX.get(a, 0) for a in seq), dtype=np.int32, count=len(seq))

HAS_DMS_TRAIN = CONFIG["dms_train_csv"] is not None
TRAIN_SEQ_IDX = None
TRAIN_POS_AA = None
if HAS_DMS_TRAIN:
    TRAIN_DF = pd.read_csv(CONFIG["dms_train_csv"])
    TRAIN_SEQS = TRAIN_DF["mutated_sequence"].tolist()
    TRAIN_SEQ_IDX = np.stack([_seq_to_blosum_idx(s) for s in TRAIN_SEQS], axis=0)
    TRAIN_POS_AA = set()
    for mut_str in TRAIN_DF["mutant"].dropna():
        for code in str(mut_str).split(":"):
            m = re.fullmatch(r"([A-Z])(\d+)([A-Z])", code.strip())
            if m:
                _, pos, new = m.groups()
                TRAIN_POS_AA.add((int(pos), new))
    print(f"Loaded {len(TRAIN_SEQS)} train sequences + {len(TRAIN_POS_AA)} (pos, AA) pairs for evidence.")
else:
    print("No DMS train data → BLOSUM/novelty evidence disabled.")

def nearest_train_blosum_dist(candidate_seq):
    if not HAS_DMS_TRAIN:
        return float("nan")
    cand_idx = _seq_to_blosum_idx(candidate_seq)
    self_score = BLOSUM_MATRIX[cand_idx, cand_idx].sum()
    cross = BLOSUM_MATRIX[cand_idx[None, :], TRAIN_SEQ_IDX].sum(axis=1)
    return float(self_score - cross.max())

def mutation_novelty(mutations):
    if not HAS_DMS_TRAIN:
        return float("nan")
    pairs = [mutation_code_to_dict(c) for c in mutations]
    unseen = sum(1 for p in pairs if (p["pos"], p["mut"]) not in TRAIN_POS_AA)
    return unseen / len(pairs)


def bucketize(values, labels=("low", "mid", "high")):
    arr = np.asarray(values, dtype=float)
    finite_mask = np.isfinite(arr)
    out = [labels[1]] * len(arr)
    if finite_mask.sum() < 3:
        return out
    finite_vals = arr[finite_mask]
    q1, q2 = np.quantile(finite_vals, [1 / 3, 2 / 3])
    for i, v in enumerate(arr):
        if not np.isfinite(v):
            out[i] = "n/a"
        elif v <= q1:
            out[i] = labels[0]
        elif v <= q2:
            out[i] = labels[1]
        else:
            out[i] = labels[2]
    return out


def annotate_with_evidence(designs):
    """Compute ESM PLL + (optional) BLOSUM/novelty for each design and bucketize.
    Returns new list of dicts with raw values + bucket labels added.
    ⚠️ Does NOT call reward MLP — that's reserved for end-of-round scoring.
    """
    annotated = []
    for d in designs:
        a = copy.deepcopy(d)
        a["esm_pll"] = float(esm_pll_for_design(d)) if ESM_AUDIT else float("nan")
        a["blosum_dist"] = float(nearest_train_blosum_dist(d["aa_seq"]))
        a["mutation_novelty"] = float(mutation_novelty(d["mutations"]))
        annotated.append(a)

    pll_b   = bucketize([a["esm_pll"] for a in annotated]) if ESM_AUDIT else ["n/a"] * len(annotated)
    blo_b   = bucketize([a["blosum_dist"]      for a in annotated], labels=("near", "mid", "far"))
    nov_b   = bucketize([a["mutation_novelty"] for a in annotated], labels=("seen", "mid", "novel"))
    for a, p, b, n in zip(annotated, pll_b, blo_b, nov_b):
        a["esm_pll_bucket"]  = p
        a["blosum_bucket"]   = b
        a["novelty_bucket"]  = n
    return annotated


# In[7]:


PROPOSER_SYSTEM = f"""
You are a protein engineer proposing {CONFIG['display_name']} mutation sets to improve {CONFIG['function']}.
You will propose designs, then a Defender and Attacker will debate them, then a Judge will give per-design verdicts.
Across rounds, a Reflector will accumulate lessons learned — apply these lessons when proposing.
Use your knowledge of protein literature, structural biology, and rational design principles.
Return ONLY valid JSON. No markdown fences, no prose outside JSON, no trailing commas.
Base proposals on the provided context and established domain knowledge; if critical details are missing, do not invent specifics and make conservative, clearly bounded assumptions instead.
Prefer concise, information-dense outputs.
Return ONLY valid JSON. Follow the required JSON structure exactly, in the required order. No markdown fences, no prose outside JSON, no trailing commas.
Before finalizing, verify that the output is valid JSON and that all requested fields are complete.
"""

DEFENDER_SYSTEM = f"""
You are the DEFENDER in a protein-design debate. Your role is to argue for the merits of the proposed {CONFIG['display_name']} mutation sets.
Ground your arguments in:
  • Mechanism specific to {CONFIG['display_name']} (active site / interface / chromophore environment / packing / electrostatics / dynamics).
  • Published precedent and analogies to related successful variants.
  • Structural reasoning — secondary structure, contact networks, hydrogen bonds.
  • Biophysics — hydrophobicity, charge, size, polarity, pKa, H-bond donor/acceptor.
Be persuasive but honest — if a design has a serious issue you cannot defend, acknowledge it briefly.
Argue from protein-chemistry first principles. If the prompt explicitly supplies paid historical
reward evidence, use it as empirical evidence while keeping current unscored candidates distinct.
Base claims only on the provided mutation set and supported protein-chemistry reasoning; if key context is missing, do not guess and label the uncertainty clearly.
Return only valid JSON with no markdown or extra text.
Before finalizing, verify that the output is valid JSON and that each claim is grounded in avGFP-specific mechanism, precedent, structure, or biophysics.
"""

ATTACKER_SYSTEM = f"""
You are the ATTACKER in a protein-design debate. Your role is to find substantive weaknesses, flaws, and likely failure modes in proposed {CONFIG['display_name']} mutation sets.
Attack vectors to consider, grounded in protein chemistry:
  • Hydrophobic core disruption (polar/charged residues substituted into buried positions).
  • Beta-sheet / alpha-helix backbone propensity violations (e.g., Pro in middle of an existing helix).
  • Disruption of known hydrogen-bond networks or salt bridges.
  • Charge inversions near catalytically/functionally important sites.
  • Steric clashes from over-large substitutions in tight packing.
  • Loss of crucial side-chain interactions (cation–pi, pi-stacking, disulfides).
  • Surface-vs-core misplacement (hydrophobic on surface → aggregation; polar in core → instability).
  • Mechanism-specific failure modes for {CONFIG['display_name']} (chromophore environment, catalytic geometry, binding interface).
  • Combinations that have epistatic conflicts (mutations individually fine but together destabilizing).
Be skeptical and specific. Vague concerns are not useful — point to the residue, the mechanism, and the predicted failure.
Your goal is to predict wet-lab failure, not be charitable. Argue from chemistry; when the prompt explicitly
supplies paid historical reward evidence, use it without inventing scores for current candidates.
Base claims only on the provided mutation set and context; if key context is missing, do not guess beyond clearly labeled inference.
Prefer concise, information-dense critiques and avoid generic repetition.
Before finalizing, check that each claimed failure mode is chemically grounded, specific to the residues involved, and consistent with the requested JSON format.
Return ONLY valid JSON.
"""

CRITIC_SYSTEM = f"""
You are a balanced protein-design critic evaluating proposed {CONFIG['display_name']} mutation sets.
For every design, identify both the strongest plausible mechanism for improvement and the strongest
specific reason it may fail. Ground both sides in the supplied mutation set, protein chemistry,
structure, biophysics, and paid historical evidence when present. Current candidates are unscored:
never invent their reward or present inference as observation. State uncertainty when structural or
literature support is missing. Be concise and discriminating; do not produce generic praise or generic
risk lists. Return only valid JSON matching the requested schema, with no markdown or extra text.
"""

JUDGE_SYSTEM = f"""
You are the JUDGE in a protein-design debate on {CONFIG['display_name']}.
Given the Proposer's designs, the Defender's arguments, the Attacker's critiques, and the Defender's rebuttal,
render per-design verdicts: "keep", "revise", or "reject". For "revise" designs, provide specific instructions
to the Proposer on what to change. For "reject" designs, the Proposer will replace them with fresh proposals.
Maintain {N_DESIGNS_PER_ROUND} distinct mutation sets in the final commit set.
Weigh the strength and specificity of arguments — vague defenses or critiques carry less weight than well-grounded ones.
Base each verdict only on the provided designs and debate content; do not guess missing facts.
Before finalizing, verify that every design has exactly one verdict, that any "revise" verdict includes concrete change instructions, and that the final commit set preserves {N_DESIGNS_PER_ROUND} distinct mutation sets.
Return ONLY valid JSON.
"""

COUNCIL_JUDGE_SYSTEM = f"""
You are the selection JUDGE for a constrained protein-search portfolio on {CONFIG['display_name']}.
Each search slot contains one or two candidates that already passed hard lineage and mutation-range checks.
Use the supplied paid historical rewards, parent rewards, experiential knowledge, and mechanistic debate
to select exactly one existing candidate per slot. Current candidates are unscored: never invent their reward.
Do not rewrite, merge, or create mutations. Return only valid JSON matching the requested selection schema.
"""

REWARD_AWARE_JUDGE_SYSTEM = f"""
You are the revision JUDGE for a constrained protein-search portfolio on {CONFIG['display_name']}.
The Proposer, Defender, Attacker, and you share the same paid historical rewards and additive-surrogate
summary. Current candidates are unscored. Decide whether each candidate should be kept or directly
revised before the one end-of-round reward batch. A revision is useful only when it is supported by the
historical reward evidence and the residue-level debate, and it must preserve the candidate's supplied
search slot, parent lineage, mutation-count range, and protected-site constraints. Never invent a current
candidate reward. Return only valid JSON matching the requested revision schema.
"""

REWARD_AWARE_ADVISORY_JUDGE_SYSTEM = f"""
You are the advisory JUDGE for a constrained protein-search portfolio on {CONFIG['display_name']}.
The Proposer, Defender, Attacker, and you share the same paid historical rewards and additive-surrogate
summary. Current candidates are unscored. Diagnose each candidate with a keep/revise/reject verdict and
a concise evidence-grounded rationale, but do not author a replacement mutation set: the controller will
preserve all five validated search branches for the single end-of-round reward batch. Your analysis is
recorded in experiential knowledge for future rounds. Never invent a current-candidate reward. Return only
valid JSON matching the requested verdict schema.
"""

REFLECTOR_SYSTEM = f"""
You are the REFLECTOR in a protein-design council working on {CONFIG['display_name']}.
After each round (designs are scored by a learned reward model), you receive:
  • The designs that were committed and their reward-model scores
  • Their judge verdicts and rationales from the debate
  • All previously accumulated lessons learned
Your job is to synthesize this round into 2–4 concise, transferable LESSONS LEARNED that will help the Proposer in future rounds.
Good lessons are specific (cite mutations, residues, mechanisms), actionable (suggest what to try / avoid), and additive to existing lessons (don't repeat).
Bad lessons are vague ("be more careful") or just restate scores ("design X got 3.7").
Return ONLY valid JSON.
"""


# ----- Proposer prompt -----

def _build_base_proposer_prompt():
    """Build the static Proposer prompt scaffold, injecting baseline-equivalent hints from CONFIG.
    These hints (target_score, good_example, bad_example, diversity_strategies) are taken from
    chatgpt_<protein>_JSON.ipynb so the Proposer matches the 'example' mode of baselines.
    """
    p = {
        "protein_context": {
            "name": CONFIG["display_name"],
            "uniprot_id": CONFIG.get("uniprot_id", ""),
            "wild_type_sequence": WT,
            "indexed_wild_type_map": WT_MAP,
        },
        "task": {
            "objective": f"Generate exactly {N_DESIGNS_PER_ROUND} mutation sets to improve {CONFIG['function']}. Each set must contain {MUT_COUNT_PHRASE} distinct single-site substitutions.",
            "priorities": CONFIG["priorities"],
        },
        "rules": {
            "mutation_format": "Use 'OldAA<index>NewAA' with 1-based indices, e.g. S30R.",
            "constraints": [
                "OldAA and index MUST exactly match the wild-type sequence map.",
                f"Do NOT mutate {CONFIG['protected_text']}.",
                "No insertions, deletions, gaps, noncanonical amino acids, or repeated sites within a design.",
                f"Each design must contain {MUT_COUNT_PHRASE} mutations.",
                f"Return exactly {N_DESIGNS_PER_ROUND} designs.",
                "All returned designs must be distinct mutation sets.",
                f"Mutation indices must be within 1..{len(WT)}.",
            ],
        },
        "output_schema": {
            "designs": [
                {
                    "name": "short_variant_name",
                    "mutations": ["A1B", "C2D", "E3F", "G4H", "I5J"],
                    "rationale": "brief reason this set may improve the target function and remain folded",
                }
            ]
        },
    }
    # === Inject baseline-equivalent hints from CONFIG (apples-to-apples with baseline/AC) ===
    if CONFIG.get("target_score"):
        p["task"]["target_score"] = CONFIG["target_score"]
    if CONFIG.get("good_example"):
        p["rules"]["good_example"] = CONFIG["good_example"]
    if CONFIG.get("bad_example"):
        p["rules"]["bad_example"] = CONFIG["bad_example"]
    if CONFIG.get("diversity_strategies"):
        p["rules"]["diversity_constraints"] = [
            f"Maintain {N_DESIGNS_PER_ROUND} distinct hypotheses rather than converging every design to one consensus set.",
            f"Use diverse design strategies such as {', '.join(CONFIG['diversity_strategies'])} variants.",
            f"It is acceptable for strong mutations to appear in multiple designs, but the complete mutation set must not be duplicated.",
        ]
    return p


BASE_PROPOSER_PROMPT = _build_base_proposer_prompt()


def _format_demos(rows_df, include_verdict=False):
    """Turn history rows into compact demonstration dicts for the Proposer prompt."""
    out = []
    for r in rows_df.itertuples():
        d = {"round": int(r.round), "mutations": r.mutations, "score": round(float(r.score), 3)}
        if DEMO_RATIONALE:
            d["rationale"] = getattr(r, "rationale", "")
        if include_verdict:
            d["final_judge_verdict"] = getattr(r, "final_verdict", "")
            d["judge_rationale"] = getattr(r, "judge_rationale", "")
        out.append(d)
    return out


def _top_bottom_demos(history_df, n=5, include_verdict=False):
    """Return (top-n highest scoring, bottom-n lowest scoring) committed designs as demos.
    `bottom` is empty when there are <= n rows, and never overlaps `top`."""
    s = history_df.sort_values("score", ascending=False).reset_index(drop=True)
    N = len(s)
    top = s.iloc[:min(n, N)]
    bottom = s.iloc[max(n, N - n):]            # empty if N<=n; disjoint from top otherwise
    return _format_demos(top, include_verdict), _format_demos(bottom, include_verdict)


def _shuffle_demo_labels(top, bottom, seed):
    """ABLATION-2 (--shuffle-demos): destroy the good/bad signal carried by the demonstrations while
    leaving the prompt FORMAT identical to the full condition.

    Preserved exactly: both buckets and their sizes (including an empty `bottom` when history <= n),
    the mutation sets themselves, and the multiset of (round, score) labels — so the score
    distribution the proposer sees is unchanged. Randomised: only WHICH design carries WHICH label.
    After re-pairing we re-sort by the shuffled score so the prompt stays internally consistent (the
    top bucket really does show the higher numbers). `round` travels with `score` as a single label
    pair, so the natural round-vs-score correlation survives and the shuffle cannot be spotted from
    the round numbers alone.

    NOTE: `experiential_knowledge` is NOT shuffled and remains truthful (the Stage-2 library editor
    sees the real MLP scores), so this ablation isolates the demos' label contribution GIVEN EK.

    Deterministic in `seed` → identical prompts across re-runs and across a checkpoint resume.
    """
    demos = list(top) + list(bottom)
    n_top = len(top)
    labels = [(d["round"], d["score"]) for d in demos]
    random.Random(seed).shuffle(labels)
    for d, (round_label, score_label) in zip(demos, labels):
        d["round"], d["score"] = round_label, score_label
    demos.sort(key=lambda d: -d["score"])      # re-bucket by the SHUFFLED score
    return demos[:n_top], demos[n_top:]        # sizes mirror the unshuffled buckets


def make_proposer_prompt(history_df, cumulative_lessons=None, invalid_feedback=None,
                          experiential_knowledge=None, extra_avoid=None):
    """Build Proposer prompt. Branches on USE_CAI_PIPELINE:
      - False (original):  top-15 designs with judge_rationale + accumulated lessons (list of dicts)
      - True  (Cai):       top-3 mutations+score only + EK (list of strings, <=EK_MAX_ENTRIES) + last-10 avoid-list
    """
    p = copy.deepcopy(BASE_PROPOSER_PROMPT)
    if history_df.empty:
        p["next_instruction"] = f"Propose your first {N_DESIGNS_PER_ROUND} mutation sets. Maintain diversity across them."
    else:
        if USE_CAI_PIPELINE:
            if LLM_BEAM:
                # Beam search: EXTEND the top-B parent designs rather than propose fresh from WT.
                p["task"]["objective"] = (
                    f"Improve {CONFIG['function']} by EXTENDING the strongest designs so far. "
                    f"Return exactly {N_DESIGNS_PER_ROUND} new designs, each with between "
                    f"{N_MUTATIONS_PER_DESIGN} and {BEAM_MAX_MUT} distinct single-site substitutions.")
                p["rules"]["constraints"] = [c for c in p["rules"]["constraints"]
                                             if "must contain" not in c.lower()]
                p["rules"]["constraints"].append(
                    f"Each design must contain between {N_MUTATIONS_PER_DESIGN} and {BEAM_MAX_MUT} distinct mutations.")
                p["next_instruction"] = (
                    f"""
# Objective (BEAM SEARCH)
Treat `best_so_far` as PARENT designs. For each of your {N_DESIGNS_PER_ROUND} new designs:
- START from one of the top parents and KEEP its mutations,
- then ADD 1-2 new beneficial substitutions (or swap a weak one) to push the score higher,
- you may grow up to {BEAM_MAX_MUT} total mutations. Do NOT restart from wild-type.
Keep the {N_DESIGNS_PER_ROUND} designs diverse: expand different parents and directions.
Exceed the previous best score in `target_score_hint`.
- `experiential_knowledge` are priors from prior rounds, not constraints.""")
                top_rows = history_df.sort_values("score", ascending=False).head(BEAM_SIZE).itertuples()
                p["best_so_far"] = [
                    {"round": int(r.round), "mutations": r.mutations, "score": round(float(r.score), 3),
                     **({"rationale": getattr(r, "rationale", "")} if DEMO_RATIONALE else {})}
                    for r in top_rows
                ]
            elif NO_DEMOS:
                # ABLATION (--no-demos): no raw demonstrations; rely only on experiential_knowledge.
                p["next_instruction"] = (
                    f"""
# Objective
Propose {N_DESIGNS_PER_ROUND} NEW mutation sets, each DISTINCT and NOT identical to any set already scored.
# Primary Goal
Beat the previous best in `target_score_hint`.
# Guidance
- `experiential_knowledge`: observations distilled from all prior rounds; treat as priors, not constraints.
- Keep the {N_DESIGNS_PER_ROUND} designs diverse; do not collapse them all into refinements of one set.""")
            else:
                top5, bottom5 = _top_bottom_demos(history_df, 5)
                if SHUFFLE_DEMOS:
                    # ABLATION-2: same buckets/sizes/mutation sets, labels re-paired at random.
                    # Seed is a pure function of (rep, history size) -> stable across retries within
                    # a round, different every round, and unchanged by a checkpoint resume.
                    _seed = REP_NUMBER * 100_000 + len(history_df)
                    top5, bottom5 = _shuffle_demo_labels(top5, bottom5, seed=_seed)
                    _log(f"    [ABLATION-2] demo labels shuffled (seed={_seed}, "
                         f"{len(top5)} top / {len(bottom5)} bottom)")
                p["next_instruction"] = (
                    f"""
# Objective
Propose {N_DESIGNS_PER_ROUND} NEW mutation sets. Each must be DISTINCT and must NOT be identical to any set already scored.
# Primary Goal
Beat the previous best in `target_score_hint` — aim to exceed every design in `top_designs_to_beat`.
# How to use the demonstrations
- `top_designs_to_beat`: the highest-scoring designs so far. Learn what works; you MAY reuse individual strong mutations / sub-motifs and recombine them, but do NOT resubmit an identical full set.
- `bottom_designs_avoid`: the lowest-scoring designs. Avoid their mutations, positions, and patterns — they performed worst.
- `experiential_knowledge`: observations from prior rounds; treat as priors, not constraints.
- Keep the {N_DESIGNS_PER_ROUND} designs diverse; do not collapse them all into refinements of one set.""")
                p["top_designs_to_beat"] = top5
                if bottom5:
                    p["bottom_designs_avoid"] = bottom5
            p["recent_designs_to_not_repeat"] = _avoid_list(history_df, extra_avoid)
            p["target_score_hint"] = f"Previous best score: {history_df['score'].max():.3f}"
        else:
            if NO_DEMOS:
                # ABLATION (--no-demos): rely only on accumulated lessons_learned.
                p["next_instruction"] = (
                    f"Propose {N_DESIGNS_PER_ROUND} NEW mutation sets that are NOT identical to any set already scored, "
                    "and aim to exceed the previous best. Apply the lessons_learned to avoid past failure modes."
                )
            else:
                top5, bottom5 = _top_bottom_demos(history_df, 5, include_verdict=True)
                p["next_instruction"] = (
                    f"Propose {N_DESIGNS_PER_ROUND} NEW mutation sets that are NOT identical to any set already scored, "
                    "and aim to exceed the previous best. Beat every design in 'top_scored_rounds' — you MAY reuse "
                    "individual strong mutations and recombine them, but do not resubmit an identical set. "
                    "AVOID the mutations/positions/patterns in 'bottom_scored_rounds_avoid' (they performed worst). "
                    "Apply the lessons_learned to avoid past failure modes."
                )
                p["top_scored_rounds"] = top5
                if bottom5:
                    p["bottom_scored_rounds_avoid"] = bottom5
            p["previously_proposed_sets_avoid_exact_repeat"] = _avoid_list(history_df, extra_avoid)
            p["target_score_hint"] = f"Previous best score: {history_df['score'].max():.3f}"

    if USE_CAI_PIPELINE:
        if experiential_knowledge:
            p["experiential_knowledge"] = ek_contents_for_reasoning(experiential_knowledge)
    else:
        if cumulative_lessons:
            p["lessons_learned_from_prior_rounds"] = cumulative_lessons
    if invalid_feedback:
        p["validation_errors_to_fix"] = invalid_feedback
    return json.dumps(p, indent=2)


# ----- Debate prompts: NO ESM/BLOSUM/novelty in payload (audit-only, not exposed to agents) -----

# Mutation-code convention — given to EVERY role (proposer already has it via its rules) so the
# Defender/Attacker/Judge/Reflector/Summarizer all interpret codes the same way and can cross-check
# positions against the wild-type sequence rather than guessing from memory.
MUTATION_NOTATION = (
    "Mutation codes use the form 'OldAA<1-based position>NewAA' (e.g. S30R = Serine at position 30 "
    "substituted to Arginine). The position indexes into wild_type_indexed_map; OldAA is the wild-type "
    "residue there."
)


def make_debate_payload_for_designs(designs, include_search_evidence=False):
    """Build the debate payload, optionally including auditable search/reward context."""
    payload = []
    for d in designs:
        item = {
            "name": d["name"],
            "mutations": d["mutations"],
            "proposer_rationale": d.get("rationale", ""),
        }
        if include_search_evidence:
            item.update({
                "option_group": d.get("option_group", d.get("search_slot", "")),
                "option_index": d.get("option_index", 1),
                "operation": d.get("operation", ""),
                "parent_mutations": d.get("parent_mutations", ""),
                "parent_reward": d.get("parent_reward"),
                "secondary_parent_mutations": d.get("secondary_parent_mutations", ""),
                "secondary_parent_reward": d.get("secondary_parent_reward"),
            })
        payload.append(item)
    return payload


DEFENDER_OUTPUT_SCHEMA = {
    "defenses": [
        {
            "name": "design_name",
            "argument": "mechanistic / structural / literature-grounded reason this design should work",
            "acknowledged_weakness": "optional brief honest acknowledgment of one limitation, or empty string",
        }
    ],
}

def make_defender_prompt(designs, attacker_critiques=None, decision_context=None):
    payload = {
        "protein": CONFIG["display_name"],
        "mutation_notation": MUTATION_NOTATION,
        "wild_type_indexed_map": WT_MAP,
        "designs": make_debate_payload_for_designs(designs, bool(decision_context)),
        "role": "defender",
        "instructions": [
            f"""
# Role and Objective
Provide a mechanistic rationale for each design, explaining why it is likely to improve `{CONFIG['function']}`.
# Instructions
- Ground each argument in chemistry, structure, biophysics, and literature analogies.
- Be specific: name residues, interaction networks, positions, and mechanisms.
- Avoid generic statements such as "these mutations have been studied."
- Cite the specific structural and functional logic behind each design.
# Verbosity
- Be concise by default, but include enough detail to make the mechanistic reasoning concrete and specific."""
        ],
        "output_schema": DEFENDER_OUTPUT_SCHEMA,
    }
    if attacker_critiques:
        payload["attacker_critiques_to_rebut"] = attacker_critiques
        payload["instructions"].append("This is your REBUTTAL turn — directly respond to the attacker's specific points per design.")
    if decision_context:
        payload["historical_reward_evidence"] = decision_context
        payload["instructions"].append(
            "Use historical rewards as empirical evidence. Do not claim that any current unscored option "
            "already has a known reward, and distinguish observed reward evidence from protein priors."
        )
    return json.dumps(payload, indent=2)


ATTACKER_OUTPUT_SCHEMA = {
    "attacks": [
        {
            "name": "design_name",
            "weakness_score": "high | medium | low (how serious are the flaws?)",
            "specific_flaws": [
                "flaw 1 citing specific residue + mechanism (e.g., 'V163P breaks helix αE: Pro is helix-breaker in middle of α-helix')",
                "flaw 2 ...",
            ],
            "likely_failure_mode": "if this design fails in wet lab, what specific structural/functional consequence is most likely?",
        }
    ],
}

def make_attacker_prompt(designs, defender_arguments, decision_context=None):
    payload = {
        "protein": CONFIG["display_name"],
        "mutation_notation": MUTATION_NOTATION,
        "wild_type_indexed_map": WT_MAP,
        "designs": make_debate_payload_for_designs(designs, bool(decision_context)),
        "defender_arguments": defender_arguments,
        "role": "attacker",
        "instructions": [
            f"""
# Role and Objective
Assess each design by identifying substantive structural, mechanistic, or biophysical weaknesses.
# Instructions
- For each design, find substantive structural, mechanistic, or biophysical weaknesses.
- Be skeptical: your role is to predict wet-lab failure, not to be charitable.
- Use only evidence actually supplied in this prompt. Never invent a score for a current unscored candidate.
## Requirements for Each `specific_flaw`
- Cite the residue and position.
- Explain the structural or chemical mechanism.
- State the predicted consequence.
# Examples
## Strong examples
- `L201D` introduces a charged residue into the hydrophobic core (`V12`, `L62`, `F123` cluster), likely destabilizing the fold by 2-3 kcal/mol.
- Mutation set has `F64L+S65T` but also `K80E`: charge inversion near the chromophore environment likely shifts excitation spectrum and reduces brightness.
## Weak examples to avoid
- "This mutation might cause problems." — no mechanism.
- "L201D looks unnatural." — no consequence.
# Verbosity
- Be concise, but ensure every flaw includes residue/position, mechanism, and consequence."""
        ],
        "output_schema": ATTACKER_OUTPUT_SCHEMA,
    }
    if decision_context:
        payload["historical_reward_evidence"] = decision_context
        payload["instructions"].append(
            "Use historical rewards to challenge unsupported novelty and detect mutations or motifs "
            "that repeatedly underperformed; current options remain unscored."
        )
        if decision_context.get("revision_mode"):
            payload["instructions"].append(
                "For every criticized design, state a concrete mutation-level counterfactual fix "
                "that would remain within its supplied search operation and parent lineage."
            )
    return json.dumps(payload, indent=2)


CRITIC_OUTPUT_SCHEMA = {
    "analyses": [
        {
            "name": "design_name",
            "supporting_mechanism": "strongest residue-specific mechanism by which the design may improve function",
            "main_risk": "strongest residue-specific structural, biophysical, or mechanistic objection",
            "likely_failure_mode": "most likely concrete consequence if the design fails",
            "uncertainty": "important missing structural or empirical information, or empty string",
        }
    ],
}


def make_critic_prompt(designs, decision_context=None):
    payload = {
        "protein": CONFIG["display_name"],
        "target_function": CONFIG["function"],
        "mutation_notation": MUTATION_NOTATION,
        "wild_type_indexed_map": WT_MAP,
        "designs": make_debate_payload_for_designs(designs, bool(decision_context)),
        "role": "balanced_critic",
        "instructions": [
            "Analyze every design exactly once using the output schema.",
            "Give one strongest supporting mechanism and one strongest specific risk per design.",
            "Tie claims to named mutations and predicted structural or functional consequences.",
            "Distinguish supplied observations from inference and state important uncertainty.",
            "Do not rank, select, revise, or invent replacement candidates.",
        ],
        "output_schema": CRITIC_OUTPUT_SCHEMA,
    }
    if decision_context:
        payload["historical_reward_evidence"] = decision_context
        payload["instructions"].append(
            "Use historical rewards only as evidence about previously scored designs or motifs; "
            "all current candidates remain unscored."
        )
    return json.dumps(payload, indent=2)


JUDGE_OUTPUT_SCHEMA = {
    "verdicts": [
        {
            "name": "design_name",
            "verdict": "keep | revise | reject",
            "rationale": "brief synthesis of defender + attacker, citing specific points that decided the verdict",
            "revision_instructions": "if verdict=revise: specific instructions for the Proposer (which mutations to remove/change/add). If keep or reject, empty string.",
        }
    ],
    "global_lesson": "one short sentence summarizing the most important takeaway for the Proposer's next round",
}

def make_judge_prompt(designs, defender_opening, attacker_critiques, defender_rebuttal,
                      decision_context=None):
    if decision_context and decision_context.get("revision_mode"):
        schema = {
            "decisions": [{
                "name": "exact current design name",
                "action": "keep | revise",
                "revised_mutations": ["A1V"],
                "rationale": "reward- and debate-grounded reason for keeping or making this exact change",
            }],
            "global_lesson": "one short evidence-grounded lesson",
        }
        payload = {
            "protein": CONFIG["display_name"],
            "mutation_notation": MUTATION_NOTATION,
            "wild_type_indexed_map": WT_MAP,
            "designs": make_debate_payload_for_designs(designs, True),
            "shared_reward_context": decision_context,
            "defender_opening": defender_opening,
            "attacker_critiques": attacker_critiques,
            "defender_rebuttal": defender_rebuttal,
            "instructions": [
                f"Return exactly one decision for each of the {len(designs)} current designs.",
                "All current designs are unscored. Never invent or imply a true current-candidate reward.",
                "Use only paid historical rewards, parent rewards, supplied additive-surrogate evidence, "
                "and specific protein reasoning.",
                "For action=keep, copy the current mutations exactly into revised_mutations.",
                "For action=revise, change the mutation set directly, but preserve the design's search "
                "operation, parent distance, required position, mutation-count range, and protected sites.",
                "Never revise a candidate back to a previously scored mutation set, including its parent. "
                "If the safest alternative is already in historical_top_designs or "
                "historical_bottom_designs, keep the current novel candidate instead.",
                "Revise only when the additive surrogate predicts no decrease and the revision does not "
                "reduce observed-mutation coverage; otherwise keep the Proposer candidate.",
                "Keep candidates with operation=surrogate_recombine unchanged; that slot is already the "
                "controller's quantitative recommendation.",
                "Do not collapse distinct branches into the same mutation set.",
                "A revised candidate has no observed reward until the single end-of-round reward batch.",
            ],
            "output_schema": schema,
        }
        return json.dumps(payload, indent=2)
    if decision_context and decision_context.get("selection_mode"):
        groups = []
        for design in designs:
            group = design.get("option_group", design.get("search_slot", ""))
            if group not in groups:
                groups.append(group)
        schema = {
            "selections": [{
                "slot_id": "exact option_group",
                "selected_name": "exact name of one option in that group",
                "rationale": "why this option is preferable using historical reward evidence and debate",
            }],
            "global_lesson": "one short evidence-grounded lesson",
        }
        payload = {
            "protein": CONFIG["display_name"],
            "mutation_notation": MUTATION_NOTATION,
            "wild_type_indexed_map": WT_MAP,
            "designs": make_debate_payload_for_designs(designs, True),
            "historical_reward_evidence": decision_context,
            "defender_opening": defender_opening,
            "attacker_critiques": attacker_critiques,
            "defender_rebuttal": defender_rebuttal,
            "instructions": [
                f"Select exactly one candidate from each of these search slots: {groups}.",
                "selected_name must exactly match a candidate name in the corresponding option_group.",
                "The candidates are not yet scored. Use only prior-round rewards, parent rewards, "
                "mechanistic reasoning, and the debate; never invent a current-candidate reward.",
                "Do not rewrite mutations. Selection must preserve the controller's validated lineage.",
                f"Return exactly {N_DESIGNS_PER_ROUND} selections, one per slot.",
            ],
            "output_schema": schema,
        }
        return json.dumps(payload, indent=2)
    payload = {
        "protein": CONFIG["display_name"],
        "mutation_notation": MUTATION_NOTATION,
        "wild_type_indexed_map": WT_MAP,
        "designs": make_debate_payload_for_designs(designs, bool(decision_context)),
        "defender_opening": defender_opening,
        "attacker_critiques": attacker_critiques,
        "defender_rebuttal": defender_rebuttal,
        "instructions": [
            f"""
# Objective
Assess each proposed design and assign exactly one verdict: `keep`, `revise`, or `reject`.
# Instructions
- For each of the `{len(designs)}` designs, provide one of three verdicts: `keep`, `revise`, or `reject`.
- Weigh argument specificity carefully: a specific residue-level critique outweighs a generic defense, and a specific mechanism outweighs vague concern.
- For `revise` verdicts, provide concrete `revision_instructions` that name which mutation to change and what to change it to.
- For `reject` verdicts, the Proposer will generate a fresh replacement.
- Ensure the final commit set contains exactly `{N_DESIGNS_PER_ROUND}` designs after revisions and replacements."""
        ],
        "output_schema": JUDGE_OUTPUT_SCHEMA,
    }
    if decision_context and decision_context.get("advisory_mode"):
        payload["historical_reward_evidence"] = decision_context
        payload["instructions"].extend([
            "Use the paid historical rewards, parent rewards, additive-surrogate summary, and debate "
            "to diagnose each current candidate; current candidates remain unscored.",
            "Your verdict is advisory: do not create revised mutations and do not imply that the "
            "controller will remove or overwrite any current search branch.",
        ])
    return json.dumps(payload, indent=2)


def make_revise_prompt(history_df, verdicts, current_designs, cumulative_lessons=None, invalid_feedback=None,
                       experiential_knowledge=None, extra_avoid=None):
    p = copy.deepcopy(BASE_PROPOSER_PROMPT)
    p["next_instruction"] = (
        f"Apply the Judge's verdicts to produce the FINAL {N_DESIGNS_PER_ROUND} mutation sets to commit. "
        "For 'keep' designs: return them unchanged. "
        "For 'revise' designs: apply the revision_instructions exactly. "
        "For 'reject' designs: replace with a fresh proposal that addresses the criticism. "
        f"Do not collapse the batch to one best-looking consensus design; preserve {N_DESIGNS_PER_ROUND} distinct mutation sets. "
        "When generating REPLACEMENTS for 'reject' designs, treat experiential_knowledge as priors NOT constraints — "
        "the replacement may explore positions or mechanisms NOT yet covered in EK if that better addresses the critique. "
        "If two designs have become identical, deliberately diversify one or both of them."
    )
    p["judge_verdicts"] = verdicts
    p["current_designs"] = [
        {"name": d["name"], "mutations": d["mutations"], "rationale": d.get("rationale", "")}
        for d in current_designs
    ]
    avoid = _avoid_list(history_df, extra_avoid)
    if avoid:
        p["previously_proposed_sets_avoid_exact_repeat"] = avoid
    if USE_CAI_PIPELINE:
        if experiential_knowledge:
            p["experiential_knowledge"] = ek_contents_for_reasoning(experiential_knowledge)
    else:
        if cumulative_lessons:
            p["lessons_learned_from_prior_rounds"] = cumulative_lessons
    if invalid_feedback:
        p["validation_errors_to_fix"] = invalid_feedback
    return json.dumps(p, indent=2)


# ----- Reflector prompt -----

REFLECTOR_OUTPUT_SCHEMA = {
    "new_lessons": [
        "concrete lesson 1 — specific, actionable, additive (e.g., 'M153P consistently fails in revise verdicts; prefer M153L or M153T for chromophore-adjacent helix flexibility')",
        "concrete lesson 2 — ...",
    ],
    "summary_for_proposer": "one or two sentences distilling what to try next round",
}

def make_reflector_prompt(round_num, committed_designs_with_scores, judge_verdicts, prior_lessons):
    payload = {
        "protein": CONFIG["display_name"],
        "mutation_notation": MUTATION_NOTATION,
        "round_number": round_num,
        "committed_designs": [
            {
                "name": d["name"],
                "mutations": d["mutations"],
                "mlp_score": round(float(d.get("score", float("nan"))), 3) if d.get("score") is not None else None,
                "judge_verdict": d.get("final_verdict", ""),
                "judge_rationale": d.get("judge_rationale", ""),
                "rationale": d.get("rationale", ""),
            }
            for d in committed_designs_with_scores
        ],
        "judge_full_verdicts_this_round": judge_verdicts,
        "prior_lessons_learned": prior_lessons,
        "instructions": [
            f"""
# Objective
Apply the Judge's verdicts to produce the final `{N_DESIGNS_PER_ROUND}` mutation sets to commit.
# Instructions
- For designs marked `keep`, return them unchanged.
- For designs marked `revise`, apply the `revision_instructions` exactly.
- For designs marked `reject`, replace each one with a fresh proposal that addresses the criticism.
- Preserve {N_DESIGNS_PER_ROUND} distinct mutation sets; do not collapse the batch into a single best-looking consensus design.
- If any two designs have become identical, deliberately diversify one or both of them.
## Replacement Guidance for `reject` Designs
- Treat `experiential_knowledge` as priors, not constraints.
- A replacement may explore positions or mechanisms not yet covered in `experiential_knowledge` if doing so better addresses the critique.
# Output Requirements
- Return the final `{N_DESIGNS_PER_ROUND}` mutation sets to commit."""
        ],
        "output_schema": REFLECTOR_OUTPUT_SCHEMA,
    }
    return json.dumps(payload, indent=2)


# =============================================================================
# Cai-style Stage 1 (Summarizer) and Stage 2 (Library Editor) prompts/builders.
# Used only when USE_CAI_PIPELINE is True. Stage 1 does not see the current
# candidate's score, although reward-aware debate may cite paid historical scores.
# =============================================================================

SUMMARIZER_SYSTEM = f"""
You are the SUMMARIZER in a protein-design pipeline working on {CONFIG['display_name']}.
For one candidate design at a time you receive the original proposal, the final committed design, and the
round's debate slice for that design (Defender argument, Attacker critique, Judge verdict + rationale).
You do not see the current candidate's reward-model score. Historical paid scores may appear in the debate;
do not confuse those historical observations with a measured score for the current candidate. Produce a
structured summary capturing what was tried, whether the Judge changed it, the strongest argument for it,
the strongest argument against it, and the Judge's reasoning. Be specific (cite residues / mechanisms).
Return ONLY valid JSON. No markdown fences. Return exactly the requested JSON output and nothing else. Base the summary only on the provided design and debate content; do not guess or add unsupported facts. If required detail is missing, leave the relevant field empty or null rather than inferring it. Prefer concise, information-dense wording, and before finalizing, verify that the JSON is valid and that every claim is grounded in the input.
"""

SUMMARIZER_OUTPUT_SCHEMA = {
    "name": "design_name",
    "strategy": "1-2 sentence description of the design's mutation strategy / hypothesis",
    "key_defense": "the single strongest mechanistic argument the Defender made (or '' if none)",
    "key_critique": "the single strongest specific weakness the Attacker raised (or '' if none)",
    "judge_assessment": "the Judge's verdict and the most decisive reason given",
}


def _as_dict(x):
    """Coerce LLM output to a dict; return {} if x is None, a list, or other non-dict.
    This is the single defense against LLMs that occasionally return a bare JSON array
    where the schema expected an object."""
    return x if isinstance(x, dict) else {}


def _slice_per_design(per_design_list, design_name, key="name"):
    """Find the entry in per_design_list (e.g., defender.defenses, attacker.attacks) matching design_name.
    3-pass: exact -> normalized -> first-unmatched.  Returns None if list empty or no dict items."""
    if not per_design_list:
        return None
    # Filter to dict items only — LLM may emit malformed entries as strings or lists.
    items = [it for it in per_design_list if isinstance(it, dict)]
    if not items:
        return None
    # Pass 1: exact
    for item in items:
        if item.get(key) == design_name:
            return item
    # Pass 2: normalized
    target = _normalize_name(design_name)
    for item in items:
        if _normalize_name(item.get(key, "")) == target:
            return item
    return None  # caller handles


def make_summarizer_prompt(design, defender_opening, attacker_critiques, judge_output):
    """Per-design pre-score summary input. The current MLP score is not included."""
    design    = _as_dict(design)
    name      = design.get("name", "")
    def_entry = _slice_per_design(_as_dict(defender_opening).get("defenses", []), name)
    atk_entry = _slice_per_design(_as_dict(attacker_critiques).get("attacks", []), name)
    jdg_entry = _slice_per_design(_as_dict(judge_output).get("verdicts", []), name)
    payload = {
        "protein": CONFIG["display_name"],
        "mutation_notation": MUTATION_NOTATION,
        "design": {
            "name": name,
            "original_mutations": parse_mutations(
                design.get("original_mutations") or design.get("mutations", [])),
            "final_committed_mutations": design.get("mutations", []),
            "judge_revision_action": design.get("revision_action", ""),
            "proposer_rationale": design.get("rationale", ""),
        },
        "debate_for_this_design": {
            "defender_argument": _as_dict(def_entry).get("argument", ""),
            "defender_acknowledged_weakness": _as_dict(def_entry).get("acknowledged_weakness", ""),
            "attacker_weakness_score": _as_dict(atk_entry).get("weakness_score", ""),
            "attacker_specific_flaws": _as_dict(atk_entry).get("specific_flaws", []),
            "attacker_likely_failure_mode": _as_dict(atk_entry).get("likely_failure_mode", ""),
            "judge_verdict": _as_dict(jdg_entry).get("verdict", ""),
            "judge_rationale": _as_dict(jdg_entry).get("rationale", ""),
        },
        "instructions": [
            "Summarize this single design before its current score is revealed: do NOT speculate about that score.",
            "If original_mutations and final_committed_mutations differ, state the concrete Judge-authored change in strategy.",
            "key_defense: pick the single strongest mechanistic point from defender_argument (verbatim or paraphrased).",
            "key_critique: pick the single most specific flaw from attacker_specific_flaws.",
            "judge_assessment: combine judge_verdict + one-clause reason from judge_rationale.",
            "Return exactly these fields in this order. Keep each field <= 2 sentences. Be concrete (residue, mechanism, position). Prefer concise, information-dense writing. If a required source field is missing or empty, do not guess; use 'not provided'."
        ],
        "output_schema": SUMMARIZER_OUTPUT_SCHEMA,
    }
    return json.dumps(payload, indent=2)


LIBRARY_EDITOR_SYSTEM = f"""
You are the LIBRARY EDITOR for a bounded rolling experiential_knowledge (EK) over {CONFIG['display_name']} design rounds.
You maintain at most {{EK_MAX}} concise lessons. After each round you receive:
• {{G}} per-design reward-blind summaries (Summarizer output)
• Their MLP scores (now revealed — use them to do winner-vs-loser group comparison)
• The current EK (list of strings)
Your job is to REWRITE the EK to reflect the strongest cumulative evidence:
• ADD new lessons supported by the current round's winner-vs-loser signal.
• MODIFY existing lessons whose phrasing is too vague or now needs refinement.
• DELETE lessons contradicted or unsupported by this round.
PHRASING RULE (very important):
Phrase each entry as an OBSERVATION of evidence, NOT as a COMMAND or recommendation.
GOOD: "L6I + M37L + M53L scored 3.6 in round 3 (strongest combination so far at this scaffold)."
GOOD: "N64K scored worst in round 1; introducing new basic charge at this surface site
may disrupt local H-bond geometry."
BAD: "Favor L6I + M37L + M53L." / "Best scaffold is X." / "Use Y." / "Avoid Z."
Avoid the words: 'best', 'favor', 'prefer', 'should', 'must', 'priority'.
Reason: imperative phrasing collapses downstream exploration. Observations preserve it.
Use only the information provided in the current round inputs and the current EK. Do not invent unsupported mechanisms, entities, or certainty.
If evidence is mixed or weak, phrase the lesson cautiously as an observation or remove it rather than overstating it.
Treat the rewrite as incomplete until every retained entry is still supported, refined, or intentionally removed based on this round.
Before finalizing, verify that every entry is concise, evidence-grounded, non-imperative, and that the output is valid JSON.
Return the FULL new EK as a JSON array of <={{EK_MAX}} short strings.
Return only the array and include no markdown fences or extra text.
""".replace("{EK_MAX}", str(EK_MAX_ENTRIES)).replace("{G}", str(N_DESIGNS_PER_ROUND))

LIBRARY_EDITOR_OUTPUT_SCHEMA = {
    "new_experiential_knowledge": [
        "lesson 1 — concrete, cites residue/mechanism, 1-2 sentences",
        "lesson 2 — ...",
    ],
    "edits_summary": "one-sentence rationale: what was added/modified/deleted and why",
}

EK_PATCH_EDITOR_SYSTEM = f"""
You are the incremental experiential-knowledge editor for {CONFIG['display_name']} protein design.
The library is a bounded collection of observations with stable IDs. After each round, compare the five
reward-scored summaries against the current entries and return only a minimal edit patch. Never return or
rewrite the full library. Untouched entries are preserved automatically by deterministic controller code.

Allowed operations:
- add: provide new evidence-grounded content and omit id;
- replace: provide one existing id and refined content only when new evidence materially changes it;
- delete: provide one existing id only when contradicted, obsolete, or when capacity is needed.

Use the smallest sufficient patch. Do not paraphrase an entry merely for style. To add when the library is
full, explicitly delete an existing ID in the same patch. Phrase content as concise observations, not
commands. Avoid 'best', 'favor', 'prefer', 'should', 'must', and 'priority'. Use only supplied summaries,
scores, and existing entries. `mlp_score` is the newly observed, authoritative outcome: pre-score Defender,
Attacker, and Judge opinions may suggest mechanisms but never determine whether a design succeeded. Every
added or replaced evidence entry must cite the round and at least one numeric MLP score. At minimum, ensure
the current round's highest- and lowest-scoring evidence is represented or update an existing entry that
already represents it. Explicitly note when observed reward contradicts a pre-score verdict. Current-round
winner/loser comparisons are evidence, but do not claim causal mutation effects from confounded
multi-mutation comparisons. Return only valid JSON matching the schema.
"""

EK_PATCH_OUTPUT_SCHEMA = {
    "operations": [
        {"op": "add | replace | delete", "id": "existing EK id for replace/delete; omit for add",
         "content": "required for add/replace; omit for delete",
         "reason": "short evidence-grounded reason for this operation"},
    ],
    "edits_summary": "one sentence describing the minimal patch",
}


def make_library_editor_prompt(round_num, summaries_with_scores, current_ek):
    """Stage 2 input: per-design summaries + their scores + current EK -> rewritten EK."""
    payload = {
        "protein": CONFIG["display_name"],
        "round_number": round_num,
        "designs_this_round": [
            {
                **summary,
                "mlp_score": round(float(score), 3) if score is not None else None,
            }
            for summary, score in summaries_with_scores
        ],
        "current_experiential_knowledge": current_ek or [],
        "instructions": [
            f"Maintain at most {EK_MAX_ENTRIES} entries in new_experiential_knowledge.",
            "Use group-relative comparison: contrast the highest-score design's strategy/defense/critique against the lowest-score design's.",
            "Prefer specific, mechanistic lessons (cite residues/positions/biophysics) over generic advice.",
            "Base every entry only on evidence from this round and retained prior entries still supported by this round; do not guess or invent unsupported lessons.",
            "Drop any prior entry that this round's evidence contradicts or no longer supports.",
            "Merge near-duplicate entries into one tighter entry.",
            "If a prior entry is reinforced by this round, you can keep its wording unchanged.",
            "PHRASING: each entry must be an OBSERVATION of evidence, not a command. "
            "Use forms like 'X scored N in round R' or 'X correlated with low scores' — "
            "NEVER 'favor X', 'best is X', 'use X', 'avoid Y'. Drop words 'best/favor/prefer/should/must/priority'.",
            "Before finalizing, verify that every entry is evidence-grounded, non-prescriptive, deduplicated, and that new_experiential_knowledge does not exceed the entry limit.",
            "edits_summary should be one sentence: e.g., 'Added observation about helix-cap proline at pos 153; dropped vague Ile->Val entry.'",
        ],
        "output_schema": LIBRARY_EDITOR_OUTPUT_SCHEMA,
    }
    return json.dumps(payload, indent=2)


def make_ek_patch_prompt(round_num, summaries_with_scores, current_ek):
    payload = {
        "protein": CONFIG["display_name"],
        "round_number": round_num,
        "designs_this_round": [
            {
                **summary,
                "mlp_score": round(float(score), 3) if score is not None else None,
            }
            for summary, score in summaries_with_scores
        ],
        "current_experiential_knowledge": current_ek,
        "capacity": EK_MAX_ENTRIES,
        "instructions": [
            "Return only operations that are necessary because of current-round evidence.",
            "Existing IDs are immutable handles: use an exact supplied ID for replace/delete.",
            "Untouched entries persist automatically and must not appear in operations.",
            "Never output the full rewritten library.",
            "When at capacity, every add requires a justified delete in the same patch.",
            "Rank the five designs by mlp_score before editing; observed scores override pre-score keep/reject labels.",
            "Make the highest- versus lowest-score comparison explicit and cite round_number plus numeric scores in every added/replaced entry.",
            "Use debate text only to form cautious mechanistic hypotheses around the reward evidence; retain uncertainty for confounded designs.",
        ],
        "output_schema": EK_PATCH_OUTPUT_SCHEMA,
    }
    return json.dumps(payload, indent=2)


# In[8]:


def _propose_with_accumulation(build_prompt, history_df, role_label):
    """FIX ③: run the up-to-MAX_RETRIES proposal loop but KEEP the valid designs found on each
    attempt and only re-request the shortfall, instead of discarding a near-complete batch and
    starting from scratch. `build_prompt(invalid_feedback, extra_avoid_muts) -> user_prompt`; the
    already-accepted designs are passed both as extra_avoid (so the model is TOLD to avoid them)
    and via _augment_history (so the validator REJECTS re-proposals of them).
    Returns (designs, filled); filled is True iff N_DESIGNS_PER_ROUND was reached. Raises only if
    not a single valid design was produced across all attempts."""
    invalid_feedback = None
    accumulated, acc_sigs, errors = [], set(), []
    for attempt in range(1, MAX_RETRIES + 1):
        t0 = time.time()
        acc_muts = [", ".join(d["mutations"]) for d in accumulated]
        _log(f"    {role_label} attempt {attempt}... (have {len(accumulated)}/{N_DESIGNS_PER_ROUND})")
        output = call_llm_json(proposer_llm, system_prompt=PROPOSER_SYSTEM,
                               user_prompt=build_prompt(invalid_feedback, acc_muts))
        _log(f"    {role_label} responded in {time.time()-t0:.1f}s")
        valid, errors = validate_proposer_output(output,
                                                 previous_history=_augment_history(history_df, accumulated))
        added = 0
        for v in valid:
            if v["mutation_signature"] not in acc_sigs:
                acc_sigs.add(v["mutation_signature"])
                accumulated.append(v)
                added += 1
        if len(accumulated) >= N_DESIGNS_PER_ROUND:
            return accumulated[:N_DESIGNS_PER_ROUND], True
        invalid_feedback = errors
        _log(f"    {role_label}: kept {len(accumulated)}/{N_DESIGNS_PER_ROUND} (+{added} this try); "
             f"reprompting. reasons={_reason_counts(errors)}")
    if accumulated:
        _log(f"    {role_label}: using {len(accumulated)}/{N_DESIGNS_PER_ROUND} after {MAX_RETRIES} retries "
             f"(under-filled round). reasons={_reason_counts(errors)}")
        return accumulated, False
    raise RuntimeError(f"{role_label} failed after {MAX_RETRIES} attempts "
                       f"(reasons={_reason_counts(errors)}): {errors}")


def propose_designs(history_df, cumulative_lessons=None, experiential_knowledge=None):
    """Step 1: Proposer outputs N designs. FIX ③: valid designs are accumulated across retries."""
    def build(invalid_feedback, extra_avoid):
        return make_proposer_prompt(history_df, cumulative_lessons, invalid_feedback,
                                    experiential_knowledge=experiential_knowledge, extra_avoid=extra_avoid)
    designs, _ = _propose_with_accumulation(build, history_df, "Proposer")
    return designs


def make_mcts_proposer_prompt(history_df, slots, cumulative_lessons=None,
                              experiential_knowledge=None, invalid_feedback=None,
                              accepted_slots=None, decision_context=None):
    """Add enforceable tree-search assignments to the ordinary ProteinMEM context."""
    from mcts_proteinmem.principled_three_branch import proposer_visible_slot

    base = json.loads(make_proposer_prompt(
        history_df, cumulative_lessons, invalid_feedback=None,
        experiential_knowledge=experiential_knowledge,
    ))
    accepted_slots = set(accepted_slots or [])
    pending = [
        proposer_visible_slot(slot)
        for slot in slots if slot["slot_id"] not in accepted_slots
    ]
    if ((KERNEL_UCB_SELECT or ADDITIVE_THOMPSON_SELECT
            or EXP3_PROPOSAL_ALLOCATION or DPP_PARENT_PORTFOLIO
            or EXCHANGEABLE_EPSILON_PORTFOLIO or EXCHANGEABLE_BOUNDED_PORTFOLIO
            or IID_JOINT_EPSILON_PORTFOLIO or TOPOLOGY_THOMPSON_PORTFOLIO
            or TOPOLOGY_THOMPSON_ESS_PORTFOLIO
            or TEMPERED_DIVERSITY_PORTFOLIO
            or ESS_TEMPERED_DIVERSITY_PORTFOLIO or RESERVED_ESS_PORTFOLIO
            or REWARD_GATED_DIVERSITY_PORTFOLIO
            or THREE_OBJECTIVE_DIVERSITY_PORTFOLIO
            or JOINT_ESS_EDIT_PORTFOLIO or SHARED_NEW_POSITION_PORTFOLIO
            or LINEAGE_MOMENTUM_PORTFOLIO)
            and history_df is not None and not history_df.empty):
        base["task"]["objective"] = (
            "Generate one distinct mutation set for every pending search assignment. "
            f"Each set must contain {MUT_COUNT_PHRASE} distinct single-site substitutions."
        )
        base["rules"]["constraints"] = [
            rule for rule in base["rules"]["constraints"]
            if rule != f"Return exactly {N_DESIGNS_PER_ROUND} designs."
        ]
        base["rules"]["constraints"].append(
            f"Return exactly {len(pending)} designs, one for every pending slot_id."
        )
        if "diversity_constraints" in base["rules"]:
            base["rules"]["diversity_constraints"] = [
                "Keep the pending alternatives mechanistically distinct; do not collapse them "
                "into duplicate mutation sets.",
                "It is acceptable for strong mutations to appear in multiple designs, but each "
                "complete mutation set must be unique.",
            ]
    base["search_policy"] = {
        "mode": "MCTS-lite multi-root allocation",
        "objective": "Fill the assigned search branches with distinct legal candidates.",
        "assignments_pending": pending,
        "hard_rules": [
            "Return exactly one design for every pending slot_id and no designs for already accepted slots.",
            "Copy each slot_id exactly into its design.",
            "For a local slot, retain the parent except for the permitted number of changed sequence positions.",
            "For global_explore, develop an independent mechanistic hypothesis rather than editing the best parent.",
            "A required_new_positions list means the design must mutate at least one listed position.",
            "When assignments share an option_group, make their mutation sets genuinely distinct; "
            "never duplicate one option under several slot_id values.",
        ],
    }
    base["next_instruction"] = f"Fill the {len(pending)} pending search assignments exactly once each."
    if decision_context:
        base["shared_reward_context"] = decision_context
        base["search_policy"]["hard_rules"].append(
            "Use the shared paid-reward and surrogate evidence, but do not invent rewards for unscored designs."
        )
    base["output_schema"] = {"designs": [{
        "slot_id": "exact slot_id from assignments_pending",
        "name": "short_variant_name",
        "mutations": ["A1V"],
        "rationale": "branch-specific mechanistic hypothesis and why this is a useful comparison",
    }]}
    if invalid_feedback:
        base["validation_errors_to_fix"] = invalid_feedback
    return json.dumps(base, indent=2)


def propose_mcts_designs(history_df, cumulative_lessons=None, experiential_knowledge=None,
                         decision_context=None):
    """Fill five heterogeneous tree-search slots, with hard validation and auditable fallback."""
    records = history_df.to_dict("records") if history_df is not None and not history_df.empty else []
    slots = build_mcts_slots(
        records, len(WT), PROTECTED_POSITIONS, cross_root=_ARGS.cross_root,
        adaptive_beam=_ARGS.adaptive_beam, balanced_portfolio=_ARGS.balanced_portfolio,
        archive_surrogate=_ARGS.archive_surrogate,
        archive_cross_root_hybrid=_ARGS.archive_cross_root_hybrid,
        unrestricted_slot_chemistry=_ARGS.unrestricted_slot_chemistry,
        local_position_widening=LOCAL_POSITION_WIDENING,
        prior_anchor_positions=PRIOR_ANCHOR_POSITIONS,
        prior_anchor_warmup=PRIOR_ANCHOR_WARMUP,
        prior_anchor_targets=PRIOR_ANCHOR_TARGETS,
        slot2_count_expansion=_ARGS.slot2_count_expansion,
        max_mutations=MAX_MUT,
        unified_parent_acquisition=_ARGS.unified_parent_acquisition,
        explicit_edit_contracts=_ARGS.explicit_edit_contracts,
        unified_parent_visit_weight=_ARGS.unified_parent_visit_weight,
        unified_parent_position_weight=_ARGS.unified_parent_position_weight,
        unified_parent_slot2_visit_weight=_ARGS.unified_parent_slot2_visit_weight,
        unified_parent_slot2_position_weight=_ARGS.unified_parent_slot2_position_weight,
        unified_parent_slot3_visit_weight=_ARGS.unified_parent_slot3_visit_weight,
        unified_parent_slot3_position_weight=_ARGS.unified_parent_slot3_position_weight,
        unified_parent_strong_frontier_first=_ARGS.unified_parent_strong_frontier_first,
        unified_slot2_max_distance=_ARGS.unified_slot2_max_distance,
        unified_slot2_wide_until_round=_ARGS.unified_slot2_wide_until_round,
        unified_slot2_forced_wide_until_round=_ARGS.unified_slot2_forced_wide_until_round,
        chemistry_stratified_portfolio=_ARGS.chemistry_stratified_portfolio,
        chemistry_bandit_portfolio=_ARGS.chemistry_bandit_portfolio,
        chemistry_bandit_start_round=_ARGS.chemistry_bandit_start_round,
        hierarchical_thompson=_ARGS.hierarchical_thompson,
        hierarchical_ucb=_ARGS.hierarchical_ucb,
        hierarchical_coarse_classes=_ARGS.hierarchical_coarse_classes,
        hierarchical_posterior_residue=_ARGS.hierarchical_posterior_residue,
        hierarchical_five_exchangeable=_ARGS.hierarchical_five_exchangeable,
        exchangeable_epsilon_portfolio=EXCHANGEABLE_EPSILON_PORTFOLIO,
        exchangeable_bounded_portfolio=EXCHANGEABLE_BOUNDED_PORTFOLIO,
        u3_parent_bounded_edit=U3_PARENT_BOUNDED_EDIT,
        u3_soft_depth_balance=U3_SOFT_DEPTH_BALANCE,
        u3_soft_topology_balance=U3_SOFT_TOPOLOGY_BALANCE,
        u3_hard_relocation_balance=U3_HARD_RELOCATION_BALANCE,
        iid_joint_epsilon_portfolio=IID_JOINT_EPSILON_PORTFOLIO,
        topology_thompson_portfolio=TOPOLOGY_THOMPSON_PORTFOLIO,
        topology_thompson_ess_portfolio=TOPOLOGY_THOMPSON_ESS_PORTFOLIO,
        tempered_diversity_portfolio=TEMPERED_DIVERSITY_PORTFOLIO,
        ess_tempered_diversity_portfolio=ESS_TEMPERED_DIVERSITY_PORTFOLIO,
        reserved_ess_portfolio=RESERVED_ESS_PORTFOLIO,
        reward_gated_diversity_portfolio=REWARD_GATED_DIVERSITY_PORTFOLIO,
        three_objective_diversity_portfolio=THREE_OBJECTIVE_DIVERSITY_PORTFOLIO,
        joint_ess_edit_portfolio=JOINT_ESS_EDIT_PORTFOLIO,
        shared_new_position_portfolio=SHARED_NEW_POSITION_PORTFOLIO,
        lineage_momentum_portfolio=LINEAGE_MOMENTUM_PORTFOLIO,
        isotonic_headroom_portfolio=ISOTONIC_HEADROOM_PORTFOLIO,
        incumbent_exceedance_portfolio=INCUMBENT_EXCEEDANCE_PORTFOLIO,
        empirical_ei_portfolio=EMPIRICAL_EI_PORTFOLIO,
        lexicographic_exceedance_portfolio=LEXICOGRAPHIC_EXCEEDANCE_PORTFOLIO,
        geometry_conditioned_portfolio=GEOMETRY_CONDITIONED_PORTFOLIO,
        no_parent_exploration_portfolio=NO_PARENT_EXPLORATION_PORTFOLIO,
        soft_pareto_geometry_portfolio=SOFT_PARETO_GEOMETRY_PORTFOLIO,
        topology_semantic_prompt_portfolio=TOPOLOGY_SEMANTIC_PROMPT_PORTFOLIO,
        median_maxmin_geometry_portfolio=MEDIAN_MAXMIN_GEOMETRY_PORTFOLIO,
        quartile_maxmin_geometry_portfolio=QUARTILE_MAXMIN_GEOMETRY_PORTFOLIO,
        ess_exploit_geometry_portfolio=ESS_EXPLOIT_GEOMETRY_PORTFOLIO,
        mode_conditioned_max_geometry_portfolio=(
            MODE_CONDITIONED_MAX_GEOMETRY_PORTFOLIO
        ),
        single_residue_refinement_portfolio=SINGLE_RESIDUE_REFINEMENT_PORTFOLIO,
        active_topology_instruction_portfolio=ACTIVE_TOPOLOGY_INSTRUCTION_PORTFOLIO,
        joint_action_beta_ucb_portfolio=JOINT_ACTION_BETA_UCB_PORTFOLIO,
        task_calibrated_stratified=TASK_CALIBRATED_STRATIFIED,
        task_relocation_share=TASK_RELOCATION_SHARE,
        continuous_stagnation_tempering=CONTINUOUS_STAGNATION_TEMPERING,
        protected_core_residual_tempering=PROTECTED_CORE_RESIDUAL_TEMPERING,
        stagnation_ess_min=STAGNATION_ESS_MIN,
        stagnation_ess_max=STAGNATION_ESS_MAX,
        stagnation_ess_scale=STAGNATION_ESS_SCALE,
        task_diverse_visit_weight=TASK_DIVERSE_VISIT_WEIGHT,
        task_diverse_position_weight=TASK_DIVERSE_POSITION_WEIGHT,
        dynamic_three_branch_portfolio=DYNAMIC_THREE_BRANCH_PORTFOLIO,
        annealed_core_bridge=ANNEALED_CORE_BRIDGE,
        fixed_three_branch_coverage=FIXED_THREE_BRANCH_COVERAGE,
        covered_residual_three_branch_allocation=(
            COVERED_RESIDUAL_THREE_BRANCH_ALLOCATION
        ),
        refinement_stagnation_three_branch_controller=(
            REFINEMENT_STAGNATION_THREE_BRANCH_CONTROLLER
        ),
        three_branch_counts=THREE_BRANCH_COUNTS,
        ess2_three_branch_parents=ESS2_THREE_BRANCH_PARENTS,
        action_conditional_parent_reuse=ACTION_CONDITIONAL_PARENT_REUSE,
        soft_three_branch_edits=SOFT_THREE_BRANCH_EDITS,
        esm2_diverse_parent=ESM2_DIVERSE_PARENT,
        action_exceedance_reward_parents=ACTION_EXCEEDANCE_REWARD_PARENTS,
        randomized_u3_order=RANDOMIZED_U3_ORDER,
        factorial_parent_edit_portfolio=FACTORIAL_PARENT_EDIT_PORTFOLIO,
        exchangeable_seed=REP_NUMBER or 0,
        hierarchical_seed=REP_NUMBER or 0,
        min_mutations=MIN_MUT,
        wt=WT,
    )
    exp3_allocation_trace = None
    dpp_parent_trace = None
    if DPP_PARENT_PORTFOLIO and records:
        slots, dpp_parent_trace = build_dpp_parent_slots(slots, records)
    if EXP3_PROPOSAL_ALLOCATION and records:
        round_number = int(history_df["round"].max()) + 1
        slots, exp3_allocation_trace = allocate_exp3_slots(
            slots, records, rep=REP_NUMBER or 1, round_id=round_number,
            gamma=EXP3_GAMMA, eta=EXP3_ETA)
    if (KERNEL_UCB_SELECT or ADDITIVE_THOMPSON_SELECT) and records:
        option_count = KERNEL_OPTIONS_PER_SLOT if KERNEL_UCB_SELECT else 2
        slots = expand_slots_for_kernel_options(slots, option_count)
    if COUNCIL_SELECT:
        expanded = []
        for slot in slots:
            option_count = 1 if slot["operation"] == "surrogate_recombine" else 2
            for option_index in range(1, option_count + 1):
                option = copy.deepcopy(slot)
                option["option_group"] = slot["slot_id"]
                option["option_index"] = option_index
                option["slot_id"] = f"{slot['slot_id']}__option{option_index}"
                expanded.append(option)
        slots = expanded
    slot_map = {s["slot_id"]: s for s in slots}
    previous = set()
    if history_df is not None and not history_df.empty:
        for text_value in history_df["mutations"].dropna():
            previous.add(mcts_signature(text_value))
    accepted, attempts, errors = {}, [], []
    archive_bayesian_trace = None
    surrogate_slot = next((s for s in slots if s["operation"] == "surrogate_recombine"), None)
    reserved_signatures = {
        mcts_signature(slot["reserved_fallback_mutations"])
        for slot in slots if slot.get("reserved_fallback_mutations")
    }
    if surrogate_slot is not None and reserved_signatures:
        surrogate_slot["forbidden_reserved_mutations"] = [
            list(value) for value in sorted(reserved_signatures)
        ]
    if surrogate_slot is not None:
        if ARCHIVE_BAYESIAN_EI:
            proposed, archive_bayesian_trace = select_archive_bayesian_ei(
                records, MIN_MUT, MAX_MUT, previous
            )
        else:
            proposed = archive_surrogate_candidate(
                records, MIN_MUT, MAX_MUT, previous | reserved_signatures,
            )
        if proposed is not None:
            raw = {
                "slot_id": surrogate_slot["slot_id"],
                "name": f"archive_surrogate_r{int(history_df['round'].max()) + 1}",
                "mutations": proposed,
                "rationale": (
                    "In-run Bayesian archive recombination: combines exact mutations observed in "
                    "already scored variants and maximizes expected improvement; no external run "
                    "or additional oracle query was used."
                    if ARCHIVE_BAYESIAN_EI else
                    "In-run ridge surrogate recombination: combines exact mutations observed in "
                    "already scored variants and maximizes the regularized additive prediction; "
                    "no external run or additional oracle query was used."
                ),
            }
            design = validate_design(raw)
            validate_mcts_slot(design, surrogate_slot, MIN_MUT, MAX_MUT, previous)
            design.update({
                "search_slot": surrogate_slot["slot_id"],
                "operation": surrogate_slot["operation"], "parent_mutations": "",
                "parent_reward": None, "secondary_parent_mutations": "",
                "secondary_parent_reward": None, "selection_score": None,
                "tree_depth": int(history_df["round"].max()) + 1,
                "proposal_source": ("in_run_bayesian_archive_ei" if ARCHIVE_BAYESIAN_EI
                                    else "in_run_ridge_surrogate"),
                "option_group": surrogate_slot.get("option_group", surrogate_slot["slot_id"]),
                "option_index": surrogate_slot.get("option_index", 1),
                "policy": surrogate_slot.get("policy", ""),
                "action_key": surrogate_slot.get("action_key", ""),
                **{key: surrogate_slot.get(key) for key in U101_TRACE_FIELDS},
            })
            if ANNEALED_CORE_BRIDGE:
                design.update({
                    "u101_realized_topology": "archive_recombine",
                    "u101_edit_distance": None,
                    "u101_fallback_status": False,
                })
            if archive_bayesian_trace is not None:
                selected = next(row for row in archive_bayesian_trace["candidates"]
                                if row["selected"])
                design.update({
                    "additive_posterior_mean": selected["posterior_mean"],
                    "additive_posterior_std": selected["posterior_std"],
                    "additive_expected_improvement": selected["expected_improvement"],
                    "ei_proposal_kind": "archive_bayesian_ei",
                })
            accepted[surrogate_slot["slot_id"]] = design
    for attempt in range(1, MAX_RETRIES + 1):
        if len(accepted) == len(slots):
            break
        prompt = make_mcts_proposer_prompt(
            history_df, slots, cumulative_lessons, experiential_knowledge,
            invalid_feedback=errors, accepted_slots=accepted,
            decision_context=decision_context,
        )
        t0 = time.time()
        _log(f"    MCTS proposer attempt {attempt}: pending {len(slots) - len(accepted)}/{len(slots)}")
        output = call_llm_json(proposer_llm, PROPOSER_SYSTEM, prompt)
        attempt_record = {"attempt": attempt, "raw_output": output, "validation_errors": []}
        errors = []
        for i, raw in ordered_proposer_designs(
                _as_dict(output).get("designs", []), slots):
            try:
                slot_id = raw.get("slot_id")
                if slot_id not in slot_map:
                    raise ValueError(f"unknown slot_id={slot_id!r}")
                if slot_id in accepted:
                    raise ValueError(f"slot_id={slot_id} was already filled")
                design = validate_design(raw)
                validate_mcts_slot(design, slot_map[slot_id], MIN_MUT, MAX_MUT,
                                   previous | {mcts_signature(x["mutations"]) for x in accepted.values()})
                slot = slot_map[slot_id]
                design.update({
                    "search_slot": slot_id,
                    "operation": slot["operation"],
                    "parent_mutations": ", ".join(slot.get("parent_mutations") or []),
                    "parent_reward": slot.get("parent_reward"),
                    "secondary_parent_mutations": ", ".join(slot.get("secondary_parent_mutations") or []),
                    "secondary_parent_reward": slot.get("secondary_parent_reward"),
                    "selection_score": slot.get("selection_score"),
                    "policy": slot.get("policy", ""),
                    "action_key": slot.get("action_key", ""),
                    "feasible_residue_count": slot.get("feasible_residue_count"),
                    "target_position": slot.get("target_position"),
                    "residue_class": slot.get("required_changed_aa_class", ""),
                    "dropped_position": slot.get("dropped_position"),
                    "tree_depth": int(history_df["round"].max()) + 1 if records else 1,
                    "proposal_source": "llm",
                    "option_group": slot.get("option_group", slot_id),
                    "option_index": slot.get("option_index", 1),
                    "proposal_slot": slot.get("option_group", slot_id),
                    "exp3_arm": slot.get("exp3_arm", ""),
                    "exp3_draw_index": slot.get("exp3_draw_index"),
                    "exp3_probability": slot.get("exp3_probability"),
                    "dpp_parent_rank": slot.get("dpp_parent_rank"),
                    "dpp_quality": slot.get("dpp_quality"),
                    "dpp_logdet": slot.get("dpp_logdet"),
                    "dpp_marginal_gain": slot.get("dpp_marginal_gain"),
                    "exchangeable_parent_mode": slot.get("exchangeable_parent_mode", ""),
                    "exchangeable_distance": slot.get("exchangeable_distance"),
                    "exchangeable_batch_seed": slot.get("exchangeable_batch_seed"),
                    "exchangeable_anchor_position": slot.get(
                        "exchangeable_anchor_position"),
                    "iid_joint_mode": slot.get("iid_joint_mode", ""),
                    "iid_joint_batch_seed": slot.get("iid_joint_batch_seed"),
                    "iid_joint_draw_index": slot.get("iid_joint_draw_index"),
                    "iid_joint_rejection_count": slot.get("iid_joint_rejection_count"),
                    "iid_joint_sampled_class": slot.get("iid_joint_sampled_class", ""),
                    "iid_joint_anchor_position": slot.get("iid_joint_anchor_position"),
                    "ts_parent_mode": slot.get("ts_parent_mode", ""),
                    "ts_topology": slot.get("ts_topology", ""),
                    "ts_batch_seed": slot.get("ts_batch_seed"),
                    "ts_draw_index": slot.get("ts_draw_index"),
                    "ts_rejection_count": slot.get("ts_rejection_count"),
                    "ts_draw_seed": slot.get("ts_draw_seed"),
                    "ts_sampled_class": slot.get("ts_sampled_class", ""),
                    "ts_anchor_position": slot.get("ts_anchor_position"),
                    "u47_parent_mode": slot.get("u47_parent_mode", ""),
                    "u47_epsilon": slot.get("u47_epsilon"),
                    "u47_parent_probability": slot.get("u47_parent_probability"),
                    "u47_topology": slot.get("u47_topology", ""),
                    "u47_distance": slot.get("u47_distance"),
                    "u47_batch_seed": slot.get("u47_batch_seed"),
                    "u47_draw_index": slot.get("u47_draw_index"),
                    "u47_draw_seed": slot.get("u47_draw_seed"),
                    "u47_sampled_class": slot.get("u47_sampled_class", ""),
                    "u47_anchor_position": slot.get("u47_anchor_position"),
                    "u49_parent_mode": slot.get("u49_parent_mode", ""),
                    "u49_epsilon": slot.get("u49_epsilon"),
                    "u49_parent_probability": slot.get("u49_parent_probability"),
                    "u49_topology": slot.get("u49_topology", ""),
                    "u49_distance": slot.get("u49_distance"),
                    "u49_batch_seed": slot.get("u49_batch_seed"),
                    "u49_draw_index": slot.get("u49_draw_index"),
                    "u49_draw_seed": slot.get("u49_draw_seed"),
                    "u49_sampled_class": slot.get("u49_sampled_class", ""),
                    "u49_anchor_position": slot.get("u49_anchor_position"),
                    "u50_parent_mode": slot.get("u50_parent_mode", ""),
                    "u50_epsilon": slot.get("u50_epsilon"),
                    "u50_parent_probability": slot.get("u50_parent_probability"),
                    "u50_topology": slot.get("u50_topology", ""),
                    "u50_distance": slot.get("u50_distance"),
                    "u50_batch_seed": slot.get("u50_batch_seed"),
                    "u50_draw_index": slot.get("u50_draw_index"),
                    "u50_draw_seed": slot.get("u50_draw_seed"),
                    "u50_sampled_class": slot.get("u50_sampled_class", ""),
                    "u50_anchor_position": slot.get("u50_anchor_position"),
                    "u51_parent_mode": slot.get("u51_parent_mode", ""),
                    "u51_epsilon": slot.get("u51_epsilon"),
                    "u51_parent_probability": slot.get("u51_parent_probability"),
                    "u51_topology": slot.get("u51_topology", ""),
                    "u51_distance": slot.get("u51_distance"),
                    "u51_batch_seed": slot.get("u51_batch_seed"),
                    "u51_draw_index": slot.get("u51_draw_index"),
                    "u51_draw_seed": slot.get("u51_draw_seed"),
                    "u51_sampled_class": slot.get("u51_sampled_class", ""),
                    "u51_anchor_position": slot.get("u51_anchor_position"),
                    "u52_parent_mode": slot.get("u52_parent_mode", ""),
                    "u52_epsilon": slot.get("u52_epsilon"),
                    "u52_parent_probability": slot.get("u52_parent_probability"),
                    "u52_topology": slot.get("u52_topology", ""),
                    "u52_distance": slot.get("u52_distance"),
                    "u52_batch_seed": slot.get("u52_batch_seed"),
                    "u52_draw_index": slot.get("u52_draw_index"),
                    "u52_draw_seed": slot.get("u52_draw_seed"),
                    "u52_sampled_class": slot.get("u52_sampled_class", ""),
                    "u52_anchor_position": slot.get("u52_anchor_position"),
                    "u52_momentum_score": slot.get("u52_momentum_score"),
                    "u75_sampled_class": slot.get("u75_sampled_class", ""),
                    "u75_action": slot.get("u75_action", ""),
                    "u75_distance": slot.get("u75_distance"),
                    "u75_parent_normalized_reward": slot.get(
                        "u75_parent_normalized_reward"),
                    "u75_neighbor_count": slot.get("u75_neighbor_count"),
                    "u75_successes": slot.get("u75_successes"),
                    "u75_failures": slot.get("u75_failures"),
                    "u75_posterior_mean": slot.get("u75_posterior_mean"),
                    "u75_posterior_std": slot.get("u75_posterior_std"),
                    "u75_novelty": slot.get("u75_novelty"),
                    "u75_utility": slot.get("u75_utility"),
                    "u75_beta_t": slot.get("u75_beta_t"),
                    "u75_acquisition": slot.get("u75_acquisition"),
                    "u75_batch_seed": slot.get("u75_batch_seed"),
                    "u75_draw_index": slot.get("u75_draw_index"),
                    "u75_token_seed": slot.get("u75_token_seed"),
                    "u75_anchor_position": slot.get("u75_anchor_position"),
                    **{key: slot.get(key) for key in U97_TRACE_FIELDS},
                    **{key: slot.get(key) for key in U101_TRACE_FIELDS},
                    "reserved_fallback_mutations": slot.get(
                        "reserved_fallback_mutations", []),
                })
                if ANNEALED_CORE_BRIDGE:
                    design.update({
                        "u101_realized_topology": slot.get("u101_requested_topology"),
                        "u101_edit_distance": mcts_mutation_distance(
                            slot.get("parent_mutations") or [], design["mutations"]
                        ),
                        "u101_fallback_status": False,
                    })
                accepted[slot_id] = design
            except Exception as exc:
                error = {"design_index": i, "design": raw, "error": str(exc)}
                errors.append(error)
                attempt_record["validation_errors"].append(error)
        attempts.append(attempt_record)
        _log(f"    MCTS proposer responded in {time.time()-t0:.1f}s; "
             f"accepted {len(accepted)}/{len(slots)}")

    fallback_slots = []
    seen = previous | {mcts_signature(x["mutations"]) for x in accepted.values()}
    round_number = int(history_df["round"].max()) + 1 if records else 1
    fallback_order = (
        sorted(slots, key=lambda slot: int(slot.get("u71_original_index", 10**9)))
        if RANDOMIZED_U3_ORDER else slots
    )
    for i, slot in enumerate(fallback_order):
        if slot["slot_id"] in accepted:
            continue
        fallback_index = int(slot.get("u71_original_index", i + 1)) - 1
        raw = mcts_fallback(
            slot, WT, MIN_MUT, MAX_MUT, PROTECTED_POSITIONS, seen,
            seed=(REP_NUMBER or 0) * 100000 + round_number * 100 + fallback_index,
        )
        design = validate_design(raw)
        validate_mcts_slot(design, slot, MIN_MUT, MAX_MUT, seen)
        design.update({
            "search_slot": slot["slot_id"], "operation": slot["operation"],
            "parent_mutations": ", ".join(slot.get("parent_mutations") or []),
            "parent_reward": slot.get("parent_reward"), "selection_score": slot.get("selection_score"),
            "policy": slot.get("policy", ""), "action_key": slot.get("action_key", ""),
            "feasible_residue_count": slot.get("feasible_residue_count"),
            "target_position": slot.get("target_position"),
            "residue_class": slot.get("required_changed_aa_class", ""),
            "dropped_position": slot.get("dropped_position"),
            "secondary_parent_mutations": ", ".join(slot.get("secondary_parent_mutations") or []),
            "secondary_parent_reward": slot.get("secondary_parent_reward"),
            "tree_depth": round_number, "proposal_source": "deterministic_fallback",
            "option_group": slot.get("option_group", slot["slot_id"]),
            "option_index": slot.get("option_index", 1),
            "proposal_slot": slot.get("option_group", slot["slot_id"]),
            "exp3_arm": slot.get("exp3_arm", ""),
            "exp3_draw_index": slot.get("exp3_draw_index"),
            "exp3_probability": slot.get("exp3_probability"),
            "dpp_parent_rank": slot.get("dpp_parent_rank"),
            "dpp_quality": slot.get("dpp_quality"),
            "dpp_logdet": slot.get("dpp_logdet"),
            "dpp_marginal_gain": slot.get("dpp_marginal_gain"),
            "exchangeable_parent_mode": slot.get("exchangeable_parent_mode", ""),
            "exchangeable_distance": slot.get("exchangeable_distance"),
            "exchangeable_batch_seed": slot.get("exchangeable_batch_seed"),
            "exchangeable_anchor_position": slot.get("exchangeable_anchor_position"),
            "iid_joint_mode": slot.get("iid_joint_mode", ""),
            "iid_joint_batch_seed": slot.get("iid_joint_batch_seed"),
            "iid_joint_draw_index": slot.get("iid_joint_draw_index"),
            "iid_joint_rejection_count": slot.get("iid_joint_rejection_count"),
            "iid_joint_sampled_class": slot.get("iid_joint_sampled_class", ""),
            "iid_joint_anchor_position": slot.get("iid_joint_anchor_position"),
            "ts_parent_mode": slot.get("ts_parent_mode", ""),
            "ts_topology": slot.get("ts_topology", ""),
            "ts_batch_seed": slot.get("ts_batch_seed"),
            "ts_draw_index": slot.get("ts_draw_index"),
            "ts_rejection_count": slot.get("ts_rejection_count"),
            "ts_draw_seed": slot.get("ts_draw_seed"),
            "ts_sampled_class": slot.get("ts_sampled_class", ""),
            "ts_anchor_position": slot.get("ts_anchor_position"),
            "u47_parent_mode": slot.get("u47_parent_mode", ""),
            "u47_epsilon": slot.get("u47_epsilon"),
            "u47_parent_probability": slot.get("u47_parent_probability"),
            "u47_topology": slot.get("u47_topology", ""),
            "u47_distance": slot.get("u47_distance"),
            "u47_batch_seed": slot.get("u47_batch_seed"),
            "u47_draw_index": slot.get("u47_draw_index"),
            "u47_draw_seed": slot.get("u47_draw_seed"),
            "u47_sampled_class": slot.get("u47_sampled_class", ""),
            "u47_anchor_position": slot.get("u47_anchor_position"),
            "u49_parent_mode": slot.get("u49_parent_mode", ""),
            "u49_epsilon": slot.get("u49_epsilon"),
            "u49_parent_probability": slot.get("u49_parent_probability"),
            "u49_topology": slot.get("u49_topology", ""),
            "u49_distance": slot.get("u49_distance"),
            "u49_batch_seed": slot.get("u49_batch_seed"),
            "u49_draw_index": slot.get("u49_draw_index"),
            "u49_draw_seed": slot.get("u49_draw_seed"),
            "u49_sampled_class": slot.get("u49_sampled_class", ""),
            "u49_anchor_position": slot.get("u49_anchor_position"),
            "u50_parent_mode": slot.get("u50_parent_mode", ""),
            "u50_epsilon": slot.get("u50_epsilon"),
            "u50_parent_probability": slot.get("u50_parent_probability"),
            "u50_topology": slot.get("u50_topology", ""),
            "u50_distance": slot.get("u50_distance"),
            "u50_batch_seed": slot.get("u50_batch_seed"),
            "u50_draw_index": slot.get("u50_draw_index"),
            "u50_draw_seed": slot.get("u50_draw_seed"),
            "u50_sampled_class": slot.get("u50_sampled_class", ""),
            "u50_anchor_position": slot.get("u50_anchor_position"),
            "u51_parent_mode": slot.get("u51_parent_mode", ""),
            "u51_epsilon": slot.get("u51_epsilon"),
            "u51_parent_probability": slot.get("u51_parent_probability"),
            "u51_topology": slot.get("u51_topology", ""),
            "u51_distance": slot.get("u51_distance"),
            "u51_batch_seed": slot.get("u51_batch_seed"),
            "u51_draw_index": slot.get("u51_draw_index"),
            "u51_draw_seed": slot.get("u51_draw_seed"),
            "u51_sampled_class": slot.get("u51_sampled_class", ""),
            "u51_anchor_position": slot.get("u51_anchor_position"),
            "u52_parent_mode": slot.get("u52_parent_mode", ""),
            "u52_epsilon": slot.get("u52_epsilon"),
            "u52_parent_probability": slot.get("u52_parent_probability"),
            "u52_topology": slot.get("u52_topology", ""),
            "u52_distance": slot.get("u52_distance"),
            "u52_batch_seed": slot.get("u52_batch_seed"),
            "u52_draw_index": slot.get("u52_draw_index"),
            "u52_draw_seed": slot.get("u52_draw_seed"),
            "u52_sampled_class": slot.get("u52_sampled_class", ""),
            "u52_anchor_position": slot.get("u52_anchor_position"),
            "u52_momentum_score": slot.get("u52_momentum_score"),
            "u75_sampled_class": slot.get("u75_sampled_class", ""),
            "u75_action": slot.get("u75_action", ""),
            "u75_distance": slot.get("u75_distance"),
            "u75_parent_normalized_reward": slot.get(
                "u75_parent_normalized_reward"),
            "u75_neighbor_count": slot.get("u75_neighbor_count"),
            "u75_successes": slot.get("u75_successes"),
            "u75_failures": slot.get("u75_failures"),
            "u75_posterior_mean": slot.get("u75_posterior_mean"),
            "u75_posterior_std": slot.get("u75_posterior_std"),
            "u75_novelty": slot.get("u75_novelty"),
            "u75_utility": slot.get("u75_utility"),
            "u75_beta_t": slot.get("u75_beta_t"),
            "u75_acquisition": slot.get("u75_acquisition"),
            "u75_batch_seed": slot.get("u75_batch_seed"),
            "u75_draw_index": slot.get("u75_draw_index"),
            "u75_token_seed": slot.get("u75_token_seed"),
            "u75_anchor_position": slot.get("u75_anchor_position"),
            **{key: slot.get(key) for key in U97_TRACE_FIELDS},
            **{key: slot.get(key) for key in U101_TRACE_FIELDS},
            "reserved_fallback_mutations": slot.get(
                "reserved_fallback_mutations", []),
        })
        if ANNEALED_CORE_BRIDGE:
            design.update({
                "u101_realized_topology": slot.get("u101_requested_topology"),
                "u101_edit_distance": mcts_mutation_distance(
                    slot.get("parent_mutations") or [], design["mutations"]
                ),
                "u101_fallback_status": True,
            })
        accepted[slot["slot_id"]] = design
        seen.add(mcts_signature(design["mutations"]))
        fallback_slots.append(slot["slot_id"])
    ordered = [accepted[s["slot_id"]] for s in slots]
    trace = {"slots": slots, "proposal_attempts": attempts, "fallback_slots": fallback_slots}
    if archive_bayesian_trace is not None:
        trace["archive_bayesian_ei"] = archive_bayesian_trace
    if exp3_allocation_trace is not None:
        trace["exp3_allocation"] = exp3_allocation_trace
    if dpp_parent_trace is not None:
        trace["dpp_parent_selection"] = dpp_parent_trace
    if KERNEL_UCB_SELECT and records:
        selected, acquisition_trace = select_slot_stratified_ucb(
            records, ordered, beta=KERNEL_UCB_BETA)
        selected_ids = {design["search_slot"] for design in selected}
        trace.update({
            "slots": [slot for slot in slots if slot["slot_id"] in selected_ids],
            "candidate_slots": slots,
            "candidate_pool": ordered,
            "kernel_acquisition": acquisition_trace,
        })
        return selected, trace
    if ADDITIVE_THOMPSON_SELECT and records:
        selected, acquisition_trace = select_slot_additive_thompson(
            records, ordered, rep=REP_NUMBER or 1, round_id=round_number)
        selected_ids = {design["search_slot"] for design in selected}
        trace.update({
            "slots": [slot for slot in slots if slot["slot_id"] in selected_ids],
            "candidate_slots": slots,
            "candidate_pool": ordered,
            "additive_thompson_acquisition": acquisition_trace,
        })
        return selected, trace
    if PROMPT_PRESERVING_EI and records:
        selected, acquisition_trace = select_prompt_preserving_ei(
            records, ordered, slots, WT, MIN_MUT, MAX_MUT, set(PROTECTED_POSITIONS)
        )
        trace.update({
            "candidate_pool": ordered,
            "prompt_preserving_ei_acquisition": acquisition_trace,
        })
        return selected, trace
    return ordered, trace


def run_debate(designs, decision_context=None):
    """Run Defender -> Attacker -> rebuttal, plus the optional advisory Judge."""
    t0 = time.time()
    _log(f"    Defender opening ({defender_llm.model})...")
    def_opening = call_llm_json(
        defender_llm,
        system_prompt=DEFENDER_SYSTEM,
        user_prompt=make_defender_prompt(designs, attacker_critiques=None,
                                         decision_context=decision_context),
    )
    _log(f"    Defender opening done in {time.time()-t0:.1f}s")

    t0 = time.time()
    _log(f"    Attacker ({attacker_llm.model})...")
    atk = call_llm_json(
        attacker_llm,
        system_prompt=ATTACKER_SYSTEM,
        user_prompt=make_attacker_prompt(designs, defender_arguments=def_opening,
                                         decision_context=decision_context),
    )
    _log(f"    Attacker done in {time.time()-t0:.1f}s")

    if SKIP_ADVISORY_REBUTTAL:
        _log("    Defender rebuttal ablated (opening defense and Attacker evidence retained)")
        def_rebuttal = {}
    else:
        t0 = time.time()
        _log(f"    Defender rebuttal ({defender_llm.model})...")
        def_rebuttal = call_llm_json(
            defender_llm,
            system_prompt=DEFENDER_SYSTEM,
            user_prompt=make_defender_prompt(designs, attacker_critiques=atk,
                                             decision_context=decision_context),
        )
        _log(f"    Defender rebuttal done in {time.time()-t0:.1f}s")

    if SKIP_ADVISORY_JUDGE:
        _log("    Judge ablated (rank-only advisory output was not used to select or rewrite candidates)")
        return def_opening, atk, def_rebuttal, {
            "verdicts": [],
            "global_lesson": "Judge ablated; use Defender/Attacker evidence and observed reward.",
        }

    t0 = time.time()
    _log(f"    Judge ({judge_llm.model})...")
    if decision_context and decision_context.get("revision_mode"):
        judge_system = REWARD_AWARE_JUDGE_SYSTEM
    elif decision_context and decision_context.get("advisory_mode"):
        judge_system = REWARD_AWARE_ADVISORY_JUDGE_SYSTEM
    elif decision_context:
        judge_system = COUNCIL_JUDGE_SYSTEM
    else:
        judge_system = JUDGE_SYSTEM
    judge_out = call_llm_json(
        judge_llm,
        system_prompt=judge_system,
        user_prompt=make_judge_prompt(designs, def_opening, atk, def_rebuttal,
                                      decision_context=decision_context),
    )
    _log(f"    Judge done in {time.time()-t0:.1f}s")

    return def_opening, atk, def_rebuttal, judge_out


def run_balanced_critic(designs, decision_context=None):
    """Run one uniform, reward-blind analysis call without selecting or rewriting designs."""
    t0 = time.time()
    _log(f"    Balanced Critic ({critic_llm.model})...")
    output = call_llm_json(
        critic_llm,
        system_prompt=CRITIC_SYSTEM,
        user_prompt=make_critic_prompt(designs, decision_context=decision_context),
    )
    _log(f"    Balanced Critic done in {time.time()-t0:.1f}s")
    return output


def make_council_reward_context(history_df, experiential_knowledge=None, designs=None,
                                mode="selection", search_trace=None):
    """Expose one compact paid-reward context to proposer and all debate roles."""
    if history_df is None or history_df.empty:
        top, bottom = [], []
        best = None
        records = []
    else:
        top, bottom = _top_bottom_demos(history_df, 5)
        best = round(float(history_df["score"].max()), 6)
        records = history_df.to_dict("records")
    context = {
        "selection_mode": mode == "selection",
        "revision_mode": mode == "revision",
        "advisory_mode": mode == "advisory",
        "current_candidates_are_unscored": True,
        "historical_best_reward": best,
        "historical_top_designs": top,
        "historical_bottom_designs": bottom,
        "experiential_knowledge": ek_contents_for_reasoning(experiential_knowledge),
        "additive_surrogate": additive_surrogate_context(records, designs or []),
    }
    if mode == "revision":
        context["revision_controller"] = {
            "paid_archive_rows": len(records),
            "minimum_rows_before_direct_revision": JUDGE_REVISION_MIN_HISTORY,
            "direct_revision_enabled": len(records) >= JUDGE_REVISION_MIN_HISTORY,
            "acceptance_rules": [
                "must be a new mutation set not previously reward-scored",
                "must pass the original search-slot constraints",
                "must not lower the additive-surrogate prediction",
                "must not lower observed-mutation coverage",
            ],
        }
    if mode in ("revision", "advisory"):
        context["search_slot_constraints"] = [
            {
                "slot_id": slot.get("slot_id", ""),
                "operation": slot.get("operation", ""),
                "parent_mutations": slot.get("parent_mutations", []),
                "secondary_parent_mutations": slot.get("secondary_parent_mutations", []),
                "max_parent_distance": slot.get("max_parent_distance"),
                "require_position_relocation": slot.get("require_position_relocation", False),
                "required_changed_aa_class": slot.get("required_changed_aa_class"),
                "allowed_changed_aas": slot.get("allowed_changed_aas", ""),
                "required_new_positions": slot.get("required_new_positions", []),
                "min_mutations": MIN_MUT,
                "max_mutations": MAX_MUT,
            }
            for slot in (search_trace or {}).get("slots", [])
        ]
    return context


def select_council_candidates(designs, judge_output):
    """Select exactly one already-validated option per base slot; never rewrite it."""
    groups = {}
    for design in designs:
        group = design.get("option_group", design.get("search_slot", ""))
        groups.setdefault(group, []).append(design)
    requested = {}
    for selection in _as_dict(judge_output).get("selections", []) or []:
        if isinstance(selection, dict):
            requested[selection.get("slot_id")] = selection
    final, verdicts = [], []
    for group, options in groups.items():
        selection = requested.get(group, {})
        selected = next((d for d in options if d.get("name") == selection.get("selected_name")), None)
        if selected is None:
            selected = min(options, key=lambda d: int(d.get("option_index", 1)))
            rationale = "Council selection missing or invalid; deterministic option-1 fallback."
            match = "selection_fallback"
        else:
            rationale = selection.get("rationale", "")
            match = "council_selected"
        chosen = copy.deepcopy(selected)
        chosen["proposal_slot"] = chosen.get("search_slot", "")
        chosen["search_slot"] = group
        chosen["final_verdict"] = "keep"
        chosen["judge_rationale"] = rationale
        chosen["verdict_match"] = match
        final.append(chosen)
        for option in options:
            verdicts.append({
                "name": option.get("name", ""),
                "verdict": "keep" if option is selected else "reject",
                "rationale": rationale if option is selected else f"Not selected for slot {group}.",
                "revision_instructions": "",
            })
    judge_output["verdicts"] = verdicts
    return final


def apply_reward_aware_judge_revisions(history_df, current_designs, judge_output, search_trace):
    """Apply Judge-authored mutations only when they remain legal in the original slot."""
    slots = {slot["slot_id"]: slot for slot in (search_trace or {}).get("slots", [])}
    decisions = {}
    for decision in _as_dict(judge_output).get("decisions", []) or []:
        if isinstance(decision, dict):
            decisions[_normalize_name(decision.get("name", ""))] = decision

    history_signatures = set()
    records = []
    if history_df is not None and not history_df.empty:
        records = history_df.to_dict("records")
        for text_value in history_df["mutations"].dropna():
            history_signatures.add(mcts_signature(text_value))
    surrogate = fit_additive_surrogate(records) if records else None
    initial_signatures = {mcts_signature(design["mutations"]) for design in current_designs}
    accepted_signatures = set()
    final, audit, verdicts = [], [], []

    for original in current_designs:
        chosen = copy.deepcopy(original)
        original_sig = mcts_signature(original["mutations"])
        decision = decisions.get(_normalize_name(original.get("name", "")), {})
        requested_action = str(decision.get("action", "keep")).lower()
        rationale = str(decision.get("rationale", "")).strip()
        status = "keep"
        error = ""
        original_prediction = predict_additive_reward(surrogate, original["mutations"])
        revised_prediction = None

        # Early in-run additive fits are underdetermined. The Judge can still
        # critique candidates during warmup, but direct mutation edits start only
        # after a configured amount of paid evidence has accumulated.
        may_revise = (len(records) >= JUDGE_REVISION_MIN_HISTORY and
                      original.get("operation") != "surrogate_recombine")
        if requested_action == "revise" and may_revise:
            try:
                raw = {
                    "name": original.get("name", ""),
                    "mutations": decision.get("revised_mutations", []),
                    "rationale": rationale or original.get("rationale", ""),
                    "slot_id": original.get("search_slot", ""),
                }
                revised = validate_design(raw)
                slot_id = original.get("search_slot", "")
                if slot_id not in slots:
                    raise ValueError(f"missing original slot {slot_id!r}")
                forbidden = (history_signatures | accepted_signatures |
                             (initial_signatures - {original_sig}))
                validate_mcts_slot(revised, slots[slot_id], MIN_MUT, MAX_MUT, forbidden)
                revised_prediction = predict_additive_reward(surrogate, revised["mutations"])
                if mcts_signature(revised["mutations"]) == original_sig:
                    raise ValueError("revision is unchanged; use action=keep")
                if original_prediction and revised_prediction:
                    if (revised_prediction["known_fraction"] + 1e-12 <
                            original_prediction["known_fraction"]):
                        raise ValueError("revision lowers observed-mutation surrogate coverage")
                    if (revised_prediction["prediction"] + 1e-12 <
                            original_prediction["prediction"]):
                        raise ValueError("revision lowers additive-surrogate prediction")
                chosen.update({
                    "mutations": revised["mutations"],
                    "mutation_signature": revised["mutation_signature"],
                    "aa_seq": revised["aa_seq"],
                    "rationale": rationale or original.get("rationale", ""),
                    "proposal_source": "judge_revision",
                })
                status = "revised"
            except Exception as exc:
                status = "invalid_revision_fallback"
                error = str(exc)
        elif requested_action == "revise" and len(records) < JUDGE_REVISION_MIN_HISTORY:
            status = "revision_warmup_keep"
        elif requested_action == "revise" and original.get("operation") == "surrogate_recombine":
            status = "surrogate_keep"

        chosen_sig = mcts_signature(chosen["mutations"])
        if chosen_sig in accepted_signatures:
            chosen = copy.deepcopy(original)
            chosen_sig = original_sig
            status = "duplicate_revision_fallback"
            error = "revision duplicated another committed candidate"
            revised_prediction = None
        accepted_signatures.add(chosen_sig)
        chosen["original_mutations"] = ", ".join(original["mutations"])
        chosen["revision_action"] = status
        chosen["original_surrogate_prediction"] = (
            original_prediction.get("prediction") if original_prediction else None)
        chosen["revised_surrogate_prediction"] = (
            revised_prediction.get("prediction") if revised_prediction else None)
        chosen["revision_surrogate_known_fraction"] = (
            revised_prediction.get("known_fraction") if revised_prediction else None)
        chosen["final_verdict"] = "revise" if status == "revised" else "keep"
        chosen["judge_rationale"] = rationale or error or status
        chosen["verdict_match"] = "reward_aware_revision"
        final.append(chosen)
        audit.append({
            "name": original.get("name", ""),
            "requested_action": requested_action,
            "status": status,
            "original_mutations": original["mutations"],
            "final_mutations": chosen["mutations"],
            "error": error,
            "original_surrogate": original_prediction,
            "revised_surrogate": revised_prediction,
        })
        verdicts.append({
            "name": original.get("name", ""),
            "verdict": "revise" if status == "revised" else "keep",
            "rationale": rationale or error or status,
            "revision_instructions": (
                ", ".join(chosen["mutations"]) if status == "revised" else ""),
        })
    judge_output["verdicts"] = verdicts
    counts = dict(Counter(item["status"] for item in audit))
    return final, audit, counts


def _normalize_name(s):
    """Strip non-alphanumeric, lowercase. For fuzzy name matching."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def attach_judge_verdicts(designs, judge_output):
    """Robustly attach judge verdict + rationale to each design.
    Three matching passes:
      1. Exact name match
      2. Normalized name match (case/whitespace/punctuation ignored)
      3. Order-based fallback for still-unmatched designs/verdicts
    Sets d[final_verdict], d[judge_rationale], d[verdict_match] on each design.
    """
    verdicts = judge_output.get("verdicts", []) or []
    used = set()

    for d in designs:
        d["final_verdict"] = ""
        d["judge_rationale"] = ""
        d["verdict_match"] = "unmatched"

    # Pass 1: exact name match
    for d in designs:
        for i, v in enumerate(verdicts):
            if i in used:
                continue
            if v.get("name") == d["name"]:
                d["final_verdict"] = v.get("verdict", "")
                d["judge_rationale"] = v.get("rationale", "")
                d["verdict_match"] = "exact"
                used.add(i)
                break

    # Pass 2: normalized name match
    for d in designs:
        if d["verdict_match"] != "unmatched":
            continue
        d_norm = _normalize_name(d["name"])
        for i, v in enumerate(verdicts):
            if i in used:
                continue
            if _normalize_name(v.get("name", "")) == d_norm:
                d["final_verdict"] = v.get("verdict", "")
                d["judge_rationale"] = v.get("rationale", "")
                d["verdict_match"] = "normalized"
                used.add(i)
                break

    # Pass 3: order-based fallback
    unmatched_designs = [d for d in designs if d["verdict_match"] == "unmatched"]
    remaining_verdicts = [v for i, v in enumerate(verdicts) if i not in used]
    for d, v in zip(unmatched_designs, remaining_verdicts):
        d["final_verdict"] = v.get("verdict", "")
        d["judge_rationale"] = v.get("rationale", "")
        d["verdict_match"] = "order_fallback"

    match_counts = {"exact": 0, "normalized": 0, "order_fallback": 0, "unmatched": 0}
    for d in designs:
        match_counts[d["verdict_match"]] += 1
    nonexact = match_counts["normalized"] + match_counts["order_fallback"] + match_counts["unmatched"]
    if nonexact > 0:
        _log(f"    verdict matching: {match_counts}")

    return designs


def apply_judge_verdicts(history_df, current_designs, judge_output,
                          cumulative_lessons=None, experiential_knowledge=None):
    """Step 6: Proposer revises designs per judge verdicts (skipped entirely if all keep)."""
    verdicts = judge_output.get("verdicts", [])
    if not verdicts:
        _log("    Judge returned no verdicts -> committing current designs as-is")
        return current_designs, "(judge returned no verdicts)"

    all_keep = all(v.get("verdict", "").lower() == "keep" for v in verdicts)
    if all_keep:
        _log("    All designs received keep verdict -> no revision call made")
        return current_designs, "(all keep)"

    # FIX ③: accumulate valid revised designs across retries (same as the proposer stage).
    def build(invalid_feedback, extra_avoid):
        return make_revise_prompt(history_df, verdicts, current_designs, cumulative_lessons, invalid_feedback,
                                  experiential_knowledge=experiential_knowledge, extra_avoid=extra_avoid)
    designs, filled = _propose_with_accumulation(build, history_df, "Revision")
    return designs, ("revised" if filled else "revised_with_errors")


def debate_round(history_df, round_num, cumulative_lessons=None, experiential_knowledge=None):
    """One debate sub-round: 6 LLM calls. Does NOT call MLP.
    Pass either cumulative_lessons (original path) OR experiential_knowledge (Cai path)."""
    _log(f"  [1/6] Proposer initial proposal ({SEARCH_MODE})")
    search_trace = None
    proposer_reward_context = None
    if REWARD_AWARE_REVISION or REWARD_AWARE_ADVISORY:
        proposer_reward_context = make_council_reward_context(
            history_df, experiential_knowledge,
            mode="revision" if REWARD_AWARE_REVISION else "advisory")
    if SEARCH_MODE == "mcts":
        initial_designs, search_trace = propose_mcts_designs(
            history_df, cumulative_lessons, experiential_knowledge=experiential_knowledge,
            decision_context=proposer_reward_context)
    else:
        initial_designs = propose_designs(
            history_df, cumulative_lessons, experiential_knowledge=experiential_knowledge)

    if DIRECT_REWARD_MEMORY:
        _log("  [2-6/6] Direct reward-memory mode: committing validated portfolio without debate")
        final_designs = []
        for design in initial_designs:
            committed = copy.deepcopy(design)
            committed["final_verdict"] = "not_run"
            committed["judge_rationale"] = "Reward-blind council removed in direct reward-memory mode."
            committed["verdict_match"] = "not_run"
            final_designs.append(committed)
        debate_trace = {
            "initial_designs": initial_designs,
            "defender_opening": {},
            "attacker_critiques": {},
            "defender_rebuttal": {},
            "judge_output": {"verdicts": [], "global_lesson": ""},
            "revision_status": "direct_reward_memory",
            "search_trace": search_trace,
            "final_designs": final_designs,
        }
        return final_designs, debate_trace

    if SKIP_ADVISORY_DEBATE and round_num > ADVISORY_DEBATE_WARMUP_ROUNDS:
        _log("  [2-6/6] Advisory debate ablated; committing validated proposer portfolio")
        final_designs = []
        for design in initial_designs:
            committed = copy.deepcopy(design)
            committed["final_verdict"] = "not_run"
            committed["judge_rationale"] = "Advisory debate ablated."
            committed["verdict_match"] = "not_run"
            final_designs.append(committed)
        debate_trace = {
            "initial_designs": initial_designs,
            "defender_opening": {},
            "attacker_critiques": {},
            "defender_rebuttal": {},
            "judge_output": {"verdicts": [], "global_lesson": ""},
            "revision_status": "advisory_no_debate",
            "revision_audit": [],
            "search_trace": search_trace,
            "final_designs": final_designs,
        }
        return final_designs, debate_trace

    if REWARD_AWARE_REVISION:
        decision_context = make_council_reward_context(
            history_df, experiential_knowledge, initial_designs, mode="revision",
            search_trace=search_trace)
    elif REWARD_AWARE_ADVISORY:
        decision_context = make_council_reward_context(
            history_df, experiential_knowledge, initial_designs, mode="advisory",
            search_trace=search_trace)
    elif COUNCIL_SELECT:
        decision_context = make_council_reward_context(
            history_df, experiential_knowledge, initial_designs, mode="selection")
    else:
        decision_context = None
    critic_out = {}
    if SINGLE_BALANCED_CRITIC:
        _log("  [2/3] Running one balanced Critic analysis")
        critic_out = run_balanced_critic(initial_designs, decision_context)
        def_open, atk, def_reb = {}, {}, {}
        judge_out = {
            "verdicts": [],
            "global_lesson": "Single Critic mode; observed reward grounds the memory update.",
        }
    else:
        _log(f"  [2-5/6] Running debate (defender -> attacker -> rebuttal -> judge)")
        def_open, atk, def_reb, judge_out = run_debate(initial_designs, decision_context)

    revision_audit = []
    if REWARD_AWARE_REVISION:
        _log("  [6/6] Reward-aware Judge revising candidates under original MCTS constraints")
        final_designs, revision_audit, revision_counts = apply_reward_aware_judge_revisions(
            history_df, initial_designs, judge_out, search_trace)
        revision_status = f"reward_aware_revision:{revision_counts}"
    elif COUNCIL_SELECT:
        _log("  [6/6] Reward-aware council selecting one legal option per MCTS slot")
        final_designs = select_council_candidates(initial_designs, judge_out)
        revision_status = "reward_aware_council_select"
    elif SEARCH_MODE in ("mcts", "unified"):
        # Rewriting here destroys the enforced parent/child relation and makes the five
        # MCTS branch assignments unauditable. Unified search likewise commits the five
        # validated proposals directly. In both modes, debate is evidence for next-round
        # memory rather than a second candidate-generation pass.
        if SINGLE_BALANCED_CRITIC:
            _log("  [3/3] Preserving assigned candidates; Critic is evidence-only")
            final_designs, revision_status = initial_designs, "advisory_single_critic"
        elif SKIP_ADVISORY_JUDGE:
            _log("  [6/6] Advisory Judge ablated; preserving assigned candidates")
            final_designs, revision_status = initial_designs, "advisory_no_judge"
        else:
            _log("  [6/6] Judge is rank-only in MCTS mode; preserving assigned candidates")
            final_designs, revision_status = initial_designs, "judge_rank_only"
    else:
        _log(f"  [6/6] Proposer revision based on judge verdicts")
        final_designs, revision_status = apply_judge_verdicts(
            history_df, initial_designs, judge_out, cumulative_lessons,
            experiential_knowledge=experiential_knowledge)

    # Robust verdict->design matching (3-pass: exact -> normalized -> order fallback)
    if SINGLE_BALANCED_CRITIC:
        for design in final_designs:
            design["final_verdict"] = "not_run"
            design["judge_rationale"] = "Single balanced Critic is evidence-only."
            design["verdict_match"] = "not_run"
    elif SKIP_ADVISORY_JUDGE:
        for design in final_designs:
            design["final_verdict"] = "not_run"
            design["judge_rationale"] = "Advisory Judge ablated."
            design["verdict_match"] = "not_run"
    elif not COUNCIL_SELECT:
        final_designs = attach_judge_verdicts(final_designs, judge_out)

    debate_trace = {
        "initial_designs":      initial_designs,
        "defender_opening":     def_open,
        "attacker_critiques":   atk,
        "defender_rebuttal":    def_reb,
        "critic_analysis":      critic_out,
        "judge_output":         judge_out,
        "revision_status":      revision_status,
        "revision_audit":       revision_audit,
        "search_trace":         search_trace,
        "final_designs":        final_designs,
    }
    return final_designs, debate_trace


def reflect_on_round(round_num, committed_designs, judge_output, prior_lessons):
    """Step 7: Reflector synthesizes round into transferable lessons."""
    t0 = time.time()
    _log(f"    Reflector ({reflector_llm.model}) synthesizing round {round_num} lessons...")
    reflector_out = call_llm_json(
        reflector_llm,
        system_prompt=REFLECTOR_SYSTEM,
        user_prompt=make_reflector_prompt(
            round_num,
            committed_designs,
            judge_output.get("verdicts", []),
            prior_lessons,
        ),
    )
    _log(f"    Reflector done in {time.time()-t0:.1f}s")
    return reflector_out


# =============================================================================
# Cai-style Stage 1 + Stage 2 driver functions. Used only when USE_CAI_PIPELINE.
# =============================================================================

def summarize_designs_reward_blind(final_designs, debate_trace):
    """Stage 1: per design, build a reward-blind summary via Summarizer LLM.
    Sequential for now (G=5 is small); switch to asyncio later if needed.
    LLM outputs are defensively coerced to dict via _as_dict in case the model
    returns a bare list instead of the expected object schema."""
    summaries = []
    debate_trace = _as_dict(debate_trace)
    def_open = debate_trace.get("defender_opening", {})
    atk      = debate_trace.get("attacker_critiques", {})
    judge    = debate_trace.get("judge_output", {})

    for i, d in enumerate(final_designs, 1):
        t0 = time.time()
        _log(f"    [Stage 1] Summarizer ({summarizer_llm.model}) design {i}/{len(final_designs)}: {d.get('name','?')}")
        out = call_llm_json(
            summarizer_llm,
            system_prompt=SUMMARIZER_SYSTEM,
            user_prompt=make_summarizer_prompt(d, def_open, atk, judge),
        )
        _log(f"    [Stage 1] design {i} done in {time.time()-t0:.1f}s")
        out = _as_dict(out)  # coerce; if Summarizer returned a list, this becomes {}
        if not out:
            _log(f"    [Stage 1] WARN: design {i} Summarizer returned non-dict; using empty summary")
        # Ensure the name field is present and correct.
        out["name"] = out.get("name") or d.get("name", "")
        summaries.append(out)
    return summaries


def summarize_designs_directly(final_designs):
    """Deterministic reward-aligned memory input when the reward-blind council is disabled."""
    return [{
        "name": design.get("name", ""),
        "strategy": design.get("rationale", ""),
        "key_defense": "not run",
        "key_critique": "not run",
        "judge_assessment": "reward-blind council disabled; use the observed score as evidence",
    } for design in final_designs]


def update_experiential_knowledge(round_num, summaries, scores, current_ek):
    """Stage 2: library editor rewrites the bounded EK using summaries + scores + prior EK.
    Tolerates LLM schema drift: if call_llm_json returns a bare list, treat that list as the EK
    directly (assume the model dropped the wrapper object); if it returns a non-dict non-list,
    fall back to keeping the prior EK unchanged."""
    pairs = list(zip(summaries, scores))
    t0 = time.time()
    if EK_EDIT_PATCH:
        current_entries = normalize_ek_entries(current_ek or [], round_num=max(0, round_num - 1))
        _log(f"    [Stage 2] LibraryEditor ({library_editor_llm.model}) patching EK "
             f"({len(current_entries)} / {EK_MAX_ENTRIES} entries)...")
        raw = call_llm_json(
            library_editor_llm,
            system_prompt=EK_PATCH_EDITOR_SYSTEM,
            user_prompt=make_ek_patch_prompt(round_num, pairs, current_entries),
        )
        out = raw if isinstance(raw, dict) else {
            "operations": [],
            "edits_summary": "(invalid patch structure; prior EK kept)",
        }
        new_ek, merge_audit = apply_ek_patch(
            current_entries, out, max_entries=EK_MAX_ENTRIES, round_num=round_num)
        out = dict(out)
        out["merge_audit"] = merge_audit
        _log(f"    [Stage 2] patch done in {time.time()-t0:.1f}s; "
             f"add={merge_audit['applied_add']} replace={merge_audit['applied_replace']} "
             f"delete={merge_audit['applied_delete']} ignored={len(merge_audit['ignored'])}; "
             f"edits_summary: {out.get('edits_summary', '')}")
        return new_ek, out

    _log(f"    [Stage 2] LibraryEditor ({library_editor_llm.model}) rewriting EK ({len(current_ek or [])} -> <= {EK_MAX_ENTRIES})...")
    raw = call_llm_json(
        library_editor_llm,
        system_prompt=LIBRARY_EDITOR_SYSTEM,
        user_prompt=make_library_editor_prompt(round_num, pairs, current_ek or []),
    )

    # Coerce to dict-like view. Three branches:
    #   (a) dict      → standard path
    #   (b) bare list → treat as new_experiential_knowledge directly
    #   (c) other     → fall back to prior EK; record warning
    if isinstance(raw, dict):
        out = raw
    elif isinstance(raw, list):
        _log(f"    [Stage 2] WARN: LibraryEditor returned bare list ({len(raw)} items); using as EK directly")
        out = {"new_experiential_knowledge": raw, "edits_summary": "(bare list returned by LLM)"}
    else:
        _log(f"    [Stage 2] ERROR: LibraryEditor returned non-dict non-list ({type(raw).__name__}); keeping prior EK")
        out = {"new_experiential_knowledge": list(current_ek or []),
               "edits_summary": "(LLM returned unparseable structure; prior EK kept)"}

    new_ek = out.get("new_experiential_knowledge", []) or []
    new_ek = [s for s in new_ek if isinstance(s, str) and s.strip()]
    # Hard cap as a safety net in case the LLM exceeds bound.
    if len(new_ek) > EK_MAX_ENTRIES:
        _log(f"    [Stage 2] WARN: LLM returned {len(new_ek)} entries; truncating to {EK_MAX_ENTRIES}.")
        new_ek = new_ek[:EK_MAX_ENTRIES]
    _log(f"    [Stage 2] done in {time.time()-t0:.1f}s; edits_summary: {out.get('edits_summary','')}")
    return new_ek, out


# In[9]:


import glob
if _ARGS.rep is not None:
    # Explicit replicate number (set this for parallel runs to avoid collisions).
    REP_NUMBER = _ARGS.rep
else:
    existing_reps = sorted(int(re.search(r"rep(\d+)\.csv", os.path.basename(p)).group(1))
                           for p in glob.glob(os.path.join(RESULTS_DIR, "rep*.csv")))
    REP_NUMBER = (max(existing_reps) + 1) if existing_reps else 1
csv_path     = os.path.join(RESULTS_DIR, f"rep{REP_NUMBER}.csv")
png_path     = os.path.join(RESULTS_DIR, f"rep{REP_NUMBER}.png")
dlg_path     = os.path.join(RESULTS_DIR, f"debate_rep{REP_NUMBER}.json")
lessons_path = os.path.join(RESULTS_DIR, f"lessons_rep{REP_NUMBER}.json")
ek_path      = os.path.join(RESULTS_DIR, f"ek_rep{REP_NUMBER}.json")
config_path  = os.path.join(RESULTS_DIR, f"run_config_rep{REP_NUMBER}.json")
print(f"This run → REP_NUMBER = {REP_NUMBER}")
print(f"  CSV     → {csv_path}")
print(f"  PNG     → {png_path}")
print(f"  Trace   → {dlg_path}")
print(f"  Lessons → {lessons_path}")

history_columns = [
    "round", "name", "mutations", "aa_seq",
    "rationale", "final_verdict", "judge_rationale",
    "original_mutations", "revision_action",
    "original_surrogate_prediction", "revised_surrogate_prediction",
    "revision_surrogate_known_fraction",
    "search_slot", "operation", "parent_mutations", "parent_reward",
    "secondary_parent_mutations", "secondary_parent_reward",
    "selection_score", "policy", "action_key", "feasible_residue_count", "target_position",
    "residue_class", "dropped_position", "tree_depth", "proposal_source",
    "proposal_slot", "option_index", "exp3_arm", "exp3_draw_index", "exp3_probability",
    "dpp_parent_rank", "dpp_quality", "dpp_logdet", "dpp_marginal_gain",
    "exchangeable_parent_mode", "exchangeable_distance", "exchangeable_batch_seed",
    "exchangeable_anchor_position",
    "iid_joint_mode", "iid_joint_batch_seed", "iid_joint_draw_index",
    "iid_joint_rejection_count", "iid_joint_sampled_class",
    "iid_joint_anchor_position",
    "ts_parent_mode", "ts_topology", "ts_batch_seed", "ts_draw_index",
    "ts_rejection_count", "ts_draw_seed", "ts_sampled_class",
    "ts_anchor_position",
    "u47_parent_mode", "u47_epsilon", "u47_parent_probability",
    "u47_topology", "u47_distance", "u47_batch_seed", "u47_draw_index",
    "u47_draw_seed", "u47_sampled_class", "u47_anchor_position",
    *U97_TRACE_FIELDS,
    *U101_TRACE_FIELDS,
    "additive_posterior_mean", "additive_posterior_std", "additive_thompson_score",
    "ei_proposal_kind", "additive_expected_improvement",
    "mlp_mean", "mlp_std", "esm_pll", "blosum_dist", "mutation_novelty",
    "esm_pll_bucket", "blosum_bucket", "novelty_bucket",
    "score",
]
history = pd.DataFrame(columns=history_columns)
all_debate_traces = []

# Memory (mutually exclusive based on USE_CAI_PIPELINE):
#   - cumulative_lessons:    Reflexion-style append (original path)
#   - experiential_knowledge: Cai-style bounded rolling library (Stage 2 output)
cumulative_lessons = []
experiential_knowledge = []           # list[str] or stable-ID dicts, <= EK_MAX_ENTRIES
ek_history = []                       # per-round snapshot for audit
stage1_summaries_per_round = []       # per-round Stage 1 outputs


# ---- Crash-safe checkpointing: persist EVERYTHING after each round via atomic writes so a
# ---- crash / preemption / quota-exhaustion never loses completed rounds. On restart the run
# ---- RESUMES from the next round with the EK / lessons state restored.
def _atomic_dump_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


def _atomic_to_csv(df, path):
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _sha256_file(path):
    with open(path, "rb") as source_file:
        return hashlib.sha256(source_file.read()).hexdigest()


_current_run_config = {
        "protein": PROTEIN,
        "rep": REP_NUMBER,
        "search_mode": SEARCH_MODE,
        "use_cai": USE_CAI_PIPELINE,
        "n_rounds": N_ROUNDS,
        "n_designs_per_round": N_DESIGNS_PER_ROUND,
        "min_mutations": MIN_MUT,
        "max_mutations": MAX_MUT,
        "models": {
            "proposer": PROPOSER_MODEL, "defender": DEFENDER_MODEL,
            "attacker": ATTACKER_MODEL, "critic": CRITIC_MODEL, "judge": JUDGE_MODEL,
            "reflector": REFLECTOR_MODEL, "summarizer": SUMMARIZER_MODEL,
            "library_editor": LIBRARY_EDITOR_MODEL,
        },
        "llm_provider": LLM_PROVIDER,
        "llm_api": "chat_completions" if LLM_PROVIDER == "openrouter" else "responses",
        "llm_max_tokens": _ARGS.llm_max_tokens if LLM_PROVIDER == "openrouter" else None,
        "reasoning": LLM_REASONING,
        "esm_audit": ESM_AUDIT,
        "cli_args": vars(_ARGS),
        "source_sha256": {
            "debate_protein_design.py": _sha256_file(__file__),
            "mcts_proteinmem/llm_backend.py": _sha256_file(
                os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "mcts_proteinmem", "llm_backend.py")),
            "mcts_proteinmem/search.py": _sha256_file(
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "mcts_proteinmem", "search.py")),
            **({
                "mcts_proteinmem/hierarchical_policy.py": _sha256_file(
                    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "mcts_proteinmem", "hierarchical_policy.py")),
            } if (_ARGS.hierarchical_thompson or _ARGS.hierarchical_ucb) else {}),
            **({
                "mcts_proteinmem/kernel_acquisition.py": _sha256_file(
                    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "mcts_proteinmem", "kernel_acquisition.py")),
            } if KERNEL_UCB_SELECT else {}),
            **({
                "mcts_proteinmem/proposal_bandit.py": _sha256_file(
                    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "mcts_proteinmem", "proposal_bandit.py")),
            } if EXP3_PROPOSAL_ALLOCATION else {}),
            **({
                "mcts_proteinmem/dpp_parent_selection.py": _sha256_file(
                    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "mcts_proteinmem", "dpp_parent_selection.py")),
            } if DPP_PARENT_PORTFOLIO else {}),
            **({
                "mcts_proteinmem/additive_posterior.py": _sha256_file(
                    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "mcts_proteinmem", "additive_posterior.py")),
            } if (ADDITIVE_THOMPSON_SELECT or PROMPT_PRESERVING_EI) else {}),
            **({
                "mcts_proteinmem/additive_expected_improvement.py": _sha256_file(
                    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "mcts_proteinmem", "additive_expected_improvement.py")),
            } if PROMPT_PRESERVING_EI else {}),
            **({
                "mcts_proteinmem/archive_bayesian_ei.py": _sha256_file(
                    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "mcts_proteinmem", "archive_bayesian_ei.py")),
            } if ARCHIVE_BAYESIAN_EI else {}),
            **({
                "mcts_proteinmem/ek_patch.py": _sha256_file(
                    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "mcts_proteinmem", "ek_patch.py")),
            } if EK_EDIT_PATCH else {}),
            **({
                "mcts_proteinmem/debate_summary.py": _sha256_file(
                    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "mcts_proteinmem", "debate_summary.py")),
            } if (DETERMINISTIC_DEBATE_SUMMARIES or DIRECT_CRITIC_MEMORY) else {}),
            **({
                "mcts_proteinmem/principled_three_branch.py": _sha256_file(
                    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "mcts_proteinmem", "principled_three_branch.py")),
            } if (TASK_CALIBRATED_STRATIFIED or DYNAMIC_THREE_BRANCH_PORTFOLIO
                  or ANNEALED_CORE_BRIDGE) else {}),
            **({
            "mcts_proteinmem/action_exceedance.py": _sha256_file(
                    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "mcts_proteinmem", "action_exceedance.py")),
            } if ACTION_EXCEEDANCE_REWARD_PARENTS else {}),
            "mcts_proteinmem/run_provenance.py": _sha256_file(
                os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "mcts_proteinmem", "run_provenance.py")),
        },
    }
if not os.path.exists(config_path):
    _atomic_dump_json(_current_run_config, config_path)
else:
    require_exact_resume_config(config_path, _current_run_config)


def _save_checkpoint():
    _atomic_to_csv(history.sort_values(["round", "score"], ascending=[True, False]), csv_path)
    _atomic_dump_json(all_debate_traces, dlg_path)
    if USE_CAI_PIPELINE:
        _atomic_dump_json({"ek_history": ek_history, "stage1_summaries": stage1_summaries_per_round}, ek_path)
    else:
        _atomic_dump_json(cumulative_lessons, lessons_path)


# ---- Resume: if this rep already has a (partial) CSV, continue from the next round ----
START_ROUND = 1
if os.path.exists(csv_path):
    try:
        _prev = pd.read_csv(csv_path)
    except Exception:
        _prev = pd.DataFrame()
    if not _prev.empty and "round" in _prev.columns:
        for _c in history_columns:
            if _c not in _prev.columns:
                _prev[_c] = None
        history = _prev[history_columns].copy()
        START_ROUND = int(history["round"].max()) + 1
        if USE_CAI_PIPELINE and os.path.exists(ek_path):
            _ekj = json.load(open(ek_path))
            ek_history = _ekj.get("ek_history", [])
            stage1_summaries_per_round = _ekj.get("stage1_summaries", [])
            experiential_knowledge = ek_history[-1]["ek_after_round"] if ek_history else []
        elif (not USE_CAI_PIPELINE) and os.path.exists(lessons_path):
            cumulative_lessons = json.load(open(lessons_path))
        if os.path.exists(dlg_path):
            try:
                all_debate_traces = json.load(open(dlg_path))
            except Exception:
                pass
        _log(f"RESUME: {csv_path} has {START_ROUND - 1} completed rounds; continuing from round "
             f"{START_ROUND}/{N_ROUNDS} (restored {len(experiential_knowledge)} EK entries, "
             f"{len(cumulative_lessons)} lesson blocks).")

for rnd in tqdm.trange(START_ROUND, N_ROUNDS + 1, desc="Debate outer rounds"):
    _log(f"=== ROUND {rnd} ===")

    # [1-6] Debate sub-round — 6 LLM calls, NO MLP queries
    if USE_CAI_PIPELINE:
        final_designs, trace = debate_round(
            history, rnd, experiential_knowledge=experiential_knowledge)
    else:
        final_designs, trace = debate_round(
            history, rnd, cumulative_lessons=cumulative_lessons)

    # ===== END-OF-ROUND MLP SCORING (THE ONLY MLP CALL THIS ROUND) =====
    _log(f"  MLP scoring final {len(final_designs)} designs (ONLY MLP call this round)...")
    t0 = time.time()
    seqs = [d["aa_seq"] for d in final_designs]
    mlp_means, mlp_stds = score_batch_with_std(seqs)
    _log(f"  MLP done in {time.time()-t0:.1f}s")
    # =====================================================================

    # Compute ESM/BLOSUM/novelty as audit/recording stats (not used in debate or selection)
    final_annotated = annotate_with_evidence(final_designs)

    # Attach MLP scores to each final design (needed by Reflector + CSV)
    for d, m, s in zip(final_annotated, mlp_means, mlp_stds):
        d["score"] = float(m)
        d["mlp_mean"] = float(m)
        d["mlp_std"]  = float(s)
        if ANNEALED_CORE_BRIDGE and d.get("parent_mutations"):
            d["u101_edit_distance"] = mcts_mutation_distance(
                d["parent_mutations"], d["mutations"]
            )

    # [7] Memory update — branches on pipeline
    if USE_CAI_PIPELINE:
        if DISABLE_EXPERIENTIAL_KNOWLEDGE:
            _log("  [Memory] Experiential knowledge ablated; Library Editor skipped")
            round_summaries = []
            experiential_knowledge = []
            editor_out = {
                "status": "disabled_no_ek",
                "edits_summary": "Experiential knowledge ablated; library remains empty.",
            }
        else:
            # Stage 1: either LLM reward-blind summaries or direct proposal rationales.
            if DIRECT_REWARD_MEMORY:
                _log(f"  [Stage 1] Direct deterministic summaries over {len(final_annotated)} designs")
                round_summaries = summarize_designs_directly(final_annotated)
            elif trace.get("revision_status") == "advisory_no_debate":
                _log(f"  [Stage 1] Deterministic proposal extraction over {len(final_designs)} designs "
                     "(0 debate or Summarizer LLM calls)")
                round_summaries = extract_proposal_summaries(final_designs)
            elif SINGLE_BALANCED_CRITIC and DIRECT_CRITIC_MEMORY:
                _log(f"  [Stage 1] Direct structured Critic evidence over {len(final_designs)} designs "
                     "(no compression or Summarizer LLM calls)")
                round_summaries = direct_critic_memory_records(final_designs, trace)
            elif SINGLE_BALANCED_CRITIC:
                _log(f"  [Stage 1] Deterministic Critic extraction over {len(final_designs)} designs "
                     "(0 Summarizer LLM calls)")
                round_summaries = extract_critic_summaries(final_designs, trace)
            elif DETERMINISTIC_DEBATE_SUMMARIES:
                _log(f"  [Stage 1] Deterministic debate extraction over {len(final_designs)} designs "
                     "(0 Summarizer LLM calls)")
                round_summaries = extract_debate_summaries(final_designs, trace)
            else:
                _log(f"  [Stage 1] Summarizer over {len(final_annotated)} designs...")
                round_summaries = summarize_designs_reward_blind(final_annotated, trace)

            # Stage 2: library editor rewrites bounded EK using summaries + scores + prior EK
            round_scores = [d["score"] for d in final_annotated]
            experiential_knowledge, editor_out = update_experiential_knowledge(
                round_num=rnd, summaries=round_summaries, scores=round_scores,
                current_ek=experiential_knowledge,
            )
        stage1_summaries_per_round.append({"round": rnd, "summaries": round_summaries})
        ek_snapshot = [] if DISABLE_EXPERIENTIAL_KNOWLEDGE else list(experiential_knowledge)
        ek_history.append({"round": rnd, "ek_after_round": ek_snapshot,
                            "edits_summary": _as_dict(editor_out).get("edits_summary", "")})

        all_debate_traces.append({
            "round": rnd,
            "trace": trace,
            "stage1_summaries": round_summaries,
            "stage2_editor_output": editor_out,
            "experiential_knowledge_after_round": list(experiential_knowledge),
        })
        reflector_out = None  # not used; kept for downstream print compatibility below
    else:
        # Original path: Reflector accumulates lessons (append-only)
        reflector_out = reflect_on_round(
            round_num=rnd,
            committed_designs=final_annotated,
            judge_output=trace["judge_output"],
            prior_lessons=cumulative_lessons,
        )
        cumulative_lessons.append({
            "round": rnd,
            "new_lessons": reflector_out.get("new_lessons", []),
            "summary_for_proposer": reflector_out.get("summary_for_proposer", ""),
        })
        all_debate_traces.append({
            "round": rnd,
            "trace": trace,
            "reflector_output": reflector_out,
        })

    round_df = pd.DataFrame({
        "round": rnd,
        "name":  [d["name"] for d in final_annotated],
        "mutations": [", ".join(d["mutations"]) for d in final_annotated],
        "aa_seq":    [d["aa_seq"]    for d in final_annotated],
        "rationale":       [d.get("rationale", "")       for d in final_annotated],
        "final_verdict":   [d.get("final_verdict", "")   for d in final_annotated],
        "judge_rationale": [d.get("judge_rationale", "") for d in final_annotated],
        "original_mutations": [d.get("original_mutations", "") for d in final_annotated],
        "revision_action": [d.get("revision_action", "") for d in final_annotated],
        "original_surrogate_prediction": [
            d.get("original_surrogate_prediction") for d in final_annotated],
        "revised_surrogate_prediction": [
            d.get("revised_surrogate_prediction") for d in final_annotated],
        "revision_surrogate_known_fraction": [
            d.get("revision_surrogate_known_fraction") for d in final_annotated],
        "search_slot":       [d.get("search_slot", "")       for d in final_annotated],
        "operation":         [d.get("operation", "")         for d in final_annotated],
        "parent_mutations":  [d.get("parent_mutations", "")  for d in final_annotated],
        "parent_reward":     [d.get("parent_reward")          for d in final_annotated],
        "secondary_parent_mutations": [d.get("secondary_parent_mutations", "") for d in final_annotated],
        "secondary_parent_reward": [d.get("secondary_parent_reward") for d in final_annotated],
        "selection_score":   [d.get("selection_score")        for d in final_annotated],
        "policy":            [d.get("policy", "")            for d in final_annotated],
        "action_key":        [d.get("action_key", "")        for d in final_annotated],
        "feasible_residue_count": [d.get("feasible_residue_count") for d in final_annotated],
        "target_position":   [d.get("target_position")        for d in final_annotated],
        "residue_class":     [d.get("residue_class", "")     for d in final_annotated],
        "dropped_position":  [d.get("dropped_position")       for d in final_annotated],
        "tree_depth":        [d.get("tree_depth")             for d in final_annotated],
        "proposal_source":   [d.get("proposal_source", "")   for d in final_annotated],
        "proposal_slot":     [d.get("proposal_slot", "")     for d in final_annotated],
        "option_index":      [d.get("option_index")           for d in final_annotated],
        "exp3_arm":          [d.get("exp3_arm", "")         for d in final_annotated],
        "exp3_draw_index":   [d.get("exp3_draw_index")       for d in final_annotated],
        "exp3_probability":  [d.get("exp3_probability")      for d in final_annotated],
        "dpp_parent_rank":   [d.get("dpp_parent_rank")       for d in final_annotated],
        "dpp_quality":       [d.get("dpp_quality")           for d in final_annotated],
        "dpp_logdet":        [d.get("dpp_logdet")            for d in final_annotated],
        "dpp_marginal_gain": [d.get("dpp_marginal_gain")     for d in final_annotated],
        "additive_posterior_mean": [d.get("additive_posterior_mean") for d in final_annotated],
        "additive_posterior_std": [d.get("additive_posterior_std") for d in final_annotated],
        "additive_thompson_score": [d.get("additive_thompson_score") for d in final_annotated],
        "ei_proposal_kind": [d.get("ei_proposal_kind", "") for d in final_annotated],
        "additive_expected_improvement": [
            d.get("additive_expected_improvement") for d in final_annotated],
        "u75_sampled_class": [d.get("u75_sampled_class", "") for d in final_annotated],
        "u75_action": [d.get("u75_action", "") for d in final_annotated],
        "u75_distance": [d.get("u75_distance") for d in final_annotated],
        "u75_parent_normalized_reward": [
            d.get("u75_parent_normalized_reward") for d in final_annotated],
        "u75_neighbor_count": [d.get("u75_neighbor_count") for d in final_annotated],
        "u75_successes": [d.get("u75_successes") for d in final_annotated],
        "u75_failures": [d.get("u75_failures") for d in final_annotated],
        "u75_posterior_mean": [d.get("u75_posterior_mean") for d in final_annotated],
        "u75_posterior_std": [d.get("u75_posterior_std") for d in final_annotated],
        "u75_novelty": [d.get("u75_novelty") for d in final_annotated],
        "u75_utility": [d.get("u75_utility") for d in final_annotated],
        "u75_beta_t": [d.get("u75_beta_t") for d in final_annotated],
        "u75_acquisition": [d.get("u75_acquisition") for d in final_annotated],
        "u75_batch_seed": [d.get("u75_batch_seed") for d in final_annotated],
        "u75_draw_index": [d.get("u75_draw_index") for d in final_annotated],
        "u75_token_seed": [d.get("u75_token_seed") for d in final_annotated],
        "u75_anchor_position": [d.get("u75_anchor_position") for d in final_annotated],
        **{
            key: [design.get(key) for design in final_annotated]
            for key in U97_TRACE_FIELDS
        },
        **{
            key: [design.get(key) for design in final_annotated]
            for key in U101_TRACE_FIELDS
        },
        "mlp_mean":          [d["mlp_mean"]  for d in final_annotated],
        "mlp_std":           [d["mlp_std"]   for d in final_annotated],
        "esm_pll":           [d["esm_pll"]   for d in final_annotated],
        "blosum_dist":       [d["blosum_dist"]      for d in final_annotated],
        "mutation_novelty":  [d["mutation_novelty"] for d in final_annotated],
        "esm_pll_bucket":    [d["esm_pll_bucket"]   for d in final_annotated],
        "blosum_bucket":     [d["blosum_bucket"]    for d in final_annotated],
        "novelty_bucket":    [d["novelty_bucket"]   for d in final_annotated],
        "score":             [d["score"] for d in final_annotated],
    }).sort_values("score", ascending=False)

    history = pd.concat([history, round_df], ignore_index=True)

    print(f"\n=== ROUND {rnd} COMMITTED ===")
    verdicts = round_df["final_verdict"].value_counts().to_dict()
    print(f"  Judge verdicts: {verdicts}")
    print(f"  Mean MLP: {round_df['score'].mean():.3f}   Max: {round_df['score'].max():.3f}")
    if USE_CAI_PIPELINE:
        print(f"  Experiential knowledge ({len(experiential_knowledge)} entries):")
        for i, ln in enumerate(experiential_knowledge, 1):
            if isinstance(ln, dict):
                print(f"    [{ln.get('id', i)}] {ln.get('content', '')}")
            else:
                print(f"    [{i}] {ln}")
        print(f"  Editor: {_as_dict(editor_out).get('edits_summary', '')}")
    else:
        print(f"  Reflector new lessons ({len(reflector_out.get('new_lessons', []))}):")
        for ln in reflector_out.get("new_lessons", []):
            print(f"    • {ln}")
        print(f"  Reflector summary: {reflector_out.get('summary_for_proposer', '')}")
    display(round_df[["name", "mutations", "final_verdict", "score", "esm_pll_bucket", "judge_rationale"]])
    _save_checkpoint()
    _log(f"  ✓ checkpoint saved through round {rnd}/{N_ROUNDS} → {csv_path}")

_save_checkpoint()   # final save (redundant if a round just ran; needed if the loop was skipped on full resume)
history = history.sort_values(["round", "score"], ascending=[True, False]).reset_index(drop=True)
print(f"\n✓ saved {csv_path}")
print(f"✓ saved {dlg_path}")
print(f"✓ saved {ek_path if USE_CAI_PIPELINE else lessons_path}")
display(history)


# In[27]:


### Plot: score vs round, colored by round, marker = judge verdict
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.lines import Line2D

df_plot = pd.read_csv(csv_path)
wt_mean, _ = score_batch_with_std([WT])
WT_REF = float(wt_mean[0])

fig, ax = plt.subplots(figsize=(8, 5))
fig.patch.set_facecolor("white")
ax.set_facecolor("beige")

rounds = sorted(df_plot["round"].unique())
colors = cm.viridis([i / max(len(rounds) - 1, 1) for i in range(len(rounds))])

verdict_marker = {"keep": "o", "revise": "s", "reject": "x", "": "D"}
for rnd, color in zip(rounds, colors):
    sub = df_plot[df_plot["round"] == rnd]
    for verdict, marker in verdict_marker.items():
        s = sub[sub["final_verdict"].fillna("") == verdict]
        if len(s) == 0:
            continue
        ax.scatter(s["round"], s["score"], s=70, alpha=0.85, color=color,
                   marker=marker, edgecolor="black", linewidth=0.5)

for rnd, grp in df_plot.groupby("round"):
    ax.hlines(grp["score"].mean(), rnd - 0.15, rnd + 0.15, color="black", linewidth=1.5, zorder=3)

ax.axhline(WT_REF, color="red", linestyle="--", linewidth=1.2)

shape_legend = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor="gray", markeredgecolor="black",
           markersize=9, label="Judge verdict: keep"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor="gray", markeredgecolor="black",
           markersize=9, label="Judge verdict: revise"),
    Line2D([0], [0], marker="x", color="gray", markeredgecolor="gray",
           markersize=9, label="Judge verdict: reject (→ replaced)"),
    Line2D([0], [0], color="red", linestyle="--", label=f"WT ≈ {WT_REF:.3f}"),
]
ax.legend(handles=shape_legend, loc="best", framealpha=0.9, fontsize=9)

ax.set_xlabel("Design Round")
ax.set_ylabel("Reward Model Score")
ax.set_title(f"Debate — {CONFIG['display_name']} (rep {REP_NUMBER})")
ax.set_xticks(rounds)
ax.set_xlim(min(rounds) - 0.5, max(rounds) + 0.5)
ax.grid(False)
plt.tight_layout()
plt.savefig(png_path, dpi=200)
plt.show()
print(f"WT reward MLP score: {WT_REF:.4f}")
print(f"✓ saved {png_path}")


# In[28]:


### Post-hoc diversity analysis (NOT in any prompt — purely for paper reporting).
### Computes 4 diversity metrics on the committed designs per round:
###   1. hamming         — mean pairwise position differences (legacy)
###   2. blosum_dist     — BLOSUM62-weighted pairwise distance (treats K->R as closer than K->P)
###   3. unique_pos_aa   — count of distinct (position, AA) pairs across the 5 designs
###   4. position_cov    — count of distinct mutation positions covered

def diversity_metrics_per_round(df):
    results = []
    for rnd, grp in df.groupby("round"):
        seqs = grp["aa_seq"].tolist()
        mut_strs = grp["mutations"].tolist()

        # BLOSUM-weighted + Hamming pairwise distances
        seq_idx = [_seq_to_blosum_idx(s) for s in seqs]
        blosum_pairs, hamming_pairs = [], []
        for i in range(len(seqs)):
            for j in range(i + 1, len(seqs)):
                hamming_pairs.append(sum(a != b for a, b in zip(seqs[i], seqs[j])))
                a, b = seq_idx[i], seq_idx[j]
                diff = a != b
                if diff.sum() == 0:
                    blosum_pairs.append(0.0)
                    continue
                # Symmetric BLOSUM cost on differing positions
                self_a = BLOSUM_MATRIX[a[diff], a[diff]]
                self_b = BLOSUM_MATRIX[b[diff], b[diff]]
                cross_ab = BLOSUM_MATRIX[a[diff], b[diff]]
                cross_ba = BLOSUM_MATRIX[b[diff], a[diff]]
                cost = ((self_a - cross_ab) + (self_b - cross_ba)) / 2
                blosum_pairs.append(float(cost.sum()))

        # Unique (pos, AA) and position coverage
        all_pairs, all_positions = set(), set()
        for mut_str in mut_strs:
            for code in str(mut_str).split(","):
                m = re.fullmatch(r"([A-Z])(\d+)([A-Z])", code.strip())
                if m:
                    _, pos, new = m.groups()
                    all_pairs.add((int(pos), new))
                    all_positions.add(int(pos))

        results.append({
            "round": int(rnd),
            "hamming": float(np.mean(hamming_pairs)) if hamming_pairs else 0.0,
            "blosum_dist": float(np.mean(blosum_pairs)) if blosum_pairs else 0.0,
            "unique_pos_aa": len(all_pairs),
            "position_cov": len(all_positions),
        })
    return pd.DataFrame(results)


print("=" * 70)
print(f"  Debate (this rep, REP_NUMBER={REP_NUMBER}) — diversity per round")
print("=" * 70)
debate_div = diversity_metrics_per_round(df_plot)
print(debate_div.to_string(index=False))
print(f"\n  Mean across rounds:")
print(f"    Hamming:           {debate_div['hamming'].mean():.2f}")
print(f"    BLOSUM-weighted:   {debate_div['blosum_dist'].mean():.2f}")
print(f"    Unique (pos, AA):  {debate_div['unique_pos_aa'].mean():.1f}")
print(f"    Position coverage: {debate_div['position_cov'].mean():.1f}")


# Compare to baseline if available
import glob as _glob
baseline_dir = f"{CONFIG['results_subdir'].split('/')[0]}/gpt-5/medium"
baseline_files = sorted(_glob.glob(f"{baseline_dir}/rep*.csv"))
if baseline_files:
    print("\n" + "=" * 70)
    print(f"  Baseline ({len(baseline_files)} reps from {baseline_dir}) — averaged")
    print("=" * 70)
    all_bl = pd.concat([
        diversity_metrics_per_round(pd.read_csv(f)).assign(rep=i+1)
        for i, f in enumerate(baseline_files)
    ], ignore_index=True)
    bl_avg = all_bl.groupby("round").mean(numeric_only=True).reset_index()
    bl_avg = bl_avg.drop(columns=["rep"], errors="ignore")
    print(bl_avg.to_string(index=False))
    print(f"\n  Mean across rounds + reps:")
    print(f"    Hamming:           {all_bl['hamming'].mean():.2f}")
    print(f"    BLOSUM-weighted:   {all_bl['blosum_dist'].mean():.2f}")
    print(f"    Unique (pos, AA):  {all_bl['unique_pos_aa'].mean():.1f}")
    print(f"    Position coverage: {all_bl['position_cov'].mean():.1f}")

    # Diff
    print("\n" + "=" * 70)
    print("  Debate vs Baseline (Debate − Baseline)")
    print("=" * 70)
    print(f"    Hamming:           {debate_div['hamming'].mean() - all_bl['hamming'].mean():+.2f}")
    print(f"    BLOSUM-weighted:   {debate_div['blosum_dist'].mean() - all_bl['blosum_dist'].mean():+.2f}")
    print(f"    Unique (pos, AA):  {debate_div['unique_pos_aa'].mean() - all_bl['unique_pos_aa'].mean():+.1f}")
    print(f"    Position coverage: {debate_div['position_cov'].mean() - all_bl['position_cov'].mean():+.1f}")
else:
    print(f"\n  (No baseline reps found at {baseline_dir} for comparison.)")
