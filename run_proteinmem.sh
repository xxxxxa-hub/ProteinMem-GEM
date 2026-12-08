#!/usr/bin/env bash
# ProteinMem -- protected-core residual tempering.
# Launches the full matrix: 4 proteins x 5 replicates = 20 concurrent runs,
# 20 rounds x 5 designs = 100 unique measurements each.
#
#   OPENAI_API_KEY=... ./run_proteinmem.sh
#
# Override the output root with PROTEINMEM_OUT. The script refuses to write into an
# existing directory so a completed matrix is never silently overwritten.
set -uo pipefail

repo="${PROTEINMEM_REPO:-$(cd "$(dirname "$0")" && pwd)}"
python_bin="${PROTEINMEM_PYTHON:-python3}"
out="${PROTEINMEM_OUT:-$repo/runs/proteinmem}"
cd "$repo" || exit 1
proteins=(gb1 ube4b bgl3 gfp)
reps=(1 2 3 4 5)
rounds="${N_ROUNDS:-20}"

if [[ -e "$out" ]]; then
  echo "refusing to reuse existing ProteinMem output root: $out" >&2
  exit 2
fi
mkdir -p "$out/logs"

pids=()
labels=()
failed=0
for protein in "${proteins[@]}"; do
  case "$protein" in
    gb1)   mut_flags=(--n-mutations 2);                    share="0.3333333333333333" ;;
    ube4b) mut_flags=(--min-mutations 2 --max-mutations 4); share="0.6666666666666666" ;;
    bgl3)  mut_flags=(--min-mutations 1 --max-mutations 2); share="0.3333333333333333" ;;
    gfp)   mut_flags=(--min-mutations 2 --max-mutations 7); share="0.3333333333333333" ;;
    *) echo "unknown protein: $protein" >&2; exit 2 ;;
  esac
  mkdir -p "$out/$protein"
  for rep in "${reps[@]}"; do
    MPLBACKEND=Agg CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 \
      "$python_bin" "$repo/debate_protein_design.py" \
      --protein "$protein" --rep "$rep" --results-dir "$out/$protein" \
      --n-rounds "$rounds" --n-designs 5 "${mut_flags[@]}" \
      --all-gpt56-luna --search-mode mcts --balanced-portfolio --archive-surrogate \
      --unified-parent-acquisition --task-calibrated-stratified \
      --task-relocation-share "$share" --continuous-stagnation-tempering \
      --protected-core-residual-tempering \
      --stagnation-ess-min 1.0 --stagnation-ess-max 2.5 \
      --stagnation-ess-scale 3.0 \
      --task-diverse-visit-weight 0.35 \
      --task-diverse-position-weight 0.20 --prior-anchor-warmup \
      --reward-aware-advisory --ek-edit-patch --deterministic-debate-summaries \
      --skip-advisory-judge --no-esm-audit \
      >"$out/logs/${protein}_rep${rep}.log" 2>&1 &
    pids+=("$!")
    labels+=("$protein/rep$rep")
  done
done

for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    echo "[complete] ${labels[$i]}"
  else
    status=$?
    echo "[failed:$status] ${labels[$i]}" >&2
    failed=1
  fi
done
exit "$failed"
