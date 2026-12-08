# ProteinMem

Code and results for **ProteinMem: Search-Constrained Agents for Fixed-Budget Protein Sequence Optimization**, NeurIPS 2026 GEM Workshop.

ProteinMem assigns each proposal a search operation and a measured parent. A fixed language model proposes mutations within that operation’s constraints. Each batch of five evaluations updates the search history and the agents’ experiential memory.

![ProteinMem assigns constrained proposals, evaluates a batch, and updates the search history.](figures/method.png)

## Results

Best reward-model score after 100 evaluations, reported as mean ± sample standard deviation over five independent runs per protein (Table 1).

| Method | avGFP | Ube4b | GB1 | Bgl3 |
| --- | ---: | ---: | ---: | ---: |
| ProteinMem | 3.952 ± 0.012 | 5.769 ± 0.453 | 2.553 ± 0.021 | 2.105 ± 0.102 |

![Best score across evaluations for ProteinMem and the leading baselines on each benchmark.](figures/trajectories.png)

- [Table 1](results/table1.csv) includes all 13 baselines. [Table 14](results/table14.csv) includes all five component ablations. Both tables use the values printed in the GEM manuscript.
- The four protein directories under [results](results/) contain all 2,000 ProteinMem evaluations and the configuration for each run. The avGFP directory is named `gfp`. Each run’s endpoint is the largest value in its `score` column.
- [Baseline endpoints](results/baseline_endpoints.csv) contains the five individual scores for 11 baselines. [Ablation endpoints](results/ablation_endpoints.csv) contains the individual scores for four ablations. ESM-1v, PABLO and the position-novelty ablation are available at manuscript-summary resolution.

## Verify the archived runs

From the repository root, run the following commands with Python 3.12. The check reads the CSVs and run configurations, verifies the evaluation budget and unique candidates, and compares the 20 recomputed endpoints with the archived values. It runs offline on CPU after the dependencies are installed.

```bash
python -m pip install numpy pandas
python analysis/verify_endpoints.py
```

## Run ProteinMem

1. Install the dependencies and download the [reward-model checkpoints](https://github.com/xxxxxa-hub/ProteinMem-GEM/releases/tag/gem-2026). The archive contains the 33 frozen models used for scoring.

   ```bash
   python -m pip install -r requirements.txt
   gh release download gem-2026 -R xxxxxa-hub/ProteinMem-GEM -p reward_models.tar.gz
   tar -xzf reward_models.tar.gz
   python -m analysis.rescore
   ```

   The last command compares ensemble predictions with all 2,000 archived scores on CPU. It requires no language-model credentials. The SHA-256 digest of the checkpoint archive is `c24deb6319af42559def5d7bf6ff281540c70430f114dd75f0d373b199591c35`.

2. Set `OPENAI_API_KEY` in your environment or copy `.env.example` to `.env` and enter the key there. The experiments used the OpenAI Responses API with `gpt-5.6-luna` and medium reasoning effort. A fresh run requires access to that deployment. LLM sampling can produce different trajectories on reruns.

3. Launch the paper’s 20-run matrix from the repository root.

   ```bash
   ./run_proteinmem.sh
   ```

   The launcher starts four tasks × five replicates concurrently and writes fresh results to `runs/proteinmem/`. Each replicate uses 20 rounds of five evaluations. Set `PROTEINMEM_OUT` to choose a new output directory.
