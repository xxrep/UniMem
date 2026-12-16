## UniMem: Towards Unified Memory Adaptation for LLM Agents

Equipping large language models (LLMs) with external memory banks is a critical stepping stone towards autonomous
agents. Current approaches have concentrated substantial efforts on the design of memory construction and retrieval
mechanisms. However, they typically relegate memory utilization to the simplistic concatenation of explicit texts for
LLM inputs, thereby remaining constrained by the fundamental bottlenecks of context overload and semantic dilution. In
response to this dilemma, we present UniMem, a unified memory adaptation framework that empowers LLM agents to
holistically harness memory information, extending beyond textual signals into latent and parametric dimensions.
Operating along these pathways, UniMem not only elevates contextual density through latent compression, but also
facilitates semantic grounding via parametric modulation. Extensive experiments show that UniMem (I) achieves superior
performance across diverse benchmarks, including long-term dialogue, memory personalization, and open-domain question
answering; and (II) can seamlessly complement prevailing memory construction and retrieval mechanisms for synergistic
enhancements.

### 🛠️ Requirements
- python >= 3.10
- torch >= 2.4
- transformers >= 4.56
- bm25s, PyStemmer, numpy, pyyaml, datasets

```bash
pip install -r requirements.txt
```

The backbone instruction-tuned LLM is expected under `models/backbone`. Alternative paths can be specified via
`--set model.base=/path/to/model` for training and `--model /path/to/model` for split generation.

### 📚 Datasets

| Dataset | Files |
|---|---|
| PersonaMem | `questions_*.csv`, `shared_contexts_*.jsonl` |
| LoCoMo | `locomo10.json` |
| HotpotQA | distractor-setting questions (downloaded by the script), Wikipedia abstracts as the memory bank |

The HotpotQA memory bank is a jsonl file with one `{"title", "text"}` object per line.

### 🚀 Quick Start

#### 1. Generate splits
```bash
python scripts/prepare_personamem.py \
    --questions questions_32k.csv questions_128k.csv \
    --contexts shared_contexts_32k.jsonl shared_contexts_128k.jsonl
python scripts/prepare_locomo.py --input locomo10.json
python scripts/prepare_hotpotqa.py --corpus wiki_abstracts.jsonl
```

Each script retrieves the memory of every question with BM25 and writes `data/<dataset>/{train,dev,test}.jsonl`.

#### 2. Train
```bash
torchrun --nproc_per_node=8 scripts/train.py --config configs/personamem.yaml --name unimem
```

#### 3. Evaluate
```bash
torchrun --nproc_per_node=8 scripts/evaluate.py --run_dir runs/personamem/unimem --splits dev test
```

### 📊 Output
- **Logs**: `runs/<dataset>/<name>/history.jsonl`, together with the resolved `config.yaml`.
- **Model**: `model.pt`, containing only the adaptation weights selected on the development split.
- **Metrics / predictions**: `metrics.json` and `predictions_test.jsonl`.

### 🧱 Repository Layout
```
unimem/
  config.py        # All options and their defaults
  modules.py       # Adapted linear layer, checkpointed layer and HyperModulator
  model.py         # Compressor, soft prompt, dynamic LoRA and generation
  tasks.py         # Benchmark prompts and scoring
  data.py          # Data loading and batching
  retrieval.py     # BM25 retrieval and context fitting
  prepare.py       # Split construction
  trainer.py       # Supervised warm-up followed by GRPO
  evaluation.py    # Distributed evaluation
scripts/           # Entry points
configs/           # Benchmark configurations
```
