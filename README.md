# ViProKG and MENTOR

Code and data for the paper *"Where Do Multimodal Gains Come From? Auditing Lexical Dependence in
Multimodal Knowledge Graph Completion with ViProKG and MENTOR"*. ViProKG is a Vietnamese multimodal
knowledge graph with provenance-tracked images. MENTOR is a TuckER-based model whose text, image and
lexical channels can each be switched off.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Training needs a CUDA GPU; table scripts run on CPU without torch.

## Data

The ViProKG dataset is in `data/ViProKG/` (see `data/ViProKG/README.md`), with its tokens in
`data/tokens/` and the mention edges of the four datasets in `data/mention_edges/`. The saved run
outputs and the MENTOR input files of ViProKG are in the release archive:

```bash
curl -L -o mentor_results.zip https://github.com/NGBao1608/viprokg-mentor/releases/download/v2.0.0/mentor_results.zip
unzip mentor_results.zip -d results/
```

Images are not redistributed; download them with

```bash
python scripts/download_images.py --out images/
```

MKG-W, MKG-Y and DB15K are available from the MyGO repository (https://github.com/zjukg/MyGO).

## Repository layout

```
main.py                 entry point: train / gate / tables
args.py                 data and result paths
data/                   ViProKG (MyGO layout), tokens, mention edges of the four datasets
data_provider/          graph loader, mention-edge rule, answer-name masking, lexical features, text tensors
model/                  MENTOR
experiments/            training and evaluation, score-level gate
utils/                  masking drop, image ablation, paired confidence intervals
utils/report_results/   Tables 1-3
results/                saved results used to build the tables
scripts/                one script per table, training, image download
baselines/              adapters and patches for MoMoK and TSAM, DSoM re-implementation
```

## Usage

Tables 1, 2 and 3 (written to `build/paper_tables/`):

```bash
bash scripts/table1.sh
```

```bash
bash scripts/table2.sh
```

```bash
bash scripts/table3.sh
```

Training MENTOR_base+L on ViProKG for one seed (the text tensor `results/viprokg_inputs/T_ctx.pt` is
built first with `python -m data_provider.text_context_cli`):

```bash
bash scripts/train_viprokg.sh 42
```

Score-level gate on the rank dumps of MENTOR_base and MENTOR_base+L:

```bash
python main.py gate --base_dir <dir of MENTOR_base dumps> --plus_dir <dir of MENTOR_base+L dumps> --entity2id <entity2id.tsv> --edges data/mention_edges/MKG-Y.tsv --out gate.json
```

Note: `experiments/score_gate.py` groups queries by the query-entity feature (Sec. 4.5); the MENTOR rows of the submitted version grouped them by the pair-level mention split.

## License

Code: MIT (`LICENSE`). Data: CC BY-SA 4.0 (`LICENSE-DATA`); each image keeps its own license
(`data/ViProKG/images.tsv`). Third-party baselines keep their original terms (`baselines/NOTICE`).

## Citation

Bao Gia Nguyen, Hong Thanh Nguyen Lai, Long Nguyen. Where Do Multimodal Gains Come From? Auditing
Lexical Dependence in Multimodal Knowledge Graph Completion with ViProKG and MENTOR. Under review.
