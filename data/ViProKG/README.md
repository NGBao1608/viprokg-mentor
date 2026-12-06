# ViProKG

ViProKG is a Vietnamese multimodal knowledge graph that joins Wikidata facts, Vietnamese Wikipedia text and provenance-tracked open-license images.

## Files

- `train.txt`, `valid.txt`, `test.txt`: numeric triples `head<TAB>relation<TAB>tail`.
- `entities.txt`, `relations.txt`: numeric ids `0..N-1`.
- `entity2id.txt`: `<URI> <id>`; Wikidata entities `http://www.wikidata.org/entity/Q...`, attribute values `viprokg:value/<relation>/<value>`.
- `relation2id.txt`: `<URI> <id>`; Wikidata properties `http://www.wikidata.org/entity/P...`, attribute relations `viprokg:relation/<name>`.
- `triples.tsv`: `head, relation, tail, split, kind` (`relational` or `attribute`).
- `entity_text.tsv`: `id, qid, label, text` (Vietnamese label and text).
- `attribute_values.tsv`: `value_id, relation, label, label_vi` (English and original Vietnamese label).
- `images.tsv`: `qid, commons_file, image_url, source_page, license, author, provider, sha256`.
- `images_excluded.tsv`: `qid, image_url, reason` (`license`, `content`, `missing`, `license+content`).
- `wikipedia_attribution.tsv`: `qid, page_title, url, revision_id, revision_time`.
- `../tokens/ViProKG-textual.json`: PhoBERT token ids of the word-segmented text, keyed by entity URI.
- `../tokens/ViProKG-visual.json.zip`: BEiT v2 visual tokens (196 per image), keyed by entity URI.
- `../mention_edges/<dataset>.tsv`: `describing, mentioned` (numeric ids).

## License

CC BY-SA 4.0 (`LICENSE`). Each image keeps its own license and attribution (`images.tsv`); the Vietnamese Wikipedia text is attributed in `wikipedia_attribution.tsv`.
