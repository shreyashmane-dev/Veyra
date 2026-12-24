# VeyraTokenizer: Byte-Level BPE

VEYRA uses its own byte-level byte-pair-encoding tokenizer implemented in
`veyra/tokenizer/bpe.py`.

## Features

- **Byte-level coverage:** 256 raw UTF-8 byte tokens (`<0x00>`..`<0xFF>`) plus
  special tokens, so arbitrary text can round-trip without unknown-byte crashes.
- **Special tokens:** `<PAD>` (0), `<UNK>` (1), `<BOS>` (2), `<EOS>` (3),
  `<USER>` (4), `<ASSISTANT>` (5), `<SYSTEM>` (6), `<TOOL>` (7), `<THOUGHT>` (8).
- JSON serialization of vocabulary and merges, batch encoding helpers and
  optional training progress reporting.

## CLI

```bash
python -m veyra.cli.main tokenizer train --corpus data/raw/bootstrap_corpus.txt --vocab-size 1024 --output data/tokenizer
python -m veyra.cli.main tokenizer inspect --path data/tokenizer
python -m veyra.cli.main tokenizer stats --path data/tokenizer
python -m veyra.cli.main tokenizer encode --path data/tokenizer --text "Hello VEYRA"
python -m veyra.cli.main tokenizer decode --path data/tokenizer --ids "2, 81, 295, 3"
```

Tokenizer files are local artifacts. Do not commit tokenizers trained on private
or restricted data; `data/tokenizer/` in this repository is a small bootstrap
artifact used by local smoke tests.
