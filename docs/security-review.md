# ID-X Notebook Security Review

The original notebook (`Final Task_PBI_IDX_Farih Muwaffaq.ipynb`, 134 cells, 37 outputs)
was scanned for credential-like strings.

- Direct `AIza...` Google API key pattern: **0 hits** in source or outputs.
- One base64 blob in a PNG output cell matched a 25-char segment by chance; decoding it
  yields binary image data, not a key. **False positive.**
- No other secrets (tokens, passwords, private keys) were found in cell sources or outputs.

The notebook is left untouched on the feature branch; no output sanitization was required.
The reproducible replacement pipeline is in `scripts/` and `tests/`.
