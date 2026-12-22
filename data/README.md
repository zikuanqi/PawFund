# Data directory

The raw Kaggle starter archive and large processed caches are intentionally **not**
part of the public repository or the submission pack:

- `data/raw/competition/petfinder-ai-fur-good.zip` (~2.9 GB) and extracted files (~3.5 GB)
- `data/processed/` (~150 MB of CNN embeddings and engineered feature caches)

They are not ours to redistribute. The competition starter zip is available from
the public Kaggle competition; download it with:

```powershell
kaggle competitions download -c petfinder-ai-fur-good -p data\raw\competition
```

Then extract `petfinder-ai-fur-good.zip` into
`data/raw/competition/extracted/`. The full pipeline is in `scripts/run_all.py`.

For the public validation notebook, use the small companion archive
`submission/pawfund-processed.zip` (sanitised evaluation cache: anonymised OOF
predictions with PetID removed, aggregate summaries, metrics, synthetic logs and
de-identified campaign settings; no raw starter rows, names, descriptions or
photos). It is also what should be uploaded to Kaggle as the `pawfund-processed`
Dataset.

The 12 demo images under `app/static/demo/pets/` are a limited attributed subset
with credits in `app/static/demo/pets/CREDITS.md`.
