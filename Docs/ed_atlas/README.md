# ED Atlas

The authoritative ED Atlas documentation is now
[`src/resources/ed_atlas/README.md`](../../src/resources/ed_atlas/README.md). That directory
contains the package, the shipped posteriors in `data/`, and the one-off conversion script.

Quick usage with `src/` on `PYTHONPATH`:

```python
from ed_atlas import EdAtlas

atlas = EdAtlas()
p_death = atlas.predict_death(age=65, is_male=1, sctids=["271594007"])
```

On first run, prediction grids are computed from the shipped posteriors and cached in
`~/.cache/ed_atlas/`.

Key paths:

| Path | What |
|---|---|
| `src/resources/ed_atlas/__init__.py` | Public package exports |
| `src/resources/ed_atlas/_lookup.py` | Lookup and posterior implementation |
| `src/resources/ed_atlas/data/*.npz` | Shipped posteriors |
| `src/resources/ed_atlas/convert_traces.py` | One-off trace conversion, not needed at runtime |

Do not use `Data/ed_atlas/`; that path is from the pre-refactor layout. See
[`Docs/architecture/README.md`](../architecture/README.md) for the current repository map.
