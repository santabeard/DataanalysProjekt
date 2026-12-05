# ED Atlas (legacy location)

> **Moved.** The ED Atlas package now lives in `src/resources/ed_atlas/`. This older copy under
> `Docs/bayesianUpdating/` is retained only for history and should not be imported or executed.
> See [`src/resources/ed_atlas/README.md`](../../../src/resources/ed_atlas/README.md) for current
> usage, paths, and conversion instructions.

Current import:

```python
from ed_atlas import EdAtlas

atlas = EdAtlas()
p_death = atlas.predict_death(age=65, is_male=1, sctids=["271594007"])
```

The old `from resources.bayesianUpdating.synth_ed_atlas import EdAtlas` path and the old
`Data/ed_atlas/*.npz` location are both pre-refactor and no longer exist on `main`.
