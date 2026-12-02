## Summary

<!-- What changed, and why? -->

## Checklist

- [ ] If modules, data folders, documentation, or branch-only status changed, I updated both
      `Docs/architecture/*.dot` sources and `Docs/architecture/README.md`.
- [ ] I ran `python3 Docs/architecture/render.py` and committed the updated SVGs.
- [ ] I ran `python3 .github/scripts/check_links.py`.
- [ ] If synthetic generation changed, I ran a smoke test such as
      `python3 src/core/data_pipeline/synthetic/generate_data.py -n 20 -s 42 -o /tmp/synth-check --overwrite`.

CI checks diagram freshness, relative Markdown links, and a small synthetic generator run. It cannot
infer architecture changes, so the diagram and documentation updates remain the PR author's
responsibility.
