# Paragraph Provenance

## Development gates

Run from the repository root.

```sh
uv sync
uv run python -m unittest discover -s tests -v
```

The tests use synthetic fixtures and injected doubles. Running them needs no
network access or corpus downloads once the environment is synced.
