# Project homepage

The static project homepage is configured to publish at [https://yihaohu0118.github.io/WorldIDE/](https://yihaohu0118.github.io/WorldIDE/).
Its source lives in `site/`; [`.github/workflows/pages.yml`](../.github/workflows/pages.yml) deploys `site/` automatically on pushes to `main`.

> **One-time GitHub Pages setup:** In the repository **Settings → Pages**, set **Source** to **GitHub Actions** so the workflow publishes `site/` directly to `https://yihaohu0118.github.io/WorldIDE/`.

## Local preview

From the repository root:

```bash
python -m http.server 8000 --directory site
```

Open `http://localhost:8000`. No build step or JavaScript bundler is required.

## Updating the page

- Edit `site/index.html` for prose, author metadata, links, case gallery, and the default semantic results table.
- Edit `site/app.js` for the interactive readout showcase, four-tab benchmark/diagnostic comparisons, figure lightbox, and clipboard actions.
- Edit `site/style.css` for typography, palette, and responsive layout.
- Keep paper figures in `site/assets/` with descriptive `alt` text.

The default results table remains accessible without JavaScript. All reported metrics correspond directly to the frozen JSON/CSV receipts in [`receipts/`](../receipts/README.md) and `arXiv:2611.41228`.
