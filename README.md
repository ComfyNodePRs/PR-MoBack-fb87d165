# MoBack Project Page

Official project homepage for **MoBack: End-to-End Video Background Replacement with Versatile Guidance**.

## Structure

```text
MoBack-Page/
├── index.html          # Main project page
├── styles.css          # Matte-dark cinema gallery styling + light theme
├── app.js              # Interactive film chapters, gallery, benchmarks & EN/中文 i18n
├── .nojekyll           # Bypass Jekyll on GitHub Pages
└── assets/
    ├── brand/          # MoBack icon
    ├── figures/        # Vector SVG paper figures (Figures 1–4)
    ├── gallery/        # Cleaned comparison clips & posters (Tasks A/B/C, films, T2V, baselines)
    └── videos/         # Compressed 1080p showcase film & poster
```

## Local Preview

```bash
python3 -m http.server 8765
# Open http://localhost:8765/
```

## Publish to GitHub Pages

This branch (`gh-pages`) deploys to `https://orange-3dv-team.github.io/MoBack/` from the `Orange-3DV-Team/MoBack` repository.

```bash
git push -u origin gh-pages
```

In **Settings → Pages**, set **Source** to **Deploy from a branch** (`gh-pages` / `/ (root)`).

## License

Licensed under the [Apache License 2.0](LICENSE).
