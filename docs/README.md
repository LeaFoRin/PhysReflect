# PhysReflect project page

A standalone, responsive project page for GitHub Pages. It uses plain HTML, CSS, and JavaScript; no build step, external fonts, analytics, or backend is required.

## Local preview

From the repository root:

```bash
python -m http.server 8765 --bind 127.0.0.1 --directory docs
```

Then open `http://127.0.0.1:8765`. You can also open `index.html` directly.

## GitHub Pages

This directory is ready to be served as the repository's `/docs` Pages source. Publishing requires a separate repository update and Pages configuration; adding these local files does not publish the page.

## Contents

- `index.html`: project information, results, resource links, and citation.
- `styles.css`: responsive layout and print styles.
- `script.js`: accessible result tabs, figure enlargement, and citation copying.
- `assets/`: PhysReflect result images, the favicon, and a BibTeX download.
- `.nojekyll`: serves the directory as a static site.

The comparison images are display-optimized copies of PhysReflect paper figures. The hero displays selected PhysReflect outputs; the multi-object hero retains the geometric-reference overlay from the paper. On MSD, `Ours` means direct generalization and `Ours-FT` means the MSD-fine-tuned result. The final MSD column is a photographic reference.

Author information and citations follow the project paper. Datasets are linked to their original providers. Third-party image and dataset terms continue to apply.
