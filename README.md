# Solder 3D

Turn a set of workshop photos into a **reviewable CAD draft**. Start from 1–12 views of a part, describe its visible geometry in JSON, then build a GLB and an offline browser viewer. Supply a measured span for eligible solid models to also export STEP.

<p><img src="example/views/03.jpg" alt="Blue plate with four corner holes and a raised ring" width="32%"> <img src="example/views/04.jpg" alt="Underside showing the central through hole" width="32%"> <img src="example/views/06.jpg" alt="Sixth view held out for silhouette testing" width="32%"></p>

This is the standalone open-source core of Solder 3D. It includes packet preparation, the geometry contract, the Open CASCADE compiler and a WebGL 2 viewer. The private desktop bridge, phone pairing and voice services are outside this edition. The CLI makes no network requests. You can author a proposal yourself or ask a vision model such as Codex to produce one. No API key is required to run the example.

## Try the plate

Use Python 3.12 in a fresh virtual environment. From the repository root run:

```sh
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# On Windows PowerShell use .\.venv\Scripts\Activate.ps1 instead
python -m pip install -r requirements.txt
python solder.py build example build
python example/recheck.py example/views build
```

Open **build/index.html** locally. Drag to orbit or select a preset view. The same directory contains the GLB, STEP and a JSON report. Use a fresh output directory for each build to keep revisions separate.

The synthetic fixture uses five input views and one measured dimension, 64 mm. The sixth view is reserved for evaluation. The check reloads each export, checks the 64 × 36 × 14 mm bounds and five top openings, then compares a fixed-camera silhouette against the sixth image. The local reference run scored **0.999086 intersection over union** for both formats. That score applies only to this fixture. It cannot establish fit or accuracy on real photos. Recreate the reference images independently with `python example/render_reference.py reference`.

## Work with your own pictures

1. Photograph the same object from above, the side and an oblique angle. Include the underside when openings matter. Place the images outside this checkout.
2. Prepare a packet using JPEG, PNG or WebP files. Only use `--mm` for the measured longest side of the bounding box in the pictured configuration. Omit it for relative scale.

```sh
python solder.py prepare packet top.jpg side.jpg angle.jpg --mm 64
```

3. Inspect the numbered JPEGs for sensitive details. If using a model, give it only those images, `packet/prompt.txt` and `packet/schema.json`. This is a manual handoff. Save the returned JSON as `packet/proposal.json`. Keep the task identifier from the prompt.
4. Run `python solder.py build packet result`. Read `result/report.json` and compare every view with your photos. A `need_views` result lists missing evidence and produces no geometry.

## What the compiler checks

Each part records its source views and an evidence level. The [contract](spec/contract.txt) defines primitives, revolved profiles, extrusions, circular patterns, through holes and visible wire fragments. Rotations apply in X, Y, Z order before translation. The compiler validates dimensions, contour and hole limits, then reads exported geometry back and checks its bounds. It never executes model-generated code.

Relative drafts normalize the longest side to 100 units. STEP requires a scale anchor and no unresolved wire ends. Keep hidden routes and electrical intent out of proposals. All models remain unverified. Check dimensions independently before making parts.

## Contributing

Run `python -m unittest discover -s tests -v` and the plate check above. For a geometry bug, include a minimal synthetic proposal, expected dimensions and the affected view. Please keep personal photos, credentials and machine-specific settings out of issues and pull requests. The Git allowlist excludes local packets and outputs by default.

[MIT license](LICENSE) · Maintained by [Andrew Galaiko](https://github.com/endrymagolas-wq)
