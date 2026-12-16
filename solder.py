"""Prepare numbered photos or compile a checked Solder 3D proposal."""
import argparse
import base64
import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "core"))


def write(folder, name, data):
    (folder / name).write_text(json.dumps(data, indent=2, ensure_ascii=False,
                                          allow_nan=False) + "\n", encoding="utf-8")


def prepare(args):
    from PIL import Image, ImageOps

    if not 1 <= len(args.photos) <= 12:
        raise ValueError("Choose 1 to 12 images of one object")
    if args.mm is not None and not 0.1 <= args.mm <= 2000:
        raise ValueError("Expected largest span in mm, between 0.1 and 2000")
    out = args.folder
    out.mkdir(parents=True)
    task = dict(id=str(uuid.uuid4()), views=len(args.photos), span=args.mm)
    for index, photo in enumerate(args.photos, 1):
        with Image.open(photo, formats=("JPEG", "PNG", "WEBP")) as image:
            if image.width * image.height > 40000000 or getattr(image, "n_frames", 1) != 1:
                raise ValueError("Expected a still image up to 40 megapixels")
            frame = ImageOps.exif_transpose(image).convert("RGB")
            frame.thumbnail((1800, 1800))
            frame.info.clear()
            frame.save(out / f"{index:02d}.jpg", quality=94)
    write(out, "task.json", task)
    spec = ROOT / "spec"
    (out / "schema.json").write_bytes((spec / "schema.json").read_bytes())
    prompt = (spec / "contract.txt").read_text(encoding="utf-8")
    scale = f"Largest measured side: {args.mm} mm." if args.mm else "Relative units only."
    prompt += f"\nTask UUID: {task['id']}\nPhotos: {task['views']}\n{scale}\n"
    (out / "prompt.txt").write_text(prompt, encoding="utf-8")
    print("Review the numbered images before sharing. Save the JSON response as proposal.json.")


def build(args):
    from astra_cad import compile_plan, validate

    task = json.loads((args.folder / "task.json").read_text(encoding="utf-8-sig"))
    with (args.folder / "proposal.json").open("rb") as f:
        raw = f.read(240001)
    if len(raw) > 240000:
        raise ValueError("Proposal is too large")
    plan = json.loads(raw.decode("utf-8-sig"))
    key = str(uuid.UUID(task["id"]))
    inputs = plan, key, task["views"], task.get("span")
    validate(*inputs)
    out = args.output
    out.mkdir(parents=True)
    report = compile_plan(*inputs, out)
    write(out, "report.json", report)
    if report["glb"]:
        binary = (out / "draft.glb").read_bytes()
        html = (ROOT / "core/viewer.html").read_text(encoding="utf-8")
        html = html.replace("__MODEL__", base64.b64encode(binary).decode("ascii"))
        (out / "index.html").write_text(html, encoding="utf-8")
    print(report["decision"], report["scale"], out)
    for note in report["missing"]:
        print(json.dumps(note, ensure_ascii=True) if not sys.stdout.encoding else
              note.encode(sys.stdout.encoding, "replace").decode(sys.stdout.encoding))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    prep = sub.add_parser("prepare", help="Make a new photo packet without uploading it")
    prep.add_argument("folder", type=Path)
    prep.add_argument("photos", type=Path, nargs="+")
    prep.add_argument("--mm", type=float, help="Measured longest side")
    prep.set_defaults(run=prepare)
    make = sub.add_parser("build", help="Read task.json and proposal.json")
    make.add_argument("folder", type=Path)
    make.add_argument("output", type=Path, help="New directory")
    make.set_defaults(run=build)
    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, KeyError, ValueError, TypeError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
