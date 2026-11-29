"""Operator-only training of a ball-only detector on SoccerNet Game State Reconstruction. Never deployed.

    python -m modal run deploy/modal_ball_train.py --stage prepare
    python -m modal run --detach deploy/modal_ball_train.py --stage train [--variants yolov8m,yolov8m-p2] [--epochs 25]
    python -m modal run deploy/modal_ball_train.py --stage fetch --out-dir models/ball

`prepare` downloads the dataset's `train` and `valid` archives inside Modal (about 10 GB each, never to this
computer), keeps every Nth frame of each clip with its labelled ball box, and stores them in YOLO layout on
the `laas-eval` volume under `ball-train/`, one archive per split. Frames with no labelled ball are kept as empty examples.
`train` fine-tunes one single-class detector per variant from COCO weights at 1280 px, saving its checkpoint
to the volume after every epoch so an interrupted run carries on. `fetch` copies the best weights here.

The 13 clips used for scoring (`deploy/modal_ball_eval.py`, `deploy/modal_gsr_eval.py`) are from the `test`
archive, which this script never reads.

Dataset: https://huggingface.co/datasets/SoccerNet/SN-GSR-2025 (public, not gated, tagged GPL-3.0).
"""
from pathlib import Path
import sys

import modal

ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/app")
sys.path.insert(0, str(ROOT))

DATASET_URL = "https://huggingface.co/datasets/SoccerNet/SN-GSR-2025/resolve/main/{split}.zip"
app = modal.App("laas-ball-train")
volume = modal.Volume.from_name("laas-eval", create_if_missing=False)
STORE = Path("/eval/ball-train")
EVERY = {"train": 4, "valid": 12}  # neighbouring frames at 25 fps are nearly the same picture
# name -> (model definition, weights it starts from)
VARIANTS = {"yolov8m": ("yolov8m.pt", None), "yolov8m-p2": ("yolov8m-p2.yaml", "yolov8m.pt")}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch==2.13.0", "torchvision==0.28.0", index_url="https://download.pytorch.org/whl/cu126")
    .pip_install("ultralytics==8.4.178", "pyyaml")
    .run_commands("mkdir -p /models && cd /models && python -c \"from ultralytics import YOLO; YOLO('yolov8m.pt')\"")
    .add_local_dir(str(ROOT / "workers"), "/app/workers", copy=True, ignore=["**/__pycache__/**", "**/*.pyc"])
    .env({"PYTHONPATH": "/app"})
)


@app.function(image=image, cpu=4, memory=8192, volumes={"/eval": volume}, timeout=7200, retries=0, ephemeral_disk=524288)
def prepare(split: str, every: int):
    """Store every `every`th frame of each clip in `split` with its ball label. Returns what was stored."""
    import json
    import shutil
    import urllib.request
    import zipfile
    from workers.video import ball_benchmark as bb

    import io
    import tarfile

    # One archive per split: reading thousands of small files back from a volume is far slower than one large file.
    done, packed = STORE / f"{split}.json", STORE / f"{split}.tar"
    if done.is_file() and packed.is_file():
        return dict(json.loads(done.read_text(encoding="utf-8")), stored="already")
    archive_path = Path(f"/tmp/{split}.zip")
    request = urllib.request.Request(DATASET_URL.format(split=split), headers={"User-Agent": "laas-eval"})
    with urllib.request.urlopen(request, timeout=600) as response, archive_path.open("wb") as out:
        while chunk := response.read(1 << 24):
            out.write(chunk)
    archive = zipfile.ZipFile(archive_path)
    names = set(archive.namelist())
    STORE.mkdir(parents=True, exist_ok=True)
    local = Path(f"/tmp/{split}.tar")
    tar = tarfile.open(local, "w")

    def add(name, data):
        info = tarfile.TarInfo(name)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))

    clips = {}
    for label_file in sorted(name for name in names if name.endswith("/Labels-GameState.json")):
        sequence = label_file.split("/")[-2]
        prefix = label_file[:-len("Labels-GameState.json")]
        document = json.loads(archive.read(label_file))
        balls, _ = bb.load_balls(document)
        sizes = {int(Path(item["file_name"]).stem) - 1: (item.get("width") or 1920, item.get("height") or 1080) for item in document["images"]}
        kept = with_ball = 0
        for frame in sorted(sizes):
            member = f"{prefix}img1/{frame + 1:06d}.jpg"
            if frame % every or member not in names:
                continue
            width, height = sizes[frame]
            add(f"images/{split}/{sequence}_{frame:06d}.jpg", archive.read(member))
            text = ""
            if frame in balls:
                x1, y1, x2, y2 = balls[frame]
                x1, y1, x2, y2 = max(0., x1), max(0., y1), min(float(width), x2), min(float(height), y2)
                if x2 - x1 >= 1 and y2 - y1 >= 1:
                    text = f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}\n"
                    with_ball += 1
            add(f"labels/{split}/{sequence}_{frame:06d}.txt", text.encode())
            kept += 1
        clips[sequence] = dict(frames=kept, with_ball=with_ball)
    summary = dict(split=split, every=every, clips=len(clips), frames=sum(c["frames"] for c in clips.values()),
                   with_ball=sum(c["with_ball"] for c in clips.values()), per_clip=clips)
    tar.close()
    shutil.copyfile(local, packed)
    done.write_text(json.dumps(summary), encoding="utf-8")
    volume.commit()
    return summary


@app.function(image=image, gpu=["A100-40GB", "L40S", "A10G"], cpu=8, memory=32768, volumes={"/eval": volume}, timeout=86400, retries=2)
def train(variant: str, epochs: int = 25, image_size: int = 1280):
    """Fine-tune one variant; the checkpoint goes to the volume after every epoch, and a restart carries on from it."""
    import json
    import shutil
    import torch
    import yaml
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("No GPU")
    volume.reload()
    out = STORE / "runs" / variant
    if (out / "done.json").is_file():
        return json.loads((out / "done.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    data = Path("/tmp/data")  # the container's own disk reads far faster than the volume
    if not data.is_dir():
        import tarfile
        for split in EVERY:
            with tarfile.open(STORE / f"{split}.tar") as packed:
                packed.extractall(data, filter="data")
    (data / "data.yaml").write_text(yaml.safe_dump(dict(path=str(data), train="images/train", val="images/valid", names={0: "ball"})), encoding="utf-8")
    work = Path("/tmp/runs") / variant

    def keep(trainer):
        for path in (trainer.last, trainer.best, trainer.save_dir / "results.csv"):
            if Path(path).is_file():
                shutil.copy2(path, out / Path(path).name)
        volume.commit()

    resumed = (out / "last.pt").is_file()
    if resumed:
        (work / "weights").mkdir(parents=True, exist_ok=True)
        shutil.copy2(out / "last.pt", work / "weights" / "last.pt")
        if (out / "results.csv").is_file():
            shutil.copy2(out / "results.csv", work / "results.csv")
        model = YOLO(str(work / "weights" / "last.pt"))
        model.add_callback("on_fit_epoch_end", keep)
        model.train(resume=True)
    else:
        definition, start = VARIANTS[variant]
        model = YOLO(f"/models/{definition}" if definition.endswith(".pt") else definition)
        if start:
            model.load(f"/models/{start}")
        model.add_callback("on_fit_epoch_end", keep)
        model.train(data=str(data / "data.yaml"), epochs=epochs, imgsz=image_size, batch=.7, workers=8, device=0, project="/tmp/runs", name=variant,
                    exist_ok=True, patience=8, cos_lr=True, close_mosaic=5, plots=False, seed=0)
    keep(model.trainer)
    metrics = {k: round(float(v), 4) for k, v in (model.trainer.metrics or {}).items()}
    summary = dict(variant=variant, epochs_asked=epochs, image_size=image_size, resumed=resumed, gpu=torch.cuda.get_device_name(0), final=metrics)
    (out / "done.json").write_text(json.dumps(summary), encoding="utf-8")
    volume.commit()
    return summary


@app.local_entrypoint()
def main(stage: str, variants: str = "yolov8m,yolov8m-p2", epochs: int = 25, out_dir: str = "models/ball"):
    import json
    import subprocess

    names = [name.strip() for name in variants.split(",") if name.strip()]
    if unknown := [name for name in names if name not in VARIANTS]:
        raise SystemExit(f"--variants must be from {', '.join(VARIANTS)}; got {unknown}")
    if stage == "prepare":
        for summary in prepare.starmap(EVERY.items()):
            print(json.dumps({k: v for k, v in summary.items() if k != "per_clip"}), flush=True)
    elif stage == "train":
        for name, summary in zip(names, train.map(names, kwargs=dict(epochs=epochs), return_exceptions=True)):
            print(name, summary if isinstance(summary, Exception) else json.dumps(summary), flush=True)
    elif stage == "fetch":
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name in names:
            for file in ("best.pt", "results.csv", "done.json"):
                subprocess.run([sys.executable, "-m", "modal", "volume", "get", "--force", "laas-eval", f"ball-train/runs/{name}/{file}", str(out / f"{name}-{file}")], check=False)
    else:
        raise SystemExit("--stage must be prepare, train or fetch")
