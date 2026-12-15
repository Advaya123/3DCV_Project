"""Build the Stage 2 test set from public data (nothing to upload).

Set A (main): DeepFashion-MultiModal test split (Parts2Whole release on HuggingFace, Apache-2.0).
  Input = the person's '_1_front' photo; held-out = the '_2_side' photo of the same person and outfit.
  People are visited in a fixed random order (seed 0), alternating men / women, and kept only if
  insightface finds one clear face in both photos (thresholds below). A person who looks like someone
  already kept (insightface ArcFace cosine > 0.45) is skipped, so every subject is a different person.
Set B: the 8 photos of real people among LHM's example images (no held-out view).

Writes  OUT/inputs/*.jpg|png, OUT/heldout/*.jpg, OUT/testset.csv, OUT/testset_sheet.jpg
"""
import argparse, csv, json, os, random, shutil, sys, threading, urllib.request
import concurrent.futures as cf
import numpy as np, cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from remote_zip import open_remote_zip
from common import face_app, biggest

HF = "https://huggingface.co/datasets/huanngzh/DeepFashion-MultiModal-Parts2Whole/resolve/main"
LHM_REAL = ["00000000_joker_2.jpg", "000000_half2.jpg", "00000_half.png", "000057.png", "0000_test.png",
            "14.JPG", "C85463B5-064E-44F1-BB96-7F6C957D4613.png", "yl.jpg"]
FRONT = dict(det=0.6, iod=30.0, max_yaw=30.0)     # input photo: clear, roughly frontal face
SIDE = dict(det=0.5, iod=12.0, min_dyaw=8.0, max_yaw=55.0)  # held-out: face visible, turned >= 8 deg vs input, |yaw| <= 55

_local = threading.local()


def _zip():
    if not hasattr(_local, "z"):
        _local.z = open_remote_zip(f"{HF}/images.zip")
    return _local.z


def fetch(member):
    data = _zip().read(member)
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), data


def one_face(app, img):
    faces = app.get(img)
    f = biggest(faces)
    if f is None:
        return None, 0
    area = lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1])
    others = sum(1 for x in faces if x is not f and area(x) > 0.3 * area(f))
    return f, others


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--lhm_examples", required=True)
    ap.add_argument("--n_df", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ins_root", default="/tmp/lhm/insightface")
    ap.add_argument("--max_tries", type=int, default=400)
    a = ap.parse_args()
    os.makedirs(f"{a.out}/inputs", exist_ok=True); os.makedirs(f"{a.out}/heldout", exist_ok=True)
    app = face_app(a.ins_root)

    test = [json.loads(l) for l in urllib.request.urlopen(f"{HF}/test.jsonl").read().decode().splitlines() if l.strip()]
    persons = sorted({t[k].rsplit("_", 2)[0] for t in test for k in ("target_id", "reference_id")})
    names = set(_zip().namelist())
    persons = [p for p in persons if f"images/{p}_1_front.jpg" in names and f"images/{p}_2_side.jpg" in names]
    rng = random.Random(a.seed); rng.shuffle(persons)
    queues = {"men": [p for p in persons if p.startswith("MEN")], "women": [p for p in persons if p.startswith("WOMEN")]}
    print(f"test-split people with a front and a side photo: {len(persons)} "
          f"(men {len(queues['men'])}, women {len(queues['women'])})")

    quota = {"men": a.n_df // 2, "women": a.n_df - a.n_df // 2}
    kept, embs, tried, rows = {"men": 0, "women": 0}, [], 0, []
    pool = cf.ThreadPoolExecutor(6)
    while tried < a.max_tries:
        if not any(kept[g] < quota[g] and queues[g] for g in kept):
            short = a.n_df - sum(kept.values())            # one group ran out (few men in the test split):
            other = [g for g in kept if queues[g]]          # fill the remaining places from the other group
            if short <= 0 or not other:
                break
            quota[other[0]] += short
            continue
        batch = []
        for g in ("men", "women"):
            need = quota[g] - kept[g]
            batch += [(g, queues[g].pop(0)) for _ in range(min(len(queues[g]), max(0, 2 * need)))]
        tried += len(batch)
        fronts = list(pool.map(lambda gp: fetch(f"images/{gp[1]}_1_front.jpg"), batch))
        sides = list(pool.map(lambda gp: fetch(f"images/{gp[1]}_2_side.jpg"), batch))
        for (g, p), (fimg, fdata), (simg, sdata) in zip(batch, fronts, sides):
            if kept[g] >= quota[g]:
                continue
            ff, fo = one_face(app, fimg)
            if ff is None or fo or ff.det_score < FRONT["det"]:
                continue
            iod = float(np.linalg.norm(ff.kps[0] - ff.kps[1])); fyaw = float(ff.pose[1])
            if iod < FRONT["iod"] or abs(fyaw) > FRONT["max_yaw"]:
                continue
            sf, so = one_face(app, simg)
            if sf is None or so or sf.det_score < SIDE["det"]:
                continue
            siod = float(np.linalg.norm(sf.kps[0] - sf.kps[1])); syaw = float(sf.pose[1])
            if siod < SIDE["iod"] or abs(syaw - fyaw) < SIDE["min_dyaw"] or abs(syaw) > SIDE["max_yaw"]:
                continue
            e = ff.normed_embedding
            if embs and max(float(e @ x) for x in embs) > 0.45:
                continue                                            # same person as one already kept
            name = f"DF_{p}"
            open(f"{a.out}/inputs/{name}.jpg", "wb").write(fdata)
            open(f"{a.out}/heldout/{name}.jpg", "wb").write(sdata)
            embs.append(e); kept[g] += 1
            rows.append(dict(name=name, set="A_deepfashion", gender=g, input=f"{a.out}/inputs/{name}.jpg",
                             heldout=f"{a.out}/heldout/{name}.jpg", front_det=round(float(ff.det_score), 3),
                             front_iod=round(iod, 1), front_yaw=round(fyaw, 1), side_yaw=round(syaw, 1),
                             side_iod=round(siod, 1), real_real_arcface=round(float(e @ sf.normed_embedding), 4)))
            print(f"  kept {name}  ({g}, iod {iod:.0f}px, yaw {fyaw:+.0f} -> side {syaw:+.0f})")
    print(f"Set A: kept {kept} after looking at {tried} people")

    for fn in LHM_REAL:
        src = os.path.join(a.lhm_examples, fn)
        if not os.path.exists(src):
            print("missing LHM example", fn); continue
        stem, ext = os.path.splitext(fn)
        name = f"LHM_{stem}"
        shutil.copy(src, f"{a.out}/inputs/{name}{ext.lower()}")
        rows.append(dict(name=name, set="B_lhm_real", gender="", input=f"{a.out}/inputs/{name}{ext.lower()}",
                         heldout="", front_det="", front_iod="", front_yaw="", side_yaw="", side_iod="",
                         real_real_arcface=""))
    with open(f"{a.out}/testset.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("wrote", f"{a.out}/testset.csv", len(rows), "subjects")

    # contact sheet for the report: input photo (top) and held-out photo (bottom) of every Set-A person
    tiles = []
    for r in rows:
        if r["set"] != "A_deepfashion":
            continue
        t = [cv2.resize(cv2.imread(r[k]), (150, 220)) for k in ("input", "heldout")]
        tiles.append(cv2.vconcat(t))
    if tiles:
        cols = 10
        while len(tiles) % cols:
            tiles.append(np.full_like(tiles[0], 255))
        sheet = cv2.vconcat([cv2.hconcat(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
        cv2.imwrite(f"{a.out}/testset_sheet.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main()
