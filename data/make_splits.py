"""Chia tập dữ liệu chống rò rỉ theo D3 và mục 4.5 (tác vụ W2-04)."""
import argparse
import json
import math
import random
import shutil
from collections import defaultdict
from pathlib import Path


def _list_stems(img_dir: Path) -> list[str]:
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục ảnh: {img_dir}")
    stems = sorted(p.stem for p in img_dir.glob("*.jpg"))
    if not stems:
        raise RuntimeError(f"Thư mục rỗng (không có .jpg): {img_dir}")
    return stems


def _city_of(stem: str) -> str:
    # Định dạng tên file Cityscapes: <city>_<seq>_<frame>
    return stem.split("_", 1)[0]


def split_cityscapes(
    train_stems: list[str],
    val_stems: list[str],
    min_val_tune_ratio: float = 0.09,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Tách Cityscapes train theo THÀNH PHỐ thành cs_train_core và cs_val_tune (>= 9%)."""
    by_city: dict[str, list[str]] = defaultdict(list)
    for s in sorted(train_stems):
        by_city[_city_of(s)].append(s)

    cities = sorted(by_city.keys())
    rng = random.Random(seed)
    rng.shuffle(cities)

    target_min = math.ceil(min_val_tune_ratio * len(train_stems))
    tune_cities: list[str] = []
    tune_count = 0
    for city in cities:
        if tune_count >= target_min:
            break
        tune_cities.append(city)
        tune_count += len(by_city[city])

    if tune_count < target_min:
        raise RuntimeError(f"Không đủ ảnh cho cs_val_tune: {tune_count} < {target_min}")

    tune_city_set = set(tune_cities)
    cs_val_tune = sorted(s for c in tune_cities for s in by_city[c])
    cs_train_core = sorted(s for c, items in by_city.items() if c not in tune_city_set for s in items)
    cs_val = sorted(val_stems)

    return {
        "cs_train_core": cs_train_core,
        "cs_val_tune": cs_val_tune,
        "cs_val": cs_val,
        "_tune_cities": sorted(tune_cities),
        "_core_cities": sorted(c for c in by_city if c not in tune_city_set),
    }


def split_bdd100k(
    train_stems: list[str],
    val_stems: list[str],
    n_val_tune: int = 500,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Tách ngẫu nhiên 500 ảnh từ BDD train thành bdd_val_tune; giữ nguyên bdd_train_unlab."""
    all_train = sorted(train_stems)
    if len(all_train) <= n_val_tune:
        raise ValueError(f"Số ảnh BDD train ({len(all_train)}) phải lớn hơn bdd_val_tune ({n_val_tune})")

    rng = random.Random(seed)
    tune_set = set(rng.sample(all_train, k=n_val_tune))

    bdd_val_tune = sorted(tune_set)
    bdd_train_core = sorted(s for s in all_train if s not in tune_set)
    bdd_train_unlab = list(all_train)
    bdd_val = sorted(val_stems)

    return {
        "bdd_train_core": bdd_train_core,
        "bdd_val_tune": bdd_val_tune,
        "bdd_train_unlab": bdd_train_unlab,
        "bdd_val": bdd_val,
    }


def verify_splits(
    splits: dict[str, list[str]],
    expected_cs_train: int | None = None,
    expected_cs_val: int | None = None,
    expected_bdd_train: int | None = None,
    expected_bdd_val: int | None = None,
    min_val_tune_ratio: float = 0.09,
    expected_bdd_val_tune: int = 500,
) -> None:
    """Kiểm tra tính không giao nhau (theo tên và theo thành phố) và tổng khớp số ảnh gốc."""
    cs_core = splits["cs_train_core"]
    cs_tune = splits["cs_val_tune"]
    cs_val = splits["cs_val"]

    # Không trùng lặp nội bộ
    for name in ("cs_train_core", "cs_val_tune", "cs_val", "bdd_train_core", "bdd_val_tune", "bdd_train_unlab", "bdd_val"):
        items = splits[name]
        assert len(items) == len(set(items)), f"{name}: có tên ảnh trùng lặp"

    # Cityscapes: không giao nhau theo tên và theo thành phố
    assert set(cs_core).isdisjoint(cs_tune), "Rò rỉ tên ảnh giữa cs_train_core và cs_val_tune"
    assert set(cs_core).isdisjoint(cs_val), "Rò rỉ tên ảnh giữa cs_train_core và cs_val"
    assert set(cs_tune).isdisjoint(cs_val), "Rò rỉ tên ảnh giữa cs_val_tune và cs_val"

    cities_core = {_city_of(s) for s in cs_core}
    cities_tune = {_city_of(s) for s in cs_tune}
    cities_val = {_city_of(s) for s in cs_val}
    assert cities_core.isdisjoint(cities_tune), f"Rò rỉ thành phố cs_train_core vs cs_val_tune: {cities_core & cities_tune}"
    assert cities_core.isdisjoint(cities_val), f"Rò rỉ thành phố cs_train_core vs cs_val: {cities_core & cities_val}"
    assert cities_tune.isdisjoint(cities_val), f"Rò rỉ thành phố cs_val_tune vs cs_val: {cities_tune & cities_val}"

    total_cs_train = len(cs_core) + len(cs_tune)
    assert len(cs_tune) >= math.ceil(min_val_tune_ratio * total_cs_train), (
        f"cs_val_tune ({len(cs_tune)}) < {min_val_tune_ratio * 100:.1f}% của {total_cs_train}"
    )
    if expected_cs_train is not None:
        assert total_cs_train == expected_cs_train, f"Tổng CS train {total_cs_train} != {expected_cs_train}"
    if expected_cs_val is not None:
        assert len(cs_val) == expected_cs_val, f"CS val {len(cs_val)} != {expected_cs_val}"

    # BDD100K: không giao nhau và tổng khớp
    bdd_core = splits["bdd_train_core"]
    bdd_tune = splits["bdd_val_tune"]
    bdd_unlab = splits["bdd_train_unlab"]
    bdd_val = splits["bdd_val"]

    assert set(bdd_core).isdisjoint(bdd_tune), "Rò rỉ giữa bdd_train_core và bdd_val_tune"
    assert set(bdd_core).isdisjoint(bdd_val), "Rò rỉ giữa bdd_train_core và bdd_val"
    assert set(bdd_tune).isdisjoint(bdd_val), "Rò rỉ giữa bdd_val_tune và bdd_val"
    assert set(bdd_unlab) == (set(bdd_core) | set(bdd_tune)), "bdd_train_unlab phải bằng toàn bộ BDD train"
    assert len(bdd_tune) == expected_bdd_val_tune, f"bdd_val_tune {len(bdd_tune)} != {expected_bdd_val_tune}"

    total_bdd_train = len(bdd_core) + len(bdd_tune)
    if expected_bdd_train is not None:
        assert total_bdd_train == expected_bdd_train, f"Tổng BDD train {total_bdd_train} != {expected_bdd_train}"
    if expected_bdd_val is not None:
        assert len(bdd_val) == expected_bdd_val, f"BDD val {len(bdd_val)} != {expected_bdd_val}"


def write_splits(splits: dict[str, list[str]], out_dir: Path, mirror_dir: Path | None = None) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if mirror_dir is not None:
        mirror_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    public_keys = [
        "cs_train_core",
        "cs_val_tune",
        "cs_val",
        "bdd_train_core",
        "bdd_val_tune",
        "bdd_train_unlab",
        "bdd_val",
    ]
    for key in public_keys:
        dst = out_dir / f"{key}.txt"
        content = "\n".join(splits[key]) + "\n"
        dst.write_text(content, encoding="utf-8")
        written.append(dst)
        if mirror_dir is not None:
            shutil.copy2(dst, mirror_dir / f"{key}.txt")
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description="Tạo danh sách chia tập data/splits/*.txt (W2-04)")
    ap.add_argument("--proc-dir", default=r"D:\datasets\data_proc")
    ap.add_argument("--out-dir", default=r"data\splits")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-val-tune-ratio", type=float, default=0.09)
    ap.add_argument("--bdd-val-tune", type=int, default=500)
    ap.add_argument("--summary-out", default=r"results\eda\splits_summary.json")
    args = ap.parse_args()

    proc_dir = Path(args.proc_dir)
    cs_train = _list_stems(proc_dir / "cityscapes_1024x512" / "train" / "img")
    cs_val = _list_stems(proc_dir / "cityscapes_1024x512" / "val" / "img")
    bdd_train = _list_stems(proc_dir / "bdd100k_1024x576" / "train" / "img")
    bdd_val = _list_stems(proc_dir / "bdd100k_1024x576" / "val" / "img")

    cs_splits = split_cityscapes(cs_train, cs_val, min_val_tune_ratio=args.min_val_tune_ratio, seed=args.seed)
    bdd_splits = split_bdd100k(bdd_train, bdd_val, n_val_tune=args.bdd_val_tune, seed=args.seed)

    all_splits = {**cs_splits, **bdd_splits}
    verify_splits(
        all_splits,
        expected_cs_train=len(cs_train),
        expected_cs_val=len(cs_val),
        expected_bdd_train=len(bdd_train),
        expected_bdd_val=len(bdd_val),
        min_val_tune_ratio=args.min_val_tune_ratio,
        expected_bdd_val_tune=args.bdd_val_tune,
    )

    mirror_dir = proc_dir / "splits"
    written = write_splits(all_splits, Path(args.out_dir), mirror_dir=mirror_dir)

    ratio_pct = 100.0 * len(all_splits["cs_val_tune"]) / len(cs_train)
    print(f"== Chia tập hoàn tất (seed={args.seed}) ==")
    print(f"  cs_train_core   : {len(all_splits['cs_train_core'])} ảnh ({len(all_splits['_core_cities'])} thành phố)")
    print(
        f"  cs_val_tune     : {len(all_splits['cs_val_tune'])} ảnh ({ratio_pct:.2f}% của {len(cs_train)}) | "
        f"thành phố: {all_splits['_tune_cities']}"
    )
    print(f"  cs_val          : {len(all_splits['cs_val'])} ảnh")
    print(f"  bdd_train_core  : {len(all_splits['bdd_train_core'])} ảnh")
    print(f"  bdd_val_tune    : {len(all_splits['bdd_val_tune'])} ảnh")
    print(f"  bdd_train_unlab : {len(all_splits['bdd_train_unlab'])} ảnh")
    print(f"  bdd_val         : {len(all_splits['bdd_val'])} ảnh")
    print(f"  Đã ghi {len(written)} file vào {args.out_dir} và đồng bộ sang {mirror_dir}")

    if args.summary_out:
        sp = Path(args.summary_out)
        sp.parent.mkdir(parents=True, exist_ok=True)
        summary = {
            "seed": args.seed,
            "counts": {
                k: len(all_splits[k])
                for k in (
                    "cs_train_core",
                    "cs_val_tune",
                    "cs_val",
                    "bdd_train_core",
                    "bdd_val_tune",
                    "bdd_train_unlab",
                    "bdd_val",
                )
            },
            "cs_val_tune_ratio_pct": round(ratio_pct, 2),
            "cs_val_tune_cities": all_splits["_tune_cities"],
            "cs_train_core_cities": all_splits["_core_cities"],
        }
        sp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  Đã lưu tóm tắt: {sp}")

    print("\nKẾT LUẬN W2-04: ĐẠT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
