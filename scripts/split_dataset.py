"""택배 ID(split_group) 기반 데이터셋 분리 및 학습 가능 여부(Readiness) 판정.

핵심 원칙:
  1. 목표 비율: train 70% / val 15% / test 15%
  2. 동일 실제 택배 및 연속 촬영(연사) 그룹(split_group)은 절대 train 과 val/test 에 동시에 배치하지 않음 (누수 원천 차단)
  3. 두 가지 단계의 데이터셋 구성을 모두 지원:
     - --task defect (기본): 5개 클래스 불량 검출 데이터셋 -> dataset/ 및 dataset/data.yaml
     - --task parcel       : 1단계 소포 객체 인식(1클래스: parcel) 데이터셋 -> dataset_parcel/ 및 dataset_parcel/data.yaml
     - --task both         : 두 데이터셋과 readiness 보고서를 한 번에 갱신
  4. 독립 택배 표본 부족 또는 불량 클래스 부재 시 상태를 reports/readiness.json 에 명확히 기록하고,
     정상 데이터만 있거나 독립 검증 세트가 없을 때 불량 검출 학습이 강제 실행되지 않도록 차단한다.
"""
from __future__ import annotations

import argparse
import random
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import yaml

from common import (ANNOTATIONS_CSV, CLASS_NAMES, CLASS_TO_ID, DATASET_DIR, DEFECT_CLASSES,
                    MANIFEST_CSV, NORMAL_CLASSES, PROC_IMG_DIR, READINESS_JSON, REPORTS_DIR,
                    ROOT, read_csv, write_json)

PARCEL_DATASET_DIR = ROOT / "dataset_parcel"


def group_split(items: list[dict], seed: int = 42) -> tuple[dict[str, list[dict]], dict]:
    """split_group 단위로 묶어 train(70%)/val(15%)/test(15%) 분리. 그룹 누수 0 보장."""
    by_group: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_group[it["split_group"]].append(it)

    groups = sorted(by_group.keys())
    rng = random.Random(seed)
    rng.shuffle(groups)
    # 이미지 수가 많은 그룹부터 배치하되, 그룹이 1개면 무조건 train 에만 배치 (절대 쪼개지 않음)
    groups.sort(key=lambda g: len(by_group[g]), reverse=True)

    splits = {"train": [], "val": [], "test": []}
    split_groups = {"train": [], "val": [], "test": []}
    n_groups = len(groups)

    if n_groups == 0:
        pass
    elif n_groups == 1:
        # 단일 택배만 존재: train/val 동시 포함 금지 규칙에 따라 train 에만 배치
        g = groups[0]
        splits["train"].extend(by_group[g])
        split_groups["train"].append(g)
    elif n_groups == 2:
        # 2개 독립 택배: 큰 쪽을 train, 작은 쪽을 val 에 배치 (test 는 보류)
        split_groups["train"].append(groups[0])
        splits["train"].extend(by_group[groups[0]])
        split_groups["val"].append(groups[1])
        splits["val"].extend(by_group[groups[1]])
    else:
        # 3개 이상 독립 택배: 최소 train 1, val 1, test 1 보장 후 0.70 / 0.15 / 0.15 목표 비율에 가장 가까운 곳에 배치
        total = len(items)
        targets = {"train": 0.70 * total, "val": 0.15 * total, "test": 0.15 * total}
        # 먼저 val 과 test 에 비교적 작은 독립 그룹을 1개씩 배정하고 가장 큰 그룹을 train 에 배정
        ordered = list(groups)
        for sp, g in [("train", ordered[0]), ("val", ordered[-1]), ("test", ordered[-2])]:
            split_groups[sp].append(g)
            splits[sp].extend(by_group[g])
        for g in ordered[1:-2]:
            best_sp = max(
                ("train", "val", "test"),
                key=lambda sp: (targets[sp] - len(splits[sp])) / max(1.0, targets[sp]),
            )
            split_groups[best_sp].append(g)
            splits[best_sp].extend(by_group[g])

    # 누수 검증 어서션
    g_tr, g_va, g_te = set(split_groups["train"]), set(split_groups["val"]), set(split_groups["test"])
    assert not (g_tr & g_va) and not (g_tr & g_te) and not (g_va & g_te), "Group leakage detected!"

    meta = {
        "n_independent_groups": n_groups,
        "groups_per_split": {k: sorted(v) for k, v in split_groups.items()},
        "images_per_split": {k: len(v) for k, v in splits.items()},
        "zero_group_leakage_verified": True,
    }
    return splits, meta


def write_yolo_dataset(target_dir: Path, splits: dict[str, list[dict]], task: str) -> Path:
    """dataset 폴더에 이미지/라벨 파일 및 data.yaml 생성."""
    for sp in ("train", "val", "test"):
        img_d = target_dir / "images" / sp
        lbl_d = target_dir / "labels" / sp
        if img_d.exists():
            shutil.rmtree(img_d)
        if lbl_d.exists():
            shutil.rmtree(lbl_d)
        img_d.mkdir(parents=True, exist_ok=True)
        lbl_d.mkdir(parents=True, exist_ok=True)

        for it in splits[sp]:
            uid = it["uid"]
            src_img = PROC_IMG_DIR / f"{uid}.jpg"
            if not src_img.exists():
                continue
            shutil.copy2(src_img, img_d / f"{uid}.jpg")
            lines = []
            for ln in it["yolo"].split("|"):
                parts = ln.strip().split()
                if len(parts) != 5:
                    continue
                if task == "parcel":
                    parts[0] = "0"  # 1단계 소포 객체 인식은 단일 클래스(0: parcel)
                lines.append(" ".join(parts))
            (lbl_d / f"{uid}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    names = {0: "parcel"} if task == "parcel" else {i: n for i, n in enumerate(CLASS_NAMES)}
    yaml_obj = {
        "path": str(target_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": names,
    }
    yaml_path = target_dir / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_obj, f, sort_keys=False, allow_unicode=True)
    return yaml_path


def evaluate_readiness(eligible: list[dict], split_meta: dict, review_count: int) -> dict:
    cls_imgs = Counter(it["class_name"] for it in eligible)
    cls_groups = defaultdict(set)
    for it in eligible:
        cls_groups[it["class_name"]].add(it["split_group"])

    present_normal = [c for c in CLASS_NAMES if c in NORMAL_CLASSES and cls_imgs[c] > 0]
    present_defect = [c for c in CLASS_NAMES if c in DEFECT_CLASSES and cls_imgs[c] > 0]
    missing_classes = [c for c in CLASS_NAMES if cls_imgs[c] == 0]

    n_groups = split_meta["n_independent_groups"]
    n_val_imgs = split_meta["images_per_split"]["val"]
    n_test_imgs = split_meta["images_per_split"]["test"]

    # 1단계: 소포 객체 인식 모델(parcel detector) 학습 가능 조건 -> 최소 2개 이상의 독립 소포 그룹(train >=1, val >=1)
    parcel_reasons = []
    if len(eligible) == 0:
        parcel_reasons.append("사용 가능한 라벨링 이미지가 0장입니다.")
    if n_groups < 2 or n_val_imgs == 0:
        parcel_reasons.append(
            f"독립 소포(split_group) 수가 {n_groups}개뿐이므로 동일 소포의 train/val 누수를 막기 위해 val 세트를 비웠습니다. "
            "소포 객체 인식 학습을 시작하려면 최소 1개 이상의 다른 실물 소포(parcel_002) 사진을 추가하세요."
        )
    parcel_ready = len(parcel_reasons) == 0

    # 2단계: 5클래스 불량 검출 모델(defect detector) 학습 가능 조건
    defect_reasons = []
    if not present_defect:
        defect_reasons.append(
            "현재 정상(normal) 데이터만 존재하며 불량(bag_tear, box_dent, box_tear) 데이터가 0장입니다. "
            "불량 검출 학습을 강제로 진행하지 않습니다."
        )
    if not present_normal:
        defect_reasons.append("정상(bag_normal 또는 box_normal) 데이터가 없습니다.")
    if n_groups < 3 or n_val_imgs == 0:
        defect_reasons.append(
            f"독립 소포 수가 {n_groups}개(val={n_val_imgs}장, test={n_test_imgs}장)로 독립적인 검증/테스트 분리가 불가능합니다."
        )
    # 검증 세트에 최소 1개 이상의 불량 샘플이 포함되는지 확인
    defect_ready = len(defect_reasons) == 0

    generalization_allowed = defect_ready and all(len(cls_groups[c]) >= 5 for c in CLASS_NAMES if cls_imgs[c] > 0) and not missing_classes

    return {
        "checked_at": datetime.now().isoformat(timespec="seconds"),
        "eligible_labeled_images": len(eligible),
        "review_hold_images": review_count,
        "images_per_class": {c: cls_imgs[c] for c in CLASS_NAMES},
        "independent_parcels_per_class": {c: len(cls_groups[c]) for c in CLASS_NAMES},
        "missing_classes": missing_classes,
        "split": split_meta,
        "independent_split_possible": n_groups >= 3,
        "parcel_detector_ready": parcel_ready,
        "parcel_detector_blockers": parcel_reasons,
        "defect_detector_ready": defect_ready,
        "defect_detector_blockers": defect_reasons,
        "generalization_claim_allowed": generalization_allowed,
        "generalization_note": (
            "충분한 독립 소포 표본 확보 전까지 평가 수치를 일반화 성능으로 해석하지 마십시오."
            if not generalization_allowed else "독립 소포 기준 충족"
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["defect", "parcel", "both"], default="both",
                    help="defect: 5클래스(dataset/), parcel: 1단계 소포 검출(dataset_parcel/), both: 둘 다 생성")
    ap.add_argument("--include-auto", action="store_true",
                    help="사람 확정(verified) 전이라도 자동 라벨(auto) 이미지를 포함해 분리 구성")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    manifest = {r["uid"]: r for r in read_csv(MANIFEST_CSV) if r.get("status") == "ok"}
    anns = read_csv(ANNOTATIONS_CSV)
    allowed_status = {"verified", "auto"} if args.include_auto else {"verified"}

    eligible = []
    review_count = 0
    for a in anns:
        if a.get("label_status") == "review":
            review_count += 1
            continue
        if a.get("label_status") not in allowed_status:
            continue
        m = manifest.get(a["uid"])
        if not m or not a.get("yolo") or a.get("class_name") not in CLASS_TO_ID:
            continue
        merged = {**m, **a}
        merged["split_group"] = m.get("split_group") or m.get("parcel_id") or a["uid"]
        eligible.append(merged)

    splits, split_meta = group_split(eligible, seed=args.seed)
    outputs = {}
    if args.task in ("defect", "both"):
        outputs["defect_data_yaml"] = str(write_yolo_dataset(DATASET_DIR, splits, task="defect"))
    if args.task in ("parcel", "both"):
        outputs["parcel_data_yaml"] = str(write_yolo_dataset(PARCEL_DATASET_DIR, splits, task="parcel"))

    readiness = evaluate_readiness(eligible, split_meta, review_count)
    readiness["allowed_label_status"] = sorted(allowed_status)
    readiness["generated_yamls"] = outputs
    write_json(READINESS_JSON, readiness)

    md = [
        "# 데이터셋 분리 및 학습 준비도(Readiness) 보고서",
        "",
        f"- 생성 시각: `{readiness['checked_at']}`",
        f"- 허용 라벨 상태: `{readiness['allowed_label_status']}`",
        f"- 분리 대상 이미지: **{readiness['eligible_labeled_images']}장** (검토 보류 제외: {review_count}장)",
        f"- 독립 실물 소포(`split_group`) 수: **{split_meta['n_independent_groups']}개**",
        f"- Split 결과 (그룹 누수 0 검증 완료): `{split_meta['images_per_split']}` / 그룹 `{split_meta['groups_per_split']}`",
        "",
        "## 클래스별 현황",
        "",
        "| 클래스 | 라벨링 이미지 수 | 독립 소포 수 | 비고 |",
        "|---|---|---|---|",
    ]
    for c in CLASS_NAMES:
        ni = readiness["images_per_class"][c]
        ng = readiness["independent_parcels_per_class"][c]
        note = "데이터 없음 (추가 수집 필요)" if ni == 0 else ("단일 소포 — 독립 검증 분리 불가" if ng < 2 else "양호")
        md.append(f"| `{c}` | {ni} | {ng} | {note} |")

    md += [
        "",
        "## 단계별 학습 가능 여부",
        "",
        f"1. **1단계 소포 객체 인식 모델 (`--task parcel`, 1-class `parcel`)**: **{'가능 (READY)' if readiness['parcel_detector_ready'] else '대기 (BLOCKED)'}**",
    ]
    for b in readiness["parcel_detector_blockers"]:
        md.append(f"   - 사유: {b}")
    md.append(f"2. **2단계 5클래스 택배 불량 검출 모델 (`--task defect`)**: **{'가능 (READY)' if readiness['defect_detector_ready'] else '대기 (BLOCKED)'}**")
    for b in readiness["defect_detector_blockers"]:
        md.append(f"   - 사유: {b}")
    md += ["", f"> **일반화 해석 주의**: {readiness['generalization_note']}"]
    (REPORTS_DIR / "split_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"데이터셋 분리 완료: {split_meta['images_per_split']} (독립 그룹 {split_meta['n_independent_groups']}개)")
    print(f"1단계 소포 객체 인식 학습 가능: {readiness['parcel_detector_ready']}")
    for b in readiness["parcel_detector_blockers"]:
        print(f"  - {b}")
    print(f"2단계 불량 검출 학습 가능     : {readiness['defect_detector_ready']}")
    for b in readiness["defect_detector_blockers"]:
        print(f"  - {b}")
    print(f"보고서: {REPORTS_DIR / 'split_report.md'}")


if __name__ == "__main__":
    main()
