"""OpenCLIP ViT-B-32-quickgelu 비전 인코더와 V3.1 3단계(전역 + 국소 손상 패치) 프롬프트 임베딩 추출기.

추출 결과:
  v3/models/clip_vit_b32_condition.pt (~167.6MB, fp16 저장)
특징:
  - Stage 2 전역 5클래스(bag_normal, bag_tear, box_normal, box_dent, box_tear) 및 배경 유무 임베딩 포함
  - Stage 3 국소 패치(모서리 눌림, 표면 찌그러짐, 접합부 벌어짐, 찢어짐/구멍 vs 정상 평면/정상 테이프·접힘선/정상 인쇄·라벨) 임베딩 포함
  - 외부 open-clip-torch / huggingface_hub 없이 순수 PyTorch 만으로 Windows/Mac 완전 오프라인 동작
"""
from __future__ import annotations

from pathlib import Path
import torch
import open_clip

V3_DIR = Path(__file__).resolve().parents[1]
ROOT = V3_DIR.parent
OUT_PT = V3_DIR / "models" / "clip_vit_b32_condition.pt"

# Stage 2: 전체 외관 5클래스 프롬프트
CLASS_PROMPTS = {
    "bag_normal": [
        "a photo of an intact sealed gray or white plastic shipping mailer bag in good condition",
        "an undamaged closed plastic courier pouch with normal light wrinkles",
    ],
    "bag_tear": [
        "a photo of a torn ripped open plastic shipping bag with a hole or tear",
        "a damaged punctured courier plastic pouch with ripped packaging and exposed contents",
    ],
    "box_normal": [
        "a photo of a clean intact undamaged rectangular brown cardboard shipping box",
        "a normal closed corrugated cardboard box with straight sharp corners and flat sides",
    ],
    "box_dent": [
        "a photo of a crushed dented caved-in deformed cardboard shipping box",
        "a damaged cardboard box with crushed corners, buckled edges, or collapsed dented side",
    ],
    "box_tear": [
        "a photo of a torn ripped punctured broken open cardboard shipping box with a hole",
        "a severely ripped shredded cardboard box with torn jagged cardboard flaps and dark hole",
    ],
}

# 택배 유무(빈 배경 게이트) 프롬프트
PRESENCE_PROMPTS = {
    "parcel_present": [
        "a photo of a cardboard shipping box or plastic courier delivery parcel package",
        "a close-up of a delivery box or mail pouch package",
    ],
    "empty_background": [
        "an empty wooden desk, table surface, floor, wall, or room background with no box and no parcel",
        "a person, hand, laptop, monitor, or indoor room without any shipping package",
        "a blank plain wooden surface or empty background with nothing on it",
    ],
}

# Stage 3 (Box): 국소 영역 패치 프롬프트 — 정상 요소(평면/테이프/인쇄) vs 손상 요소(모서리눌림/함몰/접합부벌어짐/찢어짐)
LOCAL_BOX_PROMPTS = {
    "normal_clean_cardboard": [
        "a close-up of clean flat undamaged brown cardboard surface with straight crisp edge",
        "an intact sharp straight 90-degree cardboard box corner in good condition",
    ],
    "normal_tape_or_fold": [
        "a close-up of smooth intact clear or tan packing tape neatly sealing a straight cardboard box seam",
        "a normal straight factory score fold line on clean undamaged corrugated cardboard",
    ],
    "normal_print_or_label": [
        "a close-up of clean printed black brand logo text or flat shipping sticker on smooth undamaged cardboard",
        "neat typography printed on a flat intact brown cardboard box face",
    ],
    "corner_damage": [
        "a close-up of a crushed blunted crumpled compressed bent cardboard box corner impact damage",
        "a smashed dented deformed corner edge of a corrugated cardboard shipping box",
    ],
    "dent_damage": [
        "a close-up of a caved-in dented sunken creased buckled cardboard box surface depression",
        "deeply wrinkled crushed indented corrugated cardboard wall with structural deformation",
    ],
    "seam_damage": [
        "a close-up of a gaping open separated split cardboard box flap seam with a dark gap",
        "a deformed buckled unsealed peeling cardboard edge seam opening apart",
    ],
    "tear_damage": [
        "a close-up of a torn ripped punctured hole or gouge in brown corrugated cardboard",
        "jagged ripped frayed torn cardboard fibers and dark puncture opening on a box",
    ],
}

# Stage 3 (Bag): 비닐 소포 국소 패치 프롬프트 — 자연 주름 정상 허용 vs 실제 찢어짐/구멍 탐지
LOCAL_BAG_PROMPTS = {
    "bag_normal_surface": [
        "a close-up of intact smooth or naturally wrinkled gray or white plastic courier mailer film",
        "normal soft folds, light glare, and sealed seam on an undamaged plastic shipping pouch",
    ],
    "bag_normal_label_tape": [
        "a close-up of intact tape or flat label on an undamaged plastic shipping mailer bag",
    ],
    "bag_tear_damage": [
        "a close-up of a torn ripped punctured open hole in a plastic shipping bag",
        "jagged ripped plastic film tear exposing dark interior or inner contents",
    ],
}

# V4 Box 4-Class Experimental Fallback Prompts (box_normal, box_dent, box_tear, box_wet)
V4_BOX_PROMPTS = {
    "box_normal": [
        "a photo of a clean dry intact undamaged rectangular brown cardboard shipping box",
        "a normal dry closed corrugated cardboard box with straight edges and flat clean sides",
    ],
    "box_dent": [
        "a photo of a crushed dented caved-in deformed cardboard shipping box",
        "a damaged cardboard box with crushed corners or collapsed buckled dented side",
    ],
    "box_tear": [
        "a photo of a torn ripped punctured broken open cardboard shipping box with a hole",
        "a severely ripped shredded cardboard box with torn jagged cardboard flaps and dark hole",
    ],
    "box_wet": [
        "a photo of a wet water-soaked stained soggy damp dark-spotted cardboard shipping box",
        "a water-damaged brown cardboard box with dark wet moisture stains and soaked walls",
    ],
}


def encode_group(model, tokenizer, group: dict[str, list[str]]) -> tuple[list[str], torch.Tensor]:
    keys = list(group.keys())
    vecs = []
    with torch.no_grad():
        for k in keys:
            toks = tokenizer(group[k])
            emb = model.encode_text(toks)
            emb = emb / emb.norm(dim=-1, keepdim=True)
            m = emb.mean(dim=0)
            m = m / m.norm()
            vecs.append(m.cpu().float())
    return keys, torch.stack(vecs, dim=0)


def main():
    OUT_PT.parent.mkdir(parents=True, exist_ok=True)
    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-32-quickgelu", pretrained="openai", cache_dir=str(ROOT / "models" / "open_clip_cache")
    )
    model = model.cpu().eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32-quickgelu")

    cls_keys, cls_emb = encode_group(model, tokenizer, CLASS_PROMPTS)
    pres_keys, pres_emb = encode_group(model, tokenizer, PRESENCE_PROMPTS)
    lbox_keys, lbox_emb = encode_group(model, tokenizer, LOCAL_BOX_PROMPTS)
    lbag_keys, lbag_emb = encode_group(model, tokenizer, LOCAL_BAG_PROMPTS)
    v4box_keys, v4box_emb = encode_group(model, tokenizer, V4_BOX_PROMPTS)

    visual_fp16 = {k: v.detach().cpu().half() for k, v in model.visual.state_dict().items()}
    payload = {
        "arch": "ViT-B-32-quickgelu-visual",
        "schema_version": "v4.0-global-local-wet",
        "image_size": 224,
        "mean": [0.48145466, 0.4578275, 0.40821073],
        "std": [0.26862954, 0.26130258, 0.27577711],
        "class_keys": cls_keys,
        "class_text_emb": cls_emb,
        "presence_keys": pres_keys,
        "presence_text_emb": pres_emb,
        "local_box_keys": lbox_keys,
        "local_box_text_emb": lbox_emb,
        "local_bag_keys": lbag_keys,
        "local_bag_text_emb": lbag_emb,
        "v4_box_keys": v4box_keys,
        "v4_box_text_emb": v4box_emb,
        "visual_state_dict_fp16": visual_fp16,
    }
    torch.save(payload, OUT_PT)
    mb = OUT_PT.stat().st_size / (1024 * 1024)
    print(f"Saved offline V3.1 Stage-2/3 model: {OUT_PT} ({mb:.2f} MB)")


if __name__ == "__main__":
    main()
