# -*- coding: utf-8 -*-
"""
setup_offline_model.py — 최초 1회 실행용 오프라인 비전 AI 설치 스크립트

    python setup_offline_model.py            # 인터넷이 되는 곳에서 딱 한 번
    python setup_offline_model.py --int8-only  # FP32 가중치를 지워 용량을 최소화

하는 일
  1) HuggingFace에서 오픈소스 비전-언어 모델 CLIP(openai/clip-vit-base-patch32)을 내려받는다.
  2) 종(種)별 영어 설명 문장(프롬프트)의 텍스트 임베딩을 미리 계산해 저장한다.
     → 앱 실행 때는 텍스트 모델이 필요 없고, 사진 쪽(비전 인코더)만 돌리면 된다. (제로샷: 추가 학습 0회)
  3) 비전 인코더만 ./offline_models/clip_vision_fp32/ 에 저장한다.
  4) 비전 인코더의 Linear 층을 동적 INT8 양자화(Dynamic Quantization)해 clip_vision_int8.pt 로 저장한다.
     가중치를 32비트 실수 → 8비트 정수로 바꿔 용량과 CPU 추론 시간을 줄이는 모델 압축 기술이다.
  5) FP32 ↔ INT8 결과 일치도(코사인 유사도)와 추론 시간을 재고 manifest.json 에 기록한다.
  6) 비행기 모드 자가 테스트: HF_HUB_OFFLINE=1 + local_files_only=True 로 네트워크 없이 다시 불러와 검증한다.

이후 app.py는 인터넷 연결을 전혀 시도하지 않고 ./offline_models/ 의 파일만 읽는다.
Teachable Machine 등에서 만든 .tflite 모델은 ./offline_models/tflite/model.tflite (+ labels.txt)에 넣으면 앱이 인식한다.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*torch.ao.quantization is deprecated.*")

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "offline_models"
DEFAULT_MODEL = "openai/clip-vit-base-patch32"
PROMPT_VERSION = "2026-12-v2"

# 종별 영어 프롬프트 (CLIP은 영어 문장으로 학습됨) — 여러 문장의 임베딩을 평균내는 '프롬프트 앙상블'
# 키는 app.py의 종 키와 같아야 한다. 'other'는 '해당 없음/무해' 클래스.
# 안전을 위해 '무독성 뱀' 클래스는 일부러 넣지 않았다. (뱀 사진은 항상 독사 후보로 남도록)
PROMPTS = {
    "organism": {
        "salmosa": ["a photo of a short-tailed pit viper snake with brown round blotches",
                    "a photo of a Gloydius brevicaudus mamushi viper",
                    "a brown venomous viper snake with a triangular head"],
        "kkachi": ["a photo of a rock mamushi pit viper with dark and light bands",
                   "a photo of a Gloydius saxatilis snake on rocks",
                   "a thick black and grey banded venomous snake"],
        "yuhyeol": ["a photo of a tiger keelback snake, green with a red neck",
                    "a photo of a Rhabdophis tigrinus snake",
                    "a green snake with orange and red patches near its neck"],
        "hornet": ["a photo of a giant hornet", "a photo of an Asian giant hornet with an orange head",
                   "a large yellow and black striped wasp"],
        "tick": ["a photo of a tick", "a photo of a hard tick attached to human skin",
                 "a small brown blood-sucking tick arachnid"],
        "paederus": ["a photo of a rove beetle", "a photo of a Paederus beetle with an orange and black body",
                     "a small orange and black ant-like beetle with blue wing covers"],
        "nomura": ["a photo of a giant jellyfish", "a photo of a Nomura's jellyfish in the sea",
                   "a large brownish white jellyfish with tentacles"],
        "bluering": ["a photo of a blue-ringed octopus", "a small yellow octopus with bright blue rings"],
        # '목록에 없는 생물' 클래스: 문장마다 따로 임베딩해 개방형(open-set) 판별에 사용
        "other": ["a photo of a harmless insect", "a photo of a mosquito", "a photo of a butterfly",
                  "a photo of an ant", "a photo of a dog or a cat", "a photo of a person",
                  "a photo of a centipede", "a photo of a spider", "a photo of a hairy caterpillar",
                  "a photo of a moth", "a photo of a honey bee", "a photo of a lizard", "a photo of a frog",
                  "a photo of a bird", "a photo of a fish", "a photo of a crab", "a photo of a starfish",
                  "a photo of a sea urchin", "a photo of a beetle", "a photo of a fly", "a photo of a rat or mouse",
                  "a photo of an earthworm", "a photo of a landscape", "a photo of an everyday object"],
    },
    "plant": {
        "ot": ["a photo of a lacquer tree with pinnate compound leaves", "a photo of Toxicodendron vernicifluum leaves",
               "a photo of poison sumac with red autumn leaves"],
        "hwansam": ["a photo of a Japanese hop vine with palmate leaves", "a photo of common ragweed plant",
                    "a weedy vine with hooked prickles and hand-shaped leaves"],
        "cheonnam": ["a photo of a jack-in-the-pulpit Arisaema plant", "a photo of an Arisaema plant with a striped spathe",
                     "a cluster of bright red Arisaema berries"],
        "tugu": ["a photo of monkshood flowers", "a photo of Aconitum with purple helmet-shaped flowers",
                 "a photo of a wolfsbane plant"],
        "other": ["a photo of grass", "a photo of a harmless garden plant", "a photo of tree leaves",
                  "a photo of a flower bed", "a photo of a dandelion", "a photo of clover", "a photo of a rose",
                  "a photo of a pine tree", "a photo of a mushroom", "a photo of moss", "a photo of a fern",
                  "a photo of a cactus", "a photo of vegetables", "a photo of rice plants", "a photo of a maple leaf",
                  "a photo of nettle", "a photo of a landscape", "a photo of an everyday object"],
    },
    "skin": {
        "salmosa": ["a photo of a snake bite with two puncture wounds and swelling",
                    "a photo of a swollen bruised limb after a viper bite"],
        "kkachi": ["a photo of a venomous snake bite with fang marks and purple swelling"],
        "yuhyeol": ["a photo of a small snake bite wound with tiny tooth marks"],
        "hornet": ["a photo of a hornet sting with a red swollen bump", "a photo of a bee sting on skin"],
        "tick": ["a photo of a tick embedded in skin", "a photo of a tick bite with a red ring"],
        "paederus": ["a photo of a linear blistering rash on skin", "a photo of a red burn-like streak on skin"],
        "ot": ["a photo of a poison ivy rash with blisters", "a photo of an itchy rash with lines of small blisters"],
        "hwansam": ["a photo of scratches and hives on skin", "a photo of red welts from plant scratches"],
        "nomura": ["a photo of a jellyfish sting with red whip-like lines", "a photo of jellyfish tentacle marks on a leg"],
        "bluering": ["a photo of a tiny bite mark on a finger"],
        "other": ["a photo of a mosquito bite", "a photo of normal healthy skin", "a photo of a small scratch on skin"],
    },
}

CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


def log(msg: str):
    print(f"[setup] {msg}", flush=True)


def size_mb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / 1e6
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e6


def as_tensor(out, *names):
    """transformers 버전에 따라 텐서 또는 ModelOutput이 나오므로 둘 다 처리."""
    import torch
    if isinstance(out, torch.Tensor):
        return out
    for n in names:
        v = getattr(out, n, None)
        if v is not None:
            return v
    return out[0]


def pick_quant_engine(torch):
    eng = torch.backends.quantized.supported_engines
    machine = platform.machine().lower()
    for cand in (("qnnpack",) if ("arm" in machine or "aarch64" in machine) else ("fbgemm", "x86", "qnnpack")):
        if cand in eng:
            torch.backends.quantized.engine = cand
            return cand
    return torch.backends.quantized.engine


def quantize_dynamic_fn(torch):
    try:
        from torch.ao.quantization import quantize_dynamic
    except Exception:
        from torch.quantization import quantize_dynamic
    return quantize_dynamic


def preprocess(rgb: np.ndarray, size: int = 224, mean=CLIP_MEAN, std=CLIP_STD) -> np.ndarray:
    """CLIP 전처리: 짧은 변 size로 리사이즈 → 중앙 size×size 크롭 → [0,1] → 정규화 → NCHW."""
    from PIL import Image
    img = Image.fromarray(rgb)
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    x = np.asarray(img.crop((left, top, left + size, top + size)), dtype=np.float32) / 255.0
    x = (x - np.array(mean, np.float32)) / np.array(std, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def test_image(size=224, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.stack([(xx * 255 / size), (yy * 255 / size), np.full_like(xx, 128)], -1).astype(np.float32)
    img += rng.normal(0, 12, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def compute_text_bank(model, tokenizer, torch) -> dict:
    bank = {}
    for modality, classes in PROMPTS.items():
        keys, embs = [], []
        for key, prompts in classes.items():
            tok = tokenizer(prompts, padding=True, truncation=True, return_tensors="pt")
            with torch.inference_mode():
                t = as_tensor(model.get_text_features(**tok), "text_embeds", "pooler_output")
            t = t / t.norm(dim=-1, keepdim=True)
            if key == "other":
                # 서로 전혀 다른 '목록 밖' 대상들은 평균내지 않고 문장마다 따로 저장 → 확률은 앱에서 합산
                for row in t:
                    keys.append(key)
                    embs.append(row.cpu().numpy().astype(np.float32))
            else:
                c = t.mean(0)          # 같은 종을 설명하는 여러 문장은 평균 (프롬프트 앙상블)
                c = c / c.norm()
                keys.append(key)
                embs.append(c.cpu().numpy().astype(np.float32))
        bank[modality] = (keys, np.stack(embs))
        log(f"  텍스트 임베딩 · {modality}: {len(set(keys))}개 클래스({len(keys)}개 벡터) × {embs[0].shape[0]}차원")
    return bank


def vision_embed(model, x, torch) -> np.ndarray:
    with torch.inference_mode():
        e = as_tensor(model(pixel_values=torch.from_numpy(x)), "image_embeds")
    e = e[0].cpu().numpy()
    return e / np.linalg.norm(e)


def bench(model, x, torch, n=5) -> float:
    vision_embed(model, x, torch)
    t0 = time.perf_counter()
    for _ in range(n):
        vision_embed(model, x, torch)
    return (time.perf_counter() - t0) / n * 1000


def main():
    ap = argparse.ArgumentParser(description="오프라인 비전 AI(CLIP) 1회 설치 · INT8 양자화")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="HuggingFace 모델 ID 또는 로컬 폴더")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="저장 폴더 (기본 ./offline_models)")
    ap.add_argument("--no-quantize", action="store_true", help="INT8 양자화를 건너뜀")
    ap.add_argument("--int8-only", action="store_true", help="INT8 저장 후 FP32 가중치 파일을 지워 용량 최소화")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    fp32_dir = out / "clip_vision_fp32"
    int8_path = out / "clip_vision_int8.pt"
    text_path = out / "clip_text_embeds.npz"
    tflite_dir = out / "tflite"
    out.mkdir(parents=True, exist_ok=True)
    tflite_dir.mkdir(exist_ok=True)

    try:
        import torch
        from transformers import CLIPModel, CLIPTokenizer, CLIPVisionModelWithProjection
    except ImportError as e:
        log(f"필요한 패키지가 없습니다: {e}")
        log("먼저 실행하세요:  pip install -r requirements-ai.txt")
        sys.exit(1)
    import transformers
    log(f"Python {platform.python_version()} · torch {torch.__version__} · transformers {transformers.__version__}")

    # 1) 다운로드 (인터넷 필요 — 이 단계만)
    log(f"1/6 모델 내려받는 중: {args.model}  (약 600MB, 처음 한 번만)")
    t0 = time.time()
    try:
        clip = CLIPModel.from_pretrained(args.model).eval()
        tokenizer = CLIPTokenizer.from_pretrained(args.model)
    except Exception as e:
        log(f"다운로드 실패: {e}")
        log("인터넷 연결을 확인한 뒤 다시 실행해 주세요. (회사·학교 망은 huggingface.co 접속이 막혀 있을 수 있어요)")
        sys.exit(1)
    log(f"  완료 ({time.time() - t0:.1f}초)")

    # 2) 텍스트 임베딩 사전 계산
    log("2/6 종별 프롬프트 텍스트 임베딩 계산 (제로샷 분류용)")
    bank = compute_text_bank(clip, tokenizer, torch)
    logit_scale = float(clip.logit_scale.exp().item())
    payload = {"logit_scale": np.array(logit_scale, np.float32), "prompt_version": np.array(PROMPT_VERSION),
               "prompts_json": np.array(json.dumps(PROMPTS, ensure_ascii=False))}
    for m, (keys, emb) in bank.items():
        payload[f"{m}_keys"] = np.array(keys)
        payload[f"{m}_emb"] = emb
    np.savez(text_path, **payload)
    log(f"  저장: {text_path.name} ({size_mb(text_path):.2f}MB) · logit_scale {logit_scale:.1f}")

    # 3) 비전 인코더 FP32 저장 (텍스트 인코더는 앱 실행 때 필요 없음)
    log("3/6 비전 인코더(FP32) 저장")
    if fp32_dir.exists():
        shutil.rmtree(fp32_dir)
    # 이미 받은 CLIP에서 비전 인코더 + 투영층 가중치만 복사 (재다운로드 없음)
    vcfg = clip.config.vision_config
    vcfg.projection_dim = clip.config.projection_dim
    vision = CLIPVisionModelWithProjection(vcfg).eval()
    vision.vision_model.load_state_dict(clip.vision_model.state_dict())
    vision.visual_projection.load_state_dict(clip.visual_projection.state_dict())
    vision.save_pretrained(fp32_dir)
    prep = {"image_mean": CLIP_MEAN, "image_std": CLIP_STD,
            "crop_size": int(getattr(vcfg, "image_size", 224)), "resample": "bicubic"}
    (fp32_dir / "preprocess.json").write_text(json.dumps(prep, indent=2), encoding="utf-8")
    log(f"  저장: {fp32_dir.name}/ ({size_mb(fp32_dir):.1f}MB)")

    x = preprocess(test_image(prep["crop_size"]), prep["crop_size"])
    e32 = vision_embed(vision, x, torch)
    with torch.inference_mode():
        ref = as_tensor(clip.get_image_features(pixel_values=torch.from_numpy(x)), "image_embeds", "pooler_output")[0].numpy()
    log(f"  비전 인코더 분리 검증: 원본 CLIP과 코사인 {float(np.dot(e32, ref / np.linalg.norm(ref))):.5f}")
    del clip
    ms32 = bench(vision, x, torch)

    # 4) 동적 INT8 양자화
    quant = {"done": False}
    if not args.no_quantize:
        log("4/6 동적 INT8 양자화 (nn.Linear 가중치 32비트 실수 → 8비트 정수)")
        try:
            engine = pick_quant_engine(torch)
            qd = quantize_dynamic_fn(torch)
            qvision = qd(vision, {torch.nn.Linear}, dtype=torch.qint8).eval()
            torch.save(qvision.state_dict(), int8_path)
            e8 = vision_embed(qvision, x, torch)
            ms8 = bench(qvision, x, torch)
            cos = float(np.dot(e32, e8))
            quant = dict(done=True, engine=engine, size_mb=size_mb(int8_path), ms=ms8, cos_fp32_int8=cos)
            log(f"  저장: {int8_path.name} ({quant['size_mb']:.1f}MB) · 엔진 {engine}")
            log(f"  추론 시간 FP32 {ms32:.0f}ms → INT8 {ms8:.0f}ms · 결과 일치도(코사인) {cos:.4f}")
        except Exception as e:
            log(f"  INT8 양자화를 건너뜁니다 ({e}). 앱은 FP32 모델로 동작합니다.")
    else:
        log("4/6 INT8 양자화 건너뜀 (--no-quantize)")

    # 5) manifest 기록
    log("5/6 manifest.json 기록")
    manifest = dict(
        model_id=args.model, created_at=datetime.now().isoformat(timespec="seconds"), prompt_version=PROMPT_VERSION,
        python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
        fp32_dir=fp32_dir.name, fp32_size_mb=round(size_mb(fp32_dir), 1), fp32_ms=round(ms32, 1),
        int8_file=int8_path.name if quant["done"] else None,
        int8_size_mb=round(quant.get("size_mb", 0.0), 1) if quant["done"] else None,
        int8_ms=round(quant.get("ms", 0.0), 1) if quant["done"] else None,
        cos_fp32_int8=round(quant.get("cos_fp32_int8", 0.0), 5) if quant["done"] else None,
        quant_engine=quant.get("engine"), classes={m: list(c.keys()) for m, c in PROMPTS.items()},
        logit_scale=logit_scale,
    )
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    readme = ("Teachable Machine(이미지 프로젝트) → 모델 내보내기 → Tensorflow Lite 로 받은 파일을\n"
              "  model.tflite , labels.txt  이름으로 이 폴더에 넣으면 앱이 자동으로 인식합니다.\n"
              "labels.txt 각 줄의 이름에 '살모사', '장수말벌', 'tick' 처럼 종 이름이 들어 있으면 해당 종으로 연결됩니다.\n"
              "실행에는 ai-edge-litert 또는 tflite-runtime 패키지가 필요합니다 (pip install ai-edge-litert).\n")
    (tflite_dir / "README.txt").write_text(readme, encoding="utf-8")

    if args.int8_only and quant["done"]:
        for f in fp32_dir.glob("*.safetensors"):
            f.unlink()
        for f in fp32_dir.glob("*.bin"):
            f.unlink()
        log("  --int8-only: FP32 가중치 파일 삭제 (설정 파일은 유지)")

    # 6) 비행기 모드 자가 테스트
    log("6/6 비행기 모드 자가 테스트 (HF_HUB_OFFLINE=1, local_files_only=True)")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import CLIPVisionConfig
    cfg = CLIPVisionConfig.from_pretrained(fp32_dir, local_files_only=True)
    if quant["done"]:
        m = CLIPVisionModelWithProjection(cfg).eval()
        m = quantize_dynamic_fn(torch)(m, {torch.nn.Linear}, dtype=torch.qint8)
        m.load_state_dict(torch.load(int8_path, map_location="cpu", weights_only=False))
    else:
        m = CLIPVisionModelWithProjection.from_pretrained(fp32_dir, local_files_only=True)
    e = vision_embed(m.eval(), x, torch)
    data = np.load(text_path)
    p = data["organism_emb"] @ e
    log(f"  오프라인 로드·추론 성공 (임베딩 {e.shape[0]}차원, 테스트 점수 범위 {p.min():.3f}~{p.max():.3f})")
    log(f"완료! 총 용량 {size_mb(out):.1f}MB → 이제 인터넷을 끄고 'streamlit run app.py' 로 실행하세요.")


if __name__ == "__main__":
    main()
