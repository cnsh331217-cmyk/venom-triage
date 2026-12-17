# -*- coding: utf-8 -*-
"""
오프라인 기반 독성생물·식물 알레르기 판별 및 응급 위급도(Triage) 진단 시스템 (v2)
과학융합 트랙 (AI + 과학·수학·공학 융합) 출품용 프로토타입

실행
  1) (인터넷 되는 곳에서 최초 1회)  python setup_offline_model.py
  2) (비행기 모드 가능)              streamlit run app.py

뉴로-심볼릭(Neuro-Symbolic) 이원 구조 — 왜 '전체 딥러닝 학습' 대신 하이브리드인가
  ■ 눈(Vision): 사전학습 비전-언어 모델 CLIP(제로샷, 추가 학습 0회) + OpenCV 색공간·질감·기하 특징
       → 사진에서 '객관적인 시각 우도' P(사진 | 종)만 뽑는다. 의료 판단은 하지 않는다.
  ■ 뇌(Symbolic): 생태계·계절 사전확률 + 베이즈 정리 + 정보이득 질문 + 위급도 수식 R + 안전 규칙
       → 사람이 읽을 수 있는 수식과 규칙으로만 위급도를 결정한다.
  이유: ① 환각 방지 — 신경망이 '괜찮다'고 해도 안전 규칙이 항상 우선한다.
        ② 설명 가능성 — 모든 판정이 수식·규칙으로 역추적된다.
        ③ 오프라인 경량화 — 수천 장의 의료 사진 학습·GPU 없이 노트북·휴대폰 CPU에서 동작한다.
        ④ 데이터 부족 대응 — 희귀 독성생물 사진 데이터셋 없이도 제로샷으로 작동한다.

※ 사전확률·우도표·치명도·임계값은 공개 생태·응급의학 자료와 KTAS(한국형 응급환자 분류) 개념을 참고해
   이 프로젝트가 설계한 값입니다. 실제 환경부·KTAS·국가독성정보 데이터베이스를 불러오는 것은 아닙니다.
※ 교육·연구용 프로토타입입니다. 의료기기가 아니며 진단·치료를 대체하지 않습니다.
   위급하다고 느끼면 앱 결과와 관계없이 즉시 119에 신고하세요.
"""
from __future__ import annotations

import os

# ── 오프라인 강제: HuggingFace 라이브러리가 어떤 경우에도 인터넷을 찾지 않도록 import 전에 설정 ──
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import io
import ipaddress
import json
import math
import platform
import socket
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import emergency_119 as e119


def install_offline_guard():
    """
    오프라인 가드: 이 앱 프로세스에서 외부(인터넷) 주소로 나가는 소켓 연결을 차단하고 횟수를 센다.
    같은 컴퓨터(localhost) 연결만 허용 → 브라우저 ↔ 앱 통신은 정상, 외부 API 호출은 원천 차단.
    """
    if getattr(socket, "_venom_guard", False):
        return
    orig_connect, orig_connect_ex = socket.socket.connect, socket.socket.connect_ex

    def _local(sock, addr) -> bool:
        if getattr(socket, "AF_UNIX", None) is not None and sock.family == socket.AF_UNIX:
            return True
        host = addr[0] if isinstance(addr, tuple) else addr
        if isinstance(host, bytes):
            host = host.decode(errors="ignore")
        if host in ("localhost", ""):
            return True
        try:
            return ipaddress.ip_address(str(host).split("%")[0]).is_loopback
        except ValueError:
            return False

    def guarded_connect(self, addr):
        if _local(self, addr):
            return orig_connect(self, addr)
        socket._venom_blocked += 1
        raise OSError("오프라인 가드: 외부 네트워크 연결이 차단되었습니다")

    def guarded_connect_ex(self, addr):
        if _local(self, addr):
            return orig_connect_ex(self, addr)
        socket._venom_blocked += 1
        return 111  # ECONNREFUSED

    socket.socket.connect = guarded_connect
    socket.socket.connect_ex = guarded_connect_ex
    socket._venom_guard = True
    socket._venom_blocked = 0


def is_cloud() -> bool:
    """온라인 체험판(Streamlit Community Cloud 등)에서 실행 중인지 판별."""
    if os.environ.get("VENOM_CLOUD") == "1":
        return True
    try:
        host = (st.context.headers.get("host") or "").lower()
    except Exception:
        host = ""
    return host.endswith(".streamlit.app")


CLOUD = is_cloud()
if not CLOUD:
    install_offline_guard()   # 기기 실행(비행기 모드 시연)에서만 외부 연결 차단

APP_TITLE = "독성생물 응급 판별"
DISCLAIMER = (
    "교육·연구용 프로토타입입니다. 의료기기가 아니며 진단을 대체하지 않습니다. "
    "숨이 차거나 의식이 흐려지는 등 위급하다고 느끼면 결과와 관계없이 즉시 119에 신고하세요."
)

# 차트 색 (검증된 기본 범주형 팔레트의 1·2번 슬롯)
COL_GENERAL = "#257de0"
COL_LETHAL = "#f47230"
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#9e9e9e"]


# ════════════════════════════════════════════════════════════════════════
# 1. 독성 생물·식물 지식베이스
# ════════════════════════════════════════════════════════════════════════
ECOS = ["forest", "water", "urban", "coast"]
ECO_LABEL = {
    "forest": "🌲 산림/고산",
    "water": "🏞️ 하천/수변/농경지",
    "urban": "🏙️ 도심/산책로",
    "coast": "🏖️ 해안/갯벌",
}

SNAKE_SEASON = (0.02, 0.02, 0.10, 0.50, 0.90, 1.00, 1.00, 1.00, 1.00, 0.80, 0.20, 0.02)


@dataclass(frozen=True)
class Species:
    key: str
    name: str
    sci: str
    group: str
    icon: str
    mechanism: str
    mech_class: str          # neuro / hemo / cyto / contact / allergen / infect / cardio / mild
    D: float                 # 기초 치명도 1~10
    habitat: dict            # 생태계별 서식 가중치 h_i(e)
    season: tuple            # 1~12월 활동 지수 s_i(m)
    base_rate: float         # 국내 조우 빈도 계수 b_i
    ectotherm: bool          # 변온동물(기온 보정 대상)
    contact: str             # 물림 / 쏘임 / 쓸림 / 섭취 / 흡혈
    sensation: str           # 감별 속성
    onset: str               # 증상 발현 시간
    visual: str              # 외형·상처 시각 특징
    first_aid: tuple
    taboo: tuple
    hospital: str


SPECIES: list[Species] = [
    Species(
        key="salmosa", name="살모사", sci="Gloydius brevicaudus", group="육상 파충류", icon="🐍",
        mechanism="혈액·세포독 (+일부 신경독)", mech_class="hemo", D=8.0,
        habitat={"forest": 0.8, "water": 0.9, "urban": 0.12, "coast": 0.2},
        season=SNAKE_SEASON, base_rate=0.6, ectotherm=True, contact="물림",
        sensation="물림 · 즉시 화끈거리는 심한 통증",
        onset="수 분 내 통증·부종, 수 시간 내 피하출혈·멍",
        visual="삼각형 머리, 회갈색 몸에 테두리 있는 둥근 동전 무늬. 피부엔 독니 자국 2개 + 빠르게 번지는 부종·보랏빛 멍",
        first_aid=(
            "뱀에게서 즉시 멀리 떨어진 뒤 119에 신고하세요.",
            "환자를 앉히거나 눕혀 움직이지 않게 하세요. 걷거나 뛰면 독이 빨리 퍼집니다.",
            "반지·시계·팔찌·신발처럼 조이는 것은 붓기 전에 빼세요.",
            "깨끗한 물이 있으면 물린 곳을 씻고, 물린 부위는 심장보다 낮게 두세요.",
            "물린 곳 2~3cm 위에 접은 거즈를 대고 손가락 하나가 들어갈 만큼 느슨하게 붕대를 감으세요.",
            "부기의 가장자리를 펜으로 표시하고 시각을 적어 두세요(확산 속도 판단용).",
        ),
        taboo=(
            "입으로 독 빨아내기",
            "칼로 상처 째기",
            "물린 곳 위를 꽉 묶기(조직 괴사 악화)",
            "뱀을 잡거나 확인하려고 다가가기",
            "얼음찜질·술·돼지비계 문지르기 등 민간요법",
        ),
        hospital="항사독소(뱀 항독소) 치료가 가능한 응급실",
    ),
    Species(
        key="kkachi", name="까치살모사", sci="Gloydius saxatilis", group="육상 파충류", icon="🐍",
        mechanism="혈액·세포독 + 신경독 (국내 독사 중 독성 강함)", mech_class="hemo", D=9.0,
        habitat={"forest": 1.0, "water": 0.4, "urban": 0.05, "coast": 0.05},
        season=SNAKE_SEASON, base_rate=0.3, ectotherm=True, contact="물림",
        sensation="물림 · 즉시 통증, 이후 눈꺼풀 처짐·복시 가능",
        onset="수 분 내 통증·부종, 30분~수 시간 내 신경 증상 가능",
        visual="검은빛 띠와 밝은 회백색 띠가 교대로 나타나는 대비 강한 무늬, 굵고 짧은 몸. 고지대 바위·너덜지대에 많음",
        first_aid=(
            "뱀에게서 즉시 멀리 떨어진 뒤 119에 신고하세요.",
            "환자를 눕혀 안정시키고 움직이지 않게 하세요(업거나 들것으로 이동).",
            "조이는 장신구를 빼고, 물린 부위를 심장보다 낮게 두세요.",
            "물린 곳 2~3cm 위를 손가락 하나가 들어갈 만큼 느슨하게 붕대로 감으세요.",
            "눈꺼풀 처짐·복시·삼킴곤란이 생기면 신경독 증상이므로 즉시 119에 다시 알리세요.",
        ),
        taboo=(
            "입으로 독 빨아내기·칼로 째기",
            "꽉 묶는 지혈대",
            "직접 걸어서 하산하기",
            "뱀 잡기·민간요법",
        ),
        hospital="항사독소 치료가 가능한 응급실",
    ),
    Species(
        key="yuhyeol", name="유혈목이", sci="Rhabdophis tigrinus", group="육상 파충류", icon="🐍",
        mechanism="후아류(뒷어금니) 혈액독 — 지연성 응고장애", mech_class="hemo", D=8.0,
        habitat={"forest": 0.5, "water": 1.0, "urban": 0.15, "coast": 0.1},
        season=SNAKE_SEASON, base_rate=0.7, ectotherm=True, contact="물림",
        sensation="물림 · 통증이 약하거나 거의 없을 수 있음",
        onset="수 시간~하루 뒤 잇몸·코 출혈, 붉은 소변, 멍",
        visual="초록·올리브색 몸에 검은 반점, 목덜미의 붉은·주황 무늬. 독니가 입 안쪽에 있어(후아류) 상처가 작고 방심하기 쉬움",
        first_aid=(
            "통증이 약해도 반드시 응급실로 가세요. 출혈 증상은 몇 시간~하루 뒤에 나타날 수 있습니다.",
            "환자를 안정시키고 물린 부위를 움직이지 않게 하세요.",
            "의료진에게 '유혈목이'라고 꼭 알리세요. 살모사류와 독 성분이 달라 치료 방침이 다릅니다.",
            "목덜미에서 나온 분비물이 눈에 튀었다면 흐르는 물로 15분 이상 씻고 안과 진료를 받으세요.",
        ),
        taboo=(
            "통증이 약하다고 집으로 돌아가기",
            "뱀을 맨손으로 잡거나 목을 누르기",
            "입으로 빨기·칼로 째기·꽉 묶기",
        ),
        hospital="혈액응고검사가 가능한 응급실",
    ),
    Species(
        key="hornet", name="장수말벌", sci="Vespa mandarinia", group="절지동물(벌)", icon="🐝",
        mechanism="세포독·신경독 성분 + 강한 알레르겐 (아나필락시스 위험)", mech_class="allergen", D=6.0,
        habitat={"forest": 1.0, "water": 0.5, "urban": 0.4, "coast": 0.2},
        season=(0.01, 0.01, 0.02, 0.10, 0.25, 0.40, 0.70, 1.00, 1.00, 0.85, 0.25, 0.02),
        base_rate=1.2, ectotherm=True, contact="쏘임",
        sensation="쏘임 · 불에 덴 듯한 극심한 통증",
        onset="즉시 통증·부종, 아나필락시스는 수 분~30분 내",
        visual="몸길이 3~4cm, 주황빛 큰 머리, 흑갈색·노란 줄무늬 배. 침이 피부에 남지 않아 여러 번 쏨",
        first_aid=(
            "벌집 반대 방향으로 20m 이상 빠르게 벗어나세요(머리를 감싸고).",
            "꿀벌처럼 침이 박혀 있으면 카드 모서리로 밀어서 빼세요. 말벌은 대개 침이 남지 않습니다.",
            "비누와 물로 씻고 얼음주머니로 냉찜질하세요.",
            "30분 이상 호흡곤란·두드러기·어지러움이 생기는지 지켜보세요.",
            "에피네프린 자가주사기를 처방받았다면 즉시 사용하고 119에 신고하세요.",
        ),
        taboo=(
            "팔을 휘두르거나 벌집 근처에서 엎드리기",
            "핀셋·손톱으로 침을 집어 뽑기(독주머니가 눌림)",
            "된장·침 바르기 등 민간요법",
            "여러 곳 쏘였는데 괜찮다고 방치하기",
        ),
        hospital="응급실 (여러 곳 쏘임·알레르기 병력 시)",
    ),
    Species(
        key="tick", name="참진드기", sci="Haemaphysalis longicornis 등", group="절지동물(진드기)", icon="🕷️",
        mechanism="SFTS(중증열성혈소판감소증후군) 바이러스 매개 — 감염병", mech_class="infect", D=6.0,
        habitat={"forest": 0.9, "water": 0.8, "urban": 0.35, "coast": 0.2},
        season=(0.05, 0.05, 0.20, 0.60, 1.00, 0.90, 0.80, 0.80, 0.90, 0.90, 0.50, 0.10),
        base_rate=1.5, ectotherm=True, contact="흡혈",
        sensation="흡혈 · 통증이 거의 없어 늦게 발견",
        onset="잠복기 4~15일 뒤 고열·구토·설사·근육통",
        visual="3mm 안팎의 납작한 적갈색 벌레가 피부에 박혀 흡혈(피를 빨면 1cm까지 부풂)",
        first_aid=(
            "피부에 박힌 진드기는 무리하게 떼지 말고 가능하면 의료기관에서 제거하세요.",
            "직접 떼야 한다면 끝이 가는 핀셋으로 피부에 최대한 가깝게 잡고 천천히 수직으로 당기세요.",
            "물린 곳을 소독하고 물린 날짜를 기록하세요.",
            "2주 안에 38°C 이상 발열·구토·설사·근육통이 생기면 진드기에 물린 사실을 알리고 즉시 진료받으세요.",
        ),
        taboo=(
            "손으로 비틀어 뜯기(입 부분이 피부에 남음)",
            "불·알코올·연고로 떼어내기",
            "진드기를 손으로 터뜨리기",
        ),
        hospital="감염내과·응급실 (발열 시)",
    ),
    Species(
        key="paederus", name="청딱지개미반날개(화상벌레)", sci="Paederus fuscipes", group="절지동물(곤충)", icon="🐜",
        mechanism="페데린(pederin) 접촉성 독소 — 선상 피부염", mech_class="contact", D=3.0,
        habitat={"forest": 0.3, "water": 0.8, "urban": 0.7, "coast": 0.2},
        season=(0.0, 0.0, 0.05, 0.20, 0.50, 0.90, 1.00, 1.00, 0.80, 0.40, 0.10, 0.0),
        base_rate=0.8, ectotherm=True, contact="쓸림(으깸)",
        sensation="화끈거림 · 불에 덴 듯 따가움",
        onset="12~36시간 뒤 붉은 줄·물집",
        visual="7mm 안팎 개미 모양, 주황·검정 몸에 푸른빛 금속광택 딱지날개. 밤에 불빛에 모여듦. 피부엔 선 모양 홍반·물집",
        first_aid=(
            "벌레가 앉으면 손으로 치지 말고 입김이나 종이로 살짝 털어내세요.",
            "닿은 부위를 즉시 비누와 흐르는 물로 씻으세요.",
            "화끈거리면 냉찜질을 하고, 물집이 생기면 피부과 진료를 받으세요.",
            "눈에 닿았다면 흐르는 물로 충분히 씻고 안과로 가세요.",
        ),
        taboo=(
            "손으로 으깨거나 문지르기(독이 줄 모양으로 번짐)",
            "물집 터뜨리기",
            "씻기 전에 눈 비비기",
        ),
        hospital="피부과 (눈 접촉 시 안과)",
    ),
    Species(
        key="ot", name="옻나무", sci="Toxicodendron vernicifluum", group="식물", icon="🍂",
        mechanism="우루시올 — 지연형(IV형) 접촉 알레르기", mech_class="contact", D=3.0,
        habitat={"forest": 0.9, "water": 0.4, "urban": 0.2, "coast": 0.1},
        season=(0.30, 0.30, 0.40, 0.80, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 0.60, 0.30),
        base_rate=0.8, ectotherm=False, contact="쓸림·접촉",
        sensation="가려움 · 줄 모양 물집",
        onset="12~72시간 뒤 (지연형 면역반응)",
        visual="작은 잎 7~11장이 깃털처럼 달린 겹잎, 가을에 붉은 단풍. 피부엔 줄 모양 물집·발진",
        first_aid=(
            "닿았다면 가능한 빨리 비누와 흐르는 물로 충분히 씻으세요.",
            "옷·장갑·도구도 세탁하세요. 남아 있는 우루시올로 다시 노출됩니다.",
            "가려우면 냉찜질을 하고, 얼굴·눈·생식기나 넓은 부위면 당일 진료를 받으세요.",
            "옻닭 등을 먹은 뒤 온몸 발진·호흡곤란이 생기면 즉시 진료받으세요.",
        ),
        taboo=(
            "긁기(2차 감염)",
            "옻나무 태우기·연기 들이마시기(기도 손상)",
            "뜨거운 물 찜질(가려움 악화)",
        ),
        hospital="피부과·가정의학과",
    ),
    Species(
        key="hwansam", name="환삼덩굴·돼지풀", sci="Humulus japonicus / Ambrosia artemisiifolia", group="식물", icon="🌿",
        mechanism="꽃가루 알레르겐(I형) + 갈고리 가시 접촉 피부염", mech_class="allergen", D=2.0,
        habitat={"forest": 0.3, "water": 1.0, "urban": 0.8, "coast": 0.2},
        season=(0.05, 0.05, 0.05, 0.20, 0.40, 0.60, 0.80, 1.00, 1.00, 0.70, 0.20, 0.05),
        base_rate=1.2, ectotherm=False, contact="쓸림·꽃가루",
        sensation="가려움 · 긁힌 자국, 콧물·재채기",
        onset="접촉 즉시~수 시간 (꽃가루 8~10월)",
        visual="환삼덩굴: 손바닥 모양 잎과 줄기의 갈고리 가시 / 돼지풀: 쑥처럼 잘게 갈라진 잎, 노란 꽃이삭",
        first_aid=(
            "긁힌 곳은 물로 씻고 냉찜질하세요.",
            "외출 후 세안·샤워를 하고, 꽃가루가 날리는 시기에는 마스크를 쓰세요.",
            "콧물·재채기·눈 가려움은 약사와 상담해 항히스타민제를 쓸 수 있습니다.",
            "쌕쌕거림·숨참이 있으면 즉시 진료받으세요.",
        ),
        taboo=("맨손으로 덩굴 뜯기", "긁기"),
        hospital="가정의학과·이비인후과·피부과",
    ),
    Species(
        key="cheonnam", name="천남성", sci="Arisaema amurense", group="식물(독초)", icon="🌱",
        mechanism="옥살산칼슘 침상결정 — 섭취·접촉 시 점막 자극·부종", mech_class="cyto", D=6.0,
        habitat={"forest": 1.0, "water": 0.4, "urban": 0.05, "coast": 0.05},
        season=(0.10, 0.10, 0.30, 0.70, 0.80, 0.70, 0.60, 0.70, 1.00, 0.80, 0.30, 0.10),
        base_rate=0.3, ectotherm=False, contact="섭취·접촉",
        sensation="입안이 불타는 듯한 통증·부종",
        onset="씹는 즉시",
        visual="우산처럼 펼친 잎, 줄무늬 있는 포(꽃덮개), 가을에 옥수수 모양 붉은 열매",
        first_aid=(
            "입안을 물로 여러 번 헹구고 뱉으세요.",
            "먹은 식물을 챙겨 즉시 응급실로 가세요.",
            "입술·혀·목이 붓고 숨쉬기 힘들면 즉시 119에 신고하세요.",
            "피부에 즙이 닿았다면 비누와 물로 씻으세요.",
        ),
        taboo=("억지로 토하게 하기", "의식이 흐린 사람에게 물 먹이기", "열매 맛보기"),
        hospital="응급실",
    ),
    Species(
        key="tugu", name="투구꽃", sci="Aconitum jaluense", group="식물(독초)", icon="💜",
        mechanism="아코니틴 — 심장·신경독 (치명적 부정맥)", mech_class="cardio", D=10.0,
        habitat={"forest": 1.0, "water": 0.3, "urban": 0.02, "coast": 0.02},
        season=(0.05, 0.05, 0.30, 1.00, 0.90, 0.50, 0.40, 0.60, 0.80, 0.50, 0.10, 0.05),
        base_rate=0.2, ectotherm=False, contact="섭취",
        sensation="입·혀 저림 → 손발 저림",
        onset="섭취 후 10분~수 시간: 저림 → 구토 → 부정맥",
        visual="보라색 투구 모양 꽃(가을), 손바닥처럼 깊게 갈라진 잎. 봄 새순을 산나물로 오인하기 쉬움",
        first_aid=(
            "먹었다면 증상이 없어도 즉시 119에 신고하세요.",
            "먹고 남은 식물·음식을 봉지에 담아 병원에 가져가세요.",
            "함께 먹은 사람도 모두 진료를 받게 하세요.",
            "반응이 없고 정상 호흡이 없으면 심폐소생술을 시작하세요.",
        ),
        taboo=("억지로 토하게 하기", "증상이 가라앉기를 집에서 기다리기", "같은 나물을 더 먹기"),
        hospital="응급실 (심전도 감시 필요)",
    ),
    Species(
        key="nomura", name="노무라입깃해파리", sci="Nemopilema nomurai", group="해양 생물", icon="🪼",
        mechanism="자포(刺胞) 독 — 피부·세포독, 드물게 전신 반응", mech_class="cyto", D=5.0,
        habitat={"forest": 0.0, "water": 0.02, "urban": 0.0, "coast": 1.0},
        season=(0.0, 0.0, 0.0, 0.0, 0.05, 0.30, 0.80, 1.00, 0.90, 0.60, 0.20, 0.02),
        base_rate=0.8, ectotherm=False, contact="쏘임",
        sensation="쏘임 · 채찍에 맞은 듯 화끈거림",
        onset="즉시",
        visual="갓 지름 최대 1~2m의 대형 해파리, 연갈색·흰색. 피부엔 채찍 같은 붉은 줄 자국",
        first_aid=(
            "즉시 물 밖으로 나와 안전요원에게 알리세요.",
            "쏘인 곳을 바닷물(또는 생리식염수)로 10분 정도 씻으세요.",
            "남은 촉수는 장갑·나무젓가락·플라스틱 카드로 살살 제거하세요.",
            "통증이 심하면 45℃ 정도의 온찜질로 완화하세요.",
            "온몸이 아프거나 숨이 차면 즉시 119에 신고하세요.",
        ),
        taboo=(
            "수돗물·생수·알코올·식초로 씻기",
            "쏘인 곳 문지르기·붕대로 압박하기",
            "맨손으로 촉수나 죽은 해파리 만지기",
            "눈을 바닷물로 씻기",
        ),
        hospital="응급실 (전신 증상·넓은 부위 시)",
    ),
    Species(
        key="bluering", name="파란고리문어", sci="Hapalochlaena spp.", group="해양 생물", icon="🐙",
        mechanism="테트로도톡신 — 신경독 (호흡근 마비, 해독제 없음)", mech_class="neuro", D=10.0,
        habitat={"forest": 0.0, "water": 0.0, "urban": 0.0, "coast": 0.6},
        season=(0.05, 0.05, 0.05, 0.10, 0.30, 0.60, 0.90, 1.00, 1.00, 0.80, 0.40, 0.10),
        base_rate=0.1, ectotherm=False, contact="물림",
        sensation="물림 · 통증이 거의 없음 → 입 주위 저림",
        onset="수 분~30분 내 저림 → 전신 마비",
        visual="몸길이 10cm 안팎, 노란빛 몸에 위협받으면 선명한 파란 고리 무늬. 남해안·제주 바위 해안",
        first_aid=(
            "통증이 없어도 즉시 119에 신고하세요.",
            "물린 팔·다리를 탄력붕대로 감고 부목으로 고정해 움직이지 않게 하세요.",
            "숨이 약해지면 인공호흡·심폐소생술을 하세요. 몸은 마비돼도 의식은 있을 수 있으니 계속 말로 안심시키세요.",
        ),
        taboo=("맨손으로 잡거나 만지기", "상처 빨기·째기", "증상이 없다고 기다리기"),
        hospital="응급실 (인공호흡 대비)",
    ),
    Species(
        key="other", name="기타·미확인 (일반 벌레·찰과상 등)", sci="—", group="기타", icon="❔",
        mechanism="경미한 국소 반응", mech_class="mild", D=1.5,
        habitat={"forest": 0.6, "water": 0.6, "urban": 0.6, "coast": 0.6},
        season=(0.50, 0.50, 0.60, 0.80, 1.00, 1.00, 1.00, 1.00, 1.00, 0.90, 0.70, 0.50),
        base_rate=1.5, ectotherm=False, contact="다양",
        sensation="다양",
        onset="다양",
        visual="특이 소견 없음",
        first_aid=(
            "흐르는 물과 비누로 씻고 냉찜질하세요.",
            "범위가 넓어지거나 열·고름이 생기면 진료를 받으세요.",
        ),
        taboo=("긁기", "확인되지 않은 민간요법"),
        hospital="가정의학과",
    ),
]
KEYS = [s.key for s in SPECIES]
IDX = {k: i for i, k in enumerate(KEYS)}
N_SP = len(SPECIES)
BASE_D = np.array([s.D for s in SPECIES], dtype=float)


def sp(key: str) -> Species:
    return SPECIES[IDX[key]]


def sp_label(i: int) -> str:
    s = SPECIES[i]
    return f"{s.icon} {s.name}"


# ════════════════════════════════════════════════════════════════════════
# 2. 오프라인 GPS 생태계 매핑 엔진 (내장 지리 데이터)
# ════════════════════════════════════════════════════════════════════════
# 남한 본토 해안선 근사 폴리라인 (위도, 경도) — 강화도 → 서해안 → 남해안 → 동해안
COAST_MAINLAND = [
    (37.75, 126.45), (37.45, 126.60), (37.33, 126.70), (37.00, 126.78), (36.95, 126.35),
    (36.75, 126.15), (36.40, 126.50), (36.00, 126.65), (35.60, 126.45), (35.30, 126.35),
    (34.95, 126.40), (34.55, 126.30), (34.30, 126.55), (34.55, 126.90), (34.65, 127.30),
    (34.88, 127.52), (34.745, 127.745), (34.90, 128.00), (34.85, 128.40), (35.05, 128.60),
    (35.10, 129.05), (35.25, 129.25), (35.50, 129.40), (35.85, 129.50), (36.05, 129.55),
    (36.40, 129.40), (36.85, 129.45), (37.25, 129.33), (37.45, 129.17), (37.75, 128.95),
    (38.20, 128.60), (38.60, 128.35),
]
# 제주도 해안: 타원 근사 (중심 33.38N 126.55E, 반축 0.145° × 0.39°)
COAST_JEJU = [
    (33.38 + 0.145 * math.sin(t), 126.55 + 0.39 * math.cos(t))
    for t in np.linspace(0, 2 * math.pi, 37)
]

# 주요 하천 중심선 근사
RIVERS = {
    "한강": [(37.60, 126.75), (37.53, 126.95), (37.52, 127.10), (37.55, 127.30), (37.50, 127.48),
            (37.30, 127.63), (36.98, 127.93)],
    "북한강": [(37.55, 127.30), (37.70, 127.45), (37.83, 127.51), (37.88, 127.73)],
    "낙동강": [(36.56, 128.73), (36.55, 128.40), (36.40, 128.27), (36.12, 128.38), (35.85, 128.45),
            (35.55, 128.45), (35.40, 128.85), (35.10, 128.94)],
    "금강": [(36.00, 127.60), (36.30, 127.60), (36.47, 127.48), (36.48, 127.27), (36.46, 127.12),
           (36.28, 126.91), (36.15, 126.85), (36.02, 126.73)],
    "영산강": [(35.32, 126.99), (35.17, 126.82), (35.02, 126.71), (34.80, 126.45)],
    "섬진강": [(35.60, 127.25), (35.28, 127.30), (35.20, 127.46), (35.07, 127.75), (34.95, 127.77)],
}

# 도시: (이름, 위도, 경도, 영향 반경 km)
CITIES = [
    ("서울", 37.5665, 126.9780, 15), ("부산", 35.1796, 129.0756, 12), ("인천", 37.4563, 126.7052, 10),
    ("대구", 35.8714, 128.6014, 10), ("대전", 36.3504, 127.3845, 9), ("광주", 35.1595, 126.8526, 9),
    ("울산", 35.5384, 129.3114, 8), ("수원", 37.2636, 127.0286, 8), ("성남", 37.4200, 127.1265, 6),
    ("고양", 37.6584, 126.8320, 6), ("용인", 37.2411, 127.1776, 6), ("창원", 35.2280, 128.6811, 8),
    ("청주", 36.6424, 127.4890, 7), ("전주", 35.8242, 127.1480, 6), ("천안", 36.8151, 127.1139, 6),
    ("포항", 36.0190, 129.3435, 6), ("제주시", 33.4996, 126.5312, 5), ("춘천", 37.8813, 127.7298, 5),
    ("원주", 37.3422, 127.9202, 5), ("여수", 34.7604, 127.6622, 4), ("속초", 38.2070, 128.5918, 3),
]

# 산악 지대: (이름, 위도, 경도, 영향 반경 km)
MOUNTAINS = [
    ("설악산", 38.1190, 128.4655, 12), ("오대산", 37.7983, 128.5432, 12), ("지리산", 35.3370, 127.7306, 20),
    ("한라산", 33.3617, 126.5292, 12), ("덕유산", 35.8600, 127.7460, 12), ("소백산", 36.9570, 128.4850, 12),
    ("속리산", 36.5430, 127.8700, 10), ("태백산", 37.0960, 128.9160, 10), ("치악산", 37.3650, 128.0500, 8),
    ("가야산", 35.8230, 128.1200, 8), ("월악산", 36.8880, 128.1050, 8), ("북한산", 37.6590, 126.9780, 6),
    ("계룡산", 36.3430, 127.2050, 6), ("내장산", 35.4800, 126.8900, 6), ("무등산", 35.1340, 126.9880, 6),
    ("주왕산", 36.3900, 129.1500, 7),
]

MICRO = {
    "water": {"label": "💧 물가·계곡·논 근처", "eco": {"water": 0.8},
              "mult": {"yuhyeol": 1.6, "salmosa": 1.2, "paederus": 1.4}},
    "grass": {"label": "🌾 풀숲·덤불·낙엽", "eco": {"forest": 0.25, "water": 0.15},
              "mult": {"tick": 1.8, "salmosa": 1.3, "kkachi": 1.2, "yuhyeol": 1.2, "ot": 1.3,
                       "hwansam": 1.3, "cheonnam": 1.2}},
    "rock": {"label": "🪨 바위·너덜지대", "eco": {"forest": 0.35},
             "mult": {"kkachi": 1.6, "salmosa": 1.2, "bluering": 1.5}},
    "beach": {"label": "🏖️ 해변·갯벌·바위해안", "eco": {"coast": 1.0},
              "mult": {"nomura": 1.5, "bluering": 1.4}},
    "light": {"label": "💡 밤·건물 불빛 주변", "eco": {"urban": 0.6}, "mult": {"paederus": 2.2}},
    "nest": {"label": "🐝 벌집·벌이 많이 보임", "eco": {}, "mult": {"hornet": 2.5}},
    "forage": {"label": "🥬 산나물·열매 채취/섭취", "eco": {"forest": 0.2}, "mult": {"tugu": 4.0, "cheonnam": 4.0}},
}

GPS_PRESET = "📡 내 위치 (휴대폰 GPS·날짜 자동)"
DEFAULT_LOC = (37.5665, 126.9780, 30.0)   # GPS 확인 전 임시 위치 (서울)
PRESETS = {
    GPS_PRESET: "gps",
    "⛰️ 강원 설악산 고지대 (9월 · 가을 말벌·독사철)":
        dict(lat=38.1190, lon=128.4655, alt=1150, month=9, micro=["rock", "grass"]),
    "🏞️ 지리산 뱀사골 수변 계곡 (7월)":
        dict(lat=35.3700, lon=127.6000, alt=600, month=7, micro=["water", "grass"]),
    "🏙️ 도심 공원 · 서울 여의도 한강공원 (8월 밤)":
        dict(lat=37.5265, lon=126.9345, alt=15, month=8, micro=["light", "grass"]),
    "🏖️ 남해안 갯벌·해변 · 전남 여수 (8월)":
        dict(lat=34.7450, lon=127.7450, alt=2, month=8, micro=["beach"]),
    "🌊 제주 서귀포 바위 해안 (9월)":
        dict(lat=33.2400, lon=126.5600, alt=3, month=9, micro=["beach", "rock"]),
    "🌾 충남 공주 금강변 논밭 (6월)":
        dict(lat=36.4650, lon=127.1200, alt=25, month=6, micro=["water", "grass"]),
    "🥬 오대산 봄 산나물 채취 (4월)":
        dict(lat=37.7983, lon=128.5432, alt=900, month=4, micro=["forage"]),
    "✍️ 직접 입력": None,
}
PRESET_NAMES = list(PRESETS.keys())

# 중부 저지대 월평균 기온(°C) 근사 — 기온 보정용
PRIOR_FLOOR = 0.08   # 사전확률 하한 혼합 비율 (종마다 최소 0.6%)
KOREA_MONTH_T = [-2.0, 0.5, 6.0, 12.5, 18.0, 22.5, 25.5, 26.0, 21.5, 15.0, 7.5, 0.5]


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x))))


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _local_xy_km(lat, lon, lat0, lon0):
    """등장방형 국소 투영 (기준점 주변 수십 km에서 오차 1% 미만)."""
    return ((lon - lon0) * math.cos(math.radians(lat0)) * 111.32, (lat - lat0) * 110.57)


def dist_to_polyline_km(lat, lon, pts) -> float:
    best = float("inf")
    for (alat, alon), (blat, blon) in zip(pts[:-1], pts[1:]):
        ax, ay = _local_xy_km(alat, alon, lat, lon)
        bx, by = _local_xy_km(blat, blon, lat, lon)
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        t = 0.0 if l2 == 0 else max(0.0, min(1.0, -(ax * dx + ay * dy) / l2))
        best = min(best, math.hypot(ax + t * dx, ay + t * dy))
    return best


def ecosystem_membership(lat, lon, alt, micro) -> dict:
    """현재 위치의 미세 생태계 소속도 P(e | 위치) — 퍼지 소속도를 정규화."""
    alt_c = max(0.0, float(alt))
    d_coast = min(dist_to_polyline_km(lat, lon, COAST_MAINLAND), dist_to_polyline_km(lat, lon, COAST_JEJU))
    river_d = {name: dist_to_polyline_km(lat, lon, pts) for name, pts in RIVERS.items()}
    near_river = min(river_d, key=river_d.get)
    d_river = river_d[near_river]
    city_scores = [(c[0], math.exp(-(haversine_km(lat, lon, c[1], c[2]) / c[3]) ** 2)) for c in CITIES]
    near_city, city_score = max(city_scores, key=lambda t: t[1])
    mtn_scores = [(m[0], math.exp(-(haversine_km(lat, lon, m[1], m[2]) / m[3]) ** 2)) for m in MOUNTAINS]
    near_mtn, mtn_score = max(mtn_scores, key=lambda t: t[1])

    raw = {
        "forest": 0.20 + 0.75 * sigmoid((alt_c - 250) / 90) + 0.55 * mtn_score,
        "water": 0.85 * math.exp(-d_river / 2.5) * math.exp(-max(0, alt_c - 300) / 200)
                 + 0.30 * math.exp(-max(0, alt_c - 120) / 100),
        "urban": 1.10 * city_score * math.exp(-max(0, alt_c - 150) / 120),
        "coast": 1.30 * math.exp(-d_coast / 2.0) * math.exp(-max(0, alt_c - 25) / 40),
    }
    for m in micro:
        for e, add in MICRO[m]["eco"].items():
            raw[e] += add
    tot = sum(raw.values())
    w = {e: raw[e] / tot for e in ECOS}
    dom = max(w, key=w.get)
    return dict(raw=raw, w=w, dominant=dom, d_coast=d_coast, d_river=d_river, near_river=near_river,
                near_city=near_city, city_score=city_score, near_mtn=near_mtn, mtn_score=mtn_score)


def thermal_factor(month: int, lat: float, alt: float):
    """기온 감률(6.5°C/km)과 위도 보정으로 추정한 현지 기온 → 변온동물 활동 보정계수."""
    t_ref = KOREA_MONTH_T[month - 1]
    t_loc = t_ref + 0.7 * (37.5 - lat) - 6.5 * max(0.0, alt) / 1000.0

    def g(t):
        return 1.0 / (1.0 + math.exp(-(t - 12.0) / 3.0))

    return float(np.clip(g(t_loc) / g(t_ref), 0.05, 2.5)), t_loc


def species_modifiers(lat, lon, alt, micro) -> np.ndarray:
    mod = np.ones(N_SP)
    mod[IDX["kkachi"]] *= 1 + 0.8 * sigmoid((alt - 500) / 150)
    mod[IDX["tugu"]] *= 1 + 0.6 * sigmoid((alt - 400) / 150)
    mod[IDX["hornet"]] *= math.exp(-max(0.0, alt - 1300) / 400)
    mod[IDX["yuhyeol"]] *= math.exp(-max(0.0, alt - 800) / 400)
    if lat >= 35.3:                      # 파란고리문어: 남해안·제주 중심 출현
        mod[IDX["bluering"]] *= 0.25
    for m in micro:
        for k, f in MICRO[m]["mult"].items():
            mod[IDX[k]] *= f
    return mod


def compute_prior(lat, lon, alt, month, micro):
    """P(종_i | 생태계, 계절) ∝ b_i · Σ_e P(e|위치)·h_i(e) · s_i(월) · 기온보정 · 지역·현장보정"""
    eco = ecosystem_membership(lat, lon, alt, micro)
    tf, t_loc = thermal_factor(month, lat, alt)
    mods = species_modifiers(lat, lon, alt, micro)
    rows = []
    unnorm = np.zeros(N_SP)
    for i, s in enumerate(SPECIES):
        hab = sum(eco["w"][e] * s.habitat[e] for e in ECOS)
        sea = s.season[month - 1]
        th = tf if s.ectotherm else 1.0
        u = s.base_rate * hab * sea * th * mods[i] + 1e-4
        unnorm[i] = u
        rows.append(dict(종=sp_label(i), b=s.base_rate, 서식혼합=hab, 계절=sea, 기온보정=th, 지역현장보정=mods[i], 비정규=u))
    prior = unnorm / unnorm.sum()
    # 크롬웰 규칙: 계절·장소가 맞지 않아도 어떤 종도 확률 0으로 단정하지 않는다 (겨울 이상고온·실내 사육 등 대비)
    prior = (1 - PRIOR_FLOOR) * prior + PRIOR_FLOOR / N_SP
    for r, p in zip(rows, prior):
        r["사전확률"] = p
    return prior, eco, tf, t_loc, pd.DataFrame(rows)


# ════════════════════════════════════════════════════════════════════════
# 3. UTM-K(EPSG:5179) 횡메르카토르 투영 + 국가지점번호
# ════════════════════════════════════════════════════════════════════════
GRS80_A = 6378137.0
GRS80_F = 1 / 298.257222101
UTMK = dict(lat0=38.0, lon0=127.5, k0=0.9996, fe=1_000_000.0, fn=2_000_000.0)
_E2 = GRS80_F * (2 - GRS80_F)
_EP2 = _E2 / (1 - _E2)


def _meridian_arc(phi: float) -> float:
    e2, e4, e6 = _E2, _E2 ** 2, _E2 ** 3
    return GRS80_A * (
        (1 - e2 / 4 - 3 * e4 / 64 - 5 * e6 / 256) * phi
        - (3 * e2 / 8 + 3 * e4 / 32 + 45 * e6 / 1024) * math.sin(2 * phi)
        + (15 * e4 / 256 + 45 * e6 / 1024) * math.sin(4 * phi)
        - (35 * e6 / 3072) * math.sin(6 * phi)
    )


def tm_forward(lat: float, lon: float) -> tuple[float, float]:
    """위경도(GRS80≈WGS84) → UTM-K 평면좌표 (E, N) [m]. Snyder(1987) 급수 전개."""
    phi, lam = math.radians(lat), math.radians(lon)
    phi0, lam0 = math.radians(UTMK["lat0"]), math.radians(UTMK["lon0"])
    k0 = UTMK["k0"]
    n_ = GRS80_A / math.sqrt(1 - _E2 * math.sin(phi) ** 2)
    t = math.tan(phi) ** 2
    c = _EP2 * math.cos(phi) ** 2
    a = (lam - lam0) * math.cos(phi)
    m, m0 = _meridian_arc(phi), _meridian_arc(phi0)
    x = k0 * n_ * (a + (1 - t + c) * a ** 3 / 6 + (5 - 18 * t + t * t + 72 * c - 58 * _EP2) * a ** 5 / 120)
    y = k0 * (m - m0 + n_ * math.tan(phi) * (
        a ** 2 / 2 + (5 - t + 9 * c + 4 * c * c) * a ** 4 / 24
        + (61 - 58 * t + t * t + 600 * c - 330 * _EP2) * a ** 6 / 720))
    return x + UTMK["fe"], y + UTMK["fn"]


def tm_inverse(e: float, n: float) -> tuple[float, float]:
    """UTM-K (E, N) → 위경도. 발밑 위도(footpoint latitude) 급수."""
    k0 = UTMK["k0"]
    phi0, lam0 = math.radians(UTMK["lat0"]), math.radians(UTMK["lon0"])
    m = _meridian_arc(phi0) + (n - UTMK["fn"]) / k0
    e2 = _E2
    mu = m / (GRS80_A * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    phi1 = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * math.sin(2 * mu)
            + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * math.sin(4 * mu)
            + (151 * e1 ** 3 / 96) * math.sin(6 * mu)
            + (1097 * e1 ** 4 / 512) * math.sin(8 * mu))
    c1 = _EP2 * math.cos(phi1) ** 2
    t1 = math.tan(phi1) ** 2
    n1 = GRS80_A / math.sqrt(1 - e2 * math.sin(phi1) ** 2)
    r1 = GRS80_A * (1 - e2) / (1 - e2 * math.sin(phi1) ** 2) ** 1.5
    d = (e - UTMK["fe"]) / (n1 * k0)
    phi = phi1 - (n1 * math.tan(phi1) / r1) * (
        d ** 2 / 2 - (5 + 3 * t1 + 10 * c1 - 4 * c1 ** 2 - 9 * _EP2) * d ** 4 / 24
        + (61 + 90 * t1 + 298 * c1 + 45 * t1 ** 2 - 252 * _EP2 - 3 * c1 ** 2) * d ** 6 / 720)
    lam = lam0 + (d - (1 + 2 * t1 + c1) * d ** 3 / 6
                  + (5 - 2 * c1 + 28 * t1 - 3 * c1 ** 2 + 8 * _EP2 + 24 * t1 ** 2) * d ** 5 / 120) / math.cos(phi1)
    return math.degrees(phi), math.degrees(lam)


# 국가지점번호: UTM-K 가상원점(서쪽 300km·남쪽 700km → E 700,000 / N 1,300,000)부터
# 100km 격자에 한글 문자(가로 가~사, 세로 가~아), 격자 안은 10m 단위 4자리 + 4자리
NPN_X = "가나다라마바사"
NPN_Y = "가나다라마바사아"
NPN_E0, NPN_N0 = 700_000.0, 1_300_000.0


def national_point_number(lat: float, lon: float):
    e, n = tm_forward(lat, lon)
    ix, iy = int((e - NPN_E0) // 100_000), int((n - NPN_N0) // 100_000)
    if not (0 <= ix < len(NPN_X) and 0 <= iy < len(NPN_Y)):
        return None, e, n
    ex = int(((e - NPN_E0) % 100_000) // 10)
    ny = int(((n - NPN_N0) % 100_000) // 10)
    return f"{NPN_X[ix]}{NPN_Y[iy]} {ex:04d} {ny:04d}", e, n


def npn_to_latlon(code: str):
    """국가지점번호 → 10m 격자 중심 위경도 (역변환 검증용)."""
    parts = code.split()
    ix, iy = NPN_X.index(parts[0][0]), NPN_Y.index(parts[0][1])
    e = NPN_E0 + ix * 100_000 + int(parts[1]) * 10 + 5
    n = NPN_N0 + iy * 100_000 + int(parts[2]) * 10 + 5
    return tm_inverse(e, n)


# ════════════════════════════════════════════════════════════════════════
# 4. 컴퓨터 비전 — 홍반 분할, 형태 특징, 확산 속도, 온디바이스 분류기
# ════════════════════════════════════════════════════════════════════════
MAX_SIDE = 640


def resize_max(rgb: np.ndarray, m: int = MAX_SIDE) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = m / max(h, w)
    if s < 1:
        rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgb)


def bytes_to_rgb(b: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(b))
    img = ImageOps.exif_transpose(img).convert("RGB")
    return resize_max(np.asarray(img))


def segment_erythema(rgb: np.ndarray, sens: float = 1.0):
    """HSV 색상·채도 + CIELAB a*(적색도) 적응 임계값으로 홍반 영역을 분할."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    hh, ss, vv = hsv[..., 0], hsv[..., 1].astype(np.float32), hsv[..., 2]
    a = lab[..., 1].astype(np.float32) - 128.0
    b = lab[..., 2].astype(np.float32) - 128.0
    a_med = float(np.median(a))
    mad = float(np.median(np.abs(a - a_med))) * 1.4826
    a_thr = a_med + max(6.0, 2.5 * mad) / sens
    s_thr = 85.0 / sens
    hue_red = (hh <= 12) | (hh >= 160)
    raw = (hue_red & (ss >= s_thr) & (vv >= 45) & (a >= a_thr)).astype(np.uint8) * 255
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(raw, cv2.MORPH_OPEN, k3)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k7)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    min_area = max(12, int(0.0004 * m.size))
    keep_ids = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    mask = np.isin(lbl, keep_ids).astype(np.uint8) * 255 if keep_ids else np.zeros_like(m)
    b_med = float(np.median(b))
    purple = ((mask > 0) & (b <= b_med - 15.0)).astype(np.uint8) * 255
    return mask, purple, dict(a_median=a_med, a_threshold=a_thr, s_threshold=s_thr, b_median=b_med)


def detect_dark_dots(rgb: np.ndarray):
    """명도가 낮은 작은 원형 블롭 → 독니·침 자국(소) / 진드기 몸체(대)."""
    v = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 2].astype(np.float32)
    v_med = float(np.median(v))
    dark = (v < 0.55 * v_med).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    cnts, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    npx = rgb.shape[0] * rgb.shape[1]
    small, big = [], []
    for c in cnts:
        area = cv2.contourArea(c)
        per = cv2.arcLength(c, True)
        if per <= 0 or area <= 0:
            continue
        circ = 4 * math.pi * area / per ** 2
        (x, y), r = cv2.minEnclosingCircle(c)
        if 0.00003 * npx <= area <= 0.0006 * npx and circ >= 0.55:
            small.append((int(x), int(y), int(r)))
        elif 0.0006 * npx < area <= 0.006 * npx and circ >= 0.40:
            big.append((int(x), int(y), int(r)))
    return small, big


def lesion_features(rgb: np.ndarray, sens: float = 1.0):
    mask, purple, seg_info = segment_erythema(rgb, sens)
    npx = mask.size
    area_ratio = float((mask > 0).sum()) / npx
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    elong, n_linear = [], 0
    for c in cnts:
        if cv2.contourArea(c) < 0.001 * npx:
            continue
        (_, _), (w, h), _ = cv2.minAreaRect(c)
        ar = max(w, h) / max(1.0, min(w, h))
        elong.append(ar)
        if ar >= 3.0:
            n_linear += 1
    small, big = detect_dark_dots(rgb)
    lesion_px = max(1, int((mask > 0).sum()))
    purple_frac = float((purple > 0).sum()) / lesion_px if area_ratio > 0 else 0.0
    a = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 1].astype(np.float32) - 128.0
    redness = float(a[mask > 0].mean() - seg_info["a_median"]) if area_ratio > 0 else 0.0
    feats = dict(
        area_ratio=area_ratio, n_components=len(cnts), max_elongation=max(elong) if elong else 1.0,
        n_linear=n_linear, n_small_dots=len(small), n_big_dots=len(big), purple_frac=purple_frac,
        redness=redness,
    )
    return feats, mask, purple, small, big, seg_info


def feature_vector(f: dict) -> np.ndarray:
    return np.array([
        math.sqrt(f["area_ratio"]),
        math.log(max(1.0, f["max_elongation"])),
        min(f["n_linear"], 3),
        min(f["n_small_dots"], 3),
        min(f["n_big_dots"], 1),
        f["purple_frac"],
        math.log1p(f["n_components"]),
    ], dtype=float)


FEAT_NAMES = ["√면적비", "ln(최대 신장비)", "선형 병변 수", "작은 점(독니·침)", "큰 점(진드기)", "보라 멍 비율", "ln(1+병변 개수)"]
FEAT_SIGMA = np.array([0.08, 0.45, 0.9, 0.8, 0.45, 0.15, 0.45])


def make_overlay(rgb, mask, purple, small, big, feats):
    over = rgb.copy()
    m = mask > 0
    over[m] = (0.45 * over[m] + 0.55 * np.array([255, 40, 90])).astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(over, cnts, -1, (0, 230, 255), 2, cv2.LINE_AA)
    pc, _ = cv2.findContours(purple, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(over, pc, -1, (170, 60, 255), 2, cv2.LINE_AA)
    for x, y, r in small:
        cv2.circle(over, (x, y), r + 7, (40, 120, 255), 2, cv2.LINE_AA)
    for x, y, r in big:
        cv2.circle(over, (x, y), r + 9, (255, 200, 0), 2, cv2.LINE_AA)
    return over


# ── 합성 샘플 이미지 (시연용 — 실제 사진이 아님) ─────────────────────────────
SKIN_KINDS = {
    "salmosa": ("🐍 독사(살모사류) 물림", 0.035),
    "yuhyeol": ("🐍 유혈목이 물림", 0.010),
    "hornet": ("🐝 말벌 쏘임", 0.015),
    "tick": ("🕷️ 진드기 흡혈", 0.002),
    "paederus": ("🐜 화상벌레 선상 피부염", 0.003),
    "ot": ("🍂 옻 접촉 피부염", 0.004),
    "hwansam": ("🌿 환삼덩굴 긁힘·두드러기", 0.006),
    "nomura": ("🪼 해파리 쏘임", 0.020),
    "bluering": ("🐙 파란고리문어 물림", 0.0),
    "none": ("🙂 정상 피부(대조군)", 0.0),
}


def synth_skin(kind: str, minutes: float = 0.0, seed: int = 7) -> np.ndarray:
    """종별 병변 형태를 절차적으로 그린 합성 피부 이미지 (480×360)."""
    H, W = 360, 480
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = np.array([228, 186, 160], np.float32)
    shade = 1.0 + 0.05 * np.sin(xx / W * np.pi) - 0.05 * (yy / H)
    img = base[None, None, :] * shade[..., None] + rng.normal(0, 2.5, (H, W, 1)).astype(np.float32)
    red = np.zeros((H, W), np.float32)
    pur = np.zeros((H, W), np.float32)
    g = 1.0 + SKIN_KINDS[kind][1] * minutes
    cx, cy = W // 2 + int(rng.integers(-20, 21)), H // 2 + int(rng.integers(-15, 16))
    dark_dots, light_dots, legs = [], [], []
    blur = 6.0
    if kind == "salmosa":
        r = 62 * g
        cv2.ellipse(red, (cx, cy), (int(r * 1.15), int(r * 0.9)), 15, 0, 360, 1.0, -1)
        cv2.ellipse(pur, (cx, cy), (int(r * 0.5), int(r * 0.38)), 15, 0, 360, 1.0, -1)
        dark_dots += [(cx - 14, cy, 4), (cx + 14, cy + 2, 4)]
        blur = 9.0
    elif kind == "yuhyeol":
        r = 36 * g
        cv2.ellipse(red, (cx, cy), (int(r * 1.1), int(r * 0.85)), 0, 0, 360, 0.9, -1)
        dark_dots += [(cx - 9, cy, 3), (cx + 9, cy + 1, 3)]
    elif kind == "hornet":
        r = 48 * g
        cv2.circle(red, (cx, cy), int(r), 1.0, -1)
        light_dots += [(cx, cy, 7)]
        dark_dots += [(cx, cy, 2)]
        blur = 8.0
    elif kind == "tick":
        cv2.circle(red, (cx, cy), int(22 * g), 0.75, -1)
        for k in range(8):
            ang = math.radians(25 + k * 45 + (10 if k % 2 else -10))
            legs.append(((cx, cy), (int(cx + 20 * math.cos(ang)), int(cy + 16 * math.sin(ang)))))
    elif kind == "paederus":
        th = int(14 * g)
        cv2.line(red, (cx - 120, cy - 30), (cx + 110, cy + 25), 1.0, th, cv2.LINE_AA)
        for t in np.linspace(0.1, 0.9, 7):
            light_dots.append((int(cx - 120 + 230 * t), int(cy - 30 + 55 * t), 3))
        blur = 3.0
    elif kind == "ot":
        for k, off in enumerate((-40, 0, 38)):
            th = int(9 * g)
            p1 = (cx - 90 + 10 * k, cy + off - 40)
            p2 = (cx + 70 + 15 * k, cy + off + 30)
            cv2.line(red, p1, p2, 1.0, th, cv2.LINE_AA)
            for t in np.linspace(0.15, 0.85, 4):
                light_dots.append((int(p1[0] + (p2[0] - p1[0]) * t), int(p1[1] + (p2[1] - p1[1]) * t), 2))
        blur = 2.5
    elif kind == "hwansam":
        for _ in range(4):
            x0, y0 = int(rng.integers(60, W - 140)), int(rng.integers(50, H - 60))
            cv2.line(red, (x0, y0), (x0 + int(rng.integers(60, 120)), y0 + int(rng.integers(-30, 30))), 0.9, 4, cv2.LINE_AA)
        for _ in range(5):
            cv2.circle(red, (int(rng.integers(40, W - 40)), int(rng.integers(40, H - 40))), int(12 * g), 0.9, -1)
        blur = 2.5
    elif kind == "nomura":
        for k in range(4):
            xs = np.linspace(40, W - 40, 60)
            ys = cy - 70 + k * 45 + 14 * np.sin(xs / 35.0 + k)
            pts = np.stack([xs, ys], axis=1).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(red, [pts], False, 1.0, int(7 * g), cv2.LINE_AA)
        blur = 2.5
    elif kind == "bluering":
        cv2.circle(red, (cx, cy), 10, 0.7, -1)
        dark_dots += [(cx, cy, 3)]
    red = cv2.GaussianBlur(red, (0, 0), blur) if red.any() else red
    pur = cv2.GaussianBlur(pur, (0, 0), 8.0) if pur.any() else pur
    if red.any():
        red = red / max(1e-6, float(red.max()))
    ery = np.array([205, 55, 60], np.float32)
    purc = np.array([120, 45, 105], np.float32)
    a = np.clip(red * 0.85, 0, 0.85)[..., None]
    img = img * (1 - a) + ery * a
    ap = np.clip(pur * 0.7, 0, 0.7)[..., None]
    img = img * (1 - ap) + purc * ap
    for (x, y, r) in light_dots:
        cv2.circle(img, (x, y), r, (238, 214, 196), -1, cv2.LINE_AA)
    for (p1, p2) in legs:
        cv2.line(img, p1, p2, (70, 35, 28), 1, cv2.LINE_AA)
    if kind == "tick":
        cv2.ellipse(img, (cx, cy), (13, 9), 20, 0, 360, (80, 35, 28), -1, cv2.LINE_AA)
    for (x, y, r) in dark_dots:
        cv2.circle(img, (x, y), r, (95, 25, 25), -1, cv2.LINE_AA)
    return np.clip(img, 0, 255).astype(np.uint8)


def _noisy_bg(h, w, color, rng, amp=10):
    img = np.empty((h, w, 3), np.int16)
    img[:] = color
    img += rng.integers(-amp, amp + 1, (h, w, 1), dtype=np.int16)
    return np.clip(img, 0, 255).astype(np.uint8)


def synth_organism(key: str, seed: int = 0) -> np.ndarray:
    """가해 생물·식물의 대표 색·무늬를 단순화한 합성 패턴 이미지 (320×240, 시연용)."""
    rng = np.random.default_rng(seed)
    H, W = 240, 320
    ph = float(rng.uniform(0, 2 * math.pi))
    AA = cv2.LINE_AA

    def snake(img, body, blot, blot_c, head):
        xs = np.linspace(30, 300, 70)
        ys = 120 + 45 * np.sin(xs / 40.0 + ph)
        pts = np.stack([xs, ys], 1).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], False, body, 26, AA)
        for j in range(3, 70, 6):
            cv2.circle(img, (int(xs[j]), int(ys[j])), 9, blot, -1, AA)
            if blot_c is not None:
                cv2.circle(img, (int(xs[j]), int(ys[j])), 4, blot_c, -1, AA)
        hx, hy = int(xs[-1]), int(ys[-1])
        tri = np.array([[hx - 6, hy - 18], [hx - 6, hy + 18], [hx + 22, hy]], np.int32)
        cv2.fillPoly(img, [tri], head, AA)
        return img

    if key == "salmosa":
        img = _noisy_bg(H, W, (125, 108, 86), rng)
        img = snake(img, (150, 122, 92), (78, 55, 38), (140, 112, 85), (120, 95, 70))
    elif key == "kkachi":
        img = _noisy_bg(H, W, (132, 132, 126), rng)
        img = snake(img, (205, 196, 172), (40, 32, 28), None, (60, 48, 40))
    elif key == "yuhyeol":
        img = _noisy_bg(H, W, (78, 122, 55), rng)
        img = snake(img, (98, 118, 62), (25, 25, 20), None, (95, 115, 60))
        xs = 300
        ys = int(120 + 45 * math.sin(xs / 40.0 + ph))
        cv2.circle(img, (xs - 26, ys), 13, (215, 70, 40), -1, AA)
        cv2.circle(img, (xs - 12, ys), 9, (230, 200, 60), -1, AA)
    elif key == "hornet":
        img = _noisy_bg(H, W, (205, 205, 195), rng, 6)
        cv2.ellipse(img, (110, 85), (70, 26), -20, 0, 360, (185, 185, 180), -1, AA)
        cv2.ellipse(img, (120, 155), (70, 26), 20, 0, 360, (185, 185, 180), -1, AA)
        abd = np.zeros((H, W), np.uint8)
        cv2.ellipse(abd, (215, 120), (70, 42), 0, 0, 360, 255, -1, AA)
        yy, xx = np.mgrid[0:H, 0:W]
        stripe = ((xx - 145) // 16) % 2 == 0
        img[(abd > 0) & stripe] = (240, 175, 30)
        img[(abd > 0) & ~stripe] = (50, 35, 20)
        cv2.ellipse(img, (130, 120), (32, 28), 0, 0, 360, (70, 45, 25), -1, AA)
        cv2.circle(img, (80, 120), 26, (235, 160, 30), -1, AA)
    elif key == "tick":
        img = _noisy_bg(H, W, (228, 186, 160), rng, 5)
        for k in range(8):
            ang = math.radians(25 + k * 45)
            cv2.line(img, (160, 120), (int(160 + 60 * math.cos(ang)), int(120 + 48 * math.sin(ang))), (70, 35, 28), 3, AA)
        cv2.ellipse(img, (160, 120), (42, 30), 15, 0, 360, (95, 42, 32), -1, AA)
        cv2.circle(img, (122, 110), 10, (60, 30, 25), -1, AA)
    elif key == "paederus":
        img = _noisy_bg(H, W, (215, 215, 208), rng, 6)
        cv2.circle(img, (60, 120), 16, (25, 25, 25), -1, AA)
        cv2.ellipse(img, (100, 120), (24, 18), 0, 0, 360, (230, 110, 30), -1, AA)
        cv2.rectangle(img, (125, 102), (175, 138), (40, 90, 140), -1)
        cv2.ellipse(img, (215, 120), (45, 16), 0, 0, 360, (230, 110, 30), -1, AA)
        cv2.ellipse(img, (268, 120), (22, 11), 0, 0, 360, (25, 25, 25), -1, AA)
    elif key == "nomura":
        img = np.zeros((H, W, 3), np.uint8)
        img[:] = (40, 110, 170)
        img = _noisy_bg(H, W, (40, 110, 170), rng, 8)
        for k in range(6):
            xs = np.linspace(110 + k * 18, 120 + k * 18, 30)
            ys = np.linspace(120, 235, 30)
            pts = np.stack([xs + 8 * np.sin(ys / 15 + k), ys], 1).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], False, (180, 140, 110), 6, AA)
        bell = img.copy()
        cv2.ellipse(bell, (160, 95), (110, 70), 0, 180, 360, (232, 218, 192), -1, AA)
        cv2.rectangle(bell, (50, 94), (270, 110), (232, 218, 192), -1)
        img = cv2.addWeighted(bell, 0.75, img, 0.25, 0)
    elif key == "bluering":
        img = _noisy_bg(H, W, (110, 100, 80), rng)
        for k in range(8):
            ang = math.radians(k * 45 + 10)
            xs = np.linspace(0, 1, 25)
            px = 160 + (40 + 70 * xs) * math.cos(ang) + 8 * np.sin(xs * 9 + k)
            py = 120 + (35 + 60 * xs) * math.sin(ang)
            cv2.polylines(img, [np.stack([px, py], 1).astype(np.int32).reshape(-1, 1, 2)], False, (215, 178, 92), 12, AA)
        cv2.ellipse(img, (160, 115), (55, 45), 0, 0, 360, (222, 182, 90), -1, AA)
        for _ in range(14):
            x, y = int(rng.integers(105, 215)), int(rng.integers(75, 160))
            cv2.circle(img, (x, y), 8, (20, 20, 20), -1, AA)
            cv2.circle(img, (x, y), 6, (30, 110, 255), 2, AA)
    elif key == "ot":
        img = _noisy_bg(H, W, (150, 160, 140), rng)
        cv2.line(img, (20, 200), (300, 40), (110, 85, 60), 4, AA)
        for j, t in enumerate(np.linspace(0.08, 0.92, 9)):
            x, y = int(20 + 280 * t), int(200 - 160 * t)
            col = (200, 50, 30) if j % 4 == 0 else (60, 130, 45)
            cv2.ellipse(img, (x - 18, y - 18), (22, 9), -60, 0, 360, col, -1, AA)
            cv2.ellipse(img, (x + 18, y + 18), (22, 9), -60, 0, 360, col, -1, AA)
    elif key == "hwansam":
        img = _noisy_bg(H, W, (160, 150, 130), rng)
        for (cx, cy) in [(80, 80), (220, 90), (150, 170), (260, 190)]:
            for k in range(5):
                ang = math.radians(-90 + (k - 2) * 38)
                cv2.ellipse(img, (int(cx + 24 * math.cos(ang)), int(cy + 24 * math.sin(ang))),
                            (26, 10), math.degrees(ang), 0, 360, (80, 160, 50), -1, AA)
        cv2.line(img, (10, 230), (310, 20), (95, 130, 60), 3, AA)
    elif key == "cheonnam":
        img = _noisy_bg(H, W, (70, 60, 45), rng)
        for k in range(7):
            ang = math.radians(k * 51)
            cv2.ellipse(img, (int(100 + 40 * math.cos(ang)), int(80 + 30 * math.sin(ang))),
                        (36, 12), math.degrees(ang), 0, 360, (50, 120, 40), -1, AA)
        cv2.ellipse(img, (215, 105), (26, 55), 0, 0, 360, (110, 50, 70), -1, AA)
        for k in range(-2, 3):
            cv2.line(img, (215 + k * 9, 55), (215 + k * 9, 155), (90, 140, 70), 2, AA)
        for _ in range(16):
            cv2.circle(img, (int(rng.integers(70, 130)), int(rng.integers(160, 225))), 8, (210, 30, 30), -1, AA)
    elif key == "tugu":
        img = _noisy_bg(H, W, (130, 140, 120), rng)
        for (cx, cy) in [(70, 170), (240, 180)]:
            for k in range(5):
                ang = math.radians(-90 + (k - 2) * 40)
                cv2.ellipse(img, (int(cx + 26 * math.cos(ang)), int(cy + 26 * math.sin(ang))),
                            (30, 8), math.degrees(ang), 0, 360, (40, 100, 40), -1, AA)
        for (cx, cy) in [(120, 70), (170, 95), (215, 60), (160, 40)]:
            cv2.ellipse(img, (cx, cy), (22, 28), 0, 180, 360, (90, 60, 190), -1, AA)
            cv2.ellipse(img, (cx, cy + 8), (20, 14), 0, 0, 360, (110, 80, 205), -1, AA)
    else:
        img = _noisy_bg(H, W, (150, 150, 150), rng)
    return img


ORGANISM_KEYS = ["salmosa", "kkachi", "yuhyeol", "hornet", "tick", "paederus", "nomura", "bluering"]
PLANT_KEYS = ["ot", "hwansam", "cheonnam", "tugu"]


def color_embedding(rgb: np.ndarray) -> np.ndarray:
    """중심 가중 HSV 색상 히스토그램 (12 색상 bin + 검정·회색·흰색 = 15차원, 합 1)."""
    small = resize_max(rgb, 160)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    hh, ww = h.shape
    yy, xx = np.mgrid[0:hh, 0:ww]
    wgt = np.exp(-(((xx - ww / 2) / (0.45 * ww)) ** 2 + ((yy - hh / 2) / (0.45 * hh)) ** 2))
    chrom = (s >= 60) & (v >= 50)
    hb = (((h + 7) % 180) * 12) // 180
    vec = np.zeros(15)
    np.add.at(vec, hb[chrom], wgt[chrom])
    vec[12] = wgt[v < 50].sum()
    vec[13] = wgt[(~chrom) & (v >= 50) & (v < 180)].sum()
    vec[14] = wgt[(~chrom) & (v >= 180)].sum()
    return vec / max(1e-9, vec.sum())


def texture_features(rgb: np.ndarray) -> np.ndarray:
    """질감 특징 2차원: 윤곽선 밀도(Canny) · 구조텐서 방향 일관도(줄무늬일수록 1에 가까움)."""
    g = cv2.cvtColor(resize_max(rgb, 200), cv2.COLOR_RGB2GRAY)
    edge = float((cv2.Canny(g, 60, 150) > 0).mean())
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jyy, jxy = float((gx * gx).mean()), float((gy * gy).mean()), float((gx * gy).mean())
    coh = math.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)
    return np.array([edge, coh])


@st.cache_resource(show_spinner=False)
def build_prototypes():
    """Prototypical network 방식: 종별 기준 이미지(합성 3장)의 특징 평균 = 프로토타입 (OpenCV 폴백 트랙용)."""
    color_proto, tex_proto = {}, {}
    for k in ORGANISM_KEYS + PLANT_KEYS:
        imgs = [synth_organism(k, seed) for seed in range(3)]
        color_proto[k] = np.mean([color_embedding(im) for im in imgs], axis=0)
        tex_proto[k] = np.mean([texture_features(im) for im in imgs], axis=0)
    skin_proto = {}
    for kind in SKIN_KINDS:
        vecs = []
        for seed in range(3):
            f, *_ = lesion_features(synth_skin(kind, 0.0, seed=seed + 11))
            vecs.append(feature_vector(f))
        skin_proto[kind] = np.mean(vecs, axis=0)
    # 종 ↔ 합성 병변 원형 매핑 (까치살모사=살모사형, 기타=정상 피부형)
    map_sp = {"salmosa": "salmosa", "kkachi": "salmosa", "yuhyeol": "yuhyeol", "hornet": "hornet", "tick": "tick",
              "paederus": "paederus", "ot": "ot", "hwansam": "hwansam", "cheonnam": "none", "tugu": "none",
              "nomura": "nomura", "bluering": "bluering", "other": "none"}
    skin_mat = np.zeros((N_SP, len(FEAT_NAMES)))
    for k in KEYS:
        skin_mat[IDX[k]] = skin_proto[map_sp[k]]
    return color_proto, tex_proto, skin_mat


def skin_likelihood(feats: dict) -> np.ndarray:
    """P(피부사진 | 종_i) ∝ exp(-½ Σ ((f − μ_i)/σ)²) — 대각 가우시안 커널 (OpenCV 기하 특징 트랙)."""
    _, _, skin_mat = build_prototypes()
    f = feature_vector(feats)
    z = (f[None, :] - skin_mat) / FEAT_SIGMA[None, :]
    lik = np.exp(-0.5 * (z ** 2).sum(axis=1))
    lik[IDX["other"]] = max(lik[IDX["other"]], 0.10)
    # 피부 상처 사진이 있다는 것 자체가 '먹어서 생긴 중독'일 가능성을 낮춘다 → 섭취형 독초는 낮은 고정 우도
    lik[IDX["cheonnam"]] = lik[IDX["tugu"]] = 0.08
    lik = np.maximum(lik, 1e-3)
    return lik / lik.max()


def appearance_likelihood(rgb: np.ndarray, modality: str):
    """OpenCV 폴백 트랙: 색 히스토그램 Hellinger 유사도 × 질감 유사도 → 생물·식물 사진 우도."""
    color_proto, tex_proto, _ = build_prototypes()
    emb, tex = color_embedding(rgb), texture_features(rgb)
    own = ORGANISM_KEYS if modality == "organism" else PLANT_KEYS
    sims = {}
    lik = np.full(N_SP, 0.08)
    for k in own:
        bc = float(np.sum(np.sqrt(emb * color_proto[k])))
        dt = (tex - tex_proto[k]) / np.array([0.08, 0.25])
        tsim = math.exp(-0.5 * float((dt ** 2).sum()))
        sims[k] = bc
        lik[IDX[k]] = math.exp(10.0 * (bc - 1.0)) * (0.5 + 0.5 * tsim)
    raw_top_key = max(own, key=lambda k: lik[IDX[k]])
    raw_top = float(lik[IDX[raw_top_key]])
    ood = dict(unknown=raw_top < OOD_CV_MIN, score=raw_top, top=raw_top_key, by="OpenCV 색·질감 유사도")
    lik[IDX["other"]] = 0.30
    lik = np.maximum(lik, 1e-3)
    return lik / lik.max(), sims, ood


# ── 온디바이스 신경망 트랙 (CLIP 제로샷 · TFLite 호환 슬롯) ────────────────────────
MODEL_DIR = Path(__file__).resolve().parent / "offline_models"
CLIP_FP32_DIR = MODEL_DIR / "clip_vision_fp32"
CLIP_INT8_PATH = MODEL_DIR / "clip_vision_int8.pt"
CLIP_TEXT_PATH = MODEL_DIR / "clip_text_embeds.npz"
TFLITE_DIR = MODEL_DIR / "tflite"

ENG_AUTO, ENG_CLIP8, ENG_CLIP32, ENG_TFL, ENG_CV = "auto", "clip-int8", "clip-fp32", "tflite", "opencv"
ENGINE_LABEL = {ENG_AUTO: "자동 선택", ENG_CLIP8: "CLIP ViT-B/32 · INT8 양자화", ENG_CLIP32: "CLIP ViT-B/32 · FP32",
                ENG_TFL: "TFLite 사용자 모델", ENG_CV: "OpenCV 규칙 특징 (폴백)"}
NN_WEIGHT = {"organism": 0.8, "plant": 0.8, "skin": 0.5}   # 융합 L = L_nn^w · L_cv^(1−w)
# 개방형(open-set) 판별: 목록 밖 생물·식물을 억지로 비슷한 종에 맞추지 않기 위한 기준
OOD_OTHER_MIN = 0.45    # 신경망: '목록 밖' 클래스 확률이 이 이상이면 목록 밖
OOD_KNOWN_MIN = 0.30    # 신경망: 가장 높은 목록 종 확률이 이 미만이면 목록 밖
OOD_CV_MIN = 0.60       # OpenCV 폴백: 색·질감만 보므로 유사 점수가 뚜렷이 높을 때만 목록 종으로 인정

TFLITE_SYNONYMS = [   # 라벨 이름 → 종 키 (긴 이름 먼저: '까치살모사'가 '살모사'보다 먼저 매칭)
    ("kkachi", ["까치살모사", "saxatilis", "rock mamushi"]),
    ("yuhyeol", ["유혈목이", "keelback", "rhabdophis"]),
    ("salmosa", ["살모사", "mamushi", "gloydius", "viper"]),
    ("hornet", ["장수말벌", "말벌", "hornet", "wasp", "벌"]),
    ("tick", ["진드기", "tick"]),
    ("paederus", ["화상벌레", "반날개", "paederus", "rove"]),
    ("ot", ["옻", "sumac", "lacquer", "toxicodendron"]),
    ("hwansam", ["환삼", "돼지풀", "ragweed", "humulus", "hop"]),
    ("cheonnam", ["천남성", "arisaema"]),
    ("tugu", ["투구꽃", "초오", "aconitum", "monkshood", "wolfsbane"]),
    ("nomura", ["해파리", "jellyfish", "nomura"]),
    ("bluering", ["파란고리문어", "문어", "octopus"]),
]


def _as_tensor(out, *names):
    import torch
    if isinstance(out, torch.Tensor):
        return out
    for n in names:
        v = getattr(out, n, None)
        if v is not None:
            return v
    return out[0]


def _size_mb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / 1e6
    if path.is_dir():
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e6
    return 0.0


def clip_preprocess(rgb: np.ndarray, prep: dict) -> np.ndarray:
    """CLIP 전처리: 짧은 변 리사이즈(바이큐빅) → 중앙 크롭 → [0,1] → CLIP 평균·표준편차 정규화 → NCHW."""
    size = int(prep.get("crop_size", 224))
    h, w = rgb.shape[:2]
    s = size / min(h, w)
    img = cv2.resize(rgb, (max(size, round(w * s)), max(size, round(h * s))), interpolation=cv2.INTER_CUBIC)
    h2, w2 = img.shape[:2]
    y0, x0 = (h2 - size) // 2, (w2 - size) // 2
    x = img[y0:y0 + size, x0:x0 + size].astype(np.float32) / 255.0
    x = (x - np.array(prep["image_mean"], np.float32)) / np.array(prep["image_std"], np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


class OfflineVisionEngine:
    """
    2트랙 온디바이스 비전 엔진 ('눈' 역할 — 의료 판단은 하지 않고 시각 우도만 출력)
      트랙 1 (신경망): CLIP 제로샷 INT8 → CLIP FP32 → TFLite 사용자 모델  (./offline_models/, local_files_only=True)
      트랙 2 (규칙):   OpenCV 색공간·질감·기하 특징 — 항상 동작, 모델이 없으면 단독 폴백
    """

    def __init__(self):
        self.status = {}
        self.models = {}
        self.text = None
        self.logit_scale = 100.0
        self.prep = {"image_mean": [0.48145466, 0.4578275, 0.40821073],
                     "image_std": [0.26862954, 0.26130258, 0.27577711], "crop_size": 224}
        self.manifest = {}
        self.tfl = None
        self.status[ENG_CV] = dict(ok=True, msg="항상 사용 가능", size_mb=0.0, load_ms=0.0)
        self._init_clip()
        self._init_tflite()

    # ── CLIP ──
    def _init_clip(self):
        missing = [p.name for p in (CLIP_TEXT_PATH, CLIP_FP32_DIR / "config.json") if not p.exists()]
        if missing:
            msg = "아직 설치 안 됨 → python setup_offline_model.py 를 한 번 실행하세요"
            self.status[ENG_CLIP8] = dict(ok=False, msg=msg)
            self.status[ENG_CLIP32] = dict(ok=False, msg=msg)
            return
        try:
            import importlib.util
            if importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None:
                raise ImportError
        except Exception:
            msg = "torch·transformers 패키지 없음 → pip install -r requirements-ai.txt"
            self.status[ENG_CLIP8] = dict(ok=False, msg=msg)
            self.status[ENG_CLIP32] = dict(ok=False, msg=msg)
            return
        try:
            data = np.load(CLIP_TEXT_PATH, allow_pickle=False)
            self.text = {m: dict(keys=[str(k) for k in data[f"{m}_keys"]], emb=data[f"{m}_emb"].astype(np.float32))
                         for m in ("organism", "plant", "skin") if f"{m}_keys" in data}
            self.logit_scale = float(data["logit_scale"])
            pj = CLIP_FP32_DIR / "preprocess.json"
            if pj.exists():
                self.prep.update(json.loads(pj.read_text(encoding="utf-8")))
            mf = MODEL_DIR / "manifest.json"
            if mf.exists():
                self.manifest = json.loads(mf.read_text(encoding="utf-8"))
        except Exception as ex:
            self.status[ENG_CLIP8] = self.status[ENG_CLIP32] = dict(ok=False, msg=f"텍스트 임베딩 읽기 실패: {ex}")
            return
        has_fp32_weights = any(CLIP_FP32_DIR.glob("*.safetensors")) or any(CLIP_FP32_DIR.glob("*.bin"))
        self.status[ENG_CLIP8] = (dict(ok=True, msg="대기 중", size_mb=_size_mb(CLIP_INT8_PATH))
                                  if CLIP_INT8_PATH.exists() else dict(ok=False, msg="INT8 파일 없음"))
        self.status[ENG_CLIP32] = (dict(ok=True, msg="대기 중", size_mb=_size_mb(CLIP_FP32_DIR))
                                   if has_fp32_weights else dict(ok=False, msg="FP32 가중치 없음(--int8-only)"))
        first = ENG_CLIP8 if self.status[ENG_CLIP8]["ok"] else ENG_CLIP32
        if self.status[first]["ok"]:
            try:
                self._load_clip(first)
            except Exception as ex:
                self.status[first] = dict(ok=False, msg=f"로드 실패: {ex}")
                other = ENG_CLIP32 if first == ENG_CLIP8 else ENG_CLIP8
                if self.status.get(other, {}).get("ok"):
                    try:
                        self._load_clip(other)
                    except Exception as ex2:
                        self.status[other] = dict(ok=False, msg=f"로드 실패: {ex2}")

    def _load_clip(self, variant: str):
        if variant in self.models:
            return self.models[variant]
        import warnings
        import torch
        from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if variant == ENG_CLIP8:
                try:
                    from torch.ao.quantization import quantize_dynamic
                except Exception:
                    from torch.quantization import quantize_dynamic
                eng = torch.backends.quantized.supported_engines
                for cand in ("qnnpack",) if ("arm" in platform.machine().lower() or "aarch64" in platform.machine().lower()) else ("fbgemm", "x86", "qnnpack"):
                    if cand in eng:
                        torch.backends.quantized.engine = cand
                        break
                cfg = CLIPVisionConfig.from_pretrained(CLIP_FP32_DIR, local_files_only=True)
                model = CLIPVisionModelWithProjection(cfg).eval()
                model = quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
                try:
                    sd = torch.load(CLIP_INT8_PATH, map_location="cpu", weights_only=True)
                except Exception:
                    sd = torch.load(CLIP_INT8_PATH, map_location="cpu", weights_only=False)  # setup 스크립트가 만든 로컬 파일
                model.load_state_dict(sd)
                size = _size_mb(CLIP_INT8_PATH)
            else:
                model = CLIPVisionModelWithProjection.from_pretrained(CLIP_FP32_DIR, local_files_only=True)
                size = _size_mb(CLIP_FP32_DIR)
        model.eval()
        x = np.zeros((1, 3, int(self.prep.get("crop_size", 224)), int(self.prep.get("crop_size", 224))), np.float32)
        with torch.inference_mode():
            model(pixel_values=torch.from_numpy(x))   # 워밍업
        self.models[variant] = model
        self.status[variant] = dict(ok=True, msg="로드 완료", size_mb=size, load_ms=(time.perf_counter() - t0) * 1000)
        return model

    def _clip_lik(self, variant: str, rgb: np.ndarray, modality: str):
        import torch
        model = self._load_clip(variant)
        x = clip_preprocess(rgb, self.prep)
        with torch.inference_mode():
            e = _as_tensor(model(pixel_values=torch.from_numpy(x)), "image_embeds")[0].cpu().numpy()
        e = e / max(1e-9, np.linalg.norm(e))
        bank = self.text[modality]
        logits = self.logit_scale * (bank["emb"] @ e)
        z = np.exp(logits - logits.max())
        p = z / z.sum()
        agg = {}
        for k, v in zip(bank["keys"], p):          # '목록 밖' 문장들의 확률은 합산
            agg[k] = agg.get(k, 0.0) + float(v)
        lik = np.full(N_SP, np.nan)
        for k, v in agg.items():
            if k in IDX:
                lik[IDX[k]] = v
        gate = 0.08 if modality == "skin" else 0.05
        lik = np.where(np.isnan(lik), gate * np.nanmax(lik), lik)
        lik = np.maximum(lik, 1e-4)
        known = {k: v for k, v in agg.items() if k != "other"}
        top = max(known, key=known.get) if known else "other"
        p_other, p_top = agg.get("other", 0.0), known.get(top, 0.0)
        ood = dict(unknown=(modality != "skin") and (p_other >= OOD_OTHER_MIN or p_top < OOD_KNOWN_MIN),
                   p_other=p_other, p_top=p_top, top=top, by="CLIP '목록 밖' 확률")
        return lik / lik.max(), agg, ood

    # ── TFLite 호환 슬롯 ──
    def _init_tflite(self):
        mp = TFLITE_DIR / "model.tflite"
        if not mp.exists():
            self.status[ENG_TFL] = dict(ok=False, msg="model.tflite 없음 (선택 사항)")
            return
        Interp = None
        for modname in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter"):
            try:
                Interp = getattr(__import__(modname, fromlist=["Interpreter"]), "Interpreter")
                break
            except Exception:
                continue
        if Interp is None:
            try:
                import tensorflow as tf
                Interp = tf.lite.Interpreter
            except Exception:
                self.status[ENG_TFL] = dict(ok=False, msg="TFLite 실행 패키지 없음 → pip install ai-edge-litert")
                return
        try:
            t0 = time.perf_counter()
            it = Interp(model_path=str(mp))
            it.allocate_tensors()
            lp = TFLITE_DIR / "labels.txt"
            raw = lp.read_text(encoding="utf-8").splitlines() if lp.exists() else []
            labels = [" ".join(l.split()[1:]) if l.split() and l.split()[0].isdigit() else l.strip() for l in raw if l.strip()]
            mapping = [self.map_label(l) for l in labels]
            self.tfl = dict(it=it, labels=labels, map=mapping)
            self.status[ENG_TFL] = dict(ok=True, msg=f"로드 완료 · 라벨 {len(labels)}개", size_mb=_size_mb(mp),
                                        load_ms=(time.perf_counter() - t0) * 1000)
        except Exception as ex:
            self.status[ENG_TFL] = dict(ok=False, msg=f"로드 실패: {ex}")

    @staticmethod
    def map_label(label: str) -> int:
        low = label.lower()
        for key, words in TFLITE_SYNONYMS:
            if any(w.lower() in low for w in words):
                return IDX[key]
        return IDX["other"]

    def _tflite_lik(self, rgb: np.ndarray, modality: str):
        it = self.tfl["it"]
        di, do = it.get_input_details()[0], it.get_output_details()[0]
        h, w = int(di["shape"][1]), int(di["shape"][2])
        img = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        x = img[None].astype(np.uint8) if di["dtype"] == np.uint8 else (img.astype(np.float32) / 127.5 - 1.0)[None]
        it.set_tensor(di["index"], x)
        it.invoke()
        out = it.get_tensor(do["index"])[0].astype(np.float64)
        scale, zero = do.get("quantization", (0.0, 0))
        if scale:
            out = (out - zero) * scale
        if out.min() < 0 or abs(out.sum() - 1) > 0.05:
            out = np.exp(out - out.max())
            out = out / out.sum()
        lik = np.full(N_SP, 0.02)
        probs = {}
        for i, si in enumerate(self.tfl["map"][:len(out)]):
            lik[si] += out[i]
            probs[self.tfl["labels"][i]] = float(out[i])
        p_other = float(lik[IDX["other"]] - 0.02)
        known_idx = [i for i in range(N_SP) if i != IDX["other"]]
        top_i = max(known_idx, key=lambda i: lik[i])
        p_top = float(lik[top_i] - 0.02)
        ood = dict(unknown=(modality != "skin") and (p_other >= OOD_OTHER_MIN or p_top < OOD_KNOWN_MIN),
                   p_other=p_other, p_top=p_top, top=KEYS[top_i], by="TFLite 라벨 확률")
        return lik / lik.max(), probs, ood

    # ── 공개 API ──
    def available(self) -> list:
        return [e for e in (ENG_CLIP8, ENG_CLIP32, ENG_TFL) if self.status.get(e, {}).get("ok")]

    def best(self) -> str:
        av = self.available()
        return av[0] if av else ENG_CV

    def neural(self, rgb: np.ndarray, modality: str, engine: str = ENG_AUTO):
        """신경망 트랙 우도. 사용할 수 없으면 (None, ENG_CV, {}, None)."""
        order = self.available() if engine == ENG_AUTO else ([engine] if engine != ENG_CV else [])
        for eng in order:
            try:
                if eng in (ENG_CLIP8, ENG_CLIP32):
                    if self.text is None or modality not in self.text:
                        continue
                    lik, probs, ood = self._clip_lik(eng, rgb, modality)
                elif eng == ENG_TFL and self.tfl:
                    lik, probs, ood = self._tflite_lik(rgb, modality)
                else:
                    continue
                return lik, eng, probs, ood
            except Exception as ex:
                self.status[eng] = dict(ok=False, msg=f"추론 실패: {ex}")
        return None, ENG_CV, {}, None


@st.cache_resource(show_spinner="오프라인 AI 모델을 불러오는 중…")
def get_engine() -> OfflineVisionEngine:
    return OfflineVisionEngine()


# 사진이 없을 때: 특징 선택형 우도 표 (+ '목록에 없음' 선택지는 원인 확률에 반영하지 않음)
UNKNOWN_FEATURE = {"organism": "❓ 목록에 없는 다른 생물 (지네·거미·애벌레 등)", "plant": "❓ 목록에 없는 다른 식물"}
ORG_FEATURES = {
    "🟤 갈색 바탕 + 둥근 동전 무늬 (굵고 짧은 뱀)": {"salmosa": 0.8, "kkachi": 0.35, "yuhyeol": 0.05},
    "⚫ 검은·회백색 띠가 교대 (대비 강한 뱀)": {"kkachi": 0.8, "salmosa": 0.25, "yuhyeol": 0.08},
    "🟢 초록 몸 + 목덜미 붉은 무늬 (뱀)": {"yuhyeol": 0.85, "salmosa": 0.03, "kkachi": 0.03},
    "🟠 주황 머리·노랑-검정 줄무늬 큰 벌 (3cm 이상)": {"hornet": 0.9},
    "🔵 주황·검정 + 푸른 광택, 개미 모양 (1cm 이하)": {"paederus": 0.9},
    "🔴 피부에 박힌 작은 적갈색 벌레 (다리 8개)": {"tick": 0.9},
    "🫧 투명·연갈색 젤리 + 긴 촉수": {"nomura": 0.9},
    "🟡 노란 몸에 파란 고리 무늬 (작은 문어)": {"bluering": 0.95},
}
PLANT_FEATURES = {
    "🍃 작은 잎 7~11장이 깃털처럼 (겹잎), 가을 붉은 단풍": {"ot": 0.85, "cheonnam": 0.15},
    "✋ 손바닥 모양 잎 + 줄기에 갈고리 가시 (덩굴)": {"hwansam": 0.85, "tugu": 0.15},
    "🌾 쑥처럼 잘게 갈라진 잎 + 노란 꽃이삭": {"hwansam": 0.8},
    "🌂 우산처럼 펼친 잎 + 줄무늬 포 / 빨간 옥수수 모양 열매": {"cheonnam": 0.9},
    "💜 보라색 투구 모양 꽃 + 깊게 갈라진 잎": {"tugu": 0.9},
}


def feature_selection_likelihood(selected: list, table: dict, default: float) -> np.ndarray:
    """선택 특징별 우도의 soft-OR(최댓값) 결합."""
    lik = np.full(N_SP, default)
    lik[IDX["other"]] = 0.15
    best = np.zeros(N_SP)
    for f in selected:
        row = np.full(N_SP, default)
        row[IDX["other"]] = 0.15
        for k, v in table[f].items():
            row[IDX[k]] = v
        best = np.maximum(best, row)
    if selected:
        lik = best
    return lik / lik.max()


def compute_spread(a0: float, a1: float, dt: float, frame_cm2: float | None = None) -> dict:
    """부종 확산 속도: ΔA/Δt (면적비 %p/분) · 상대 성장률 g (%/분) · 확산계수 V = 1 + 0.8·tanh(g/6)."""
    dt = max(0.1, float(dt))
    da_dt = (a1 - a0) * 100 / dt
    base = max(a0, 0.002)
    g = (a1 - a0) / base / dt * 100
    g_pos = float(np.clip(g, 0, 60))
    v = 1.0 + 0.8 * math.tanh(g_pos / 6.0)
    out = dict(A0=a0, A1=a1, dt=dt, dA_dt=da_dt, g=g, V=v)
    if frame_cm2:
        out["A0_cm2"] = a0 * frame_cm2
        out["A1_cm2"] = a1 * frame_cm2
        out["dA_dt_cm2"] = (a1 - a0) * frame_cm2 / dt
    return out


# ════════════════════════════════════════════════════════════════════════
# 5. 베이즈 융합 · 섀넌 엔트로피 · 정보이득 질문
# ════════════════════════════════════════════════════════════════════════
def normalize(v: np.ndarray) -> np.ndarray:
    v = np.maximum(np.asarray(v, float), 0.0)
    s = v.sum()
    return v / s if s > 0 else np.full_like(v, 1.0 / len(v))


def entropy_bits(p: np.ndarray) -> float:
    p = np.asarray(p, float)
    p = p[p > 1e-15]
    return float(-(p * np.log2(p)).sum())


@dataclass(frozen=True)
class Question:
    qid: str
    text: str
    hint: str
    options: tuple
    table: dict        # 종 → P(선택지 | 종) 리스트

    def matrix(self) -> np.ndarray:
        m = np.zeros((len(self.options), N_SP))
        for k in KEYS:
            row = np.array(self.table.get(k, [1.0] * len(self.options)), float)
            m[:, IDX[k]] = row / row.sum()
        return m


QUESTIONS = [
    Question("mech", "어떻게 다쳤나요?", "물림 · 쏘임 · 쓸림 · 섭취를 가릅니다",
             ("🐍 바닥·수풀에서 물림", "🐝 날아와서 쏘임", "🐞 작은 벌레가 붙음·으깸", "🌿 풀·나무에 스침·만짐",
              "🌊 바다·물속에서", "🍽️ 먹었음", "🤷 모르겠음(나중에 발견)"),
             {"salmosa": [.82, .02, .02, .04, .03, .01, .06], "kkachi": [.82, .02, .02, .04, .03, .01, .06],
              "yuhyeol": [.75, .02, .02, .08, .06, .01, .06], "hornet": [.03, .86, .03, .02, .01, .01, .04],
              "tick": [.04, .01, .35, .12, .01, .01, .46], "paederus": [.02, .06, .35, .07, .01, .01, .48],
              "ot": [.01, .01, .02, .62, .01, .08, .25], "hwansam": [.01, .01, .03, .75, .01, .01, .18],
              "cheonnam": [.01, .01, .01, .20, .01, .72, .04], "tugu": [.01, .01, .01, .10, .01, .82, .04],
              "nomura": [.01, .02, .01, .01, .90, .01, .04], "bluering": [.03, .01, .01, .02, .88, .01, .04],
              "other": [.15, .20, .20, .12, .08, .03, .22]}),
    Question("sense", "불에 덴 듯 화끈거리나요, 간지럽나요?", "화상벌레·해파리(화끈) vs 옻·풀(가려움) vs 신경독(저림)",
             ("🔥 화끈·타는 듯 아픔", "🪶 간지러움", "🫥 저림·감각 둔함", "😶 거의 안 느껴짐"),
             {"salmosa": [.75, .02, .18, .05], "kkachi": [.70, .02, .23, .05], "yuhyeol": [.35, .05, .20, .40],
              "hornet": [.85, .08, .04, .03], "tick": [.05, .30, .05, .60], "paederus": [.82, .12, .03, .03],
              "ot": [.08, .86, .03, .03], "hwansam": [.20, .75, .02, .03], "cheonnam": [.80, .05, .12, .03],
              "tugu": [.15, .02, .78, .05], "nomura": [.85, .10, .03, .02], "bluering": [.05, .02, .45, .48],
              "other": [.30, .40, .10, .20]}),
    Question("onset", "증상은 언제부터 시작됐나요?", "즉시형 독 vs 지연형 면역반응",
             ("⚡ 바로(수 분 안)", "⏳ 몇 시간 뒤", "📅 하루 이상 지나서"),
             {"salmosa": [.92, .07, .01], "kkachi": [.92, .07, .01], "yuhyeol": [.45, .40, .15],
              "hornet": [.96, .03, .01], "tick": [.15, .25, .60], "paederus": [.08, .47, .45],
              "ot": [.05, .30, .65], "hwansam": [.60, .30, .10], "cheonnam": [.95, .04, .01],
              "tugu": [.80, .19, .01], "nomura": [.95, .04, .01], "bluering": [.80, .18, .02],
              "other": [.50, .30, .20]}),
    Question("seen", "원인을 봤다면, 가장 비슷한 모습은?", "직접 목격한 모습",
             ("🐍 뱀", "🐝 크고 주황빛 벌", "🐜 주황·검정 작은 개미 모양", "🕷️ 피부에 박힌 작은 벌레",
              "🌿 식물·풀", "🪼 바다 생물(해파리·문어)", "🙈 못 봤음", "🐾 목록에 없는 다른 생물"),
             {"salmosa": [.72, .01, .01, .01, .01, .01, .23, .02], "kkachi": [.72, .01, .01, .01, .01, .01, .23, .02],
              "yuhyeol": [.75, .01, .01, .01, .01, .01, .20, .02], "hornet": [.01, .72, .02, .01, .01, .01, .22, .02],
              "tick": [.01, .01, .02, .50, .01, .01, .44, .02], "paederus": [.01, .02, .50, .03, .01, .01, .42, .02],
              "ot": [.01, .01, .01, .01, .55, .01, .40, .02], "hwansam": [.01, .01, .01, .01, .65, .01, .30, .02],
              "cheonnam": [.01, .01, .01, .01, .85, .01, .10, .02], "tugu": [.01, .01, .01, .01, .85, .01, .10, .02],
              "nomura": [.01, .01, .01, .01, .01, .65, .30, .02], "bluering": [.01, .01, .01, .01, .01, .75, .20, .02],
              "other": [.08, .08, .06, .06, .06, .04, .62, .30]}),
    Question("spread", "부은 곳이 점점 넓어지거나 보랏빛 멍처럼 변하나요?", "세포독의 진행성 부종",
             ("📈 네, 계속 번져요", "➖ 그대로예요", "📉 줄거나 거의 없어요"),
             {"salmosa": [.80, .15, .05], "kkachi": [.80, .15, .05], "yuhyeol": [.40, .30, .30],
              "hornet": [.45, .40, .15], "tick": [.10, .40, .50], "paederus": [.25, .55, .20],
              "ot": [.45, .45, .10], "hwansam": [.20, .45, .35], "cheonnam": [.40, .40, .20],
              "tugu": [.05, .30, .65], "nomura": [.30, .50, .20], "bluering": [.05, .25, .70],
              "other": [.15, .40, .45]}),
    Question("mouth", "입술·혀가 얼얼하게 저리거나 입안이 타는 듯한가요?", "섭취 독초·테트로도톡신 감별",
             ("😖 네", "🙂 아니오"),
             {"salmosa": [.10, .90], "kkachi": [.12, .88], "yuhyeol": [.05, .95], "hornet": [.05, .95],
              "tick": [.02, .98], "paederus": [.02, .98], "ot": [.10, .90], "hwansam": [.03, .97],
              "cheonnam": [.90, .10], "tugu": [.85, .15], "nomura": [.05, .95], "bluering": [.60, .40],
              "other": [.05, .95]}),
]
QMAP = {q.qid: q for q in QUESTIONS}

# Q1 위험 신호 (일상 언어 · 행동 수행형). why는 심사위원 모드에서만 보이는 의학적 의미, lik = P(예 | 종)
RED_FLAGS = [
    dict(key="diplopia", icon="👁️", widget="dot", text="지금 이 점이 1개로 보이나요, 2개로 겹쳐 보이나요?",
         sub="눈꺼풀이 저절로 무겁게 내려오는 느낌이 들어도 오른쪽을 누르세요.",
         yes="👀 2개로 겹쳐 보여요", no="● 1개로 보여요", why="복시·안검하수 → 신경독", sms="물체가 2개로 보임(복시)",
         lik={"salmosa": .25, "kkachi": .35, "tugu": .35, "bluering": .75}),
    dict(key="airway", icon="😮‍💨", widget="swallow", text="지금 침을 꿀꺽 삼켜 보세요. 목이 붓거나 숨쉬기 답답한가요?",
         sub="", yes="😮‍💨 답답해요", no="🙂 괜찮아요", why="후두 부종·아나필락시스", sms="목 막힘·숨참(기도부종 의심)",
         lik={"hornet": .35, "cheonnam": .40, "bluering": .60, "tugu": .20, "nomura": .20, "salmosa": .05, "kkachi": .08,
              "hwansam": .08, "ot": .05}),
    dict(key="swelling", icon="🫦", widget=None, text="입술·혀·얼굴이 붓거나, 온몸에 오돌토돌한 두드러기가 번지나요?",
         sub="", yes="😰 네", no="🙂 아니요", why="전신 알레르기(아나필락시스)", sms="얼굴·입술 부종, 전신 두드러기",
         lik={"hornet": .45, "nomura": .20, "cheonnam": .30, "ot": .10, "hwansam": .10, "other": .05}),
    dict(key="numb", icon="🗣️", widget=None, text="입이나 혀가 저린 느낌이 퍼지거나, 말이 잘 안 나오고 삼키기 힘든가요?",
         sub="", yes="😰 네", no="🙂 아니요", why="구음장애·연하곤란 → 신경독", sms="입 저림·말 어눌",
         lik={"bluering": .80, "tugu": .70, "kkachi": .30, "salmosa": .20, "cheonnam": .10}),
    dict(key="shock", icon="💫", widget=None, text="어지럽고 식은땀이 나며 쓰러질 것 같거나, 정신이 흐릿한가요?",
         sub="", yes="😰 네", no="🙂 아니요", why="쇼크", sms="어지럼·식은땀(쇼크 의심)",
         lik={"hornet": .30, "salmosa": .25, "kkachi": .30, "nomura": .20, "tugu": .40, "bluering": .30, "other": .05}),
    dict(key="heart", icon="💓", widget=None, text="가슴이 심하게 두근거리거나, 심장이 불규칙하게 뛰나요?",
         sub="", yes="😰 네", no="🙂 아니요", why="부정맥 → 심장독", sms="심한 두근거림(부정맥 의심)",
         lik={"tugu": .80, "hornet": .15, "nomura": .10, "bluering": .10, "salmosa": .08, "kkachi": .08}),
    dict(key="bleed", icon="🩸", widget=None, text="잇몸·코에서 피가 나거나, 소변이 붉거나, 다친 곳 피가 멈추지 않나요?",
         sub="", yes="😰 네", no="🙂 아니요", why="응고장애 → 혈액독", sms="출혈이 멈추지 않음(응고장애 의심)",
         lik={"yuhyeol": .60, "salmosa": .35, "kkachi": .35, "tick": .10}),
]
RF_KEYS = [r["key"] for r in RED_FLAGS]
RF = {r["key"]: r for r in RED_FLAGS}

# 생물을 못 봤을 때: 상처 모양 그림 카드 (P(카드 | 종))
WOUND_CARDS = [("🕳️ 구멍 1~2개 자국", "salmosa"), ("🎯 가운데 점과 둥근 부기", "hornet"),
               ("〰️ 길게 긁힌 듯한 물집 줄", "paederus"), ("🕷️ 작은 벌레·딱지가 박혀 있음", "tick")]
WOUND_LIK = {
    "salmosa": [.70, .12, .02, .02, .14], "kkachi": [.70, .12, .02, .02, .14], "yuhyeol": [.45, .15, .03, .02, .35],
    "hornet": [.08, .75, .02, .02, .13], "tick": [.05, .10, .02, .70, .13], "paederus": [.02, .05, .75, .03, .15],
    "ot": [.02, .05, .70, .02, .21], "hwansam": [.03, .15, .45, .02, .35], "cheonnam": [.01, .04, .04, .01, .90],
    "tugu": [.01, .02, .02, .01, .94], "nomura": [.03, .10, .70, .02, .15], "bluering": [.30, .25, .02, .02, .41],
    "other": [.12, .25, .15, .08, .40],
}


def red_flag_likelihood(key: str) -> np.ndarray:
    table = RF[key]["lik"]
    lik = np.full(N_SP, 0.03)
    for k, v in table.items():
        lik[IDX[k]] = v
    return lik


# Q3: 다친 부위 (라벨, M 부위계수, P(부위 | 종))
BODY_PARTS = [("😶 얼굴·목", 1.50), ("👄 입안·목구멍(먹음)", 1.60), ("✋ 손·손가락", 1.20),
              ("🦶 발·발목", 1.15), ("💪 팔·다리", 1.00), ("👕 몸통", 1.10)]
PART_LIK = {
    "salmosa": [.03, .01, .30, .50, .14, .02], "kkachi": [.03, .01, .30, .50, .14, .02],
    "yuhyeol": [.02, .01, .60, .25, .10, .02], "hornet": [.45, .02, .15, .08, .20, .10],
    "tick": [.12, .01, .05, .12, .35, .35], "paederus": [.40, .01, .10, .04, .30, .15],
    "ot": [.20, .03, .35, .05, .32, .05], "hwansam": [.15, .05, .25, .15, .35, .05],
    "cheonnam": [.03, .85, .10, .005, .01, .005], "tugu": [.01, .95, .03, .005, .005, .001],
    "nomura": [.08, .01, .12, .12, .50, .17], "bluering": [.01, .01, .85, .08, .04, .01],
    "other": [.20, .05, .20, .15, .30, .10],
}
TIME_OPTS = ["⏱️ ~15분", "🕒 15분~1시간", "🕓 1~6시간", "🌙 6~24시간", "📅 1일 이상"]
TIME_LIK = {
    "salmosa": [.45, .35, .15, .04, .01], "kkachi": [.45, .35, .15, .04, .01],
    "yuhyeol": [.35, .30, .20, .10, .05], "hornet": [.55, .30, .10, .04, .01],
    "tick": [.15, .10, .15, .25, .35], "paederus": [.05, .05, .15, .40, .35],
    "ot": [.03, .05, .12, .35, .45], "hwansam": [.30, .25, .20, .15, .10],
    "cheonnam": [.55, .30, .12, .02, .01], "tugu": [.45, .35, .15, .04, .01],
    "nomura": [.60, .28, .08, .03, .01], "bluering": [.60, .30, .08, .01, .01],
    "other": [.20, .20, .20, .20, .20],
}
SEV_OPTS = ["🙂 거의 없음", "😐 약함", "😣 중간", "😫 심함"]
COUNT_OPTS = ["1곳", "2~4곳", "5곳 이상"]
SYSTEMIC = {"fever": "🌡️ 38°C 이상 발열", "gi": "🤢 구토·설사", "ache": "🤕 심한 두통·근육통"}
VULN = {"child": ("👶 7세 미만", 1.5), "elder": ("🧓 65세 이상", 1.5), "allergy": ("⚠️ 벌·약 때문에 크게 쓰러진 적 있음(심한 알레르기)", 2.0),
        "chronic": ("🫀 심장·폐 지병이 있음", 1.0), "pregnant": ("🤰 임신 중", 1.0),
        "anticoag": ("💊 피를 묽게 하는 약을 먹음", 1.0)}


def table_column(table: dict, opt: int) -> np.ndarray:
    lik = np.zeros(N_SP)
    for k in KEYS:
        row = np.array(table[k], float)
        lik[IDX[k]] = row[opt] / row.sum()
    return lik


def robust(lik: np.ndarray, eps: float, n_opt: int) -> np.ndarray:
    """응답 오류율 ε 혼합: L' = (1−ε)L + ε/K — 한 번의 오답이 확률을 0으로 만들지 않게."""
    return (1 - eps) * lik + eps / n_opt


def info_gain(p: np.ndarray, lmat: np.ndarray) -> float:
    """IG = H(p) − Σ_o P(o)·H(p | o),  P(o) = Σ_i P(o|i)·p_i"""
    h0 = entropy_bits(p)
    po = lmat @ p
    eh = 0.0
    for o in range(lmat.shape[0]):
        if po[o] > 1e-12:
            eh += po[o] * entropy_bits(lmat[o] * p / po[o])
    return h0 - eh


def select_question(p: np.ndarray, asked: set, cfg: dict):
    k = cfg["topk"]
    top = np.argsort(p)[::-1][:k]
    p_top = normalize(p[top])
    rows = []
    for q in QUESTIONS:
        if q.qid in asked:
            continue
        lm = robust(q.matrix(), cfg["eps"], len(q.options))
        rows.append(dict(qid=q.qid, 질문=q.text, IG_상위후보=info_gain(p_top, lm[:, top]), IG_전체=info_gain(p, lm)))
    if not rows:
        return None, pd.DataFrame()
    df = pd.DataFrame(rows).sort_values(["IG_상위후보", "IG_전체"], ascending=False).reset_index(drop=True)
    return df.iloc[0]["qid"], df


# ════════════════════════════════════════════════════════════════════════
# 6. 위급도 수식 R + 안전 규칙
# ════════════════════════════════════════════════════════════════════════
LEVELS = {
    1: dict(name="레벨 1 · 초응급", tag="빨강", color="#C62828", fg="#FFFFFF", emoji="🚨",
            action="지금 바로 119에 신고하세요",
            todo=("지금 바로 119에 전화하거나 아래 문자 버튼으로 신고하세요.",
                  "환자를 편하게 눕히고(숨이 차면 앉은 자세) 움직이지 않게 하세요.",
                  "숨과 의식을 계속 확인하고, 반응·정상 호흡이 없으면 심폐소생술을 시작하세요.",
                  "에피네프린 자가주사기를 처방받았다면 지금 사용하세요.")),
    2: dict(name="레벨 2 · 즉시 응급실", tag="주황", color="#E65100", fg="#FFFFFF", emoji="🚑",
            action="지금 바로 응급실로 가세요",
            todo=("119에 신고하거나, 다른 사람이 운전하는 차로 즉시 응급실로 가세요(본인 운전 금지).",
                  "이동 중 다친 부위를 움직이지 않게 고정하세요.",
                  "다치게 한 생물·식물의 사진(또는 식물 조각)과 이 화면을 의료진에게 보여 주세요.",
                  "어느 병원으로 갈지 모르겠다면 119 구급상황관리센터에 문의하면 안내받을 수 있어요.")),
    3: dict(name="레벨 3 · 당일 병·의원", tag="노랑", color="#F9A825", fg="#1A1A1A", emoji="🏥",
            action="오늘 안에 병·의원 진료를 받으세요",
            todo=("오늘 안에 병·의원(응급의학과·피부과·가정의학과)에서 진료를 받으세요.",
                  "부기·발진의 경계를 펜으로 표시해 변화를 확인하세요.",
                  "증상이 빨라지거나 위험 신호가 생기면 즉시 119에 신고하세요.")),
    4: dict(name="레벨 4 · 자가 처치 및 관찰", tag="초록", color="#2E7D32", fg="#FFFFFF", emoji="🩹",
            action="응급처치 후 지연 반응을 관찰하세요",
            todo=("아래 응급처치(세척·냉찜질 등)를 하고 24~72시간 동안 지연 반응을 관찰하세요.",
                  "물집·진물·발열·범위 확대가 생기면 진료를 받으세요.",
                  "위험 신호가 생기면 즉시 119에 신고하세요.")),
}
THRESH = {1: 26.0, 2: 16.0, 3: 6.5}
SAFETY_P = 0.15          # 위음성 방지 규칙: 맹독성 종 사후확률 15% 이상 → 최소 레벨 2
LETHAL_D = 8.0
ULTRA_D, ULTRA_P = 10.0, 0.40
SNAKE_KEYS = ("salmosa", "kkachi", "yuhyeol")
SNAKE_HAB_MIN = 0.25    # 독사 서식 지수 임계값
SNAKE_P_MIN = 0.05      # 상처 단독 사진일 때 독사 가능성 임계값 (일반 규칙 15%보다 낮게)


def effective_D(q3: dict) -> np.ndarray:
    d = BASE_D.copy()
    cnt = q3.get("count") or 0
    if cnt == 1:
        d[IDX["hornet"]] = 7.5
    elif cnt == 2:
        d[IDX["hornet"]] = 9.5        # 다발성 쏘임: 독소량 누적 → 횡문근융해·신손상 위험
    return d


def level_from_R(r: float) -> int:
    if r >= THRESH[1]:
        return 1
    if r >= THRESH[2]:
        return 2
    if r >= THRESH[3]:
        return 3
    return 4


def compute_triage(post, D, q3, spread, q2_answers, skin_feats, redflags_yes, snake_ctx=None, unknown_ctx=None):
    d_eff = effective_D(q3)
    contrib = post * d_eff
    epd = float(contrib.sum())

    sev = q3.get("sev")
    sev_v = float(sev) if sev is not None else 0.0
    area_term = min(1.5, 8.0 * skin_feats["area_ratio"]) if skin_feats else 0.0
    sys_term = min(2.0, 0.8 * len(q3.get("systemic", [])))
    cnt_term = [0.0, 0.5, 1.0][q3.get("count") or 0]
    s_local = sev_v + area_term + sys_term + cnt_term

    part = q3.get("part")
    m = BODY_PARTS[part][1] if part is not None else 1.0

    if spread:
        v, v_src = spread["V"], "영상 확산 속도"
    elif "spread" in q2_answers and q2_answers["spread"] is not None:
        v, v_src = [1.35, 1.05, 1.0][q2_answers["spread"]], "질문 응답(번짐 여부)"
    else:
        v, v_src = 1.0, "정보 없음(기본값)"

    h_parts = [(VULN[k][0], VULN[k][1]) for k in q3.get("vuln", [])]
    h = min(5.0, sum(w for _, w in h_parts))

    r = (epd + s_local) * m * v + h
    lvl_math = level_from_R(r)
    lvl = lvl_math
    rules = []

    def force(level, msg):
        nonlocal lvl
        if level < lvl:
            lvl = level
            rules.append(("⬆️ 격상", msg))
        else:
            rules.append(("✔️ 충족(변경 없음)", msg))

    if redflags_yes:
        force(1, "위험 신호 게이트: " + ", ".join(redflags_yes) + " → 즉시 레벨 1")
    ultra = [i for i in range(N_SP) if d_eff[i] >= ULTRA_D and post[i] >= ULTRA_P]
    if ultra:
        force(1, "초맹독 규칙: " + ", ".join(f"{sp_label(i)} {post[i]:.0%}" for i in ultra)
              + f" (D≥{ULTRA_D:.0f}, P≥{ULTRA_P:.0%}) → 레벨 1")
    lethal = [i for i in range(N_SP) if d_eff[i] >= LETHAL_D and post[i] >= SAFETY_P]
    if lethal:
        force(2, "위음성 방지 규칙: 맹독성 " + ", ".join(f"{sp_label(i)} {post[i]:.0%}" for i in lethal)
              + f" (D≥{LETHAL_D:.0f}, P≥{SAFETY_P:.0%}) → 최소 레벨 2")
    p_snake_group = float(sum(post[IDX[k]] for k in SNAKE_KEYS))
    if not lethal and p_snake_group >= SAFETY_P:
        force(2, f"위음성 방지 규칙(독사류 합산): 살모사·까치살모사·유혈목이 합계 {p_snake_group:.0%} ≥ {SAFETY_P:.0%} → 최소 레벨 2")
    if "allergy" in q3.get("vuln", []) and (post[IDX["hornet"]] + post[IDX["nomura"]]) >= SAFETY_P:
        force(2, "아나필락시스 병력 + 벌·해파리 가능성 ≥ 15% → 최소 레벨 2")
    if post[IDX["tick"]] >= SAFETY_P and ({"fever", "gi"} & set(q3.get("systemic", []))):
        force(2, "SFTS 의심: 진드기 가능성 ≥ 15% + 발열·소화기 증상 → 최소 레벨 2")
    if part in (0, 1) and sum(post[IDX[k]] for k in ("hornet", "nomura", "cheonnam", "hwansam", "ot")) >= 0.30:
        force(3, "기도 인접 부위(얼굴·목·입안) + 부종성 원인 ≥ 30% → 최소 레벨 3")
    # 상처 단독 사진 예외 규칙 (후아독사·건성교상 대비): 유혈목이는 독니가 입 안쪽에 있어 앞니 자국이 안 남고,
    # 독사도 빗맞으면 자국이 1개만 남을 수 있다 → 상처 모양만으로 무독성 단정 불가
    if snake_ctx and snake_ctx.get("trigger"):
        force(2, "상처 사진만 있음 + 이 장소·계절에 독사 서식(지수 "
              f"{snake_ctx['habitat_index']:.2f}) + 독사 가능성 {snake_ctx['p_snake']:.0%} → "
              "상처 모양만으로 무독성 단정 불가, 최소 레벨 2(응급실 관찰)")
    # 목록 밖 생물·식물: 원인을 단정하지 않고 증상으로 판단
    if unknown_ctx and unknown_ctx.get("unknown"):
        systemic = bool(q3.get("systemic"))
        if sev_v >= 3 and (v >= 1.3 or systemic):
            force(2, "목록에 없는 생물·식물 + 심한 증상과 빠른 확산·온몸 증상 → 최소 레벨 2")
        elif sev_v >= 2 or systemic or (q3.get("count") or 0) >= 1:
            force(3, "목록에 없는 생물·식물(원인 미확인) + 증상 있음 → 최소 레벨 3 (당일 진료)")
    if post.max() < 0.40 and lvl == 4:
        force(3, f"불확실성 가드: 최상위 후보 확률 {post.max():.0%} < 40% → 자가 처치 대신 레벨 3")

    return dict(R=r, epd=epd, S=s_local, S_parts=dict(증상강도=sev_v, 발진면적=area_term, 전신증상=sys_term, 다발성=cnt_term),
                M=m, V=v, V_src=v_src, H=h, H_parts=h_parts, d_eff=d_eff, contrib=contrib,
                level_math=lvl_math, level=lvl, rules=rules)


# ════════════════════════════════════════════════════════════════════════
# 7. 전체 추론 파이프라인 (매 실행마다 재계산 — 결정적)
# ════════════════════════════════════════════════════════════════════════
MOD_LABEL = {"organism": "① 가해 생물 사진", "plant": "② 식물 사진", "skin": "③ 피부 상처 사진"}


def run_pipeline(Dd: dict, cfg: dict) -> dict:
    prior, eco, tf, t_loc, prior_df = compute_prior(Dd["lat"], Dd["lon"], Dd["alt"], Dd["month"], Dd["micro"])
    stages = [("사전확률(생태계·계절)", prior.copy())]
    p = prior.copy()
    for mod in ("organism", "plant", "skin"):
        ev = Dd["ev"].get(mod)
        if ev:
            p = normalize(p * np.power(np.asarray(ev["L"]), cfg["tau"]))
            stages.append((f"+{MOD_LABEL[mod]}", p.copy()))
    rf_yes = [k for k in RF_KEYS if Dd["rf"].get(k) is True]
    for k in rf_yes:
        p = normalize(p * robust(red_flag_likelihood(k), cfg["eps"], 2))
        stages.append((f"+위험 신호({k})", p.copy()))
    def _ident(ev):
        return bool(ev) and not ev.get("unknown")
    has_ident = _ident(Dd["ev"].get("organism")) or _ident(Dd["ev"].get("plant"))
    photo_unknown = any((Dd["ev"].get(m) or {}).get("unknown") for m in ("organism", "plant"))
    need_wound = (not has_ident) and Dd.get("wound") is None
    if Dd.get("wound") is not None:
        p = normalize(p * robust(table_column(WOUND_LIK, Dd["wound"]), cfg["eps"], len(WOUND_CARDS) + 1))
        stages.append(("+상처 모양 카드", p.copy()))

    q2_log, asked, q2_ans = [], set(), {}
    for qid, opt in Dd["q2"]:
        q = QMAP[qid]
        h_before = entropy_bits(p)
        if opt is not None:
            lm = robust(q.matrix(), cfg["eps"], len(q.options))
            p = normalize(p * lm[opt])
            stages.append((f"+Q2 {q.text[:10]}…", p.copy()))
        asked.add(qid)
        q2_ans[qid] = opt
        q2_log.append(dict(질문=q.text, 응답=q.options[opt] if opt is not None else "🤷 건너뜀",
                           H_전=h_before, H_후=entropy_bits(p)))
    p_q2 = p.copy()
    h_now = entropy_bits(p)
    next_q, ig_df = select_question(p, asked, cfg)
    stop_reason = None
    if len(asked) >= cfg["max_q"]:
        stop_reason = f"질문 {cfg['max_q']}개 완료"
    elif h_now < cfg["h_thr"]:
        stop_reason = f"H = {h_now:.2f} bit < 임계값 {cfg['h_thr']:.2f} bit (충분히 확실)"
    elif p.max() >= 0.85:
        stop_reason = f"최상위 후보 확률 {p.max():.0%} ≥ 85%"
    elif next_q is None or ig_df.iloc[0]["IG_상위후보"] < 0.05:
        stop_reason = "남은 질문의 정보이득이 미미함 (< 0.05 bit)"
    if stop_reason:
        next_q = None

    q3 = Dd["q3"]
    if q3.get("part") is not None:
        p = normalize(p * robust(table_column(PART_LIK, q3["part"]), cfg["eps"], len(BODY_PARTS)))
        stages.append(("+Q3 다친 부위", p.copy()))
    if q3.get("time") is not None:
        p = normalize(p * robust(table_column(TIME_LIK, q3["time"]), cfg["eps"], len(TIME_OPTS)))
        stages.append(("+Q3 경과 시간", p.copy()))

    skin_feats = Dd["ev"].get("skin", {}).get("feats") if Dd["ev"].get("skin") else None
    # 상처 단독 사진 예외 규칙의 근거: 이 장소·계절의 독사 서식 지수 = max_뱀 (서식혼합 × 계절 × 기온보정)
    snakes = [IDX[k] for k in SNAKE_KEYS]
    hab_idx = float(max(prior_df.iloc[i]["서식혼합"] * prior_df.iloc[i]["계절"] * prior_df.iloc[i]["기온보정"] for i in snakes))
    nonsnake_seen = q2_ans.get("seen") in (1, 2, 3, 4, 5, 7) or q2_ans.get("mech") in (1, 2, 4, 5)
    unknown_ctx = dict(unknown=bool(photo_unknown or q2_ans.get("seen") == 7), photo=bool(photo_unknown))
    p_snake = float(sum(p[i] for i in snakes))
    # 물린 상처가 아닌 패턴은 제외: 점 없는 줄 모양 피부염(화상벌레·옻·해파리) 또는 '긁힌 물집 줄'·'벌레 박힘' 카드
    linear_pattern = bool(skin_feats is not None and skin_feats["n_linear"] >= 1
                          and skin_feats["n_small_dots"] == 0 and skin_feats["n_big_dots"] == 0)
    nonbite_card = Dd.get("wound") in (2, 3)
    snake_ctx = dict(habitat_index=hab_idx, p_snake=p_snake, linear_pattern=linear_pattern, nonbite_card=nonbite_card,
                     trigger=bool(skin_feats is not None and not has_ident and not nonsnake_seen and not linear_pattern
                                  and not nonbite_card and hab_idx >= SNAKE_HAB_MIN and p_snake >= SNAKE_P_MIN))
    tri = compute_triage(p, BASE_D, q3, Dd.get("spread"), q2_ans, skin_feats,
                         [RF[k]["text"][:16] + "…" for k in rf_yes], snake_ctx, unknown_ctx)
    npn, e_utm, n_utm = national_point_number(Dd["lat"], Dd["lon"])
    return dict(prior=prior, eco=eco, tf=tf, t_loc=t_loc, prior_df=prior_df, stages=stages, post=p, p_q2=p_q2,
                h_now=h_now, next_q=next_q, ig_df=ig_df, stop_reason=stop_reason, q2_log=q2_log, q2_ans=q2_ans,
                rf_yes=rf_yes, tri=tri, npn=npn, e_utm=e_utm, n_utm=n_utm, need_wound=need_wound,
                has_ident=has_ident, snake_ctx=snake_ctx, unknown_ctx=unknown_ctx)


# ════════════════════════════════════════════════════════════════════════
# 8. Streamlit UI
# ════════════════════════════════════════════════════════════════════════
def default_data() -> dict:
    today = datetime.now()
    return dict(step=1, preset=GPS_PRESET, lat=DEFAULT_LOC[0], lon=DEFAULT_LOC[1], alt=DEFAULT_LOC[2], month=today.month,
                day=today.day, micro=[], loc_src="none", gps=None, gps_req=1, ev={}, images={}, srcid={}, spread=None,
                spread_imgs=None, wound=None, last_infer=None, rf={}, q2=[],
                q3=dict(part=None, time=None, sev=None, count=0, systemic=[], vuln=[]))


def DD() -> dict:
    if "D" not in st.session_state:
        st.session_state.D = default_data()
    return st.session_state.D


def wkey(name: str, default=None) -> str:
    """위젯 상태가 단계 이동 중 사라지지 않도록 영구 저장소(D)에서 초기화."""
    wk = f"w_{name}"
    if wk not in st.session_state:
        st.session_state[wk] = DD().get(name, default)
    return wk


def inject_css():
    st.markdown("""
    <style>
      .block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 860px;}
      div.stButton > button {min-height: 3.1rem; font-size: 1.02rem; border-radius: 14px; font-weight: 600;}
      button[data-testid="stBaseButton-primary"] {background-color: #1565C0 !important; border-color: #1565C0 !important; color: #FFFFFF !important;}
      button[data-testid="stBaseButton-primary"]:hover {background-color: #0D47A1 !important; border-color: #0D47A1 !important;}
      button[data-testid="stBaseButton-primary"]:disabled {opacity: .45;}
      a[data-testid="stBaseLinkButton-primary"] {background-color: #C62828 !important; border-color: #C62828 !important; color: #FFFFFF !important;}
      div[data-testid="stLinkButton"] > a {min-height: 3.1rem; font-size: 1.05rem; border-radius: 14px; font-weight: 700;}
      .npn-box {text-align:center; padding: 14px 8px; border-radius: 16px; border: 2px dashed rgba(128,128,128,.5);}
      .npn-code {font-size: clamp(1.6rem, 8.5vw, 2.6rem); font-weight: 900; letter-spacing: 2px; white-space: nowrap; font-family: ui-monospace, Menlo, monospace;}
      .muted {opacity: .75; font-size: .9rem;}
      .taboo {background: rgba(198,40,40,.10); border-left: 5px solid #C62828; padding: 10px 14px; border-radius: 10px; margin: 6px 0;}
      /* 레벨 1 초대형 전송 버튼 */
      .st-key-e119_send button {min-height: 5.4rem !important; font-size: 1.3rem !important; font-weight: 900 !important;
        background: #B71C1C !important; border: 4px solid #FFEB3B !important; color: #FFFFFF !important;
        animation: e119pulse 1.2s infinite;}
      .st-key-e119_send button p {font-size: 1.28rem !important; font-weight: 900 !important; line-height: 1.35 !important;}
      @keyframes e119pulse {0% {box-shadow: 0 0 0 0 rgba(255,235,59,.9);} 70% {box-shadow: 0 0 0 14px rgba(255,235,59,0);} 100% {box-shadow: 0 0 0 0 rgba(255,235,59,0);}}
      .offline-badge {background: #0B3D2E; color: #E8F5E9; border-radius: 12px; padding: 8px 12px; margin: 0 0 10px 0; font-size: .82rem; line-height: 1.5;}
      .offline-badge .on {color: #69F0AE; font-weight: 900; letter-spacing: .5px;}
      .thumb-guide {display: flex; gap: 10px; align-items: center; background: rgba(255,193,7,.14); border: 2px dashed #FFB300;
        border-radius: 12px; padding: 10px 12px; margin: 6px 0 10px 0; font-size: .92rem;}
      .thumb-guide .big {font-size: 2rem; line-height: 1;}
      /* Streamlit 기본 영어 UI: Deploy 버튼·메뉴·실행 표시·요소 툴바·입력 안내 숨김 */
      [data-testid="stAppDeployButton"], [data-testid="stMainMenu"], [data-testid="stStatusWidget"],
      [data-testid="stElementToolbar"], [data-testid="InputInstructions"] {display: none !important;}
      /* 파일 업로더 문구 한글화 */
      [data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p {font-size: 0 !important;}
      [data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p::after {content: "사진 올리기"; font-size: .95rem;}
      [data-testid="stFileUploaderDropzoneInstructions"] span {font-size: 0 !important;}
      [data-testid="stFileUploaderDropzoneInstructions"] span::after {content: "파일당 최대 200MB · JPG, PNG, WEBP, BMP"; font-size: .85rem;}
    </style>
    """, unsafe_allow_html=True)
    # 페이지 언어를 한국어로 지정 (브라우저 자동 번역 제안 방지)
    st.html("<script>document.documentElement.lang = 'ko';</script>", unsafe_allow_javascript=True)


def stepbar(step: int):
    labels = ["1단계 · 위치·사진", "2단계 · 초간단 확인", "3단계 · 위급도·구조 신호"]
    html = '<div style="display:flex;gap:6px;margin:4px 0 14px 0">'
    for i, lab in enumerate(labels, 1):
        if i < step:
            bg, fg, mark = "#2E7D32", "#FFFFFF", "✓ "
        elif i == step:
            bg, fg, mark = "#1565C0", "#FFFFFF", "● "
        else:
            bg, fg, mark = "rgba(128,128,128,.18)", "inherit", ""
        html += (f'<div style="flex:1;background:{bg};color:{fg};padding:9px 4px;border-radius:10px;'
                 f'text-align:center;font-size:.80rem;font-weight:700;line-height:1.25">{mark}{lab}</div>')
    st.markdown(html + "</div>", unsafe_allow_html=True)


def banner(level: int, sub: str = ""):
    L = LEVELS[level]
    st.markdown(
        f'<div style="background:{L["color"]};color:{L["fg"]};border-radius:18px;padding:18px 20px;margin:6px 0 12px 0;">'
        f'<div style="font-size:.92rem;opacity:.9">위급도 판정 · {L["tag"]}</div>'
        f'<div style="font-size:1.9rem;font-weight:900;line-height:1.2">{L["emoji"]} {L["name"]}</div>'
        f'<div style="font-size:1.15rem;font-weight:700;margin-top:6px">{L["action"]}</div>'
        f'<div style="font-size:.9rem;margin-top:6px;opacity:.92">{sub}</div></div>',
        unsafe_allow_html=True)


def set_step(n: int):
    DD()["step"] = n


def nav_buttons(prev_step=None, next_step=None, next_label="다음 →", next_disabled=False, key=""):
    c1, c2 = st.columns(2)
    if prev_step:
        c1.button("← 이전", key=f"prev_{key}", on_click=set_step, args=(prev_step,), width="stretch")
    if next_step:
        c2.button(next_label, key=f"next_{key}", on_click=set_step, args=(next_step,), type="primary",
                  width="stretch", disabled=next_disabled)


def choice_grid(options, current, on_pick, key_prefix, cols=2):
    for start in range(0, len(options), cols):
        cs = st.columns(cols)
        for j in range(cols):
            i = start + j
            if i >= len(options):
                break
            cs[j].button(options[i], key=f"{key_prefix}_{i}", on_click=on_pick, args=(i,),
                         type="primary" if current == i else "secondary", width="stretch")


def posterior_chart(p: np.ndarray, top: int | None = None, height_per=26):
    df = pd.DataFrame({
        "종": [sp_label(i) for i in range(N_SP)], "확률": p,
        "구분": ["맹독성 (D≥8)" if SPECIES[i].D >= LETHAL_D else "일반" for i in range(N_SP)],
        "D": BASE_D, "독성 기전": [s.mechanism for s in SPECIES],
    }).sort_values("확률", ascending=False)
    if top:
        df = df.head(top)
    df["라벨"] = df["확률"].map(lambda v: f"{v * 100:.1f}%")
    base = alt.Chart(df).encode(
        y=alt.Y("종:N", sort=list(df["종"]), title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X("확률:Q", axis=alt.Axis(format="%", grid=True, tickCount=5), scale=alt.Scale(domain=[0, 1]), title=None),
        tooltip=["종", alt.Tooltip("확률:Q", format=".1%"), "D", "독성 기전"],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height=16).encode(
        color=alt.Color("구분:N", scale=alt.Scale(domain=["맹독성 (D≥8)", "일반"], range=[COL_LETHAL, COL_GENERAL]),
                        legend=alt.Legend(orient="top", title=None)))
    text = base.mark_text(align="left", dx=4, fontSize=12).encode(text="라벨:N")
    return (bars + text).properties(height=alt.Step(height_per))


def evidence_table(lik: np.ndarray, top: int = 4) -> pd.DataFrame:
    idx = np.argsort(lik)[::-1][:top]
    return pd.DataFrame({"종": [sp_label(i) for i in idx], "상대 우도 P(증거|종)": [f"{lik[i]:.3f}" for i in idx]})


def on_preset():
    name = st.session_state["w_preset"]
    Dd = DD()
    Dd["preset"] = name
    p = PRESETS[name]
    if p == "gps":                        # 내 위치로 돌아가기 → GPS 다시 요청, 날짜는 오늘
        Dd["gps_req"] = Dd.get("gps_req", 1) + 1
        today = datetime.now()
        Dd["month"], Dd["day"] = today.month, today.day
        st.session_state["w_month"] = today.month
        if Dd.get("gps") and not Dd["gps"].get("error"):
            g = Dd["gps"]
            for k, v in (("lat", g["lat"]), ("lon", g["lon"]), ("alt", g["alt_used"])):
                Dd[k] = v
                st.session_state[f"w_{k}"] = v
            Dd["loc_src"] = "gps"
        return
    if p is None:
        Dd["loc_src"] = "manual"
        return
    for k in ("lat", "lon", "alt", "month", "micro"):
        val = float(p[k]) if k == "alt" else (list(p[k]) if k == "micro" else p[k])
        Dd[k] = val
        st.session_state[f"w_{k}"] = val
    Dd["loc_src"] = "preset"


def mark_manual():
    DD()["loc_src"] = "manual"


# ── 휴대폰 GPS·날짜 자동 입력 (브라우저 Geolocation API → Streamlit 양방향 컴포넌트) ───────────────
# GPS는 위성 신호만으로 동작하므로 비행기 모드에서도 위치를 잡을 수 있다(기기에 GPS 칩이 있을 때).
GEO_CSS = """
.geo-btn {width:100%; min-height:2.8rem; border-radius:12px; border:1px solid rgba(128,128,128,.45);
  background:transparent; color:inherit; font-size:.95rem; font-weight:700; cursor:pointer;}
.geo-msg {font-size:.85rem; opacity:.8; margin-top:4px; text-align:center;}
"""
GEO_JS = """
export default function(component) {
  const { data, setTriggerValue, parentElement } = component;
  let box = parentElement.querySelector('.geo-box');
  if (!box) { box = document.createElement('div'); box.className = 'geo-box'; parentElement.appendChild(box); }
  box.innerHTML = '';
  const btn = document.createElement('button'); btn.className = 'geo-btn'; btn.textContent = '📡 GPS로 내 위치·고도 다시 받기';
  const msg = document.createElement('div'); msg.className = 'geo-msg';
  box.appendChild(btn); box.appendChild(msg);
  const now = new Date();
  const dateInfo = {y: now.getFullYear(), m: now.getMonth() + 1, d: now.getDate()};
  function locate() {
    if (!('geolocation' in navigator)) { setTriggerValue('fix', Object.assign({error: 0, msg: 'unsupported'}, dateInfo)); return; }
    msg.textContent = '📡 위치를 확인하는 중… (처음엔 위치 권한 허용 창이 떠요)';
    navigator.geolocation.getCurrentPosition(function(p) {
      const c = p.coords;
      msg.textContent = '';
      setTriggerValue('fix', Object.assign({lat: c.latitude, lon: c.longitude, alt: c.altitude, acc: c.accuracy,
                                            altAcc: c.altitudeAccuracy, ts: p.timestamp}, dateInfo));
    }, function(e) {
      msg.textContent = '';
      setTriggerValue('fix', Object.assign({error: e.code, msg: e.message || ''}, dateInfo));
    }, {enableHighAccuracy: true, timeout: 20000, maximumAge: 30000});
  }
  btn.onclick = locate;
  if (data && data.auto && window.__venomGeoReq !== data.req) { window.__venomGeoReq = data.req; locate(); }
}
"""


@st.cache_resource(show_spinner=False)
def geo_component():
    return st.components.v2.component("venom_geolocate", css=GEO_CSS, js=GEO_JS)


def apply_gps_fix(fix: dict):
    """GPS 결과를 위치·고도·날짜에 반영 (위젯 생성 전에 호출)."""
    Dd = DD()
    if fix.get("m"):
        Dd["month"], Dd["day"] = int(fix["m"]), int(fix.get("d") or Dd.get("day") or 1)
        st.session_state["w_month"] = Dd["month"]
    if fix.get("error") is not None and fix.get("lat") is None:
        Dd["gps"] = dict(error=int(fix["error"]), msg=str(fix.get("msg", ""))[:120])
        return
    lat, lon = float(fix["lat"]), float(fix["lon"])
    alt = fix.get("alt")
    alt_ok = alt is not None
    alt_used = float(alt) if alt_ok else float(Dd.get("alt", 0.0))
    Dd["gps"] = dict(lat=lat, lon=lon, alt=alt, alt_ok=alt_ok, alt_used=alt_used, acc=fix.get("acc"),
                     alt_acc=fix.get("altAcc"), ts=fix.get("ts"))
    if Dd["preset"] == GPS_PRESET:
        for k, v in (("lat", lat), ("lon", lon), ("alt", alt_used)):
            Dd[k] = v
            st.session_state[f"w_{k}"] = v
        Dd["loc_src"] = "gps"


def store_image_evidence(mod: str, rgb: np.ndarray, source: str, cfg: dict):
    """눈(Vision) 단계: 신경망 트랙 + OpenCV 트랙의 시각 우도를 기하 평균으로 융합해 저장 (의료 판단 없음)."""
    Dd = DD()
    engine = get_engine()
    t0 = time.perf_counter()
    if mod == "skin":
        feats, mask, purple, small, big, seg = lesion_features(rgb, cfg["sens"])
        cv_lik = skin_likelihood(feats)
        over = make_overlay(rgb, mask, purple, small, big, feats)
        extra = dict(feats=feats, seg=seg)
        Dd["images"][mod] = dict(rgb=rgb, overlay=over)
    else:
        cv_lik, sims, cv_ood = appearance_likelihood(rgb, mod)
        extra = dict(sims=sims)
        Dd["images"][mod] = dict(rgb=rgb)
    nn_lik, used, probs, nn_ood = engine.neural(rgb, mod, cfg["engine"])
    if nn_lik is not None:
        w = NN_WEIGHT[mod]
        lik = np.power(nn_lik, w) * np.power(cv_lik, 1 - w)
    else:
        w, lik = 0.0, cv_lik
    lik = np.maximum(lik / lik.max(), 1e-4)
    ood = None
    if mod != "skin":
        ood = nn_ood if nn_ood is not None else cv_ood
        if ood and ood.get("unknown"):
            # 목록 밖 생물·식물: 비슷한 종으로 단정하지 않고 원인 확률에 반영하지 않음 → 증상으로 판단
            extra["fused_L"] = lik.tolist()
            lik = np.ones(N_SP)
    ms = (time.perf_counter() - t0) * 1000
    Dd["ev"][mod] = dict(L=lik.tolist(), source=source, engine=used, ms=ms, w=w, cv_L=cv_lik.tolist(),
                         nn_L=None if nn_lik is None else nn_lik.tolist(), probs=probs,
                         unknown=bool(ood and ood.get("unknown")), ood=ood, **extra)
    Dd["last_infer"] = dict(ms=ms, engine=used)


def clear_evidence(mod: str):
    Dd = DD()
    Dd["ev"].pop(mod, None)
    Dd["images"].pop(mod, None)
    Dd["srcid"].pop(mod, None)


def answer_rf(key: str, val: bool):
    Dd = DD()
    Dd["rf"][key] = val
    if val:
        Dd["step"] = 3


def all_rf_no():
    DD()["rf"] = {k: False for k in RF_KEYS}


def answer_q2(qid: str, opt):
    DD()["q2"].append((qid, opt))


def reset_q2():
    DD()["q2"] = []
    DD()["wound"] = None


def set_wound(i: int):
    DD()["wound"] = i


def set_q3(field: str, i: int):
    DD()["q3"][field] = i


UNKNOWN_FIRST_AID = (
    "다친 곳을 흐르는 물과 비누로 씻고, 차가운 찜질을 하세요.",
    "반지·시계처럼 조이는 것은 붓기 전에 빼세요.",
    "다친 부위를 움직이지 말고 편하게 쉬세요.",
    "30분 이상 숨쉬기·어지러움·온몸 두드러기가 생기는지 지켜보세요. 생기면 바로 119.",
    "원인이 된 생물·식물의 사진을 찍어 두면 병원에서 큰 도움이 돼요 (잡거나 만지지는 마세요).",
)
UNKNOWN_TABOO = ("상처를 째거나 입으로 빨기", "꽉 묶기", "긁거나 문지르기", "확인되지 않은 민간요법")


MAP_POLYGONS = [COAST_MAINLAND + [(38.30, 127.80), (38.25, 127.20), (37.95, 126.68)], COAST_JEJU]
TIME_PLAIN = ["15분 이내", "15분~1시간", "1~6시간", "6~24시간", "1일 이상"]
SYSTEMIC_SMS = {"fever": "38도 이상 발열", "gi": "구토·설사", "ache": "심한 두통·근육통"}


def nearest_center(lat: float, lon: float):
    name, clat, clon, _ = min(CITIES, key=lambda c: haversine_km(lat, lon, c[1], c[2]))
    return (f"{name}권 응급의료센터", clat, clon, haversine_km(lat, lon, clat, clon))


def build_119_ctx(Dd: dict, res: dict, level: int) -> dict:
    """119 신고 전문에 들어갈 정보를 모은다 (emergency_119 모듈 입력)."""
    post = res["post"]
    q3 = Dd["q3"]
    causes = []
    for i in list(np.argsort(post)[::-1][:3]):
        s_ = SPECIES[i]
        causes.append(dict(key=s_.key, name=s_.name.split("(")[0].split(" ")[0], prob=float(post[i]),
                           mech=e119.MECH_SHORT.get(s_.mech_class, ""), contact=s_.contact.split("(")[0].split("·")[0]))
    symptoms = [RF[k]["sms"] for k in res["rf_yes"]] + [SYSTEMIC_SMS[k] for k in q3.get("systemic", [])]
    if q3.get("sev") == 3:
        symptoms.append("심한 통증·부기")
    if Dd.get("spread") and Dd["spread"]["g"] >= 4:
        symptoms.append(f"부기 빠르게 확산({Dd['spread']['g']:.0f}%/분)")
    vuln = q3.get("vuln", [])
    profile = ["7세 미만 소아" if "child" in vuln else ("65세 이상 고령" if "elder" in vuln else "성인")]
    profile += [t for k, t in (("allergy", "벌·약 알레르기 있음"), ("chronic", "심장·폐 지병"), ("pregnant", "임신 중"),
                               ("anticoag", "항응고제 복용")) if k in vuln]
    t = q3.get("time")
    center = nearest_center(Dd["lat"], Dd["lon"])
    return dict(npn=res["npn"], lat=Dd["lat"], lon=Dd["lon"], alt=Dd["alt"], level=level,
                level_name=LEVELS[level]["name"].split("·")[1].strip(), causes=causes, symptoms=symptoms,
                symptoms_plain=[x.split("(")[0] for x in symptoms], profile=profile,
                elapsed=TIME_PLAIN[t] if t is not None else "시간 확인 안 됨",
                elapsed_short=TIME_PLAIN[t].replace(" ", "") if t is not None else "",
                part=BODY_PARTS[q3["part"]][0][2:].strip() if q3.get("part") is not None else "확인 안 됨",
                eco_key=res["eco"]["dominant"], center_name=center[0], center=center, now=datetime.now())


def undo_rf(key: str):
    Dd = DD()
    Dd["rf"][key] = None
    Dd["step"] = 2


def reset_all():
    for k in list(st.session_state.keys()):
        if k != "judge":
            del st.session_state[k]


def radio_persist(label, options, name, **kw):
    """단계 이동·모드 전환 후에도 선택이 유지되는 라디오 (옵션 목록이 바뀌면 첫 항목으로)."""
    wk = f"w_{name}"
    if st.session_state.get(wk) not in options:
        st.session_state[wk] = DD().get(name) if DD().get(name) in options else options[0]
    val = st.radio(label, options, key=wk, **kw)
    DD()[name] = val
    return val


def show_candidates(p: np.ndarray, k: int = 3):
    for i in np.argsort(p)[::-1][:k]:
        st.progress(float(p[i]), text=f"{sp_label(i)} · {p[i]:.0%}")


# ── 사이드바: 심사위원 모드 + 파라미터 ─────────────────────────────────────────
def sidebar() -> dict:
    with st.sidebar:
        st.markdown("### 🔬 심사위원 모드")
        judge = st.toggle("알고리즘 계산 과정 보기", key="judge")
        st.caption("켜면 생태계 사전확률·베이즈 사후확률·섀넌 엔트로피·위급도 수식 등 계산 과정이 화면에 함께 표시됩니다.")
        engine = get_engine()
        with st.expander("🧠 오프라인 비전 엔진"):
            opts = [ENG_AUTO] + engine.available() + [ENG_CV]
            eng_sel = st.selectbox("사용할 엔진", opts, format_func=lambda e: ENGINE_LABEL[e], key="engine_sel")
            for e in (ENG_CLIP8, ENG_CLIP32, ENG_TFL, ENG_CV):
                stt = engine.status.get(e, {})
                mark = "🟢" if stt.get("ok") else "⚪"
                extra = f" · {stt['size_mb']:.1f}MB" if stt.get("size_mb") else ""
                st.caption(f"{mark} {ENGINE_LABEL[e]}{extra} — {stt.get('msg', '')}")
            st.caption(f"모델 폴더: {MODEL_DIR}")
        with st.expander("⚙️ 알고리즘 파라미터"):
            tau = st.slider("이미지 우도 지수 τ (L^τ, 과신 억제)", 0.2, 1.5, 0.7, 0.05)
            eps = st.slider("응답 오류율 ε", 0.0, 0.3, 0.08, 0.01)
            h_thr = st.slider("질문 생성 엔트로피 임계값 H* (bit)", 0.3, 3.0, 1.5, 0.1)
            topk = st.slider("정보이득 계산 상위 후보 수 k", 2, 4, 3)
            max_q = st.slider("최대 질문 수", 1, 5, 3)
            sens = st.slider("홍반 검출 민감도", 0.6, 1.6, 1.0, 0.05)
            st.markdown(f"**안전 규칙 (고정)**  \n맹독성(D≥{LETHAL_D:.0f}) 사후확률 ≥ {SAFETY_P:.0%} → 최소 레벨 2  \n"
                        f"초맹독(D≥{ULTRA_D:.0f}) ≥ {ULTRA_P:.0%} → 레벨 1  \n"
                        f"상처 사진만 + 독사 서식지·계절 + 독사 ≥ {SNAKE_P_MIN:.0%} → 최소 레벨 2")
        st.button("🔄 처음부터 다시", on_click=reset_all, width="stretch", key="reset_side")
        st.caption(DISCLAIMER)
    return dict(tau=tau, eps=eps, h_thr=h_thr, topk=topk, max_q=max_q, sens=sens, judge=judge, engine=eng_sel)


# ── 1단계: 위치 · 사진 ───────────────────────────────────────────────────────
def render_location(cfg: dict):
    Dd = DD()
    with st.container(border=True):
        st.markdown("#### 📍 지금 있는 곳")
        need = Dd["preset"] == GPS_PRESET and (Dd.get("gps") is None or Dd.get("gps_req", 1) != Dd.get("gps_done"))
        res = geo_component()(key="geo", data={"auto": bool(need), "req": Dd.get("gps_req", 1)},
                              on_fix_change=lambda: None)
        fix = getattr(res, "fix", None) if res is not None else None
        if fix:
            apply_gps_fix(dict(fix))
            Dd["gps_done"] = Dd.get("gps_req", 1)
        g = Dd.get("gps")
        src = Dd.get("loc_src")
        if src == "gps" and g:
            alt_txt = (f"고도 {g['alt']:.0f}m (휴대폰 GPS 측정)" if g["alt_ok"]
                       else "고도는 이 기기에서 측정되지 않아 아래 값으로 계산해요")
            st.success(f"📡 GPS로 위치를 확인했어요 · 정확도 ±{(g.get('acc') or 0):.0f}m · {alt_txt}")
        elif src == "preset":
            st.info(f"🧪 체험용 예시 장소로 보고 있어요: {Dd['preset']}")
        elif src == "manual":
            st.info("✍️ 직접 입력한 위치로 보고 있어요.")
        elif g and g.get("error") is not None:
            why = ("위치 권한이 꺼져 있거나 보안 연결(https·localhost)이 아니에요" if g["error"] == 1
                   else "위치 신호를 잡지 못했어요 (GPS가 없는 노트북은 인터넷 없이 위치를 못 찾을 수 있어요)")
            st.warning(f"📡 {why}. 아래 '위치 고치기'에서 장소를 골라 주세요.")
        else:
            st.caption("📡 휴대폰 GPS로 위치를 확인하는 중이에요… 확인 전에는 기본 위치(서울)로 계산해요.")
        seasonal = " (체험용 계절)" if src == "preset" else " (기기 날짜 자동)"
        day_txt = f" {Dd['day']}일" if src != "preset" and Dd.get("day") else ""
        st.markdown(f"📅 **{Dd['month']}월{day_txt}**{seasonal}")
        with st.expander("✍️ 위치 고치기 · 체험용 예시 장소", expanded=(src == "manual")):
            st.selectbox("장소", PRESET_NAMES, key=wkey("preset"), on_change=on_preset)
            c1, c2 = st.columns(2)
            Dd["lat"] = c1.number_input("위도 (°N)", 33.0, 38.7, step=0.0001, format="%.5f", key=wkey("lat"), on_change=mark_manual)
            Dd["lon"] = c2.number_input("경도 (°E)", 124.5, 131.0, step=0.0001, format="%.5f", key=wkey("lon"), on_change=mark_manual)
            c3, c4 = st.columns(2)
            Dd["alt"] = c3.number_input("해발고도 (m)", -10.0, 2000.0, step=10.0, key=wkey("alt"), on_change=mark_manual)
            Dd["month"] = c4.selectbox("월", list(range(1, 13)), format_func=lambda m: f"{m}월", key=wkey("month"))
        Dd["micro"] = st.pills("주변에 무엇이 있었나요? (해당하는 것 모두)", list(MICRO.keys()), selection_mode="multi",
                               format_func=lambda k: MICRO[k]["label"], key=wkey("micro")) or []
        eco = ecosystem_membership(Dd["lat"], Dd["lon"], Dd["alt"], Dd["micro"])
        st.markdown(f"➡️ **{ECO_LABEL[eco['dominant']]}** 지역 · 해발 {Dd['alt']:.0f}m · **{Dd['month']}월**로 판단했어요.")
        if cfg["judge"]:
            tf, t_loc = thermal_factor(Dd["month"], Dd["lat"], Dd["alt"])
            npn, _, _ = national_point_number(Dd["lat"], Dd["lon"])
            cols = st.columns(4)
            for c, e in zip(cols, ECOS):
                c.progress(float(eco["w"][e]), text=f"{ECO_LABEL[e]} {eco['w'][e]:.0%}")
            st.caption(f"P(e|위치) 퍼지 소속도 · 추정 기온 {t_loc:.1f}°C · 변온동물 활동 보정 ×{tf:.2f} · "
                       f"국가지점번호 {npn or '범위 밖'} · 위치 출처 {src}")


SRC_UP, SRC_SMP, SRC_FEAT = "📤 사진 올리기", "🧪 예시 사진으로 체험", "🔘 사진 없이 모습 고르기"


def skin_findings(f: dict) -> list:
    if f["area_ratio"] < 0.003:
        return ["붉게 변한 곳이 거의 보이지 않아요."]
    out = [f"붉게 변한 부위가 사진의 약 {f['area_ratio'] * 100:.0f}%예요."]
    if f["n_small_dots"] >= 2:
        out.append("물린 자국 같은 점이 2개 보여요.")
    elif f["n_small_dots"] == 1:
        out.append("가운데에 침이나 물린 자국 같은 점이 1개 보여요.")
    if f["n_big_dots"]:
        out.append("피부에 붙은 작은 벌레(진드기) 같은 점이 보여요.")
    if f["n_linear"]:
        out.append("줄(선) 모양으로 붉어진 곳이 보여요.")
    if f["purple_frac"] >= 0.05:
        out.append("멍처럼 보라색으로 변한 곳이 보여요.")
    return out


def render_change(mod: str, cfg: dict):
    """이 사진을 넣기 전·후의 의심 원인 변화 (베이즈 업데이트를 눈으로 확인)."""
    Dd = DD()
    after = run_pipeline(Dd, cfg)["p_q2"]
    before_D = dict(Dd)
    before_D["ev"] = {k: v for k, v in Dd["ev"].items() if k != mod}
    before = run_pipeline(before_D, cfg)["p_q2"]
    st.markdown("**📊 이 사진을 반영하니 의심 원인이 이렇게 바뀌었어요**")
    for i in np.argsort(after)[::-1][:3]:
        d = (after[i] - before[i]) * 100
        arrow = "▲" if d >= 0.5 else ("▼" if d <= -0.5 else "＝")
        st.progress(float(after[i]), text=f"{sp_label(i)} · {before[i]:.0%} → **{after[i]:.0%}** {arrow}{abs(d):.0f}")


def render_evidence(mod: str, cfg: dict):
    Dd = DD()
    ev = Dd["ev"].get(mod)
    if not ev:
        return
    img = Dd["images"].get(mod)
    lik = np.asarray(ev["L"])
    if mod == "skin":
        if img and cfg["judge"]:
            c1, c2 = st.columns(2)
            c1.image(img["rgb"], caption="입력 영상", width="stretch")
            c2.image(img["overlay"], caption="홍반 마스크(분홍) · 멍(보라) · 점(파랑/노랑)", width="stretch")
            f = ev["feats"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("발진 면적비", f"{f['area_ratio'] * 100:.1f}%")
            m2.metric("선형 병변", f"{f['n_linear']}개")
            m3.metric("독니·침 점", f"{f['n_small_dots']}개")
            m4.metric("보라 멍 비율", f"{f['purple_frac'] * 100:.0f}%")
        elif img:
            st.image(img["overlay"], caption="붉게 변한 부위를 분홍색으로 표시했어요", width="stretch")
        for t in skin_findings(ev["feats"]):
            st.markdown(f"- {t}")
    else:
        if img:
            st.image(img["rgb"], width="stretch")
        if ev.get("unknown"):
            st.info("🤔 목록에 있는 독성 생물·식물과 많이 달라 보여요. 비슷한 것으로 단정하지 않고, "
                    "다음 단계에서 증상으로 위급도를 판단할게요.")
            o = ev.get("ood") or {}
            if cfg["judge"] and o.get("top"):
                st.caption(f"개방형 판별({o.get('by')}): 가장 가까운 후보 {sp(o['top']).name} · "
                           + (f"목록 종 최고 {o['p_top']:.0%} · 목록 밖 {o['p_other']:.0%}" if "p_top" in o
                              else f"유사 점수 {o.get('score', 0):.2f} < 기준 {OOD_CV_MIN}"))
        else:
            own = ORGANISM_KEYS if mod == "organism" else PLANT_KEYS
            best = max(own, key=lambda k: lik[IDX[k]])
            st.markdown(f"➡️ 가장 비슷한 것: **{sp(best).icon} {sp(best).name}**")
    if not ev.get("unknown"):
        render_change(mod, cfg)
    if cfg["judge"]:
        st.caption(f"반영된 증거: {ev['source']} · 엔진: {ENGINE_LABEL.get(ev.get('engine'), '특징 선택')} · "
                   f"{ev.get('ms', 0):.0f}ms · 융합 L = L_nn^{ev.get('w', 0):.2f} · L_cv^{1 - ev.get('w', 0):.2f}")
        idx = np.argsort(lik)[::-1][:5]
        nn = np.asarray(ev["nn_L"]) if ev.get("nn_L") else None
        cv = np.asarray(ev["cv_L"]) if ev.get("cv_L") else None
        st.dataframe(pd.DataFrame({
            "종": [sp_label(i) for i in idx],
            "신경망 우도": [f"{nn[i]:.3f}" if nn is not None else "—" for i in idx],
            "OpenCV 우도": [f"{cv[i]:.3f}" if cv is not None else "—" for i in idx],
            "융합 우도": [f"{lik[i]:.3f}" for i in idx]}), hide_index=True, width="stretch")
    st.button("🗑️ 이 사진 정보 지우기", key=f"clr_{mod}", on_click=clear_evidence, args=(mod,))


THUMB_GUIDE = ('<div class="thumb-guide"><div class="big">👍</div><div>상처 옆에 <b>본인 엄지손가락 끝마디(약 2cm)</b>를 '
               '나란히 대고 찍으면 크기 측정이 정확해집니다.</div></div>')


def render_photo_tab(mod: str, cfg: dict):
    Dd = DD()
    opts = [SRC_UP, SRC_SMP] + ([] if mod == "skin" else [SRC_FEAT])
    src = radio_persist("입력 방법", opts, f"src_{mod}", horizontal=True, label_visibility="collapsed")
    if mod == "skin":
        st.markdown(THUMB_GUIDE, unsafe_allow_html=True)
    if src == SRC_UP:
        up = st.file_uploader("사진 선택 (휴대폰은 바로 촬영할 수 있어요)", type=["jpg", "jpeg", "png", "webp", "bmp"],
                              key=f"up_{mod}")
        if up is not None:
            fid = getattr(up, "file_id", None) or f"{up.name}-{up.size}"
            if Dd["srcid"].get(mod) != fid:
                try:
                    store_image_evidence(mod, bytes_to_rgb(up.getvalue()), f"업로드 사진 ({up.name})", cfg)
                    Dd["srcid"][mod] = fid
                except Exception:
                    st.error("사진을 읽지 못했어요. JPG나 PNG 사진으로 다시 올려 주세요.")
    elif src == SRC_SMP:
        if mod == "skin":
            sel = st.selectbox("예시", list(SKIN_KINDS.keys()), format_func=lambda k: SKIN_KINDS[k][0], key=f"smp_{mod}")
            if st.button("🧪 예시 사진 분석하기", key=f"smpbtn_{mod}", type="primary"):
                store_image_evidence(mod, synth_skin(sel, 0.0, seed=101), f"예시: {SKIN_KINDS[sel][0]}", cfg)
                Dd["srcid"][mod] = None
        else:
            keys = ORGANISM_KEYS if mod == "organism" else PLANT_KEYS
            sel = st.selectbox("예시", keys, format_func=lambda k: f"{sp(k).icon} {sp(k).name}", key=f"smp_{mod}")
            if st.button("🧪 예시 사진 분석하기", key=f"smpbtn_{mod}", type="primary"):
                store_image_evidence(mod, synth_organism(sel, seed=99), f"예시: {sp(sel).name}", cfg)
                Dd["srcid"][mod] = None
        st.caption("체험용으로 프로그램이 그린 예시 그림이에요. 실제 사진이 아닙니다.")
    else:
        table = ORG_FEATURES if mod == "organism" else PLANT_FEATURES
        chosen = st.pills("본 모습과 비슷한 것을 고르세요", list(table.keys()) + [UNKNOWN_FEATURE[mod]],
                          selection_mode="multi", key=f"feat_{mod}") or []
        if st.button("✅ 이 모습으로 적용", key=f"featbtn_{mod}", type="primary", disabled=not chosen):
            known = [c for c in chosen if c in table]
            if known:
                lik = feature_selection_likelihood(known, table, 0.03 if mod == "organism" else 0.04)
                Dd["ev"][mod] = dict(L=lik.tolist(), source="모습 선택: " + " / ".join(known), engine=None)
            else:
                Dd["ev"][mod] = dict(L=[1.0] * N_SP, source="모습 선택: 목록에 없는 생물·식물", engine=None,
                                     unknown=True, ood=dict(unknown=True, by="사용자 선택"))
            Dd["images"].pop(mod, None)
            Dd["srcid"][mod] = None
    render_evidence(mod, cfg)


SP_UP, SP_SMP, SP_SL = "📤 사진 2장 올리기", "🧪 예시로 체험", "🎚️ 슬라이더 시뮬레이션"


def spread_label(g: float) -> str:
    if g < 1.0:
        return "🟢 부기가 거의 퍼지지 않아요."
    if g < 4.0:
        return "🟡 부기가 천천히 퍼지고 있어요."
    return "🔴 부기가 빠르게 퍼지고 있어요. 독이 퍼지는 신호일 수 있어요."


def clear_spread():
    DD().update(spread=None, spread_imgs=None)


def spread_compare(im0: np.ndarray, im1: np.ndarray, sens: float):
    """전·후 홍반 마스크 비교: 처음 붉은 부위(분홍) · 새로 번진 부위(노랑)."""
    f0, m0, p0, s0, b0, _ = lesion_features(im0, sens)
    f1, m1, p1, s1, b1, _ = lesion_features(im1, sens)
    ov0 = make_overlay(im0, m0, p0, s0, b0, f0)
    ov1 = make_overlay(im1, m1, p1, s1, b1, f1)
    if m0.shape != m1.shape:
        m0 = cv2.resize(m0, (m1.shape[1], m1.shape[0]), interpolation=cv2.INTER_NEAREST)
    diff = im1.copy()
    old, new = m0 > 0, (m1 > 0) & (m0 == 0)
    diff[old] = (0.5 * diff[old] + 0.5 * np.array([255, 60, 120])).astype(np.uint8)
    diff[new] = (0.25 * diff[new] + 0.75 * np.array([255, 214, 0])).astype(np.uint8)
    return f0, f1, dict(im0=im0, im1=im1, ov0=ov0, ov1=ov1, diff=diff, new_ratio=float(new.mean()))


def render_spread(cfg: dict):
    Dd = DD()
    judge = cfg["judge"]
    with st.expander("📈 15분 뒤 다시 찍어 부기 퍼짐 확인하기 (선택)", expanded=bool(Dd.get("spread"))):
        st.caption("처음 사진과 15분쯤 뒤 사진을 같은 거리·각도에서 찍어 올리면, 붉은 부위가 얼마나 빨리 넓어지는지 계산해요.")
        st.markdown(THUMB_GUIDE, unsafe_allow_html=True)
        opts = [SP_UP, SP_SMP] + ([SP_SL] if judge else [])
        mode = radio_persist("방법", opts, "spread_mode", horizontal=True, label_visibility="collapsed")
        if judge:
            thumb_pct = st.slider("사진 속 엄지 끝마디 폭 (사진 가로 대비 %)", 5, 50, 20, key="thumb_pct",
                                  help="엄지 끝마디 ≈ 2cm 기준 → 사진 가로 실제 길이 = 2cm ÷ 비율")
            frame_w = 2.0 / (thumb_pct / 100)
            st.caption(f"→ 사진 가로 실제 길이 약 {frame_w:.1f}cm")
        else:
            frame_w = 10.0
        if mode == SP_SMP:
            kind = st.selectbox("예시", list(SKIN_KINDS.keys()), format_func=lambda k: SKIN_KINDS[k][0], key="spread_kind")
            dt = st.slider("촬영 간격 Δt (분)", 5, 60, 15, key="spread_dt_s") if judge else 15
            if st.button("🧪 처음·15분 뒤 예시 비교하기", type="primary", key="spread_btn_s"):
                im0, im1 = synth_skin(kind, 0.0, seed=55), synth_skin(kind, float(dt), seed=55)
                f0, f1, imgs = spread_compare(im0, im1, cfg["sens"])
                Dd["spread"] = compute_spread(f0["area_ratio"], f1["area_ratio"], dt, frame_w * frame_w * 0.75)
                Dd["spread_imgs"] = imgs
        elif mode == SP_UP:
            u0 = st.file_uploader("처음 사진", type=["jpg", "jpeg", "png", "webp", "bmp"], key="sp_u0")
            u1 = st.file_uploader("15분 뒤 사진", type=["jpg", "jpeg", "png", "webp", "bmp"], key="sp_u1")
            dt = st.number_input("두 사진 사이 시간 (분)", 1.0, 240.0, 15.0, 1.0, key="spread_dt_u")
            if st.button("📐 퍼지는 속도 계산하기", type="primary", disabled=not (u0 and u1), key="spread_btn_u"):
                try:
                    im0, im1 = bytes_to_rgb(u0.getvalue()), bytes_to_rgb(u1.getvalue())
                    f0, f1, imgs = spread_compare(im0, im1, cfg["sens"])
                    ratio = im0.shape[0] / im0.shape[1]
                    Dd["spread"] = compute_spread(f0["area_ratio"], f1["area_ratio"], dt, frame_w * frame_w * ratio)
                    Dd["spread_imgs"] = imgs
                except Exception:
                    st.error("사진을 읽지 못했어요. JPG나 PNG 사진으로 다시 올려 주세요.")
        else:
            a0 = st.slider("처음 발진 면적 A₀ (화면 대비 %)", 0.0, 60.0, 6.0, 0.5, key="sl_a0")
            a1 = st.slider("나중 발진 면적 A₁ (화면 대비 %)", 0.0, 80.0, 11.0, 0.5, key="sl_a1")
            dt = st.slider("시간 간격 Δt (분)", 1, 120, 15, key="sl_dt")
            if st.button("🎚️ 이 값으로 계산", type="primary", key="spread_btn_sl"):
                Dd["spread"] = compute_spread(a0 / 100, a1 / 100, dt, frame_w * frame_w * 0.75)
                Dd["spread_imgs"] = None
        spd = Dd.get("spread")
        if spd:
            imgs = Dd.get("spread_imgs")
            if isinstance(imgs, dict):
                st.markdown("**처음 vs 나중 — 붉은 부위 비교**")
                c1, c2, c3 = st.columns(3)
                c1.image(imgs["ov0"], caption="처음 (붉은 부위)", width="stretch")
                c2.image(imgs["ov1"], caption=f"{spd['dt']:.0f}분 뒤 (붉은 부위)", width="stretch")
                c3.image(imgs["diff"], caption="새로 번진 부분 (노랑)", width="stretch")
            st.markdown(f"**{spread_label(spd['g'])}**")
            if judge:
                m1, m2, m3 = st.columns(3)
                m1.metric("ΔA/Δt", f"{spd['dA_dt']:.2f} %p/분",
                          help="화면 대비 발진 면적비의 분당 증가량" + (f" (≈ {spd['dA_dt_cm2']:.2f} cm²/분)" if "dA_dt_cm2" in spd else ""))
                m2.metric("상대 성장률 g", f"{spd['g']:.1f} %/분")
                m3.metric("부종확산계수 V", f"{spd['V']:.2f}")
                st.latex(r"g=\frac{A_1-A_0}{A_0\,\Delta t}\times100,\qquad V=1+0.8\tanh\!\left(\frac{g}{6}\right)")
            st.button("🗑️ 결과 지우기", key="clr_spread", on_click=clear_spread)


def render_step1(cfg: dict):
    render_location(cfg)
    with st.container(border=True):
        st.markdown("#### 📷 사진이 있나요?")
        st.caption("없으면 건너뛰어도 괜찮아요. 있으면 더 정확해져요.")
        t1, t2, t3 = st.tabs(["🐍 생물 사진", "🌿 식물 사진", "🩹 피부 사진"])
        with t1:
            render_photo_tab("organism", cfg)
        with t2:
            render_photo_tab("plant", cfg)
        with t3:
            render_photo_tab("skin", cfg)
            render_spread(cfg)
    res = run_pipeline(DD(), cfg)
    if DD()["ev"] or cfg["judge"]:
        with st.container(border=True):
            st.markdown("#### 🔎 지금까지 의심되는 원인")
            if cfg["judge"]:
                c1, c2 = st.columns(2)
                c1.metric("섀넌 엔트로피 H", f"{entropy_bits(res['p_q2']):.2f} bit",
                          help=f"최대 log₂{N_SP} = {math.log2(N_SP):.2f} bit (완전 모호)")
                c2.metric("최유력 후보", sp_label(int(np.argmax(res["p_q2"]))), f"{res['p_q2'].max():.0%}", delta_color="off")
                st.altair_chart(posterior_chart(res["p_q2"], top=6), width="stretch")
            else:
                show_candidates(res["p_q2"], 3)
            st.caption("다음 단계에서 간단한 질문에 답하면 더 정확해져요.")
    nav_buttons(None, 2, "다음 → 2단계 초간단 확인", key="s1")


# ── 2단계: 위험 신호 · 질문 ──────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def wound_thumbs():
    """상처 모양 카드용 도식 그림 (합성 병변 이미지에서 가운데 부분만)."""
    out = []
    for _, kind in WOUND_CARDS:
        im = synth_skin(kind, 0.0, seed=5)
        h, w = im.shape[:2]
        out.append(im[h // 2 - 105:h // 2 + 105, w // 2 - 150:w // 2 + 150].copy())
    return out


DOT_TEST = ('<div style="display:flex;justify-content:center;margin:6px 0 4px 0">'
            '<div style="background:#FFFFFF;border-radius:14px;padding:28px 70px;border:1px solid #ddd">'
            '<div style="width:26px;height:26px;border-radius:50%;background:#111"></div></div></div>'
            '<div style="text-align:center" class="muted">휴대폰을 30cm쯤 떨어뜨리고 두 눈으로 이 점을 보세요</div>')
SWALLOW_TEST = ('<div style="text-align:center;font-size:2.6rem;line-height:1.1;margin:4px 0">😮 → 💧 → 😌</div>'
                '<div style="text-align:center" class="muted">입을 다물고 침을 한 번 꿀꺽 삼켜 보세요</div>')


def render_step2(cfg: dict):
    Dd = DD()
    judge = cfg["judge"]
    res = run_pipeline(Dd, cfg)

    with st.container(border=True):
        st.markdown("#### 🚩 먼저 위험 신호를 확인할게요")
        st.caption("하나라도 오른쪽 버튼에 해당하면 바로 119 안내 화면으로 넘어가요.")
        st.button("🙆 해당하는 것이 하나도 없어요", on_click=all_rf_no, width="stretch", key="rf_allno")
        for r in RED_FLAGS:
            key, cur = r["key"], Dd["rf"].get(r["key"])
            st.divider()
            if r["widget"] == "dot":
                st.markdown("**👁️ 눈 테스트**")
                st.markdown(DOT_TEST, unsafe_allow_html=True)
            elif r["widget"] == "swallow":
                st.markdown("**😮‍💨 목 테스트**")
                st.markdown(SWALLOW_TEST, unsafe_allow_html=True)
            extra = f"  <span class='muted'>({r['why']})</span>" if judge else ""
            st.markdown(f"**{r['icon']} {r['text']}**{extra}", unsafe_allow_html=True)
            if r["sub"]:
                st.caption(r["sub"])
            c1, c2 = st.columns(2)
            c1.button(r["no"], key=f"rf_n_{key}", on_click=answer_rf, args=(key, False),
                      type="primary" if cur is False else "secondary", width="stretch")
            c2.button(r["yes"], key=f"rf_y_{key}", on_click=answer_rf, args=(key, True),
                      type="primary" if cur is True else "secondary", width="stretch")
    if not all(Dd["rf"].get(k) is False for k in RF_KEYS):
        st.info("모든 항목에 답하면 다음 질문이 나와요.")
        nav_buttons(1, None, key="s2a")
        return

    with st.container(border=True):
        st.markdown("#### 💬 몇 가지만 더 물어볼게요")
        if res["need_wound"] or (Dd.get("wound") is not None and not res["has_ident"] and not Dd["q2"]):
            st.markdown("### 다친 곳이 어떤 모양과 가장 비슷한가요?")
            st.caption("원인이 된 생물을 못 봤어도 괜찮아요. 그림과 비슷한 것을 눌러 주세요.")
            thumbs = wound_thumbs()
            for row in range(2):
                cs = st.columns(2)
                for j in range(2):
                    i = row * 2 + j
                    with cs[j]:
                        st.image(thumbs[i], width="stretch")
                        st.button(WOUND_CARDS[i][0], key=f"wound_{i}", on_click=set_wound, args=(i,),
                                  type="primary" if Dd.get("wound") == i else "secondary", width="stretch")
            st.button("🤷 잘 모르겠어요 / 해당 없음", key="wound_4", on_click=set_wound, args=(4,),
                      type="primary" if Dd.get("wound") == 4 else "secondary", width="stretch")
            if res["need_wound"]:
                nav_buttons(1, None, key="s2w")
                return
        elif Dd.get("wound") is not None:
            label = WOUND_CARDS[Dd["wound"]][0] if Dd["wound"] < len(WOUND_CARDS) else "🤷 잘 모르겠어요"
            st.markdown(f"✅ 상처 모양 → **{label}**")
        if judge:
            h = res["h_now"]
            c1, c2, c3 = st.columns(3)
            c1.metric("현재 엔트로피 H", f"{h:.2f} bit")
            c2.metric("임계값 H*", f"{cfg['h_thr']:.2f} bit")
            c3.metric("모호도 H / Hmax", f"{h / math.log2(N_SP):.0%}")
            st.latex(r"H=-\sum_i p_i\log_2 p_i")
            st.latex(r"IG(Q)=H(p)-\sum_{o}P(o)\,H(p\mid o)")
            top = np.argsort(res["p_q2"])[::-1][:cfg["topk"]]
            st.markdown("현재 상위 후보: " + " · ".join(f"**{sp_label(i)}** {res['p_q2'][i]:.0%}" for i in top))
        for row in res["q2_log"]:
            extra = f"  <span class='muted'>H {row['H_전']:.2f} → {row['H_후']:.2f} bit</span>" if judge else ""
            st.markdown(f"✅ {row['질문']} → **{row['응답']}**{extra}", unsafe_allow_html=True)
        if res["next_q"]:
            q = QMAP[res["next_q"]]
            st.caption(f"질문 {len(Dd['q2']) + 1} / 최대 {cfg['max_q']}")
            st.markdown(f"### {q.text}")
            if judge:
                ig = res["ig_df"].iloc[0]
                st.caption(f"{q.hint} · 상위 {cfg['topk']}개 후보 정보이득 {ig['IG_상위후보']:.2f} bit (자동 선택)")
            choice_grid(list(q.options), None, lambda i, qid=q.qid: answer_q2(qid, i), f"q2_{q.qid}", cols=2)
            st.button("🤷 잘 모르겠어요", key=f"q2skip_{q.qid}", on_click=answer_q2, args=(q.qid, None), width="stretch")
        else:
            st.success(f"추가 질문 생략: {res['stop_reason']}" if judge else "✅ 원인을 충분히 좁혔어요.")
        if Dd["q2"] or Dd.get("wound") is not None:
            st.button("↺ 다시 답하기", on_click=reset_q2, key="q2reset")
    if res["next_q"]:
        nav_buttons(1, None, key="s2b")
        return

    with st.container(border=True):
        st.markdown("#### 🩹 다친 곳과 지난 시간")
        q3 = Dd["q3"]
        st.markdown("**다친 부위**")
        choice_grid([b[0] for b in BODY_PARTS], q3.get("part"), lambda i: set_q3("part", i), "q3part", cols=3)
        st.markdown("**다친 뒤 지난 시간**")
        choice_grid(TIME_OPTS, q3.get("time"), lambda i: set_q3("time", i), "q3time", cols=3)
        st.markdown("**아픈 정도·부은 정도**")
        choice_grid(SEV_OPTS, q3.get("sev"), lambda i: set_q3("sev", i), "q3sev", cols=4)
        st.markdown("**물리거나 쏘인 곳의 수**")
        choice_grid(COUNT_OPTS, q3.get("count"), lambda i: set_q3("count", i), "q3cnt", cols=3)
        if "w_systemic" not in st.session_state:
            st.session_state["w_systemic"] = list(q3.get("systemic", []))
        if "w_vuln" not in st.session_state:
            st.session_state["w_vuln"] = list(q3.get("vuln", []))
        q3["systemic"] = st.pills("온몸 증상이 있나요? (있으면 선택)", list(SYSTEMIC.keys()), selection_mode="multi",
                                  format_func=lambda k: SYSTEMIC[k], key="w_systemic") or []
        q3["vuln"] = st.pills("다친 사람에게 해당하는 것 (있으면 선택)", list(VULN.keys()), selection_mode="multi",
                              format_func=lambda k: VULN[k][0], key="w_vuln") or []
    ready = all(Dd["q3"].get(k) is not None for k in ("part", "time", "sev"))
    if not ready:
        st.info("다친 부위 · 지난 시간 · 아픈 정도를 고르면 결과를 볼 수 있어요.")
    nav_buttons(1, 3, "결과 보기 →", next_disabled=not ready, key="s2c")


# ── 3단계: 결과 · 구조 요청 ─────────────────────────────────────────────────
def render_step3(cfg: dict):
    Dd = DD()
    judge = cfg["judge"]
    res = run_pipeline(Dd, cfg)
    tri = res["tri"]
    level = 1 if res["rf_yes"] else tri["level"]
    post = res["post"]
    ctx = build_119_ctx(Dd, res, level)

    if level == 1:
        # 초응급: 다른 화면보다 긴급 구조 모드를 가장 먼저 띄움
        e119.render_emergency(ctx, 1, tm_forward, MAP_POLYGONS, center=ctx["center"], allow_real=not CLOUD)
        if res["rf_yes"]:
            banner(1, "위험 신호가 있어 질문을 건너뛰고 바로 119 안내로 넘어왔어요.")
            for k in res["rf_yes"]:
                c1, c2 = st.columns([3, 1])
                c1.error(f"{RF[k]['icon']} {RF[k]['text']} → {RF[k]['yes']}")
                c2.button("잘못 눌렀어요", key=f"undo_{k}", on_click=undo_rf, args=(k,), width="stretch")
        else:
            banner(1, f"R = {tri['R']:.1f}" if judge else "")
    else:
        if judge:
            sub = f"R = {tri['R']:.1f} (수식 판정 레벨 {tri['level_math']})"
            if tri["level"] < tri["level_math"]:
                sub += " → 안전 규칙으로 격상"
        elif res["snake_ctx"]["trigger"] and level == 2:
            sub = "상처 모양만으로는 독이 없는 뱀이라고 단정할 수 없어요. 이곳·이 계절엔 독사가 살아서, 응급실에서 지켜보는 게 안전해요."
        else:
            sub = "독이 강한 생물일 가능성이 있어, 안전을 위해 더 높은 단계로 안내해요." if tri["level"] < tri["level_math"] else ""
        banner(level, sub)
        if level == 2:
            e119.render_emergency(ctx, 2, tm_forward, MAP_POLYGONS, center=ctx["center"], allow_real=not CLOUD)
        else:
            with st.container(border=True):
                st.markdown("#### 🆘 구조 요청이 필요해지면")
                st.markdown(f'<div class="npn-box"><div class="muted">국가지점번호 (구조대에 알려 줄 내 위치)</div>'
                            f'<div class="npn-code">{res["npn"] or "범위 밖"}</div>'
                            f'<div class="muted">N {Dd["lat"]:.5f}° · E {Dd["lon"]:.5f}° · 해발 {Dd["alt"]:.0f} m</div></div>',
                            unsafe_allow_html=True)
                st.link_button("📞 119 전화", "tel:119", type="primary", width="stretch")
                with st.expander("문자 내용 보기 · 복사"):
                    st.code(e119.build_packet(ctx)["lms"], language=None, wrap_lines=True)

    with st.container(border=True):
        st.markdown("#### ✅ 지금 할 일")
        for t in LEVELS[level]["todo"]:
            st.markdown(f"- {t}")

    if res["unknown_ctx"]["unknown"]:
        with st.container(border=True):
            st.markdown("#### ❓ 원인을 특정하지 못했을 때의 응급처치")
            st.caption("목록에 없는 생물·식물로 보여서, 원인 대신 증상을 기준으로 안내해요.")
            for t in UNKNOWN_FIRST_AID:
                st.markdown(f"- {t}")
            st.markdown('<div class="taboo"><b>⛔ 절대 하지 마세요</b><br>' + "<br>".join(f"✖ {t}" for t in UNKNOWN_TABOO)
                        + "</div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("#### 🔎 의심되는 원인")
        if judge:
            st.altair_chart(posterior_chart(post, top=5), width="stretch")
        else:
            show_candidates(post, 3)
        show = [i for i in np.argsort(post)[::-1] if post[i] >= SAFETY_P][:3] or [int(np.argmax(post))]
        for n_, i in enumerate(show):
            s = SPECIES[i]
            with st.expander(f"{s.icon} {s.name} ({post[i]:.0%}) — 응급처치와 하면 안 되는 것", expanded=(n_ == 0)):
                if judge:
                    st.markdown(f"*{s.sci}* · {s.group} · **{s.mechanism}** · 기초 치명도 D = {s.D:.0f}  \n"
                                f"**감별:** {s.sensation} · **발현:** {s.onset}")
                st.markdown(f"**생김새:** {s.visual}")
                st.markdown("**🩹 응급처치**")
                for t in s.first_aid:
                    st.markdown(f"- {t}")
                st.markdown('<div class="taboo"><b>⛔ 절대 하지 마세요</b><br>' + "<br>".join(f"✖ {t}" for t in s.taboo)
                            + "</div>", unsafe_allow_html=True)
                st.caption(f"권장 진료: {s.hospital}")

    if judge:
        with st.container(border=True):
            st.markdown("#### 📐 위급도 수식 브레이크다운")
            st.latex(r"\begin{aligned}R&=\Big(\sum_i P_i D_i+S_{\text{국소증상}}\Big)\\&\quad\times M_{\text{부위계수}}\times V_{\text{부종확산계수}}+H_{\text{개인취약도}}\end{aligned}")
            st.latex(rf"\begin{{aligned}}R&=\left({tri['epd']:.2f}+{tri['S']:.2f}\right)\times{tri['M']:.2f}\times{tri['V']:.2f}+{tri['H']:.2f}"
                     rf"\\&=\mathbf{{{tri['R']:.2f}}}\end{{aligned}}")
            idx = np.argsort(tri["contrib"])[::-1][:5]
            st.dataframe(pd.DataFrame({
                "종": [sp_label(i) for i in idx], "P_i": [f"{post[i]:.3f}" for i in idx],
                "D_i(보정)": [f"{tri['d_eff'][i]:.1f}" for i in idx], "P_i·D_i": [f"{tri['contrib'][i]:.3f}" for i in idx],
            }), hide_index=True, width="stretch")
            sp_ = tri["S_parts"]
            st.markdown(f"- **S** = 증상강도 {sp_['증상강도']:.1f} + 발진면적 {sp_['발진면적']:.2f} + 전신증상 {sp_['전신증상']:.1f}"
                        f" + 다발성 {sp_['다발성']:.1f} = **{tri['S']:.2f}**\n"
                        f"- **M** = {tri['M']:.2f} (다친 부위)\n- **V** = {tri['V']:.2f} ({tri['V_src']})\n"
                        f"- **H** = {tri['H']:.2f} " + (f"({', '.join(n for n, _ in tri['H_parts'])})" if tri["H_parts"] else "(해당 없음)"))
            st.markdown(f"판정 구간: 레벨 1 ≥ {THRESH[1]:g} · 레벨 2 ≥ {THRESH[2]:g} · 레벨 3 ≥ {THRESH[3]:g} · "
                        f"레벨 4 < {THRESH[3]:g}")
            sc = res["snake_ctx"]
            st.caption(f"상처 단독 사진 예외 규칙 입력값: 독사 서식 지수 {sc['habitat_index']:.2f} (기준 {SNAKE_HAB_MIN}) · "
                       f"독사 가능성 {sc['p_snake']:.0%} (기준 {SNAKE_P_MIN:.0%}) · 줄 모양 피부염 제외 {'예' if sc['linear_pattern'] else '아니오'} · "
                       f"발동 {'예' if sc['trigger'] else '아니오'}")
            if tri["rules"]:
                st.markdown("**🛡️ 안전 규칙 적용 결과**")
                for tag, msg in tri["rules"]:
                    st.markdown(f"- {tag} — {msg}")
            else:
                st.markdown("🛡️ 발동된 안전 규칙 없음")
    c1, c2 = st.columns(2)
    c1.button("← 이전", key="prev_s3", on_click=set_step, args=(2,), width="stretch")
    c2.button("🔄 처음부터 다시", key="restart_s3", on_click=reset_all, width="stretch")


def render_principles():
    """[과학·수학·공학 융합 원리] 뉴로-심볼릭 이원 구조 설명."""
    st.markdown("#### 🧠 눈(Vision)과 뇌(Symbolic)를 나눈 뉴로-심볼릭 구조")
    st.markdown(
        "| 역할 | 담당 | 하는 일 | 하지 않는 일 |\n|---|---|---|---|\n"
        "| 👁️ 눈 | CLIP 제로샷(INT8) + OpenCV | 사진에서 시각 우도 P(사진│종) 추출: 무늬 유사도, 줄 모양 발진, 붉은 부위 증가율 ΔA | 위급도 판단 |\n"
        "| 🧠 뇌 | 베이즈 정리 + 정보이득 + 위급도 수식 R + 안전 규칙 | 생태계·계절 사전확률과 결합, 질문 선택, 레벨 결정 | 사진 해석 |")
    st.markdown(
        "**왜 전체 딥러닝 학습 대신 하이브리드인가?**\n"
        "1. **환각 방지** — 신경망이 '괜찮다'고 출력해도 위음성 방지 규칙(맹독성 15%, 상처 단독 사진 독사 규칙)이 항상 우선합니다.\n"
        "2. **설명 가능성** — 모든 판정이 사전확률 × 우도 → 사후확률 → R 수식 → 규칙으로 역추적됩니다.\n"
        "3. **오프라인 경량화** — 사전학습 모델을 그대로 쓰고(제로샷) INT8로 압축해 GPU·인터넷 없이 CPU에서 동작합니다.\n"
        "4. **데이터 부족 대응** — 희귀 독성생물·상처 사진을 수천 장 모아 학습하지 않아도 됩니다.\n"
        "5. **안전한 실패** — 모델 파일이 없거나 고장 나도 OpenCV 규칙 트랙과 질문만으로 끝까지 작동합니다.")
    st.latex(r"\underbrace{P(\text{종}\mid\text{데이터})}_{\text{뇌: 사후확률}}\;\propto\;"
             r"\underbrace{P(\text{종}\mid e,m)}_{\text{생태·계절 사전확률}}\cdot"
             r"\underbrace{L_{\text{img}}^{\tau}}_{\text{눈: 시각 우도}}\cdot\prod L_{\text{응답}}")
    st.caption("사전확률·우도표·치명도·임계값은 공개 생태·응급의학 자료와 KTAS 개념을 참고해 이 프로젝트가 설계한 값이며, "
               "실제 환경부·KTAS·국가독성정보 데이터베이스를 불러오지 않습니다.")


def render_offline_badge():
    engine = get_engine()
    best = engine.best()
    stt = engine.status.get(best, {})
    li = DD().get("last_infer")
    size = f"{stt.get('size_mb', 0):.1f}MB" if best != ENG_CV else "신경망 모델 미설치"
    load = f" · 로드 {stt['load_ms'] / 1000:.1f}초" if stt.get("load_ms") else ""
    infer = f"최근 추론 {li['ms']:.0f}ms" if li else "추론 대기 중"
    if CLOUD:
        st.markdown(
            f'<div class="offline-badge" style="background:#0D2B4A"><span class="on" style="color:#82B1FF">☁️ 온라인 체험판</span>'
            f' · 실제 대회 시연은 기기에서 비행기 모드로 실행해요<br>🧠 {ENGINE_LABEL[best]} · ⏱️ {infer} · '
            f'사진은 분석에만 쓰고 저장하지 않아요</div>', unsafe_allow_html=True)
        return
    blocked = getattr(socket, "_venom_blocked", 0)
    st.markdown(
        f'<div class="offline-badge"><span class="on">✈️ OFFLINE ON-DEVICE MODE 작동 중</span> · 인터넷 없이 이 기기 안에서만 분석해요<br>'
        f'🧠 {ENGINE_LABEL[best]} · {size}{load} · ⏱️ {infer} · 🛡️ 외부 연결 시도 {blocked}건 (모두 차단)</div>',
        unsafe_allow_html=True)


# ── 알고리즘 작동 로그 ──────────────────────────────────────────────────────
def render_log(cfg: dict):
    Dd = DD()
    res = run_pipeline(Dd, cfg)
    with st.expander("🔬 과학·수학·공학 알고리즘 작동 로그 (심사위원용)", expanded=False):
        tabs = st.tabs(["⓪ 융합 원리", "① 생태계 사전확률", "② 엔트로피 변화", "③ 베이즈 사후확률", "④ 위급도 변수",
                        "⑤ 좌표 변환", "⑥ 비전 파이프라인"])
        with tabs[0]:
            render_principles()
        tabs = tabs[1:]
        with tabs[0]:
            eco = res["eco"]
            st.latex(r"\begin{aligned}P(\text{종}_i\mid e,m)&\propto b_i\sum_{e}P(e\mid\text{위치})\,h_i(e)\\&\quad\cdot s_i(m)\cdot\theta_i(T)\cdot\rho_i\end{aligned}")
            st.markdown(
                f"- 해안선까지 거리 **{eco['d_coast']:.1f} km** · 가장 가까운 하천 **{eco['near_river']} {eco['d_river']:.1f} km**\n"
                f"- 도시 영향 **{eco['near_city']} {eco['city_score']:.2f}** · 산악 영향 **{eco['near_mtn']} {eco['mtn_score']:.2f}**\n"
                f"- 추정 기온 **{res['t_loc']:.1f}°C** (월평균 + 0.7·(37.5−위도) − 6.5·고도/1000) → 변온동물 보정 θ = **{res['tf']:.2f}**")
            st.dataframe(pd.DataFrame({"생태계": [ECO_LABEL[e] for e in ECOS],
                                       "퍼지 점수": [f"{eco['raw'][e]:.3f}" for e in ECOS],
                                       "P(e|위치)": [f"{eco['w'][e]:.3f}" for e in ECOS]}), hide_index=True, width="stretch")
            df = res["prior_df"].copy()
            for c in ["서식혼합", "계절", "기온보정", "지역현장보정", "비정규", "사전확률"]:
                df[c] = df[c].map(lambda v: f"{v:.4f}")
            st.dataframe(df, hide_index=True, width="stretch")
        with tabs[1]:
            hs = pd.DataFrame({"단계": [f"{i:02d}. {s[0]}" for i, s in enumerate(res["stages"])],
                               "H (bit)": [entropy_bits(s[1]) for s in res["stages"]]})
            ch = alt.Chart(hs).mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2, color=COL_GENERAL).encode(
                x=alt.X("단계:N", sort=None, axis=alt.Axis(labelAngle=-35, labelLimit=160), title=None),
                y=alt.Y("H (bit):Q", scale=alt.Scale(domain=[0, math.log2(N_SP)])),
                tooltip=["단계", alt.Tooltip("H (bit):Q", format=".3f")])
            rule = alt.Chart(pd.DataFrame({"y": [cfg["h_thr"]]})).mark_rule(strokeDash=[5, 4], color="#9e9e9e").encode(y="y:Q")
            st.altair_chart(ch + rule, width="stretch", height=340)
            st.caption(f"점선 = 질문 생성 임계값 H* = {cfg['h_thr']:.2f} bit · 최대 엔트로피 log₂{N_SP} = {math.log2(N_SP):.2f} bit")
            if not res["ig_df"].empty:
                st.markdown("**남은 질문 후보의 기대 정보이득**")
                st.dataframe(res["ig_df"][["질문", "IG_상위후보", "IG_전체"]].style.format(
                    {"IG_상위후보": "{:.3f}", "IG_전체": "{:.3f}"}), hide_index=True, width="stretch")
        with tabs[2]:
            st.latex(r"P(\text{종}_i\mid\text{데이터})=\frac{P(\text{종}_i)\prod_k L_k(i)}{\sum_j P(\text{종}_j)\prod_k L_k(j)}")
            st.latex(r"L_{\text{img}}\to L_{\text{img}}^{\tau},\qquad L_{\text{ans}}'=(1-\varepsilon)L+\tfrac{\varepsilon}{K}")
            fin = res["post"]
            top = list(np.argsort(fin)[::-1][:5])
            rows = []
            for si, (name, pv) in enumerate(res["stages"]):
                for i in top:
                    rows.append(dict(단계=f"{si:02d}. {name}", 종=sp_label(i), 확률=float(pv[i])))
                rows.append(dict(단계=f"{si:02d}. {name}", 종="기타 합계", 확률=float(1 - sum(pv[i] for i in top))))
            sdf = pd.DataFrame(rows)
            dom = [sp_label(i) for i in top] + ["기타 합계"]
            ch = alt.Chart(sdf).mark_line(point=True, strokeWidth=2).encode(
                x=alt.X("단계:N", sort=None, axis=alt.Axis(labelAngle=-35, labelLimit=160), title=None),
                y=alt.Y("확률:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("종:N", scale=alt.Scale(domain=dom, range=SERIES_COLORS[:len(dom)]),
                                legend=alt.Legend(orient="bottom", title=None, columns=3)),
                tooltip=["단계", "종", alt.Tooltip("확률:Q", format=".1%")])
            st.altair_chart(ch, width="stretch", height=420)
            st.markdown("**최종 사후확률 (전체)**")
            st.altair_chart(posterior_chart(fin), width="stretch")
        with tabs[3]:
            tri = res["tri"]
            st.dataframe(pd.DataFrame({
                "변수": ["ΣPᵢDᵢ", "S (국소증상)", "M (부위계수)", "V (부종확산계수)", "H (개인취약도)", "R", "수식 판정", "최종 판정"],
                "값": [f"{tri['epd']:.3f}", f"{tri['S']:.3f}", f"{tri['M']:.2f}", f"{tri['V']:.3f}", f"{tri['H']:.2f}",
                      f"{tri['R']:.3f}", f"레벨 {tri['level_math']}", f"레벨 {1 if res['rf_yes'] else tri['level']}"],
            }), hide_index=True, width="stretch")
            for tag, msg in tri["rules"]:
                st.markdown(f"- {tag} — {msg}")
        with tabs[4]:
            e, n = res["e_utm"], res["n_utm"]
            st.latex(r"\begin{aligned}x&=k_0N\Big[A+(1-T+C)\tfrac{A^3}{6}\\&\quad+(5-18T+T^2+72C-58e'^2)\tfrac{A^5}{120}\Big]+FE\end{aligned}")
            st.latex(r"\begin{aligned}y&=k_0\Big[M-M_0+N\tan\varphi\Big(\tfrac{A^2}{2}\\&\quad+(5-T+9C+4C^2)\tfrac{A^4}{24}+\cdots\Big)\Big]+FN\end{aligned}")
            st.markdown(f"- 타원체 GRS80 (a = {GRS80_A:,.0f} m, 1/f = {1 / GRS80_F:.9f}) · 원점 38°N 127.5°E · k₀ = {UTMK['k0']} · "
                        f"FE = {UTMK['fe']:,.0f} · FN = {UTMK['fn']:,.0f} (EPSG:5179)\n"
                        f"- UTM-K 좌표: **E = {e:,.2f} m, N = {n:,.2f} m**\n"
                        f"- 국가지점번호: 가상원점 (700,000, 1,300,000)에서 100km 격자 문자 + 10m 단위 숫자 → **{res['npn'] or '범위 밖'}**")
            if res["npn"]:
                la, lo = npn_to_latlon(res["npn"])
                st.markdown(f"- 역변환(10m 격자 중심) → N {la:.6f}°, E {lo:.6f}° · 원점과의 거리 **{haversine_km(Dd['lat'], Dd['lon'], la, lo) * 1000:.1f} m** "
                            f"(격자 크기 10m 이내면 정상)")
        with tabs[5]:
            engine = get_engine()
            rows = []
            for e in (ENG_CLIP8, ENG_CLIP32, ENG_TFL, ENG_CV):
                stt = engine.status.get(e, {})
                rows.append(dict(엔진=ENGINE_LABEL[e], 상태="사용 가능" if stt.get("ok") else "사용 불가",
                                 용량=f"{stt['size_mb']:.1f}MB" if stt.get("size_mb") else "—",
                                 로드=f"{stt['load_ms']:.0f}ms" if stt.get("load_ms") else "—", 메모=stt.get("msg", "")))
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            mf = engine.manifest
            if mf:
                st.markdown(f"- 설치 정보: `{mf.get('model_id')}` · {mf.get('created_at')} · FP32 {mf.get('fp32_size_mb')}MB / "
                            f"{mf.get('fp32_ms')}ms → INT8 {mf.get('int8_size_mb')}MB / {mf.get('int8_ms')}ms · "
                            f"FP32↔INT8 코사인 {mf.get('cos_fp32_int8')}")
            st.markdown(
                "- **CLIP 제로샷:** 사진 임베딩 **v**와 종별 문장 임베딩 **t**ᵢ의 코사인 유사도로 분류 (추가 학습 0회)\n"
                "- **전처리:** 짧은 변 224 바이큐빅 리사이즈 → 중앙 224×224 크롭 → CLIP 평균·표준편차 정규화 → NCHW\n"
                "- **OpenCV 트랙:** 15차원 색 히스토그램(Hellinger) × 질감(윤곽 밀도·구조텐서 방향 일관도), 피부는 7차원 기하 특징\n"
                "- **융합:** L = L_nn^w · L_cv^(1−w) (생물·식물 w=0.8, 피부 w=0.5) → 베이즈 단계에서 L^τ로 과신 억제")
            st.latex(r"P(\text{종}_i\mid \text{사진})=\frac{\exp(s\cdot \cos(\mathbf v,\mathbf t_i))}{\sum_j \exp(s\cdot\cos(\mathbf v,\mathbf t_j))},\quad s=" + f"{engine.logit_scale:.0f}" + r"")
            for mod in ("organism", "plant", "skin"):
                ev = Dd["ev"].get(mod)
                if not ev:
                    continue
                st.markdown(f"**{MOD_LABEL[mod]}** — {ev['source']}")
                if mod == "skin":
                    fv = feature_vector(ev["feats"])
                    st.dataframe(pd.DataFrame({"특징": FEAT_NAMES, "값": [f"{v:.3f}" for v in fv],
                                               "σ": FEAT_SIGMA}), hide_index=True, width="stretch")
                    st.caption(f"분할 임계값: a* ≥ {ev['seg']['a_threshold']:.1f} (중앙값 {ev['seg']['a_median']:.1f}), "
                               f"S ≥ {ev['seg']['s_threshold']:.0f}, H ∈ [0,12]∪[160,179]")
                elif ev.get("sims"):
                    sims = sorted(ev["sims"].items(), key=lambda t: -t[1])[:5]
                    st.dataframe(pd.DataFrame({"종": [f"{sp(k).icon} {sp(k).name}" for k, _ in sims],
                                               "Hellinger 유사도 BC": [f"{v:.3f}" for _, v in sims]}),
                                 hide_index=True, width="stretch")
                if ev.get("probs"):
                    pr = sorted(ev["probs"].items(), key=lambda t: -t[1])[:5]
                    st.dataframe(pd.DataFrame({"클래스": [sp(k).name if k in IDX else k for k, _ in pr],
                                               f"신경망 확률 ({ENGINE_LABEL.get(ev.get('engine'), '')})": [f"{v:.3f}" for _, v in pr]}),
                                 hide_index=True, width="stretch")


# ── 메인 ──────────────────────────────────────────────────────────────────
def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="🩺", layout="centered", initial_sidebar_state="collapsed")
    inject_css()
    cfg = sidebar()
    Dd = DD()
    st.markdown("## 🩺 독성생물 응급 판별")
    st.caption("물리거나 쏘이거나 독초에 닿았을 때, 원인과 위급한 정도를 알려 드려요. 인터넷 없이도 작동해요.")
    if cfg["judge"]:
        st.caption("생태계 사전확률 × 컴퓨터 비전 × 베이즈 추론 × 엔트로피 질문 × 위급도 수식")
    render_offline_badge()
    if Dd["step"] < 3:
        st.link_button("📞 숨쉬기 힘들거나 의식이 흐려지면 바로 119", "tel:119", type="primary", width="stretch")
    stepbar(Dd["step"])
    if Dd["step"] == 1:
        render_step1(cfg)
    elif Dd["step"] == 2:
        render_step2(cfg)
    else:
        render_step3(cfg)
    if cfg["judge"]:
        render_log(cfg)
    st.caption("⚠️ " + DISCLAIMER)


main()
