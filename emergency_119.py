# -*- coding: utf-8 -*-
"""
오프라인 119 다매체 긴급 신고 & 위치 직통 전송 모듈 (emergency_119.py)

app.py가 위급도 레벨 1(초응급)·레벨 2(맹독성 응급)로 판정하면 이 모듈이 동작합니다.

  1) 레벨 1: 붉은 초고대비 긴급 구조 모드 + 10초 골든타임 카운트다운(오신고 방지)
  2) 구조대원용 신고 전문(SMS 단문 90바이트 / LMS 장문 2,000바이트) 자동 조립 · 바이트 계산
  3) 휴대폰 기본 문자·전화 앱 직통 딥링크(sms: / tel:, iOS '&body=' · Android '?body=' 분기) · 원클릭 복사
  4) 말을 못 하는 환자를 위한 음성 대리 신고 (브라우저 내장 음성합성 window.speechSynthesis, 서버 불필요)
  5) 심사위원 시연용 '119 구급상황관리센터 수신 단말기' 시뮬레이터 (오프라인 지도 · 출동 지령 로그)

안전장치
  · 기본값은 '안전 시뮬레이션 모드'입니다. 전송 버튼은 화면 속 수신 시뮬레이터(또는 직접 입력한 테스트 번호)로만
    보내며, '실제 119 연결' 스위치를 켜야 sms:119 딥링크가 활성화됩니다.
  · 휴대폰 보안 정책상 웹 앱은 문자·전화를 자동 발신할 수 없습니다. 내용이 채워진 문자 창까지 열리고,
    최종 '보내기'는 사용자가 직접 누릅니다. 카운트다운이 끝나도 실제 119로 자동 발신하지 않습니다.
  · 신고 전문 형식은 이 프로젝트가 구조대원이 읽기 쉽게 설계한 것이며, 소방청이 공개한 공식 규격이 아닙니다.
  · 시뮬레이터의 병원 매칭은 시연용 가상 데이터입니다.
"""
from __future__ import annotations

import html
import json
import math
import re
import time
import uuid

import streamlit as st

SMS_MAX_BYTES = 90      # 국내 단문 SMS: 90바이트 (한글 1자 = 2바이트, cp949 기준)
LMS_MAX_BYTES = 2000    # 국내 장문 LMS: 2,000바이트
COUNTDOWN_SEC = 10

DIGIT_WORD = {"0": "공", "1": "하나", "2": "둘", "3": "삼", "4": "사", "5": "오", "6": "육", "7": "칠", "8": "팔", "9": "구"}

MECH_SHORT = {
    "neuro": "신경독", "hemo": "혈액·세포독", "cardio": "심장독", "allergen": "독·알레르기",
    "contact": "접촉 피부독", "cyto": "세포독", "infect": "감염(SFTS)", "mild": "경미",
}

# 구급대·병원이 출동 전에 미리 준비해야 할 것 (독성원별)
PREP_NEED = {
    "salmosa": "뱀 항독소(살모사류) 보유 응급실 수배",
    "kkachi": "뱀 항독소(살모사류) 보유 응급실 수배 · 신경 증상 감시",
    "yuhyeol": "유혈목이: 살모사 항독소 효과 기대 어려움 · 응고장애 치료 가능 응급실",
    "hornet": "아나필락시스 대응(에피네프린) 준비",
    "tick": "SFTS 검사 가능 병원 · 진드기 제거",
    "paederus": "일반 피부 처치",
    "ot": "일반 피부 처치",
    "hwansam": "알레르기 처치",
    "cheonnam": "기도 부종 대응 준비",
    "tugu": "심전도 감시·부정맥 치료 가능 응급실",
    "nomura": "해파리 쏘임 처치 · 전신 반응 대응",
    "bluering": "해독제 없음 → 인공호흡·기도 확보 장비 준비",
    "other": "일반 처치",
}


# ════════════════════════════════════════════════════════════════════════
# 1. 신고 전문(페이로드) 조립
# ════════════════════════════════════════════════════════════════════════
def nbytes(text: str) -> int:
    """국내 SMS 과금 기준 바이트 수 (cp949: 한글 2바이트, 영문·숫자 1바이트)."""
    return len(text.encode("cp949", errors="replace"))


def digits_spoken(text: str) -> str:
    """숫자를 한 자리씩 무전식으로 읽기: '5421' → '오 사 둘 하나'."""
    return " ".join(DIGIT_WORD.get(ch, ch) for ch in text if ch.strip())


def npn_spoken(npn: str | None) -> str:
    if not npn:
        return "확인 불가"
    parts = npn.split()
    return f"{parts[0]}, {digits_spoken(parts[1])}, {digits_spoken(parts[2])}"


def map_link(lat: float, lon: float) -> str:
    """온라인이 복구되면 바로 열리는 지도 좌표 링크 (카카오맵 좌표 링크 형식)."""
    return f"https://map.kakao.com/link/map/구조지점,{lat:.5f},{lon:.5f}"


def build_sms_short(ctx: dict) -> str:
    """단문 SMS(90바이트) 한 통에 들어가도록 우선순위가 낮은 항목부터 줄여 나간다."""
    top = ctx["causes"][0]
    npn = ctx["npn"].replace(" ", "") if ctx["npn"] else "지점번호없음"
    sym = ctx["symptoms"][0] if ctx["symptoms"] else ""
    parts = ["[119독성중독]", npn, f"{ctx['lat']:.4f},{ctx['lon']:.4f}", f"{top['name']}{top['prob']:.0%}",
             f"L{ctx['level']}", sym, ctx.get("elapsed_short", "")]
    parts = [p for p in parts if p]
    must = 4   # 헤더 · 지점번호 · 좌표 · 추정원인은 반드시 유지
    while nbytes(" ".join(parts)) > SMS_MAX_BYTES and len(parts) > must:
        parts.pop()
    text = " ".join(parts)
    while nbytes(text) > SMS_MAX_BYTES:     # 그래도 넘치면 원인 이름을 줄임
        text = text[:-1]
    return text


def build_lms(ctx: dict) -> str:
    """장문 LMS: 구조대원용 표준화 신고 전문 (이 프로젝트가 설계한 형식)."""
    c = ctx["causes"]
    lines = [
        "[긴급구조요청-독성중독]",
        f"■위치(국가지점번호): {ctx['npn'] or '범위 밖'}",
        f"■좌표(WGS84): {ctx['lat']:.5f}, {ctx['lon']:.5f} / 해발 {ctx['alt']:.0f}m",
        f"■지도: {map_link(ctx['lat'], ctx['lon'])}",
        f"■추정원인: {c[0]['name']} {c[0]['contact']} 추정({c[0]['prob']:.0%}) - {c[0]['mech']}",
    ]
    if len(c) > 1:
        lines.append("  그외: " + ", ".join(f"{x['name']}({x['prob']:.0%})" for x in c[1:3]))
    lines += [
        f"■위급도: 레벨{ctx['level']} {ctx['level_name']}",
        "■증상: " + (", ".join(ctx["symptoms"]) if ctx["symptoms"] else "특이 증상 없음"),
        "■환자: " + ", ".join(ctx["profile"]),
        f"■발생: {ctx['elapsed']} / 부위: {ctx['part']}",
        f"■요청: {PREP_NEED.get(c[0]['key'], '일반 처치')}",
        f"■발신: 독성생물 응급판별 앱(오프라인) {ctx['now']:%m-%d %H:%M}",
    ]
    text = "\n".join(lines)
    while nbytes(text) > LMS_MAX_BYTES:
        text = text[:-1]
    return text


def build_tts(ctx: dict) -> str:
    c = ctx["causes"][0]
    sym = ", ".join(ctx["symptoms_plain"]) if ctx["symptoms_plain"] else "특이 증상 없음"
    prep = re.sub(r"\(.*?\)", "", PREP_NEED.get(c["key"], "일반 처치")).replace("·", ",").replace("→", ",")
    body = (
        f"긴급 구조 요청입니다. 환자가 독성 중독으로 말하기 어렵습니다. "
        f"현재 위치는 국가지점번호 {npn_spoken(ctx['npn'])} 입니다. "
        f"위도 {ctx['lat']:.4f}, 경도 {ctx['lon']:.4f}, 해발 {ctx['alt']:.0f}미터입니다. "
        f"추정 원인은 {c['name']}, 가능성 {c['prob'] * 100:.0f}퍼센트입니다. "
        f"증상은 {sym}입니다. 다친 지 {ctx['elapsed']}입니다. "
        f"요청 사항은 {prep} 입니다. "
    )
    return body + "다시 한 번 말씀드립니다. " + body


def build_packet(ctx: dict) -> dict:
    sms = build_sms_short(ctx)
    lms = build_lms(ctx)
    return dict(sms=sms, sms_bytes=nbytes(sms), lms=lms, lms_bytes=nbytes(lms), tts=build_tts(ctx),
                created=ctx["now"], ctx=ctx)


# ════════════════════════════════════════════════════════════════════════
# 2. 브라우저 측 버튼 (딥링크 · 복사 · 음성합성) — 외부 서버 없이 기기 안에서만 동작
# ════════════════════════════════════════════════════════════════════════
_BTN_CSS = """
<style>
.e119-wrap{display:flex;flex-direction:column;gap:10px;margin:6px 0 4px 0}
.e119-btn{display:block;width:100%;box-sizing:border-box;text-align:center;text-decoration:none!important;cursor:pointer;
  border-radius:14px;padding:16px 12px;font-size:1.08rem;font-weight:800;border:3px solid transparent;line-height:1.3}
.e119-sms{background:#B71C1C;color:#fff!important;border-color:#FFEB3B}
.e119-tel{background:#FFEB3B;color:#111!important;border-color:#B71C1C}
.e119-copy{background:#263238;color:#fff!important}
.e119-tts{background:#0D47A1;color:#fff!important}
.e119-off{background:#9E9E9E;color:#fff!important;cursor:not-allowed}
.e119-big{font-size:1.35rem;padding:24px 12px;animation:e119pulse 1.2s infinite}
@keyframes e119pulse{0%{box-shadow:0 0 0 0 rgba(255,235,59,.9)}70%{box-shadow:0 0 0 14px rgba(255,235,59,0)}100%{box-shadow:0 0 0 0 rgba(255,235,59,0)}}
.e119-note{font-size:.82rem;opacity:.8;text-align:center}
</style>
"""


def _js_str(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


def render_device_buttons(packet: dict, number: str | None, live: bool, big_sms: bool = False,
                          show_tel: bool = True, tel_number: str | None = "119"):
    """
    number: 문자를 받을 번호 (실제 모드 '119', 시뮬레이션 모드 테스트 번호, 없으면 None → 문자 버튼 비활성)
    live: 실제 119 연결 여부 (안내 문구용)
    """
    uid = uuid.uuid4().hex[:8]
    body = packet["lms"]
    sms_label = "🚨 지금 즉시 119에 위치·증상 전송하기 (터치 1번)" if big_sms else "📩 119에 위치·독성정보 문자 즉시 발송"
    if not live and number:
        sms_label = f"🧪 테스트 번호({html.escape(number)})로 문자 보내 보기"
    parts = [_BTN_CSS, f'<div class="e119-wrap" id="e119-{uid}">']
    if number:
        cls = "e119-btn e119-sms" + (" e119-big" if big_sms else "")
        parts.append(f'<a class="{cls}" id="sms-{uid}" href="sms:{html.escape(number)}">{sms_label}</a>')
    else:
        parts.append('<span class="e119-btn e119-off">📩 문자 발송 꺼짐 (안전 시뮬레이션 모드)</span>')
    if show_tel:
        if tel_number:
            parts.append(f'<a class="e119-btn e119-tel" href="tel:{html.escape(tel_number)}">📞 {html.escape(tel_number)} 음성 통화 연결</a>')
        else:
            parts.append('<span class="e119-btn e119-off">📞 통화 연결 꺼짐 (안전 시뮬레이션 모드)</span>')
    parts.append(f'<button class="e119-btn e119-copy" id="copy-{uid}">📋 구조 패킷 원클릭 복사</button>')
    parts.append(f'<button class="e119-btn e119-tts" id="tts-{uid}">🔊 119 대원에게 내 위치·증상 음성으로 대신 읽어주기</button>')
    parts.append(f'<div class="e119-note" id="note-{uid}">문자 창이 열리면 내용을 확인하고 \'보내기\'를 누르세요. 휴대폰 보안상 자동 발송은 되지 않아요.</div>')
    parts.append("</div>")
    script = f"""
<script>
(function(){{
  const body = {_js_str(body)};
  const tts = {_js_str(packet["tts"])};
  const num = {_js_str(number or "")};
  const ua = navigator.userAgent || "";
  const isIOS = /iPad|iPhone|iPod/.test(ua) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  const a = document.getElementById("sms-{uid}");
  if (a && num) {{ a.href = "sms:" + num + (isIOS ? "&body=" : "?body=") + encodeURIComponent(body); }}
  const note = document.getElementById("note-{uid}");
  const c = document.getElementById("copy-{uid}");
  if (c) c.onclick = function(){{
    const done = function(){{ c.textContent = "✅ 복사됨 — 메신저·문자에 붙여넣기 하세요"; }};
    if (navigator.clipboard && window.isSecureContext) {{
      navigator.clipboard.writeText(body).then(done).catch(function(){{ fallback(); }});
    }} else {{ fallback(); }}
    function fallback(){{
      const t = document.createElement("textarea"); t.value = body; document.body.appendChild(t);
      t.select(); try {{ document.execCommand("copy"); done(); }} catch(e) {{}} document.body.removeChild(t);
    }}
  }};
  const s = document.getElementById("tts-{uid}");
  if (s) s.onclick = function(){{
    if (!("speechSynthesis" in window)) {{ note.textContent = "이 브라우저는 음성합성을 지원하지 않아요."; return; }}
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(tts);
    u.lang = "ko-KR"; u.rate = 0.9; u.pitch = 1.0; u.volume = 1.0;
    const pick = function(){{
      const v = window.speechSynthesis.getVoices().find(function(x){{ return (x.lang || "").toLowerCase().startsWith("ko"); }});
      if (v) u.voice = v; else note.textContent = "한국어 음성이 없으면 기기 설정에서 한국어 음성을 내려받아 주세요.";
      window.speechSynthesis.speak(u);
      s.textContent = "🔊 읽는 중… (스피커폰으로 119와 통화하면서 누르세요)";
      u.onend = function(){{ s.textContent = "🔊 119 대원에게 내 위치·증상 음성으로 대신 읽어주기"; }};
    }};
    if (window.speechSynthesis.getVoices().length) pick(); else {{ window.speechSynthesis.onvoiceschanged = pick; setTimeout(pick, 400); }}
  }};
}})();
</script>
"""
    st.html("".join(parts) + script, unsafe_allow_javascript=True)


# ════════════════════════════════════════════════════════════════════════
# 3. 초고대비 위치 카드 · 신고 전문 상자
# ════════════════════════════════════════════════════════════════════════
def render_location_card(ctx: dict, level: int):
    bg, fg, border = ("#FFEB3B", "#000000", "#D50000") if level == 1 else ("#FFF59D", "#000000", "#E65100")
    st.markdown(
        f'<div style="background:{bg};color:{fg};border:6px solid {border};border-radius:18px;padding:14px 10px;'
        f'text-align:center;margin:8px 0">'
        f'<div style="font-size:1rem;font-weight:800">📍 구조대에 불러 줄 내 위치 (국가지점번호)</div>'
        f'<div style="font-size:clamp(2rem,10vw,3.2rem);font-weight:900;letter-spacing:2px;white-space:nowrap;'
        f'font-family:ui-monospace,Menlo,monospace">{ctx["npn"] or "범위 밖"}</div>'
        f'<div style="font-size:1.05rem;font-weight:800">N {ctx["lat"]:.5f}° · E {ctx["lon"]:.5f}° · 해발 {ctx["alt"]:.0f} m</div>'
        f'</div>', unsafe_allow_html=True)


def render_payload_boxes(packet: dict):
    with st.expander("📨 119 긴급 문자 내용 (자동 완성)", expanded=False):
        st.markdown(f"**단문 SMS** · {packet['sms_bytes']}/{SMS_MAX_BYTES}바이트 · 데이터가 안 터져도 2G·음성망으로 전송되는 1통짜리 요약")
        st.code(packet["sms"], language=None, wrap_lines=True)
        st.markdown(f"**장문 LMS** · {packet['lms_bytes']}/{LMS_MAX_BYTES}바이트 · 문자 버튼을 누르면 이 내용이 채워져요")
        st.code(packet["lms"], language=None, wrap_lines=True)


# ════════════════════════════════════════════════════════════════════════
# 4. 오프라인 지도 (UTM-K 평면 + 국가지점번호 100km 격자, 외부 지도 타일 없음)
# ════════════════════════════════════════════════════════════════════════
def offline_map_svg(lat, lon, proj, polygons, grid_x="가나다라마바사", grid_y="가나다라마바사아",
                    origin=(700_000.0, 1_300_000.0), center=None, width=340) -> str:
    pts_all = [proj(a, b) for poly in polygons for (a, b) in poly]
    e_min = min(p[0] for p in pts_all) - 30_000
    e_max = max(p[0] for p in pts_all) + 30_000
    n_min = min(p[1] for p in pts_all) - 30_000
    n_max = max(p[1] for p in pts_all) + 30_000
    sc = width / (e_max - e_min)
    h = (n_max - n_min) * sc

    def xy(e, n):
        return (e - e_min) * sc, (n_max - n) * sc

    out = [f'<svg viewBox="0 0 {width:.0f} {h:.0f}" width="100%" xmlns="http://www.w3.org/2000/svg" '
           f'style="background:#0B1A2A;border-radius:12px">']
    e0, n0 = origin
    for i in range(len(grid_x) + 1):
        e = e0 + i * 100_000
        if e_min <= e <= e_max:
            x, _ = xy(e, n_min)
            out.append(f'<line x1="{x:.1f}" y1="0" x2="{x:.1f}" y2="{h:.0f}" stroke="#1E3A5F" stroke-width="1"/>')
    for j in range(len(grid_y) + 1):
        n = n0 + j * 100_000
        if n_min <= n <= n_max:
            _, y = xy(e_min, n)
            out.append(f'<line x1="0" y1="{y:.1f}" x2="{width}" y2="{y:.1f}" stroke="#1E3A5F" stroke-width="1"/>')
    for i, gx in enumerate(grid_x):
        for j, gy in enumerate(grid_y):
            ec, nc = e0 + i * 100_000 + 50_000, n0 + j * 100_000 + 50_000
            if e_min < ec < e_max and n_min < nc < n_max:
                x, y = xy(ec, nc)
                out.append(f'<text x="{x:.1f}" y="{y:.1f}" fill="#2F5A85" font-size="9" text-anchor="middle">{gx}{gy}</text>')
    for poly in polygons:
        d = " ".join(f"{xy(*proj(a, b))[0]:.1f},{xy(*proj(a, b))[1]:.1f}" for (a, b) in poly)
        out.append(f'<polygon points="{d}" fill="#22384F" stroke="#5DA9E9" stroke-width="1.2"/>')
    px, py = xy(*proj(lat, lon))
    if center:
        cx, cy = xy(*proj(center[1], center[2]))
        out.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{cx:.1f}" y2="{cy:.1f}" stroke="#4FC3F7" stroke-dasharray="4 3" stroke-width="1.5"/>')
        out.append(f'<rect x="{cx - 5:.1f}" y="{cy - 5:.1f}" width="10" height="10" fill="#4FC3F7"/>')
        out.append(f'<text x="{cx + 8:.1f}" y="{cy + 4:.1f}" fill="#B3E5FC" font-size="10">{html.escape(center[0])}</text>')
    out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="13" fill="none" stroke="#FF5252" stroke-width="2">'
               f'<animate attributeName="r" from="6" to="18" dur="1.4s" repeatCount="indefinite"/>'
               f'<animate attributeName="opacity" from="1" to="0" dur="1.4s" repeatCount="indefinite"/></circle>')
    out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5" fill="#FF1744" stroke="#fff" stroke-width="1.5"/>')
    out.append("</svg>")
    return "".join(out)


# ════════════════════════════════════════════════════════════════════════
# 5. 119 구급상황관리센터 수신 단말기 시뮬레이터
# ════════════════════════════════════════════════════════════════════════
def dispatch_plan(ctx: dict) -> list:
    eco = ctx["eco_key"]
    if eco == "forest":
        team = "관할 산악구조대 + 119 구급대"
        if ctx["alt"] >= 500:
            team += " (해발 고도 고려 소방헬기 출동 검토)"
    elif eco == "coast":
        team = "119 수난구조대·해경 협조 + 119 구급대"
    elif eco == "water":
        team = "119 구급대 (수변 지역 진입)"
    else:
        team = "관할 119 안전센터 구급대"
    top = ctx["causes"][0]
    hosp = ctx.get("center_name", "최근접 응급의료센터")
    return [
        ("+0초", f"문자 신고 수신 · 국가지점번호 {ctx['npn']} → 구조 지점 즉시 확정"),
        ("+3초", f"독성 정보 판독: {top['name']} {top['prob']:.0%} ({top['mech']}) · 위급도 레벨 {ctx['level']}"),
        ("+6초", f"출동 지령 ①: {team}"),
        ("+9초", f"출동 지령 ②: {PREP_NEED.get(top['key'], '일반 처치')} → {hosp} 사전 연락 (시연용 가상 매칭)"),
        ("+12초", "구급대 단말 전달: " + ("금기 — 상처 째기·빨기·꽉 묶기 금지" if top["key"] in ("salmosa", "kkachi", "yuhyeol")
                                     else "금기 사항 및 응급처치 지침 동봉")),
    ]


def render_simulator(packet: dict, proj, polygons, center=None):
    ctx = packet["ctx"]
    st.markdown(
        '<div style="background:#101418;color:#E0F2F1;border:2px solid #FF5252;border-radius:14px;padding:12px 14px;margin-top:10px">'
        '<div style="font-weight:900;font-size:1.05rem">📟 소방청 119 구급상황관리센터 수신 단말기 <span style="color:#FFB300">(시뮬레이션)</span></div>'
        f'<div style="font-size:.85rem;opacity:.85">수신 {packet["created"]:%H:%M:%S} · 매체 LMS {packet["lms_bytes"]}바이트 · '
        f'단문 백업 {packet["sms_bytes"]}바이트</div></div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("**수신 전문**")
        st.code(packet["lms"], language=None, wrap_lines=True)
    with c2:
        st.markdown("**구조 지점** (오프라인 UTM-K 지도 · 국가지점번호 격자)")
        st.markdown(offline_map_svg(ctx["lat"], ctx["lon"], proj, polygons, center=center), unsafe_allow_html=True)
    st.markdown("**상황실 자동 대응 로그**")
    for t, msg in dispatch_plan(ctx):
        st.markdown(f"`{t}` {msg}")
    st.markdown("**왜 위치와 함께 'AI 독성 정보'를 보내야 할까요?**")
    top = ctx["causes"][0]
    st.markdown(
        "| | 위치만 받은 경우 | 위치 + 독성 정보를 받은 경우 |\n|---|---|---|\n"
        "| 출동 | 위치 확인 후 일반 구급대 | 지형에 맞는 구조대 즉시 편성 |\n"
        f"| 병원 선정 | 이송 중 원인 파악 → 병원 재선정 | 출동 전 '{PREP_NEED.get(top['key'], '일반 처치')}' 가능한 곳 수배 |\n"
        "| 현장 처치 | 원인 모름 → 일반 처치 | 금기(째기·빨기·꽉 묶기 등) 미리 안내 |\n"
        "| 환자가 말을 못 할 때 | 정보 전달 불가 | 문자·음성 대리 신고로 전달 |")
    st.caption("병원 매칭과 출동 지령은 시연용 가상 시나리오입니다. 실제 119 상황실 시스템과 연결되어 있지 않습니다.")


# ════════════════════════════════════════════════════════════════════════
# 6. 통합 렌더러
# ════════════════════════════════════════════════════════════════════════
def _state() -> dict:
    if "e119" not in st.session_state:
        st.session_state["e119"] = {}
    return st.session_state["e119"]


def _transmit():
    s = _state()
    s["transmitted"] = time.time()
    s["cancelled"] = False


def _cancel():
    s = _state()
    s["cancelled"] = True
    st.session_state["e119_real"] = False


def _restart_countdown():
    s = _state()
    s.update(start=time.time(), cancelled=False, expired=False, transmitted=None)


def render_emergency(ctx: dict, level: int, proj, polygons, center=None, allow_real: bool = True):
    """레벨 1·2 긴급 구조 모듈 전체를 그린다. ctx는 app.py가 만든 신고 정보."""
    s = _state()
    packet = build_packet(ctx)
    case_id = f"{level}|{ctx['causes'][0]['key']}|{ctx['npn']}"
    if s.get("case") != case_id:
        s.clear()
        s.update(case=case_id, start=time.time(), cancelled=False, expired=False, transmitted=None)

    real = bool(allow_real and st.session_state.get("e119_real", False))
    head_bg = "#B71C1C" if level == 1 else "#E65100"
    title = "🚨 긴급 구조 모드 — 지금 119에 알리세요" if level == 1 else "🚑 응급실 이동 · 119 신고 준비"
    st.markdown(
        f'<div style="background:{head_bg};color:#fff;border-radius:16px;padding:14px 16px;margin:4px 0 6px 0;'
        f'border:4px solid #FFEB3B"><div style="font-size:1.35rem;font-weight:900">{title}</div>'
        f'<div style="font-size:.95rem;margin-top:4px">{"실제 119 연결 켜짐 — 누르면 실제 신고 창이 열립니다" if real else "🧪 안전 시뮬레이션 모드 — 실제 119로 보내지지 않아요"}</div></div>',
        unsafe_allow_html=True)

    render_location_card(ctx, level)

    if level == 1 and not s.get("cancelled") and not s.get("transmitted"):
        _countdown_fragment(real)

    if real:
        render_device_buttons(packet, number="119", live=True, big_sms=(level == 1), tel_number="119")
    else:
        if st.button("🚨 지금 즉시 119에 위치·증상 전송하기 (터치 1번)", key="e119_send", type="primary",
                     on_click=_transmit, width="stretch"):
            pass
        test_no = "".join(ch for ch in st.session_state.get("e119_test_no", "") if ch.isdigit())
        render_device_buttons(packet, number=test_no or None, live=False, big_sms=False,
                              tel_number=test_no or None)

    c1, c2 = st.columns(2)
    c1.button("🧪 테스트 모드 / 취소 (오신고 방지)", key="e119_cancel", on_click=_cancel, width="stretch")
    if s.get("cancelled") or s.get("expired") or s.get("transmitted"):
        c2.button("⏱️ 카운트다운 다시 시작", key="e119_restart", on_click=_restart_countdown, width="stretch")
    if s.get("cancelled"):
        st.info("자동 전송을 취소했어요. 필요하면 위 버튼으로 언제든 직접 신고할 수 있어요.")
    if s.get("expired") and real and not s.get("transmitted"):
        st.warning("⏰ 10초가 지났어요. 빨간 문자 버튼을 눌러 119 문자 창을 여세요. (휴대폰은 자동 발송을 막아요)")

    render_payload_boxes(packet)
    with st.expander("⚙️ 신고 연결 설정 (시연·안전장치)"):
        if allow_real:
            st.toggle("⚠️ 실제 119 연결 사용 (켜면 실제 신고 문자 창이 열립니다)", key="e119_real")
        else:
            st.caption("🔒 온라인 체험판에서는 오신고를 막기 위해 실제 119 문자 연결을 꺼 두었어요. (기기 실행 시 사용 가능)")
        st.text_input("시연용 테스트 번호 (선택 · 예: 본인 휴대폰 번호)", key="e119_test_no",
                      help="안전 시뮬레이션 모드에서 문자·전화 버튼이 이 번호로 연결됩니다.")
        st.caption("숨쉬기 힘든 실제 응급 상황이라면 화면 맨 위 '바로 119' 버튼으로 언제든 전화할 수 있어요.")

    if s.get("transmitted") and not real:
        render_simulator(packet, proj, polygons, center=center)
    return packet


def _countdown_fragment(real: bool):
    @st.fragment(run_every=1.0)
    def _tick():
        s = _state()
        if s.get("cancelled") or s.get("transmitted"):
            return
        remaining = max(0.0, COUNTDOWN_SEC - (time.time() - s.get("start", time.time())))
        msg = (f"⏱️ {math.ceil(remaining)}초 뒤 상황실 시뮬레이터로 자동 전송 — 잘못 눌렀다면 '취소'를 누르세요"
               if not real else f"⏱️ {math.ceil(remaining)}초 — 아래 빨간 버튼을 눌러 119 문자 창을 여세요")
        st.progress(remaining / COUNTDOWN_SEC, text=msg)
        if remaining <= 0 and not s.get("expired"):
            s["expired"] = True
            if not real:
                s["transmitted"] = time.time()
            st.rerun()

    _tick()
