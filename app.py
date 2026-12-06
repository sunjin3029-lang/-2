from __future__ import annotations

import io
import re
import fitz  # PyMuPDF
import numpy as np
import requests
import streamlit as st
from PIL import Image

st.set_page_config(page_title="모의고사 문항 크롭기", page_icon="✂️", layout="centered")

DIRECT_MOGO_BASE = "https://mangom72.github.io/Direct-mogo/data"
HEADER_KEYWORDS = ("영역", "교시", "학년도", "학력평가", "모의평가", "수학능력시험", "성명", "수험번호")
FOOTER_KEYWORDS = ("확인 사항", "답안지", "이 문제지에 관한 저작권")
GRADE_TAG = {"고1": "G1", "고2": "G2", "고3": "G3"}
SUBJ_TAG = {"국어": "KOR", "수학": "MATH", "영어": "ENG", "한국사": "HIST"}


# ---------------------------------------------------------
# 0. 선택적 가족 전용 비밀번호 잠금 (Streamlit Secrets 설정 시 자동 활성)
# ---------------------------------------------------------
def check_access_code():
    try:
        app_pw = st.secrets.get("APP_PASSWORD", "")
    except Exception:
        app_pw = ""
    if not app_pw:
        return
    if st.session_state.get("authed"):
        return
    st.title("🔒 모의고사 문항 크롭기")
    pw = st.text_input("접속 비밀번호를 입력하세요", type="password")
    if st.button("입장", type="primary", use_container_width=True):
        if pw == str(app_pw):
            st.session_state["authed"] = True
            st.rerun()
        else:
            st.error("비밀번호가 일치하지 않습니다.")
    st.stop()


# ---------------------------------------------------------
# 1. 초고속 모의고사 PDF 조회 및 캐싱
# ---------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_json(url: str) -> dict | list:
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_pdf_bytes(url: str) -> bytes:
    resp = requests.get(url.strip(), headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    resp.raise_for_status()
    if not resp.content.startswith(b"%PDF"):
        raise ValueError("유효한 PDF 파일이 아닙니다. 직접 PDF 링크인지 확인해 주세요.")
    return resp.content


def get_exam_pdf(grade: str, year: str, month: str, subject: str) -> tuple[bytes, str]:
    target_map = {"고1": "D100", "고2": "D200", "고3": "D300"}
    target_cd = target_map[grade]
    month_num = int(re.sub(r"[^0-9]", "", month))
    is_suneung = "수능" in month

    idx_data = fetch_json(f"{DIRECT_MOGO_BASE}/index.json")
    grade_obj = next((g for g in idx_data.get("grades", []) if g.get("code") == target_cd), None)
    if not grade_obj:
        raise RuntimeError(f"인덱스에서 학년({grade}) 정보를 찾지 못했습니다.")

    subjects = []
    for gr in grade_obj.get("groups", []):
        for v in gr.values():
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, dict) and any(k in item for k in ("id", "name", "title")):
                        subjects.append(item)

    def get_name(s):
        return str(s.get("name") or s.get("title") or s.get("label") or "").strip()

    subj_obj = next((s for s in subjects if get_name(s) == subject), None)
    if not subj_obj:
        subj_obj = next((s for s in subjects if subject in get_name(s)), None)
    if not subj_obj:
        raise RuntimeError(f"'{grade} {subject}' 과목을 찾지 못했습니다.")

    sub_path = subj_obj.get("path") or subj_obj.get("file") or f"{target_cd}/{subj_obj['id']}.json"
    if sub_path.startswith("http"):
        sub_url = sub_path
    else:
        sub_path = sub_path.lstrip("/")
        if sub_path.startswith("data/"):
            sub_path = sub_path[5:]
        sub_url = f"{DIRECT_MOGO_BASE}/{sub_path}"

    sub_data = fetch_json(sub_url)
    papers = sub_data.get("papers") if isinstance(sub_data, dict) else sub_data

    def parse_ym(p):
        d = str(p.get("date") or "")
        nums = re.findall(r"\d+", d)
        if len(nums) >= 2:
            return nums[0], int(nums[1])
        if len(nums) == 1 and len(nums[0]) >= 6:
            return nums[0][:4], int(nums[0][4:6])
        return str(p.get("year") or ""), 0

    def score_paper(p):
        url = p.get("problem") or p.get("question") or ""
        if not url:
            return -1
        title = str(p.get("title") or "")
        py, pm = parse_ym(p)
        p_year = str(p.get("year") or py)
        p_syear = str(p.get("schoolYear") or "")

        month_ok = (pm == month_num) or (f"{month_num}월" in title)
        if is_suneung and grade == "고3":
            month_ok = month_ok or ("수능" in title) or ("수학능력" in title)
        if not month_ok:
            return -1

        score = 0
        if is_suneung and grade == "고3":
            if p_syear == year:
                score += 100
            elif py == year or p_year == year:
                score += 80
            else:
                return -1
            if "수능" in title or "수학능력" in title:
                score += 20
        else:
            if py == year or p_year == year:
                score += 100
            elif p_syear == year:
                score += 60
            else:
                return -1

        if "짝수" in title or "even" in url.lower():
            score -= 10
        return score

    ranked = sorted([(score_paper(p), p) for p in papers], key=lambda x: x[0], reverse=True)
    if not ranked or ranked[0][0] < 0:
        raise RuntimeError(f"{year}년 {month} {grade} {subject} 시험지를 찾지 못했습니다.")

    best = ranked[0][1]
    pdf_url = best.get("problem") or best.get("question")
    return fetch_pdf_bytes(pdf_url), str(best.get("title") or "")


# ---------------------------------------------------------
# 2. 한국 2단 시험지 정밀 크롭 엔진 (OpenCV 없이 PIL + NumPy 경량 처리)
# ---------------------------------------------------------
def detect_page_layout(page: fitz.Page):
    w, h = page.rect.width, page.rect.height
    split_x = w * 0.5
    header_y = h * 0.08
    footer_y = h * 0.925

    best_v_len = 0
    horiz_lines = []
    bottom_boxes = []

    for d in page.get_drawings():
        dr = d["rect"]
        if dr.width < 4 and dr.height > h * 0.35 and (w * 0.44 <= (dr.x0 + dr.x1) / 2 <= w * 0.56):
            if dr.height > best_v_len:
                best_v_len = dr.height
                split_x = (dr.x0 + dr.x1) / 2

        if dr.y0 > h * 0.88 and dr.height < 50 and dr.x0 < w * 0.58 and dr.x1 > w * 0.42:
            bottom_boxes.append(dr.y0)

        for item in d.get("items", []):
            kind = item[0]
            if kind == "l":
                p1, p2 = item[1], item[2]
                if abs(p1.x - p2.x) < 2.5 and abs(p1.y - p2.y) > h * 0.35:
                    mx = (p1.x + p2.x) / 2
                    if w * 0.44 <= mx <= w * 0.56 and abs(p1.y - p2.y) > best_v_len:
                        best_v_len = abs(p1.y - p2.y)
                        split_x = mx
                elif abs(p1.y - p2.y) < 2.5:
                    horiz_lines.append((min(p1.x, p2.x), max(p1.x, p2.x), (p1.y + p2.y) / 2))
            elif kind == "re":
                rr = item[1]
                if rr.height < 4:
                    horiz_lines.append((rr.x0, rr.x1, rr.y1))
                elif rr.width < 4 and rr.height > h * 0.35:
                    mx = (rr.x0 + rr.x1) / 2
                    if w * 0.44 <= mx <= w * 0.56 and rr.height > best_v_len:
                        best_v_len = rr.height
                        split_x = mx

    for x0, x1, y in horiz_lines:
        if x0 < split_x - 25 and x1 > split_x + 25 and (x1 - x0) > w * 0.5:
            if h * 0.03 <= y <= h * 0.18:
                header_y = max(header_y, y + 6)
            elif h * 0.88 <= y <= h * 0.97:
                footer_y = min(footer_y, y - 6)

    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            x0, y0, x1, y1 = line["bbox"]
            txt = "".join(span["text"] for span in line["spans"]).strip()
            if not txt:
                continue
            if y1 < h * 0.16 and any(kw in txt for kw in HEADER_KEYWORDS):
                header_y = max(header_y, y1 + 14)
            if y0 > h * 0.88:
                is_page_num = bool(re.fullmatch(r"[\d\s/\-·]+", txt)) and (x0 < split_x + 55 and x1 > split_x - 55)
                if is_page_num or any(kw in txt for kw in FOOTER_KEYWORDS):
                    footer_y = min(footer_y, y0 - 6)

    if bottom_boxes:
        footer_y = min(footer_y, min(bottom_boxes) - 6)

    return split_x, header_y, footer_y


def trim_whitespace(img: Image.Image, pad_y: int = 22, pad_x: int | None = None) -> Image.Image | None:
    rgb = np.array(img.convert("RGB"))
    gray = np.array(img.convert("L"))
    mask = gray < 240
    non_white_rows = np.where(np.any(mask, axis=1))[0]
    non_white_cols = np.where(np.any(mask, axis=0))[0]
    if len(non_white_rows) < 5 or len(non_white_cols) < 5:
        return None

    y0 = max(0, int(non_white_rows[0]) - pad_y)
    y1 = min(rgb.shape[0], int(non_white_rows[-1]) + pad_y + 1)
    if pad_x is not None:
        x0 = max(0, int(non_white_cols[0]) - pad_x)
        x1 = min(rgb.shape[1], int(non_white_cols[-1]) + pad_x + 1)
        return Image.fromarray(rgb[y0:y1, x0:x1])
    return Image.fromarray(rgb[y0:y1, :])


def stitch_vertical(images: list[Image.Image], gap: int = 20) -> Image.Image:
    max_w = max(im.width for im in images)
    total_h = sum(im.height for im in images) + gap * (len(images) - 1)
    canvas = Image.new("RGB", (max_w, total_h), (255, 255, 255))
    y = 0
    for im in images:
        canvas.paste(im, (0, y))
        y += im.height + gap
    return canvas


def region_has_real_content(page: fitz.Page, x0: float, x1: float, y0: float, y1: float) -> bool:
    if y1 - y0 < 18:
        return False
    clip = fitz.Rect(x0, y0, x1, y1)
    txt = page.get_text("text", clip=clip).strip()
    if txt and not any(kw in txt for kw in HEADER_KEYWORDS):
        if len(re.sub(r"\s+", "", txt)) >= 2:
            return True
    for img_info in page.get_image_info(xrefs=False):
        if fitz.Rect(img_info["bbox"]).intersects(clip):
            return True
    return False


def parse_exam_markers(doc: fitz.Document):
    col_geoms = {}
    raw_markers = []
    q_re = re.compile(r"^\s*(\d{1,2})\.(?:\s|$)")
    p_re = re.compile(r"^\s*\[\s*(\d{1,2})\s*[~～\-–]\s*(\d{1,2})\s*\]")

    for p_idx in range(len(doc)):
        page = doc[p_idx]
        w, h = page.rect.width, page.rect.height
        split_x, header_y, footer_y = detect_page_layout(page)
        col_geoms[(p_idx, 0)] = (max(12, w * 0.03), split_x - 4, header_y, footer_y)
        col_geoms[(p_idx, 1)] = (split_x + 4, min(w - 12, w * 0.97), header_y, footer_y)

        lines_by_col = {0: [], 1: []}
        for block in page.get_text("dict")["blocks"]:
            if block["type"] != 0:
                continue
            for line in block["lines"]:
                x0, y0, x1, y1 = line["bbox"]
                if y0 < header_y - 2 or y1 > footer_y + 2:
                    continue
                text = "".join(span["text"] for span in line["spans"]).strip()
                if not text:
                    continue
                col = 0 if ((x0 + x1) / 2) < split_x else 1
                lines_by_col[col].append((y0, x0, text))

        for col in (0, 1):
            col_lines = sorted(lines_by_col[col], key=lambda t: (round(t[0], 1), t[1]))
            if not col_lines:
                continue
            min_x = min(x0 for _, x0, _ in col_lines)

            for y0, x0, text in col_lines:
                if x0 > min_x + 24:
                    continue
                pm = p_re.match(text)
                if pm:
                    s_q, e_q = int(pm.group(1)), int(pm.group(2))
                    if 1 <= s_q < e_q <= 45:
                        raw_markers.append({"type": "passage", "start": s_q, "end": e_q, "pos": (p_idx, col, y0)})
                        continue
                qm = q_re.match(text)
                if qm:
                    q_num = int(qm.group(1))
                    if 1 <= q_num <= 45:
                        raw_markers.append({"type": "question", "num": q_num, "pos": (p_idx, col, y0)})

    markers = []
    last_q = 0
    for m in raw_markers:
        if m["type"] == "passage":
            markers.append(m)
        else:
            q = m["num"]
            if q > last_q or q in (1, 23, 35):
                markers.append(m)
                last_q = q
    return markers, col_geoms


def render_range(doc, start_pos, end_pos, col_geoms, dpi=250) -> Image.Image | None:
    p1, c1, y1 = start_pos
    p2, c2, y2 = end_pos
    start_seg = p1 * 2 + c1
    end_seg = min(p2 * 2 + c2, start_seg + 2)
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    slices = []

    for seg in range(start_seg, end_seg + 1):
        p_idx, c_idx = divmod(seg, 2)
        if p_idx >= len(doc):
            break
        x0, x1, hdr_y, ftr_y = col_geoms[(p_idx, c_idx)]
        cy0 = max(hdr_y, y1 - 8) if seg == start_seg else hdr_y
        cy1 = min(ftr_y, y2 - 6) if seg == end_seg else ftr_y
        if cy1 - cy0 < 15:
            continue
        if seg > start_seg and not region_has_real_content(doc[p_idx], x0, x1, cy0, cy1):
            continue

        pix = doc[p_idx].get_pixmap(matrix=mat, clip=fitz.Rect(x0, cy0, x1, cy1))
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        trimmed = trim_whitespace(img, pad_y=20, pad_x=None)
        if trimmed is not None:
            slices.append(trimmed)

    if not slices:
        return None
    merged = stitch_vertical(slices) if len(slices) > 1 else slices[0]
    return trim_whitespace(merged, pad_y=24, pad_x=28)


def crop_questions_from_bytes(
    pdf_bytes: bytes, target_nums: list[int], include_passage: bool = True, dpi: int = 250
) -> tuple[list[tuple[str, Image.Image]], list[str]]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    markers, col_geoms = parse_exam_markers(doc)
    if not markers:
        doc.close()
        raise RuntimeError("PDF에서 텍스트 문항 번호를 찾지 못했습니다. (스캔 이미지 PDF일 수 있습니다.)")

    last_page = len(doc) - 1
    end_of_doc = (last_page, 1, col_geoms[(last_page, 1)][3])
    results = []
    warnings = []

    for q_num in target_nums:
        q_indices = [i for i, m in enumerate(markers) if m["type"] == "question" and m["num"] == q_num]
        if not q_indices:
            warnings.append(f"{q_num}번 문항을 찾지 못했습니다.")
            continue

        for occ_idx, idx in enumerate(q_indices):
            start_pos = markers[idx]["pos"]
            end_pos = markers[idx + 1]["pos"] if idx + 1 < len(markers) else end_of_doc
            q_img = render_range(doc, start_pos, end_pos, col_geoms, dpi=dpi)
            if q_img is None:
                continue

            parts = []
            if include_passage:
                for p_i in range(idx - 1, max(-1, idx - 10), -1):
                    pm = markers[p_i]
                    if pm["type"] == "passage" and pm["start"] <= q_num <= pm["end"]:
                        p_end = markers[p_i + 1]["pos"] if p_i + 1 < len(markers) else start_pos
                        p_img = render_range(doc, pm["pos"], p_end, col_geoms, dpi=dpi)
                        if p_img is not None:
                            parts.append(p_img)
                        break

            parts.append(q_img)
            final_img = stitch_vertical(parts, gap=28) if len(parts) > 1 else parts[0]
            suffix = f"_opt{occ_idx+1}" if len(q_indices) > 1 else ""
            results.append((f"{q_num}{suffix}", final_img))

    doc.close()
    return results, warnings


def parse_batch_item(raw_item: str, default_subj: str):
    text = raw_item.strip()
    subj = default_subj
    m_subj = re.search(r"(국어|수학|영어|한국사)", text)
    if m_subj:
        subj = m_subj.group(1)
        text = text[:m_subj.start()] + " " + text[m_subj.end():]

    grade = None
    m_grade = re.search(r"(고[123])", text)
    if m_grade:
        grade = m_grade.group(1)
        text = text[:m_grade.start()] + " " + text[m_grade.end():]

    text = re.sub(r"\s+", " ", text).strip()

    m_csat = re.match(r"^(20\d{2}|\d{2})\s*(?:학년도|년)?\s*수능\s+(.+)$", text)
    m_ym = re.match(r"^(20\d{2}|\d{2})(\d{2})\s+(.+)$", text)
    m_kor = re.match(r"^(20\d{2}|\d{2})\s*(?:년|학년도)?\s*(\d{1,2})\s*(?:월|평|모평|학평)\s+(.+)$", text)

    if m_csat:
        yr_raw, rest = m_csat.groups()
        year = yr_raw if len(yr_raw) == 4 else f"20{yr_raw}"
        grade = grade or "고3"
        month, mo_tag = "11월(수능)", "CSAT"
    elif m_ym:
        yr_raw, mo_raw, rest = m_ym.groups()
        mo = int(mo_raw)
        if not (1 <= mo <= 12):
            raise ValueError(f"월 형식이 올바르지 않습니다: {raw_item}")
        year = yr_raw if len(yr_raw) == 4 else f"20{yr_raw}"
        grade = grade or "고3"
        month, mo_tag = ("11월(수능)", "11") if (mo == 11 and grade == "고3") else (f"{mo}월", f"{mo:02d}")
    elif m_kor:
        yr_raw, mo_raw, rest = m_kor.groups()
        mo = int(mo_raw)
        year = yr_raw if len(yr_raw) == 4 else f"20{yr_raw}"
        grade = grade or "고3"
        month, mo_tag = ("11월(수능)", "11") if (mo == 11 and grade == "고3") else (f"{mo}월", f"{mo:02d}")
    else:
        raise ValueError(f"형식을 이해하지 못했습니다: '{raw_item}' (예: 1903고1 34)")

    q_nums = [int(n) for n in re.findall(r"\d+", rest) if 1 <= int(n) <= 45]
    if not q_nums:
        raise ValueError(f"문항 번호가 없습니다: '{raw_item}'")

    return grade, year, month, subj, q_nums, mo_tag


def build_notes_pdf_bytes(page_items: list[tuple[str, Image.Image]], max_height_ratio: float = 0.58) -> bytes:
    pdf = fitz.open()
    A4_W, A4_H = 595, 842
    MARGIN = 40

    for header_text, img in page_items:
        page = pdf.new_page(width=A4_W, height=A4_H)
        page.insert_text((MARGIN, 30), header_text, fontsize=11, color=(0.4, 0.4, 0.4))

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        max_w = A4_W - MARGIN * 2
        max_h = A4_H * max_height_ratio
        scale = min(max_w / img.width, max_h / img.height)
        draw_w, draw_h = img.width * scale, img.height * scale

        x_start = (A4_W - draw_w) / 2
        page.insert_image(fitz.Rect(x_start, 44, x_start + draw_w, 44 + draw_h), stream=buf.getvalue())

    out_bytes = pdf.tobytes()
    pdf.close()
    return out_bytes


# ---------------------------------------------------------
# 3. 모바일 친화형 웹 UI
# ---------------------------------------------------------
check_access_code()

st.title("✂️ 모의고사 문항 자동 크롭")
st.caption("시험 코드와 번호만 적으면 필기 여백이 포함된 A4 PDF로 묶어 드립니다.")

tab1, tab2 = st.tabs(["🔎 여러 시험 한 번에 뽑기", "📂 내 PDF / 링크 직접 자르기"])

with tab1:
    raw_list = st.text_area(
        "뽑을 문제 목록 (다른 시험은 쉼표나 줄바꿈, 같은 시험 여러 문제는 띄어쓰기)",
        value="1903고1 34, 2211고2 23, 2406고3 32",
        height=100,
        help="예시: 25수능 34, 24 6평 32 33, 1903고1 국어 21",
    )
    c1, c2 = st.columns(2)
    with c1:
        default_subj = st.selectbox("기본 과목", ["영어", "국어", "수학", "한국사"])
    with c2:
        dpi_val = st.selectbox("해상도 (DPI)", [200, 250, 300], index=1)

    c3, c4 = st.columns(2)
    with c3:
        inc_passage = st.checkbox("공통지문 포함", value=True)
    with c4:
        file_name = st.text_input("PDF 파일명", value="모의고사_묶음")

    if st.button("🚀 PDF 만들기", type="primary", use_container_width=True, key="btn_batch"):
        entries = [e.strip() for e in re.split(r"[,;/\n]+", raw_list.strip()) if e.strip()]
        if not entries:
            st.warning("문제 목록을 입력해 주세요.")
        else:
            all_pages = []
            logs = []
            progress = st.progress(0, text="시험지를 찾는 중...")
            pdf_local_cache = {}

            for i, raw in enumerate(entries):
                progress.progress((i) / len(entries), text=f"처리 중 ({i+1}/{len(entries)}): {raw}")
                try:
                    grade, year, month, subj, q_nums, mo_tag = parse_batch_item(raw, default_subj)
                    key = (grade, year, month, subj)
                    if key not in pdf_local_cache:
                        pdf_local_cache[key] = get_exam_pdf(grade, year, month, subj)
                    pdf_bytes, title = pdf_local_cache[key]

                    cropped, warns = crop_questions_from_bytes(
                        pdf_bytes, q_nums, include_passage=inc_passage, dpi=dpi_val
                    )
                    for w in warns:
                        logs.append(f"⚠️ [{raw}] {w}")
                    for q_label, img in cropped:
                        header = f"{year}-{mo_tag} {GRADE_TAG[grade]} {SUBJ_TAG[subj]} | No. {q_label}"
                        all_pages.append((header, img))
                except Exception as e:
                    logs.append(f"⚠️ [{raw}] 건너뜀 → {e}")

            progress.progress(1.0, text="PDF 생성 완료!")
            if all_pages:
                safe = re.sub(r'[\\/:*?"<>|]', "_", file_name.strip()) or "모의고사_묶음"
                if not safe.lower().endswith(".pdf"):
                    safe += ".pdf"
                st.session_state["result_pdf"] = build_notes_pdf_bytes(all_pages)
                st.session_state["result_name"] = safe
                st.session_state["result_pages"] = all_pages
                st.session_state["result_logs"] = logs
            else:
                st.error("추출에 성공한 문항이 없습니다.")
                for msg in logs:
                    st.write(msg)

with tab2:
    src_mode = st.radio("PDF 입력 방식", ["내 기기 PDF 업로드", "PDF 주소(URL) 입력"], horizontal=True)
    uploaded_file = None
    direct_url = ""
    if src_mode == "내 기기 PDF 업로드":
        uploaded_file = st.file_uploader("모의고사 PDF 파일 선택", type=["pdf"])
    else:
        direct_url = st.text_input("직접 PDF 주소 (.pdf)")

    c1, c2 = st.columns(2)
    with c1:
        q_input = st.text_input("문항 번호 (예: 32, 34)", value="34")
    with c2:
        dpi_val2 = st.selectbox("해상도 (DPI)", [200, 250, 300], index=1, key="dpi2")

    inc_passage2 = st.checkbox("공통지문 포함", value=True, key="pass2")

    if st.button("🚀 PDF 만들기", type="primary", use_container_width=True, key="btn_direct"):
        nums = [int(n) for n in re.findall(r"\d+", q_input) if 1 <= int(n) <= 45]
        if not nums:
            st.warning("문항 번호를 숫자로 입력해 주세요.")
        else:
            try:
                with st.spinner("PDF를 분석하고 자르는 중..."):
                    if src_mode == "내 기기 PDF 업로드":
                        if not uploaded_file:
                            st.warning("PDF 파일을 먼저 업로드해 주세요.")
                            st.stop()
                        pdf_bytes = uploaded_file.read()
                        prefix = uploaded_file.name.rsplit(".", 1)[0][:18]
                    else:
                        if not direct_url.strip():
                            st.warning("PDF 주소를 입력해 주세요.")
                            st.stop()
                        pdf_bytes = fetch_pdf_bytes(direct_url)
                        prefix = "Exam"

                    cropped, warns = crop_questions_from_bytes(
                        pdf_bytes, nums, include_passage=inc_passage2, dpi=dpi_val2
                    )
                    if not cropped:
                        st.error("요청한 문항을 찾지 못했습니다.")
                    else:
                        pages = [(f"{prefix} | No. {q_label}", img) for q_label, img in cropped]
                        st.session_state["result_pdf"] = build_notes_pdf_bytes(pages)
                        st.session_state["result_name"] = f"{prefix}_cropped.pdf"
                        st.session_state["result_pages"] = pages
                        st.session_state["result_logs"] = [f"⚠️ {w}" for w in warns]
            except Exception as e:
                st.error(f"오류 발생: {e}")

# ---------------------------------------------------------
# 4. 결과 다운로드 및 미리보기 (다운로드 눌러도 화면 유지)
# ---------------------------------------------------------
if "result_pdf" in st.session_state:
    st.divider()
    pages = st.session_state["result_pages"]
    st.success(f"✅ 총 {len(pages)}개 문항 PDF 준비 완료!")

    for msg in st.session_state.get("result_logs", []):
        st.warning(msg)

    st.download_button(
        label=f"📥 {st.session_state['result_name']} 다운로드",
        data=st.session_state["result_pdf"],
        file_name=st.session_state["result_name"],
        mime="application/pdf",
        type="primary",
        use_container_width=True,
    )

    with st.expander("🖼️ 잘린 문제 미리보기 (길게 눌러 개별 이미지 저장 가능)", expanded=True):
        for header, img in pages:
            st.markdown(f"**{header}**")
            st.image(img, use_container_width=True)
