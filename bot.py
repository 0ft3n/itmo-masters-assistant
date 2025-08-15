import os
import re
import textwrap
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Iterable
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

# PDF parsing
import pdfplumber
from PyPDF2 import PdfReader

# Simple ML
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from telegram import Update, InlineKeyboardMarkup, InlineKeyboardButton
from telegram.constants import ParseMode
from telegram.ext import (
    Application, CommandHandler, CallbackQueryHandler,
    MessageHandler, ConversationHandler, ContextTypes, filters
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("itmo-bot")

# -------------------- Config --------------------

PROGRAM_URLS = {
    "AI": "https://abit.itmo.ru/program/master/ai",
    "AI_PRODUCT": "https://abit.itmo.ru/program/master/ai_product",
}
PROGRAM_NAMES = {
    "AI": "Искусственный интеллект",
    "AI_PRODUCT": "Управление ИИ-продуктами (AI Product)",
}
DOWNLOAD_DIR = "./plans"  # перезаписываем при каждом запуске

ALLOWED_INTENT_KEYWORDS = set("""
итмо магистратура магистерская программа программа направление
искусственный интеллект ai product продукты менеджмент data science
предмет дисциплина курс выборные электив учебный план план
карьера кем работать роли позиции ml ds nlp cv backend devops mlops
python математика стажировка практика семестр
бэкграунд опыт навыки резюме интересы цели
""".split())

BG_MIN_CHARS = 80
DONE_WORDS = {"готово", "готов", "done", "достаточно", "ок", "ok"}

# -------------------- Data structures --------------------

@dataclass
class ProgramData:
    key: str
    name: str
    url: str
    about: str = ""
    careers: List[str] = field(default_factory=list)
    highlights: List[str] = field(default_factory=list)
    compulsory: Dict[int, List[str]] = field(default_factory=dict)
    electives: Dict[int, List[str]] = field(default_factory=dict)

    def all_electives_flat(self) -> List[str]:
        out: List[str] = []
        for s in sorted(self.electives.keys()):
            out.extend(self.electives[s])
        return out

    def short_summary(self) -> str:
        hl = "• " + "\n• ".join(self.highlights[:6]) if self.highlights else "—"
        cr = "• " + "\n• ".join(self.careers[:6]) if self.careers else "—"
        return (
            f"<b>{self.name}</b>\n"
            f"<b>О программе:</b> {self.about[:600]}{'…' if len(self.about) > 600 else ''}\n\n"
            f"<b>Ключевые особенности:</b>\n{hl}\n\n"
            f"<b>Потенциальные роли:</b>\n{cr}"
        )

# -------------------- Utils --------------------

async def chunk_send(text: str, send, maxlen: int = 3900):
    while len(text) > maxlen:
        cut = text.rfind("\n\n", 0, maxlen)
        if cut == -1: cut = maxlen
        await send(text[:cut]); text = text[cut:]
    await send(text)

def safe_get(url: str) -> Optional[str]:
    try:
        r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
        if r.ok: return r.text
    except Exception as e:
        log.warning(f"GET failed {url}: {e}")
    return None

def _norm(s: Optional[str]) -> str:
    return re.sub(r"\s+", " ", (s or "").replace("\u00A0", " ").strip()).lower()

def extract_visible_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "header", "footer"]):
        tag.decompose()
    return re.sub(r"\s+", " ", " ".join(t.strip() for t in soup.stripped_strings))

def guess_careers_from_text(text: str) -> List[str]:
    roles = [
        "ML Engineer", "Data Scientist", "MLOps Engineer", "NLP Engineer",
        "CV Engineer", "Data Engineer", "AI Researcher", "Product Manager (AI)",
        "Product Analyst", "Analytics Lead", "AI Solution Architect",
        "BI/DS Analyst", "Backend (Python) Engineer"
    ]
    low = text.lower()
    scored = []
    for r in roles:
        k = r.lower().split("(")[0]
        scored.append((sum(1 for w in k.split() if w in low), r))
    scored.sort(reverse=True)
    return [r for _, r in scored][:8]

# -------------------- Find & download PDF (focus on the “study-plan” section) --------------------

BTN_RX = re.compile(r"скачать[\s\u00A0]*учебн.*[\s\u00A0]*план", re.IGNORECASE)
PDF_URL_RX = re.compile(r"""(?P<q>["'])?(?P<u>(?:https?:)?//[^\s"'<>]+?\.pdf|/[^\s"'<>]+?\.pdf)(?P=q)?""")
PDF_IN_JS_RX = re.compile(r"""(['"])(?P<url>(?:https?:)?//[^\s'"]+?\.pdf|/[^\s'"]+?\.pdf)\1""")

def _pdf_in_headers(resp: requests.Response) -> bool:
    ct = (resp.headers.get("content-type") or "").lower()
    cd = (resp.headers.get("content-disposition") or "").lower()
    return "application/pdf" in ct or ".pdf" in cd

def _collect_pdf_urls_from_html(html: str) -> List[str]:
    return [m.group("u") for m in PDF_URL_RX.finditer(html)]

def _closest_section_html(soup: BeautifulSoup) -> Optional[str]:
    # На страницах ИТМО у секции — h2#study-plan
    h2 = soup.find("h2", id="study-plan")
    if not h2:
        return None
    # Берём контейнер этой секции (два уровня наверх обычно хватает)
    node = h2
    for _ in range(3):
        if node.parent: node = node.parent
    return str(node)

def _extract_href_from_button(el) -> Optional[str]:
    # Прямые атрибуты
    for attr in ("href", "data-href", "data-file", "data-url", "data-src", "data-path"):
        if el.has_attr(attr) and el.get(attr):
            return el.get(attr)
    # onclick (window.open('…pdf'), location.href='…pdf')
    onclick = el.get("onclick") or ""
    m = PDF_IN_JS_RX.search(onclick)
    if m: return m.group("url")
    # вложенное <a>
    a = el.find("a", href=True)
    if a: return a.get("href")
    # ближайший предок с <a>
    parent = el
    for _ in range(4):
        parent = parent.parent
        if not parent: break
        a = parent.find("a", href=True)
        if a: return a.get("href")
    return None

def find_and_download_pdf_from_page(page_url: str, program_key: str) -> Optional[str]:
    """
    Headless-имитация клика по *кнопке* «Скачать учебный план».
    Ищем кнопку в секции с h2#study-plan и кликаем ТОЛЬКО её.
    Ловим download/popup/response c PDF и сохраняем в DOWNLOAD_DIR/<program>_plan.pdf.
    """
    import os
    import re
    from urllib.parse import urljoin
    from playwright.sync_api import sync_playwright, TimeoutError as PWTimeoutError

    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    out_path = os.path.join(DOWNLOAD_DIR, f"{program_key.lower()}_plan.pdf")
    btn_rx = re.compile(r"скачать\s+.*учебн.*\s*план", re.IGNORECASE)

    def _is_pdf_response(resp) -> bool:
        try:
            ct = (resp.headers.get("content-type") or "").lower()
        except Exception:
            ct = ""
        return resp.url.lower().endswith(".pdf") or "application/pdf" in ct

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(accept_downloads=True)
        page = context.new_page()
        page.set_default_timeout(15000)

        try:
            page.goto(page_url, wait_until="networkidle")
        except Exception:
            page.goto(page_url)

        # 1) контейнер секции «Учебный план»
        container = None
        try:
            # по id
            h2 = page.locator("h2#study-plan")
            if h2.count() > 0:
                # ближайший контейнер (div/section)
                container = h2.locator("xpath=ancestor::*[self::section or self::div][1]")
        except Exception:
            container = None
        if container is None or container.count() == 0:
            # fallback по заголовку
            try:
                h2 = page.get_by_role("heading", name=re.compile(r"Учебный план", re.I)).first
                if h2.count() > 0:
                    container = h2.locator("xpath=ancestor::*[self::section or self::div][1]")
            except Exception:
                pass

        scope = container if (container and container.count() > 0) else page

        # 2) ищем ТОЛЬКО кнопку внутри этой секции
        btn = scope.get_by_role("button", name=btn_rx).first
        if btn.count() == 0:
            # иногда кнопка отрисована не ролью, а стилями
            btn = scope.locator(":is(button,[role=button])").filter(has_text=btn_rx).first
        if btn.count() == 0:
            log.warning(f"[{program_key}] Кнопка «Скачать учебный план» не найдена.")
            context.close(); browser.close()
            return None

        # 3) кликаем и ловим файл
        saved = False

        # a) классический download
        try:
            with page.expect_download(timeout=15000) as d_info:
                btn.click()
            download = d_info.value
            download.save_as(out_path)
            saved = True
        except PWTimeoutError:
            pass
        except Exception as e:
            log.debug(f"[{program_key}] expect_download exception: {e}")

        # b) может открыться новая вкладка с PDF
        if not saved:
            try:
                with context.expect_page(timeout=7000) as p_info:
                    btn.click()
                pdf_page = p_info.value
                pdf_page.wait_for_load_state("domcontentloaded")
                # дождёмся первого PDF-ответа на новой странице
                resp = pdf_page.wait_for_response(_is_pdf_response, timeout=8000)
                content = resp.body()
                with open(out_path, "wb") as f:
                    f.write(content)
                saved = True
            except PWTimeoutError:
                pass
            except Exception as e:
                log.debug(f"[{program_key}] popup/PDF capture exception: {e}")

        # c) иногда PDF грузится в текущем окне без скачивания
        if not saved:
            try:
                # инициируем клик ещё раз и ждём PDF-ответа
                with page.expect_response(_is_pdf_response, timeout=7000) as r_info:
                    btn.click()
                resp = r_info.value
                content = resp.body()
                with open(out_path, "wb") as f:
                    f.write(content)
                saved = True
            except PWTimeoutError:
                pass
            except Exception as e:
                log.debug(f"[{program_key}] inline PDF capture exception: {e}")

        # d) крайний случай: после клика страница навигирует на PDF-URL
        if not saved:
            try:
                page.wait_for_load_state("domcontentloaded", timeout=4000)
                url = page.url
                if url.lower().endswith(".pdf"):
                    # скачиваем напрямую
                    resp = context.request.get(url)
                    if resp.ok and ("application/pdf" in (resp.headers.get("content-type","").lower())):
                        with open(out_path, "wb") as f:
                            f.write(resp.body())
                        saved = True
            except Exception:
                pass

        context.close()
        browser.close()

        if saved:
            log.info(f"Downloaded plan for {program_key}: {out_path}")
            return out_path

        log.warning(f"[{program_key}] Не удалось получить PDF после клика по кнопке.")
        return None



# -------------------- PDF parsing --------------------

COURSE_LINE = re.compile(r"^\s*(\d)\s+([A-Za-zА-Яа-я0-9Ёё /&+().,\-–:]+?)\s+(?:\d+\s+\d+|$)")

def parse_pdf_courses(path: str) -> Tuple[Dict[int, List[str]], Dict[int, List[str]]]:
    pages: List[str] = []
    try:
        with pdfplumber.open(path) as pdf:
            for p in pdf.pages:
                pages.append(p.extract_text() or "")
    except Exception as e:
        log.warning(f"pdfplumber failed for {path}: {e}")
        try:
            reader = PdfReader(path)
            for p in reader.pages:
                pages.append(p.extract_text() or "")
        except Exception as e2:
            log.error(f"PDF read failed: {path}: {e2}")
            return {}, {}

    text = "\n".join(pages).replace("\xa0", " ")
    lines = [l.strip() for l in text.splitlines() if l.strip()]

    comp: Dict[int, List[str]] = {}
    elec: Dict[int, List[str]] = {}
    mode = None

    for l in lines:
        low = l.lower()
        if "обязательные дисциплины" in low: mode = "comp"; continue
        if "пул выборных дисциплин" in low: mode = "elec"; continue
        if any(h in low for h in ["универсальная (надпрофессиональная)", "иностранный язык",
                                  "блок 2", "практика", "блок 3", "гиа", "блок 4", "факультатив",
                                  "индивидуальная профессиональная подготовка"]):
            mode = None
        m = COURSE_LINE.match(l)
        if m and mode in ("comp", "elec"):
            sem = int(m.group(1)); name = re.sub(r"\s{2,}", " ", m.group(2).strip()).rstrip(".")
            if len(name) >= 4:
                (comp if mode == "comp" else elec).setdefault(sem, []).append(name)

    # dedup
    for d in (comp, elec):
        for k, v in list(d.items()):
            seen, uniq = set(), []
            for c in v:
                if c not in seen: seen.add(c); uniq.append(c)
            d[k] = uniq
    return comp, elec

# -------------------- Page parsing --------------------

def parse_program_page(url: str) -> Tuple[str, List[str], List[str]]:
    html = safe_get(url)
    if not html: return "", [], []
    soup = BeautifulSoup(html, "html.parser")

    paragraphs = []
    for p in soup.find_all("p"):
        txt = p.get_text(" ", strip=True)
        if len(txt) > 40: paragraphs.append(txt)
    about = " ".join(paragraphs[:3])[:1200]

    highlights = []
    for li in soup.find_all("li"):
        t = li.get_text(" ", strip=True)
        if 20 <= len(t) <= 140: highlights.append(t)
    highlights = highlights[:12]

    careers = guess_careers_from_text(extract_visible_text(html))
    return about, highlights, careers

# -------------------- Load data --------------------

PROGRAMS: Dict[str, ProgramData] = {}

def load_program_data() -> Dict[str, ProgramData]:
    data: Dict[str, ProgramData] = {}
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)

    for key in ("AI", "AI_PRODUCT"):
        name = PROGRAM_NAMES[key]
        url = PROGRAM_URLS[key]
        about, hi, careers = parse_program_page(url)

        pdf_path = find_and_download_pdf_from_page(url, key)
        if pdf_path and os.path.isfile(pdf_path):
            comp, elec = parse_pdf_courses(pdf_path)
        else:
            log.warning(f"No plan downloaded for {key}; courses will be empty.")
            comp, elec = {}, {}

        data[key] = ProgramData(
            key=key, name=name, url=url, about=about, careers=careers,
            highlights=hi, compulsory=comp, electives=elec
        )
        log.info(f"{key}: comp={sum(len(v) for v in comp.values())} elec={sum(len(v) for v in elec.values())}")
    return data

# -------------------- Relevance / recommender / formatting --------------------

def is_relevant(message_text: str, allow_background: bool = False) -> bool:
    t = re.sub(r"[^A-Za-zА-Яа-яЁё0-9 ]", " ", (message_text or "").lower())
    words = set(t.split())
    if allow_background:
        allow = ALLOWED_INTENT_KEYWORDS | set("""
            java kotlin c++ c c# go rust sql js javascript html css linux docker kubernetes
            pandas numpy pytorch tensorflow sklearn keras spark hadoop airflow
            статистика алгебра оптимизация теория вероятностей анализ
            продукт менеджмент дизайн маркетинг аналитика экономика финансы стартап
        """.split())
    else:
        allow = ALLOWED_INTENT_KEYWORDS
    return any(w in allow for w in words)

def recommend_for_background(bg_text: str, programs: Dict[str, ProgramData]) -> Tuple[ProgramData, List[str], Dict[str, float]]:
    docs = {}
    for key, p in programs.items():
        descriptor = " ".join([
            p.name,
            " ".join(p.highlights[:10]),
            " ".join(p.careers[:10]),
            " ".join([c for v in p.compulsory.values() for c in v]),
            " ".join([c for v in p.electives.values() for c in v]),
        ])
        docs[key] = descriptor

    vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1)
    doc_matrix = vectorizer.fit_transform(list(docs.values()) + [bg_text])
    bg_vec = doc_matrix[-1]
    keys = list(docs.keys())
    sims = cosine_similarity(doc_matrix[:-1], bg_vec).ravel()
    best_idx = int(sims.argmax()); best_key = keys[best_idx]
    best_program = programs[best_key]

    elects = best_program.all_electives_flat()
    if not elects:
        return best_program, [], {k: float(sims[i]) for i, k in enumerate(keys)}

    elect_matrix = vectorizer.fit_transform(elects + [bg_text])
    elect_sim = cosine_similarity(elect_matrix[:-1], elect_matrix[-1]).ravel()
    ranked = sorted(zip(elects, elect_sim), key=lambda x: x[1], reverse=True)
    top = [c for c, _ in ranked[:8]]
    scores = {k: float(sims[i]) for i, k in enumerate(keys)}
    return best_program, top, scores

def fmt_list(items: List[str]) -> str:
    return "• " + "\n• ".join(items) if items else "—"

def fmt_courses_by_sem(block: Dict[int, List[str]]) -> str:
    if not block: return "—"
    parts = []
    for sem in sorted(block.keys()):
        items = "\n".join(f"  • {c}" for c in block[sem][:20])
        parts.append(f"<u>{sem} семестр</u>:\n{items}")
    return "\n\n".join(parts)

def compare_programs(p1: ProgramData, p2: ProgramData) -> str:
    return textwrap.dedent(f"""
    <b>Сравнение программ</b>

    <b>1) {p1.name}</b>
    <b>Фокус:</b> управление ИИ-продуктами, стратегия, метрики, product mindset, связь с бизнесом.
    <b>Кому подходит:</b> интерес к продукту/аналитике/управлению фичами, путь от гипотез до релиза.
    <b>Примеры элективов:</b>
    {fmt_list(p1.all_electives_flat()[:10])}

    <b>2) {p2.name}</b>
    <b>Фокус:</b> инженерия и исследование ML/DS: алгоритмы, DL/NLP/CV, системный дизайн ML, MLOps.
    <b>Кому подходит:</b> хочется писать модели/пайплайны/сервисы, заниматься инженерией и исследованием.
    <b>Примеры элективов:</b>
    {fmt_list(p2.all_electives_flat()[:10])}

    <b>Куда смотреть:</b>
    • Тянет к бизнесу, метрикам и roadmaps — {p1.name}.
    • Хочется «руками» строить модели и системы — {p2.name}.
    """).strip()

# -------------------- Telegram Bot --------------------

MAIN, CHOOSE_INFO, CHOOSE_CAREER, ASK_BG = range(4)

def main_menu_kb():
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("1) Сравнение двух направлений", callback_data="compare")],
        [InlineKeyboardButton("2) Информация по направлению", callback_data="info")],
        [InlineKeyboardButton("3) Карьерный рост по направлению", callback_data="career")],
        [InlineKeyboardButton("4) Рекомендация по моему бэкграунду", callback_data="reco")],
    ])

def program_choice_kb():
    return InlineKeyboardMarkup([
        [InlineKeyboardButton(PROGRAM_NAMES["AI_PRODUCT"], callback_data="p:AI_PRODUCT")],
        [InlineKeyboardButton(PROGRAM_NAMES["AI"], callback_data="p:AI")],
        [InlineKeyboardButton("⬅️ В меню", callback_data="back")],
    ])

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    text = (
        f"Привет{', ' + user.first_name if user and user.first_name else ''}! 👋\n\n"
        "<b>Помогаю выбрать между двумя магистратурами ИТМО</b> и спланировать учебу по учебным планам.\n"
        "Отвечаю только на <u>релевантные вопросы</u> про эти две программы и ваш бэкграунд.\n\n"
        "Выберите действие:"
    )
    await update.message.reply_text(text, reply_markup=main_menu_kb(), parse_mode=ParseMode.HTML)
    return MAIN

async def menu_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query; await q.answer(); data = q.data
    if data == "compare":
        p1, p2 = PROGRAMS["AI_PRODUCT"], PROGRAMS["AI"]
        await q.message.reply_text(compare_programs(p1, p2), parse_mode=ParseMode.HTML, reply_markup=main_menu_kb()); return MAIN
    if data == "info":
        await q.message.reply_text("Выберите программу:", reply_markup=program_choice_kb()); return CHOOSE_INFO
    if data == "career":
        await q.message.reply_text("Выберите программу:", reply_markup=program_choice_kb()); return CHOOSE_CAREER
    if data == "reco":
        context.user_data["bg"] = []
        prompt = ("<b>Расскажите кратко о бэкграунде:</b>\n"
                  "• образование/спец-ть\n• ключевые навыки (языки, ML/DS/продукт)\n• интересы и карьерные цели\n\n"
                  "Пишите одним-двумя сообщениями. Когда закончите — напишите «готово».")
        await q.message.reply_text(prompt, parse_mode=ParseMode.HTML,
                                   reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("⬅️ В меню", callback_data="back")]]))
        return ASK_BG
    if data == "back":
        await q.message.reply_text("Ок, возвращаюсь в меню.", reply_markup=main_menu_kb(), parse_mode=ParseMode.HTML); return MAIN
    await q.message.reply_text("Выберите пункт меню.", reply_markup=main_menu_kb()); return MAIN

async def info_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query; await q.answer(); data = q.data
    if data == "back":
        await q.message.reply_text("Ок, возвращаюсь в меню.", reply_markup=main_menu_kb(), parse_mode=ParseMode.HTML); return MAIN
    if not data.startswith("p:"):
        await q.message.reply_text("Выберите программу кнопкой ниже.", reply_markup=program_choice_kb()); return CHOOSE_INFO
    key = data.split(":", 1)[1]; p = PROGRAMS[key]
    txt = (f"{p.short_summary()}\n\n"
           f"<b>Обязательные дисциплины (по семестрам):</b>\n{fmt_courses_by_sem(p.compulsory)}\n\n"
           f"<b>Элективы (по семестрам):</b>\n{fmt_courses_by_sem(p.electives)}\n\n"
           f"<i>Подробнее:</i> {p.url}")
    async def _send(part: str): await q.message.reply_text(part, parse_mode=ParseMode.HTML)
    await chunk_send(txt, _send)
    await q.message.reply_text("Ещё что-нибудь?", reply_markup=main_menu_kb()); return MAIN

async def career_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query; await q.answer(); data = q.data
    if data == "back":
        await q.message.reply_text("Ок, возвращаюсь в меню.", reply_markup=main_menu_kb(), parse_mode=ParseMode.HTML); return MAIN
    if not data.startswith("p:"):
        await q.message.reply_text("Выберите программу кнопкой ниже.", reply_markup=program_choice_kb()); return CHOOSE_CAREER
    key = data.split(":", 1)[1]; p = PROGRAMS[key]
    body = textwrap.dedent(f"""
    <b>Карьерные траектории — {p.name}</b>

    <b>Примеры ролей:</b>
    {fmt_list(p.careers)}

    <b>Что изучите (фрагменты плана):</b>
    • Обязательные: {', '.join([c for v in p.compulsory.values() for c in v][:8]) or '—'}
    • Элективы: {', '.join(p.all_electives_flat()[:12]) or '—'}

    <i>Совет:</i> сопоставьте требования вакансий с дисциплинами — чем больше совпадений, тем точнее траектория.
    """).strip()
    await q.message.reply_text(body, parse_mode=ParseMode.HTML, reply_markup=main_menu_kb()); return MAIN

def _is_done_token(txt: str) -> bool:
    low = (txt or "").lower(); tokens = re.findall(r"\w+", low)
    return any(t in DONE_WORDS for t in tokens) or low in DONE_WORDS

async def background_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    txt = (update.message.text or "").strip()
    if _is_done_token(txt):
        if not context.user_data.get("bg"):
            await update.message.reply_text("Добавьте хотя бы одно сообщение о вашем опыте (образование, навыки, цели).", parse_mode=ParseMode.HTML)
            return ASK_BG
        all_bg = "\n".join(context.user_data["bg"])
        best, electives, scores = recommend_for_background(all_bg, PROGRAMS)
        other = "AI_PRODUCT" if best.key == "AI" else "AI"
        justify = f"Совпадение с «{best.name}» выше ({scores.get(best.key, 0.0):.2f}) чем с «{PROGRAMS[other].name}» ({scores.get(other, 0.0):.2f})."
        elect_by_sem, left = [], set(electives)
        for sem in sorted(best.electives.keys()):
            picks = [c for c in best.electives[sem] if c in left][:3]
            if picks: elect_by_sem.append(f"<u>{sem} семестр</u>: " + "; ".join(picks)); left.difference_update(picks)
        if left: elect_by_sem.append("Дополнительно: " + "; ".join(list(left)[:3]))
        ans = (f"<b>Рекомендация по вашему бэкграунду</b>\n\n<b>Подходящая программа:</b> {best.name}\n{justify}\n\n"
               f"<b>Подходящие элективы:</b>\n{fmt_list(electives) if electives else '—'}"
               f"{('\n\n' + '\n'.join(elect_by_sem)) if elect_by_sem else ''}\n\n"
               f"<b>Почему так:</b> TF-IDF + cosine-сходство бэкграунда с курсами/ролями/особенностями программ.")
        await update.message.reply_text(ans, parse_mode=ParseMode.HTML, reply_markup=main_menu_kb()); return MAIN

    if not is_relevant(txt, allow_background=True):
        await update.message.reply_text("Похоже, сообщение не про ваш бэкграунд или не относится к двум программам ИТМО. "
                                        "Опишите опыт/навыки/цели. Когда закончите — напишите «готово».", parse_mode=ParseMode.HTML)
        return ASK_BG

    context.user_data.setdefault("bg", []).append(txt)
    all_bg = "\n".join(context.user_data["bg"])
    if len(all_bg) < BG_MIN_CHARS:
        await update.message.reply_text("Принял. Можете добавить ещё детали (курсы/проекты/технологии). "
                                        "Когда будет достаточно — напишите «готово».", parse_mode=ParseMode.HTML)
        return ASK_BG

    best, electives, scores = recommend_for_background(all_bg, PROGRAMS)
    other = "AI_PRODUCT" if best.key == "AI" else "AI"
    justify = f"Совпадение с «{best.name}» выше ({scores.get(best.key, 0.0):.2f}) чем с «{PROGRAMS[other].name}» ({scores.get(other, 0.0):.2f})."
    elect_by_sem, left = [], set(electives)
    for sem in sorted(best.electives.keys()):
        picks = [c for c in best.electives[sem] if c in left][:3]
        if picks: elect_by_sem.append(f"<u>{sem} семестр</u>: " + "; ".join(picks)); left.difference_update(picks)
    if left: elect_by_sem.append("Дополнительно: " + "; ".join(list(left)[:3]))
    ans = (f"<b>Рекомендация по вашему бэкграунду</b>\n\n<b>Подходящая программа:</b> {best.name}\n{justify}\n\n"
           f"<b>Подходящие элективы:</b>\n{fmt_list(electives) if electives else '—'}"
           f"{('\n\n' + '\n'.join(elect_by_sem)) if elect_by_sem else ''}\n\n"
           f"<b>Почему так:</b> TF-IDF + cosine-сходство бэкграунда с курсами/ролями/особенностями программ.")
    await update.message.reply_text(ans, parse_mode=ParseMode.HTML, reply_markup=main_menu_kb()); return MAIN

async def guard_irrelevant(update: Update, context: ContextTypes.DEFAULT_TYPE):
    txt = update.message.text or ""
    if not is_relevant(txt, allow_background=False):
        await update.message.reply_text("Я отвечаю только по двум программам ИТМО (AI и AI Product) и по вашему бэкграунду.\n"
                                        "Выберите действие из меню ниже.", reply_markup=main_menu_kb(), parse_mode=ParseMode.HTML)
        return MAIN
    await update.message.reply_text("Выберите действие ниже, чтобы я ответил предметно:", reply_markup=main_menu_kb(), parse_mode=ParseMode.HTML)
    return MAIN

async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Доступные функции:\n1) Сравнение программ\n2) Информация по одной программе\n3) Карьерные траектории\n4) Рекомендация по бэкграунду", reply_markup=main_menu_kb())

def build_app() -> Application:
    global PROGRAMS
    PROGRAMS = load_program_data()

    token = os.getenv("BOT_TOKEN")
    if not token: raise RuntimeError("BOT_TOKEN not set in .env")

    app = Application.builder().token(token).build()
    conv = ConversationHandler(
        entry_points=[CommandHandler("start", start)],
        states={
            MAIN: [CallbackQueryHandler(menu_callback), MessageHandler(filters.TEXT & ~filters.COMMAND, guard_irrelevant)],
            CHOOSE_INFO: [CallbackQueryHandler(info_callback)],
            CHOOSE_CAREER: [CallbackQueryHandler(career_callback)],
            ASK_BG: [CallbackQueryHandler(menu_callback), MessageHandler(filters.TEXT & ~filters.COMMAND, background_message)],
        },
        fallbacks=[CommandHandler("help", help_cmd)],
        name="itmo-conv", persistent=False,
    )
    app.add_handler(conv)
    app.add_handler(CommandHandler("help", help_cmd))
    return app

if __name__ == "__main__":
    load_dotenv()
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    app = build_app()
    log.info("Bot is up. Polling...")
    app.run_polling(close_loop=False)
