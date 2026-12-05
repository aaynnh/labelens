"""
LabeLens - Streamlit interface, laid out like a modern AI chat app.

Run:  streamlit run app.py

- Minimal sidebar: new chat, your chats (titled by AI in 3-5 words), profile.
- Model menu at the top (LabeLens or the Naive RAG baseline, plus tuning).
- New chat opens on a centred prompt with suggestions; answers stream in, with
  Sources, Copy, Regenerate and thumbs feedback under each one.
- Only six colours anywhere.
"""
import dataclasses
import html
import json
import os
import pathlib
import re
import threading
import time

import streamlit as st

import agent
import config
from rag import Engine, Settings

CLOUD, MIST, CHAMBRAY, AQUA, CARBON, ADEPT = (
    "#f3f4f9", "#cfd8dd", "#acbdc6", "#2ec1b1", "#7a8088", "#2a3745")

st.set_page_config(page_title="LabeLens", page_icon="🔎", layout="centered",
                   initial_sidebar_state="expanded")

TOPICS = {
    "Uses": "What is {d} used for?",
    "Side effects": "What are the common side effects of {d}?",
    "Interactions": "Which drugs interact with {d}?",
    "Pregnancy": "Can {d} be used during pregnancy?",
    "Contraindications": "What are the contraindications of {d}?",
    "Storage": "How should {d} be stored?",
}
INDIAN_NAME = {us: ind for ind, us in config.INDIAN_SYNONYMS.items() if ind.isalpha()}
SUGGEST = [  # one per capability; each maps to label sections that exist in the data
    ("Omeprazole + clopidogrel", "Is there an interaction between omeprazole and clopidogrel?"),
    ("Compare ibuprofen vs naproxen", "Compare ibuprofen vs naproxen"),
    ("Metformin contraindications", "What are the contraindications of metformin?"),
    ("Dolo 650 uses", "What is Dolo 650 used for?"),
    ("Paracetamol pregnancy mein?", "Paracetamol pregnancy mein safe hai kya?"),
]

# --------------------------------------------------------------------------- styles (pop / Y2K, six colours only)
st.markdown("<style>" + (pathlib.Path(__file__).parent / "style.css").read_text() + "</style>", unsafe_allow_html=True)





def lens_logo(bg, ring, inner):
    # magnifying glass whose lens is reading a drug label (lines + a tiny capsule), with a glint
    return (f'<svg viewBox="0 0 46 46" aria-hidden="true">'
            f'<line x1="28.5" y1="28.5" x2="41" y2="41" stroke="{AQUA}" stroke-width="7" stroke-linecap="round"/>'
            f'<line x1="28.5" y1="28.5" x2="41" y2="41" stroke="{ADEPT}" stroke-width="2" stroke-linecap="round" stroke-dasharray="0 6"/>'
            f'<circle cx="19" cy="19" r="15" fill="{bg}" stroke="{ring}" stroke-width="4"/>'
            f'<rect x="10" y="12" width="13" height="2.6" rx="1.3" fill="{inner}"/>'
            f'<rect x="10" y="17.6" width="18" height="2.6" rx="1.3" fill="{inner}" opacity=".55"/>'
            f'<rect x="10" y="23.2" width="9" height="2.6" rx="1.3" fill="{inner}" opacity=".55"/>'
            f'<g transform="rotate(-35 25 24.5)"><rect x="20" y="22" width="10" height="5" rx="2.5" fill="{CLOUD}" stroke="{ADEPT}" stroke-width="1.2"/>'
            f'<path d="M22.5 22h2.5v5h-2.5a2.5 2.5 0 0 1 0-5z" fill="{AQUA}"/></g>'
            f'<path d="M9 9.5a12 12 0 0 1 6-3.5" fill="none" stroke="{CLOUD}" stroke-width="2.2" stroke-linecap="round" opacity=".9"/></svg>')


LOGO = lens_logo(ADEPT, CLOUD, AQUA)        # on the dark sidebar
LOGO_DARK = lens_logo(CLOUD, ADEPT, AQUA)   # on light backgrounds
MASCOT = f"""<svg class="mascot" viewBox="0 0 120 120" aria-hidden="true"><g transform="rotate(-30 60 60)">
<rect x="14" y="38" width="92" height="44" rx="22" fill="{CLOUD}" stroke="{ADEPT}" stroke-width="4"/>
<path d="M36 38h24v44H36a22 22 0 0 1 0-44z" fill="{AQUA}" stroke="{ADEPT}" stroke-width="4"/>
<rect x="24" y="45" width="26" height="6" rx="3" fill="{CLOUD}"/>
<circle cx="74" cy="56" r="4" fill="{ADEPT}"/><circle cx="90" cy="56" r="4" fill="{ADEPT}"/>
<path d="M74 66q8 7 16 0" fill="none" stroke="{ADEPT}" stroke-width="3.5" stroke-linecap="round"/>
<circle cx="69" cy="64" r="3.5" fill="{CHAMBRAY}"/><circle cx="95" cy="64" r="3.5" fill="{CHAMBRAY}"/></g></svg>"""


def spark(x, y, size, color, delay):
    return (f'<svg class="spark" style="left:{x};top:{y};width:{size}px;height:{size}px;animation-delay:{delay}s" viewBox="0 0 20 20" aria-hidden="true">'
            f'<path d="M10 0 L12.5 7.5 L20 10 L12.5 12.5 L10 20 L7.5 12.5 L0 10 L7.5 7.5Z" fill="{color}" stroke="{ADEPT}" stroke-width="1"/></svg>')


SPARKS = "".join([spark("8%", "6%", 34, AQUA, 0), spark("86%", "2%", 26, CHAMBRAY, .6), spark("90%", "48%", 38, AQUA, 1.1),
                  spark("2%", "56%", 22, CHAMBRAY, 1.6), spark("74%", "78%", 18, AQUA, .3), spark("20%", "84%", 16, CARBON, .9)])
TICK = " ✦ 120 OFFICIAL DRUG LABELS ✦ EVERY LINE CITED ✦ NO GUESSING ✦ INDIAN NAMES WORK ✦ NOT MEDICAL ADVICE"


def vf(text):
    out, i = [], 0
    for line in text.split("\n"):
        words = []
        for w in line.split(" "):
            letters = "".join(f'<span class="vf" style="--i:{i + k}">{html.escape(c)}</span>' for k, c in enumerate(w))
            i += len(w) + 1
            words.append(f'<span class="w">{letters}</span>')
        out.append(" ".join(words))
    return "<br>".join(out)


ORBIT = (f'<div class="orbit"><svg class="track" viewBox="0 0 520 200"><path d="M 60 100 C 60 10, 460 10, 460 100 C 460 190, 60 190, 60 100 Z" '
         f'fill="none" stroke="{CHAMBRAY}" stroke-width="2" stroke-dasharray="2 9" stroke-linecap="round"/></svg>'
         f'<svg class="rider" width="22" height="22" viewBox="0 0 20 20"><path d="M10 0 L12.5 7.5 L20 10 L12.5 12.5 L10 20 L7.5 12.5 L0 10 L7.5 7.5Z" fill="{AQUA}" stroke="{ADEPT}"/></svg>'
         f'<svg class="rider r2" width="34" height="16" viewBox="0 0 34 16"><rect x="1" y="1" width="32" height="14" rx="7" fill="{CLOUD}" stroke="{ADEPT}" stroke-width="2"/>'
         f'<path d="M8 1h9v14H8a7 7 0 0 1 0-14z" fill="{AQUA}" stroke="{ADEPT}" stroke-width="2"/></svg>'
         f'<svg class="rider r3" width="16" height="16" viewBox="0 0 20 20"><circle cx="10" cy="10" r="7" fill="{CHAMBRAY}" stroke="{ADEPT}" stroke-width="2"/></svg></div>')


def win(title, body, err=False, live=False):
    return (f'<div class="win{" err" if err else ""}{" live" if live else ""}"><div class="bar">{title}<span class="dots"><i></i><i></i><i></i></span></div>'
            f'<div class="body">{body}</div></div>')


AV = f'<div class="av">{lens_logo(CLOUD, ADEPT, AQUA)}</div>'


# --------------------------------------------------------------------------- engine + caching
@st.cache_resource(show_spinner=False)
def _engine_box():
    """Start loading the models in a background thread the moment the server first runs,
    so the page appears instantly and the library is usually ready before the first question."""
    box = {"engine": None, "error": None, "ready": threading.Event()}

    def build():
        try:
            eng = Engine()
            if eng.reranker is not None:
                _ = eng.reranker.predict([("warm up", "warm up")])   # load weights now
            box["engine"] = eng
        except Exception as e:
            box["error"] = e
        finally:
            box["ready"].set()

    threading.Thread(target=build, daemon=True).start()
    return box


def load_engine(wait=True):
    """The engine, or None if it is still loading and wait=False."""
    box = _engine_box()
    if not box["ready"].is_set():
        if not wait:
            return None
        box["ready"].wait()
    if box["error"]:
        raise box["error"]
    return box["engine"]


@st.cache_data(show_spinner=False)
def label_count():
    try:
        return sum(1 for _ in open(pathlib.Path(__file__).parent / "data" / "manifest.csv")) - 1
    except OSError:
        return 120


@st.cache_data(show_spinner=False, ttl=3600, max_entries=200)
def cached_answer(q, settings_tuple):
    res = load_engine().answer(q, Settings(*settings_tuple))
    if res["status"] == "error":
        raise RuntimeError(res["answer"])          # never cache a failure
    return res


@st.cache_data(show_spinner=False, max_entries=500)
def short_title(q):
    return q if len(q) <= 34 else q[:32] + "…"


def ai_title(q, llm=None):
    """Ask the LLM for a 3-5 word chat title; fall back to the question itself."""
    fallback = short_title(q)
    try:
        r = (llm or load_engine().llm).chat.completions.create(
            model=config.LLM_MODEL, temperature=0.2, max_tokens=20, **config.LLM_EXTRA,
            messages=[{"role": "user", "content":
                       "Write a 3 to 5 word title for a chat that starts with this question. "
                       "Title case, no quotes, no full stop, nothing else.\n\nQuestion: " + q}])
        t = (r.choices[0].message.content or "").strip().strip('"\'.').splitlines()[0]
        words = t.split()
        return " ".join(words[:5]) if 2 <= len(words) <= 7 else fallback
    except Exception:
        return fallback


# --------------------------------------------------------------------------- helpers
def answer_html(text):
    out, in_list = [], False
    for ln in html.escape(text).split("\n"):
        s = ln.strip()
        if not s:
            continue
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"\[(\d+)\]", r'<span class="cite">\1</span>', s)
        if re.match(r"^[-*•]\s+", s):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append("<li>" + re.sub(r"^[-*•]\s+", "", s) + "</li>")
        else:
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<p style='margin:0 0 8px'>{s}</p>")
    if in_list:
        out.append("</ul>")
    return "".join(out)


def cite_html(text):
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(text))
    return re.sub(r"\[(\d+)\]", r'<span class="cite">\1</span>', t)


LANG_LABEL = {"hi": "Hindi", "hinglish": "Hinglish"}


def plain(text):
    return re.sub(r"\s*\[(\d+)\]", "", text)


def bot(inner):
    st.markdown(f'<div class="row">{AV}<div class="ans">{inner}</div></div>', unsafe_allow_html=True)


REFUSAL = {
    "india_only": ("No official label for this one", "refused at drug detection: India-only molecule, no FDA label"),
    "personal_advice": ("That's a question for a clinician", "Refused by the prompt rules: about one person's treatment."),
    "low_relevance": ("Not on the labels I have", "Refused before the AI was asked: match {s:.2f}, below the 0.20 gate."),
    "not_in_context": ("The label doesn't say", "The AI read the closest excerpts and found no answer."),
    "too_long": ("Let's keep it to one question", "Questions over 1,000 characters are not processed."),
}


def render_turn(chat, i, turn, latest):
    q, res = turn["q"], turn["res"]
    mic = '<span class="mic">🎙 voice</span>' if turn.get("voice") else ""
    st.markdown(f'<div class="row me"><div class="bub">{mic}{html.escape(q)}</div></div>', unsafe_allow_html=True)
    status = res["status"]
    drugs = res.get("drugs") or []
    notes = []
    if turn.get("searched"):
        notes.append(f"Follow-up understood as: “{html.escape(turn['searched'])}”")
    for b, dd in turn.get("brands", []):
        notes.append(f"{html.escape(b.title())} is a brand of {html.escape(dd)}"
                     + (f" ({html.escape(INDIAN_NAME[dd])})" if dd in INDIAN_NAME else ""))
    if res.get("translated"):
        notes.append(f"{LANG_LABEL.get(res.get('lang'), '')} → searched as: “{html.escape(res['translated'])}”")
    if res.get("plan"):
        notes.append(f"plan: {html.escape(res['plan'])}")
    if notes:
        st.markdown('<div class="meta" style="margin:-2px 0 0 46px">' + "<br>".join(notes) + "</div>",
                    unsafe_allow_html=True)
    tool = res.get("tool")
    if status == "answered" and tool == "interaction_check":
        a, b = res["pair"]
        v = res.get("verdict")
        head = {"both": "Flagged in both labels", "none": "Not mentioned in either label"}.get(
            v, f"Flagged in the {', '.join(res.get('flagged') or [])} label")
        stick = f'<span class="sticker">{html.escape(a.title())}</span><span class="sticker alt">{html.escape(b.title())}</span>'
        bot(win(f"interaction_check.exe ▸ {html.escape(a)} + {html.escape(b)}",
                stick + f'<div class="verdict v-{v}">{head}</div>' + answer_html(res["answer"])))
    elif status == "answered" and tool == "compare_drugs":
        a, b = res["pair"]
        rows = "".join(f"<tr><th>{html.escape(r[0])}</th><td>{cite_html(r[1])}</td><td>{cite_html(r[2])}</td></tr>"
                       for r in res["table"])
        tbl = (f'<table class="cmp"><tr><th></th><th><span class="sticker">{html.escape(a.title())}</span></th>'
               f'<th><span class="sticker alt">{html.escape(b.title())}</span></th></tr>{rows}</table>')
        bot(win(f"compare.exe ▸ {html.escape(a)} vs {html.escape(b)}", tbl))
    elif status == "answered":
        d = drugs[0] if drugs else None
        chip = ""
        if d:
            chip = f'<span class="sticker">{html.escape(d.title())}</span>'
            if d in INDIAN_NAME:
                chip += f'<span class="sticker alt">India: {html.escape(INDIAN_NAME[d].title())}</span>'
        name = (d or "answer").replace(" ", "_")
        bot(win(f"labelens.exe ▸ {html.escape(name)}", chip + answer_html(res["answer"])))
    elif status == "declined":
        r = res.get("reason", "")
        head, why = REFUSAL.get(r, ("I won't guess on this", ""))
        msg = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(res["answer"]))
        bot(win("error.exe", f'<div class="stop"></div><div><b class="h">{head}</b><div>{msg}</div>'
                f'<div class="why">{why.format(s=res.get("best_score", 0) or 0)}</div><span class="okbtn">[ OK ]</span></div>', err=True))
        ext = res.get("beyond")
        if ext:
            live = ext["source"] == "live_fda"
            title = (f"live_fda.exe ▸ {html.escape(ext.get('drug', ''))}" if live else "web_search.exe ▸ outside our dataset")
            badge = ('<span class="sticker">Live official FDA label · not in our 120 indexed labels</span>' if live else
                     '<span class="sticker alt">Web answer · not from official labels · verify before use</span>')
            links = "".join(f'<div class="src"><a href="{html.escape(l["url"])}" target="_blank" rel="noopener">'
                            f'{n}. {html.escape(l["title"])}</a></div>' for n, l in enumerate(ext.get("links", []), 1))
            bot(win(title, badge + answer_html(ext["answer"]) + (f'<div class="why" style="margin-top:8px">sources</div>{links}' if links else "")))
    else:
        bot(win("crash.exe", f'<div class="stop"></div><div><b class="h">Something broke, not you.</b>'
                f'<div>{html.escape(res["answer"])}</div></div>', err=True))

    # action row
    key = f"{chat['id']}-{i}"
    if status == "declined":
        if res.get("total") is not None:
            st.markdown(f'<div class="meta">replied in {res["total"]} s</div>', unsafe_allow_html=True)
        return
    c = st.columns([0.35, 2.1, 1.5, 2.0, 1.7, 2.2], vertical_alignment="center", gap="small")[1:]
    srcs = [s for s in res.get("sources") or [] if s.get("cited")] or (res.get("sources") or [])
    if status == "answered" and srcs:
        with c[0].popover(f"Sources ({len(srcs)})", icon=":material/menu_book:"):
            for n, s in enumerate(res["sources"], 1):
                if s not in srcs:
                    continue
                body = html.escape(s["text"].split("\n", 1)[-1])[:420]
                st.markdown(f'<div class="src"><b>[{n}] {html.escape(s["drug"].title())} · {html.escape(s["section"])}'
                            f' · match {s["relevance"]:.2f}</b><div>{body}…</div>'
                            f'<a href="{html.escape(s.get("source_url", ""))}" target="_blank">Full label on DailyMed ↗</a></div>',
                            unsafe_allow_html=True)
    if status == "answered":
        with c[1].popover("Copy", icon=":material/content_copy:"):
            st.code(plain(res["answer"]), language=None, wrap_lines=True)
    if latest and status != "declined":
        if c[2].button("Regenerate", key=f"rg-{key}", type="tertiary", icon=":material/refresh:"):
            chat["history"].pop()
            st.session_state.pending = (q, True)
            st.rerun()
    if status == "answered":
        with c[3]:
            fb = st.feedback("thumbs", key=f"fb-{key}")
            if fb is not None and fb != turn.get("fb"):
                turn["fb"] = fb
                save_chats()
    if res.get("total") is not None:
        st.markdown(f'<div class="meta">answered in {res["total"]} s · from official US FDA labels</div>',
                    unsafe_allow_html=True)


# --------------------------------------------------------------------------- state
# chats are saved to history/chats.json so they survive closing the app
CHATS_FILE = pathlib.Path(__file__).parent / "history" / "chats.json"


def _json_safe(o):
    try:
        return float(o)
    except Exception:
        return str(o)


_SAVE = {}


SAVE_CHATS = os.getenv("LABELENS_SAVE_CHATS", "0") == "1"   # on only where .env says so (your Mac); a public deployment must not share chats between visitors


def save_chats(background=False):
    if not SAVE_CHATS:
        return
    try:
        if not background and "chats" in st.session_state:          # main script thread: remember the live objects
            _SAVE["chats"], _SAVE["next_id"] = st.session_state.chats, st.session_state.next_id
    except Exception:
        pass                                      # background title thread: reuse the last snapshot
    try:
        CHATS_FILE.parent.mkdir(exist_ok=True)
        keep = [c for c in _SAVE.get("chats", []) if c["history"]]
        tmp = CHATS_FILE.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps({"next_id": _SAVE.get("next_id", 1), "chats": keep}, default=_json_safe))
        tmp.replace(CHATS_FILE)
    except OSError:
        pass  # saving is best-effort; the chat still works


def load_chats():
    if not SAVE_CHATS:
        return [], 1
    try:
        data = json.loads(CHATS_FILE.read_text())
        return [c for c in data.get("chats", []) if c.get("history")], int(data.get("next_id", 1))
    except (OSError, ValueError):
        return [], 1


if "chats" not in st.session_state:
    saved, nid = load_chats()
    nid = max([nid] + [c["id"] + 1 for c in saved])
    st.session_state.chats = saved + [{"id": nid, "title": "New chat", "history": []}]  # always open on a fresh chat
    st.session_state.next_id = nid + 1
    st.session_state.cur = len(st.session_state.chats) - 1
st.session_state.setdefault("pending", None)


def new_chat():
    chats = st.session_state.chats
    cur = chats[st.session_state.cur]
    if cur["history"]:
        chats.append({"id": st.session_state.next_id, "title": "New chat", "history": []})
        st.session_state.next_id += 1
        st.session_state.cur = len(chats) - 1
    st.session_state.pending = None


def open_chat(i):
    st.session_state.cur = i
    st.session_state.pending = None


def delete_chat(i):
    chats = st.session_state.chats
    chats.pop(i)
    if not chats:
        chats.append({"id": st.session_state.next_id, "title": "New chat", "history": []})
        st.session_state.next_id += 1
    st.session_state.cur = min(st.session_state.cur, len(chats) - 1)
    save_chats()


def chat_markdown(c):
    """The chat as a Markdown file: every answer with its numbered sources and links."""
    out = [f"# {c['title']}", "", "_LabeLens: answers from official US FDA drug labels. Not medical advice._", ""]
    for t in c["history"]:
        r = t["res"]
        out += [f"## Q: {t['q']}", ""]
        if r.get("table"):
            a, b = r["pair"]
            out += [f"| | {a.title()} | {b.title()} |", "|---|---|---|"]
            out += [f"| {row[0]} | {row[1]} | {row[2]} |" for row in r["table"]]
        else:
            out.append(r.get("answer", ""))
        srcs = r.get("sources") or []
        if r.get("status") == "answered" and srcs:
            out += ["", "Sources:"]
            out += [f"[{n}] {s_['drug'].title()}, {s_['section']} ({s_.get('source_url', '')})"
                    for n, s_ in enumerate(srcs, 1) if s_.get("cited", True)]
        out.append("")
    return "\n".join(out)


def ask(q):
    st.session_state.pending = (q, False)


# --------------------------------------------------------------------------- sidebar (minimal)
with st.sidebar:
    st.markdown(f'<div class="sb-brand">{LOGO}<b>LABE<i>LENS</i></b></div>', unsafe_allow_html=True)
    st.button("New chat", type="primary", use_container_width=True, on_click=new_chat,
              icon=":material/edit_square:")
    chats = st.session_state.chats
    if any(c["history"] for c in chats):
        st.markdown('<div class="sb-h">Chats</div>', unsafe_allow_html=True)
    for i in range(len(chats) - 1, -1, -1):
        c = chats[i]
        if not c["history"] and i != st.session_state.cur:
            continue
        if not c["history"]:
            continue
        if i == st.session_state.cur:
            a, b = st.columns([6, 1], vertical_alignment="center")
            a.markdown(f'<div class="sb-cur">{html.escape(c["title"])}</div>', unsafe_allow_html=True)
            b.button("", key=f"del{c['id']}", icon=":material/delete:", type="tertiary",
                     on_click=delete_chat, args=(i,), help="Delete chat")
            st.download_button("Download chat", chat_markdown(c), file_name=f"labelens-{c['id']}.md",
                               mime="text/markdown", icon=":material/download:", type="tertiary",
                               key=f"dl{c['id']}", use_container_width=True)
        else:
            st.button(c["title"], key=f"chat{c['id']}", on_click=open_chat, args=(i,), use_container_width=True)
    st.markdown('<div class="sb-me"><div class="ini">AK</div><div><b>Aaynn Kaul</b>'
                '<span>pharmacist mode ✦</span></div></div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------- top bar: model menu
top_l, top_r = st.columns([3, 2], vertical_alignment="center")
with top_l:
    with st.popover("LabeLens", help="Choose the pipeline"):
        st.markdown("**Pipeline**")
        mode = st.radio("Pipeline", ["LabeLens · advanced", "Naive RAG · baseline"], label_visibility="collapsed",
                        captions=["Drug filter, hybrid search, reranker, refusal gate, MMR",
                                  "Plain top-k search: the baseline we compare against"])
        s = Settings() if not mode.startswith("Naive") else Settings.naive()
        if mode.startswith("Label"):
            st.markdown("**Tune**")
            s = dataclasses.replace(
                s,
                top_k=st.slider("Top-k excerpts", 1, 10, s.top_k),
                mmr_lambda=st.slider("MMR λ (1 = relevance only)", 0.0, 1.0, s.mmr_lambda, 0.05),
                min_relevance=st.slider("Refusal threshold", 0.0, 1.0, s.min_relevance, 0.05),
            )
        st.markdown("**Beyond our labels**")
        beyond_on = st.toggle("After a refusal, also search the live FDA database and the web",
                              value=True, key="beyond_on",
                              help="The refusal is always shown first. Anything found outside our 120 indexed "
                                   "labels appears in a separate, labelled window.")
        st.caption(f"LLM {config.LLM_MODEL} · embeddings {config.EMBED_MODEL}")

# --------------------------------------------------------------------------- voice input
def take_input(v):
    """Handle a chat_input submission: typed text, or a voice recording (mic next to send)."""
    if v is None:
        return
    if isinstance(v, str):
        text, audio = v, None
    else:
        text, audio = (v.get("text") or ""), v.get("audio")
    if audio is not None:
        with st.spinner("Writing down what you said…"):
            spoken, via = agent.transcribe(audio.getvalue())
        if not spoken:
            st.error(f"Couldn't make out the recording. Try again, or type it. ({via[:160]})")
            return
        st.session_state.pending_voice = via
        ask(spoken)
        st.rerun()
    if text.strip():
        ask(text.strip())
        st.rerun()


try:
    engine = load_engine(wait=False)      # None while the models are still loading in the background
except Exception as e:
    bot(f"<div class='err'><b>The library didn't open.</b><br>{html.escape(str(e))}<br>"
        "Run <code>python3 ingest.py</code>, then restart the app.</div>")
    st.stop()
if not config.LLM_API_KEY:
    bot("<div class='err'><b>No API key found.</b><br>On your computer: add <code>GEMINI_API_KEY=...</code> to the "
        "<code>.env</code> file and restart. On Streamlit Cloud: Manage app → Settings → Secrets → "
        "<code>GEMINI_API_KEY = \"your-key\"</code> → Save.</div>")
    st.stop()

chat = st.session_state.chats[st.session_state.cur]
hist = chat["history"]

# --------------------------------------------------------------------------- conversation
if not hist and not st.session_state.pending:
    st.markdown(f'<div class="hello">{MASCOT}<h1>{vf("What do you want" + chr(10) + "to check?")}</h1>'
                f'<p>&gt; {len(engine.drugs) if engine else label_count()} official drug labels. every line cited_</p></div>',
                unsafe_allow_html=True)
    with st.container():
        first = st.chat_input("Ask or tap the mic… e.g. can salbutamol be used in pregnancy?", key="first",
                              accept_audio=True)
    take_input(first)
    sug = {t: q for t, q in SUGGEST}
    pick = st.pills("Suggestions", list(sug), key=f"sug{chat['id']}", label_visibility="collapsed")
    if pick:
        ask(sug[pick])
        st.rerun()
else:
    for i, turn in enumerate(hist):
        render_turn(chat, i, turn, latest=(i == len(hist) - 1) and not st.session_state.pending)

    if st.session_state.pending:
        q, fresh = st.session_state.pending
        st.session_state.pending = None
        mic = '<span class="mic">🎙 voice</span>' if st.session_state.get("pending_voice") else ""
        st.markdown(f'<div class="row me"><div class="bub">{mic}{html.escape(q)}</div></div>', unsafe_allow_html=True)
        slot = st.empty()
        with slot.container():
            bot(win("labelens.exe ▸ reading labels…", '<span class="typing"><i></i><i></i><i></i></span>', live=True))
        if engine is None:                   # first question arrived before the library finished opening
            try:
                engine = load_engine()
            except Exception as e:
                bot(win("crash.exe", f"The library didn't open: {html.escape(str(e))}. Run python3 ingest.py, then restart.", err=True))
                st.stop()
        last_drug = next((t["res"]["drugs"][0] for t in reversed(hist) if t["res"].get("drugs")), None)
        q_search, rewritten = engine.contextualise(q, last_drug)
        t0 = time.time()
        try:
            res = dict(engine.answer(q_search, s) if fresh else cached_answer(q_search, dataclasses.astuple(s)))
        except Exception as e:
            res = {"status": "error", "answer": str(e), "sources": []}
        res["total"] = round(time.time() - t0, 1)
        if res.get("status") == "declined" and st.session_state.get("beyond_on", True) and res.get("reason") in agent.BEYOND_REASONS:
            with slot.container():
                bot(win("labelens.exe ▸ not in our labels, searching further…", '<span class="typing"><i></i><i></i><i></i></span>', live=True))
            try:
                ext = agent.beyond(q_search, res, engine.chat)
            except Exception:
                ext = None
            if ext:
                res["beyond"] = ext
        if res["status"] == "answered":                      # type the answer out, then settle
            words = res["answer"].split(" ")
            shown = ""
            for k, w in enumerate(words):
                shown += (" " if k else "") + w
                if k % 3 == 0 or k == len(words) - 1:
                    with slot.container():
                        bot(win("labelens.exe ▸ typing…", answer_html(shown), live=True))
                    time.sleep(0.012)
        # keep the finished answer on screen (no slot.empty) so nothing blinks out before the rerun
        hist.append({"q": q, "res": res, "fb": None, "searched": q_search if rewritten else None,
                     "brands": engine.brand_hits(q), "voice": st.session_state.pop("pending_voice", None)})
        if chat["title"] == "New chat":
            chat["title"] = short_title(q)          # instant placeholder
            try:
                client = engine.llm                 # AI title arrives in the background
            except Exception:
                client = None
            if client is not None:
                def _name(c=chat, question=q, llm=client):
                    c["title"] = ai_title(question, llm)
                    save_chats(background=True)
                threading.Thread(target=_name, daemon=True).start()
        save_chats()
        st.rerun()

    if hist:
        last = hist[-1]
        d = (last["res"].get("drugs") or [None])[0]
        fups, hint = {}, ""
        if last["res"].get("alternatives"):
            hint = "Read a related FDA label instead:"
            fups = {f"{a.title()}: {t.lower()}": tm.format(d=a) for a in last["res"]["alternatives"]
                    for t, tm in TOPICS.items() if t in ("Uses", "Side effects")}
        elif last["res"].get("tool") == "interaction_check" and last["res"]["status"] == "answered":
            a, b = last["res"]["pair"]
            fups = {f"Compare {a} vs {b}": f"Compare {a} vs {b}",
                    f"{a.title()}: interactions": f"Which drugs interact with {a}?",
                    f"{b.title()}: interactions": f"Which drugs interact with {b}?"}
        elif last["res"].get("tool") == "compare_drugs" and last["res"]["status"] == "answered":
            a, b = last["res"]["pair"]
            fups = {f"Do {a} and {b} interact?": f"Does {a} interact with {b}?",
                    f"{a.title()}: side effects": f"What are the side effects of {a}?",
                    f"{b.title()}: side effects": f"What are the side effects of {b}?"}
        elif d and last["res"]["status"] == "answered":
            fups = {t: tm.format(d=d) for t, tm in TOPICS.items() if tm.format(d=d) != last["q"]}
        elif last["res"].get("reason") == "personal_advice" or (
                last["res"]["status"] == "declined" and re.search(
                    r"\b(prescribe|recommend|should i|painkiller|give (him|her|my))\b", last["q"], re.I)):
            hint = "I can't choose for a patient, but I can show what the labels say:"
            if d:
                fups = {f"{d.title()}: {t.lower()}": tm.format(d=d) for t, tm in TOPICS.items()
                        if t in ("Uses", "Side effects", "Interactions", "Contraindications")}
            else:
                fups = {"Acetaminophen: warnings": "What warnings does the acetaminophen label give?",
                        "Ibuprofen: warnings": "What warnings does the ibuprofen label give?",
                        "Acetaminophen: max dose": "What is the maximum daily dose on the acetaminophen label?",
                        "Ibuprofen: who should avoid it": "Who should not take ibuprofen according to the label?"}
        if fups:
            if hint:
                st.markdown(f'<div class="meta" style="margin:6px 0 4px 46px">{hint}</div>', unsafe_allow_html=True)
            pick = st.pills("More", list(fups), key=f"fu{chat['id']}-{len(hist)}", label_visibility="collapsed")
            if pick:
                ask(fups[pick])
                st.rerun()

    typed = st.chat_input("Ask a follow-up, or tap the mic…", key="main", accept_audio=True)
    take_input(typed)

st.markdown('<div class="disc">labelens can be wrong ✦ check the cited label ✦ ask a clinician about a patient</div>',
            unsafe_allow_html=True)
