"""Netflix Mood Studio - a mood-based movie and TV show discovery app (Streamlit)."""

from __future__ import annotations

import hashlib
import html
import io
import json
import os
import random
import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# --------------------------------------------------------------------------- settings
DEFAULT_FILES = ["netflix_data.csv", "Netflix Data.csv", "Netflix_Data.csv"]
WATCHLIST_FILE = Path(os.environ.get("MOOD_WATCHLIST", "watchlist.json"))
PAGES = ["Home", "Discover", "Explore", "My Watchlist", "Mood Insights"]
PAGE_SIZE = 9

# Canonical field -> accepted column names (compared without spaces/punctuation).
ALIASES = {
    "id": ["showid", "id", "titleid"],
    "title": ["title", "name", "showtitle", "movietitle"],
    "type": ["type", "contenttype", "category"],
    "platform": ["platform", "network", "service"],
    "country": ["country", "countries", "origincountry"],
    "year": ["releaseyear", "year", "released"],
    "genre": ["genre", "genres", "listedin"],
    "age": ["agerating", "certificate", "maturityrating"],
    "duration": ["duration", "runtime", "length"],
    "imdb": ["imdbrating", "imdb", "imdbscore"],
    "trp": ["trprating", "trp"],
    "viewers": ["estimatedviewersmillions", "estimatedviewers", "viewersmillions", "viewers"],
    "description": ["description", "synopsis", "overview", "plot"],
}

# Known spelling variants. Anything not listed is left as written.
COUNTRY_FIX = {"usa": "United States", "u.s.a": "United States", "u.s.a.": "United States",
               "us": "United States", "u.k.": "United Kingdom", "uk": "United Kingdom",
               "indai": "India", "south krea": "South Korea"}
PLATFORM_FIX = {"netflix": "Netflix", "sony ent. television": "Sony Entertainment Television"}
AGE_FIX = {"TV 14": "TV-14", "U A 13+": "U/A 13+"}

# mood -> (core genres, related genres, line used in explanations, card gradient)
MOODS = {
    "Happy": (["Comedy", "Family"], ["Animation"], "light, feel-good viewing", "#ff9f1c,#ff4d6d"),
    "Sad": (["Drama", "Romance"], [], "a story that sits with your feelings", "#3a56d4,#6a2c91"),
    "Excited": (["Action", "Adventure"], ["Thriller", "Competition"], "high energy and momentum", "#ff2e2e,#ff8c00"),
    "Romantic": (["Romance"], [], "love stories and chemistry", "#ff4d8d,#b5179e"),
    "Bored": (["Reality", "Quiz", "Talk Show"], ["Action", "Comedy", "Competition"], "something lively to shake off boredom", "#00a6a6,#7b2cbf"),
    "Relaxed": (["Family", "Comedy"], ["Cooking", "Talk Show", "Animation"], "easy, low-stress watching", "#2a9d8f,#457b9d"),
    "Curious": (["Mystery", "Thriller"], ["Sci-Fi", "Quiz", "History"], "questions that keep you guessing", "#4361ee,#4cc9f0"),
    "Adventurous": (["Adventure", "Action"], ["Fantasy", "Survival", "Sci-Fi"], "big journeys and bold stakes", "#2d6a4f,#e09f3e"),
    "Inspired": (["Biography", "Drama"], ["History", "Historical", "Legal", "Medical"], "stories of people and turning points", "#f48c06,#9d4edd"),
    "Mysterious": (["Mystery", "Crime", "Thriller"], ["Spy"], "secrets, clues and suspense", "#240046,#c9184a"),
    "Emotional": (["Drama", "Romance"], ["Family", "Medical", "Period"], "heartfelt, character-driven moments", "#c9184a,#5a189a"),
    "Motivated": (["Sports", "Drama"], ["Competition", "Business", "Dance", "Singing"], "drive, ambition and effort", "#e85d04,#d00000"),
}


# --------------------------------------------------------------------------- data
def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _text(value) -> str:
    if pd.isna(value):
        return ""
    text = re.sub(r"\s+", " ", str(value)).strip()
    return "" if text.lower() in {"nan", "none", "null", "n/a", "na", "-"} else text


def split_genres(value: str) -> list[str]:
    """'sci fi / drama' -> ['Sci-Fi', 'Drama']"""
    tags = []
    for part in re.split(r"[/,|;]", value):
        part = _text(part)
        if not part:
            continue
        part = re.sub(r"\bsci[\s-]?fi\b", "Sci-Fi", part, flags=re.I)
        part = " ".join(w if w == "Sci-Fi" else w[:1].upper() + w[1:] for w in part.split(" "))
        if part not in tags:
            tags.append(part)
    return tags


def load_data(raw: bytes) -> tuple[pd.DataFrame, dict]:
    """Read and clean a CSV. Returns (dataframe with canonical columns, report)."""
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            header = raw.decode(encoding).split("\n", 1)[0]
            delimiter = max(",;\t|", key=header.count)  # a comma when none of them appears
            source = pd.read_csv(io.BytesIO(raw), dtype=str, encoding=encoding, sep=delimiter)
            break
        except UnicodeDecodeError:
            continue
    if source.empty:
        raise ValueError("The CSV file has no data rows.")

    lookup = {_key(c): c for c in source.columns}
    found = {field: next((lookup[n] for n in names if n in lookup), None) for field, names in ALIASES.items()}

    # A bare "rating" column can mean a score or an age certificate.
    generic_score = False
    if "rating" in lookup:
        share_numeric = pd.to_numeric(source[lookup["rating"]], errors="coerce").notna().mean()
        if share_numeric > 0.5 and not found["imdb"]:
            found["imdb"], generic_score = lookup["rating"], True
        elif share_numeric <= 0.5 and not found["age"]:
            found["age"] = lookup["rating"]

    if not found["title"]:
        raise ValueError("No title column found. The CSV needs a column such as 'title' or 'name'.")

    df = pd.DataFrame(index=source.index)
    for field, column in found.items():
        df[field] = source[column].map(_text) if column else ""

    rows_read = len(df)
    df = df[df["title"] != ""]
    df["title"] = df["title"].map(lambda t: t.title() if t.islower() else t)
    df["type"] = df["type"].map(lambda t: "Movie" if t.lower() in {"movie", "film"} else
                                "TV Show" if t.lower() in {"tv show", "tv", "series", "tv series", "show"} else t)
    df["country"] = df["country"].map(lambda c: COUNTRY_FIX.get(c.lower(), c))
    df["platform"] = df["platform"].map(lambda p: PLATFORM_FIX.get(p.lower(), p))
    df["age"] = df["age"].map(lambda a: AGE_FIX.get(a, a))
    df["genre"] = df["genre"].map(lambda g: " / ".join(split_genres(g)))
    df["year"] = pd.to_numeric(df["year"].replace({"twenty twenty": "2020"}), errors="coerce").astype("Int64")
    for field in ("imdb", "trp", "viewers"):
        df[field] = pd.to_numeric(df[field].str.replace(",", "", regex=False), errors="coerce")
    df.loc[~df["imdb"].between(0, 10), "imdb"] = float("nan")

    before = len(df)
    df = df.drop_duplicates(subset=[c for c in df.columns if found.get(c)]).reset_index(drop=True)
    duplicates = before - len(df)

    df["title_key"] = df["title"].str.casefold() + "|" + df["type"].str.casefold()
    df["uid"] = [hashlib.md5("|".join(map(str, row)).encode()).hexdigest()[:12]
                 for row in df[list(ALIASES)].itertuples(index=False)]

    movie_length = df["duration"].str.contains(r"min", case=False)
    season_length = df["duration"].str.contains(r"season|episode|part", case=False)
    df["duration_conflict"] = ((df["type"] == "TV Show") & movie_length) | ((df["type"] == "Movie") & season_length)
    df["duration"] = df["duration"].str.replace(r"^Movie:\s*", "", regex=True)

    report = {
        "columns": {f: c for f, c in found.items() if c},
        "rows_read": rows_read,
        "records": len(df),
        "duplicates": duplicates,
        "titles": df["title_key"].nunique(),
        "conflicts": int(df["duration_conflict"].sum()),
        "rating_label": "Rating" if generic_score else "IMDb",
    }
    return df, report


def has(df: pd.DataFrame, field: str) -> bool:
    """True when the dataset has at least one usable value in this field."""
    if field not in df:
        return False
    column = df[field]
    return bool(column.notna().any() and (column.astype(str) != "").any())


# --------------------------------------------------------------------------- recommendation engine
def _tag_matches(tag: str, genre: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(genre)}(?![\w-])", tag, flags=re.I) is not None


def match_genres(genre_text: str, mood: str) -> tuple[list[str], list[str]]:
    """Return the title's genre tags that match the mood's (core, related) genres."""
    core, related = MOODS[mood][0], MOODS[mood][1]
    tags = split_genres(genre_text)
    core_hits = [t for t in tags if any(_tag_matches(t, g) for g in core)]
    related_hits = [t for t in tags if t not in core_hits and any(_tag_matches(t, g) for g in related)]
    return core_hits, related_hits


def _scale(series: pd.Series) -> pd.Series:
    """Scale to 0-1. Missing values get a neutral-low 0.4 for ranking only."""
    low, high = series.min(), series.max()
    if pd.isna(low) or high == low:
        return pd.Series(0.4, index=series.index)
    return ((series - low) / (high - low)).fillna(0.4)


def recommend(df: pd.DataFrame, mood: str) -> pd.DataFrame:
    """Rank titles for a mood: genre fit first, then IMDb, TRP and audience size."""
    hits = [match_genres(g, mood) for g in df["genre"]]
    genre_score = []
    for (core, related), genre in zip(hits, df["genre"]):
        total = max(len(split_genres(genre)), 1)
        fit = (len(core) + 0.5 * len(related)) / total
        genre_score.append(0.5 + 0.5 * fit if core else fit)
    result = df.copy()
    result["core_hits"] = [h[0] for h in hits]
    result["related_hits"] = [h[1] for h in hits]
    result["is_core"] = [bool(h[0]) for h in hits]
    parts = [(55, pd.Series(genre_score, index=df.index))]
    for field, weight in (("imdb", 30), ("trp", 8), ("viewers", 7)):
        if has(df, field):
            parts.append((weight, _scale(df[field])))
    result["score"] = sum(w * s for w, s in parts) / sum(w for w, _ in parts) * 100
    result = keep(result, (bool(c or r) for c, r in hits))
    return result.sort_values(["is_core", "score", "title"], ascending=[False, False, True])


def one_per_title(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the first (best ranked) entry for each title + type."""
    return df.drop_duplicates("title_key")


def keep(df: pd.DataFrame, mask) -> pd.DataFrame:
    """Row filter that stays correct when the frame is already empty."""
    return df[pd.Series(list(mask), index=df.index, dtype=bool)]


def apply_filters(df, types="Both", min_rating=0.0, countries=(), platforms=()) -> pd.DataFrame:
    out = df
    if types == "Movies":
        out = out[out["type"] == "Movie"]
    elif types == "TV Shows":
        out = out[out["type"] == "TV Show"]
    if min_rating > 0:
        out = out[out["imdb"] >= min_rating]
    if countries:
        wanted = set(countries)
        out = keep(out, (bool(wanted & {p.strip() for p in c.split("/")}) for c in out["country"]))
    if platforms:
        out = out[out["platform"].isin(platforms)]
    return out


def search_titles(df: pd.DataFrame, query: str) -> pd.DataFrame:
    words = query.casefold().split()
    if not words:
        return df
    return keep(df, (all(w in t.casefold() for w in words) for t in df["title"]))


def explain(row, mood: str, rating_label: str = "IMDb") -> str:
    core, related = row["core_hits"], row["related_hits"]
    matched = " and ".join(core + related)
    kind, verb = ("genre", "makes") if len(core + related) == 1 else ("genres", "make")
    strength = "a direct" if core else "a related"
    text = f"Its {matched} {kind} {verb} it {strength} fit for {MOODS[mood][2]}."
    facts = []
    if pd.notna(row["imdb"]):
        facts.append(f"{rating_label} {row['imdb']:.1f}")
    if pd.notna(row["trp"]):
        facts.append(f"TRP {row['trp']:.1f}")
    if pd.notna(row["viewers"]):
        facts.append(f"{row['viewers']:g}M estimated viewers")
    if facts:
        text += " Dataset figures: " + ", ".join(facts) + "."
    return text


def mood_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mood in MOODS:
        matches = one_per_title(recommend(df, mood)) if len(df) else df
        movies = int((matches["type"] == "Movie").sum())
        shows = int((matches["type"] == "TV Show").sum())
        rows.append({"Mood": mood, "Movies": movies, "TV Shows": shows, "Total": len(matches)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- watchlist
def read_store() -> dict:
    try:
        data = json.loads(WATCHLIST_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def write_store() -> None:
    try:
        WATCHLIST_FILE.write_text(json.dumps(st.session_state.watchlist), encoding="utf-8")
    except OSError:
        st.toast("Could not write the watchlist file. It is kept for this session only.")


def toggle_watch(title_key: str, uid: str) -> None:
    watch = st.session_state.watchlist
    if title_key in watch:
        del watch[title_key]
        st.toast("Removed from your watchlist")
    else:
        watch[title_key] = uid
        st.toast("Saved to your watchlist")
    write_store()


def clear_watchlist() -> None:
    st.session_state.watchlist = {}
    write_store()


# --------------------------------------------------------------------------- state callbacks
def go(page: str) -> None:
    st.session_state.page = page


def pick_mood(mood: str) -> None:
    st.session_state.mood = mood
    st.session_state.page = "Discover"
    st.session_state.surprise = None
    st.session_state.shown = PAGE_SIZE


def show_more(key: str) -> None:
    st.session_state[key] += PAGE_SIZE


def surprise(uids: list[str]) -> None:
    pool = [u for u in uids if u != st.session_state.surprise] or uids
    st.session_state.surprise = random.choice(pool)


def reset_filters() -> None:
    st.session_state.f_type = "Both"
    st.session_state.f_rating = 0.0
    st.session_state.f_country = []
    st.session_state.f_platform = []
    st.session_state.f_all = False


# --------------------------------------------------------------------------- styling
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;800&display=swap');
html, body, .stApp, .stApp button, .stApp input {font-family:'Outfit',sans-serif;}
.stApp {background:radial-gradient(900px 500px at 8% -5%,rgba(229,9,20,.22),transparent 60%),
 radial-gradient(900px 600px at 100% 0%,rgba(123,44,191,.25),transparent 60%),#0b0a0f;color:#f4f1f7;}
header[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:1240px;padding-top:3.2rem;}
[data-testid="stSidebar"] {background:#121017;border-right:1px solid #26212f;}
.brand {font-size:1.5rem;font-weight:800;margin-bottom:.4rem;}
.brand span, .grad {background:linear-gradient(90deg,#ff2e4d,#ff5fa2,#a45cff);-webkit-background-clip:text;
 background-clip:text;color:transparent;}
.st-key-nav button {border-radius:999px;background:#17141e;border:1px solid #2d2737;color:#cfc8d8;}
.st-key-nav button:hover {border-color:#ff5fa2;color:#fff;}
.st-key-nav button[kind="primary"] {background:linear-gradient(90deg,#e50914,#c9187a,#7b2cbf);border:0;color:#fff;}
.hero {border-radius:28px;padding:3.2rem 2rem;margin:1rem 0 1.4rem;text-align:center;border:1px solid #34283f;
 background:linear-gradient(135deg,rgba(229,9,20,.28),rgba(201,24,122,.18),rgba(90,24,154,.32));
 box-shadow:0 24px 60px rgba(0,0,0,.45);}
.hero h1 {font-size:clamp(2rem,5vw,3.6rem);font-weight:800;margin:0;padding:0;color:#fff;}
.hero p {color:#d8cfe2;font-size:1.08rem;margin:.6rem 0 0;}
.head h2 {font-size:2rem;font-weight:800;margin:.8rem 0 0;padding:0;color:#fff;}
.head p {color:#a9a1b5;margin:.2rem 0 1rem;}
[class*="st-key-mood_"] button {min-height:120px;border:1px solid rgba(255,255,255,.14);border-radius:22px;
 box-shadow:0 12px 28px rgba(0,0,0,.4);transition:transform .25s,box-shadow .25s,filter .25s;color:#fff;}
[class*="st-key-mood_"] button:hover {transform:translateY(-6px);filter:brightness(1.15);color:#fff;
 box-shadow:0 20px 40px rgba(201,24,122,.35);border-color:#fff;}
[class*="st-key-mood_"] button p {font-size:.85rem;line-height:1.5;}
[class*="st-key-mood_"] button strong {font-size:1.45rem;display:block;}
[class*="st-key-card_"] {background:linear-gradient(180deg,#1a1622,#121017);border:1px solid #2b2535;
 border-radius:22px;padding:.8rem;box-shadow:0 10px 30px rgba(0,0,0,.35);transition:transform .25s,border-color .25s;
 height:100%;}
[class*="st-key-card_"]:hover {transform:translateY(-5px);border-color:#c9187a;}
.poster {height:130px;border-radius:16px;display:flex;align-items:flex-end;justify-content:space-between;
 padding:.8rem 1rem;position:relative;overflow:hidden;}
.poster .mono {font-size:3.4rem;font-weight:800;color:rgba(255,255,255,.9);line-height:1;}
.poster .kind {background:rgba(0,0,0,.45);padding:.2rem .7rem;border-radius:999px;font-size:.75rem;color:#fff;}
.name {font-size:1.22rem;font-weight:600;margin:.7rem 0 .35rem;color:#fff;line-height:1.25;}
.chips {display:flex;flex-wrap:wrap;gap:.35rem;margin-bottom:.55rem;}
.chip {background:#241e2e;border:1px solid #372f45;border-radius:999px;padding:.12rem .6rem;font-size:.76rem;color:#d5cde0;}
.chip.gold {background:#3a2b0b;border-color:#76591a;color:#ffd166;}
.chip.match {background:#3a1029;border-color:#8d2660;color:#ff8fc4;}
.facts {color:#a9a1b5;font-size:.85rem;line-height:1.55;}
.why {margin-top:.55rem;border-left:3px solid #c9187a;padding-left:.65rem;font-size:.85rem;color:#ddd5e6;}
.stApp [data-testid="stButton"] button:not([kind="primary"]) {border-radius:14px;}
[class*="st-key-card_"] button, .st-key-actions button {background:#211b2b;border:1px solid #3b3149;color:#fff;}
[class*="st-key-card_"] button:hover, .st-key-actions button:not([kind="primary"]):hover {border-color:#ff5fa2;color:#ff8fc4;}
.st-key-actions button[kind="primary"] {background:linear-gradient(90deg,#e50914,#c9187a);border:0;color:#fff;}
.st-key-spotlight {border:1px solid #c9187a;border-radius:26px;padding:1rem;margin-bottom:1rem;
 background:linear-gradient(135deg,rgba(229,9,20,.14),rgba(90,24,154,.18));}
[data-testid="stMetric"] {background:#17141e;border:1px solid #2d2737;border-radius:18px;padding:1rem;}
.empty {text-align:center;padding:2.6rem;border:1px dashed #3b3149;border-radius:22px;color:#a9a1b5;margin:1rem 0;}
"""


def inject_css() -> None:
    mood_css = "".join(
        f".stApp .st-key-mood_{m} button{{background:linear-gradient(135deg,{v[3]});}}" for m, v in MOODS.items())
    st.markdown(f"<style>{CSS}{mood_css}</style>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- UI helpers
def esc(value) -> str:
    return html.escape(str(value)).replace("$", "&#36;")


def block(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def heading(title: str, subtitle: str) -> None:
    block(f'<div class="head"><h2>{esc(title)}</h2><p>{esc(subtitle)}</p></div>')


def empty(message: str) -> None:
    block(f'<div class="empty">{esc(message)}</div>')


def card_html(row, report: dict, mood: str | None, show_count: int) -> str:
    gradients = [v[3] for v in MOODS.values()]
    gradient = gradients[int(hashlib.md5(row["title"].encode()).hexdigest(), 16) % len(gradients)]
    initials = "".join(w[0] for w in re.findall(r"\w+", row["title"])[:2]).upper() or "?"
    kind = f'<span class="kind">{esc(row["type"])}</span>' if row["type"] else ""
    chips = []
    if pd.notna(row["imdb"]):
        chips.append(f'<span class="chip gold">{report["rating_label"]} {row["imdb"]:.1f}</span>')
    if mood:
        chips.append(f'<span class="chip match">Mood score {row["score"]:.0f}</span>')
    if pd.notna(row["year"]):
        chips.append(f'<span class="chip">{row["year"]}</span>')
    if row["age"]:
        chips.append(f'<span class="chip">{esc(row["age"])}</span>')

    facts = []
    columns = report["columns"]
    for field, label in (("genre", "Genre"), ("country", "Country"), ("platform", "Platform"), ("duration", "Duration")):
        if field not in columns:
            continue
        value = row[field] or "Not listed"
        if field == "duration" and row["duration_conflict"]:
            value += " (conflicts with content type in dataset)"
        facts.append(f"<b>{label}:</b> {esc(value)}")
    extra = []
    if pd.notna(row["trp"]):
        extra.append(f"TRP {row['trp']:.1f}")
    if pd.notna(row["viewers"]):
        extra.append(f"{row['viewers']:g}M viewers (est.)")
    if extra:
        facts.append(esc(" · ".join(extra)))
    if show_count > 1:
        facts.append(f"{show_count} differing entries for this title in the dataset")

    why = f'<div class="why">{esc(explain(row, mood, report["rating_label"]))}</div>' if mood else ""
    if not mood and row["description"]:
        why = f'<div class="why">{esc(row["description"])}</div>'
    return (f'<div class="poster" style="background:linear-gradient(135deg,{gradient})">'
            f'<span class="mono">{esc(initials)}</span>{kind}</div>'
            f'<div class="name">{esc(row["title"])}</div><div class="chips">{"".join(chips)}</div>'
            f'<div class="facts">{"<br>".join(facts)}</div>{why}')


def card(row, report, mood, area: str, counts: dict) -> None:
    with st.container(key=f"card_{area}_{row['uid']}"):
        block(card_html(row, report, mood, counts.get(row["title_key"], 1)))
        saved = row["title_key"] in st.session_state.watchlist
        st.button("Remove from Watchlist" if saved else "Add to Watchlist", key=f"w_{area}_{row['uid']}",
                  on_click=toggle_watch, args=(row["title_key"], row["uid"]), width="stretch")


def grid(rows: pd.DataFrame, report, mood, area: str, counts: dict) -> None:
    records = rows.to_dict("records")
    for start in range(0, len(records), 3):
        for column, row in zip(st.columns(3), records[start:start + 3]):
            with column:
                card(row, report, mood, area, counts)


# --------------------------------------------------------------------------- pages
def page_home(ctx) -> None:
    block('<div class="hero"><h1>How Are You Feeling Today?</h1>'
          '<p>Choose a mood and we will line up <span class="grad"><b>movies and shows</b></span> '
          'from your library to match it.</p></div>')
    if not ctx["has_genre"]:
        empty("This dataset has no genre information, so mood matching is unavailable. Use Explore instead.")
        return
    stats = mood_stats(ctx["filtered"]).set_index("Mood")
    moods = list(MOODS)
    for start in range(0, len(moods), 4):
        for column, mood in zip(st.columns(4), moods[start:start + 4]):
            row = stats.loc[mood]
            if "type" in ctx["report"]["columns"]:
                detail = (f"{row['Movies']} movie{'' if row['Movies'] == 1 else 's'} · "
                          f"{row['TV Shows']} TV show{'' if row['TV Shows'] == 1 else 's'}")
            else:
                detail = f"{row['Total']} titles"
            column.button(f"**{mood}**\n\n{detail}", key=f"mood_{mood}", on_click=pick_mood,
                          args=(mood,), width="stretch")
    st.caption("Counts are unique titles that pass your current filters.")


def page_discover(ctx) -> None:
    mood = st.session_state.mood
    if not ctx["has_genre"]:
        empty("This dataset has no genre information, so mood matching is unavailable.")
        return
    if not mood:
        heading("Discover", "Pick a mood to get personalised recommendations.")
        st.button("Choose a mood", type="primary", on_click=go, args=("Home",))
        return

    core, related = MOODS[mood][0], MOODS[mood][1]
    note = "Matching " + ", ".join(core) + (f" · also {', '.join(related)}" if related else "")
    heading(f"Feeling {mood}?", note)
    ranked = recommend(ctx["filtered"], mood)
    results = ranked if st.session_state.f_all else one_per_title(ranked)

    with st.container(key="actions"):
        a, b, c = st.columns([1.2, 1.2, 3])
        a.button("Surprise Me", type="primary", on_click=surprise, args=(list(results["uid"]),),
                 disabled=results.empty, width="stretch")
        b.button("Change mood", on_click=go, args=("Home",), width="stretch")
        c.selectbox("Switch mood", list(MOODS), index=list(MOODS).index(mood), key=f"switch_{mood}",
                    label_visibility="collapsed",
                    on_change=lambda: pick_mood(st.session_state[f"switch_{mood}"]))

    if results.empty:
        empty("No titles match this mood with the current filters. Lower the minimum rating or reset the filters.")
        st.button("Reset filters", key="reset_discover", on_click=reset_filters)
        return

    chosen = results[results["uid"] == st.session_state.surprise]
    if not chosen.empty:
        with st.container(key="spotlight"):
            st.markdown("#### Your surprise pick")
            left, _ = st.columns([1.4, 1])
            with left:
                card(chosen.iloc[0].to_dict(), ctx["report"], mood, "surprise", ctx["counts"])

    st.caption(f"{len(results)} recommendations, best matches first")
    grid(results.head(st.session_state.shown), ctx["report"], mood, "discover", ctx["counts"])
    if len(results) > st.session_state.shown:
        st.button("Load more", key="more_discover", on_click=show_more, args=("shown",), width="stretch")


def page_explore(ctx) -> None:
    heading("Explore", "Search by title and browse the whole library. Sidebar filters apply here too.")
    df, report = ctx["df"], ctx["report"]
    query = st.text_input("Search titles", placeholder="Type a movie or TV show name", key="query")
    left, right = st.columns(2)
    genres = sorted({t for g in df["genre"] for t in split_genres(g)})
    picked = left.multiselect("Genre", genres, key="x_genre") if genres else []
    sorts = {"Title A to Z": ("title", True)}
    for field, label in (("imdb", f"Highest {report['rating_label']}"), ("year", "Newest release"),
                         ("trp", "Highest TRP"), ("viewers", "Most viewed")):
        if has(df, field):
            sorts[label] = (field, False)
    order = right.selectbox("Sort by", list(sorts), key="x_sort")

    found = search_titles(ctx["filtered"], query)
    if picked:
        found = keep(found, (bool(set(picked) & set(split_genres(g))) for g in found["genre"]))
    field, ascending = sorts[order]
    found = found.sort_values([field, "title"], ascending=[ascending, True], na_position="last")
    if not st.session_state.f_all:
        found = one_per_title(found)

    if query.strip():
        hidden = search_titles(df, query)["title_key"].nunique() - search_titles(ctx["filtered"], query)["title_key"].nunique()
        if hidden > 0:
            st.info(f"{hidden} more matching title(s) are hidden by your sidebar filters.")

    signature = (query, tuple(picked), order)
    if st.session_state.get("x_signature") != signature:
        st.session_state.x_signature, st.session_state.x_shown = signature, PAGE_SIZE

    if found.empty:
        empty("Nothing found. Try another title or relax the filters.")
        return
    st.caption(f"{len(found)} results")
    grid(found.head(st.session_state.x_shown), report, None, "explore", ctx["counts"])
    if len(found) > st.session_state.x_shown:
        st.button("Load more", key="more_explore", on_click=show_more, args=("x_shown",), width="stretch")


def page_watchlist(ctx) -> None:
    heading("My Watchlist", "Your saved favourites. Sidebar filters do not hide anything here.")
    df = ctx["df"]
    by_uid = df.set_index("uid", drop=False)
    rows = [by_uid.loc[uid].to_dict() for uid in st.session_state.watchlist.values() if uid in by_uid.index]
    if not rows:
        empty("Your watchlist is empty. Add titles from Discover or Explore.")
        st.button("Find something to watch", type="primary", on_click=go, args=("Home",))
        return
    saved = pd.DataFrame(rows)
    st.caption(f"{len(saved)} saved title(s)")
    grid(saved, ctx["report"], None, "watch", ctx["counts"])
    export = saved[[f for f in ctx["report"]["columns"] if f in saved]].rename(columns=ctx["report"]["columns"])
    with st.container(key="actions"):
        a, b = st.columns(2)
        a.download_button("Download watchlist (CSV)", export.to_csv(index=False).encode("utf-8"),
                          "my_watchlist.csv", "text/csv", width="stretch")
        b.button("Clear watchlist", on_click=clear_watchlist, width="stretch")


def style_chart(figure, title: str):
    figure.update_layout(title=title, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                         plot_bgcolor="rgba(0,0,0,0)", font_family="Outfit, sans-serif", title_font_family="Outfit, sans-serif", legend_title_text="",
                         margin=dict(l=10, r=10, t=55, b=10))
    return figure


def draw(figure, title: str) -> None:
    st.plotly_chart(style_chart(figure, title), width="stretch", theme=None)


def page_insights(ctx) -> None:
    heading("Mood Insights", "Statistics from your dataset, using the current sidebar filters. Each title counts once.")
    data = one_per_title(ctx["filtered"])
    report = ctx["report"]
    if data.empty:
        empty("No titles match the current filters.")
        return
    metrics = [("Unique titles", f"{len(data)}")]
    if "type" in report["columns"]:
        metrics += [("Movies", int((data["type"] == "Movie").sum())), ("TV shows", int((data["type"] == "TV Show").sum()))]
    if has(data, "imdb"):
        metrics.append((f"Average {report['rating_label']}", f"{data['imdb'].mean():.2f}"))
    for column, (label, value) in zip(st.columns(len(metrics)), metrics):
        column.metric(label, value)

    colors = ["#ff2e4d", "#9d4edd", "#ff5fa2", "#4cc9f0"]
    if ctx["has_genre"]:
        stats = mood_stats(ctx["filtered"])
        values = ["Movies", "TV Shows"] if "type" in report["columns"] else ["Total"]
        figure = px.bar(stats, x="Mood", y=values, color_discrete_sequence=colors)
        figure.update_layout(xaxis_title=None, yaxis_title="Titles")
        draw(figure, "Titles available for each mood")
        st.dataframe(stats, hide_index=True, width="stretch")

    left, right = st.columns(2)
    if ctx["has_genre"]:
        tags = data["genre"].map(split_genres).explode().dropna().value_counts().head(10).sort_values()
        if len(tags):
            with left:
                figure = px.bar(x=tags.values, y=tags.index, orientation="h", color_discrete_sequence=["#c9187a"])
                figure.update_layout(xaxis_title="Titles", yaxis_title=None)
                draw(figure, "Top genres")
    if has(data, "country"):
        countries = data.loc[data["country"] != "", "country"].value_counts().head(10).sort_values()
        with right:
            figure = px.bar(x=countries.values, y=countries.index, orientation="h", color_discrete_sequence=["#7b2cbf"])
            figure.update_layout(xaxis_title="Titles", yaxis_title=None)
            draw(figure, "Top countries")
    left, right = st.columns(2)
    if has(data, "imdb"):
        with left:
            figure = px.histogram(data, x="imdb", nbins=18, color_discrete_sequence=["#ff2e4d"])
            figure.update_layout(xaxis_title=report["rating_label"], yaxis_title="Titles", bargap=.08)
            draw(figure, f"{report['rating_label']} rating spread")
    if has(data, "year"):
        years = data["year"].dropna().astype(int).value_counts().sort_index()
        with right:
            figure = px.area(x=years.index, y=years.values, color_discrete_sequence=["#ff5fa2"])
            figure.update_layout(xaxis_title="Release year", yaxis_title="Titles")
            draw(figure, "Titles by release year")


# --------------------------------------------------------------------------- app
def find_default() -> Path | None:
    for folder in (Path.cwd(), Path(__file__).resolve().parent):
        for name in DEFAULT_FILES:
            if (folder / name).is_file():
                return folder / name
    return None


def sidebar_filters(df, report) -> pd.DataFrame:
    st.sidebar.markdown("### Filters")
    types, rating, countries, platforms = "Both", 0.0, [], []
    if "type" in report["columns"]:
        types = st.sidebar.radio("Content type", ["Both", "Movies", "TV Shows"], key="f_type", horizontal=True)
    if has(df, "imdb"):
        rating = st.sidebar.slider(f"Minimum {report['rating_label']} rating", 0.0, 10.0, step=0.1, key="f_rating")
    if has(df, "country"):
        options = sorted({p.strip() for c in df["country"] for p in c.split("/") if p.strip()})
        countries = st.sidebar.multiselect("Country", options, key="f_country", placeholder="All countries")
    if has(df, "platform"):
        options = sorted(p for p in df["platform"].unique() if p)
        platforms = st.sidebar.multiselect("Platform", options, key="f_platform", placeholder="All platforms")
    st.sidebar.toggle("Show repeated title entries", key="f_all",
                      help="Off: each title appears once. On: show every differing row in the dataset.")
    st.sidebar.button("Reset filters", on_click=reset_filters, width="stretch")
    return apply_filters(df, types, rating, countries, platforms)


def main() -> None:
    st.set_page_config(page_title="Netflix Mood Studio", layout="wide")
    for key, value in {"page": "Home", "mood": None, "surprise": None, "shown": PAGE_SIZE,
                       "x_shown": PAGE_SIZE, "f_type": "Both", "f_rating": 0.0,
                       "f_country": [], "f_platform": [], "f_all": False}.items():
        st.session_state.setdefault(key, value)
    if "watchlist" not in st.session_state:
        st.session_state.watchlist = read_store()
    inject_css()

    st.sidebar.markdown('<div class="brand"><span>Netflix Mood Studio</span></div>', unsafe_allow_html=True)
    upload = st.sidebar.file_uploader("Upload your CSV", type=["csv"])
    default = find_default()
    if upload is None and default is None:
        block('<div class="hero"><h1>Netflix Mood Studio</h1><p>Upload your CSV in the sidebar to begin.</p></div>')
        return
    try:
        raw = upload.getvalue() if upload is not None else default.read_bytes()
        df, report = load_data(raw)
    except Exception as error:  # shown to the user instead of a traceback
        st.error(f"Could not load this file: {error}")
        return

    # A new dataset invalidates filter choices that may not exist in it.
    fingerprint = hashlib.md5(raw).hexdigest()
    if st.session_state.get("fingerprint") not in (None, fingerprint):
        reset_filters()
        st.session_state.surprise = None
        st.session_state.pop("x_genre", None)
        st.session_state.pop("x_sort", None)
    st.session_state.fingerprint = fingerprint

    filtered = sidebar_filters(df, report)
    with st.sidebar.expander("Dataset report"):
        st.write(f"{report['rows_read']} rows read, {report['duplicates']} exact duplicates removed, "
                 f"{report['records']} records, {report['titles']} unique titles.")
        if report["conflicts"]:
            st.write(f"{report['conflicts']} records have a duration that conflicts with their content type.")
        st.write("Columns in use: " + ", ".join(report["columns"].values()))

    with st.container(key="nav"):
        for column, page in zip(st.columns(len(PAGES)), PAGES):
            label = page
            if page == "My Watchlist":
                saved = set(st.session_state.watchlist.values()) & set(df["uid"])
                label = f"{page} ({len(saved)})"
            column.button(label, key=f"nav_{_key(page)}", on_click=go, args=(page,), width="stretch",
                          type="primary" if st.session_state.page == page else "secondary")

    context = {"df": df, "report": report, "filtered": filtered, "has_genre": has(df, "genre"),
               "counts": df["title_key"].value_counts().to_dict()}
    {"Home": page_home, "Discover": page_discover, "Explore": page_explore,
     "My Watchlist": page_watchlist, "Mood Insights": page_insights}[st.session_state.page](context)


if __name__ == "__main__":
    main()
