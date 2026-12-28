import os
import re
import gzip
import pickle
import joblib
import pandas as pd
import numpy as np
import unicodedata
import streamlit as st
from typing import Dict, Any, Tuple

# ==========================================
# 🎨 アプリの基本設定 & サンドベージュ×エメラルド 明るいライトテーマ
# ==========================================
st.set_page_config(
    page_title="地方競馬AI 勝ち子ちゃん (Python純正・2頭軸5点特化版)",
    page_icon="🏇",
    layout="wide"
)

st.markdown("""
<style>
    /* 全体背景：JRA版（水色）と区別できる明るいクリーム＆サンドベージュ基調 */
    .stApp {
        background: linear-gradient(150deg, #fdfbf7 0%, #f4efe6 55%, #eef5f0 100%);
        color: #1e293b;
    }
    .block-container {
        padding-top: 2.8rem;
        padding-bottom: 2.5rem;
    }
    /* サイドバー */
    section[data-testid="stSidebar"] {
        background-color: #f7f3eb;
        border-right: 1px solid #e2d9c8;
    }

    /* === ブラウザのダークモード対策（ボタン・ラジオ・タブを白背景×濃文字に強制固定） === */
    .stButton > button,
    .stDownloadButton > button {
        background-color: #ffffff !important;
        color: #065f46 !important;
        border: 1.5px solid #10b981 !important;
        border-radius: 8px !important;
        font-weight: 800 !important;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08) !important;
    }
    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background-color: #ecfdf5 !important;
        border-color: #059669 !important;
        color: #047857 !important;
    }
    div[data-testid="stRadio"] label,
    div[data-testid="stRadio"] label p,
    div[data-testid="stRadio"] span {
        color: #0f172a !important;
        font-weight: 700 !important;
    }
    button[data-baseweb="tab"],
    button[data-baseweb="tab"] p {
        color: #334155 !important;
        font-weight: 700 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"],
    button[data-baseweb="tab"][aria-selected="true"] p {
        color: #059669 !important;
        font-weight: 800 !important;
    }

    /* セクション見出し：ディープエメラルド×ゴールドライン */
    .section-header {
        font-size: 1.25rem;
        font-weight: 800;
        color: #065f46;
        margin: 1.3rem 0 0.85rem 0;
        border-left: 6px solid #059669;
        border-bottom: 2px solid #d1fae5;
        padding: 4px 0 6px 12px;
        background: rgba(255, 255, 255, 0.7);
        border-radius: 0 6px 6px 0;
    }

    /* コース物理バナー */
    .course-banner {
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-left: 5px solid #0284c7;
        padding: 12px 16px;
        border-radius: 8px;
        margin-bottom: 18px;
        font-size: 0.96rem;
        color: #0f172a;
        font-weight: 600;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
    }

    /* 推奨買い目カード（明るい白＋エメラルド＆アンバー枠） */
    .bet-card-main {
        background: #ffffff;
        border: 2px solid #10b981;
        border-left: 8px solid #059669;
        padding: 18px 22px;
        border-radius: 10px;
        margin-bottom: 16px;
        box-shadow: 0 4px 14px rgba(16, 185, 129, 0.12);
    }
    /* 見送り注意カード */
    .bet-card-ken {
        background: #fff8f8;
        border: 2px solid #f43f5e;
        border-left: 8px solid #e11d48;
        padding: 18px 22px;
        border-radius: 10px;
        margin-bottom: 16px;
        box-shadow: 0 4px 14px rgba(225, 29, 72, 0.08);
    }
    .bet-title-green {
        font-size: 1.18rem;
        font-weight: 800;
        color: #047857;
        margin-bottom: 10px;
    }
    .bet-title-red {
        font-size: 1.18rem;
        font-weight: 800;
        color: #be123c;
        margin-bottom: 10px;
    }
    .bet-pill {
        display: inline-block;
        background: linear-gradient(135deg, #059669, #047857);
        color: #ffffff;
        font-weight: 800;
        padding: 5px 13px;
        border-radius: 6px;
        font-size: 1.05rem;
        margin: 3px 6px 3px 0;
        box-shadow: 0 2px 4px rgba(5, 150, 105, 0.25);
    }
    .bet-pill-sub {
        display: inline-block;
        background: #fef3c7;
        color: #92400e;
        border: 1px solid #f59e0b;
        font-weight: 700;
        padding: 4px 11px;
        border-radius: 6px;
        font-size: 0.98rem;
        margin: 3px 6px 3px 0;
    }

    /* 出走馬テーブル（クリーンな白ベース） */
    .table-container {
        overflow-x: auto;
        border-radius: 10px;
        border: 1px solid #d6d3d1;
        box-shadow: 0 3px 10px rgba(0, 0, 0, 0.06);
    }
    .kachi-table {
        width: 100%;
        border-collapse: collapse;
        background-color: #ffffff;
        white-space: nowrap;
        font-size: 14.5px;
    }
    .kachi-table th {
        padding: 11px 8px;
        text-align: center;
        background: #ecfdf5;
        border-bottom: 2px solid #10b981;
        font-size: 14px;
        font-weight: 800;
        color: #065f46;
    }
    .kachi-table td {
        padding: 9px 7px;
        text-align: center;
        border-bottom: 1px solid #f1f5f9;
        color: #1e293b;
        vertical-align: middle;
    }
    .kachi-table tr:hover td {
        background-color: #f8fafc;
    }
    .row-top4 td {
        background-color: #fffbeb;
    }

    /* 印バッジ */
    .badge-mark {
        color: #fff;
        padding: 4px 9px;
        border-radius: 6px;
        font-weight: 800;
        display: inline-block;
        min-width: 44px;
        font-size: 13.5px;
        text-align: center;
    }
    .badge-honmei { background: #dc2626; }
    .badge-taikou { background: #2563eb; }
    .badge-tana   { background: #059669; }
    .badge-renka  { background: #d97706; }
    .badge-chuu   { background: #7c3aed; }
    .badge-keshi  { background: #e2e8f0; color: #64748b; }

    /* 枠番バッジ */
    .waku-badge {
        display: inline-block;
        width: 24px;
        height: 24px;
        line-height: 24px;
        border-radius: 4px;
        text-align: center;
        font-weight: 800;
        font-size: 13.5px;
    }

    /* 物理タグバッジ */
    .phys-tag-hot  { display: inline-block; background: #fef3c7; color: #92400e; border: 1px solid #f59e0b; padding: 2px 7px; border-radius: 4px; font-size: 12px; font-weight: 700; margin: 1px; }
    .phys-tag-warn { display: inline-block; background: #ffe4e6; color: #be123c; border: 1px solid #fb7185; padding: 2px 7px; border-radius: 4px; font-size: 12px; font-weight: 700; margin: 1px; }
    .phys-tag-info { display: inline-block; background: #e0f2fe; color: #0369a1; border: 1px solid #38bdf8; padding: 2px 7px; border-radius: 4px; font-size: 12px; font-weight: 700; margin: 1px; }

    /* レース属性バッジ */
    .race-badge { padding: 3px 10px; border-radius: 5px; font-size: 13px; font-weight: 700; margin-left: 8px; vertical-align: middle; }
    .badge-shinba { background: #ea580c; color: #fff; }
    .badge-age2   { background: #0d9488; color: #fff; }
    .badge-old    { background: #059669; color: #fff; }
</style>
""", unsafe_allow_html=True)

FUTURE_CSV = "future_races_chiho.csv"
CACHE_FILE = "app_cache_chiho.pkl"

if 'selected_race_id' not in st.session_state:
    st.session_state['selected_race_id'] = None

# ==========================================
# 📊 全14場 コース物理特性DB（トラックバイアス網羅版）
# ==========================================
COURSE_PHYSICS_DB: Dict[Tuple[str, int], Dict[str, Any]] = {
    ("大井", 1200): {"fav_waku": [6, 7, 8], "fav_style": ["逃", "先"], "summary": "【大井1200m・外枠先行有利】直線約386m。外枠先行馬が被せて押し切る。内枠の差し追込は砂を被り厳しい。"},
    ("大井", 1400): {"fav_waku": [5, 6, 7, 8], "fav_style": ["逃", "先", "差"], "summary": "【大井1400m・外スムーズ先行差し】内枠で包まれるとロス大。中〜外枠からスムーズに運べる先行・好位差し優勢。"},
    ("大井", 1600): {"fav_waku": [6, 7, 8], "fav_style": ["先", "差"], "summary": "【大井1600m・内回り砂被り注意】1〜2枠は砂被りリスク甚大。7〜8枠の好位差し・外先行が特注。"},
    ("大井", 1800): {"fav_waku": [1, 2, 3, 4], "fav_style": ["逃", "先"], "summary": "【大井1800m・内枠ロス軽減】1角までの距離があり内枠先行馬が経済コースを立ち回れる。"},
    ("川崎", 900):  {"fav_waku": [1, 2, 3], "fav_style": ["逃"], "summary": "【川崎900m・内枠電撃逃げ】スタートから1角までが短く、1〜3枠の快速逃げ馬が圧倒的有利。"},
    ("川崎", 1400): {"fav_waku": [1, 2, 3], "fav_style": ["逃", "先"], "summary": "【川崎1400m・イン先行絶対】タイトなスパイラルカーブ。1〜3枠の逃げ・先行馬が最短距離で粘り込む。"},
    ("川崎", 1500): {"fav_waku": [1, 2, 3, 4], "fav_style": ["逃", "先"], "summary": "【川崎1500m・内枠先行有利】外枠は1角で外を回される距離ロスが響く。内枠先行が基本。"},
    ("川崎", 1600): {"fav_waku": [1, 2, 3], "fav_style": ["逃", "先"], "summary": "【川崎1600m・内枠先行絶対】内ラチ沿いを確保できる1〜3枠の先行馬が圧倒的有利。"},
    ("船橋", 1200): {"fav_waku": [6, 7, 8], "fav_style": ["逃", "先"], "summary": "【船橋1200m・外枠先行有利】スパイラルカーブでスピードが落ちにくく、外枠から被せていく先行馬が好走。"},
    ("船橋", 1600): {"fav_waku": [1, 2, 3, 4], "fav_style": ["逃", "先", "差"], "summary": "【船橋1600m・内〜中枠立ち回り】1角までの距離が長く枠順差は小さめだが、内〜中枠の先行・好位差しが安定。"},
    ("浦和", 800):  {"fav_waku": [1, 2, 3], "fav_style": ["逃"], "summary": "【浦和800m・内枠逃げ一択】1〜3枠のスタート速い逃げ馬がそのまま押し切る。"},
    ("浦和", 1400): {"fav_waku": [1, 2, 3], "fav_style": ["逃", "先"], "summary": "【浦和1400m・内枠先行絶対】1〜3枠の逃げ先行が絶対有利。7〜8枠は3〜4角で外を回され距離ロス甚大。"},
    ("浦和", 1500): {"fav_waku": [1, 2, 3], "fav_style": ["逃", "先"], "summary": "【浦和1500m・内枠先行絶対】スタート直後にコーナーがあり、1〜3枠の先行馬が圧倒的有利。"},
    ("門別", 1000): {"fav_waku": [6, 7, 8], "fav_style": ["逃", "先"], "summary": "【門別1000m・外枠スピード有利】砂が深く、外から被せてスピードに乗れる6〜8枠先行が有利。"},
    ("門別", 1200): {"fav_waku": [6, 7, 8], "fav_style": ["先", "差"], "summary": "【門別1200m・外差しも効くパワー馬場】直線の攻防が長く、外枠からスムーズに加速できる先行・差しが優勢。"},
    ("門別", 1700): {"fav_waku": [1, 2, 3, 4], "fav_style": ["逃", "先"], "summary": "【門別1700m・内枠先行粘り込み】1角までの距離が短く、内枠先行馬がペースを握りやすい。"},
    ("盛岡", 1200): {"fav_waku": [6, 7, 8], "fav_style": ["逃", "先"], "summary": "【盛岡1200m・外枠先行有利】ワンターンでスピード勝負。外枠から砂を被らず先行する馬が優勢。"},
    ("盛岡", 1400): {"fav_waku": [5, 6, 7, 8], "fav_style": ["先", "差"], "summary": "【盛岡1400m・起伏あるタフコース】高低差が大きく直線も長い。外から伸びる好位差しが台頭。"},
    ("盛岡", 1600): {"fav_waku": [5, 6, 7, 8], "fav_style": ["先", "差"], "summary": "【盛岡1600m・ワンターン外枠有利】内枠は包まれやすく、外枠の先行・差し馬が能力を発揮しやすい。"},
    ("水沢", 1300): {"fav_waku": [1, 2, 3], "fav_style": ["逃", "先"], "summary": "【水沢1300m・超小回り内枠先行】直線が短く小回り。1〜3枠の逃げ・先行馬がそのまま粘り込む。"},
    ("水沢", 1400): {"fav_waku": [1, 2, 3], "fav_style": ["逃", "先"], "summary": "【水沢1400m・イン先行絶対】1〜3枠の先行馬が圧倒的有利。外枠の差し・追込は届きにくい。"},
    ("水沢", 1600): {"fav_waku": [1, 2, 3], "fav_style": ["逃", "先"], "summary": "【水沢1600m・内枠先行有利】4角ポケット発走で1角までが短く、内枠先行馬が圧倒的有利。"},
    ("金沢", 1400): {"fav_waku": [1, 2, 3, 4], "fav_style": ["逃", "先"], "summary": "【金沢1400m・イン前残り顕著】砂が軽くスピードが出やすい。1〜4枠の逃げ・先行馬が押し切る。"},
    ("金沢", 1500): {"fav_waku": [1, 2, 3, 4], "fav_style": ["逃", "先"], "summary": "【金沢1500m・前残りコース】3〜4角で前が止まりにくく、内〜中枠の先行馬が圧倒的有利。"},
    ("笠松", 1400): {"fav_waku": [1, 2, 3], "fav_style": ["逃", "先"], "summary": "【笠松1400m・超小回りインベタ絶対】3〜4角のインをロスなく回る1〜3枠の逃げ・先行馬が圧倒的有利。"},
    ("笠松", 1600): {"fav_waku": [1, 2, 3], "fav_style": ["逃", "先"], "summary": "【笠松1600m・内枠先行有利】小回りで外を回すと距離ロス大。1〜3枠の先行粘り込みが基本。"},
    ("名古屋", 920):  {"fav_waku": [1, 2, 3], "fav_style": ["逃"], "summary": "【名古屋920m・内枠電撃戦】1〜3枠のテンの速い逃げ馬がそのまま押し切る。"},
    ("名古屋", 1500): {"fav_waku": [5, 6, 7, 8], "fav_style": ["逃", "先"], "summary": "【名古屋1500m・外枠先行有利】コース改修後、直線が長く外枠からスムーズに先行できる馬が好走。"},
    ("名古屋", 1700): {"fav_waku": [5, 6, 7, 8], "fav_style": ["逃", "先", "差"], "summary": "【名古屋1700m・外枠スムーズ立ち回り】砂が深くスタミナ要。外枠から被されずに運べる先行・好位差し優勢。"},
    ("園田", 820):  {"fav_waku": [1, 2, 3], "fav_style": ["逃"], "summary": "【園田820m・内枠逃げ絶対】1〜3枠の快速逃げ馬がハナを切ればまず止まらない。"},
    ("園田", 1230): {"fav_waku": [1, 2, 3, 4], "fav_style": ["逃", "先"], "summary": "【園田1230m・内枠先行有利】3角ポケット発走で1〜4枠の先行馬が最短距離で粘り込む。"},
    ("園田", 1400): {"fav_waku": [1, 2, 3], "fav_style": ["逃", "先"], "summary": "【園田1400m・内枠先行絶対】小回りタイト。内枠(1〜3枠)先行がそのまま雪崩れ込む。"},
    ("姫路", 1400): {"fav_waku": [1, 2, 3, 4], "fav_style": ["逃", "先"], "summary": "【姫路1400m・内枠先行有利】園田同様の小回り平坦。1〜4枠の先行馬がそのまま押し切る。"},
    ("高知", 1300): {"fav_waku": [6, 7, 8], "fav_style": ["逃", "先", "差"], "summary": "【高知1300m・イン砂地獄】内ラチ沿いの砂が深く失速しやすい。6〜8枠から外を通る先行・捲り差しが圧勝。"},
    ("高知", 1400): {"fav_waku": [6, 7, 8], "fav_style": ["逃", "先", "差"], "summary": "【高知1400m・イン砂地獄】内枠(1〜3枠)は深い砂で失速。外枠(6〜8枠)からの先行・捲り差しが圧勝。"},
    ("高知", 1600): {"fav_waku": [6, 7, 8], "fav_style": ["先", "差"], "summary": "【高知1600m・外枠捲り差し有利】内を避けて外から長く脚を使える6〜8枠が圧倒的有利。"},
    ("佐賀", 1300): {"fav_waku": [5, 6, 7, 8], "fav_style": ["逃", "先"], "summary": "【佐賀1300m・内砂深い外先行有利】インコースの砂が深く避けるのがセオリー。5〜8枠の先行馬が有利。"},
    ("佐賀", 1400): {"fav_waku": [5, 6, 7, 8], "fav_style": ["逃", "先", "差"], "summary": "【佐賀1400m・外枠有利・イン避け】1〜2枠は深い砂を走らされる。中〜外枠から外目を通す先行・差しが優勢。"}
}

def get_course_physics_info(place_name: str, distance_num: Any) -> Dict[str, Any]:
    p = str(place_name).strip()
    try: d = int(float(distance_num))
    except: d = 1400
    if (p, d) in COURSE_PHYSICS_DB:
        return COURSE_PHYSICS_DB[(p, d)]
    for (kp, kd), val in COURSE_PHYSICS_DB.items():
        if kp == p and abs(kd - d) <= 200:
            return {"fav_waku": val["fav_waku"], "fav_style": val["fav_style"], "summary": f"【{p}{d}m・準拠バイアス】{val['summary']}"}
    return {"fav_waku": [], "fav_style": ["逃", "先"], "summary": f"【{p}{d}m】地方標準ダートコース。基本的に先行力と砂を被らない位置取りが重要。"}

# ==========================================
# 🔧 ヘルパー関数
# ==========================================
def clean_name(text: Any) -> str:
    if pd.isna(text): return ""
    return re.sub(r'[\s・･.\-ー_]+', '', unicodedata.normalize('NFKC', str(text))).strip().upper()

def format_body_weight_clean(raw_bw: Any) -> str:
    if pd.isna(raw_bw): return "-"
    s = str(raw_bw).strip()
    m = re.match(r'^(\d{3,4}\([+-]?\d+\))', s)
    if m: return m.group(1)
    m2 = re.match(r'^(\d{3,4})', s)
    return m2.group(1) if m2 else s

def get_badge_class(mark: str) -> str:
    if pd.isna(mark): return "badge-keshi"
    if "◎" in mark: return "badge-honmei"
    elif "◯" in mark: return "badge-taikou"
    elif "▲" in mark: return "badge-tana"
    elif "△" in mark: return "badge-renka"
    elif "注" in mark: return "badge-chuu"
    return "badge-keshi"

def get_frame_badge_html(wakuban: Any) -> str:
    try: w = int(float(wakuban))
    except: return "<span class='waku-badge' style='background:#e2e8f0; color:#334155;'>-</span>"
    colors = {
        1: ("#ffffff", "#0f172a", "1px solid #94a3b8"),
        2: ("#1e293b", "#ffffff", "none"),
        3: ("#dc2626", "#ffffff", "none"),
        4: ("#2563eb", "#ffffff", "none"),
        5: ("#facc15", "#0f172a", "none"),
        6: ("#16a34a", "#ffffff", "none"),
        7: ("#ea580c", "#ffffff", "none"),
        8: ("#ec4899", "#ffffff", "none"),
    }
    bg, fg, border = colors.get(w, ("#e2e8f0", "#334155", "none"))
    return f"<span class='waku-badge' style='background:{bg}; color:{fg}; border:{border};'>{w}</span>"

def build_physics_tags_html(row: pd.Series, course_info: Dict[str, Any], total_horses: int, track_cond: str = "良") -> str:
    """Python側で近走生ログ・枠順・脚質・斤量・道悪実績から物理タグHTMLを生成"""
    badges = []
    try: waku = int(float(row.get('枠番', 0)))
    except: waku = 0
    kyaku = str(row.get('公式脚質', row.get('脚質_アプリ用', '-'))).strip()
    fav_waku = course_info.get("fav_waku", [])
    fav_style = course_info.get("fav_style", [])

    is_fav_waku = (waku > 0 and waku in fav_waku)
    if is_fav_waku and kyaku in fav_style:
        badges.append("<span class='phys-tag-hot'>🔥枠×脚質ドンピシャ</span>")
    elif is_fav_waku:
        badges.append("<span class='phys-tag-info'>有利枠</span>")
    elif fav_waku and waku > 0 and waku not in fav_waku and len(fav_waku) <= 4:
        if (min(fav_waku) >= 5 and waku <= 2) or (max(fav_waku) <= 4 and waku >= 7):
            badges.append("<span class='phys-tag-warn'>⚠️逆バイアス枠</span>")

    for idx in [1, 2]:
        r_raw = str(row.get(f'前走{idx}_着順', ''))
        m_rank = re.search(r'(\d+)', r_raw)
        p_rank = int(m_rank.group(1)) if m_rank else 99
        p_pass = str(row.get(f'前走{idx}_通過順', ''))
        pass_nums = [int(x) for x in re.findall(r'\d+', p_pass)]
        first_c = pass_nums[0] if pass_nums else None
        last_c = pass_nums[-1] if pass_nums else None
        try: p_agari = float(str(row.get(f'前走{idx}_上がり3F', '')))
        except: p_agari = 99.0

        if p_rank >= 6 and last_c is not None and last_c >= max(7, int(total_horses * 0.6)) and p_agari <= 38.8:
            badges.append(f"<span class='phys-tag-hot'>🔥着順詐欺({idx}走前・脚余し)</span>")
            break
        elif p_rank >= 6 and first_c is not None and first_c <= 2:
            badges.append(f"<span class='phys-tag-hot'>🔥着順詐欺({idx}走前・先行潰れ)</span>")
            break

    if track_cond in ["重", "不良"]:
        for idx in [1, 2, 3]:
            baba_past = str(row.get(f'前走{idx}_馬場', '')).strip()
            r_raw = str(row.get(f'前走{idx}_着順', ''))
            m_rank = re.search(r'(\d+)', r_raw)
            p_rank = int(m_rank.group(1)) if m_rank else 99
            if baba_past in ["重", "不良"] and p_rank <= 3:
                badges.append(f"<span class='phys-tag-hot'>💧道悪巧者({baba_past}{p_rank}着)</span>")
                break

    try: kinryo = float(row.get('斤量', 55.0))
    except: kinryo = 55.0
    if kinryo <= 51.0:
        badges.append("<span class='phys-tag-info'>軽量51kg以下</span>")
    elif kinryo >= 58.0:
        badges.append("<span class='phys-tag-warn'>酷量58kg↑</span>")

    return " ".join(badges) if badges else "<span style='color:#94a3b8; font-size:12px;'>-</span>"

@st.cache_data
def load_future_data() -> pd.DataFrame:
    if not os.path.exists(FUTURE_CSV): return pd.DataFrame()
    for enc in ['utf-8-sig', 'utf-8', 'cp932']:
        try:
            df = pd.read_csv(FUTURE_CSV, dtype={'race_id': str, '枠番': str, '馬番': str}, low_memory=False, encoding=enc)
            if not df.empty:
                df['race_id'] = pd.to_numeric(df['race_id'], errors='coerce').fillna(0).astype(np.int64).astype(str)
                df['place_code'] = df['race_id'].astype(str).str[4:6]
                df['place_name'] = df.get('place_name', '地方')
                df['r_num'] = pd.to_numeric(df['r_num'], errors='coerce').fillna(1).astype(int)
                df['day_label'] = df['date'].astype(str).str.strip() if 'date' in df.columns else "当日"
                df['馬名_clean'] = df['馬名'].astype(str).apply(clean_name)
                return df
        except: continue
    return pd.DataFrame()

@st.cache_resource
def load_cache() -> Dict[str, Any]:
    if os.path.exists(CACHE_FILE):
        try:
            return joblib.load(CACHE_FILE)
        except Exception:
            try:
                with gzip.open(CACHE_FILE, "rb") as f:
                    return pickle.load(f)
            except Exception:
                pass
    return {}

df_future = load_future_data()

# ==========================================
# 🎯 データ結合 & 勝率・AI指数計算（△2 ➔ 注 変換）
# ==========================================
def render_race_predictions(race_id_target: str, track_cond: str):
    if df_future.empty: return None
    cache_data = load_cache()
    if not cache_data:
        st.warning("⚠️ キャッシュファイル (app_cache_chiho.pkl) が見つかりません。")
        return None
    
    cached_item = cache_data.get(str(race_id_target))
    if not cached_item:
        st.warning(f"⚠️ 選択されたレース ({race_id_target}) の予測スコアがキャッシュ内に未登録です。")
        return None

    if isinstance(cached_item, dict) and "records" in cached_item:
        df = pd.DataFrame(cached_item["records"])
    elif isinstance(cached_item, list):
        df = pd.DataFrame(cached_item)
    else:
        return None

    if df.empty: return None

    df['馬名_clean'] = df['馬名'].apply(clean_name)
    df_f = df_future[df_future['race_id'].astype(str) == str(race_id_target)].copy()
    if df_f.empty:
        return None
    
    target_cols = [c for c in df_f.columns if '前走' in c or 'オッズ' in c or '人気' in c or '性齢' in c or c == '馬体重']
    df = df.drop(columns=[c for c in target_cols if c in df.columns], errors='ignore')
    df = pd.merge(df, df_f[['馬名_clean'] + target_cols], on='馬名_clean', how='left')

    target_score_col = f'score_{track_cond}' if f'score_{track_cond}' in df.columns else 'score_disp_base'
    df['base_score'] = pd.to_numeric(df.get(target_score_col, df.get('score_disp_base', 70)), errors='coerce').fillna(70)
    df['raw_score'] = pd.to_numeric(df.get('rank_score_raw', np.nan), errors='coerce')

    # PKL内の馬場別スコアと生スコア(rank_score_raw)を正確に反映
    if df['raw_score'].notna().any() and df['raw_score'].nunique() > 1:
        baba_bonus = df['base_score'] - pd.to_numeric(df.get('score_disp_base', df['base_score']), errors='coerce').fillna(df['base_score'])
        eff_raw = df['raw_score'] + (baba_bonus / 12.0)
        exp_scores = np.exp(eff_raw - eff_raw.max())
        df['win_prob'] = exp_scores / exp_scores.sum()
    else:
        exp_scores = np.exp((df['base_score'] - df['base_score'].max()) / 16.0)
        df['win_prob'] = exp_scores / exp_scores.sum()

    df = df.sort_values(by=['base_score', 'win_prob'], ascending=[False, False]).reset_index(drop=True)
    # 5番手（旧△2）を「注」に変換
    mark_list = ['◎', '◯', '▲', '△1', '注']
    df['印'] = [mark_list[i] if i < len(mark_list) else '消' for i in range(len(df))]

    return df

# ==========================================
# 📝 Gemini読み込み用テキスト生成関数（コメント生成に必要な全要素入り・買い目なし）
# ==========================================
def build_race_mark_text_for_gemini(r_info: pd.Series, res_df: pd.DataFrame, track_cond: str, is_shinba: bool = False) -> str:
    """Geminiに根拠のある予想コメントを書かせるための構造化テキスト（1レース分）"""
    place = r_info.get('place_name', '地方')
    r_num = int(r_info.get('r_num', 1))
    r_name = str(r_info.get('race_name', ''))
    dist = r_info.get('distance', 1400)
    surf = r_info.get('surface', 'ダ')
    date_str = str(r_info.get('day_label', ''))

    course_info = get_course_physics_info(place, dist)
    bias_summary = course_info.get("summary", "")
    total_horses = len(res_df)

    lines = [
        f"[RACE] date={date_str} track={place} r={r_num} name={r_name} course={surf}{dist}m baba={track_cond} headcount={total_horses}",
        f"[BIAS] {bias_summary}"
    ]

    if is_shinba or len(res_df) < 4:
        lines.append("[STATUS] SKIP (shinba_or_insufficient_data)")
        return "\n".join(lines) + "\n"

    # 上位5頭（◎, ◯, ▲, △1, 注）の全情報を出力
    for idx in range(min(5, len(res_df))):
        row = res_df.iloc[idx]
        mark = row.get('印', '消')
        waku = row.get('枠番', '-')
        u_num = int(float(row['馬番']))
        name = row.get('馬名', '-')
        jockey = str(row.get('騎手', '-')).strip()
        kyaku = str(row.get('公式脚質', row.get('脚質_アプリ用', '-'))).strip()
        kinryo = float(row.get('斤量', 55.0))
        bw_clean = format_body_weight_clean(row.get('馬体重'))
        score = float(row.get('base_score', 70.0))
        raw_val = row.get('raw_score', np.nan)
        raw_str = f"{float(raw_val):+.3f}" if pd.notna(raw_val) else "NA"
        prob = float(row.get('win_prob', 0.0)) * 100

        try:
            pop_val = int(float(row.get('人気', 0)))
            pop_str = str(pop_val) if pop_val > 0 else "NA"
        except:
            pop_str = "NA"
        try:
            odds_val = float(row.get('オッズ', 0))
            odds_str = f"{odds_val:.1f}" if odds_val > 0 else "NA"
        except:
            odds_str = "NA"

        # HTMLタグを除去した物理タグ文字列
        phys_html = build_physics_tags_html(row, course_info, total_horses, track_cond)
        phys_txt = re.sub(r'<[^>]+>', ' ', phys_html).strip()
        phys_txt = re.sub(r'\s+', ',', phys_txt) if phys_txt and phys_txt != '-' else "none"

        lines.append(
            f"{mark} {waku}枠{u_num:02d} {name} | jockey={jockey} style={kyaku} wt={kinryo:.1f}kg bw={bw_clean} "
            f"score={score:.1f} raw={raw_str} prob={prob:.1f}% pop={pop_str} odds={odds_str} tags={phys_txt}"
        )

    return "\n".join(lines) + "\n"

def build_all_races_mark_text_for_gemini(day_df: pd.DataFrame, track_cond: str) -> str:
    """選択日の全競馬場・全レースをGemini読み込み用テキストに一括変換"""
    if day_df.empty:
        return ""
    date_str = str(day_df['day_label'].iloc[0])
    blocks = [
        f"# KACHIKO_CHIHO_MARKS date={date_str} baba={track_cond} note=delta2_converted_to_chuu",
        "# FORMAT: <mark> <waku>枠<umaban> <name> | jockey= style= wt= bw= score= raw= prob= pop= odds= tags=",
        ""
    ]

    for place in day_df['place_name'].unique():
        place_df = day_df[day_df['place_name'] == place]
        for r_num in sorted(place_df['r_num'].unique()):
            r_row = place_df[place_df['r_num'] == r_num].iloc[0]
            rid = str(r_row['race_id'])
            res_df = render_race_predictions(rid, track_cond)
            if res_df is None or res_df.empty:
                continue
            r_name = str(r_row.get('race_name', ''))
            has_no_past = res_df['前走1_着順'].isna().all() or (res_df['前走1_着順'].astype(str).str.strip() == '').all()
            is_shinba = ("新馬" in r_name) or has_no_past
            blocks.append(build_race_mark_text_for_gemini(r_row, res_df, track_cond, is_shinba=is_shinba))
            blocks.append("")

    return "\n".join(blocks)

def generate_main_table(disp_df: pd.DataFrame, course_info: Dict[str, Any], track_cond: str, is_shinba: bool = False) -> str:
    total_horses = len(disp_df)
    html = "<div class='table-container'><table class='kachi-table'>"
    prob_header = "参考勝率" if is_shinba else "AI勝率"
    mark_header = "印(参考)" if is_shinba else "印"
    html += (
        f"<tr><th>順位</th><th>{mark_header}</th><th>枠</th><th>馬番</th><th style='text-align:left;'>馬名</th>"
        f"<th>性齢</th><th>斤量</th><th>馬体重</th><th>騎手</th><th>脚質</th>"
        f"<th>人気(オッズ)</th><th>AI指数 (生値)</th><th>{prob_header}</th><th style='text-align:left;'>物理・展開判定</th></tr>"
    )
    for idx, r in disp_df.iterrows():
        row_cls = "row-top4" if (idx < 4 and not is_shinba) else ""
        w_badge = get_frame_badge_html(r.get('枠番'))
        m_num = int(float(r.get('馬番', 0))) if pd.notna(r.get('馬番')) else 0
        win_val = float(r.get('win_prob', 0)) * 100
        kinryo_val = float(r.get('斤量', 55.0))
        bw_clean = format_body_weight_clean(r.get('馬体重'))
        mark = r.get('印', '消')
        kyaku = str(r.get('公式脚質', r.get('脚質_アプリ用', '-')))
        
        try:
            pop_val = int(float(r.get('人気', 0)))
            odds_val = float(r.get('オッズ', 0))
            pop_str = f"<b>{pop_val}</b>人気 <span style='font-size:0.85em; color:#64748b;'>({odds_val:.1f}倍)</span>" if pop_val > 0 else "<span style='color:#94a3b8;'>-</span>"
        except:
            pop_str = "<span style='color:#94a3b8;'>-</span>"

        base_sc_val = float(r.get('base_score', 70.0))
        raw_sc_val = r.get('raw_score', np.nan)
        raw_sub = f" <span style='font-size:0.82em; color:#64748b;'>({float(raw_sc_val):+.2f})</span>" if pd.notna(raw_sc_val) else ""
        score_disp = "-" if is_shinba else f"<b style='color:#047857; font-size:15.5px;'>{base_sc_val:.1f}</b>{raw_sub}"

        prob_disp = f"<span style='color:#64748b;'>({win_val:.1f}%)</span>" if is_shinba else f"<b>{win_val:.1f}%</b>"
        mark_disp = "<span class='badge-mark badge-keshi'>-</span>" if is_shinba else f"<span class='badge-mark {get_badge_class(mark)}'>{mark}</span>"
        phys_html = build_physics_tags_html(r, course_info, total_horses, track_cond)

        html += (
            f"<tr class='{row_cls}'>"
            f"<td style='color:#64748b; font-weight:bold;'>{idx+1}</td>"
            f"<td>{mark_disp}</td>"
            f"<td>{w_badge}</td>"
            f"<td><b style='font-size:15.5px;'>{m_num:02d}</b></td>"
            f"<td style='text-align:left; font-weight:800; color:#0f172a;'>{r.get('馬名', '-')}</td>"
            f"<td>{r.get('性齢', '-')}</td>"
            f"<td>{kinryo_val:.1f}kg</td>"
            f"<td>{bw_clean}</td>"
            f"<td>{r.get('騎手', '-')}</td>"
            f"<td>{kyaku}</td>"
            f"<td>{pop_str}</td>"
            f"<td>{score_disp}</td>"
            f"<td>{prob_disp}</td>"
            f"<td style='text-align:left;'>{phys_html}</td>"
            f"</tr>"
        )
    html += "</table></div>"
    return html

def clear_all_caches():
    st.cache_data.clear()
    st.cache_resource.clear()

# ==========================================
# 🎯 メイン画面ロジック（Python純正・即時描画）
# ==========================================
st.sidebar.markdown("### 🏇 勝ち子ちゃん 地方AI")
st.sidebar.button("🔄 データ・キャッシュ再読込", on_click=clear_all_caches, use_container_width=True)

if df_future.empty:
    st.warning("出馬表データ (future_races_chiho.csv) が見つかりません。")
    st.stop()

st.markdown("<div class='section-header' style='margin-top: 0;'>🎯 開催場・レース選択</div>", unsafe_allow_html=True)
avail_dates = sorted(df_future['day_label'].unique())
sel_date = st.radio("開催日", avail_dates, horizontal=True, label_visibility="collapsed")
day_df = df_future[df_future['day_label'] == sel_date]
places = day_df['place_name'].unique()

place_tabs = st.tabs([f"🏟️ {p}" for p in places])
for i, place in enumerate(places):
    with place_tabs[i]:
        place_df = day_df[day_df['place_name'] == place]
        for j in range(0, len(place_df['r_num'].unique()), 6):
            cols = st.columns(6)
            for k, r in enumerate(sorted(place_df['r_num'].unique())[j:j+6]):
                r_id = str(place_df[place_df['r_num'] == r]['race_id'].iloc[0])
                if cols[k].button(f"{r}R", key=f"btn_{r_id}", use_container_width=True):
                    st.session_state['selected_race_id'] = r_id

# 古い開催日のrace_idがセッションに残っている場合はリセット（IndexError防止）
t_id = str(st.session_state.get('selected_race_id') or '')
valid_race_ids = set(day_df['race_id'].astype(str).unique())
if t_id not in valid_race_ids:
    if not day_df.empty:
        st.session_state['selected_race_id'] = str(day_df['race_id'].iloc[0])
        t_id = st.session_state['selected_race_id']
    else:
        st.session_state['selected_race_id'] = None
        t_id = ''

if t_id:
    matched_rows = day_df[day_df['race_id'].astype(str) == t_id]
    if matched_rows.empty:
        st.info("上のボタンからレースを選択してください。")
        st.stop()
    r_info = matched_rows.iloc[0]
    
    csv_baba_raw = str(r_info.get('track_condition', '良')).strip()
    baba_norm_map = {'良': '良', '稍': '稍重', '稍重': '稍重', '重': '重', '不': '不良', '不良': '不良'}
    csv_baba = baba_norm_map.get(csv_baba_raw, '良')
    baba_options = ["良", "稍重", "重", "不良"]
    default_baba_idx = baba_options.index(csv_baba) if csv_baba in baba_options else 0
    track_condition = st.sidebar.radio("💧 想定馬場状態", options=baba_options, index=default_baba_idx)

    # サイドバー：当日の全場・全レース一括DL（Gemini読み込み用）
    all_mark_txt = build_all_races_mark_text_for_gemini(day_df, track_condition)
    if all_mark_txt:
        st.sidebar.download_button(
            label="📥 全場・全レース印を一括DL (.txt)",
            data=all_mark_txt.encode("utf-8"),
            file_name=f"gemini_marks_all_{sel_date}.txt",
            mime="text/plain",
            use_container_width=True
        )

    st.markdown("---")
    res_df = render_race_predictions(t_id, track_condition)
    if res_df is None: st.stop()
    
    place_name_val = r_info.get('place_name', '地方')
    r_num_val = int(r_info.get('r_num', 1))
    dist_val = r_info.get('distance', 1400)
    race_name_str = str(r_info.get('race_name', ''))
    course_info = get_course_physics_info(place_name_val, dist_val)
    course_physics_desc = course_info["summary"]

    has_no_past = res_df['前走1_着順'].isna().all() or (res_df['前走1_着順'].astype(str).str.strip() == '').all()
    is_shinba = ("新馬" in race_name_str) or has_no_past
    is_age2 = (not is_shinba) and ("2歳" in race_name_str or "２歳" in race_name_str or res_df['性齢'].astype(str).str.contains('2').all())

    if is_shinba:
        mode_badge_html = "<span class='race-badge badge-shinba'>🐴 新馬・初出走戦 (見送り)</span>"
    elif is_age2:
        mode_badge_html = "<span class='race-badge badge-age2'>🌱 2歳若馬戦</span>"
    else:
        mode_badge_html = "<span class='race-badge badge-old'>🔥 古馬・上級条件戦</span>"
    
    st.markdown(
        f"<h2 style='color:#0f172a; margin-bottom:8px;'>🏇 {place_name_val} {r_num_val}R 【{race_name_str}】 {mode_badge_html} "
        f"<span style='font-size:17px; color:#475569;'>({r_info.get('surface','ダ')}{dist_val}m / 想定馬場: {track_condition})</span></h2>",
        unsafe_allow_html=True
    )
    st.markdown(f"<div class='course-banner'>🧭 コースバイアス: {course_physics_desc}</div>", unsafe_allow_html=True)

    # ==========================================
    # 🎯 実戦最適ロジック：◎◯2頭軸 5点フォーメーション自動生成
    # ==========================================
    if is_shinba or len(res_df) < 4:
        st.markdown("""
        <div class='bet-card-ken'>
            <div class='bet-title-red'>⚠️ 見送り推奨（ケン）— 過去走データ不足</div>
            <div style='color:#9f1239; font-size:15px;'>新馬・初出走戦または少頭数のため、PythonAIの指数算出対象外です。</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        h1, h2, h3, h4 = res_df.iloc[0], res_df.iloc[1], res_df.iloc[2], res_df.iloc[3]
        u1 = int(float(h1['馬番']))
        u2 = int(float(h2['馬番']))
        u3 = int(float(h3['馬番']))
        u4 = int(float(h4['馬番']))

        pair_12 = f"{min(u1,u2):02d}-{max(u1,u2):02d}"
        pair_13 = f"{min(u1,u3):02d}-{max(u1,u3):02d}"
        pair_14 = f"{min(u1,u4):02d}-{max(u1,u4):02d}"
        pair_23 = f"{min(u2,u3):02d}-{max(u2,u3):02d}"
        pair_24 = f"{min(u2,u4):02d}-{max(u2,u4):02d}"

        try: pop1 = int(float(h1.get('人気', 0)))
        except: pop1 = 0
        try: pop2 = int(float(h2.get('人気', 0)))
        except: pop2 = 0

        warn_notes = []
        if r_num_val <= 6:
            warn_notes.append(f"前半レース（{r_num_val}R）のためデータ精度・安定度は後半戦（8R以降）より低め")
        if pop1 >= 4:
            warn_notes.append(f"◎（{u1:02d} {h1['馬名']}）が{pop1}番人気（人気薄軸のため見送り検討）")
        if pop1 in [1, 2] and pop2 in [1, 2]:
            warn_notes.append(f"◎({pop1}人気)－◯({pop2}人気)の上位人気対決：馬連オッズが5.0倍未満なら「{pair_12}」を切って残り4点（400円）推奨")

        if r_num_val <= 6 or pop1 >= 4:
            card_cls = "bet-card-ken"
            title_cls = "bet-title-red"
            card_title = f"⚠️ 慎重・見送り検討レース（{place_name_val} {r_num_val}R）"
        else:
            card_cls = "bet-card-main"
            title_cls = "bet-title-green"
            card_title = f"🏆 勝負推奨：Python上位4頭 ◎◯2頭軸フォーメーション（計5点＝500円）"

        warn_html = ""
        if warn_notes:
            warn_items = "".join([f"<li>{w}</li>" for w in warn_notes])
            warn_html = f"<ul style='margin: 10px 0 0 0; padding-left: 20px; color: #be123c; font-size: 14px; font-weight: 600; line-height: 1.6;'>{warn_items}</ul>"

        st.markdown(f"""
        <div class='{card_cls}'>
            <div class='{title_cls}'>{card_title}</div>
            <div style='margin-bottom: 10px; font-size: 15.5px; color: #0f172a;'>
                <b>2頭軸</b>：◎ <b>{u1:02d} {h1['馬名']}</b> ／ ◯ <b>{u2:02d} {h2['馬名']}</b>
                &nbsp;➔&nbsp;
                <b>相手</b>：▲ <b>{u3:02d} {h3['馬名']}</b> ／ △1 <b>{u4:02d} {h4['馬名']}</b>
            </div>
            <div>
                <span class='bet-pill'>本線: {pair_12}</span>
                <span class='bet-pill-sub'>{pair_13}</span>
                <span class='bet-pill-sub'>{pair_14}</span>
                <span class='bet-pill-sub'>{pair_23}</span>
                <span class='bet-pill-sub'>{pair_24}</span>
            </div>
            <div style='margin-top: 10px; font-size: 14px; color: #334155;'>
                💡 <b>資金管理ルール</b>：馬連 <b style='color:#047857;'>{pair_12}</b> の締切直前オッズが <b>5.0倍以上</b> なら5点フル買い（500円）、<b>5.0倍未満</b> なら {pair_12} を除いた4点（400円）または見送り。
            </div>
            {warn_html}
        </div>
        """, unsafe_allow_html=True)

    # 選択中レースの印テキストをダウンロード（Gemini読み込み用・買い目なし・全要素入り）
    single_mark_txt = build_race_mark_text_for_gemini(r_info, res_df, track_condition, is_shinba=is_shinba)
    st.download_button(
        label=f"📥 {place_name_val}{r_num_val}R のGemini分析用テキストをDL (.txt)",
        data=single_mark_txt.encode("utf-8"),
        file_name=f"gemini_mark_{sel_date}_{place_name_val}_{r_num_val}R.txt",
        mime="text/plain",
        use_container_width=True
    )

    st.markdown("<div class='section-header'>📊 出走馬 AI指数・物理判定一覧（Python純正モデル）</div>", unsafe_allow_html=True)
    st.markdown(generate_main_table(res_df, course_info, track_condition, is_shinba=is_shinba), unsafe_allow_html=True)