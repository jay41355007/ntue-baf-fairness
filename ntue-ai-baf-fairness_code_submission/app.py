"""Interactive Streamlit Demo for NTUE AI Competition (AI 程式設計組)."""

from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.inference import BAFInferenceEngine, DEFAULT_BUNDLE_PATH

ROOT_DIR = Path(__file__).resolve().parent
SUMMARY_PATH = ROOT_DIR / "assets" / "results_summary.json"
FIGURES_DIR = ROOT_DIR / "assets" / "figures"
CASES_PATH = ROOT_DIR / "artifacts" / "sample_test_cases.csv"

st.set_page_config(
    page_title="打詐不誤殺｜線上開戶風險分流與公平性審計系統",
    page_icon="🛡️",
    layout="wide",
)

HOUSING_LABELS = {
    "BA": "自有住宅／無房貸（高齡常見・代碼 BA）",
    "BB": "房貸自住（穩定型・代碼 BB）",
    "BC": "一般租屋（最常見基準・代碼 BC）",
    "BD": "與配偶／家人同住（代碼 BD）",
    "BE": "外宿租屋／中青年常見（代碼 BE）",
    "BF": "親友借住／宿舍（代碼 BF）",
    "BG": "其他居住型態（少見・代碼 BG）",
}

DEVICE_OS_LABELS = {
    "windows": "Windows 電腦",
    "macintosh": "蘋果 Mac 電腦",
    "linux": "Linux 電腦",
    "x11": "X11 桌面系統",
    "other": "手機或其他裝置",
}

HIDDEN_MISSING_COL_NAMES = {
    "prev_address_months_count": "前一個住址未填寫（原始紀錄為 -1）",
    "current_address_months_count": "現居地址月數未填寫（原始紀錄為 -1）",
    "bank_months_count": "原銀行往來年資未填寫（原始紀錄為 -1）",
    "session_length_in_minutes": "線上停留時間未記錄（原始紀錄為 -1）",
    "device_distinct_emails_8w": "8 週裝置信箱數未記錄（原始紀錄為 -1）",
    "intended_balcon_amount": "預計首次存入金額未填寫（原始紀錄為負值）",
    "customer_age": "申請人年齡異常（原始紀錄為負值）",
}

FEATURE_ZH_MAP = {
    "date_of_birth_distinct_emails_4w": "同生日近4週關聯信箱數",
    "employment_status_CC": "就業狀態為類別 CC（如退休／特定族群）",
    "employment_status_CA": "就業狀態為類別 CA（一般受僱）",
    "housing_status_BA": "居住分類為類別 BA",
    "housing_status_BE": "居住分類為類別 BE",
    "current_address_months_count": "現居地址居住月數",
    "prev_address_months_count": "前一個住址居住月數",
    "bank_months_count": "原銀行往來月數",
    "intended_balcon_amount": "預計首次存入金額",
    "session_length_in_minutes": "線上申請停留時間（分鐘）",
    "device_distinct_emails_8w": "8 週同裝置關聯信箱數",
    "customer_age": "申請人年齡",
    "phone_home_valid": "室內電話是否有效",
    "phone_mobile_valid": "行動電話是否有效",
    "device_os_windows": "使用 Windows 電腦申請",
    "name_email_similarity": "姓名與電子信箱相符度",
    "has_other_cards": "是否持有他行信用卡",
    "income": "年收入水準",
    "keep_alive_session": "申請期間保持登入狀態",
    "address_stability_ratio": "住址穩定度比率",
    "email_is_free": "使用免費電子信箱",
    "bank_branch_count_8w": "8 週往來分行次數",
}

PROXY_SHORT_ZH = {
    "date_of_birth_distinct_emails_4w": "同生日近4週信箱數",
    "employment_status_CC": "就業類別 CC (退休等)",
    "employment_status_CA": "就業類別 CA (一般受僱)",
    "housing_status_BA": "居住分類 BA",
    "housing_status_BE": "居住分類 BE",
    "current_address_months_count": "現居地址月數",
    "prev_address_months_count": "前居地址月數",
    "bank_months_count": "銀行往來月數",
    "phone_home_valid": "室內電話有效",
    "has_other_cards": "持有他行信用卡",
    "income": "年收入水準",
}

CASE_SHORT_TITLES = {
    "CASE_01_SENIOR_RESCUED": "高齡正常戶 F1 誤殺 → F3 平反",
    "CASE_02_FRAUD_RED_ALERT": "高風險詐騙 → 紅燈即時攔截",
    "CASE_03_GRAY_ZONE_OTP": "灰區疑似案 → 黃燈簡訊覆核",
    "CASE_04_YOUNG_LEGIT_PASS": "低風險正常戶 → 綠燈秒速通過",
    "CASE_05_SENIOR_TRUE_FRAUD": "高齡真實詐騙 → F3 精準攔獲",
    "CASE_06_YOUNG_FRAUD_F3_GAIN": "中青年偽裝詐 → F3 校準補捉",
}


def _short_case_id(case_id: object) -> str:
    """Shorten long CSV IDs (e.g. CASE_02_FRAUD_RED_ALERT -> CASE_02) for clean display."""
    s = str(case_id)
    parts = s.split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else s


def get_theme_tokens(is_dark: bool) -> dict:
    """Return Apple iOS Frosted Glass (Glassmorphism) palette for Light or Dark mode."""
    if is_dark:
        return {
            "is_dark": True,
            "app_bg": (
                "radial-gradient(at 12% 10%, rgba(10, 132, 255, 0.24) 0px, transparent 48%), "
                "radial-gradient(at 88% 12%, rgba(94, 92, 230, 0.22) 0px, transparent 46%), "
                "radial-gradient(at 52% 88%, rgba(48, 209, 88, 0.14) 0px, transparent 52%), "
                "linear-gradient(180deg, #090D16 0%, #0D1321 100%)"
            ),
            "app_bg_solid": "#090D16",
            "hero_bg": "linear-gradient(135deg, rgba(28, 36, 54, 0.72) 0%, rgba(19, 30, 52, 0.66) 100%)",
            "hero_border": "rgba(255, 255, 255, 0.14)",
            "hero_title": "#F5F5F7",
            "hero_sub": "#A1A1AA",
            "hero_badge_bg": "rgba(10, 132, 255, 0.22)",
            "hero_badge_text": "#70B5FF",
            "hero_badge_border": "rgba(10, 132, 255, 0.42)",
            "glass_bg": "rgba(28, 36, 54, 0.64)",
            "glass_solid": "rgba(28, 36, 54, 0.94)",
            "glass_track": "rgba(255, 255, 255, 0.06)",
            "glass_border": "rgba(255, 255, 255, 0.12)",
            "input_border": "rgba(255, 255, 255, 0.18)",
            "surface_alt": "rgba(255, 255, 255, 0.07)",
            "text": "#F5F5F7",
            "text_muted": "#A1A1AA",
            "primary": "#0A84FF",
            "primary_hover": "#409CFF",
            "primary_text": "#FFFFFF",
            "primary_soft": "rgba(10, 132, 255, 0.20)",
            "primary_soft_text": "#70B5FF",
            "indigo": "#5E5CE6",
            "green": "#30D158",
            "amber": "#FF9F0A",
            "red": "#FF453A",
            "code_bg": "rgba(10, 132, 255, 0.18)",
            "code_text": "#93C5FD",
            "tab_active_bg": "rgba(255, 255, 255, 0.14)",
            "tab_active_text": "#FFFFFF",
            "rescue_bg": "linear-gradient(135deg, rgba(48, 209, 88, 0.16) 0%, rgba(10, 132, 255, 0.12) 100%)",
            "rescue_border": "rgba(48, 209, 88, 0.45)",
            "rescue_title": "#4ADE80",
            "rescue_text": "#E2E8F0",
            "gain_bg": "linear-gradient(135deg, rgba(10, 132, 255, 0.18) 0%, rgba(94, 92, 230, 0.16) 100%)",
            "gain_border": "rgba(10, 132, 255, 0.45)",
            "gain_title": "#70B5FF",
            "gain_text": "#E2E8F0",
            "chip_teal_bg": "rgba(48, 209, 88, 0.18)",
            "chip_teal_text": "#6EE7B7",
            "chip_teal_border": "rgba(48, 209, 88, 0.36)",
            "chip_amber_bg": "rgba(255, 159, 10, 0.20)",
            "chip_amber_text": "#FDE68A",
            "chip_amber_border": "rgba(255, 159, 10, 0.40)",
            "chip_red_bg": "rgba(255, 69, 58, 0.20)",
            "chip_red_text": "#FCA5A5",
            "chip_red_border": "rgba(255, 69, 58, 0.40)",
            "pill_green_bg": "rgba(48, 209, 88, 0.20)",
            "pill_green_text": "#86EFAC",
            "pill_green_border": "rgba(48, 209, 88, 0.45)",
            "pill_yellow_bg": "rgba(255, 159, 10, 0.22)",
            "pill_yellow_text": "#FDE68A",
            "pill_yellow_border": "rgba(255, 159, 10, 0.48)",
            "pill_red_bg": "rgba(255, 69, 58, 0.22)",
            "pill_red_text": "#FECACA",
            "pill_red_border": "rgba(255, 69, 58, 0.48)",
            "plotly_template": "plotly_dark",
            "plotly_grid": "rgba(255, 255, 255, 0.12)",
            "plotly_bg": "rgba(28, 36, 54, 0.84)",
            "plotly_plot": "rgba(15, 23, 42, 0.58)",
            "plotly_pill_bg": "rgba(22, 30, 46, 0.92)",
            "marker_color": "#F5F5F7",
            "marker_ring": "#090D16",
            "vrect_opacity": 0.22,
            "card_shadow": "0 8px 32px rgba(0, 0, 0, 0.34)",
            "table_head_bg": "rgba(30, 41, 59, 0.95)",
            "table_row_alt": "rgba(30, 41, 59, 0.52)",
            "table_border": "rgba(255, 255, 255, 0.12)",
            "table_hover": "rgba(10, 132, 255, 0.14)",
            "notice_success_bg": "rgba(20, 83, 45, 0.42)",
            "notice_success_border": "rgba(48, 209, 88, 0.45)",
            "notice_success_title": "#4ADE80",
            "notice_success_text": "#E2E8F0",
            "notice_info_bg": "rgba(30, 58, 138, 0.36)",
            "notice_info_border": "rgba(10, 132, 255, 0.45)",
            "notice_info_title": "#70B5FF",
            "notice_info_text": "#E2E8F0",
            "notice_warn_bg": "rgba(120, 53, 15, 0.42)",
            "notice_warn_border": "rgba(255, 159, 10, 0.45)",
            "notice_warn_title": "#FBBF24",
            "notice_warn_text": "#FEF3C7",
            "code_block_bg": "rgba(15, 23, 42, 0.88)",
            "code_block_border": "rgba(255, 255, 255, 0.16)",
        }
    return {
        "is_dark": False,
        "app_bg": (
            "radial-gradient(at 10% 8%, rgba(191, 219, 254, 0.72) 0px, transparent 48%), "
            "radial-gradient(at 88% 12%, rgba(221, 214, 254, 0.65) 0px, transparent 46%), "
            "radial-gradient(at 52% 92%, rgba(186, 230, 253, 0.62) 0px, transparent 52%), "
            "linear-gradient(180deg, #F2F5FA 0%, #EBF0F7 100%)"
        ),
        "app_bg_solid": "#F2F5FA",
        "hero_bg": "linear-gradient(135deg, rgba(255, 255, 255, 0.84) 0%, rgba(238, 244, 255, 0.74) 100%)",
        "hero_border": "rgba(255, 255, 255, 0.94)",
        "hero_title": "#1D1D1F",
        "hero_sub": "#475569",
        "hero_badge_bg": "rgba(0, 122, 255, 0.12)",
        "hero_badge_text": "#0062CC",
        "hero_badge_border": "rgba(0, 122, 255, 0.28)",
        "glass_bg": "rgba(255, 255, 255, 0.70)",
        "glass_solid": "rgba(255, 255, 255, 0.94)",
        "glass_track": "rgba(255, 255, 255, 0.52)",
        "glass_border": "rgba(255, 255, 255, 0.88)",
        "input_border": "rgba(148, 163, 184, 0.40)",
        "surface_alt": "rgba(241, 245, 249, 0.85)",
        "text": "#1D1D1F",
        "text_muted": "#475569",
        "primary": "#007AFF",
        "primary_hover": "#0062CC",
        "primary_text": "#FFFFFF",
        "primary_soft": "rgba(0, 122, 255, 0.12)",
        "primary_soft_text": "#0062CC",
        "indigo": "#5856D6",
        "green": "#16A34A",
        "amber": "#D97706",
        "red": "#DC2626",
        "code_bg": "rgba(0, 122, 255, 0.10)",
        "code_text": "#0051A8",
        "tab_active_bg": "rgba(255, 255, 255, 0.96)",
        "tab_active_text": "#007AFF",
        "rescue_bg": "linear-gradient(135deg, rgba(220, 252, 231, 0.78) 0%, rgba(239, 246, 255, 0.72) 100%)",
        "rescue_border": "rgba(52, 199, 89, 0.45)",
        "rescue_title": "#15803D",
        "rescue_text": "#14532D",
        "gain_bg": "linear-gradient(135deg, rgba(219, 234, 254, 0.78) 0%, rgba(237, 233, 254, 0.72) 100%)",
        "gain_border": "rgba(0, 122, 255, 0.35)",
        "gain_title": "#0062CC",
        "gain_text": "#1E3A8A",
        "chip_teal_bg": "rgba(52, 199, 89, 0.15)",
        "chip_teal_text": "#15803D",
        "chip_teal_border": "rgba(52, 199, 89, 0.35)",
        "chip_amber_bg": "rgba(255, 149, 0, 0.16)",
        "chip_amber_text": "#B45309",
        "chip_amber_border": "rgba(255, 149, 0, 0.36)",
        "chip_red_bg": "rgba(255, 59, 48, 0.14)",
        "chip_red_text": "#B91C1C",
        "chip_red_border": "rgba(255, 59, 48, 0.34)",
        "pill_green_bg": "rgba(52, 199, 89, 0.16)",
        "pill_green_text": "#15803D",
        "pill_green_border": "rgba(52, 199, 89, 0.40)",
        "pill_yellow_bg": "rgba(255, 149, 0, 0.18)",
        "pill_yellow_text": "#B45309",
        "pill_yellow_border": "rgba(255, 149, 0, 0.42)",
        "pill_red_bg": "rgba(255, 59, 48, 0.16)",
        "pill_red_text": "#B91C1C",
        "pill_red_border": "rgba(255, 59, 48, 0.40)",
        "plotly_template": "plotly_white",
        "plotly_grid": "rgba(148, 163, 184, 0.30)",
        "plotly_bg": "rgba(255, 255, 255, 0.88)",
        "plotly_plot": "rgba(248, 250, 252, 0.70)",
        "plotly_pill_bg": "rgba(255, 255, 255, 0.92)",
        "marker_color": "#1D1D1F",
        "marker_ring": "#FFFFFF",
        "vrect_opacity": 0.42,
        "card_shadow": "0 8px 28px rgba(15, 23, 42, 0.06)",
        "table_head_bg": "rgba(241, 245, 249, 0.95)",
        "table_row_alt": "rgba(248, 250, 252, 0.72)",
        "table_border": "rgba(148, 163, 184, 0.28)",
        "table_hover": "rgba(0, 122, 255, 0.06)",
        "notice_success_bg": "rgba(220, 252, 231, 0.82)",
        "notice_success_border": "rgba(34, 197, 94, 0.45)",
        "notice_success_title": "#15803D",
        "notice_success_text": "#14532D",
        "notice_info_bg": "rgba(239, 246, 255, 0.86)",
        "notice_info_border": "rgba(0, 122, 255, 0.32)",
        "notice_info_title": "#0062CC",
        "notice_info_text": "#1E3A8A",
        "notice_warn_bg": "rgba(254, 243, 199, 0.86)",
        "notice_warn_border": "rgba(245, 158, 11, 0.45)",
        "notice_warn_title": "#B45309",
        "notice_warn_text": "#78350F",
        "code_block_bg": "rgba(255, 255, 255, 0.88)",
        "code_block_border": "rgba(148, 163, 184, 0.35)",
    }


def _plotly_font(tokens: dict) -> dict:
    return dict(
        family="-apple-system, BlinkMacSystemFont, Noto Sans TC, Microsoft JhengHei, Inter, sans-serif",
        size=13,
        color=tokens["text"],
    )


PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


def render_plotly(fig: go.Figure) -> None:
    """Render Plotly chart cleanly across Desktop & Mobile without floating toolbar collision."""
    st.plotly_chart(fig, width="stretch", theme=None, config=PLOTLY_CONFIG)


def apply_plotly_glass_layout(
    fig: go.Figure,
    tokens: dict,
    *,
    height: int | None = None,
    margin: dict | None = None,
    showlegend: bool | None = None,
    horizontal_legend: bool = False,
    legend_y: float = 1.04,
    x_grid: bool = True,
    y_grid: bool = True,
    keep_annotation_colors: bool = False,
) -> go.Figure:
    """Force explicit Plotly styling so dark-host Streamlit Cloud never renders white-on-white text."""
    layout_kwargs: dict = dict(
        template=tokens["plotly_template"],
        font=_plotly_font(tokens),
        paper_bgcolor=tokens["plotly_bg"],
        plot_bgcolor=tokens["plotly_plot"],
        title_font=dict(size=15, color=tokens["text"]),
    )
    if height is not None:
        layout_kwargs["height"] = height
    if margin is not None:
        layout_kwargs["margin"] = margin
    if showlegend is not None:
        layout_kwargs["showlegend"] = showlegend
    if horizontal_legend:
        layout_kwargs["legend"] = dict(
            orientation="h",
            yanchor="bottom",
            y=legend_y,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=12, color=tokens["text"]),
            title=dict(font=dict(size=12, color=tokens["text"])),
        )
    else:
        layout_kwargs["legend"] = dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=12, color=tokens["text"]),
            title=dict(font=dict(size=12, color=tokens["text"])),
        )
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        tickfont=dict(color=tokens["text_muted"], size=12),
        title_font=dict(color=tokens["text"], size=13),
        showgrid=x_grid,
        gridcolor=tokens["plotly_grid"],
        linecolor=tokens["plotly_grid"],
        zerolinecolor=tokens["plotly_grid"],
    )
    fig.update_yaxes(
        tickfont=dict(color=tokens["text_muted"], size=12),
        title_font=dict(color=tokens["text"], size=13),
        showgrid=y_grid,
        gridcolor=tokens["plotly_grid"],
        linecolor=tokens["plotly_grid"],
        zerolinecolor=tokens["plotly_grid"],
    )
    fig.update_coloraxes(
        colorbar=dict(
            tickfont=dict(color=tokens["text_muted"], size=11),
            title=dict(font=dict(color=tokens["text"], size=12)),
        )
    )
    if not keep_annotation_colors and fig.layout.annotations:
        for ann in fig.layout.annotations:
            ann.font.color = tokens["text"]
    return fig


def render_glass_notice(title: str, body_html: str, tone: str, tokens: dict) -> None:
    """Render a frosted-glass alert box whose colors are 100% immune to Streamlit Cloud dark host."""
    tone_key = tone if tone in ("success", "info", "warn") else "info"
    bg = tokens[f"notice_{tone_key}_bg"]
    border = tokens[f"notice_{tone_key}_border"]
    title_c = tokens[f"notice_{tone_key}_title"]
    text_c = tokens[f"notice_{tone_key}_text"]
    title_block = f'<div class="glass-notice-title" style="color:{title_c};">{html.escape(title)}</div>' if title else ""
    st.markdown(
        f"""
        <div class="glass-notice" style="background:{bg}; border:1px solid {border}; border-left:5px solid {title_c}; color:{text_c};">
            {title_block}
            <div class="glass-notice-body" style="color:{text_c};">{body_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _format_table_cell(val: object) -> str:
    if pd.isna(val):
        return "—"
    if isinstance(val, bool):
        return "是" if val else "否"
    if isinstance(val, int):
        return f"{val}"
    if isinstance(val, float):
        if val.is_integer() and abs(val) < 1e9:
            return f"{int(val)}"
        return f"{val:.4f}".rstrip("0").rstrip(".") if abs(val) >= 0.01 else f"{val:.5f}".rstrip("0").rstrip(".")
    s = str(val)
    esc = html.escape(s)
    if s == "✅ PASS":
        return f'<span class="tbl-pill tbl-pill-green">{esc}</span>'
    if s == "❌ FAIL":
        return f'<span class="tbl-pill tbl-pill-red">{esc}</span>'
    if s == "🛡️ 是":
        return f'<span class="tbl-pill tbl-pill-green">{esc}</span>'
    if s.startswith("綠燈-") or "綠燈-" in s:
        return f'<span class="tbl-pill tbl-pill-green">{esc}</span>'
    if s.startswith("黃燈-") or "黃燈-" in s:
        return f'<span class="tbl-pill tbl-pill-amber">{esc}</span>'
    if s.startswith("紅燈-") or "紅燈-" in s:
        return f'<span class="tbl-pill tbl-pill-red">{esc}</span>'
    return esc


def render_glass_table(df: pd.DataFrame, tokens: dict, col_widths: dict[str, str] | None = None) -> None:
    """Render compact DataFrames as themed frosted-glass HTML tables (zero dark Glide canvas on Light Mode)."""
    if df.empty:
        return
    col_widths = col_widths or {}
    ths = []
    for col in df.columns:
        w_style = f"width:{col_widths[col]}; min-width:{col_widths[col]};" if col in col_widths else ""
        align = "text-align:right;" if pd.api.types.is_numeric_dtype(df[col]) else "text-align:left;"
        ths.append(f'<th style="{w_style}{align}">{html.escape(str(col))}</th>')
    rows_html = []
    for _, row in df.iterrows():
        tds = []
        for col in df.columns:
            align = "text-align:right;" if pd.api.types.is_numeric_dtype(df[col]) else "text-align:left;"
            tds.append(f'<td style="{align}">{_format_table_cell(row[col])}</td>')
        rows_html.append("<tr>" + "".join(tds) + "</tr>")
    table_html = (
        '<div class="glass-table-wrap">'
        '<table class="glass-table">'
        f"<thead><tr>{''.join(ths)}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>"
        "</div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def inject_custom_css(t: dict) -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono:wght@500&family=Noto+Sans+TC:wght@400;500;700&display=swap');

        /* Ambient iOS Mesh Background */
        .stApp, [data-testid="stAppViewContainer"] {{
            background-color: {t['app_bg_solid']} !important;
            background-image: {t['app_bg']} !important;
            background-attachment: fixed !important;
            color: {t['text']} !important;
        }}
        section.main {{
            background: transparent !important;
            color: {t['text']} !important;
        }}
        html, body, [class*="css"] {{
            font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Noto Sans TC", "Microsoft JhengHei", "Inter", sans-serif;
            color: {t['text']};
        }}
        h1, h2, h3, h4, h5, h6, p, label, span, [data-testid="stMarkdownContainer"] {{
            color: {t['text']};
        }}
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{
            color: {t['text_muted']} !important;
        }}
        code, pre, .mono, code.mono {{
            font-family: "JetBrains Mono", Consolas, monospace;
            background-color: {t['code_bg']} !important;
            color: {t['code_text']} !important;
            padding: 2px 7px;
            border-radius: 6px;
        }}

        /* Hide default Streamlit header bar & dev chrome */
        header[data-testid="stHeader"], [data-testid="stAppDeployButton"], #MainMenu, footer {{
            display: none !important;
        }}
        .block-container {{
            max-width: 1280px;
            padding-top: 0.9rem !important;
            padding-bottom: 2.5rem;
        }}

        /* iOS Pill Buttons (Primary = Apple System Blue) */
        button[kind="primary"], [data-testid="stBaseButton-primary"] {{
            background-color: {t['primary']} !important;
            border: 1px solid {t['primary']} !important;
            color: {t['primary_text']} !important;
            font-weight: 600 !important;
            border-radius: 12px !important;
            box-shadow: 0 4px 14px rgba(0, 122, 255, 0.25) !important;
        }}
        button[kind="primary"] *, [data-testid="stBaseButton-primary"] * {{
            color: {t['primary_text']} !important;
        }}
        button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {{
            background-color: {t['primary_hover']} !important;
            border-color: {t['primary_hover']} !important;
        }}
        button[kind="secondary"], [data-testid="stBaseButton-secondary"], [data-testid="stDownloadButton"] button {{
            background-color: {t['glass_bg']} !important;
            backdrop-filter: blur(16px) saturate(180%) !important;
            -webkit-backdrop-filter: blur(16px) saturate(180%) !important;
            border: 1px solid {t['glass_border']} !important;
            color: {t['text']} !important;
            font-weight: 600 !important;
            border-radius: 12px !important;
            box-shadow: {t['card_shadow']} !important;
        }}
        button[kind="secondary"] *, [data-testid="stBaseButton-secondary"] *, [data-testid="stDownloadButton"] button * {{
            color: {t['text']} !important;
        }}
        button[kind="secondary"]:hover, [data-testid="stBaseButton-secondary"]:hover {{
            border-color: {t['primary']} !important;
            color: {t['primary']} !important;
        }}

        /* Force Selectbox, Popover, Input, Expander across BOTH BaseWeb and React Aria */
        [data-baseweb="select"],
        [data-baseweb="select"] > div,
        [data-baseweb="select"] > div > div,
        [data-baseweb="input"],
        [data-baseweb="input"] > div,
        [data-baseweb="base-input"],
        [data-testid="stSelectbox"] .react-aria-ComboBox > div,
        [data-testid="stSelectbox"] div[role="group"],
        .react-aria-ComboBox div[role="group"] {{
            background-color: {t['glass_solid']} !important;
            border-color: {t['input_border']} !important;
            color: {t['text']} !important;
            border-radius: 12px !important;
        }}
        [data-baseweb="select"] span,
        [data-baseweb="select"] div,
        [data-baseweb="select"] input,
        [data-baseweb="input"] input,
        [data-baseweb="select"] svg,
        [data-testid="stSelectbox"] input[role="combobox"],
        .react-aria-ComboBox input[role="combobox"],
        [data-testid="stSelectbox"] button,
        [data-testid="stSelectbox"] svg {{
            background-color: transparent !important;
            color: {t['text']} !important;
            fill: {t['text']} !important;
            -webkit-text-fill-color: {t['text']} !important;
        }}
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] > div,
        div[data-baseweb="popover"] ul,
        .react-aria-Popover,
        .react-aria-Popover > div,
        [data-rac][role="listbox"],
        ul[role="listbox"],
        div[role="listbox"] {{
            background-color: {t['glass_solid']} !important;
            backdrop-filter: blur(20px) saturate(180%) !important;
            -webkit-backdrop-filter: blur(20px) saturate(180%) !important;
            color: {t['text']} !important;
            border: 1px solid {t['glass_border']} !important;
            border-radius: 14px !important;
        }}
        li[role="option"], li[role="option"] *,
        div[role="option"], div[role="option"] *,
        [data-rac][role="option"], [data-rac][role="option"] * {{
            background-color: transparent !important;
            color: {t['text']} !important;
        }}
        li[role="option"]:hover, li[aria-selected="true"],
        div[role="option"]:hover, div[aria-selected="true"],
        [data-rac][role="option"]:hover, [data-rac][role="option"][data-focused="true"],
        [data-rac][role="option"][aria-selected="true"] {{
            background-color: {t['primary_soft']} !important;
            color: {t['primary_soft_text']} !important;
        }}
        [data-testid="stExpander"] {{
            background-color: {t['glass_bg']} !important;
            backdrop-filter: blur(18px) saturate(180%) !important;
            -webkit-backdrop-filter: blur(18px) saturate(180%) !important;
            border: 1px solid {t['glass_border']} !important;
            border-radius: 16px !important;
            box-shadow: {t['card_shadow']} !important;
        }}
        [data-testid="stExpander"] summary, [data-testid="stExpander"] summary p {{
            color: {t['text']} !important;
        }}
        [data-testid="stTooltipIcon"] svg {{
            color: {t['text_muted']} !important;
            stroke: {t['text_muted']} !important;
            fill: transparent !important;
        }}
        [data-testid="stFileUploaderDropzone"] {{
            background-color: {t['glass_bg']} !important;
            border: 1.5px dashed {t['input_border']} !important;
            color: {t['text']} !important;
            border-radius: 16px !important;
        }}
        [data-testid="stFileUploaderDropzone"] *,
        [data-testid="stFileUploaderDropzoneInstructions"] * {{
            color: {t['text_muted']} !important;
            fill: {t['text_muted']} !important;
        }}
        [data-testid="stFileUploaderDropzone"] button {{
            background-color: {t['glass_solid']} !important;
            color: {t['text']} !important;
            border: 1px solid {t['input_border']} !important;
            border-radius: 10px !important;
        }}

        /* Override Streamlit default red (#FF4B4B) on Radio / Checkbox / Slider / Code / Alert */
        .stApp [data-testid="stRadio"] *,
        .stApp [data-testid="stCheckbox"] *,
        .stApp [data-testid="stSlider"] * {{
            accent-color: {t['primary']} !important;
        }}
        .stApp [data-testid="stRadio"] [role="radiogroup"] label,
        .stApp [data-testid="stRadio"] [role="radiogroup"] label p {{
            color: {t['text']} !important;
        }}
        .stApp [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) > div:first-child,
        .stApp [data-testid="stRadio"] [data-baseweb="radio"]:has(input:checked) > div:first-child {{
            border-color: {t['primary']} !important;
            background-color: {t['primary']} !important;
            box-shadow: inset 0 0 0 3px {t['primary']}, inset 0 0 0 10px {t['primary']} !important;
        }}
        .stApp [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) > div:first-child > div,
        .stApp [data-testid="stRadio"] [data-baseweb="radio"]:has(input:checked) > div:first-child > div {{
            background-color: #FFFFFF !important;
        }}
        .stApp [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:not(:checked)) > div:first-child,
        .stApp [data-testid="stRadio"] [data-baseweb="radio"]:has(input:not(:checked)) > div:first-child,
        .stApp [data-testid="stRadio"] label[data-testid="stRadioOption"]:not([data-selected="true"]) > div > div:first-child {{
            border-color: {t['input_border']} !important;
            background-color: {t['glass_solid']} !important;
        }}
        .stApp [data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child {{
            border-color: {t['primary']} !important;
            background-color: {t['primary']} !important;
        }}
        .stApp [data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child > div {{
            background-color: #FFFFFF !important;
        }}
        .stApp [data-testid="stCheckbox"] label[data-baseweb="checkbox"]:has(input:checked) > span:first-of-type,
        .stApp [data-baseweb="checkbox"]:has(input:checked) > span:first-of-type {{
            border-color: {t['primary']} !important;
            background-color: {t['primary']} !important;
        }}
        .stApp [data-testid="stCheckbox"] label[data-baseweb="checkbox"]:has(input:not(:checked)) > span:first-of-type,
        .stApp [data-baseweb="checkbox"]:has(input:not(:checked)) > span:first-of-type {{
            border-color: {t['input_border']} !important;
            background-color: {t['glass_solid']} !important;
        }}
        [data-testid="stSlider"] [role="slider"] {{
            background-color: {t['primary']} !important;
            border-color: {t['primary']} !important;
        }}
        [data-testid="stSlider"] [data-baseweb="slider"] > div > div > div:nth-child(2) {{
            background-color: {t['primary']} !important;
        }}
        [data-testid="stSlider"] [data-testid="stTickBarMin"],
        [data-testid="stSlider"] [data-testid="stTickBarMax"],
        [data-testid="stSlider"] p {{
            color: {t['text_muted']} !important;
        }}
        [data-testid="stNumberInput"] > div > div {{
            background-color: {t['glass_solid']} !important;
            border-color: {t['input_border']} !important;
            border-radius: 12px !important;
        }}
        [data-testid="stNumberInput"] input {{
            color: {t['text']} !important;
            -webkit-text-fill-color: {t['text']} !important;
        }}
        [data-testid="stNumberInput"] button {{
            background-color: {t['glass_solid']} !important;
            color: {t['text']} !important;
            border-color: {t['input_border']} !important;
        }}
        [data-testid="stNumberInput"] button svg {{
            fill: {t['text']} !important;
        }}
        [data-testid="stCode"], [data-testid="stCodeBlock"] {{
            background-color: {t['code_block_bg']} !important;
            border: 1px solid {t['code_block_border']} !important;
            border-radius: 14px !important;
        }}
        [data-testid="stCode"] pre, [data-testid="stCodeBlock"] pre {{
            background-color: transparent !important;
            color: {t['text']} !important;
        }}
        [data-testid="stCode"] code, [data-testid="stCodeBlock"] code {{
            background-color: transparent !important;
            color: {t['code_text']} !important;
        }}
        [data-testid="stAlert"] {{
            background-color: {t['glass_bg']} !important;
            border: 1px solid {t['glass_border']} !important;
            color: {t['text']} !important;
            border-radius: 16px !important;
        }}
        [data-testid="stAlert"] * {{
            color: {t['text']} !important;
        }}

        /* iOS Frosted Glass Hero Header */
        .hero-banner, [data-testid="stMarkdownContainer"] .hero-banner {{
            background: {t['hero_bg']};
            backdrop-filter: blur(24px) saturate(180%);
            -webkit-backdrop-filter: blur(24px) saturate(180%);
            color: {t['hero_title']} !important;
            padding: 16px 24px;
            border-radius: 20px;
            margin-bottom: 10px;
            border: 1px solid {t['hero_border']};
            box-shadow: {t['card_shadow']};
        }}
        .hero-banner .hero-badge, [data-testid="stMarkdownContainer"] .hero-banner .hero-badge {{
            display: inline-block;
            background: {t['hero_badge_bg']};
            color: {t['hero_badge_text']} !important;
            border: 1px solid {t['hero_badge_border']};
            padding: 3px 11px;
            border-radius: 999px;
            font-size: 0.77rem;
            font-weight: 600;
            margin-bottom: 6px;
        }}
        .hero-banner .hero-title, [data-testid="stMarkdownContainer"] .hero-banner .hero-title {{
            font-size: 1.54rem;
            font-weight: 700;
            letter-spacing: -0.015em;
            line-height: 1.25;
            margin: 0 0 6px 0;
            color: {t['hero_title']} !important;
        }}
        .hero-banner .hero-sub, [data-testid="stMarkdownContainer"] .hero-banner .hero-sub {{
            font-size: 0.90rem;
            color: {t['hero_sub']} !important;
            margin: 0;
            line-height: 1.50;
        }}

        /* iOS Segmented Glass Tab Bar */
        div[data-testid="stTabs"] [role="tablist"],
        .stTabs [data-baseweb="tab-list"] {{
            display: flex !important;
            width: 100% !important;
            justify-content: space-between !important;
            gap: 6px !important;
            background: {t['glass_track']} !important;
            backdrop-filter: blur(18px) saturate(180%) !important;
            -webkit-backdrop-filter: blur(18px) saturate(180%) !important;
            border: 1px solid {t['glass_border']} !important;
            border-radius: 14px !important;
            padding: 5px !important;
            margin-bottom: 10px !important;
        }}
        div[data-testid="stTabs"] [role="tab"],
        .stTabs button[data-baseweb="tab"],
        .stTabs [data-baseweb="tab"] {{
            flex: 1 1 0% !important;
            max-width: none !important;
            justify-content: center !important;
            text-align: center !important;
            height: 40px !important;
            padding: 0 12px !important;
            border-radius: 10px !important;
            font-size: 0.94rem !important;
            font-weight: 600 !important;
            color: {t['text_muted']} !important;
            background-color: transparent !important;
            border: 1px solid transparent !important;
            white-space: nowrap !important;
        }}
        div[data-testid="stTabs"] [role="tab"] p {{
            color: inherit !important;
        }}
        .stApp div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
        .stApp div[data-testid="stTabs"] [data-baseweb="tab-border"],
        .stApp .stTabs [data-baseweb="tab-highlight"],
        .stApp .stTabs [data-baseweb="tab-border"],
        .stApp div[data-testid="stTabs"] .react-aria-SelectionIndicator,
        .stApp [role="tablist"] .react-aria-SelectionIndicator {{
            display: none !important;
            height: 0px !important;
            opacity: 0 !important;
            visibility: hidden !important;
            background: transparent !important;
            background-color: transparent !important;
        }}
        .stApp div[data-testid="stTabs"] [role="tab"],
        .stApp .stTabs button[data-baseweb="tab"] {{
            border-bottom: 1px solid transparent !important;
            box-shadow: none !important;
        }}
        .stApp div[data-testid="stTabs"] [role="tab"][aria-selected="true"],
        .stApp .stTabs [aria-selected="true"] {{
            background-color: {t['tab_active_bg']} !important;
            color: {t['tab_active_text']} !important;
            border: 1px solid {t['glass_border']} !important;
            border-bottom: 1px solid {t['glass_border']} !important;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08) !important;
        }}

        /* Equal-height Frosted Glass KPI cards */
        .kpi-card {{
            background: {t['glass_bg']};
            backdrop-filter: blur(18px) saturate(180%);
            -webkit-backdrop-filter: blur(18px) saturate(180%);
            border: 1px solid {t['glass_border']};
            border-radius: 18px;
            padding: 16px 18px;
            min-height: 126px;
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-shadow: {t['card_shadow']};
        }}
        .kpi-label {{
            font-size: 0.84rem;
            font-weight: 600;
            color: {t['text_muted']};
            margin-bottom: 4px;
            white-space: nowrap;
        }}
        .kpi-value {{
            font-size: 1.52rem;
            font-weight: 700;
            color: {t['text']};
            line-height: 1.25;
            margin: 2px 0;
        }}
        .kpi-sub {{
            display: inline-block;
            font-size: 0.77rem;
            font-weight: 600;
            padding: 3px 9px;
            border-radius: 999px;
            width: fit-content;
            max-width: 100%;
            margin-top: 4px;
            line-height: 1.3;
            white-space: normal;
            word-break: keep-all;
        }}
        .kpi-sub-neutral {{ background: {t['surface_alt']}; color: {t['text_muted']}; }}
        .kpi-sub-teal {{ background: {t['chip_teal_bg']}; color: {t['chip_teal_text']}; }}
        .kpi-sub-amber {{ background: {t['chip_amber_bg']}; color: {t['chip_amber_text']}; }}
        .kpi-sub-red {{ background: {t['chip_red_bg']}; color: {t['chip_red_text']}; }}

        /* Profile Strip */
        .profile-strip {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            background: {t['glass_bg']};
            backdrop-filter: blur(18px) saturate(180%);
            -webkit-backdrop-filter: blur(18px) saturate(180%);
            border: 1px solid {t['glass_border']};
            border-radius: 16px;
            padding: 12px 16px;
            margin: 10px 0 12px 0;
            align-items: center;
            box-shadow: {t['card_shadow']};
        }}
        .chip {{
            display: inline-flex;
            align-items: center;
            gap: 5px;
            background: {t['surface_alt']};
            color: {t['text']};
            border: 1px solid {t['glass_border']};
            border-radius: 999px;
            padding: 4px 11px;
            font-size: 0.83rem;
            font-weight: 500;
        }}
        .chip-teal {{
            background: {t['chip_teal_bg']};
            color: {t['chip_teal_text']};
            border-color: {t['chip_teal_border']};
        }}
        .chip-amber {{
            background: {t['chip_amber_bg']};
            color: {t['chip_amber_text']};
            border-color: {t['chip_amber_border']};
        }}
        .callout-rescue {{
            background: {t['rescue_bg']};
            backdrop-filter: blur(18px) saturate(180%);
            -webkit-backdrop-filter: blur(18px) saturate(180%);
            border: 1px solid {t['rescue_border']};
            border-left: 5px solid {t['green']};
            border-radius: 18px;
            padding: 15px 18px;
            margin: 10px 0 14px 0;
            box-shadow: {t['card_shadow']};
        }}
        .callout-gain {{
            background: {t['gain_bg']};
            backdrop-filter: blur(18px) saturate(180%);
            -webkit-backdrop-filter: blur(18px) saturate(180%);
            border: 1px solid {t['gain_border']};
            border-left: 5px solid {t['primary']};
            border-radius: 18px;
            padding: 15px 18px;
            margin: 10px 0 14px 0;
            box-shadow: {t['card_shadow']};
        }}
        .decision-card {{
            background: {t['glass_bg']};
            backdrop-filter: blur(18px) saturate(180%);
            -webkit-backdrop-filter: blur(18px) saturate(180%);
            border: 1px solid {t['glass_border']};
            border-radius: 18px;
            padding: 18px 20px;
            box-shadow: {t['card_shadow']};
            height: 100%;
        }}
        .decision-card-f1 {{
            border-top: 4px solid #64748B;
        }}
        .decision-card-f3 {{
            border-top: 4px solid {t['primary']};
        }}
        .card-header-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 10px;
            gap: 8px;
        }}
        .card-title {{
            font-size: 1.02rem;
            font-weight: 700;
            color: {t['text']};
            white-space: nowrap;
        }}
        .pill {{
            display: inline-block;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
            white-space: nowrap;
        }}
        .pill-green {{ background: {t['pill_green_bg']}; color: {t['pill_green_text']}; border: 1px solid {t['pill_green_border']}; }}
        .pill-yellow {{ background: {t['pill_yellow_bg']}; color: {t['pill_yellow_text']}; border: 1px solid {t['pill_yellow_border']}; }}
        .pill-red {{ background: {t['pill_red_bg']}; color: {t['pill_red_text']}; border: 1px solid {t['pill_red_border']}; }}
        .card-meta {{
            font-size: 0.9rem;
            color: {t['text']};
            line-height: 1.65;
        }}
        .info-panel {{
            background: {t['glass_bg']};
            backdrop-filter: blur(18px) saturate(180%);
            -webkit-backdrop-filter: blur(18px) saturate(180%);
            border: 1px solid {t['glass_border']};
            border-radius: 16px;
            padding: 12px 16px;
            margin-top: 4px;
            box-shadow: {t['card_shadow']};
        }}
        .form-section-title {{
            font-size: 0.96rem;
            font-weight: 700;
            color: {t['primary_soft_text'] if t['is_dark'] else t['primary']};
            border-bottom: 1px solid {t['glass_border']};
            padding-bottom: 6px;
            margin-bottom: 10px;
        }}

        /* Themed Glass Notices & Tables (immune to dark Streamlit host) */
        .glass-notice {{
            backdrop-filter: blur(18px) saturate(180%);
            -webkit-backdrop-filter: blur(18px) saturate(180%);
            border-radius: 16px;
            padding: 14px 18px;
            margin: 6px 0 12px 0;
            box-shadow: {t['card_shadow']};
        }}
        .glass-notice-title {{
            font-size: 0.98rem;
            font-weight: 700;
            margin-bottom: 6px;
        }}
        .glass-notice-body {{
            font-size: 0.91rem;
            line-height: 1.62;
        }}
        .glass-notice-body ul {{
            margin: 6px 0 0 18px;
            padding: 0;
        }}
        .glass-notice-body li {{
            margin-bottom: 3px;
        }}
        .glass-table-wrap {{
            width: 100%;
            overflow-x: auto;
            background: {t['glass_bg']};
            backdrop-filter: blur(18px) saturate(180%);
            -webkit-backdrop-filter: blur(18px) saturate(180%);
            border: 1px solid {t['table_border']};
            border-radius: 16px;
            box-shadow: {t['card_shadow']};
            margin: 6px 0 14px 0;
        }}
        .glass-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.85rem;
            color: {t['text']};
        }}
        .glass-table thead tr {{
            background: {t['table_head_bg']};
            border-bottom: 1px solid {t['table_border']};
        }}
        .glass-table th {{
            padding: 9px 10px;
            font-weight: 700;
            color: {t['text']};
            white-space: nowrap;
        }}
        .glass-table td {{
            padding: 8px 10px;
            color: {t['text']};
            border-bottom: 1px solid {t['table_border']};
            line-height: 1.45;
            vertical-align: middle;
        }}
        .glass-table tbody tr:nth-child(even) {{
            background: {t['table_row_alt']};
        }}
        .glass-table tbody tr:hover {{
            background: {t['table_hover']};
        }}
        .glass-table tbody tr:last-child td {{
            border-bottom: none;
        }}
        .tbl-pill {{
            display: inline-block;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.80rem;
            font-weight: 700;
            white-space: nowrap;
        }}
        .tbl-pill-green {{ background: {t['pill_green_bg']}; color: {t['pill_green_text']}; border: 1px solid {t['pill_green_border']}; }}
        .tbl-pill-amber {{ background: {t['pill_yellow_bg']}; color: {t['pill_yellow_text']}; border: 1px solid {t['pill_yellow_border']}; }}
        .tbl-pill-red {{ background: {t['pill_red_bg']}; color: {t['pill_red_text']}; border: 1px solid {t['pill_red_border']}; }}

        /* Algorithm Blueprint Flow & Formula Cards + What-If Counterfactual Lab */
        .algo-flow {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 12px;
            margin: 10px 0 16px 0;
        }}
        @media (max-width: 980px) {{
            .algo-flow {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
        .algo-stage {{
            background: {t['glass_bg']};
            backdrop-filter: blur(18px) saturate(180%);
            -webkit-backdrop-filter: blur(18px) saturate(180%);
            border: 1px solid {t['glass_border']};
            border-top: 3px solid {t['primary']};
            border-radius: 16px;
            padding: 14px 16px;
            box-shadow: {t['card_shadow']};
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            gap: 6px;
        }}
        .algo-stage-num {{
            font-size: 0.76rem;
            font-weight: 700;
            color: {t['primary_soft_text'] if t['is_dark'] else t['primary']};
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        .algo-stage-title {{
            font-size: 0.98rem;
            font-weight: 700;
            color: {t['text']};
        }}
        .algo-stage-desc {{
            font-size: 0.83rem;
            color: {t['text_muted']};
            line-height: 1.48;
        }}
        .algo-stage-io {{
            font-family: "JetBrains Mono", Consolas, monospace;
            font-size: 0.77rem;
            background: {t['code_bg']};
            color: {t['code_text']};
            padding: 4px 8px;
            border-radius: 8px;
            width: fit-content;
        }}
        .algo-card {{
            background: {t['glass_bg']};
            backdrop-filter: blur(18px) saturate(180%);
            -webkit-backdrop-filter: blur(18px) saturate(180%);
            border: 1px solid {t['glass_border']};
            border-radius: 18px;
            padding: 16px 18px;
            box-shadow: {t['card_shadow']};
            height: 100%;
            margin-bottom: 10px;
        }}
        .algo-card-title {{
            font-size: 0.98rem;
            font-weight: 700;
            color: {t['text']};
            margin-bottom: 8px;
        }}
        .algo-formula {{
            font-family: "JetBrains Mono", Consolas, monospace;
            font-size: 0.82rem;
            background: {t['code_block_bg']};
            border: 1px solid {t['code_block_border']};
            color: {t['code_text']};
            padding: 8px 12px;
            border-radius: 10px;
            margin: 6px 0 8px 0;
            overflow-x: auto;
            line-height: 1.5;
        }}
        .whatif-box {{
            background: {t['glass_bg']};
            backdrop-filter: blur(18px) saturate(180%);
            -webkit-backdrop-filter: blur(18px) saturate(180%);
            border: 1px solid {t['glass_border']};
            border-radius: 16px;
            padding: 14px 18px;
            box-shadow: {t['card_shadow']};
            height: 100%;
        }}
        .whatif-delta-up {{ background: {t['pill_red_bg']}; color: {t['pill_red_text']}; border: 1px solid {t['pill_red_border']}; padding: 2px 9px; border-radius: 999px; font-size: 0.80rem; font-weight: 700; }}
        .whatif-delta-down {{ background: {t['pill_green_bg']}; color: {t['pill_green_text']}; border: 1px solid {t['pill_green_border']}; padding: 2px 9px; border-radius: 999px; font-size: 0.80rem; font-weight: 700; }}
        .whatif-delta-flat {{ background: {t['surface_alt']}; color: {t['text_muted']}; border: 1px solid {t['glass_border']}; padding: 2px 9px; border-radius: 999px; font-size: 0.80rem; font-weight: 700; }}
        .chart-heading {{
            font-size: 0.96rem;
            font-weight: 700;
            color: {t['text']};
            margin: 6px 0 4px 0;
            line-height: 1.4;
        }}

        /* Mobile RWD (<= 768px / <= 640px): single codebase adapts desktop & phone cleanly */
        @media (max-width: 768px) {{
            .block-container {{
                padding-top: 0.65rem !important;
                padding-left: 0.75rem !important;
                padding-right: 0.75rem !important;
            }}
            .hero-banner {{
                padding: 14px 16px !important;
                border-radius: 16px !important;
                margin-bottom: 8px !important;
            }}
            .hero-banner .hero-title {{
                font-size: 1.24rem !important;
                line-height: 1.34 !important;
            }}
            .hero-banner .hero-sub {{
                font-size: 0.84rem !important;
                line-height: 1.48 !important;
            }}
            /* Horizontally scrollable iOS capsule tab bar on narrow screens */
            div[data-testid="stTabs"] [role="tablist"],
            .stTabs [data-baseweb="tab-list"] {{
                overflow-x: auto !important;
                -webkit-overflow-scrolling: touch !important;
                justify-content: flex-start !important;
                flex-wrap: nowrap !important;
                scrollbar-width: none;
                gap: 4px !important;
            }}
            div[data-testid="stTabs"] [role="tablist"]::-webkit-scrollbar,
            .stTabs [data-baseweb="tab-list"]::-webkit-scrollbar {{
                display: none;
            }}
            div[data-testid="stTabs"] [role="tab"],
            .stTabs button[data-baseweb="tab"],
            .stTabs [data-baseweb="tab"] {{
                flex: 0 0 auto !important;
                font-size: 0.84rem !important;
                padding: 0 12px !important;
                height: 36px !important;
            }}
            .kpi-card {{
                min-height: 92px !important;
                padding: 12px 14px !important;
                margin-bottom: 8px !important;
            }}
            .kpi-label, .card-title {{
                white-space: normal !important;
            }}
            .kpi-value {{
                font-size: 1.26rem !important;
            }}
            .card-header-row {{
                flex-wrap: wrap !important;
                gap: 6px !important;
            }}
            .decision-card, .whatif-box, .algo-card {{
                padding: 13px 14px !important;
                margin-bottom: 8px !important;
            }}
            .algo-formula {{
                font-size: 0.76rem !important;
                padding: 7px 10px !important;
            }}
            .glass-notice {{
                padding: 12px 14px !important;
            }}
            .glass-table {{
                font-size: 0.78rem !important;
            }}
            .glass-table th, .glass-table td {{
                padding: 6px 8px !important;
            }}
            .chart-heading {{
                font-size: 0.90rem !important;
            }}
        }}
        @media (max-width: 640px) {{
            .algo-flow {{
                grid-template-columns: 1fr !important;
                gap: 10px !important;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtext: str,
    tone: str = "neutral",
) -> None:
    """Render a strictly equal-height KPI card without Streamlit's uneven delta arrows."""
    tone_cls = {
        "neutral": "kpi-sub-neutral",
        "teal": "kpi-sub-teal",
        "amber": "kpi-sub-amber",
        "red": "kpi-sub-red",
    }.get(tone, "kpi-sub-neutral")
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-sub {tone_cls}">{html.escape(subtext)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_summary() -> dict:
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_engine() -> BAFInferenceEngine | None:
    if not BAFInferenceEngine.is_available(DEFAULT_BUNDLE_PATH):
        return None
    return BAFInferenceEngine(DEFAULT_BUNDLE_PATH)


@st.cache_data
def load_cases() -> pd.DataFrame | None:
    if not CASES_PATH.is_file():
        return None
    return pd.read_csv(CASES_PATH)


def show_figure(filename: str, caption: str) -> None:
    path = FIGURES_DIR / filename
    if path.is_file():
        st.image(str(path), caption=caption, width="stretch")


def render_onboarding_card(tokens: dict) -> None:
    render_glass_notice(
        "📦 尚未偵測到預訓練模型檔 (artifacts/baf_model_bundle.joblib)",
        (
            "本系統採用<b>離線預訓練模型 + 本地即時試算</b>架構，不依賴外部 API 或金鑰。<br>"
            "<b>3 步驟完成匯出（約 3 分鐘）：</b>"
            "<ol style='margin:6px 0 6px 20px; padding:0;'>"
            "<li>將專案中的 <code class='mono'>colab/export_inference_bundle.ipynb</code> 上傳至 Google Colab 並執行。</li>"
            "<li>下載產出的 <code class='mono'>baf_inference_bundle.zip</code> 並解壓縮。</li>"
            "<li>將 <code class='mono'>baf_model_bundle.joblib</code> 與 <code class='mono'>sample_test_cases.csv</code> 放入 <code class='mono'>artifacts/</code> 資料夾後重新整理頁面。</li>"
            "</ol>"
            "💡 <b>提示</b>：其他分頁已完整載入 200 萬筆實測數據與 10 張實驗圖表，現在即可直接瀏覽！"
        ),
        "info",
        tokens,
    )


def _triage_pill_class(triage: str) -> str:
    if triage.startswith("紅燈"):
        return "pill-red"
    if triage.startswith("黃燈"):
        return "pill-yellow"
    return "pill-green"


def render_threshold_chart(res: dict, engine: BAFInferenceEngine, tokens: dict) -> None:
    prob = float(res["fraud_prob"])
    f1_thr = float(res["f1_threshold"])
    f3_thr = float(res["f3_threshold"])
    is_senior = bool(res["is_senior"])
    tau_red_f3 = float(
        engine.thresholds.get(
            "triage_red_f3_old" if is_senior else "triage_red_f3_young",
            max(f3_thr * 1.5, f3_thr + 0.05),
        )
    )
    tau_yel_f3 = float(
        engine.thresholds.get(
            "triage_yellow_f3_old" if is_senior else "triage_yellow_f3_young",
            f3_thr,
        )
    )

    x_max = max(prob * 1.25, f1_thr * 1.4, f3_thr * 1.4, tau_red_f3 * 1.15, 0.14)
    x_max = min(1.0, x_max)
    v_op = float(tokens["vrect_opacity"])

    fig = go.Figure()
    fig.add_vrect(x0=0.0, x1=min(tau_yel_f3, x_max), fillcolor="#30D158" if tokens["is_dark"] else "#BBF7D0", opacity=v_op, line_width=0)
    if tau_red_f3 > tau_yel_f3:
        fig.add_vrect(x0=tau_yel_f3, x1=min(tau_red_f3, x_max), fillcolor="#FF9F0A" if tokens["is_dark"] else "#FDE68A", opacity=v_op, line_width=0)
    if x_max > tau_red_f3:
        fig.add_vrect(x0=tau_red_f3, x1=x_max, fillcolor="#FF453A" if tokens["is_dark"] else "#FECACA", opacity=v_op, line_width=0)

    fig.add_vline(x=f1_thr, line_dash="dash", line_color=tokens["text_muted"], line_width=2)
    fig.add_vline(x=f3_thr, line_dash="solid", line_color=tokens["primary"], line_width=2.5)
    if tau_red_f3 <= x_max:
        fig.add_vline(x=tau_red_f3, line_dash="dot", line_color=tokens["red"], line_width=1.8)

    pill_bg = tokens["plotly_pill_bg"]
    f3_lbl_color = tokens["primary_soft_text"] if tokens["is_dark"] else tokens["primary"]
    left_thr = min(f1_thr, f3_thr)
    right_thr = max(f1_thr, f3_thr)

    # Collision-proof placement regardless of threshold order (CASE_01 vs CASE_03 vs high-prob CASE_02/05)
    if left_thr >= x_max * 0.18:
        if f3_thr <= f1_thr:
            f3_anchor, f3_shift, f3_y = "right", -6, -0.16
            f1_anchor, f1_shift, f1_y = "left", 6, 0.14
        else:
            f1_anchor, f1_shift, f1_y = "right", -6, -0.16
            f3_anchor, f3_shift, f3_y = "left", 6, 0.14
    else:
        f1_anchor, f1_shift, f1_y = "left", 6, 0.18
        f3_anchor, f3_shift, f3_y = "left", 6, -0.20

    fig.add_annotation(
        x=f1_thr,
        y=f1_y,
        text=f"F1 {f1_thr * 100:.1f}%",
        showarrow=False,
        xanchor=f1_anchor,
        xshift=f1_shift,
        bgcolor=pill_bg,
        borderpad=2,
        font=dict(size=11, color=tokens["text_muted"]),
    )
    fig.add_annotation(
        x=f3_thr,
        y=f3_y,
        text=f"F3 {f3_thr * 100:.1f}%",
        showarrow=False,
        xanchor=f3_anchor,
        xshift=f3_shift,
        bgcolor=pill_bg,
        borderpad=2,
        font=dict(size=11, color=f3_lbl_color),
    )
    if tau_red_f3 <= x_max:
        red_anchor = "left" if tau_red_f3 < x_max * 0.78 else "right"
        red_shift = 6 if red_anchor == "left" else -6
        red_y = -0.16 if (abs(tau_red_f3 - right_thr) < x_max * 0.22 and max(f1_y, f3_y) > 0) else 0.14
        fig.add_annotation(
            x=tau_red_f3,
            y=red_y,
            text=f"紅燈 {tau_red_f3 * 100:.1f}%",
            showarrow=False,
            xanchor=red_anchor,
            xshift=red_shift,
            bgcolor=pill_bg,
            borderpad=2,
            font=dict(size=11, color=tokens["red"]),
        )

    fig.add_trace(
        go.Scatter(
            x=[prob],
            y=[0.50],
            mode="markers",
            marker=dict(size=16, color=tokens["marker_color"], line=dict(color=tokens["marker_ring"], width=2.5)),
            showlegend=False,
            hovertemplate=(
                f"預估詐騙風險: {prob * 100:.2f}%<br>"
                f"傳統門檻 F1: {f1_thr * 100:.2f}% ｜ 公平門檻 F3: {f3_thr * 100:.2f}%"
                "<extra></extra>"
            ),
        )
    )
    prob_xanchor = "left" if prob < x_max * 0.14 else ("right" if prob > x_max * 0.86 else "center")
    fig.add_annotation(
        x=prob,
        y=0.92,
        xanchor=prob_xanchor,
        text=f"<b>本筆風險 {prob * 100:.2f}%</b>",
        showarrow=True,
        arrowhead=2,
        arrowsize=0.9,
        arrowwidth=1.6,
        arrowcolor=tokens["primary"],
        ax=0,
        ay=-18,
        bgcolor=tokens["primary"],
        bordercolor=tokens["primary"],
        borderpad=5,
        font=dict(size=12, color="#FFFFFF", family="JetBrains Mono, Noto Sans TC, sans-serif"),
    )
    st.markdown('<div class="chart-heading">📈 這筆申請有多危險？風險機率與審核門檻對照（底色為綠／黃／紅三層決策區）</div>', unsafe_allow_html=True)
    fig.update_layout(
        xaxis=dict(range=[0, x_max], title="系統預估詐騙風險（%）", tickformat=".0%", nticks=6),
        yaxis=dict(range=[-0.36, 1.38], visible=False),
    )
    apply_plotly_glass_layout(
        fig,
        tokens,
        height=228,
        margin=dict(l=12, r=12, t=22, b=42),
        showlegend=False,
        x_grid=True,
        y_grid=False,
        keep_annotation_colors=True,
    )
    render_plotly(fig)


def _format_attr_value(feat: str, val: object) -> str:
    if val is None or pd.isna(val):
        return "未填寫"
    if feat == "housing_status":
        return f"代碼 {val}"
    if feat == "device_os":
        return {"windows": "Windows", "macintosh": "Mac", "linux": "Linux", "x11": "X11", "other": "其他"}.get(str(val), str(val))
    num = float(val)
    if feat in ("prev_address_months_count", "current_address_months_count", "bank_months_count"):
        return "未填寫" if num < 0 else f"{int(round(num))}個月"
    if feat == "customer_age":
        return f"{int(round(num))}歲"
    if feat in ("phone_home_valid", "phone_mobile_valid"):
        return "有效" if int(round(num)) == 1 else "無效"
    if feat in ("email_is_free", "has_other_cards"):
        return "是" if int(round(num)) == 1 else "否"
    if feat == "income":
        return f"第{int(round(num * 10))}級"
    if feat == "name_email_similarity":
        return f"{int(round(num * 100))}%"
    if feat == "credit_risk_score":
        return f"{int(round(num))}分"
    if feat == "proposed_credit_limit":
        return f"{int(round(num))}元"
    return f"{int(round(num))}"


def render_attribution_chart(engine: BAFInferenceEngine, query_row: dict, fraud_prob: float, tokens: dict) -> None:
    st.markdown(f"#### 🔍 為什麼這筆風險是 {fraud_prob * 100:.2f}%？關鍵推力與保護因素拆解")
    st.caption("與一般典型申請人基準相比，各條件讓本筆預估詐騙風險「拉高（紅）」或「降低（綠）」的百分點。")
    attrs = engine.explain_single(query_row, top_n=8)
    if not attrs:
        render_glass_notice("", "本筆申請各項特徵皆接近整體基準值，無顯著單項推升或降低因素。", "info", tokens)
        return

    df_attr = pd.DataFrame(attrs).iloc[::-1]
    df_attr["y_label"] = df_attr.apply(
        lambda r: f"{r['label']} ({_format_attr_value(r['feature'], r['raw_value'])})",
        axis=1,
    )
    df_attr["delta_pct"] = df_attr["delta_prob"] * 100.0
    red_c = tokens["red"]
    green_c = "#30D158" if tokens["is_dark"] else "#34C759"
    df_attr["color"] = df_attr["delta_prob"].map(lambda v: red_c if v > 0 else green_c)
    df_attr["text_lbl"] = df_attr["delta_pct"].map(lambda v: f"{v:+.2f}%")

    fig = go.Figure(
        go.Bar(
            x=df_attr["delta_pct"],
            y=df_attr["y_label"],
            orientation="h",
            marker_color=df_attr["color"],
            text=df_attr["text_lbl"],
            textposition="outside",
            textfont=dict(color=tokens["text"], size=12),
            cliponaxis=False,
            hovertemplate="%{y}：%{x:+.2f}% 風險影響<extra></extra>",
        )
    )
    max_abs = max(0.5, float(df_attr["delta_pct"].abs().max()) * 1.34)
    fig.add_vline(x=0.0, line_color=tokens["text_muted"], line_width=1.5)
    fig.update_layout(
        xaxis=dict(
            range=[-max_abs, max_abs],
            title="← 降低風險（保護因素） ｜ 拉高風險（可疑訊號） → （百分點）",
            zeroline=False,
        ),
        yaxis=dict(title="", automargin=True),
    )
    apply_plotly_glass_layout(
        fig,
        tokens,
        height=max(260, 36 * len(df_attr) + 78),
        margin=dict(l=12, r=42, t=12, b=44),
        showlegend=False,
        x_grid=True,
        y_grid=False,
    )
    render_plotly(fig)


def render_live_demo_tab(
    engine: BAFInferenceEngine | None,
    cases_df: pd.DataFrame | None,
    tokens: dict,
    summary: dict | None = None,
) -> None:
    if engine is None:
        render_onboarding_card(tokens)
        return

    if "active_case" not in st.session_state:
        default_cid = (
            str(cases_df.iloc[0]["case_id"])
            if cases_df is not None and not cases_df.empty
            else "__CUSTOM__"
        )
        st.session_state["active_case"] = default_cid

    st.markdown("##### ⚡ 一鍵切換展示劇本")
    b1, b2, b3, b4 = st.columns(4, gap="small")
    quick_scenarios = [
        (b1, "🛡️ ① 救回誤殺長輩", "CASE_01_SENIOR_RESCUED"),
        (b2, "🚨 ② 攔截真實詐騙", "CASE_02_FRAUD_RED_ALERT"),
        (b3, "⚠️ ③ 灰區簡訊覆核", "CASE_03_GRAY_ZONE_OTP"),
        (b4, "🎛️ ④ 自由模擬輸入", "__CUSTOM__"),
    ]
    for col_btn, btn_label, cid in quick_scenarios:
        is_active = st.session_state["active_case"] == cid
        if col_btn.button(
            btn_label,
            type="primary" if is_active else "secondary",
            width="stretch",
            key=f"quick_btn_{cid}",
        ):
            st.session_state["active_case"] = cid
            st.rerun()

    base_row = dict(engine.default_record)
    selected_meta = None
    case_key = "custom"
    is_custom_mode = st.session_state["active_case"] == "__CUSTOM__"

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    col_sel, col_info = st.columns([2.2, 2.8], gap="medium", vertical_alignment="center")
    with col_sel:
        if cases_df is not None and not cases_df.empty:
            options: list[tuple[str, str]] = [
                (
                    f"📌 {_short_case_id(row['case_id'])}｜{CASE_SHORT_TITLES.get(str(row['case_id']), str(row['case_title']))}",
                    str(row["case_id"]),
                )
                for _, row in cases_df.iterrows()
            ]
            options.append(("🎛️ 自由模擬（手動輸入條件）", "__CUSTOM__"))
            labels = [o[0] for o in options]
            cids = [o[1] for o in options]
            cur_idx = cids.index(st.session_state["active_case"]) if st.session_state["active_case"] in cids else 0
            chosen_label = st.selectbox(
                "或切換其他上線實測範例（共 6 筆）",
                labels,
                index=cur_idx,
                help="這 6 筆都是從最新月份抽出的真實新案件，AI 訓練時完全沒看過，用來檢驗上線後的真實表現。",
            )
            chosen_cid = cids[labels.index(chosen_label)]
            if chosen_cid != st.session_state["active_case"]:
                st.session_state["active_case"] = chosen_cid
                st.rerun()

            if chosen_cid != "__CUSTOM__":
                match_df = cases_df[cases_df["case_id"].astype(str) == chosen_cid]
                if not match_df.empty:
                    selected_meta = match_df.iloc[0].to_dict()
                    case_key = chosen_cid
                    is_custom_mode = False
                    for col in engine.raw_input_columns:
                        if col in selected_meta and pd.notna(selected_meta[col]):
                            base_row[col] = selected_meta[col]
        else:
            st.caption("目前使用訓練集代表中位數作為預設申請人條件。")

    info_title_color = tokens["primary_soft_text"] if tokens["is_dark"] else tokens["primary"]
    with col_info:
        if selected_meta is not None:
            st.markdown(
                f"""
                <div class="info-panel" style="margin-top:0;">
                    <div style="font-size:0.82rem; color:{info_title_color}; font-weight:700;">案例情境說明</div>
                    <div style="font-size:0.9rem; color:{tokens['text']}; margin-top:3px;">{html.escape(str(selected_meta.get('scenario_description', '')))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="info-panel" style="margin-top:0;">
                    <div style="font-size:0.82rem; color:{info_title_color}; font-weight:700;">自由模擬模式</div>
                    <div style="font-size:0.9rem; color:{tokens['text']}; margin-top:3px;">調整下方申請人條件（年齡、收入、居住情況、未填寫欄位等），系統會即時試算風險與三層分流結果。</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    with st.expander("🎛️ 調整申請人條件（白話欄位設定與缺漏值模擬）", expanded=is_custom_mode):
        c1, c2, c3 = st.columns(3, gap="large")
        with c1:
            st.markdown('<div class="form-section-title">👤 基本資料與聯絡方式</div>', unsafe_allow_html=True)
            customer_age = st.slider(
                "申請人年齡（歲）",
                min_value=10,
                max_value=90,
                value=int(min(90, max(10, round(float(base_row.get("customer_age", 30)))))),
                step=1,
                key=f"age_{case_key}",
                help="系統以 50 歲為公平性保護切點：50 歲以上會套用專屬校準門檻，避免被傳統單一門檻誤殺。",
            )
            income_level = st.slider(
                "年收入水準（1 最低 ～ 9 最高）",
                min_value=1,
                max_value=9,
                value=int(min(9, max(1, round(float(base_row.get("income", 0.6)) * 10)))),
                step=1,
                key=f"income_{case_key}",
                help="將所有申請人年收入由低到高分為 1～9 級，例如第 8 級代表高於約 80% 的申請人。",
            )
            income = income_level / 10.0

            nes_pct = st.slider(
                "姓名與電子信箱相符度（%）",
                min_value=0,
                max_value=100,
                value=int(min(100, max(0, round(float(base_row.get("name_email_similarity", 0.5)) * 100)))),
                step=5,
                key=f"nes_{case_key}",
                help="申請人真實姓名與電子信箱帳號的相似程度。低於 25% 常見於免洗信箱或異常申請。",
            )
            name_email_similarity = nes_pct / 100.0

            phone_home_valid = st.selectbox(
                "室內電話是否有效",
                [1, 0],
                index=0 if int(float(base_row.get("phone_home_valid", 1))) == 1 else 1,
                format_func=lambda v: "✅ 有效市話" if v == 1 else "❌ 無效／未提供市話",
                key=f"phome_{case_key}",
                help="能否撥通或核驗申請人的家用市話，是重要的身分真實性訊號。",
            )
            phone_mobile_valid = st.selectbox(
                "手機號碼是否有效",
                [1, 0],
                index=0 if int(float(base_row.get("phone_mobile_valid", 1))) == 1 else 1,
                format_func=lambda v: "✅ 有效手機" if v == 1 else "❌ 無效手機",
                key=f"pmob_{case_key}",
            )
            email_is_free = st.selectbox(
                "電子信箱類型",
                [0, 1],
                index=0 if int(float(base_row.get("email_is_free", 0))) == 0 else 1,
                format_func=lambda v: "🏢 公司或付費信箱" if v == 0 else "🆓 免費網路信箱（如 Gmail 等）",
                key=f"efree_{case_key}",
            )

        with c2:
            st.markdown('<div class="form-section-title">💳 信用紀錄、額度與申辦行為</div>', unsafe_allow_html=True)
            credit_risk_score = st.slider(
                "內部信用風險分數（越高越危險）",
                min_value=-200,
                max_value=400,
                value=int(min(400, max(-200, round(float(base_row.get("credit_risk_score", 130)))))),
                step=5,
                key=f"crs_{case_key}",
                help="約 -170 分代表信用極佳，300 分以上代表風險極高；負分屬於正常區間，代表低風險。",
            )
            proposed_credit_limit = st.number_input(
                "希望申請的信用額度（元）",
                min_value=100.0,
                max_value=5000.0,
                value=float(min(5000.0, max(100.0, float(base_row.get("proposed_credit_limit", 200.0))))),
                step=100.0,
                key=f"limit_{case_key}",
                help="開戶時同時申請的授信額度；系統會自動換算「申請額度與年收入的倍數比例」。",
            )
            has_other_cards = st.selectbox(
                "是否已持有其他銀行信用卡",
                [1, 0],
                index=0 if int(float(base_row.get("has_other_cards", 1))) == 1 else 1,
                format_func=lambda v: "💳 已持有他行信用卡" if v == 1 else "⬜ 尚未持有他行信用卡",
                key=f"cards_{case_key}",
            )
            velocity_6h = st.number_input(
                "近 6 小時全站申辦繁忙度",
                min_value=-500.0,
                max_value=25000.0,
                value=float(min(25000.0, max(-500.0, round(float(base_row.get("velocity_6h", 4000.0)), 1)))),
                step=200.0,
                key=f"vel6_{case_key}",
                help="反映過去 6 小時全平台湧入開戶的密集程度，短時間異常飆高常與批次人頭申請有關。",
            )
            os_options = ["windows", "macintosh", "linux", "x11", "other"]
            cur_os = str(base_row.get("device_os", "windows"))
            if cur_os not in os_options:
                os_options.insert(0, cur_os)
            device_os = st.selectbox(
                "申辦使用的裝置",
                os_options,
                index=os_options.index(cur_os),
                format_func=lambda v: DEVICE_OS_LABELS.get(v, v),
                key=f"os_{case_key}",
            )

        with c3:
            st.markdown('<div class="form-section-title">🏠 居住穩定度與未填寫欄位模擬</div>', unsafe_allow_html=True)
            housing_options = ["BA", "BB", "BC", "BD", "BE", "BF", "BG"]
            cur_housing = str(base_row.get("housing_status", "BC"))
            if cur_housing not in housing_options:
                housing_options.insert(0, cur_housing)
            housing_status = st.selectbox(
                "目前居住情況（自有／租屋／與家人同住等）",
                housing_options,
                index=housing_options.index(cur_housing),
                format_func=lambda v: HOUSING_LABELS.get(v, v),
                key=f"house_{case_key}",
                help="代表申請人的居住穩定度與身分；下方備註說明公開資料集對應代碼 BA～BG。",
            )
            st.caption("💡 備註：原 NeurIPS BAF 資料集為保護隱私將 7 種居住身分編碼為 BA～BG，以上名稱為方便體驗之情境對照，模型底層仍以原始代碼推論。")
            current_address_months_count = st.number_input(
                "現居地址已住滿幾個月",
                min_value=0.0,
                max_value=500.0,
                value=float(min(500.0, max(0.0, float(base_row.get("current_address_months_count", 52.0))))),
                step=1.0,
                key=f"curraddr_{case_key}",
                help="在目前住址居住的時間越長，通常代表生活與聯絡軌跡越穩定。",
            )

            raw_prev = float(base_row.get("prev_address_months_count", -1.0))
            prev_missing = st.checkbox(
                "前一個住址「未填寫」",
                value=(raw_prev == -1.0),
                key=f"prevmis_{case_key}",
                help="原始資料中約 71.3% 的申請人未填寫前一住址（以 -1 紀錄）；勾選時系統會自動偵測並修補，避免統計扭曲。",
            )
            prev_num = st.number_input(
                "前一個住址住了幾個月",
                min_value=0.0,
                max_value=450.0,
                value=24.0 if raw_prev < 0 else float(min(450.0, raw_prev)),
                step=1.0,
                disabled=prev_missing,
                key=f"prevnum_{case_key}",
            )
            prev_address_months_count = -1.0 if prev_missing else prev_num

            raw_bank = float(base_row.get("bank_months_count", -1.0))
            bank_missing = st.checkbox(
                "原銀行往來年資「未填寫」",
                value=(raw_bank == -1.0),
                key=f"bankmis_{case_key}",
                help="申請人未提供既往銀行往來月數（原始紀錄為 -1）時，系統會自動標記為缺漏並以標準值補齊。",
            )
            bank_num = st.number_input(
                "原銀行往來月數（月）",
                min_value=0.0,
                max_value=400.0,
                value=14.0 if raw_bank < 0 else float(min(400.0, raw_bank)),
                step=1.0,
                disabled=bank_missing,
                key=f"banknum_{case_key}",
            )
            bank_months_count = -1.0 if bank_missing else bank_num

            raw_bal = float(base_row.get("intended_balcon_amount", -1.0))
            bal_missing = st.checkbox(
                "預計首次存入金額「未填寫」",
                value=(raw_bal < 0.0),
                key=f"balmis_{case_key}",
                help="原始資料約 74.3% 未填寫開戶轉入金額（以負值紀錄）；勾選即可測試系統如何自動防呆修補。",
            )
            bal_num = st.number_input(
                "預計首次存入金額指標",
                min_value=0.0,
                max_value=150.0,
                value=32.0 if raw_bal < 0 else float(min(150.0, raw_bal)),
                step=1.0,
                disabled=bal_missing,
                key=f"balnum_{case_key}",
            )
            intended_balcon_amount = -1.0 if bal_missing else bal_num

        with st.expander("📖 常見欄位與名詞說明", expanded=False):
            glossary = pd.DataFrame(
                [
                    {"名詞／欄位": "目前居住情況（對照代碼 BA～BG）", "白話解釋": "代表申請人的居住型態（如自有住宅、房貸自住、租屋、同住等）；因保護隱私在原始資料集編碼為 BA～BG。"},
                    {"名詞／欄位": "「未填寫」欄位的自動修補", "白話解釋": "銀行表單未填的欄位常被系統記為 -1 或負數，若直接計算會嚴重拉低平均值；本系統會先辨識再安全補齊。"},
                    {"名詞／欄位": "信用風險分數的負值", "白話解釋": "本資料集分數範圍約 -170～389，負分代表信用狀況良好，屬於正常數值，不會被誤當成缺漏。"},
                    {"名詞／欄位": "模擬上線新案件（不背考古題實測）", "白話解釋": "我們把連續 8 個月的銀行開戶資料按時間切開：用前 6 個月教 AI 學習、第 7 個月微調公平標準，最後拿最新一個月的新案件來考試，確保 AI 不是死背考古題，而是真的能應付未來的新申請人。"},
                    {"名詞／欄位": "傳統門檻 vs. 公平門檻", "白話解釋": "傳統只設單一標準容易誤擋 50 歲以上正常長輩；本系統依年齡層校準門檻，大幅降低無辜誤殺。"},
                ]
            )
            render_glass_table(glossary, tokens, col_widths={"名詞／欄位": "260px"})

    orig_income_lvl = int(min(9, max(1, round(float(base_row.get("income", 0.6)) * 10))))
    orig_nes_pct = int(min(100, max(0, round(float(base_row.get("name_email_similarity", 0.5)) * 100))))
    orig_vel6 = float(min(25000.0, max(-500.0, round(float(base_row.get("velocity_6h", 4000.0)), 1))))

    query_row = dict(base_row)
    query_row.update(
        {
            "customer_age": customer_age,
            "income": base_row.get("income", income) if income_level == orig_income_lvl and not is_custom_mode else income,
            "credit_risk_score": credit_risk_score,
            "proposed_credit_limit": proposed_credit_limit,
            "name_email_similarity": (
                base_row.get("name_email_similarity", name_email_similarity)
                if nes_pct == orig_nes_pct and not is_custom_mode
                else name_email_similarity
            ),
            "velocity_6h": base_row.get("velocity_6h", velocity_6h) if velocity_6h == orig_vel6 and not is_custom_mode else velocity_6h,
            "phone_home_valid": phone_home_valid,
            "phone_mobile_valid": phone_mobile_valid,
            "email_is_free": email_is_free,
            "has_other_cards": has_other_cards,
            "prev_address_months_count": (
                base_row.get("prev_address_months_count", -1.0)
                if prev_missing and raw_prev == -1.0 and not is_custom_mode
                else prev_address_months_count
            ),
            "current_address_months_count": current_address_months_count,
            "bank_months_count": (
                base_row.get("bank_months_count", -1.0)
                if bank_missing and raw_bank == -1.0 and not is_custom_mode
                else bank_months_count
            ),
            "intended_balcon_amount": (
                base_row.get("intended_balcon_amount", -1.0)
                if bal_missing and raw_bal < 0.0 and not is_custom_mode
                else intended_balcon_amount
            ),
            "housing_status": housing_status,
            "device_os": device_os,
        }
    )

    res = engine.predict_single(query_row)

    missing_cnt = len(res["hidden_missing_detected"])
    age_chip_cls = "chip chip-amber" if res["is_senior"] else "chip chip-teal"
    age_tag = "50 歲以上・高齡保護組" if res["is_senior"] else "50 歲以下・一般年齡組"
    st.markdown(
        f"""
        <div class="profile-strip">
            <span style="font-weight:700; font-size:0.86rem; color:{tokens['text_muted']};">📋 申請人摘要：</span>
            <span class="{age_chip_cls}">🎂 {customer_age} 歲（{age_tag}）</span>
            <span class="chip">💰 收入第 {income_level} 級</span>
            <span class="chip">💳 信用風險分 {credit_risk_score}（越高越險）/ 額度 {int(proposed_credit_limit)}</span>
            <span class="chip">🏠 居住分類 {html.escape(housing_status)}・現居 {int(current_address_months_count)} 個月</span>
            <span class="chip">📧 姓名信箱相符 {nes_pct}%</span>
            <span class="chip">🧹 自動補齊未填欄位：{missing_cnt} 項</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if res["fairness_rescued"]:
        st.markdown(
            f"""
            <div class="callout-rescue">
                <div style="font-size:1.05rem; font-weight:700; color:{tokens['rescue_title']};">
                    🛡️ 公平審核平反成功：打詐不誤殺！
                </div>
                <div style="font-size:0.93rem; color:{tokens['rescue_text']}; margin-top:4px; line-height:1.55;">
                    此申請人屬於 <b>{age_tag}</b>（系統預估風險 <code class="mono">{res['fraud_prob'] * 100:.2f}%</code>）：
                    在傳統單一審核線 <b>(<code class="mono">{res['f1_threshold'] * 100:.2f}%</code>)</b> 下會被<b>誤判攔截</b>；
                    經本系統公平門檻校正 <b>(<code class="mono">{res['f3_threshold'] * 100:.2f}%</code>)</b> 後改判為 <b>{html.escape(res['f3_triage'])}</b>，成功避免誤擋正常長輩！
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif (not res["f1_flagged"]) and res["f3_flagged"]:
        st.markdown(
            f"""
            <div class="callout-gain">
                <div style="font-size:1.02rem; font-weight:700; color:{tokens['gain_title']};">
                    🎯 分群公平門檻同步補捉潛在風險！
                </div>
                <div style="font-size:0.92rem; color:{tokens['gain_text']}; margin-top:4px; line-height:1.55;">
                    此申請人屬於 <b>{age_tag}</b>（系統預估風險 <code class="mono">{res['fraud_prob'] * 100:.2f}%</code>）：
                    傳統單一門檻 <b>(<code class="mono">{res['f1_threshold'] * 100:.2f}%</code>)</b> 會漏網放行；依本年齡層校正後（門檻 <code class="mono">{res['f3_threshold'] * 100:.2f}%</code>）改判為 <b>{html.escape(res['f3_triage'])}</b>。
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        prob_pct = res["fraud_prob"] * 100
        prob_tone = "red" if res["f3_triage"].startswith("紅燈") else ("amber" if res["f3_triage"].startswith("黃燈") else "teal")
        render_kpi_card("預估詐騙風險", f"{prob_pct:.2f}%", f"風險分數 {res['fraud_prob']:.4f}", tone=prob_tone)
    with k2:
        render_kpi_card(
            "申請人年齡層",
            "50 歲以上" if res["is_senior"] else "50 歲以下",
            "高齡公平保護族群" if res["is_senior"] else "一般年齡族群",
            tone="amber" if res["is_senior"] else "teal",
        )
    with k3:
        normal_med = float(
            summary.get("stage1_kmeans", {}).get("test_m7_median_dist_normal", 5.40)
            if summary
            else 5.40
        )
        km_val = float(res["km_dist_raw"])
        if km_val >= normal_med * 1.25:
            km_sub = f"第 {res['km_cluster_id']} 群｜高於常態中位 {normal_med:.2f}"
            km_tone = "amber"
        elif km_val <= normal_med * 0.85:
            km_sub = f"第 {res['km_cluster_id']} 群｜低於常態中位 {normal_med:.2f}"
            km_tone = "teal"
        else:
            km_sub = f"第 {res['km_cluster_id']} 群｜接近常態中位 {normal_med:.2f}"
            km_tone = "neutral"
        render_kpi_card(
            "行為異常偏離度",
            f"{km_val:.2f}",
            km_sub,
            tone=km_tone,
        )
    with k4:
        if selected_meta is not None and "true_fraud_bool" in selected_meta:
            is_true_fraud = int(selected_meta["true_fraud_bool"]) == 1
            render_kpi_card(
                "實測資料真實標籤",
                "🚨 真實詐騙" if is_true_fraud else "✅ 正常開戶",
                "上線實測新案（未參與訓練）",
                tone="red" if is_true_fraud else "teal",
            )
        else:
            render_kpi_card(
                "缺漏欄位自動修補",
                f"{missing_cnt} 項",
                "已偵測未填寫資料並補齊" if missing_cnt > 0 else "所有欄位皆已填寫",
                tone="neutral",
            )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    render_threshold_chart(res, engine, tokens)
    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    col_f1, col_f3 = st.columns(2, gap="medium")
    with col_f1:
        f1_status = "🚨 警示攔截／需覆核" if res["f1_flagged"] else "✅ 通過放行"
        f1_pill = _triage_pill_class(res["f1_triage"])
        st.markdown(
            f"""
            <div class="decision-card decision-card-f1">
                <div class="card-header-row">
                    <span class="card-title">⚖️ 傳統審核標準（F1）</span>
                    <span class="pill {f1_pill}">{html.escape(res['f1_triage'])}</span>
                </div>
                <div class="card-meta">
                    <div><b>審核結論：</b>{f1_status}</div>
                    <div><b>套用門檻：</b>全齡共用 <code class="mono">{res['f1_threshold'] * 100:.2f}%</code></div>
                    <div style="color:{tokens['text_muted']}; font-size:0.84rem; margin-top:6px;">
                        缺點：所有年齡共用同一門檻，導致 50 歲以上正常長輩誤擋率高達 10.81%。
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_f3:
        f3_status = "🚨 警示攔截／需覆核" if res["f3_flagged"] else "✅ 通過放行"
        f3_pill = _triage_pill_class(res["f3_triage"])
        f3_adv_color = tokens["primary_soft_text"] if tokens["is_dark"] else tokens["primary"]
        st.markdown(
            f"""
            <div class="decision-card decision-card-f3">
                <div class="card-header-row">
                    <span class="card-title">🛡️ 本系統公平審核（F3）</span>
                    <span class="pill {f3_pill}">{html.escape(res['f3_triage'])}</span>
                </div>
                <div class="card-meta">
                    <div><b>審核結論：</b>{f3_status}</div>
                    <div><b>套用門檻：</b>依年齡校正 <code class="mono">{res['f3_threshold'] * 100:.2f}%</code></div>
                    <div style="color:{f3_adv_color}; font-size:0.84rem; margin-top:6px;">
                        優勢：分群校正門檻後，在維持抓詐能力下將高齡誤擋率降至 4.82%，公平指數達 0.9681。
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    st.markdown("#### 🧪 即時反事實壓力測試（一鍵比較條件微調影響）")
    st.caption("評審與使用者可直接切換下方對照情境，即時驗證單一條件改變如何影響詐騙風險機率、適用公平門檻與最終放行結果。")
    whatif_options = [
        "🎂 切換相反年齡組（50+ ↔ 35 歲）",
        "🛡️ 強化身分保護訊號（市話＋企業信箱＋高相符）",
        "🚨 疊加高風險詐騙訊號（無市話＋高信用風險）",
    ]
    whatif_mode = st.radio(
        "選擇反事實實驗情境",
        whatif_options,
        index=0,
        horizontal=True,
        label_visibility="collapsed",
        key=f"whatif_mode_{case_key}",
    )
    cf_row = dict(query_row)
    if whatif_mode.startswith("🎂"):
        target_age = 35 if int(customer_age) >= 50 else 60
        cf_row["customer_age"] = target_age
        cf_desc = f"維持其餘 31 項條件完全不變，僅將年齡由 {int(customer_age)} 歲調整為 {target_age} 歲。"
    elif whatif_mode.startswith("🛡️"):
        cf_row.update({"phone_home_valid": 1, "email_is_free": 0, "name_email_similarity": 0.88, "has_other_cards": 1})
        cf_desc = "補齊有效市話、改為公司或付費信箱、姓名信箱相符度升至 88%，並設為已持有他行信用卡。"
    else:
        cf_row.update({"phone_home_valid": 0, "email_is_free": 1, "name_email_similarity": 0.08, "credit_risk_score": 260})
        cf_desc = "移除有效市話、使用免費信箱、姓名信箱相符度降至 8%，並將信用風險分數拉高至 260。"

    cf_res = engine.predict_single(cf_row)
    orig_pct = res["fraud_prob"] * 100.0
    cf_pct = cf_res["fraud_prob"] * 100.0
    delta_pp = cf_pct - orig_pct
    if delta_pp > 0.05:
        delta_cls, delta_txt = "whatif-delta-up", f"風險 +{delta_pp:.2f}%"
    elif delta_pp < -0.05:
        delta_cls, delta_txt = "whatif-delta-down", f"風險 {delta_pp:.2f}%"
    else:
        delta_cls, delta_txt = "whatif-delta-flat", "風險持平"

    wf1, wf2 = st.columns(2, gap="medium")
    with wf1:
        orig_pill = _triage_pill_class(res["f3_triage"])
        st.markdown(
            f"""
            <div class="whatif-box">
                <div class="card-header-row">
                    <span class="card-title">📌 目前申請條件</span>
                    <span class="pill {orig_pill}">{html.escape(res['f3_triage'])}</span>
                </div>
                <div class="card-meta">
                    <div><b>預估風險：</b><code class="mono">{orig_pct:.2f}%</code>（適用公平門檻 <code class="mono">{res['f3_threshold'] * 100:.2f}%</code>）</div>
                    <div><b>年齡層分組：</b>{'50 歲以上・高齡保護組' if res['is_senior'] else '50 歲以下・一般年齡組'}</div>
                    <div style="color:{tokens['text_muted']}; font-size:0.84rem; margin-top:6px;">基準對照案例，用於觀察模型邊際敏感度與公平門檻效力。</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with wf2:
        cf_pill = _triage_pill_class(cf_res["f3_triage"])
        decision_changed = cf_res["f3_triage"] != res["f3_triage"]
        change_note = "🔄 分流決策已改變！" if decision_changed else "✅ 維持原分流等級"
        st.markdown(
            f"""
            <div class="whatif-box" style="border-left:4px solid {tokens['primary']};">
                <div class="card-header-row">
                    <span class="card-title">🧪 反事實模擬後 <span class="{delta_cls}">{delta_txt}</span></span>
                    <span class="pill {cf_pill}">{html.escape(cf_res['f3_triage'])}</span>
                </div>
                <div class="card-meta">
                    <div><b>模擬風險：</b><code class="mono">{cf_pct:.2f}%</code>（適用公平門檻 <code class="mono">{cf_res['f3_threshold'] * 100:.2f}%</code>）｜<b>{change_note}</b></div>
                    <div style="color:{tokens['text_muted']}; font-size:0.84rem; margin-top:6px;">{html.escape(cf_desc)}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    render_attribution_chart(engine, query_row, res["fraud_prob"], tokens)

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    d1, d2 = st.columns(2, gap="medium")
    with d1:
        st.markdown("#### 🧹 缺漏資料自動修補紀錄")
        if res["hidden_missing_detected"]:
            readable_missing = [HIDDEN_MISSING_COL_NAMES.get(c, c) for c in res["hidden_missing_detected"]]
            items_html = "".join(f"<li>{html.escape(item)}</li>" for item in readable_missing)
            render_glass_notice(
                "已偵測並安全補齊未填寫欄位",
                f"系統已自動辨識未填寫欄位並保護統計特徵，避免資料污染造成誤判：<ul>{items_html}</ul>",
                "success",
                tokens,
            )
        else:
            render_glass_notice(
                "欄位完整無缺漏",
                "本筆申請所有關鍵欄位皆有實際數值，無需額外補齊。",
                "info",
                tokens,
            )
    with d2:
        st.markdown("#### 📜 高風險特徵組合（白箱判定原因）")
        st.caption("💡 風險倍率 (Lift) 代表「同時具備這組條件時，詐騙發生率是一般平均的幾倍」，倍率越高越危險。")
        if res["triggered_rules"]:
            rule_df = pd.DataFrame(res["triggered_rules"])[["antecedent_str", "lift", "confidence", "support"]]
            rule_df["lift"] = rule_df["lift"].map(lambda v: f"{v:.2f} 倍")
            rule_df["confidence"] = rule_df["confidence"].map(lambda v: f"{v * 100:.2f}%")
            rule_df["support"] = rule_df["support"].map(lambda v: f"{v * 100:.2f}%")
            rule_df.columns = ["觸發的高風險行為組合", "風險倍率 (Lift)", "命中率", "出現比例"]
            render_glass_table(rule_df, tokens)
        else:
            render_glass_notice(
                "未觸發白箱複合詐騙規則",
                "本筆申請未觸發常見的高風險詐騙行為組合（可參考上方單筆特徵影響力圖了解分數來源）。",
                "info",
                tokens,
            )


def _reset_batch_sliders(default_old_pct: float) -> None:
    st.session_state["batch_tau_old"] = float(default_old_pct)
    st.session_state["batch_red_mult"] = 1.0


def render_batch_tab(engine: BAFInferenceEngine | None, cases_df: pd.DataFrame | None, tokens: dict) -> None:
    st.subheader("📂 銀行批次申請案風險分流模擬")
    st.caption("💡 三層風險分流邏輯：綠燈免打擾自動秒過、黃燈派發簡訊／身分驗證 (OTP/KYC) 取代直接拒絕、紅燈高風險才即時阻斷。")
    if engine is None:
        render_onboarding_card(tokens)
        return

    c_src, c_up = st.columns([1.4, 2.6], gap="medium", vertical_alignment="center")
    with c_src:
        use_builtin = st.radio(
            "選擇批次資料來源",
            ["使用內建 6 筆上線實測範例案", "自行上傳 BAF 格式 CSV 檔案"],
            index=0,
        )
    with c_up:
        uploaded = st.file_uploader(
            "上傳開戶申請批次 CSV（UTF-8）",
            type=["csv"],
            disabled=(use_builtin == "使用內建 6 筆上線實測範例案"),
            help="需包含 BAF 原始開戶欄位；缺少的欄位將自動帶入訓練集基準值。",
        )

    batch_df: pd.DataFrame | None = None
    if use_builtin == "使用內建 6 筆上線實測範例案":
        if cases_df is not None and not cases_df.empty:
            batch_df = cases_df.copy()
        else:
            render_glass_notice("找不到範例檔案", "找不到 <code class='mono'>artifacts/sample_test_cases.csv</code>，請改用上傳 CSV。", "warn", tokens)
            return
    else:
        if uploaded is None:
            render_glass_notice("請選擇上傳檔案", "請選擇一個符合 BAF 格式的 CSV 檔案進行批次風險分流與公平性統計。", "info", tokens)
            return
        batch_df = pd.read_csv(uploaded)

    if batch_df is None or batch_df.empty:
        render_glass_notice("檔案為空", "上傳檔案無任何申請紀錄，請確認內容後重試。", "warn", tokens)
        return

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    default_old_pct = round(float(engine.thresholds["f3_old"]) * 100.0, 2)
    with st.expander("🎛️ 銀行風控門檻壓力測試（拖曳觀察自動放行率與人工覆核量權衡）", expanded=False):
        s_c1, s_c2, s_c3 = st.columns([2.0, 2.0, 1.0], vertical_alignment="bottom")
        with s_c1:
            tau_old_pct = st.slider(
                "高齡公平覆核門檻 τ_old（%）",
                min_value=2.0,
                max_value=15.0,
                value=float(default_old_pct),
                step=0.1,
                key="batch_tau_old",
                help="調高門檻可釋放更多正常長輩免覆核直通，調低則更保守防呆；系統預設為 8.61%（達成預測均等比率 0.9681）。",
            )
        with s_c2:
            red_mult = st.slider(
                "紅燈即時攔截嚴格度倍率",
                min_value=0.5,
                max_value=2.0,
                value=1.0,
                step=0.1,
                key="batch_red_mult",
                help="1.0x 為實測預設值；調小 (<1.0x) 會更積極直接紅燈阻斷，調大 (>1.0x) 則將邊界案件轉入黃燈人工/OTP 覆核。",
            )
        with s_c3:
            st.button(
                "↺ 恢復預設",
                width="stretch",
                key="batch_reset_thr",
                on_click=_reset_batch_sliders,
                args=(float(default_old_pct),),
            )

    raw_preds = engine.predict_batch(batch_df)
    is_default_sim = (abs(tau_old_pct - default_old_pct) < 0.06) and (abs(red_mult - 1.0) < 1e-6)
    base_red_old = float(engine.thresholds.get("triage_red_f3_old", 0.172))
    base_red_young = float(engine.thresholds.get("triage_red_f3_young", 0.1075))
    preds: list[dict] = []
    for p in raw_preds:
        item = dict(p)
        if not is_default_sim:
            prob = float(p["fraud_prob"])
            is_sen = bool(p["is_senior"])
            tau_y = (tau_old_pct / 100.0) if is_sen else float(engine.thresholds["f3_young"])
            tau_r = max(tau_y * 1.15, (base_red_old if is_sen else base_red_young) * red_mult)
            flagged = prob >= tau_y
            triage = "紅燈-即時攔截" if prob >= tau_r else ("黃燈-OTP/KYC覆核" if prob >= tau_y else "綠燈-自動通過")
            item["f3_threshold"] = tau_y
            item["f3_flagged"] = flagged
            item["f3_triage"] = triage
            item["fairness_rescued"] = bool(is_sen and p["f1_flagged"] and not flagged)
        preds.append(item)

    total_n = len(preds)
    green_f3 = sum(1 for p in preds if p["f3_triage"].startswith("綠燈"))
    yellow_f3 = sum(1 for p in preds if p["f3_triage"].startswith("黃燈"))
    red_f3 = sum(1 for p in preds if p["f3_triage"].startswith("紅燈"))
    rescued_n = sum(1 for p in preds if p["fairness_rescued"])
    if not is_default_sim:
        st.caption(f"⚙️ 目前壓力測試參數：高齡公平門檻 `τ_old = {tau_old_pct:.2f}%` ｜ 紅燈攔截倍率 `{red_mult:.1f}x`")

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card("審核總筆數", f"{total_n} 筆", "已完成全自動分流", tone="neutral")
    with k2:
        render_kpi_card("綠燈自動通過（F3）", f"{green_f3} 筆", f"佔整體 {green_f3 / total_n:.1%}", tone="teal")
    with k3:
        render_kpi_card("黃燈覆核／紅燈攔截", f"{yellow_f3} / {red_f3} 筆", "需驗證或即時阻斷", tone="amber")
    with k4:
        render_kpi_card("🛡️ F3 平反高齡誤擋", f"{rescued_n} 筆", "傳統誤殺→公平放行", tone="teal")

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    triage_levels = ["綠燈-自動通過", "黃燈-OTP/KYC覆核", "紅燈-即時攔截"]
    chart_rows = []
    for lvl in triage_levels:
        chart_rows.append({"分流層級": lvl, "策略": "傳統單一門檻 (F1)", "筆數": sum(1 for p in preds if p["f1_triage"] == lvl)})
        chart_rows.append({"分流層級": lvl, "策略": "本系統公平校準 (F3)", "筆數": sum(1 for p in preds if p["f3_triage"] == lvl)})
    st.markdown('<div class="chart-heading">📊 傳統門檻 (F1) vs. 公平校準 (F3) 批次分流筆數對比</div>', unsafe_allow_html=True)
    fig_b = px.bar(
        pd.DataFrame(chart_rows),
        x="分流層級",
        y="筆數",
        color="策略",
        barmode="group",
        text_auto=True,
        color_discrete_map={"傳統單一門檻 (F1)": "#94A3B8", "本系統公平校準 (F3)": tokens["primary"]},
        template=tokens["plotly_template"],
    )
    fig_b.update_traces(textfont=dict(color=tokens["text"], size=12))
    apply_plotly_glass_layout(
        fig_b,
        tokens,
        height=300,
        margin=dict(l=16, r=16, t=42, b=36),
        horizontal_legend=True,
        legend_y=1.06,
        x_grid=False,
        y_grid=True,
    )
    render_plotly(fig_b)

    out_rows = []
    for i, pred in enumerate(preds):
        raw = batch_df.iloc[i]
        out_rows.append(
            {
                "編號": _short_case_id(raw.get("case_id", f"ROW_{i+1:03d}")),
                "年齡": int(float(raw.get("customer_age", 0))),
                "居住分類": str(raw.get("housing_status", "")),
                "風險機率": round(pred["fraud_prob"], 4),
                "傳統分流 (F1)": pred["f1_triage"],
                "公平分流 (F3)": pred["f3_triage"],
                "高齡平反": "🛡️ 是" if pred["fairness_rescued"] else "—",
                "補齊缺漏數": len(pred["hidden_missing_detected"]),
                "命中規則數": len(pred["triggered_rules"]),
            }
        )
    out_df = pd.DataFrame(out_rows)
    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    render_glass_table(out_df, tokens)

    csv_bytes = out_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="⬇️ 匯出批次審核結果 CSV",
        data=csv_bytes,
        file_name="baf_batch_audit_result.csv",
        mime="text/csv",
    )


def render_fairness_tab(summary: dict, tokens: dict) -> None:
    st.subheader("⚖️ 公平性檢測：為什麼不能只「刪除年齡欄位」就以為公平？")
    base_f = summary["stage4_fairness_base"]
    var2_f = summary["stage4_fairness_variant_ii"]

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            "正常分布：高齡正常戶誤擋率",
            f"{base_f['F3']['fpr_old']:.2%}",
            f"由 {base_f['F1']['fpr_old']:.2%} 降至 {base_f['F3']['fpr_old']:.2%} (-55%)",
            tone="teal",
        )
    with k2:
        render_kpi_card(
            "正常分布：族群公平指數",
            f"{base_f['F3']['predictive_equality_ratio']:.4f}",
            f"由 {base_f['F1']['predictive_equality_ratio']:.4f} 躍升（滿分 1.0）",
            tone="teal",
        )
    with k3:
        render_kpi_card(
            "極端偏見測試：高齡誤擋率",
            f"{var2_f['F3']['fpr_old']:.2%}",
            f"由 {var2_f['F1']['fpr_old']:.2%} 降至 {var2_f['F3']['fpr_old']:.2%}",
            tone="teal",
        )
    with k4:
        render_kpi_card(
            "極端偏見測試：公平指數",
            f"{var2_f['F3']['predictive_equality_ratio']:.4f}",
            f"由 {var2_f['F1']['predictive_equality_ratio']:.4f} 躍升（滿分 1.0）",
            tone="teal",
        )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    render_glass_notice(
        "💡 白話導讀：為什麼 F3 公平門檻能救回長輩？（怎麼看下面兩張圖）",
        (
            "<b>原本問題</b>：全齡共用同一條及格線（F1），就像拿同一套網購標準檢視生活習慣不同的長輩，導致 50 歲以上正常人誤擋率高達 <b>10.81%</b>（左圖紅柱遠高於銀行 5% 上限虛線）；而且就算只刪除年齡欄位（F2），AI 還是能從右圖這 6 項代理特徵偷猜出年齡。<br>"
            "<b>本系統解法</b>：透過<b>後處理分群門檻最佳化 (Predictive Equality)</b>，讓未滿 50 歲與 50 歲以上各自對齊 5% 誤擋紅線，長輩誤殺立刻腰斬至 <b>4.82%</b>（公平指數躍升至 <b>0.9681</b>），且不犧牲抓詐能力。"
        ),
        "info",
        tokens,
    )
    c_left, c_right = st.columns(2, gap="medium")
    with c_left:
        st.markdown('<div class="chart-heading">📊 正常申請人誤擋率 (%) 對比（虛線為銀行上限 5%）</div>', unsafe_allow_html=True)
        rows = []
        for ds_name, fobj in [("正常分布環境 (Base)", base_f), ("極端偏見環境 (Variant II)", var2_f)]:
            for key, label in [("F1", "F1 傳統"), ("F2", "F2 刪齡"), ("F3", "F3 本系統")]:
                rows.append({"環境": ds_name, "審核策略": label, "年齡組": "50 歲以下", "誤擋率 (%)": fobj[key]["fpr_young"] * 100})
                rows.append({"環境": ds_name, "審核策略": label, "年齡組": "50 歲以上", "誤擋率 (%)": fobj[key]["fpr_old"] * 100})
        df_fpr = pd.DataFrame(rows)
        fig = px.bar(
            df_fpr,
            x="審核策略",
            y="誤擋率 (%)",
            color="年齡組",
            barmode="group",
            facet_col="環境",
            color_discrete_map={"50 歲以下": tokens["primary"], "50 歲以上": tokens["red"]},
            template=tokens["plotly_template"],
        )
        fig.add_hline(y=5.0, line_dash="dash", line_color=tokens["text_muted"])
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1], font=dict(color=tokens["text"], size=13)))
        fig.update_xaxes(tickangle=0)
        apply_plotly_glass_layout(
            fig,
            tokens,
            height=385,
            margin=dict(l=18, r=14, t=72, b=42),
            horizontal_legend=True,
            legend_y=1.14,
            x_grid=False,
            y_grid=True,
            keep_annotation_colors=True,
        )
        render_plotly(fig)

    with c_right:
        st.markdown('<div class="chart-heading">🔍 間接洩漏年齡的代理特徵 Top 6（刪年齡仍猜得到）</div>', unsafe_allow_html=True)
        proxy_df = pd.DataFrame(base_f["proxy_top6"]).copy()
        proxy_df["feature_zh"] = proxy_df["feature"].map(lambda c: PROXY_SHORT_ZH.get(c, FEATURE_ZH_MAP.get(c, c)))
        proxy_df = proxy_df.sort_values("corr_with_age50", key=abs, ascending=True)
        proxy_df["corr_lbl"] = proxy_df["corr_with_age50"].map(lambda v: f"{v:+.2f}")
        fig_p = px.bar(
            proxy_df,
            x="corr_with_age50",
            y="feature_zh",
            orientation="h",
            text="corr_lbl",
            labels={"corr_with_age50": "與「50 歲以上」的關聯強度", "feature_zh": ""},
            color="corr_with_age50",
            color_continuous_scale="RdBu_r",
            template=tokens["plotly_template"],
        )
        fig_p.add_vline(x=0.0, line_color=tokens["text_muted"], line_width=1.4)
        fig_p.update_traces(
            textposition="outside",
            textfont=dict(color=tokens["text"], size=12),
            cliponaxis=False,
        )
        fig_p.update_xaxes(range=[-0.86, 0.68])
        fig_p.update_yaxes(ticklabelstandoff=8, automargin=True)
        apply_plotly_glass_layout(
            fig_p,
            tokens,
            height=385,
            margin=dict(l=14, r=28, t=28, b=42),
            x_grid=True,
            y_grid=False,
        )
        render_plotly(fig_p)

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    st.markdown("#### ⚖️ 公平性代價透明驗證：放寬高齡門檻（4.20% → 8.61%）會不會放走真詐騙？")
    tradeoff_rows = []
    for key, label in [
        ("F1", "傳統單一門檻 (F1)"),
        ("F2", "天真去敏基準 (F2)"),
        ("F3", "分群公平門檻 (F3)"),
    ]:
        f_item = base_f[key]
        g_old = f_item["groups"][">=50歲"]
        g_yng = f_item["groups"]["<50歲"]
        tradeoff_rows.append(
            {
                "審核策略": label,
                "整體抓詐率 (Recall)": f"{f_item['overall_recall']:.2%}",
                "50歲以上誤擋率 (FPR)": f"{g_old['fpr']:.2%}",
                "50歲以上精確率 (Precision)": f"{g_old['precision']:.2%}",
                "50歲以下抓詐率 (Recall)": f"{g_yng['recall']:.2%}",
                "族群公平指數 (PE Ratio)": f"{f_item['predictive_equality_ratio']:.4f}",
            }
        )
    render_glass_table(pd.DataFrame(tradeoff_rows), tokens)
    render_glass_notice(
        "💡 結論：沒放水真詐騙，反而攔得更準",
        (
            f"相較傳統單一門檻 (F1)，本系統 F3 讓整體抓詐率幾乎持平（<b>{base_f['F1']['overall_recall']:.2%} → {base_f['F3']['overall_recall']:.2%}</b>，僅微幅變動 0.70 個百分點），"
            f"同時大幅去除高齡誤殺雜訊，使 50 歲以上精確率由 <b>{base_f['F1']['groups']['>=50歲']['precision']:.2%}</b> 躍升至 <b>{base_f['F3']['groups']['>=50歲']['precision']:.2%}</b>，"
            f"並將高齡正常戶誤擋率砍半（<b>{base_f['F1']['fpr_old']:.2%} → {base_f['F3']['fpr_old']:.2%}</b>）。"
        ),
        "success",
        tokens,
    )

    with st.expander("查看原始高解析度公平性審計圖表 (Plot 09 & Plot 10)"):
        p1, p2 = st.columns(2)
        with p1:
            show_figure("09_fairness_audit_base.png", "Plot 09: 正常分布環境公平性審計結果")
        with p2:
            show_figure("10_variant2_stress_test.png", "Plot 10: 極端偏見環境壓力測試")


def render_architecture_tab(summary: dict, tokens: dict) -> None:
    st.subheader("🧬 演算法架構設計與 200 萬筆實測對照基準")
    sub0, sub1, sub2, sub3 = st.tabs(
        [
            "0. 核心演算法與架構",
            "1. 資料防呆與防洩漏",
            "2. 五大模型與分流實測",
            "3. 可解釋性與白箱規則",
        ]
    )

    with sub0:
        a1, a2, a3, a4 = st.columns(4, gap="medium")
        with a1:
            render_kpi_card("實測資料規模", "200 萬筆", "Base + Variant II 跨月驗證", tone="neutral")
        with a2:
            render_kpi_card("推論特徵維度", "68 維串聯", "清洗編碼 + K-Means 幾何距離", tone="teal")
        with a3:
            render_kpi_card("模型檔案體積", "0.36 MB", "完全離線推論・零外部 API", tone="teal")
        with a4:
            render_kpi_card("單筆即時延遲", "~45 ms", "含分流計算與 15 項局部歸因", tone="neutral")

        st.markdown(
            """
            <div class="algo-flow">
                <div class="algo-stage">
                    <div class="algo-stage-num">Stage 0・防污染時序前處理</div>
                    <div class="algo-stage-title">隱性缺值辨識 × 嚴格時序切分</div>
                    <div class="algo-stage-desc">精準識別 <code>-1</code> 與負餘額為「未填寫」並保留合法負值（信用分／速率），依月份切分訓練、校準與盲測。</div>
                    <div class="algo-stage-io">30 raw cols → 56 clean dims</div>
                </div>
                <div class="algo-stage">
                    <div class="algo-stage-num">Stage 1・非監督幾何偵測</div>
                    <div class="algo-stage-title">正常流形 K-Means 異常距離</div>
                    <div class="algo-stage-desc">僅使用訓練期「正常開戶樣本 (y=0)」建立 K=5 正常行為群心，計算新申請與最近正常群心的歐氏偏離度。</div>
                    <div class="algo-stage-io">61 dims → +7 anomaly dims (68D)</div>
                </div>
                <div class="algo-stage">
                    <div class="algo-stage-num">Stage 2・監督式核心分類</div>
                    <div class="algo-stage-title">HistGBM 梯度提升與三層分流</div>
                    <div class="algo-stage-desc">以 255-bin 直方圖 GBDT 優化高不平衡機率預測，於 FPR ≤ 5% 銀行上限下輸出綠／黃／紅三層決策。</div>
                    <div class="algo-stage-io">ROC-AUC 0.8943｜Recall 55.53%</div>
                </div>
                <div class="algo-stage">
                    <div class="algo-stage-num">Stage 3–4・公平性 × 雙軌可解釋</div>
                    <div class="algo-stage-title">分群預測均等校準 × 白箱規則</div>
                    <div class="algo-stage-desc">於 Month 6 獨立校準 <code>&lt;50</code> 與 <code>≥50</code> 歲門檻解決代理偏見，並以局部遮蔽歸因＋Apriori 規則解釋原因。</div>
                    <div class="algo-stage-io">高齡誤擋 10.81%→4.82% (PE 0.968)</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m_left, m_right = st.columns(2, gap="medium")
        with m_left:
            st.markdown(
                f"""
                <div class="algo-card">
                    <div class="algo-card-title">📐 Stage 0–1：防污染清洗與正常流形異常距離</div>
                    <div class="algo-formula">
                        x_clean = NaN if (c ∈ S_sentinel and x &lt; 0) else x<br>
                        d_min(x) = min_{{k=1..5}} || z(x) - μ_k ||_2 ,  μ_k ∈ KMeans(D_train | y=0)
                    </div>
                    <div style="font-size:0.87rem; color:{tokens['text_muted']}; line-height:1.58;">
                        • <b>Sentinel Isolation</b>：區分「未填寫哨兵碼 (<code class="mono">-1</code>)」與正常負值 (<code class="mono">credit_risk_score</code>、<code class="mono">velocity_*</code>)，先建立 <code class="mono">_is_missing</code> 旗標再由訓練集中位數安全補值。<br>
                        • <b>Strict Temporal Split</b>：所有統計量與群心皆只從 <b>Month 0–5</b> 學習，於 <b>Month 6</b> 校準，並於未曾見過的 <b>Month 7</b> 進行真實盲測。
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m_right:
            st.markdown(
                f"""
                <div class="algo-card">
                    <div class="algo-card-title">⚖️ Stage 2–4：分群預測均等校準與雙軌可解釋推論</div>
                    <div class="algo-formula">
                        τ_g* = inf {{ τ ∈ (0,1) : FPR_M6(τ | G=g) ≤ 0.05 }}<br>
                        PE_Ratio = min(FPR_&lt;50, FPR_≥50) / max(FPR_&lt;50, FPR_≥50) = 0.9681
                    </div>
                    <div style="font-size:0.87rem; color:{tokens['text_muted']}; line-height:1.58;">
                        • <b>為何不直接刪年齡欄位？</b> 刪除年齡（F2）仍會透過關聯代理特徵推測年齡，導致高齡誤擋率仍高達 <b>8.73%</b>；採驗證集後處理分群校準（<code class="mono">τ_&lt;50=3.16%</code>、<code class="mono">τ_≥50=8.61%</code>）可將 PE Ratio 推升至 <b>0.9681</b>（極端偏見環境 <b>0.9912</b>）。<br>
                        • <b>Dual XAI</b>：單筆以批量局部遮蔽 <code class="mono">Δ_j(x) = P(x) - P(x_{{-j}})</code> 計算特徵推動力，並結合訓練集挖掘之 Apriori 複合規則（Lift 最高 6.14 倍）。
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        render_glass_notice(
            "💡 白話導讀：這張手肘曲線怎麼看？為什麼偏偏選 K = 5？",
            (
                "我們只讓 AI 記住「正常開戶長什麼樣子」並自動分群：分太少群會太粗略、分太多群又太瑣碎；從曲線來看，在 <b>K = 5</b> 處剛好出現「<b>手肘轉折點 (Elbow Point)</b>」——再往後增加群數，誤差下降幅度已明顯趨緩。因此選定 <b>Normal-Only K-Means (K=5)</b>，新申請人距離這 5 個正常群心越遠 (<code class='mono'>d_min</code> 越大)，代表行為越反常。"
            ),
            "info",
            tokens,
        )
        st.markdown('<div class="chart-heading">📐 Stage 1 正常行為流形 K-Means 群數選擇手肘曲線（WCSS vs. K）</div>', unsafe_allow_html=True)
        wcss_dict = summary["stage1_kmeans"]["wcss_by_k"]
        wcss_df = pd.DataFrame(
            [{"K": int(k), "WCSS": float(v), "狀態": "最佳群數 K=5（手肘轉折）" if int(k) == 5 else "候選群數"} for k, v in wcss_dict.items()]
        ).sort_values("K")
        fig_elbow = go.Figure()
        fig_elbow.add_trace(
            go.Scatter(
                x=wcss_df["K"],
                y=wcss_df["WCSS"],
                mode="lines+markers",
                line=dict(color=tokens["primary"], width=2.5),
                marker=dict(
                    size=[14 if k == 5 else 8 for k in wcss_df["K"]],
                    color=[tokens["red"] if k == 5 else tokens["primary"] for k in wcss_df["K"]],
                    line=dict(color=tokens["marker_ring"], width=2),
                ),
                hovertemplate="群數 K=%{x}<br>群內誤差平方和 WCSS=%{y:,.0f}<extra></extra>",
                showlegend=False,
            )
        )
        wcss_k5 = float(wcss_dict["5"])
        fig_elbow.add_annotation(
            x=5,
            y=wcss_k5,
            text="<b>最佳手肘點 K = 5</b>",
            showarrow=True,
            arrowhead=2,
            ax=42,
            ay=-30,
            bgcolor=tokens["primary"],
            bordercolor=tokens["primary"],
            borderpad=5,
            font=dict(size=12, color="#FFFFFF"),
        )
        fig_elbow.update_layout(
            xaxis=dict(title="分群數量 K", dtick=1),
            yaxis=dict(title="群內誤差平方和 (WCSS)", automargin=True),
        )
        apply_plotly_glass_layout(
            fig_elbow,
            tokens,
            height=290,
            margin=dict(l=18, r=18, t=22, b=42),
            showlegend=False,
            x_grid=True,
            y_grid=True,
            keep_annotation_colors=True,
        )
        render_plotly(fig_elbow)

    with sub1:
        st.markdown("#### 1. 未修補「未填寫欄位 (-1 / 負值)」前的統計失真幅度")
        render_glass_notice(
            "💡 白話導讀：為什麼第一步要先修補缺漏值 (-1)？",
            (
                "銀行表單裡沒填的欄位常被系統記成 <code class='mono'>-1</code> 或負數；如果直接拿去算平均，會把原本「平均住了 5 年」拉低成「1 年多」（如下圖平均數失真高達 <b>-76.32%</b>），讓 AI 從起點就學歪。透過 <b>哨兵值隔離 ＋ 僅訓練集管線 (Train-Only ColumnTransformer)</b>，同時保留合法負值（如信用分）並杜絕未來資訊洩漏。"
            ),
            "info",
            tokens,
        )
        st.markdown('<div class="chart-heading">🧹 隱性缺值 (-1 / 負數) 造成的平均數低估失真幅度 (%)</div>', unsafe_allow_html=True)
        contam_raw = pd.DataFrame(summary["stage0_contamination"]).copy()
        contam_plot = contam_raw[contam_raw["mean_distortion_pct"].abs() > 0.01].copy()
        contam_plot["feature_zh"] = contam_plot["column"].map(lambda c: PROXY_SHORT_ZH.get(c, FEATURE_ZH_MAP.get(c, c)))
        contam_plot = contam_plot.sort_values("mean_distortion_pct", ascending=True)
        contam_plot["lbl"] = contam_plot["mean_distortion_pct"].map(lambda v: f"{v:.2f}%")
        fig_distort = px.bar(
            contam_plot,
            x="mean_distortion_pct",
            y="feature_zh",
            orientation="h",
            text="lbl",
            labels={"mean_distortion_pct": "平均數失真百分比 (%)", "feature_zh": ""},
            color_discrete_sequence=[tokens["red"]],
            template=tokens["plotly_template"],
        )
        fig_distort.update_traces(textposition="outside", textfont=dict(color=tokens["text"], size=12), cliponaxis=False)
        fig_distort.update_xaxes(range=[-98, 10])
        fig_distort.update_yaxes(automargin=True)
        apply_plotly_glass_layout(fig_distort, tokens, height=270, margin=dict(l=14, r=24, t=20, b=40), showlegend=False, x_grid=True, y_grid=False)
        render_plotly(fig_distort)

        contam_df = contam_raw.copy()
        contam_df["column"] = contam_df["column"].map(lambda c: FEATURE_ZH_MAP.get(c, c))
        contam_df.columns = ["欄位名稱", "未填寫比例", "修正前平均", "修正後真實平均", "修正前中位數", "修正後中位數", "平均數失真 (%)"]
        render_glass_table(contam_df.round(4), tokens)

        st.markdown("#### 2. 對照實驗：未防呆 vs. 時間洩漏 vs. 嚴格防洩漏時序管線")
        abl1_df = pd.DataFrame(summary["ablation1_contamination_leakage"]).rename(
            columns={
                "roc_auc": "ROC-AUC",
                "pr_auc": "PR-AUC",
                "recall_at_5fpr": "5%誤擋下抓詐率",
                "actual_fpr": "實測誤擋率",
                "precision": "精確率",
                "f1": "F1分數",
                "accuracy": "準確率",
                "threshold": "決策門檻",
            }
        )
        render_glass_table(abl1_df.round(4), tokens)

        with st.expander("查看原始分析圖表 (Plot 01 - 03)"):
            show_figure("01_eda_contamination_and_drift.png", "Plot 01: 隱性缺值污染與各月份趨勢")
            show_figure("02_correlation_heatmap.png", "Plot 02: 特徵關聯性熱圖")
            show_figure("03_contamination_leakage_ablation.png", "Plot 03: 資料防呆與防洩漏消融對比")

    with sub2:
        st.markdown("#### 1. 五種 AI 模型盲測表現比較（在誤擋率 ≤ 5% 條件下的詐騙攔獲率）")
        render_glass_notice(
            "💡 白話導讀：為什麼最後選 HistGBM？為什麼先把誤擋鎖定在 5%？",
            (
                "如果把防詐警戒線拉太高，雖能攔到更多詐騙，卻會擋掉一大堆好人、讓客服電話被打爆。銀行實務會先訂出一條「<b>正常人誤擋率最多 5%</b>」的紅線，再把五大模型放在完全沒見過的最新月份盲測（<b>Month 6 校準 → Month 7 盲測＋滾動時序驗證</b>）——結果 <b>HistGBM</b> 在這條紅線下抓詐率最高（<b>55.53%</b>）、體積只有 <b>0.36 MB</b>，且單筆試算只需約 <b>45 ms</b>。"
            ),
            "info",
            tokens,
        )
        st.markdown('<div class="chart-heading">🏆 模擬上線新案件的詐騙攔獲率比較（HistGBM 表現最佳）</div>', unsafe_allow_html=True)
        m_df = pd.DataFrame(summary["stage2_models_m7_test"]).drop(columns=["cm"], errors="ignore")
        fig_m = px.bar(
            m_df.sort_values("recall_at_5fpr", ascending=True),
            x="recall_at_5fpr",
            y="model",
            orientation="h",
            text_auto=".4f",
            labels={"recall_at_5fpr": "5% 誤擋率下詐騙攔獲率", "model": "", "roc_auc": "ROC-AUC"},
            color="roc_auc",
            color_continuous_scale=[[0.0, "#60A5FA"], [0.5, "#2563EB"], [1.0, "#1E40AF"]],
            template=tokens["plotly_template"],
        )
        fig_m.update_traces(
            textposition="outside",
            textfont=dict(color=tokens["text"], size=12),
            cliponaxis=False,
        )
        fig_m.update_xaxes(range=[0.0, 0.68])
        fig_m.update_yaxes(automargin=True)
        apply_plotly_glass_layout(
            fig_m,
            tokens,
            height=320,
            margin=dict(l=16, r=32, t=22, b=40),
            x_grid=True,
            y_grid=False,
        )
        render_plotly(fig_m)

        cm_col, cv_col = st.columns(2, gap="medium")
        with cm_col:
            st.markdown('<div class="chart-heading">🧮 HistGBM Month 7 盲測混淆矩陣 (N=96,843)</div>', unsafe_allow_html=True)
            st.caption("💡 TN=正常放行、FP=誤擋好人、FN=漏網詐騙、TP=成功抓詐；右上角 FP 壓在 4.52% 以內，右下角 TP 攔獲 793 筆真詐騙。")
            hist_rec = next((r for r in summary["stage2_models_m7_test"] if "HistGBM" in r["model"]), summary["stage2_models_m7_test"][0])
            cm = hist_rec["cm"]
            z_vals = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
            text_vals = [
                [f"<b>TN (正常放行)</b><br>{cm['tn']:,}", f"<b>FP (正常誤擋)</b><br>{cm['fp']:,}"],
                [f"<b>FN (詐騙漏網)</b><br>{cm['fn']:,}", f"<b>TP (成功抓詐)</b><br>{cm['tp']:,}"],
            ]
            fig_cm = go.Figure(
                go.Heatmap(
                    z=[[0.15, 0.42], [0.28, 0.92]],
                    x=["預測：放行 (0)", "預測：攔截 (1)"],
                    y=["真實正常 (0)", "真實詐騙 (1)"],
                    text=text_vals,
                    texttemplate="%{text}",
                    textfont=dict(size=13, color="#FFFFFF" if tokens["is_dark"] else "#0F172A"),
                    colorscale=[[0.0, "#DBEAFE"], [0.5, "#60A5FA"], [1.0, "#2563EB"]] if not tokens["is_dark"] else [[0.0, "#1E293B"], [0.5, "#1D4ED8"], [1.0, "#2563EB"]],
                    showscale=False,
                    customdata=z_vals,
                    hovertemplate="%{y} / %{x}<br>案件數: %{customdata:,}<extra></extra>",
                )
            )
            fig_cm.update_yaxes(autorange="reversed", automargin=True)
            apply_plotly_glass_layout(fig_cm, tokens, height=300, margin=dict(l=16, r=16, t=20, b=36), showlegend=False, x_grid=False, y_grid=False)
            render_plotly(fig_cm)

        with cv_col:
            st.markdown('<div class="chart-heading">📈 跨月份滾動時序驗證 (Rolling Temporal CV) 抓詐穩定度</div>', unsafe_allow_html=True)
            tcv_df = pd.DataFrame(summary["stage2_temporal_cv"]).copy()
            tcv_df["model_lbl"] = tcv_df["model"].map(lambda m: "HistGBM (本系統)" if "HistGBM" in m else "邏輯迴歸 (Baseline)")
            fig_tcv = px.line(
                tcv_df,
                x="fold",
                y="recall_at_5fpr",
                color="model_lbl",
                markers=True,
                text=tcv_df["recall_at_5fpr"].map(lambda v: f"{v:.1%}"),
                labels={"fold": "時序滾動視窗", "recall_at_5fpr": "5% 誤擋下抓詐率", "model_lbl": "模型"},
                color_discrete_map={"HistGBM (本系統)": tokens["primary"], "邏輯迴歸 (Baseline)": "#94A3B8"},
                template=tokens["plotly_template"],
            )
            fig_tcv.update_traces(textposition="top center", textfont=dict(color=tokens["text"], size=11), line=dict(width=2.8), marker=dict(size=9))
            fig_tcv.update_yaxes(range=[0.48, 0.60], tickformat=".0%", automargin=True)
            apply_plotly_glass_layout(fig_tcv, tokens, height=300, margin=dict(l=16, r=16, t=44, b=36), horizontal_legend=True, legend_y=1.06, x_grid=True, y_grid=True)
            render_plotly(fig_tcv)

        m_df_disp = m_df.rename(
            columns={
                "model": "模型",
                "roc_auc": "ROC-AUC",
                "pr_auc": "PR-AUC",
                "recall_at_5fpr": "5%誤擋下抓詐率",
                "actual_test_fpr": "實測誤擋率",
                "precision": "精確率",
                "f1": "F1分數",
                "accuracy": "準確率",
                "threshold": "決策門檻",
                "train_sec": "訓練秒數",
            }
        )
        render_glass_table(m_df_disp.round(4), tokens)

        st.markdown("#### 2. 特徵組合逐步比較實驗")
        abl2_df = pd.DataFrame(summary["ablation2_chaining"]).drop(columns=["cm"], errors="ignore").rename(
            columns={
                "model": "特徵階段",
                "roc_auc": "ROC-AUC",
                "pr_auc": "PR-AUC",
                "recall_at_5fpr": "5%誤擋下抓詐率",
                "actual_test_fpr": "實測誤擋率",
                "precision": "精確率",
                "f1": "F1分數",
                "accuracy": "準確率",
                "threshold": "決策門檻",
                "n_features": "特徵維度",
            }
        )
        render_glass_table(abl2_df.round(4), tokens)

        st.markdown("#### 3. 實務綠／黃／紅三層風險分流成效")
        tri_df = pd.DataFrame(summary["stage2_triage_m7"])
        render_glass_table(tri_df.round(4), tokens)

        with st.expander("查看模型實測原始圖表 (Plot 04 - 07)"):
            show_figure("04_pca_vs_tsne_exploration.png", "Plot 04: 特徵降維分布探索")
            show_figure("05_kmeans_elbow_and_anomaly_dist.png", "Plot 05: 正常行為分群與異常距離分布")
            show_figure("06_model_comparison_roc_pr.png", "Plot 06: 五大模型 ROC 放大比較")
            show_figure("07_ablation_and_confusion_triage.png", "Plot 07: 特徵消融、混淆矩陣與三層分流")

    with sub3:
        render_glass_notice(
            "💡 白話導讀：這兩張表在看什麼？（單項影響力 vs. 複合詐騙組合）",
            (
                "<b>左表（Permutation Importance）</b>：逐一隨機打亂單一欄位的數值，觀察模型整體準確度掉多少——掉得越多代表該欄位對防詐越關鍵。<br>"
                "<b>右表（Apriori 複合規則）</b>：揪出「單獨看還好、但同時發生就極度可疑」的組合，<b>風險倍率 (Lift)</b> 代表同時符合這組條件時，詐騙機率是一般人的幾倍（最高達 <b>6.14 倍</b>）。"
            ),
            "info",
            tokens,
        )
        st.markdown('<div class="chart-heading">🔍 全系統 Permutation Importance 關鍵防詐特徵 Top 12</div>', unsafe_allow_html=True)
        imp_raw = pd.DataFrame(summary["stage3_top12_permutation_importance"]).copy()
        imp_raw["feature_zh"] = imp_raw["feature"].map(lambda c: FEATURE_ZH_MAP.get(c, c))
        imp_plot = imp_raw.sort_values("importance_mean", ascending=True).copy()
        imp_plot["lbl"] = imp_plot["importance_mean"].map(lambda v: f"{v:.4f}")
        fig_imp = px.bar(
            imp_plot,
            x="importance_mean",
            y="feature_zh",
            orientation="h",
            text="lbl",
            labels={"importance_mean": "排列打亂後 ROC-AUC 下降量（越高越重要）", "feature_zh": ""},
            color_discrete_sequence=[tokens["primary"]],
            template=tokens["plotly_template"],
        )
        fig_imp.update_traces(textposition="outside", textfont=dict(color=tokens["text"], size=11), cliponaxis=False)
        fig_imp.update_xaxes(range=[0.0, float(imp_plot["importance_mean"].max()) * 1.24])
        fig_imp.update_yaxes(automargin=True)
        apply_plotly_glass_layout(fig_imp, tokens, height=345, margin=dict(l=14, r=32, t=18, b=40), showlegend=False, x_grid=True, y_grid=False)
        render_plotly(fig_imp)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### 影響判斷最關鍵的 12 項特徵")
            imp_df = imp_raw[["feature_zh", "importance_mean", "importance_std"]].copy()
            imp_df.columns = ["關鍵特徵", "重要度平均下降", "標準差"]
            render_glass_table(imp_df.round(5), tokens)
        with c2:
            st.markdown("#### 10 條最常見的高風險複合行為規則")
            apr_df = pd.DataFrame(summary["stage3_top10_apriori_rules"]).copy()
            apr_df.columns = ["高風險行為組合", "出現比例", "命中率", "風險倍率 (Lift)"]
            render_glass_table(apr_df.round(4), tokens)
        with st.expander("查看可解釋性原始圖表 (Plot 08)"):
            show_figure("08_interpretability_importance_apriori.png", "Plot 08: 關鍵特徵重要度與複合詐騙規則")


def render_verification_tab(engine: BAFInferenceEngine | None, cases_df: pd.DataFrame | None, tokens: dict) -> None:
    st.subheader("✅ 測試案例驗收總覽與本機驗證指令")
    st.markdown("#### 1. 命令列一鍵自動驗證指令")
    st.code("python verify_cases.py", language="bash")

    st.markdown("#### 2. 上線實測新案件批次驗收（輸入 → 預期 → 實際）")
    st.caption("💡 欄位讀法：「攔／放」依序代表「傳統單一門檻 (F1) ／ 本系統公平門檻 (F3)」的判定，例如「攔/放」代表傳統會誤殺、本系統成功平反放行。")
    if engine is not None and cases_df is not None and not cases_df.empty:
        preds = engine.predict_batch(cases_df)
        records = []
        for i, pred in enumerate(preds):
            raw = cases_df.iloc[i]
            exp_f1 = bool(raw.get("expected_f1_flag"))
            exp_f3 = bool(raw.get("expected_f3_flag"))
            exp_tri = str(raw.get("expected_triage_f3", ""))
            ok = (
                pred["f1_flagged"] == exp_f1
                and pred["f3_flagged"] == exp_f3
                and (not exp_tri or pred["f3_triage"] == exp_tri)
            )
            records.append(
                {
                    "案例編號": _short_case_id(raw.get("case_id")),
                    "案例說明": raw.get("case_title"),
                    "年齡": int(float(raw.get("customer_age", 0))),
                    "真實": "詐騙(1)" if int(raw.get("true_fraud_bool", 0)) == 1 else "正常(0)",
                    "機率": round(pred["fraud_prob"], 4),
                    "預期 (F1/F3)": f"{'攔' if exp_f1 else '放'}/{'攔' if exp_f3 else '放'} ({exp_tri})",
                    "實際 (F1/F3)": f"{'攔' if pred['f1_flagged'] else '放'}/{'攔' if pred['f3_flagged'] else '放'} ({pred['f3_triage']})",
                    "驗收": "✅ PASS" if ok else "❌ FAIL",
                }
            )
        verify_df = pd.DataFrame(records)
        render_glass_table(
            verify_df,
            tokens,
            col_widths={
                "案例編號": "82px",
                "年齡": "48px",
                "真實": "68px",
                "機率": "66px",
                "驗收": "88px",
            },
        )
    else:
        render_glass_notice(
            "尚未載入模型與驗收資料",
            "放入 <code class='mono'>artifacts/baf_model_bundle.joblib</code> 與 <code class='mono'>artifacts/sample_test_cases.csv</code> 後，此處將自動顯示完整批次驗收表。",
            "info",
            tokens,
        )

    st.markdown("#### 3. 系統設計重點與實測指標對應表")
    rubric = pd.DataFrame(
        [
            {"項目": "日常生活痛點與價值", "系統實證內容": "解決金融數位開戶防詐與高齡族群遭演算法誤擋的金融平權痛點"},
            {"項目": "穩定執行與可靠度", "系統實證內容": "完全離線確定性推論、無外部 API 斷線風險、提供網頁試算與 CLI 驗證"},
            {"項目": "基準對照與成效驗證", "系統實證內容": "具備 4 組對照基準（資料清洗、5 大模型、特徵消融、極端偏見測試）與 6 筆實測案例"},
            {"項目": "操作示範與易用性", "系統實證內容": "一鍵切換情境、單筆即時原因歸因拆解、批次審核匯出與完整快速啟動文件"},
            {"項目": "負責任 AI 與公平性", "系統實證內容": "實證間接代理偏見並透過分群校準將高齡誤擋率由 10.81% 降至 4.82% (公平指數 0.9681)"},
            {"項目": "模型架構與可解釋性", "系統實證內容": "資料防污染管線 + K-Means 異常偏離度 + HistGBM 三層分流 + 單筆局部歸因與白箱規則"},
        ]
    )
    render_glass_table(rubric, tokens, col_widths={"項目": "200px"})


def main() -> None:
    if "dark_mode" not in st.session_state:
        st.session_state["dark_mode"] = False

    is_dark_cur = bool(st.session_state["dark_mode"])
    top_l, btn_theme = st.columns([4.15, 1.15], vertical_alignment="center")
    with top_l:
        st.caption("🛡️ 國立臺北教育大學 AI 競賽｜AI 程式設計組（200 萬筆實證防詐與公平性系統）")
    with btn_theme:
        if st.button(
            "☀️ 切換淺色模式" if is_dark_cur else "🌙 切換深色模式",
            type="primary" if is_dark_cur else "secondary",
            width="stretch",
            key="theme_toggle_btn",
        ):
            st.session_state["dark_mode"] = not is_dark_cur
            st.rerun()

    tokens = get_theme_tokens(is_dark=bool(st.session_state["dark_mode"]))
    inject_custom_css(tokens)

    st.markdown(
        f"""
        <div class="hero-banner">
            <span class="hero-badge" style="color:{tokens['hero_badge_text']} !important;">國立臺北教育大學 AI 競賽｜AI 程式設計組參賽系統</span>
            <div class="hero-title" style="color:{tokens['hero_title']} !important;">🛡️ 打詐不誤殺：線上開戶風險分流與公平性審計系統</div>
            <p class="hero-sub" style="color:{tokens['hero_sub']} !important;">
                以 200 萬筆銀行開戶模擬資料實測打造：先自動辨識未填寫欄位並防止資料污染，再結合行為偏離偵測與綠／黃／紅三層風險分流，同時透過依年齡層校正的公平門檻，把 50 歲以上正常長輩的誤擋率由 10.81% 大幅降至 4.82%。
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    summary = load_summary()
    engine = load_engine()
    cases_df = load_cases()

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "🛡️ 單筆即時試算",
            "📂 批次審核模擬",
            "⚖️ 公平性檢測",
            "🧬 演算法與實測",
            "✅ 測試案例驗收",
        ]
    )
    with tab1:
        render_live_demo_tab(engine, cases_df, tokens, summary)
    with tab2:
        render_batch_tab(engine, cases_df, tokens)
    with tab3:
        render_fairness_tab(summary, tokens)
    with tab4:
        render_architecture_tab(summary, tokens)
    with tab5:
        render_verification_tab(engine, cases_df, tokens)


if __name__ == "__main__":
    main()
