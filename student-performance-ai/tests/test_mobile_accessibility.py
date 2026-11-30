"""Mobile-first responsiveness, WCAG AA contrast, keyboard focus, and Icon+Text status tests."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ui.components.primitives import risk_badge, status_chip
from ui.styles import format_status_badge
from ui.theme import DARK_TOKENS, LIGHT_TOKENS, contrast_ratio


def test_mobile_first_css_and_keyboard_focus_rules() -> None:
    """Verify mobile-first breakpoints, 44px touch targets, and :focus-visible outlines."""
    css_src = (ROOT_DIR / "ui" / "styles.css").read_text(encoding="utf-8")
    for token in (
        "@media (max-width: 768px)",
        "@media (max-width: 480px)",
        'div[data-testid="stHorizontalBlock"]',
        'div[data-baseweb="tab-list"]',
        "min-height: 44px !important;",
        "overflow-x: hidden !important;",
        ":focus-visible",
        "outline: 3px solid var(--edu-brand) !important;",
        "outline-offset: 2px !important;",
    ):
        assert token in css_src


def test_wcag_aa_contrast_ratios() -> None:
    """Verify Light and Dark tokens meet WCAG AA (>= 4.5:1) for normal text and status badges."""
    assert contrast_ratio(LIGHT_TOKENS["text"], LIGHT_TOKENS["surface"]) >= 4.5
    assert contrast_ratio(LIGHT_TOKENS["text"], LIGHT_TOKENS["bg"]) >= 4.5
    assert contrast_ratio(LIGHT_TOKENS["text_muted"], LIGHT_TOKENS["surface"]) >= 4.5
    assert contrast_ratio(LIGHT_TOKENS["brand"], LIGHT_TOKENS["brand_soft"]) >= 4.5
    assert contrast_ratio(LIGHT_TOKENS["success"], LIGHT_TOKENS["success_soft"]) >= 4.5
    assert contrast_ratio(LIGHT_TOKENS["warning"], LIGHT_TOKENS["warning_soft"]) >= 4.5
    assert contrast_ratio(LIGHT_TOKENS["danger"], LIGHT_TOKENS["danger_soft"]) >= 4.5
    assert contrast_ratio(LIGHT_TOKENS["info"], LIGHT_TOKENS["info_soft"]) >= 4.5

    assert contrast_ratio(DARK_TOKENS["text"], DARK_TOKENS["surface"]) >= 4.5
    assert contrast_ratio(DARK_TOKENS["text_muted"], DARK_TOKENS["surface"]) >= 4.5


def test_status_badges_pair_icon_and_text_with_xss_escaping() -> None:
    """Verify every status badge pairs an icon + explicit text label and escapes HTML."""
    for label in (
        "Low Risk",
        "Medium Risk",
        "High Risk",
        "Present",
        "Absent",
        "Late",
        "Open",
        "In Progress",
        "Completed",
        "Healthy",
        "Degraded",
        "Warning",
    ):
        badge_html = format_status_badge(label)
        assert 'aria-hidden="true"' in badge_html
        assert label in badge_html

    rb = risk_badge("High Risk <script>alert(1)</script>")
    assert "<script>" not in rb
    assert "&lt;script&gt;" in rb
    assert "▲" in rb

    sc = status_chip("Active <b>Node</b>", variant="success")
    assert "<b>" not in sc
    assert "&lt;b&gt;" in sc
    assert "✓" in sc
