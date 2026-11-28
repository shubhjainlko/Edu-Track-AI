"""
ui/styles.py - Modern SaaS Design System & Safe HTML Helpers for Edu Track AI.

Provides cohesive CSS injection, gradient hero banners, KPI card styling,
XSS-safe risk pill badges, and executive section headers.
All dynamic strings rendered into HTML are strictly escaped with html.escape().
"""

import base64
import html
from pathlib import Path
from typing import Any, Callable, Optional
import pandas as pd
import streamlit as st

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def _render_html(markup: str) -> None:
    """Strip leading indentation so Markdown never treats nested HTML as a code block."""
    clean = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)


def _load_asset_data_uri(filename: str) -> Optional[str]:
    """Load a local PNG asset from ui/assets or static/ as a base64 data URI."""
    for base_dir in (_STATIC_DIR, _ASSETS_DIR):
        path = base_dir / filename
        if path.exists():
            try:
                encoded = base64.b64encode(path.read_bytes()).decode("ascii")
                return f"data:image/png;base64,{encoded}"
            except Exception:
                return None
    return None


def inject_custom_css() -> None:
    """Inject modern Edu Track AI design system CSS (tokens, chamfered geometry, left rail, sticky header, 3x2 grid)."""
    _render_html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

        :root {
            --edu-bg: #F4F6FF;
            --edu-surface: rgba(255, 255, 255, 0.82);
            --edu-orange: #6366F1;
            --edu-orange-hover: #4F46E5;
            --edu-accent-grad: linear-gradient(135deg, #4F46E5 0%, #7C3AED 55%, #06B6D4 100%);
            --edu-navy: #0B3B60;
            --edu-slate: #374151;
            --edu-muted: #64748B;
            --edu-border: rgba(99, 102, 241, 0.16);
        }

        html, body, [class*="css"], .stApp {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background:
                radial-gradient(circle at 12% 14%, rgba(124, 58, 237, 0.16) 0%, transparent 42%),
                radial-gradient(circle at 88% 18%, rgba(6, 182, 212, 0.16) 0%, transparent 40%),
                radial-gradient(circle at 75% 82%, rgba(244, 114, 182, 0.14) 0%, transparent 42%),
                linear-gradient(180deg, #F8FAFC 0%, #EEF2FF 55%, #F0FDFA 100%) !important;
            background-attachment: fixed !important;
            color: #1E1B4B;
        }

        h1, h2, h3, h4, .edu-heading {
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            color: var(--edu-slate);
            letter-spacing: -0.015em;
        }

        /* Signature 45-degree chamfered bottom-right corner */
        .chamfer-br,
        button[kind="primary"] {
            clip-path: polygon(0 0, 100% 0, 100% calc(100% - 14px), calc(100% - 14px) 100%, 0 100%) !important;
            border-radius: 2px !important;
        }
        button[kind="primary"] {
            background: var(--edu-accent-grad) !important;
            border: none !important;
            color: #FFFFFF !important;
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-weight: 700 !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            box-shadow: 0 6px 18px -4px rgba(99, 102, 241, 0.45) !important;
        }
        button[kind="primary"]:hover {
            filter: brightness(1.06);
        }

        /* Layout container offset for fixed 64px left rail */
        .block-container {
            padding-top: 0.75rem !important;
            padding-bottom: 2.5rem !important;
            padding-left: 5.25rem !important;
            padding-right: 2rem !important;
            max-width: 1440px;
        }

        /* Fixed 64px Gen-Z Aurora Gradient Left Rail */
        .edu-left-rail {
            position: fixed;
            top: 0;
            left: 0;
            width: 64px;
            height: 100vh;
            background: linear-gradient(180deg, #4F46E5 0%, #7C3AED 55%, #06B6D4 100%);
            z-index: 999990;
            display: flex;
            flex-direction: column;
            align-items: center;
            padding-top: 16px;
            box-shadow: 4px 0 24px rgba(79, 70, 229, 0.22);
        }
        .edu-hamburger-btn {
            width: 40px;
            height: 40px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            cursor: pointer;
            border-radius: 6px;
            transition: background 0.18s ease;
        }
        .edu-hamburger-btn:hover {
            background: rgba(255, 255, 255, 0.16);
        }
        .edu-rail-vertical-tag {
            margin-top: auto;
            margin-bottom: 28px;
            writing-mode: vertical-rl;
            transform: rotate(180deg);
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            color: rgba(255, 255, 255, 0.88);
        }

        /* Slide-Out Navigation Drawer (Pure CSS Checkbox Toggle) */
        #edu-nav-toggle {
            display: none;
        }
        .edu-nav-drawer {
            position: fixed;
            top: 0;
            left: -290px;
            width: 276px;
            height: 100vh;
            background: var(--edu-navy);
            color: #FFFFFF;
            z-index: 999995;
            padding: 1.5rem 1.25rem;
            box-shadow: 6px 0 28px rgba(11, 59, 96, 0.28);
            transition: left 0.24s ease;
            display: flex;
            flex-direction: column;
            gap: 0.65rem;
        }
        #edu-nav-toggle:checked ~ .edu-nav-drawer {
            left: 64px;
        }
        .edu-drawer-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding-bottom: 0.85rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.15);
            margin-bottom: 0.5rem;
        }
        .edu-drawer-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-weight: 800;
            font-size: 1rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #FFFFFF;
        }
        .edu-drawer-close {
            cursor: pointer;
            color: #CBD5E1;
            font-size: 1.25rem;
            line-height: 1;
            padding: 4px 8px;
        }
        .edu-drawer-link {
            display: block;
            padding: 0.65rem 0.85rem;
            color: #E2E8F0 !important;
            text-decoration: none !important;
            font-weight: 500;
            font-size: 0.92rem;
            border-left: 3px solid transparent;
            transition: all 0.15s ease;
        }
        .edu-drawer-link:hover {
            background: rgba(255, 255, 255, 0.08);
            border-left-color: var(--edu-orange);
            color: #FFFFFF !important;
        }

        /* Sticky Top Header (Frosted Glass Bento) */
        .edu-sticky-header {
            position: sticky;
            top: 0;
            z-index: 999900;
            background: rgba(255, 255, 255, 0.82);
            backdrop-filter: blur(14px);
            border: 1px solid rgba(255, 255, 255, 0.85);
            border-radius: 16px;
            padding: 0.85rem 1.25rem;
            margin-bottom: 1.25rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            box-shadow: 0 8px 24px -6px rgba(79, 70, 229, 0.12);
        }
        .edu-wordmark-wrap {
            display: flex;
            align-items: center;
            gap: 0.7rem;
        }
        .edu-wordmark-badge {
            width: 34px;
            height: 34px;
            background: var(--edu-navy);
            color: #FFFFFF;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-weight: 800;
            font-size: 0.95rem;
        }
        .edu-wordmark-text {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-weight: 800;
            font-size: 1.22rem;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: var(--edu-navy);
        }
        .edu-wordmark-sub {
            font-size: 0.78rem;
            color: var(--edu-muted);
            font-weight: 500;
        }
        .edu-launch-btn {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            background: var(--edu-accent-grad);
            color: #FFFFFF !important;
            text-decoration: none !important;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-weight: 700;
            font-size: 0.84rem;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            padding: 0.65rem 1.25rem;
            box-shadow: 0 6px 18px -4px rgba(99, 102, 241, 0.42);
            transition: filter 0.16s ease, transform 0.16s ease;
        }
        .edu-launch-btn:hover {
            filter: brightness(1.07);
            transform: translateY(-1px);
        }

        /* Section 1: 3x2 AI Capabilities & Trust Grid */
        .edu-cap-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            background: var(--edu-surface);
            border: 1px solid var(--edu-border);
            margin-bottom: 1.5rem;
        }
        .edu-cap-cell {
            display: flex;
            align-items: flex-start;
            gap: 0.95rem;
            padding: 1.35rem 1.25rem;
            border-right: 1px solid var(--edu-border);
            border-bottom: 1px solid var(--edu-border);
            background: var(--edu-surface);
            transition: background 0.16s ease;
        }
        .edu-cap-cell:hover {
            background: #F9FAFB;
        }
        .edu-cap-cell:nth-child(3n) {
            border-right: none;
        }
        .edu-cap-cell:nth-last-child(-n+3) {
            border-bottom: none;
        }
        .edu-cap-icon {
            flex-shrink: 0;
            width: 44px;
            height: 44px;
            background: rgba(11, 59, 96, 0.07);
            border: 1px solid rgba(11, 59, 96, 0.14);
            display: inline-flex;
            align-items: center;
            justify-content: center;
        }
        .edu-cap-title {
            margin: 0 0 0.25rem 0;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 0.96rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.02em;
            color: var(--edu-navy);
        }
        .edu-cap-desc {
            margin: 0;
            font-size: 0.85rem;
            line-height: 1.45;
            color: var(--edu-slate);
        }

        /* Hero Banner */
        .edu-hero {
            background: linear-gradient(135deg, #0B3B60 0%, #104E7E 62%, #1E293B 100%);
            border: 1px solid rgba(11, 59, 96, 0.25);
            padding: 1.35rem 1.65rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 24px -10px rgba(11, 59, 96, 0.35);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 1rem;
        }
        .edu-hero-title {
            margin: 0;
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-size: 1.55rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.01em;
            color: #FFFFFF !important;
        }
        .edu-hero-subtitle {
            margin: 0.3rem 0 0 0;
            font-size: 0.94rem;
            color: #E2E8F0;
        }
        .edu-hero-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            align-items: center;
        }
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.32rem 0.78rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.01em;
            border: 1px solid rgba(255, 255, 255, 0.22);
            background: rgba(255, 255, 255, 0.12);
            color: #FFFFFF;
        }
        .status-pill-indigo {
            border-color: rgba(232, 76, 34, 0.65);
            background: rgba(232, 76, 34, 0.24);
            color: #FFFFFF;
        }
        .status-pill-emerald {
            border-color: rgba(16, 185, 129, 0.55);
            background: rgba(16, 185, 129, 0.22);
            color: #ECFDF5;
        }
        .status-pill-amber {
            border-color: rgba(245, 158, 11, 0.55);
            background: rgba(245, 158, 11, 0.22);
            color: #FFFBEB;
        }

        /* Polished Metric KPI Cards */
        div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid var(--edu-border);
            border-left: 4px solid var(--edu-navy);
            border-radius: 4px;
            padding: 0.95rem 1.15rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.8rem;
            font-weight: 700;
            color: var(--edu-slate);
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        div[data-testid="stMetricValue"] {
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-weight: 800 !important;
            color: #0B3B60 !important;
        }

        /* Section Header Accent */
        .edu-section-hdr {
            margin: 0.6rem 0 0.85rem 0;
            padding-left: 0.85rem;
            border-left: 4px solid var(--edu-orange);
        }
        .edu-section-hdr h3 {
            margin: 0;
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-size: 1.15rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.02em;
            color: var(--edu-slate);
        }
        .edu-section-hdr p {
            margin: 0.18rem 0 0 0;
            font-size: 0.86rem;
            color: var(--edu-muted);
        }

        /* Modern Risk Pill Badges */
        .risk-badge {
            display: inline-block;
            padding: 0.25rem 0.72rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.02em;
        }
        .risk-high {
            color: #991B1B;
            background: #FEE2E2;
            border: 1px solid #FCA5A5;
        }
        .risk-medium {
            color: #92400E;
            background: #FEF3C7;
            border: 1px solid #FCD34D;
        }
        .risk-low {
            color: #065F46;
            background: #D1FAE5;
            border: 1px solid #6EE7B7;
        }

        /* Tabs polish */
        button[data-baseweb="tab"] {
            border-radius: 4px 4px 0 0;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-weight: 700;
            padding: 0.5rem 1rem;
        }

        /* Sidebar branding divider */
        .edu-sidebar-brand {
            padding: 0.5rem 0 0.65rem 0;
            border-bottom: 1px solid var(--edu-border);
            margin-bottom: 0.75rem;
        }
        .edu-sidebar-brand h2 {
            margin: 0;
            font-size: 1.2rem;
            font-weight: 800;
            color: var(--edu-navy);
        }
        .edu-sidebar-brand p {
            margin: 0.15rem 0 0 0;
            font-size: 0.78rem;
            color: var(--edu-muted);
        }

        /* Section 2: Platform Modules (Split View) */
        .edu-slate-banner-row {
            display: flex;
            align-items: center;
            gap: 1rem;
            margin: 1.5rem 0 1.15rem 0;
        }
        .edu-slate-banner {
            background: var(--edu-slate);
            color: #FFFFFF;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-weight: 800;
            font-size: 0.95rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            padding: 0.65rem 1.35rem;
            white-space: nowrap;
        }
        .edu-slate-divider {
            flex: 1;
            height: 2px;
            background: var(--edu-border);
        }
        .edu-modules-split {
            display: grid;
            grid-template-columns: 1.05fr 1.25fr;
            gap: 1.5rem;
            align-items: stretch;
            margin-bottom: 2rem;
        }
        .edu-module-stack {
            display: flex;
            flex-direction: column;
            gap: 0.95rem;
        }
        .edu-module-card {
            background: #ECEEF2;
            border: 1px solid #E2E5EA;
            padding: 1.1rem 1.2rem;
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 1rem;
        }
        .edu-module-left {
            display: flex;
            align-items: flex-start;
            gap: 0.85rem;
        }
        .edu-module-icon {
            width: 38px;
            height: 38px;
            background: #FFFFFF;
            border: 1px solid var(--edu-border);
            display: inline-flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .edu-module-title {
            margin: 0 0 0.25rem 0;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 0.98rem;
            font-weight: 800;
            color: var(--edu-navy);
        }
        .edu-module-desc {
            margin: 0;
            font-size: 0.84rem;
            line-height: 1.45;
            color: var(--edu-slate);
        }
        .edu-readmore-btn {
            display: inline-flex;
            align-items: center;
            background: var(--edu-orange);
            color: #FFFFFF !important;
            text-decoration: none !important;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-weight: 700;
            font-size: 0.72rem;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            padding: 0.48rem 0.9rem;
            white-space: nowrap;
            margin-top: 0.55rem;
        }
        .edu-readmore-btn:hover {
            background: var(--edu-orange-hover);
        }
        .edu-module-media {
            background: var(--edu-navy);
            overflow: hidden;
            min-height: 340px;
            display: flex;
            align-items: center;
            justify-content: center;
            border: 1px solid var(--edu-border);
        }
        .edu-module-media img {
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: block;
        }

        /* Section 3: About Edu Track AI */
        .edu-about-wrap {
            background: var(--edu-surface);
            border: 1px solid var(--edu-border);
            padding: 1.75rem 1.65rem;
            margin-bottom: 1.75rem;
        }
        .edu-about-heading {
            margin: 0;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-weight: 800;
            font-size: 1.25rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: var(--edu-slate);
        }
        .edu-orange-bar {
            width: 56px;
            height: 4px;
            background: var(--edu-orange);
            margin: 0.5rem 0 1.25rem 0;
        }
        .edu-about-split {
            display: grid;
            grid-template-columns: 1fr 1.15fr;
            gap: 1.75rem;
            align-items: center;
        }
        .edu-about-card {
            background: #F8FAFC;
            border: 1px solid var(--edu-border);
            overflow: hidden;
        }
        .edu-about-card img {
            width: 100%;
            height: auto;
            display: block;
        }
        .edu-about-copy p {
            font-size: 0.94rem;
            line-height: 1.65;
            color: var(--edu-slate);
            margin: 0 0 0.9rem 0;
        }

        /* Section 4: Outcome Overview (Metrics & Carousel) */
        .edu-outcome-kicker {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: var(--edu-orange);
            margin-bottom: 0.25rem;
        }
        .edu-outcome-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.85rem;
            margin: 1rem 0 1.1rem 0;
        }
        .edu-outcome-kpi {
            background: var(--edu-surface);
            border: 1px solid var(--edu-border);
            padding: 0.9rem 0.85rem;
        }
        .edu-outcome-num {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.95rem;
            font-weight: 800;
            line-height: 1.1;
            color: var(--edu-navy);
        }
        .edu-outcome-lbl {
            font-size: 0.78rem;
            font-weight: 600;
            color: var(--edu-slate);
            margin-top: 0.25rem;
        }
        @keyframes eduSlideFade {
            from { opacity: 0.35; transform: translateX(12px); }
            to { opacity: 1; transform: translateX(0); }
        }
        .edu-carousel-frame {
            background: var(--edu-navy);
            border: 1px solid var(--edu-border);
            overflow: hidden;
            animation: eduSlideFade 0.32s ease;
        }
        .edu-carousel-frame img {
            width: 100%;
            height: 290px;
            object-fit: cover;
            display: block;
        }
        .edu-carousel-caption {
            padding: 0.85rem 1.1rem;
            background: var(--edu-navy);
            color: #FFFFFF;
        }
        .edu-carousel-caption h5 {
            margin: 0;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 0.94rem;
            font-weight: 700;
            color: #FFFFFF !important;
        }
        .edu-carousel-caption p {
            margin: 0.2rem 0 0 0;
            font-size: 0.8rem;
            color: #CBD5E1;
        }
        .edu-dots-row {
            display: flex;
            justify-content: center;
            gap: 0.45rem;
            margin-top: 0.6rem;
        }
        .edu-dot {
            width: 8px;
            height: 8px;
            border-radius: 999px;
            background: #CBD5E1;
            display: inline-block;
        }
        .edu-dot.active {
            width: 22px;
            background: var(--edu-orange);
        }

        /* Section 5: Ecosystems & Tracking Modules */
        .edu-eco-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 1rem;
            margin-bottom: 1.75rem;
        }
        .edu-eco-card {
            background: var(--edu-surface);
            border: 1px solid var(--edu-border);
            padding: 1.1rem 1.05rem;
            display: flex;
            align-items: center;
            gap: 0.85rem;
        }
        .edu-eco-badge {
            width: 40px;
            height: 40px;
            background: rgba(11, 59, 96, 0.08);
            display: inline-flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .edu-eco-name {
            margin: 0;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 0.94rem;
            font-weight: 800;
            color: var(--edu-navy);
        }
        .edu-eco-sub {
            margin: 0.15rem 0 0 0;
            font-size: 0.78rem;
            color: var(--edu-muted);
        }
        .edu-track-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 1rem;
            margin-bottom: 0.75rem;
        }
        .edu-track-card {
            background: var(--edu-surface);
            border: 1px solid var(--edu-border);
            padding: 1.15rem 1.1rem;
        }
        .edu-track-card h4 {
            margin: 0 0 0.35rem 0;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 0.95rem;
            font-weight: 800;
            color: var(--edu-navy);
        }
        .edu-track-card p {
            margin: 0;
            font-size: 0.83rem;
            line-height: 1.45;
            color: var(--edu-slate);
        }

        /* Responsive Mobile & Tablet Viewport Polish */
        @media (max-width: 960px) {
            .edu-cap-grid,
            .edu-eco-grid,
            .edu-track-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .edu-cap-cell:nth-child(3n) {
                border-right: 1px solid var(--edu-border);
            }
            .edu-cap-cell:nth-child(2n) {
                border-right: none;
            }
            .edu-modules-split,
            .edu-about-split {
                grid-template-columns: 1fr;
            }
        }
        @media (max-width: 768px) {
            .block-container {
                padding-top: 3.6rem !important;
                padding-left: 0.75rem !important;
                padding-right: 0.75rem !important;
            }
            .edu-left-rail {
                width: 100%;
                height: 48px;
                flex-direction: row;
                justify-content: space-between;
                padding: 0 14px;
            }
            .edu-rail-vertical-tag {
                margin: 0;
                writing-mode: horizontal-tb;
                transform: none;
            }
            .edu-nav-drawer {
                top: 48px;
                left: -100%;
                width: 100%;
                height: calc(100vh - 48px);
            }
            #edu-nav-toggle:checked ~ .edu-nav-drawer {
                left: 0;
            }
            .edu-cap-grid,
            .edu-eco-grid,
            .edu-track-grid,
            .edu-outcome-grid {
                grid-template-columns: 1fr;
            }
            .edu-cap-cell {
                border-right: none !important;
            }
            .edu-hero {
                padding: 1rem 1.05rem;
                flex-direction: column;
                align-items: flex-start;
            }
            .edu-hero-title {
                font-size: 1.32rem;
            }
            button[kind="primary"], button[kind="secondary"], button[data-baseweb="tab"] {
                min-height: 44px;
            }
            div[data-testid="stDataFrame"] {
                overflow-x: auto !important;
            }
        }
        </style>
        """
    )


def render_shell_header(
    cta_href: str = "#role-portal-access",
    cta_label: str = "Launch Dashboard ↗",
) -> None:
    """Render the fixed 64px burnt-orange left rail, slide-out drawer, and sticky white top header."""
    safe_href = html.escape(str(cta_href), quote=True)
    safe_cta = html.escape(str(cta_label), quote=True)
    logo_uri = _load_asset_data_uri("logo.png") or _load_asset_data_uri("edutrack_logo.png")
    logo_html = (
        f'<img src="{logo_uri}" alt="Edu Track AI Logo" style="width:36px;height:36px;object-fit:contain;border:1px solid #E5E7EB;background:#FFFFFF;" class="chamfer-br" />'
        if logo_uri
        else '<span class="edu-wordmark-badge chamfer-br">ET</span>'
    )
    _render_html(
        f"""
        <input type="checkbox" id="edu-nav-toggle" />
        <aside class="edu-left-rail" aria-label="Primary rail">
            <label for="edu-nav-toggle" class="edu-hamburger-btn" title="Open navigation menu">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.4" stroke-linecap="round">
                    <line x1="3" y1="6" x2="21" y2="6"></line>
                    <line x1="3" y1="12" x2="21" y2="12"></line>
                    <line x1="3" y1="18" x2="21" y2="18"></line>
                </svg>
            </label>
            <span class="edu-rail-vertical-tag">EDU TRACK AI</span>
        </aside>
        <nav class="edu-nav-drawer" aria-label="Slide-out navigation drawer">
            <div class="edu-drawer-header">
                <span class="edu-drawer-title">Edu Track AI</span>
                <label for="edu-nav-toggle" class="edu-drawer-close" title="Close menu">✕</label>
            </div>
            <a class="edu-drawer-link" href="#capabilities-grid">AI Capabilities &amp; Trust Grid</a>
            <a class="edu-drawer-link" href="#platform-modules">Platform Modules</a>
            <a class="edu-drawer-link" href="#about-edutrack">About Edu Track AI</a>
            <a class="edu-drawer-link" href="#outcome-overview">Outcome Overview</a>
            <a class="edu-drawer-link" href="#ecosystems">Ecosystems &amp; Modules</a>
            <a class="edu-drawer-link" href="#role-portal-access">Role-Based Portal Sign In</a>
            <a class="edu-drawer-link" href="#decision-support-notice">Decision-Support Notice</a>
            <a class="edu-drawer-link" href="#portal-assistant">Portal FAQ Assistant</a>
        </nav>
        <header class="edu-sticky-header">
            <div class="edu-wordmark-wrap">
                {logo_html}
                <div>
                    <div class="edu-wordmark-text">Edu Track AI</div>
                    <div class="edu-wordmark-sub">Academic Analytics &amp; Student Success Platform</div>
                </div>
            </div>
            <a href="{safe_href}" class="edu-launch-btn chamfer-br">{safe_cta}</a>
        </header>
        """
    )


def render_capabilities_trust_grid() -> None:
    """Render Section 1: 3x2 AI Capabilities & Trust Grid with dual-tone navy/orange badges."""
    items = [
        (
            "AI Predictive Grading",
            "Forecast end-of-term marks early from continuous assessment signals with transparent feature attribution.",
            '<svg width="22" height="22" viewBox="0 0 24 24" fill="none"><path d="M4 19V5M4 19H20" stroke="#0B3B60" stroke-width="2.2" stroke-linecap="round"/><path d="M7 14L11 10L15 12.5L19 7" stroke="#E84C22" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"/></svg>',
        ),
        (
            "Automated Attendance Sync",
            "Section-level Present, Absent, and Late session logging with real-time percentage thresholds.",
            '<svg width="22" height="22" viewBox="0 0 24 24" fill="none"><rect x="3" y="5" width="18" height="16" rx="2" stroke="#0B3B60" stroke-width="2"/><path d="M8 3V7M16 3V7M3 10H21" stroke="#0B3B60" stroke-width="2" stroke-linecap="round"/><path d="M8.5 15.2L11 17.5L16 12.5" stroke="#E84C22" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
        ),
        (
            "Curriculum & Outcome Mapping",
            "Align Mid-Sem, End-Sem, and CCA assessments to subject competencies and weak-topic diagnostics.",
            '<svg width="22" height="22" viewBox="0 0 24 24" fill="none"><rect x="3" y="4" width="7" height="7" stroke="#0B3B60" stroke-width="2"/><rect x="14" y="4" width="7" height="7" stroke="#E84C22" stroke-width="2"/><rect x="8.5" y="14" width="7" height="7" stroke="#0B3B60" stroke-width="2"/><path d="M6.5 11V17.5H8.5M17.5 11V17.5H15.5" stroke="#0B3B60" stroke-width="1.8"/></svg>',
        ),
        (
            "Real-Time Risk Alerts",
            "High, Medium, and Low risk stratification built as assistive human-in-the-loop mentoring signals.",
            '<svg width="22" height="22" viewBox="0 0 24 24" fill="none"><path d="M12 3L21 19H3L12 3Z" stroke="#0B3B60" stroke-width="2" stroke-linejoin="round"/><path d="M12 9V13.5" stroke="#E84C22" stroke-width="2.3" stroke-linecap="round"/><circle cx="12" cy="16.5" r="1.2" fill="#E84C22"/></svg>',
        ),
        (
            "Accreditation & NAAC/NBA Analytics",
            "Audit-ready cohort roll-ups, cluster comparisons, and sanitized CSV exports for institutional review.",
            '<svg width="22" height="22" viewBox="0 0 24 24" fill="none"><path d="M12 3L19 6V12C19 16.4 16 20 12 21C8 20 5 16.4 5 12V6L12 3Z" stroke="#0B3B60" stroke-width="2"/><path d="M9 12L11.2 14.2L15.5 9.8" stroke="#E84C22" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
        ),
        (
            "Smart Exam Scheduling",
            "Coordinate Mid-Sem, End-Sem, CCA, and personalized 6-day recovery timetables without overload.",
            '<svg width="22" height="22" viewBox="0 0 24 24" fill="none"><circle cx="12" cy="13" r="8" stroke="#0B3B60" stroke-width="2"/><path d="M12 9V13L15 15" stroke="#E84C22" stroke-width="2.2" stroke-linecap="round"/><path d="M9 3H15" stroke="#0B3B60" stroke-width="2" stroke-linecap="round"/></svg>',
        ),
    ]
    cells_html = "".join(
        f"""
        <div class="edu-cap-cell">
            <div class="edu-cap-icon chamfer-br">{icon_svg}</div>
            <div>
                <h4 class="edu-cap-title">{html.escape(title, quote=True)}</h4>
                <p class="edu-cap-desc">{html.escape(desc, quote=True)}</p>
            </div>
        </div>
        """
        for title, desc, icon_svg in items
    )
    _render_html(
        f'<section id="capabilities-grid" class="edu-cap-grid">{cells_html}</section>'
    )


def render_platform_modules_section() -> None:
    """Render Section 2: Platform Modules (charcoal slate banner + asymmetric 2-col split)."""
    modules = [
        (
            "Academic Tracking",
            "Monitor section-wise attendance, Mid-Sem, End-Sem, and CCA progress across every semester in real time.",
            '<svg width="20" height="20" viewBox="0 0 24 24" fill="none"><path d="M4 6H20M4 12H14M4 18H11" stroke="#0B3B60" stroke-width="2.1" stroke-linecap="round"/><circle cx="17.5" cy="15.5" r="3" stroke="#E84C22" stroke-width="2"/></svg>',
        ),
        (
            "AI Performance Insights",
            "Detect weak topics early, forecast final exam marks, and generate personalized 6-day recovery study plans.",
            '<svg width="20" height="20" viewBox="0 0 24 24" fill="none"><path d="M4 18L9 13L13 16L20 8" stroke="#E84C22" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/><path d="M4 20H20" stroke="#0B3B60" stroke-width="2" stroke-linecap="round"/></svg>',
        ),
        (
            "Examination & Results",
            "Validate assessment marks, compute composite averages, and export formula-safe institutional reports.",
            '<svg width="20" height="20" viewBox="0 0 24 24" fill="none"><rect x="5" y="3" width="14" height="18" stroke="#0B3B60" stroke-width="2"/><path d="M9 8H15M9 12H15M9 16H12" stroke="#E84C22" stroke-width="2" stroke-linecap="round"/></svg>',
        ),
    ]
    cards_html = "".join(
        f"""
        <div class="edu-module-card">
            <div class="edu-module-left">
                <div class="edu-module-icon">{icon_svg}</div>
                <div>
                    <h4 class="edu-module-title">{html.escape(title, quote=True)}</h4>
                    <p class="edu-module-desc">{html.escape(desc, quote=True)}</p>
                    <a href="#role-portal-access" class="edu-readmore-btn chamfer-br">READ MORE ↗</a>
                </div>
            </div>
        </div>
        """
        for title, desc, icon_svg in modules
    )

    collab_uri = _load_asset_data_uri("collaboration_dashboard.png")
    if collab_uri:
        media_inner = f'<img src="{collab_uri}" alt="Students and faculty collaborating with analytics dashboards" />'
    else:
        media_inner = (
            '<div style="padding:2rem;color:#FFFFFF;text-align:center;">'
            '<h4 style="color:#FFFFFF;margin:0;">Collaborative Analytics Workspace</h4>'
            '<p style="color:#CBD5E1;margin:0.5rem 0 0 0;">Faculty &amp; Student Decision Support</p>'
            '</div>'
        )

    _render_html(
        f"""
        <section id="platform-modules">
            <div class="edu-slate-banner-row">
                <div class="edu-slate-banner">PLATFORM MODULES</div>
                <div class="edu-slate-divider"></div>
            </div>
            <div class="edu-modules-split">
                <div class="edu-module-stack">{cards_html}</div>
                <div class="edu-module-media chamfer-br">{media_inner}</div>
            </div>
        </section>
        """
    )


def render_about_section() -> None:
    """Render Section 3: About Edu Track AI with burnt-orange bar and 2-column split."""
    campus_uri = _load_asset_data_uri("campus_preview.png")
    if campus_uri:
        preview_inner = f'<img src="{campus_uri}" alt="Edu Track AI campus and analytics preview" />'
    else:
        preview_inner = (
            '<div style="padding:2.5rem;background:#0B3B60;color:#FFFFFF;text-align:center;">'
            '<h4 style="color:#FFFFFF;margin:0;">Edu Track AI Campus Suite</h4>'
            '<p style="color:#CBD5E1;margin:0.4rem 0 0 0;">Unified Academic Governance</p>'
            '</div>'
        )

    _render_html(
        f"""
        <section id="about-edutrack" class="edu-about-wrap">
            <h3 class="edu-about-heading">ABOUT EDU TRACK AI</h3>
            <div class="edu-orange-bar"></div>
            <div class="edu-about-split">
                <div class="edu-about-card chamfer-br">{preview_inner}</div>
                <div class="edu-about-copy">
                    <p>
                        <strong>Edu Track AI</strong> unifies institutional academic tracking, early-warning predictive
                        analytics, and personalized student recovery planning into one role-governed platform.
                        By connecting daily section attendance with Mid-Sem, End-Sem, and CCA assessments,
                        institutions gain transparent visibility across cohorts without manual spreadsheet overhead.
                    </p>
                    <p>
                        Built on strict human-in-the-loop principles, every machine learning risk signal and
                        Gemini-assisted study insight empowers educators and students to intervene early,
                        map curriculum outcomes cleanly, and uphold rigorous data privacy.
                    </p>
                    <a href="#role-portal-access" class="edu-launch-btn chamfer-br">EXPLORE PLATFORM ↗</a>
                </div>
            </div>
        </section>
        """
    )


@st.fragment
def render_outcome_overview_section() -> None:
    """Render Section 4: Outcome Overview (oversized navy KPIs + interactive slide carousel)."""
    st.markdown('<div id="outcome-overview"></div>', unsafe_allow_html=True)
    col_left, col_right = st.columns([1.05, 1.15], gap="large")

    with col_left:
        _render_html(
            """
            <div class="edu-outcome-kicker">REAL-TIME INSTITUTIONAL IMPACT</div>
            <h3 class="edu-about-heading">OUTCOME OVERVIEW</h3>
            <div class="edu-orange-bar"></div>
            <div class="edu-outcome-grid">
                <div class="edu-outcome-kpi">
                    <div class="edu-outcome-num">98.4%</div>
                    <div class="edu-outcome-lbl">Attendance Accuracy</div>
                </div>
                <div class="edu-outcome-kpi">
                    <div class="edu-outcome-num">42%</div>
                    <div class="edu-outcome-lbl">Faster Grading</div>
                </div>
                <div class="edu-outcome-kpi">
                    <div class="edu-outcome-num">150+</div>
                    <div class="edu-outcome-lbl">Partner Campuses</div>
                </div>
            </div>
            <p style="font-size:0.92rem;line-height:1.6;color:#374151;margin-bottom:1rem;">
                Institutions using Edu Track AI identify vulnerable learners weeks before final exams,
                streamline Mid-Sem, End-Sem, and CCA workflows, and deliver targeted recovery plans at scale.
            </p>
            <a href="#role-portal-access" class="edu-launch-btn chamfer-br">EXPLORE OUTCOMES ↗</a>
            """
        )

    with col_right:
        collab_uri = _load_asset_data_uri("collaboration_dashboard.png")
        campus_uri = _load_asset_data_uri("campus_preview.png")
        slides = [
            {
                "title": "Faculty Early-Warning & Advising Console",
                "desc": "Section-filtered risk stratification with live attendance and Mid-Sem/End-Sem/CCA telemetry.",
                "img": collab_uri,
            },
            {
                "title": "Unified Campus & NAAC/NBA Analytics",
                "desc": "Cohort-level outcomes, cluster comparisons, and audit-ready CSV exports.",
                "img": campus_uri,
            },
            {
                "title": "Adaptive 6-Day Student Recovery Plans",
                "desc": "Weak-topic diagnosis paired with curated YouTube lessons and Gemini study coaching.",
                "img": collab_uri or campus_uri,
            },
        ]
        st.session_state.setdefault("outcome_slide_idx", 0)
        idx = int(st.session_state["outcome_slide_idx"]) % len(slides)
        cur = slides[idx]

        nav_c1, nav_c2, nav_c3 = st.columns([1, 4, 1])
        with nav_c1:
            if st.button("◀", key="outcome_prev", use_container_width=True):
                st.session_state["outcome_slide_idx"] = (idx - 1) % len(slides)
                st.rerun(scope="fragment")
        with nav_c2:
            st.markdown(
                f"<div style='text-align:center;font-weight:700;color:#0B3B60;padding-top:6px;'>"
                f"Slide {idx + 1} of {len(slides)}</div>",
                unsafe_allow_html=True,
            )
        with nav_c3:
            if st.button("▶", key="outcome_next", use_container_width=True):
                st.session_state["outcome_slide_idx"] = (idx + 1) % len(slides)
                st.rerun(scope="fragment")

        img_html = (
            f'<img src="{cur["img"]}" alt="{html.escape(cur["title"], quote=True)}" />'
            if cur["img"]
            else '<div style="height:220px;display:flex;align-items:center;justify-content:center;color:#FFF;">Preview</div>'
        )
        dots_html = "".join(
            f'<span class="edu-dot {"active" if d_i == idx else ""}"></span>'
            for d_i in range(len(slides))
        )
        _render_html(
            f"""
            <div class="edu-carousel-frame chamfer-br">
                {img_html}
                <div class="edu-carousel-caption">
                    <h5>{html.escape(cur["title"], quote=True)}</h5>
                    <p>{html.escape(cur["desc"], quote=True)}</p>
                </div>
            </div>
            <div class="edu-dots-row">{dots_html}</div>
            """
        )


def render_ecosystems_and_modules_section() -> None:
    """Render Section 5: Supported Ecosystems (chamfered row) + AI Tracking Modules (4-col top-bordered)."""
    ecosystems = [
        ("Google Classroom", "Roster & assignment sync"),
        ("Moodle", "LTI & gradebook bridge"),
        ("Canvas", "Course & outcome telemetry"),
        ("SAP", "ERP & student records sync"),
    ]
    eco_cards = "".join(
        f"""
        <div class="edu-eco-card chamfer-br">
            <div class="edu-eco-badge chamfer-br">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
                    <rect x="4" y="4" width="16" height="16" stroke="#0B3B60" stroke-width="2"/>
                    <path d="M8 12H16M12 8V16" stroke="#E84C22" stroke-width="2" stroke-linecap="round"/>
                </svg>
            </div>
            <div>
                <h4 class="edu-eco-name">{html.escape(name, quote=True)}</h4>
                <p class="edu-eco-sub">{html.escape(sub, quote=True)}</p>
            </div>
        </div>
        """
        for name, sub in ecosystems
    )

    tracking_modules = [
        ("Attendance Intelligence", "Real-time Present, Absent, and Late alerts across all 20 cohort sections.", "#E84C22"),
        ("Exam & CCA Analytics", "Unified Mid-Sem, End-Sem, and CCA scoring with composite standing.", "#0B3B60"),
        ("Weak-Topic Diagnosis", "Pinpoints conceptual gaps and surfaces YouTube & practice resources.", "#0D9488"),
        ("Audit & Governance", "Argon2id auth, RBAC isolation, and transaction-safe SQLite backups.", "#374151"),
    ]
    track_cards = "".join(
        f"""
        <div class="edu-track-card" style="border-top: 4px solid {border_hex};">
            <h4>{html.escape(title, quote=True)}</h4>
            <p>{html.escape(desc, quote=True)}</p>
        </div>
        """
        for title, desc, border_hex in tracking_modules
    )

    _render_html(
        f"""
        <section id="ecosystems" style="margin-top:1.75rem;">
            <div class="edu-slate-banner-row">
                <div class="edu-slate-banner">SUPPORTED ECOSYSTEMS</div>
                <div class="edu-slate-divider"></div>
            </div>
            <div class="edu-eco-grid">{eco_cards}</div>
            <div class="edu-slate-banner-row">
                <div class="edu-slate-banner">AI TRACKING MODULES</div>
                <div class="edu-slate-divider"></div>
            </div>
            <div class="edu-track-grid">{track_cards}</div>
            <div class="edu-dots-row" style="margin-bottom:1.5rem;">
                <span class="edu-dot active"></span>
                <span class="edu-dot"></span>
                <span class="edu-dot"></span>
            </div>
        </section>
        """
    )


def render_hero_banner(
    title: str,
    subtitle: str,
    role: str,
    user_name: Optional[str] = None,
    student_count: int = 0,
    models_loaded: int = 0,
    models_total: int = 3,
    dataset_ready: Optional[bool] = None,
    db_ready: bool = True,
    show_technical_pills: bool = True,
    context_label: Optional[str] = None,
) -> None:
    """Render an executive gradient hero banner with escaped dynamic metadata."""
    safe_title = html.escape(str(title), quote=True)
    safe_subtitle = html.escape(str(subtitle), quote=True)
    safe_role = html.escape(str(role), quote=True)
    role_badge = (
        f"{html.escape(str(user_name), quote=True)} ({safe_role})"
        if user_name
        else f"Role: {safe_role}"
    )

    pills_html = f'<span class="status-pill status-pill-indigo">{role_badge}</span>'
    if context_label:
        pills_html += f'<span class="status-pill status-pill-emerald">{html.escape(str(context_label), quote=True)}</span>'

    if show_technical_pills:
        ds_ok = dataset_ready if dataset_ready is not None else (student_count > 0)
        data_cls = "status-pill-emerald" if ds_ok else "status-pill-amber"
        data_lbl = f"dataset/: {int(student_count)} rows" if student_count > 0 else ("dataset/: Ready" if ds_ok else "dataset/: Empty")

        db_cls = "status-pill-emerald" if db_ready else "status-pill-amber"
        db_lbl = "edutrack.db: Online" if db_ready else "edutrack.db: Pending"

        mdl_cls = "status-pill-emerald" if models_loaded >= models_total else "status-pill-amber"
        mdl_lbl = f"models/: {int(models_loaded)}/{int(models_total)} Active"

        pills_html += (
            f'<span class="status-pill {data_cls}">{html.escape(data_lbl, quote=True)}</span>'
            f'<span class="status-pill {mdl_cls}">{html.escape(mdl_lbl, quote=True)}</span>'
            f'<span class="status-pill {db_cls}">{html.escape(db_lbl, quote=True)}</span>'
        )

    _render_html(
        f"""
        <div class="edu-hero">
            <div>
                <h1 class="edu-hero-title">{safe_title}</h1>
                <p class="edu-hero-subtitle">{safe_subtitle}</p>
            </div>
            <div class="edu-hero-pills">
                {pills_html}
            </div>
        </div>
        """
    )


def render_risk_badge(risk_tier: Any) -> str:
    """Return an XSS-safe HTML pill badge string for a risk tier."""
    raw = str(risk_tier or "Unknown").strip()
    safe_text = html.escape(raw, quote=True)
    lower = raw.lower()
    if "high" in lower:
        cls = "risk-high"
    elif "medium" in lower or "moderate" in lower:
        cls = "risk-medium"
    else:
        cls = "risk-low"
    return f'<span class="risk-badge {cls}">{safe_text}</span>'


def render_section_header(title: str, subtitle: str = "") -> None:
    """Render a styled SaaS section header with optional muted subtitle."""
    safe_title = html.escape(str(title), quote=True)
    sub_html = f"<p>{html.escape(str(subtitle), quote=True)}</p>" if subtitle else ""
    _render_html(
        f'<div class="edu-section-hdr"><h3>{safe_title}</h3>{sub_html}</div>'
    )


def render_top_kpi_row(
    df_students: pd.DataFrame,
    predict_batch_fn: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
) -> None:
    """
    Render a 4-column executive KPI summary row:
    Total Students, Avg Attendance %, Avg Predicted Score, At-Risk Students Count.
    """
    if df_students is None or df_students.empty:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Students", "0", delta="No records")
        k2.metric("Avg Attendance", "0.0%")
        k3.metric("Avg Predicted Score", "0.0%")
        k4.metric("At-Risk Students", "0")
        return

    df_eval = df_students
    if (
        ("risk_tier" not in df_eval.columns or "predicted_marks" not in df_eval.columns)
        and predict_batch_fn is not None
    ):
        try:
            df_eval = predict_batch_fn(df_students)
        except Exception:
            df_eval = df_students

    total_students = len(df_eval)
    avg_att = float(df_eval["attendance_pct"].mean()) if "attendance_pct" in df_eval.columns else 0.0

    if "predicted_marks" in df_eval.columns:
        avg_pred = float(df_eval["predicted_marks"].mean())
    elif "final_exam_score" in df_eval.columns:
        avg_pred = float(df_eval["final_exam_score"].mean())
    elif "assignment_avg" in df_eval.columns:
        avg_pred = float(df_eval["assignment_avg"].mean())
    else:
        avg_pred = 0.0

    risk_col = "risk_tier" if "risk_tier" in df_eval.columns else ("risk_label" if "risk_label" in df_eval.columns else None)
    if risk_col:
        norm_risk = df_eval[risk_col].astype(str).str.lower()
        high_cnt = int((norm_risk == "high risk").sum())
        med_cnt = int((norm_risk == "medium risk").sum())
        at_risk_cnt = high_cnt + med_cnt
    else:
        high_cnt = 0
        at_risk_cnt = 0

    att_delta = f"{avg_att - 75.0:+.1f}% vs 75% target"
    score_delta = f"{avg_pred - 40.0:+.1f}% vs 40% pass"
    risk_share = (at_risk_cnt / max(1, total_students)) * 100.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Students", f"{total_students}", delta="Active Cohort")
    k2.metric("Avg Attendance", f"{avg_att:.1f}%", delta=att_delta)
    k3.metric("Avg Predicted Score", f"{avg_pred:.1f}%", delta=score_delta)
    k4.metric(
        "At-Risk Students",
        f"{at_risk_cnt}",
        delta=f"{high_cnt} High Risk ({risk_share:.1f}%)",
        delta_color="inverse",
    )
