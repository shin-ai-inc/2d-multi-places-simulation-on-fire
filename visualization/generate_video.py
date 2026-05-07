#!/usr/bin/env python3
"""
火災シミュレーション動画生成スクリプト — 均一ステップ型・連続モーション版

核心設計:
  - 全ステップ均一: FRAMES_PER_STEP フレーム/ステップ (デフォルト3フレーム=0.3秒@10fps)
  - 通信ステップでもエージェントモーションが継続 (一時停止なし)
  - 右上パネル: 蓄積メッセージ履歴 (最新が上、スクロール)
  - 右下パネル: 現ステップ思考ログ
  - 通信ネットワークグラフなし (削除)

使い方:
    python generate_video.py ../output/ -o simulation.mp4
    python generate_video.py ../output/ --fps 10 --dpi 120
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FFMpegWriter
from PIL import Image
import numpy as np


# ---------------------------------------------------------------------------
# 定数
# ---------------------------------------------------------------------------
BG_COLOR  = "#0f0f1a"
PANEL_BG  = "#1e1e32"
IMG_BG    = "#0f0f1e"
TEXT_CLR  = "#cbd5e1"
TITLE_CLR = "#f97316"
MUTED_CLR = "#64748b"
FIRE_CLR  = "#ef4444"
SAFE_CLR  = "#22c55e"
MSG_CLR   = "#60a5fa"

FRAMES_PER_STEP = 3    # ステップあたりビデオフレーム数
MAX_MSG_DISPLAY = 22   # 右パネルに表示する最大メッセージ数
MAX_REA_DISPLAY = 6    # 思考パネルに表示する最大エージェント数


# ---------------------------------------------------------------------------
# フォント設定
# ---------------------------------------------------------------------------
def setup_font() -> str | None:
    candidates = [
        "Hiragino Kaku Gothic ProN", "Hiragino Kaku Gothic Pro",
        "Hiragino Sans", "Yu Gothic", "Noto Sans CJK JP", "IPAexGothic",
    ]
    import matplotlib.font_manager as fm
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.family"] = name
            print(f"フォント: {name}")
            return name
    print("警告: 日本語フォントが見つかりません。")
    return None


# ---------------------------------------------------------------------------
# データ読み込み
# ---------------------------------------------------------------------------
def load_frame_map(data_dir: Path) -> dict[int, Path]:
    frame_map: dict[int, Path] = {}
    for fp in sorted(data_dir.glob("frame_*.png")):
        try:
            frame_map[int(fp.stem.replace("frame_", ""))] = fp
        except ValueError:
            continue
    return frame_map


def load_message_history(data_dir: Path) -> dict[int, list]:
    msg_map: dict[int, list] = {}
    msg_path = data_dir / "messages.jsonl"
    if msg_path.exists():
        with open(msg_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                msg_map.setdefault(d["step"], []).append(d)
    return msg_map


def load_reasoning_map(data_dir: Path) -> dict[int, list]:
    rea_map: dict[int, list] = {}
    rea_path = data_dir / "memory_reasoning.jsonl"
    if rea_path.exists():
        with open(rea_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                rea_map.setdefault(d["step"], []).append(d)
    return rea_map


def _msg_color(text: str) -> str:
    if not text:
        return MSG_CLR
    if "火災" in text or "Fire at" in text or "緊急" in text or "危険" in text:
        return FIRE_CLR
    if "無事" in text or "到着" in text or "生存" in text or "安全" in text or "evacuated" in text:
        return SAFE_CLR
    if "避難" in text or "逃げ" in text:
        return "#fb923c"
    return MSG_CLR


# ---------------------------------------------------------------------------
# 描画ヘルパー
# ---------------------------------------------------------------------------
def draw_rounded_rect(ax, x, y, w, h, color, radius=0.008, alpha=0.35):
    ax.add_patch(mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={radius}",
        facecolor=color, edgecolor="none", alpha=alpha,
        transform=ax.transAxes, clip_on=True,
    ))


def _wrap_text(text: str, width: int) -> list[str]:
    if not text.strip():
        return [""]
    lines, current, cw = [], "", 0
    for ch in text:
        w = 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
        if cw + w > width:
            lines.append(current)
            current, cw = ch, w
        else:
            current += ch
            cw += w
    if current:
        lines.append(current)
    return lines or [""]


def _calc_wrap_width(fig, rect, fontsize: float) -> int:
    axes_w = rect[2] * fig.get_size_inches()[0]
    char_w = fontsize / 72 * 0.45
    return max(10, int(axes_w * 0.83 / char_w))


def render_text_in_axes(fig, rect: list, lines: list[dict],
                        fontsize: float = 7, default_color: str = TEXT_CLR):
    tax = fig.add_axes(rect)
    tax.set_xlim(0, 1)
    tax.set_ylim(0, 1)
    tax.axis("off")

    ax_h_in = rect[3] * fig.get_size_inches()[1]
    line_h  = (fontsize / 72 * 1.4) / ax_h_in
    wrap_w  = _calc_wrap_width(fig, rect, fontsize)
    ff      = plt.rcParams.get("font.family", "sans-serif")

    y = 0.98
    for entry in lines:
        if y < 0:
            break
        color     = entry.get("color", default_color)
        underline = entry.get("underline", False)
        subs      = _wrap_text(entry["text"], wrap_w)
        for i, sub in enumerate(subs):
            if y < 0:
                break
            t = tax.text(0.02, y, sub, fontsize=fontsize, color=color,
                         va="top", ha="left", clip_on=True,
                         fontfamily=ff, transform=tax.transAxes)
            if underline and i == 0:
                renderer = fig.canvas.get_renderer()
                ba = t.get_window_extent(renderer).transformed(
                    tax.transAxes.inverted())
                tax.plot([ba.x0, ba.x1],
                         [ba.y0 - line_h * 0.05] * 2,
                         color=color, linewidth=0.8,
                         transform=tax.transAxes, clip_on=True)
            y -= line_h
    return tax


# ---------------------------------------------------------------------------
# タイムラインストリップ
# ---------------------------------------------------------------------------
def draw_timeline(fig, rect: list, comm_steps: set[int],
                  current_step: int, total_steps: int):
    ax = fig.add_axes(rect)
    ax.set_xlim(0, total_steps)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_facecolor("#0d1117")

    ax.fill_between([0, total_steps], [0.15, 0.15], [0.85, 0.85],
                    color="#1e2736", alpha=0.85)
    ax.fill_between([0, current_step], [0.15, 0.15], [0.85, 0.85],
                    color="#334155", alpha=0.9)

    ff = plt.rcParams.get("font.family", "sans-serif")
    for cs in comm_steps:
        alpha = 1.0 if cs <= current_step else 0.35
        ax.axvline(cs, ymin=0.05, ymax=0.95,
                   color=TITLE_CLR, alpha=alpha, linewidth=1.8)

    ax.axvline(current_step, ymin=0.0, ymax=1.0,
               color="#ffffff", alpha=0.95, linewidth=1.8)

    ax.text(0.5, 1.15, f"Step {current_step} / {total_steps}",
            ha="center", va="bottom", fontsize=5.5, color=TEXT_CLR,
            fontfamily=ff, transform=ax.transAxes)


# ---------------------------------------------------------------------------
# フレーム描画 (均一ステップ型)
# ---------------------------------------------------------------------------
def draw_frame_uniform(
    fig,
    step: int,
    frame_path: Path | None,
    accumulated_msgs: list[dict],
    current_reas: list[dict],
    comm_steps: set[int],
    total_steps: int,
):
    """1ビデオフレームを均一ステップ型で描画する。通信ステップでも一時停止なし。"""
    fig.clear()
    fig.patch.set_facecolor(BG_COLOR)
    ff = plt.rcParams.get("font.family", "sans-serif")

    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_facecolor(BG_COLOR)

    is_comm = step in comm_steps

    # ── 左パネル: シミュレーション画像 ─────────────────────────────────
    img_w, img_y0, img_h = 0.54, 0.06, 0.92
    draw_rounded_rect(ax, 0.01, img_y0, img_w, img_h, IMG_BG, alpha=0.6)

    if frame_path is not None and frame_path.exists():
        img_ax = fig.add_axes([0.02, img_y0 + 0.01, img_w - 0.02, img_h - 0.02])
        img_ax.imshow(np.asarray(Image.open(frame_path)))
        img_ax.axis("off")
        img_ax.set_facecolor(IMG_BG)

    label_color = TITLE_CLR if is_comm else "#94a3b8"
    ax.text(0.02 + (img_w - 0.02) * 0.5, img_y0 + 0.022,
            f"Step {step}" + (" [通信]" if is_comm else ""),
            fontsize=9, color=label_color, fontweight="bold",
            ha="center", va="bottom", transform=ax.transAxes, fontfamily=ff)

    # ── タイムラインストリップ ─────────────────────────────────────────
    draw_timeline(fig, [0.01, 0.01, img_w, 0.04],
                  comm_steps, step, total_steps)

    # ── 右パネル共通設定 ───────────────────────────────────────────────
    rx0, rw = 0.57, 0.42
    panel_alpha = 0.90 if is_comm else 0.70

    # ── 右上: 蓄積メッセージ履歴 ──────────────────────────────────────
    msg_y0, msg_h = 0.44, 0.54
    draw_rounded_rect(ax, rx0, msg_y0, rw, msg_h, PANEL_BG, alpha=panel_alpha)

    title_color = TITLE_CLR if is_comm else MUTED_CLR
    ax.text(rx0 + 0.01, msg_y0 + msg_h - 0.025,
            "メッセージ履歴" + (" [通信中]" if is_comm else ""),
            fontsize=10, color=title_color, fontweight="bold",
            transform=ax.transAxes, va="top", ha="left", fontfamily=ff)

    # 蓄積メッセージをステップ別グループで表示 (最新が上・ブロードキャスト集約)
    msg_lines: list[dict] = []
    displayed = accumulated_msgs[:MAX_MSG_DISPLAY * 4]  # 集約前は多めに取得
    # ブロードキャスト集約: (step, from, message) → [to, ...]
    from collections import defaultdict as _dd
    _broadcast: dict = {}
    _order: list = []
    for m in displayed:
        key = (m["step"], m["from"], m.get("message", ""))
        if key not in _broadcast:
            _broadcast[key] = []
            _order.append(key)
        _broadcast[key].append(m["to"])

    lines_added = 0
    prev_step_label = -1
    for key in _order:
        if lines_added >= MAX_MSG_DISPLAY:
            break
        ms, sender, txt = key
        recipients = _broadcast[key]
        if ms != prev_step_label:
            msg_lines.append({
                "text": f"── Step {ms} ──────────────",
                "color": TITLE_CLR if ms == step else MUTED_CLR,
            })
            prev_step_label = ms
            lines_added += 1
        n = len(recipients)
        if n >= 3:
            recv_str = f"全員({n}名)"
        elif n == 2:
            recv_str = f"{recipients[0]},{recipients[1]}"
        else:
            recv_str = str(recipients[0])
        msg_lines.append({
            "text": f"[{sender}→{recv_str}] {txt}",
            "color": _msg_color(txt),
        })
        lines_added += 1

    if not msg_lines:
        msg_lines = [{"text": "メッセージ待機中...", "color": MUTED_CLR}]

    render_text_in_axes(
        fig, [rx0 + 0.005, msg_y0 + 0.01, rw - 0.01, msg_h - 0.05],
        msg_lines, fontsize=7.5, default_color=TEXT_CLR,
    )

    # ── 右下: 現ステップ思考 ───────────────────────────────────────────
    rea_y0, rea_h = 0.03, 0.39
    draw_rounded_rect(ax, rx0, rea_y0, rw, rea_h, PANEL_BG, alpha=0.70)
    ax.text(rx0 + 0.01, rea_y0 + rea_h - 0.025, "思考",
            fontsize=10, color=MUTED_CLR, fontweight="bold",
            transform=ax.transAxes, va="top", ha="left", fontfamily=ff)

    rea_lines: list[dict] = []
    for r in current_reas[:MAX_REA_DISPLAY]:
        rea_lines.append({
            "text": f"[Agent {r.get('id', '?')}]",
            "underline": True,
            "color": TEXT_CLR,
        })
        if r.get("reasoning"):
            rea_lines.append({"text": f"理由: {r['reasoning']}", "color": TEXT_CLR})
        if r.get("memory"):
            rea_lines.append({"text": f"記憶: {r['memory']}", "color": MUTED_CLR})
        rea_lines.append({"text": "", "color": TEXT_CLR})

    if not rea_lines:
        rea_lines = [{"text": "行動理由なし", "color": MUTED_CLR}]

    render_text_in_axes(
        fig, [rx0 + 0.005, rea_y0 + 0.01, rw - 0.01, rea_h - 0.05],
        rea_lines, fontsize=7.5, default_color=TEXT_CLR,
    )


# ---------------------------------------------------------------------------
# メイン
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="火災シミュレーションを均一ステップ型MP4動画に変換する"
    )
    parser.add_argument("data_dir",       type=str)
    parser.add_argument("-o", "--output", type=str, default=None)
    parser.add_argument("--fps",          type=int, default=10)
    parser.add_argument("--dpi",          type=int, default=120)
    parser.add_argument("--spf",          type=int, default=FRAMES_PER_STEP,
                        help="ステップあたりフレーム数 (デフォルト: 3)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"エラー: ディレクトリが見つかりません: {data_dir}")
        return

    output_path = args.output or "simulation.mp4"
    setup_font()

    print("データ読み込み中...")
    frame_map   = load_frame_map(data_dir)
    msg_history = load_message_history(data_dir)
    rea_map     = load_reasoning_map(data_dir)

    if not frame_map:
        print("エラー: フレームデータが見つかりません")
        return

    all_steps   = sorted(frame_map.keys())
    total_steps = all_steps[-1]
    comm_steps  = set(msg_history.keys())
    spf         = args.spf

    total_frames = len(all_steps) * spf
    total_secs   = total_frames / args.fps

    print(f"  フレーム数: {len(all_steps)}  通信ステップ: {len(comm_steps)}")
    print(f"  {spf}フレーム/ステップ × {len(all_steps)}ステップ = {total_frames}フレーム")
    print(f"  推定動画長: {total_secs:.1f}秒 @ {args.fps}fps")
    print(f"出力: {output_path}")

    # 蓄積メッセージリスト: 新しいステップのメッセージが先頭に来る
    accumulated: list[dict] = []

    fig    = plt.figure(figsize=(19.2, 10.8), dpi=args.dpi)
    writer = FFMpegWriter(fps=args.fps,
                          metadata={"title": "Fire Evacuation Simulation"})
    done   = 0

    with writer.saving(fig, output_path, dpi=args.dpi):
        for step in all_steps:
            # このステップのメッセージを先頭に追加 (最新が常に上)
            new_msgs = msg_history.get(step, [])
            if new_msgs:
                accumulated = new_msgs + accumulated

            current_reas = rea_map.get(step, [])

            for _ in range(spf):
                draw_frame_uniform(
                    fig,
                    step,
                    frame_map.get(step),
                    accumulated,
                    current_reas,
                    comm_steps,
                    total_steps,
                )
                writer.grab_frame()
                done += 1

            if step % 10 == 0 or step == total_steps:
                print(f"  Step {step}/{total_steps} ({done}フレーム生成済)")

    print(f"\n完了: {output_path}")
    print(f"  フレーム数: {done}  動画長: {done / args.fps:.1f}秒")


if __name__ == "__main__":
    main()
