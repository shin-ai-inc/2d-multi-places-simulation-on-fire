"""
Emergent Role Detector — コミュニケーショングラフからエージェント役割を検出する。

実行した火災シミュレーションの messages.jsonl を分析し、
通信グラフ上の次数・タイミング・中継パターンから役割を帰納的に決定する。

役割体系 (5種類):
  pioneer    : 最初に火災情報を発信したエージェント
  hub        : 送信・受信ともに多く情報の中心となったエージェント
  broadcaster: 主に送信、受信が少ない — 情報発信役
  relay      : 受信後に再転送 — 情報中継役
  listener   : 受信のみ、発信なし — 情報受取役
  evacuee    : 通信なし — 自力避難

使い方:
    from emergent_role_detector import detect_roles
    result = detect_roles(messages_path, num_agents)
    # result.roles: {agent_id: RoleInfo}
    # result.edges: [(step, from_id, to_id)]
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# 定数
# ---------------------------------------------------------------------------

ROLE_COLORS: Dict[str, str] = {
    "pioneer":     "#f97316",   # オレンジ   — 先駆者
    "hub":         "#a855f7",   # 紫         — 中継拠点
    "broadcaster": "#22c55e",   # 緑         — 発信役
    "relay":       "#3b82f6",   # 青         — 中継役
    "listener":    "#64748b",   # グレー     — 受信役
    "evacuee":     "#374151",   # 暗灰       — 自力避難
}

ROLE_LABELS_JA: Dict[str, str] = {
    "pioneer":     "先駆者",
    "hub":         "情報拠点",
    "broadcaster": "発信役",
    "relay":       "中継役",
    "listener":    "受信役",
    "evacuee":     "自力避難",
}

ROLE_PRIORITY: Dict[str, int] = {
    "pioneer":     5,
    "hub":         4,
    "broadcaster": 3,
    "relay":       2,
    "listener":    1,
    "evacuee":     0,
}


# ---------------------------------------------------------------------------
# データクラス
# ---------------------------------------------------------------------------

@dataclass
class RoleInfo:
    agent_id: int
    role: str
    color: str
    label_ja: str
    out_degree: int = 0
    in_degree: int = 0
    first_send_step: Optional[int] = None
    first_recv_step: Optional[int] = None
    sent_to: List[int] = field(default_factory=list)
    recv_from: List[int] = field(default_factory=list)

    @property
    def total_degree(self) -> int:
        return self.out_degree + self.in_degree


@dataclass
class RoleDetectionResult:
    roles: Dict[int, RoleInfo]
    edges: List[Tuple[int, int, int]]       # (step, from_id, to_id)
    edges_by_step: Dict[int, List[Tuple[int, int]]]   # step → [(from, to)]
    num_agents: int

    def agents_by_role(self, role: str) -> List[int]:
        return sorted(
            [aid for aid, r in self.roles.items() if r.role == role],
        )

    def role_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = defaultdict(int)
        for r in self.roles.values():
            counts[r.role] += 1
        return dict(counts)

    def active_edges_at(self, step: int) -> List[Tuple[int, int]]:
        return self.edges_by_step.get(step, [])


# ---------------------------------------------------------------------------
# メイン検出ロジック
# ---------------------------------------------------------------------------

def detect_roles(
    messages_path: Path | str,
    num_agents: int,
    hub_threshold_out: int = 4,
    hub_threshold_in: int = 2,
    pioneer_min_out: int = 1,
) -> RoleDetectionResult:
    """messages.jsonl を読み込み、各エージェントの創発的役割を決定する。

    アルゴリズム:
      1. 通信グラフを構築 (out_degree, in_degree, タイムライン)
      2. 「先駆者」= 最初のステップに送信したエージェント
      3. 「情報拠点」= out >= hub_threshold_out AND in >= hub_threshold_in
      4. 「発信役」= out > 0 AND in == 0 (先駆者でない場合)
      5. 「中継役」= out > 0 AND in > 0 (先駆者・拠点でない)
      6. 「受信役」= out == 0 AND in > 0
      7. 「自力避難」= 通信なし (out == 0 AND in == 0)

    役割は相互排他的でない場合、優先度の高い役割を採用する。
    """
    messages_path = Path(messages_path)

    # --- データ読み込み ---
    raw: List[dict] = []
    if messages_path.exists():
        with open(messages_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    raw.append(json.loads(line))

    # --- グラフ統計構築 ---
    out_deg: Dict[int, int] = defaultdict(int)
    in_deg: Dict[int, int] = defaultdict(int)
    first_send: Dict[int, int] = {}
    first_recv: Dict[int, int] = {}
    sent_to: Dict[int, List[int]] = defaultdict(list)
    recv_from: Dict[int, List[int]] = defaultdict(list)
    edges: List[Tuple[int, int, int]] = []
    edges_by_step: Dict[int, List[Tuple[int, int]]] = defaultdict(list)

    for msg in raw:
        s, frm, to = int(msg["step"]), int(msg["from"]), int(msg["to"])
        out_deg[frm] += 1
        in_deg[to] += 1
        if frm not in first_send:
            first_send[frm] = s
        if to not in first_recv:
            first_recv[to] = s
        sent_to[frm].append(to)
        recv_from[to].append(frm)
        edges.append((s, frm, to))
        edges_by_step[s].append((frm, to))

    # 最初に送信したステップを特定 → 全送信エージェントのうち最小ステップ
    earliest_step = min(first_send.values()) if first_send else None

    # --- 役割割り当て ---
    roles: Dict[int, RoleInfo] = {}
    for aid in range(num_agents):
        o = out_deg.get(aid, 0)
        i = in_deg.get(aid, 0)

        # 役割を候補リストで優先度評価
        candidates: List[str] = []

        # Pioneer: 最初のステップに送信
        if o >= pioneer_min_out and first_send.get(aid) == earliest_step:
            candidates.append("pioneer")

        # Hub: 送受信ともに閾値以上
        if o >= hub_threshold_out and i >= hub_threshold_in:
            candidates.append("hub")

        # Broadcaster: 送信あり・受信なし
        if o > 0 and i == 0:
            candidates.append("broadcaster")

        # Relay: 送受信両方あり（先駆者・拠点でない場合もここに入る）
        if o > 0 and i > 0:
            candidates.append("relay")

        # Listener: 受信のみ
        if o == 0 and i > 0:
            candidates.append("listener")

        # Evacuee: 通信なし
        if o == 0 and i == 0:
            candidates.append("evacuee")

        # 最高優先度を採用
        best_role = max(candidates, key=lambda r: ROLE_PRIORITY[r]) if candidates else "evacuee"

        roles[aid] = RoleInfo(
            agent_id=aid,
            role=best_role,
            color=ROLE_COLORS[best_role],
            label_ja=ROLE_LABELS_JA[best_role],
            out_degree=o,
            in_degree=i,
            first_send_step=first_send.get(aid),
            first_recv_step=first_recv.get(aid),
            sent_to=sent_to.get(aid, []),
            recv_from=recv_from.get(aid, []),
        )

    return RoleDetectionResult(
        roles=roles,
        edges=edges,
        edges_by_step=dict(edges_by_step),
        num_agents=num_agents,
    )


# ---------------------------------------------------------------------------
# CLI (単体実行 / デバッグ用)
# ---------------------------------------------------------------------------

def _print_summary(result: RoleDetectionResult) -> None:
    print("\n=== 創発的ロール検出結果 ===")
    print(f"エージェント総数 : {result.num_agents}")
    print(f"総通信エッジ数   : {len(result.edges)}")
    print()

    counts = result.role_counts()
    order = ["pioneer", "hub", "broadcaster", "relay", "listener", "evacuee"]
    for role in order:
        n = counts.get(role, 0)
        label = ROLE_LABELS_JA[role]
        agents = result.agents_by_role(role)
        bar = "█" * n
        print(f"  {label:8s} ({role:11s}) [{bar:<15s}] {n:2d}人  {agents}")

    print()
    print("=== エージェント詳細 ===")
    for aid, info in sorted(result.roles.items()):
        print(
            f"  Agent {aid:2d}: {info.label_ja:6s}  "
            f"送信={info.out_degree}  受信={info.in_degree}  "
            f"初送信ステップ={info.first_send_step}"
        )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="火災シミュレーション創発的ロール検出")
    parser.add_argument("data_dir", nargs="?", default=None, help="データディレクトリ")
    parser.add_argument("--num-agents", type=int, default=15)
    args = parser.parse_args()

    if args.data_dir:
        msg_path = Path(args.data_dir) / "messages.jsonl"
    else:
        # デフォルト: スクリプトの2階層上の output/
        msg_path = Path(__file__).parent.parent / "output" / "messages.jsonl"

    result = detect_roles(msg_path, num_agents=args.num_agents)
    _print_summary(result)
