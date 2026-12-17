#!/usr/bin/env python3
"""Publication-grade vector SVG figure builder (v3.0 — Wave-2 Hardened)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any


def _hdr(w: int, h: int, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{title}">\n'
        '<style>'
        '.bg{fill:#fff}.panel{fill:#f8fafc;stroke:#cbd5e1;stroke-width:1;rx:8}'
        '.title{font:700 16.5px "Segoe UI",system-ui,sans-serif;fill:#0f172a}'
        '.sub{font:400 11.5px "Segoe UI",system-ui,sans-serif;fill:#475569}'
        '.lbl{font:600 11px "Segoe UI",system-ui,sans-serif;fill:#1e293b}'
        '.val{font:700 10.5px Consolas,monospace;fill:#0f172a}'
        '.grid{stroke:#e2e8f0;stroke-width:1;stroke-dasharray:3,3}'
        '.note{font:400 10.5px "Segoe UI",system-ui,sans-serif;fill:#64748b}'
        '</style>\n'
        f'<rect class="bg" width="{w}" height="{h}" rx="10"/>\n'
    )


def generate_svgs(fig_dir: Path, client: dict[str, Any], tpu: dict[str, Any], sim: dict[str, Any]) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    w, h = 880, 440

    # Fig 1: Multi-Resource Affine PSS/CoW Client Ceiling vs HTTP/2 Pooled Cloud Plane
    out1 = fig_dir / "fig1_client_memory_wall.svg"
    lines = [_hdr(w, h, "Multi-Resource Client Ceiling vs HTTP/2 Pooled Cloud Plane")]
    lines.append('<text x="30" y="36" class="title">Figure 1. Multi-Resource Client Ceiling (RAM + CPU/Thermal + inotify) vs. HTTP/2 Cloud Plane</text>')
    lines.append('<text x="30" y="56" class="sub">Affine PSS/CoW model splitting Local RO Shared-LSP vs RW Isolated-Worktree; Cloud bounded by C_max=10 HTTP/2 pools (1,000 streams)</text>')
    x0, y0, cw, ch = 235, 88, 605, 275
    lines.append(f'<rect x="{x0}" y="{y0}" width="{cw}" height="{ch}" class="panel"/>')
    def sx(val: float) -> float:
        return x0 + (math.log10(max(1.0, min(1000.0, float(val)))) / 3.0) * cw
    for tick in [1, 10, 100, 1000]:
        tx = sx(tick)
        lines.append(f'<line x1="{tx:.1f}" y1="{y0}" x2="{tx:.1f}" y2="{y0+ch}" class="grid"/>')
        lines.append(f'<text x="{tx:.1f}" y="{y0+ch+18}" text-anchor="middle" class="note">{tick:,}</text>')
    lines.append(f'<text x="{x0+cw/2:.1f}" y="{y0+ch+38}" text-anchor="middle" class="lbl">Effective Max Concurrent Workers (log10 scale, capped at 1,000 H2 streams)</text>')
    colors = {
        "max_local_container_eff": ("#dc2626", "Local Container (RAM+CPU)"),
        "max_local_rw_ide_eff": ("#f97316", "Local RW IDE (per-wt LSP)"),
        "max_local_ro_eff": ("#eab308", "Local RO (shared LSP)"),
        "max_cloud_h2_pooled": ("#0284c7", "Cloud Plane (H2 pooled)"),
    }
    row_h = ch / len(client["profiles"])
    for idx, prof in enumerate(client["profiles"]):
        ry = y0 + idx * row_h + 10
        lines.append(f'<text x="{x0-10}" y="{ry+22}" text-anchor="end" class="lbl">{prof["profile"].split(" (")[0]}</text>')
        lines.append(f'<text x="{x0-10}" y="{ry+38}" text-anchor="end" class="note">{int(prof["total_ram_gib"])} GiB / {prof["cpu_cores"]}c ({prof["avail_ram_gib"]:.1f} avail)</text>')
        for bi, (k, (col, _)) in enumerate(colors.items()):
            val = prof[k]
            bx = sx(val) - x0
            by = ry + bi * 13
            lines.append(f'<rect x="{x0}" y="{by:.1f}" width="{max(3.0, bx):.1f}" height="11" fill="{col}" rx="2"/>')
            inside = x0 + bx >= x0 + cw - 65
            tx = x0 + max(3.0, bx) - 6 if inside else x0 + max(3.0, bx) + 6
            lines.append(f'<text x="{tx:.1f}" y="{by+9.5:.1f}" text-anchor="{"end" if inside else "start"}" style="font:700 10px Consolas,monospace;fill:{"#fff" if inside else "#0f172a"};">{val:,}</text>')
    lx = 30
    for col, lbl in colors.values():
        lines.append(f'<rect x="{lx}" y="412" width="12" height="10" fill="{col}" rx="2"/><text x="{lx+17}" y="421" class="note">{lbl}</text>')
        lx += 210
    lines.append("</svg>\n")
    out1.write_text("\n".join(lines), encoding="utf-8")

    # Fig 2: Dual-Roofline Decode (with MoE A2A + Imbalance + INT8+8% W8A8/KV-meta on v6e MXU)
    out2 = fig_dir / "fig2_tpu_hbm_advantage.svg"
    lines = [_hdr(w, h, "Dual-Roofline Decode Throughput")]
    lines.append('<text x="30" y="36" class="title">Figure 2. Dual-Roofline Decode (HBM BW + FLOPs + TP AllReduce + MoE All-to-All)</text>')
    lines.append('<text x="30" y="56" class="sub">75% HBM BW, MoE A2A 2.56ms + 1.25x imbalance + 25% grouped-GEMM MFU, INT8+8% W8A8/KV-meta (native v6e MXU; FP8 on TPU7x Ironwood)</text>')
    picks = [
        ("v5p_dense70b_bf16", "Stateful 346k (long ReAct)", "v5p BF16 Dense | Stateful 346k", "#dc2626"),
        ("v5p_dense70b_bf16", "Stateful 64k (median IDE)", "v5p BF16 Dense | Stateful 64k", "#f97316"),
        ("v5p_dense70b_bf16", "Cloud Wave (64k+8k)", "v5p BF16 Dense | Wave 64k+8k", "#0284c7"),
        ("v6e_dense70b_fp8", "Stateful 346k (long ReAct)", "v6e INT8 Dense | Stateful 346k", "#b91c1c"),
        ("v6e_dense70b_fp8", "Cloud Wave (64k+8k)", "v6e INT8 Dense | Wave 64k+8k", "#0d9488"),
        ("v6e_moe128b_fp8", "Stateful 346k (MoE long)", "v6e INT8 MoE | Stateful 346k", "#991b1b"),
        ("v6e_moe128b_fp8", "Stateful 64k (MoE median)", "v6e INT8 MoE | Stateful 64k", "#ea580c"),
        ("v6e_moe128b_fp8", "Cloud Wave (64k+8k, MoE)", "v6e INT8 MoE | Wave 64k+8k", "#2563eb"),
    ]
    items = []
    for sk, sc, lbl, col in picks:
        row = next(r for r in tpu["rows"] if r["spec_key"] == sk and r["scenario"] == sc)
        items.append((lbl, row["agg_decode_tok_s"], row["b_max"], row["bottleneck"], col))
    x0, y0, cw, ch = 260, 86, 580, 295
    lines.append(f'<rect x="{x0}" y="{y0}" width="{cw}" height="{ch}" class="panel"/>')
    max_v = max(it[1] for it in items) * 1.15
    step_t = 1000
    for tick in range(0, int(max_v) + 1, step_t):
        tx = x0 + (tick / max_v) * cw
        lines.append(f'<line x1="{tx:.1f}" y1="{y0}" x2="{tx:.1f}" y2="{y0+ch}" class="grid"/>')
        lines.append(f'<text x="{tx:.1f}" y="{y0+ch+18}" text-anchor="middle" class="note">{tick:,}</text>')
    lines.append(f'<text x="{x0+cw/2:.1f}" y="{y0+ch+37}" text-anchor="middle" class="lbl">Physically Realizable Aggregate Decode Throughput (tok/s)</text>')
    rh = ch / len(items)
    for i, (lbl, val, bmax, bn, col) in enumerate(items):
        ry = y0 + i * rh + 6
        bh = rh - 12
        bw = (val / max_v) * cw
        lines.append(f'<text x="{x0-10}" y="{ry+bh*0.72:.1f}" text-anchor="end" class="lbl">{lbl}</text>')
        lines.append(f'<rect x="{x0}" y="{ry:.1f}" width="{max(3.0, bw):.1f}" height="{bh:.1f}" fill="{col}" rx="3"/>')
        tag = "COMP" if bn == "COMPUTE_ROOFLINE" else "HBM"
        txt = f"{val:,.0f} tok/s (B={bmax}, {tag})"
        inside = bw >= cw - 175
        tx = x0 + bw - 8 if inside else x0 + bw + 8
        lines.append(f'<text x="{tx:.1f}" y="{ry+bh*0.72:.1f}" text-anchor="{"end" if inside else "start"}" style="font:700 10px Consolas,monospace;fill:{"#fff" if inside else "#0f172a"};">{txt}</text>')
    e2e = tpu["e2e_prefill_decode_reduce"]
    lines.append(
        f'<text x="30" y="425" class="note">Full E2E (O(L^2) prefill + decode + Stage-2 reduce): '
        f'v5p Dense {e2e["v5p_long91_8k_mfu50"]["speedup_vs_sf_rho100_x"]}x-{e2e["v5p_long91_8k_mfu50"]["speedup_vs_sf_rho85_x"]}x; '
        f'v6e MoE {e2e["moe_long91_8k_mfu35"]["speedup_vs_sf_rho100_x"]}x-{e2e["moe_long91_8k_mfu35"]["speedup_vs_sf_rho85_x"]}x fewer TPU-s.</text>'
    )
    lines.append("</svg>\n")
    out2.write_text("\n".join(lines), encoding="utf-8")

    # Fig 3: Multi-Tenant M/G/c Discrete-Event Queue Wave Turnaround (q=0.98 + Stage-2 Reduce)
    out3 = fig_dir / "fig3_missing_middle_waves.svg"
    lines = [_hdr(w, h, "Multi-Tenant Priority-Batch DES Wave Turnaround")]
    lines.append('<text x="30" y="36" class="title">Figure 3. Priority-Batch DES Wave P95 Turnaround (5,000 Arrivals, 500 Warm-Up, Preemption + Reduce)</text>')
    lines.append('<text x="30" y="56" class="sub">8-replica v6e INT8 MoE pool: Daytime Peak (15% spare, 45% T2 util, 25% eviction) vs Off-Peak (35% spare, 25% util)</text>')
    x0, y0, cw, ch = 95, 90, 745, 255
    lines.append(f'<rect x="{x0}" y="{y0}" width="{cw}" height="{ch}" class="panel"/>')
    def sy(sec: float) -> float:
        return y0 + ch - ((max(1.0, min(5.0, math.log10(max(10.0, sec)))) - 1.0) / 4.0) * ch
    for sec, lbl in [(10, "10s"), (60, "1 min"), (300, "5 min"), (3600, "1 hr"), (86400, "24 hr (Batch)")]:
        ty = sy(sec)
        lines.append(f'<line x1="{x0}" y1="{ty:.1f}" x2="{x0+cw}" y2="{ty:.1f}" class="grid"/>')
        lines.append(f'<text x="{x0-8}" y="{ty+4:.1f}" text-anchor="end" class="note">{lbl}</text>')
    yb = sy(86400)
    lines.append(f'<line x1="{x0}" y1="{yb:.1f}" x2="{x0+cw}" y2="{yb:.1f}" stroke="#dc2626" stroke-width="2" stroke-dasharray="6,4"/>')
    lines.append(f'<text x="{x0+cw-10}" y="{yb-6:.1f}" text-anchor="end" style="font:700 11px Segoe UI,sans-serif;fill:#dc2626;">Gemini Batch API 24h Target Turnaround (non-SLA, async offline)</text>')

    pk = sim["v6e_moe_peak15"]["waves"]
    op = sim["v6e_moe_offpeak35"]["waves"]
    dn = sim["v5p_dense_offpeak35"]["waves"]
    xs = [x0 + 55 + i * ((cw - 110) / (len(pk) - 1)) for i in range(len(pk))]
    lines.append(f'<polyline fill="none" stroke="#f97316" stroke-width="2.5" points="{" ".join(f"{xs[i]:.1f},{sy(dn[i]["p95_q98_s"]):.1f}" for i in range(len(pk)))}"/>')
    lines.append(f'<polyline fill="none" stroke="#dc2626" stroke-width="2.5" stroke-dasharray="5,3" points="{" ".join(f"{xs[i]:.1f},{sy(pk[i]["p95_q98_s"]):.1f}" for i in range(len(pk)))}"/>')
    lines.append(f'<polyline fill="none" stroke="#0284c7" stroke-width="3" points="{" ".join(f"{xs[i]:.1f},{sy(op[i]["p95_q98_s"]):.1f}" for i in range(len(pk)))}"/>')
    for i in range(len(pk)):
        cx = xs[i]
        lines.append(f'<text x="{cx:.1f}" y="{y0+ch+20}" text-anchor="middle" class="lbl">K={pk[i]["wave_k"]}</text>')
        lines.append(f'<circle cx="{cx:.1f}" cy="{sy(op[i]["p95_q98_s"]):.1f}" r="4.5" fill="#0284c7"/>')
        lines.append(f'<circle cx="{cx:.1f}" cy="{sy(pk[i]["p95_q98_s"]):.1f}" r="4" fill="#dc2626"/>')
        lines.append(f'<text x="{cx:.1f}" y="{sy(op[i]["p95_q98_s"])+16:.1f}" text-anchor="middle" class="val">{op[i]["p95_q98_s"]:.0f}s</text>')
        lines.append(f'<text x="{cx:.1f}" y="{sy(pk[i]["p95_q98_s"])-8:.1f}" text-anchor="middle" class="note">{pk[i]["p95_q98_s"]:.0f}s</text>')
    lines.append(f'<text x="{x0+cw/2:.1f}" y="{y0+ch+40}" text-anchor="middle" class="lbl">Parallel Cloud Stateless Workers per Wave (K, q=0.98 + Stage-2 Reduce)</text>')
    lines.append('<rect x="55" y="400" width="14" height="4" fill="#0284c7"/><text x="75" y="406" class="note">v6e MoE Off-Peak (35% spare)</text>')
    lines.append('<rect x="285" y="400" width="14" height="4" fill="#dc2626"/><text x="305" y="406" class="note">v6e MoE Daytime Peak (15% spare)</text>')
    lines.append('<rect x="545" y="400" width="14" height="4" fill="#f97316"/><text x="565" y="406" class="note">v5p Dense Off-Peak (35% spare)</text>')
    lines.append("</svg>\n")
    out3.write_text("\n".join(lines), encoding="utf-8")
    return [out1.name, out2.name, out3.name]
