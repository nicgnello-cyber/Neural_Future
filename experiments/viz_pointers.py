"""Mechanistic Shift-Attention & NTM Bookmark Pointer Visualizer for NeuroSleep.

Extracts exact per-step pointer distributions `alpha_t` and bookmark registers `m_t`
directly from `MathNet.prefill_cache()` / `decode_step()` (zero model modification,
100% faithful to greedy inference) and writes:
  1. A crisp terminal trace of the sharpest learned pointer heads per prompt.
  2. A self-contained interactive HTML dashboard with a Tape Player + 2D Attention Heatmaps
     across all Shift+Bookmark heads (Block 0 and Block 2).

Usage:
  python -m experiments.viz_pointers --ckpt runs/final_unified_v4_step9/seed-1/model.pt --out runs/final_unified_v4_step9/pointer_viz.html
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from experiments.dialogo import verify_reply, Reply
from neurosleep.models import MathNet, ShiftTransformerBlock
from neurosleep.train import load_checkpoint
from neurosleep.vocab import END, ID_TO_TOKEN, VOCAB_SIZE, decode_tokens, encode_prompt


DEFAULT_PROMPTS: list[tuple[str, str]] = [
    ("Addizione OOD 8+8", "somma 48729185 91854327"),
    ("Moltiplicazione OOD 9x1", "moltiplica 123456789 7"),
    ("Logica Booleana annidata", "logica non ( ( falso implica vero ) o falso )"),
    ("Deduzione OOD 5 salti + distrattore", "deduci d implica f ; b implica c ; g implica h ; a implica b ; c implica d ; f implica k ; a ? k"),
    ("Algebra lineare (subroutine)", "risolvi 3 * x + 5 = 26"),
    ("Ordinamento (Selection Sort)", "ordina { 18 , 3 , 25 , 7 }"),
    ("MCD Euclideo ricorsivo", "mcd 48 18"),
]


def _tok_label(tid: int) -> str:
    return ID_TO_TOKEN[tid] if 0 <= tid < VOCAB_SIZE else f"<{tid}>"


@torch.no_grad()
def trace_pointers(model: MathNet, prompt_text: str, device: str = "cpu",
                   max_new: int = 160) -> dict[str, Any]:
    """Run greedy incremental decode while recording exact `alpha_t` and `m_t` for every Shift block."""
    model.eval()
    q = encode_prompt(prompt_text)
    shift_indices = [i for i, b in enumerate(model.blocks) if isinstance(b, ShiftTransformerBlock)]
    x = torch.tensor([q], dtype=torch.long, device=device)
    logits, cache = model.prefill_cache(x)

    gen_tokens: list[int] = []
    # For each shift block index -> list over decode steps of [H, T_cur] arrays
    alphas: dict[int, list[list[list[float]]]] = {bi: [] for bi in shift_indices}
    bookmarks: dict[int, list[list[list[float]]]] = {bi: [] for bi in shift_indices}
    bookmarks2: dict[int, list[list[list[float]]]] = {bi: [] for bi in shift_indices}

    # Step 0 prediction comes from prefill (position q_len - 1 = '=')
    for step in range(max_new):
        nxt = int(logits.argmax(dim=-1)[0].item())
        gen_tokens.append(nxt)
        # Snapshot the alpha & bookmark(s) that produced this prediction
        for bi in shift_indices:
            bc = cache["blocks"][bi]
            a_mat = bc["alpha_prev"][0].float().cpu().tolist()  # [H, T_cur]
            m_mat = bc["m_prev"][0].float().cpu().tolist()
            m2_mat = bc.get("m2_prev", bc["m_prev"])[0].float().cpu().tolist()
            alphas[bi].append([[round(v, 4) for v in row] for row in a_mat])
            bookmarks[bi].append([[round(v, 4) for v in row] for row in m_mat])
            bookmarks2[bi].append([[round(v, 4) for v in row] for row in m2_mat])
        if nxt == END:
            break
        logits = model.decode_step(torch.tensor([nxt], dtype=torch.long, device=device), cache)

    full_ids = q + gen_tokens
    full_labels = [_tok_label(t) for t in full_ids]
    reply = Reply(
        prompt_text=prompt_text,
        raw_tokens=gen_tokens,
        final_display=decode_tokens(gen_tokens, show_work=False),
        work_display=decode_tokens(gen_tokens, show_work=True),
    )
    ok, detail = verify_reply(reply)

    # Rank heads by algorithmic sharpness & pointer motion (max weight * distinct attended positions)
    head_rankings: dict[str, list[dict[str, Any]]] = {}
    for bi in shift_indices:
        n_heads = len(alphas[bi][0]) if alphas[bi] else 0
        rows = []
        for h in range(n_heads):
            peaks = []
            max_ws = []
            for st in alphas[bi]:
                row = st[h]
                best_j = max(range(len(row)), key=lambda j: row[j])
                peaks.append(best_j)
                max_ws.append(row[best_j])
            mean_sharp = sum(max_ws) / max(len(max_ws), 1)
            unique_pos = len(set(peaks))
            score = mean_sharp * (unique_pos ** 0.5)
            rows.append(dict(
                head=h,
                mean_sharp=round(mean_sharp, 3),
                unique_positions=unique_pos,
                score=round(score, 3),
                peaks=peaks,
                peak_weights=[round(w, 3) for w in max_ws],
            ))
        rows.sort(key=lambda r: r["score"], reverse=True)
        head_rankings[str(bi)] = rows

    return dict(
        prompt=prompt_text,
        q_len=len(q),
        full_tokens=full_labels,
        gen_len=len(gen_tokens),
        final_display=reply.final_display,
        work_display=reply.work_display,
        ok=ok,
        detail=detail,
        shift_blocks=shift_indices,
        alphas={str(bi): alphas[bi] for bi in shift_indices},
        bookmarks={str(bi): bookmarks[bi] for bi in shift_indices},
        bookmarks2={str(bi): bookmarks2[bi] for bi in shift_indices},
        head_rankings=head_rankings,
    )


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>NeuroSleep · Shift-Attention &amp; Bookmark Pointer Visualizer</title>
<style>
  :root {
    --bg: #0f172a; --panel: #1e293b; --panel2: #162032; --border: #334155;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8; --ok: #34d399; --err: #f87171;
    --bm: #c084fc;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: 'Segoe UI', system-ui, sans-serif; background: var(--bg); color: var(--text); }
  header { padding: 18px 26px; background: linear-gradient(90deg, #0b1222, #172554); border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
  header h1 { margin: 0; font-size: 20px; letter-spacing: 0.3px; }
  header .meta { font-size: 13px; color: var(--muted); }
  main { max-width: 1360px; margin: 0 auto; padding: 18px 22px 40px; }
  .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }
  .tab { background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 8px 13px; cursor: pointer; font-size: 13px; transition: all .15s; }
  .tab:hover { border-color: var(--accent); }
  .tab.active { background: #1d4ed8; border-color: #60a5fa; font-weight: 600; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; margin-bottom: 16px; }
  .row { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; }
  .badge { padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; }
  .badge.ok { background: rgba(52,211,153,0.16); color: var(--ok); border: 1px solid rgba(52,211,153,0.4); }
  .badge.err { background: rgba(248,113,113,0.16); color: var(--err); border: 1px solid rgba(248,113,113,0.4); }
  .mono { font-family: 'Cascadia Code', Consolas, monospace; font-size: 13px; }
  .controls { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; margin-bottom: 14px; }
  select, button { background: var(--panel2); color: var(--text); border: 1px solid var(--border); border-radius: 7px; padding: 6px 11px; font-size: 13px; cursor: pointer; }
  button:hover { border-color: var(--accent); }
  input[type=range] { width: 260px; accent-color: var(--accent); }
  .tape { display: flex; flex-wrap: wrap; gap: 5px; padding: 12px; background: var(--panel2); border-radius: 10px; border: 1px solid var(--border); }
  .tok { padding: 5px 8px; border-radius: 6px; font-family: Consolas, monospace; font-size: 13px; position: relative; border: 1px solid rgba(148,163,184,0.22); transition: transform .1s; min-width: 26px; text-align: center; }
  .tok.pfx { border-bottom: 2px solid #60a5fa; }
  .tok.ans { border-bottom: 2px solid #34d399; }
  .tok.cur { outline: 2px solid #fbbf24; transform: scale(1.1); z-index: 2; font-weight: 700; }
  .tok .sub { display: block; font-size: 9px; color: #cbd5e1; opacity: 0.85; margin-top: 2px; }
  .grid2 { display: grid; grid-template-columns: 1fr 310px; gap: 16px; }
  @media (max-width: 980px) { .grid2 { grid-template-columns: 1fr; } }
  .hm-wrap { overflow: auto; background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 10px; }
  canvas { display: block; }
  .head-list { display: flex; flex-direction: column; gap: 6px; max-height: 430px; overflow-y: auto; }
  .head-item { background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; cursor: pointer; display: flex; justify-content: space-between; font-size: 12.5px; }
  .head-item.active { border-color: var(--accent); background: rgba(56,189,248,0.14); }
  .legend { font-size: 12px; color: var(--muted); margin-top: 8px; }
</style>
</head>
<body>
<header>
  <div>
    <h1>NeuroSleep · Visualizzatore Puntatori Shift-Attention &amp; Bookmark</h1>
    <div class="meta" id="metaLine"></div>
  </div>
</header>
<main>
  <div class="tabs" id="promptTabs"></div>

  <div class="card">
    <div class="row" style="justify-content:space-between; margin-bottom:8px;">
      <div><span style="color:var(--muted);font-size:12px;">DOMANDA:</span> <span class="mono" id="qText"></span></div>
      <div id="verdictBadge"></div>
    </div>
    <div style="font-size:13px; color:var(--muted); margin-bottom:4px;">Traccia generata autonomamente dalla rete:</div>
    <div class="mono" id="workText" style="color:#a7f3d0; word-break:break-word;"></div>
  </div>

  <div class="card">
    <div class="controls">
      <label>Blocco Shift:
        <select id="blockSel"></select>
      </label>
      <label>Segnale:
        <select id="sigSel">
          <option value="alphas">Puntatore alpha_t (attenzione Shift)</option>
          <option value="bookmarks">Registro Bookmark m1_t (memoria 1)</option>
          <option value="bookmarks2">Registro Bookmark m2_t (memoria 2 · v5)</option>
        </select>
      </label>
      <button id="playBtn">▶ Play</button>
      <button id="prevBtn">◀</button>
      <button id="nextBtn">▶</button>
      <input type="range" id="stepSlider" min="0" max="0" value="0" />
      <span class="mono" id="stepInfo"></span>
    </div>
    <div style="font-size:12px;color:var(--muted);margin-bottom:6px;">
      Nastro completo (bordo blu = prompt, bordo verde = risposta generata, bordo giallo = token previsto a questo passo; intensità colore = peso di attenzione del puntatore):
    </div>
    <div class="tape" id="tapeView"></div>
  </div>

  <div class="grid2">
    <div class="card">
      <div style="font-weight:600;margin-bottom:8px;">Heatmap 2D · Passo di generazione (righe) × Posizione sul nastro (colonne)</div>
      <div class="hm-wrap"><canvas id="hmCanvas"></canvas></div>
      <div class="legend">Le diagonali nette indicano scansioni algoritmiche pure (shift LEFT -1 / RIGHT +1); i salti verticali indicano ricerche per contenuto (es. regole di <code>deduci</code> o parentesi di <code>logica</code>).</div>
    </div>
    <div class="card">
      <div style="font-weight:600;margin-bottom:8px;">Classifica Teste del Blocco (per nitidezza × mobilità)</div>
      <div class="head-list" id="headList"></div>
    </div>
  </div>
</main>
<script>
const DATA = __PAYLOAD_JSON__;
document.getElementById("metaLine").textContent =
  `Checkpoint: ${DATA.ckpt} · Architettura: ${DATA.arch} · Parametri: ${(DATA.params/1e6).toFixed(2)}M · Vocabolario: ${DATA.vocab_size} token`;

let curIdx = 0, curBlock = null, curHead = 0, curSig = "alphas", curStep = 0, timer = null;

function initPrompt(idx) {
  stopPlay();
  curIdx = idx;
  const item = DATA.items[idx];
  document.querySelectorAll(".tab").forEach((el, i) => el.classList.toggle("active", i === idx));
  document.getElementById("qText").textContent = item.prompt;
  document.getElementById("workText").textContent = item.work_display;
  document.getElementById("verdictBadge").innerHTML = item.ok
    ? `<span class="badge ok">✓ Esatta (${item.final_display})</span>`
    : `<span class="badge err">✗ ${item.final_display} (${item.detail})</span>`;

  const bSel = document.getElementById("blockSel");
  bSel.innerHTML = "";
  item.shift_blocks.forEach(bi => {
    const opt = document.createElement("option");
    opt.value = String(bi);
    opt.textContent = `Blocco ${bi} (${item.head_rankings[String(bi)].length} teste)`;
    bSel.appendChild(opt);
  });
  curBlock = String(item.shift_blocks[0]);
  curHead = item.head_rankings[curBlock][0].head;
  curStep = 0;
  const slider = document.getElementById("stepSlider");
  slider.max = Math.max(0, item.gen_len - 1);
  slider.value = 0;
  renderHeadList();
  renderAll();
}

function renderHeadList() {
  const item = DATA.items[curIdx];
  const list = document.getElementById("headList");
  list.innerHTML = "";
  item.head_rankings[curBlock].forEach(r => {
    const div = document.createElement("div");
    div.className = "head-item" + (r.head === curHead ? " active" : "");
    div.innerHTML = `<span><b>Head ${r.head}</b></span><span class="mono">sharp=${r.mean_sharp.toFixed(2)} · pos=${r.unique_positions}</span>`;
    div.onclick = () => { curHead = r.head; renderHeadList(); renderAll(); };
    list.appendChild(div);
  });
}

function renderTape() {
  const item = DATA.items[curIdx];
  const mat = item[curSig][curBlock];
  const weights = mat[curStep][curHead];
  const predPos = item.q_len + curStep;
  const predTok = item.full_tokens[predPos] || "";
  const bestJ = weights.reduce((best, w, j) => w > weights[best] ? j : best, 0);
  document.getElementById("stepInfo").textContent =
    `step ${curStep + 1}/${item.gen_len} · emette "${predTok}" ← guarda [${bestJ}] "${item.full_tokens[bestJ]}" (${(weights[bestJ]*100).toFixed(0)}%)`;

  const tape = document.getElementById("tapeView");
  tape.innerHTML = "";
  const rgb = curSig === "alphas" ? "56,189,248" : "192,132,252";
  item.full_tokens.forEach((tok, j) => {
    if (j > predPos) return;
    const w = j < weights.length ? weights[j] : 0;
    const div = document.createElement("div");
    div.className = "tok " + (j < item.q_len ? "pfx" : "ans") + (j === predPos ? " cur" : "");
    div.style.background = `rgba(${rgb}, ${Math.min(0.92, w * 0.95).toFixed(3)})`;
    div.title = `pos ${j}: "${tok}" · peso ${(w*100).toFixed(1)}%`;
    div.innerHTML = `${tok}<span class="sub">${w >= 0.05 ? Math.round(w*100)+'%' : j}</span>`;
    tape.appendChild(div);
  });
}

function renderHeatmap() {
  const item = DATA.items[curIdx];
  const mat = item[curSig][curBlock];
  const rows = mat.length;
  const cols = item.full_tokens.length;
  const cell = Math.max(10, Math.min(20, Math.floor(820 / Math.max(cols, 1))));
  const padL = 56, padT = 32;
  const canvas = document.getElementById("hmCanvas");
  canvas.width = padL + cols * cell + 12;
  canvas.height = padT + rows * cell + 12;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#0b1222";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.font = `${Math.min(11, cell - 1)}px Consolas, monospace`;
  ctx.textAlign = "center";

  // Column token labels
  for (let j = 0; j < cols; j++) {
    ctx.fillStyle = j < item.q_len ? "#93c5fd" : "#6ee7b7";
    ctx.fillText(item.full_tokens[j].slice(0, 3), padL + j * cell + cell / 2, padT - 8);
  }
  const isBm = curSig === "bookmarks";
  for (let t = 0; t < rows; t++) {
    const y = padT + t * cell;
    ctx.fillStyle = t === curStep ? "#fbbf24" : "#cbd5e1";
    ctx.textAlign = "right";
    ctx.fillText(`${t+1}:${item.full_tokens[item.q_len + t].slice(0,4)}`, padL - 6, y + cell * 0.78);
    const wRow = mat[t][curHead];
    for (let j = 0; j < wRow.length; j++) {
      const w = wRow[j];
      ctx.fillStyle = isBm
        ? `rgba(192,132,252,${Math.min(1, w * 1.15).toFixed(3)})`
        : `rgba(56,189,248,${Math.min(1, w * 1.15).toFixed(3)})`;
      ctx.fillRect(padL + j * cell + 0.5, y + 0.5, cell - 1, cell - 1);
    }
    if (t === curStep) {
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(padL, y, cols * cell, cell);
    }
  }
  // Vertical divider at q_len
  ctx.strokeStyle = "rgba(251,191,36,0.55)";
  ctx.beginPath();
  ctx.moveTo(padL + item.q_len * cell, padT);
  ctx.lineTo(padL + item.q_len * cell, padT + rows * cell);
  ctx.stroke();
}

function renderAll() { renderTape(); renderHeatmap(); }
function stopPlay() { if (timer) { clearInterval(timer); timer = null; document.getElementById("playBtn").textContent = "▶ Play"; } }

const tabs = document.getElementById("promptTabs");
DATA.items.forEach((it, idx) => {
  const b = document.createElement("button");
  b.className = "tab";
  b.textContent = `${it.ok ? "✓" : "✗"} ${it.title}`;
  b.onclick = () => initPrompt(idx);
  tabs.appendChild(b);
});

document.getElementById("blockSel").onchange = e => {
  curBlock = e.target.value;
  curHead = DATA.items[curIdx].head_rankings[curBlock][0].head;
  renderHeadList(); renderAll();
};
document.getElementById("sigSel").onchange = e => { curSig = e.target.value; renderAll(); };
document.getElementById("stepSlider").oninput = e => { curStep = Number(e.target.value); renderAll(); };
document.getElementById("prevBtn").onclick = () => { stopPlay(); curStep = Math.max(0, curStep - 1); document.getElementById("stepSlider").value = curStep; renderAll(); };
document.getElementById("nextBtn").onclick = () => { stopPlay(); curStep = Math.min(DATA.items[curIdx].gen_len - 1, curStep + 1); document.getElementById("stepSlider").value = curStep; renderAll(); };
document.getElementById("playBtn").onclick = () => {
  if (timer) { stopPlay(); return; }
  document.getElementById("playBtn").textContent = "⏸ Pausa";
  timer = setInterval(() => {
    const maxS = DATA.items[curIdx].gen_len - 1;
    curStep = curStep >= maxS ? 0 : curStep + 1;
    document.getElementById("stepSlider").value = curStep;
    renderAll();
  }, 420);
};

initPrompt(0);
</script>
</body>
</html>
"""


def main() -> None:
    p = argparse.ArgumentParser(description="Visualize Shift-Attention & Bookmark pointers of a NeuroSleep checkpoint.")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--prompt", type=str, action="append", default=None, help="Optional custom prompt(s)")
    args = p.parse_args()

    model, tcfg, _ = load_checkpoint(args.ckpt, device=args.device)
    if args.prompt:
        prompts = [(f"Custom {i+1}", pr) for i, pr in enumerate(args.prompt)]
    else:
        prompts = list(DEFAULT_PROMPTS)
        if not tcfg.include_step9:
            prompts = [pr for pr in prompts if not pr[1].startswith(("ordina", "mcd"))]

    items = []
    for title, pr in prompts:
        tr = trace_pointers(model, pr, device=args.device)
        tr["title"] = title
        items.append(tr)
        top_b0 = tr["head_rankings"][str(tr["shift_blocks"][0])][0]
        print(f"[{'OK ' if tr['ok'] else 'ERR'}] {title:34s} -> {tr['final_display']} | "
              f"Block {tr['shift_blocks'][0]} Top Head H{top_b0['head']} (sharp={top_b0['mean_sharp']}, pos={top_b0['unique_positions']})",
              flush=True)

    payload = dict(
        ckpt=str(args.ckpt),
        arch=model.cfg.arch,
        params=model.count_parameters(),
        vocab_size=model.cfg.vocab_size,
        items=items,
    )
    out_path = args.out or (args.ckpt.parent / "pointer_viz.html")
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", json.dumps(payload, ensure_ascii=False))
    out_path.write_text(html, encoding="utf-8")
    print(f"\nSaved interactive Shift-Pointer Visualizer -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
