// 自動切段（在瀏覽器裡判斷，畫面上的狀態可以即時更新，也只需要上傳比劃的那幾秒）。
// 時間規則與伺服器 api/app/segmenter.py 相同：
//   校準 1 秒 → 手舉起 0.13 秒開始 → 手放回 0.35 秒結束（往前取 0.2 秒）→ 最長 5 秒。
// 「手放下」的判斷多了個人化的休息位置：校準時記下雙手放在哪裡（腿上、桌上或畫面外），
// 之後手回到那附近就算放下。手在畫面外時，規則和原本一樣（肩膀往下 1.25 個肩寬）。

export const SEED_SEC = 1.0, START_HOLD = 0.13, END_HOLD = 0.35, MAX_SEGMENT = 5.0, COOLDOWN = 0.67;
const PRE_ROLL = 0.15, END_BACK = 0.2;
const REST_LOW = 0.6;      // 休息位置至少要在肩膀往下 0.6 個肩寬
const REST_STILL = 0.2;    // 校準的 1 秒內，手的高度變化不超過 0.2 個肩寬
const START_MARGIN = 0.3;  // 手比休息位置高 0.3 個肩寬才算舉起
const END_MARGIN = 0.2;    // 比劃中，手回到休息位置上方 0.2 個肩寬內就算放下
const BOTTOM = 0.88;       // 手只露在畫面最下面 12%（例如桌緣、腿上露出一點）也算放下；人坐得近時，原本的線會落在畫面外

// 一格畫面 → 判斷需要的數值（像素座標）。看不到兩邊肩膀時 known = false。
export function measure(f) {
  const [w, h] = f.size || [640, 480], p = f.pose?.landmarks;
  const out = { t: f.timestamp, H: h, known: false, y: Infinity, line: NaN, width: NaN, shY: NaN };
  const ys = [];
  if (p && p.length === 33) {
    const s1 = p[11], s2 = p[12];
    if ([s1, s2].every(s => Number.isFinite(s[0]) && Number.isFinite(s[1]))) {
      out.width = Math.hypot((s1[0] - s2[0]) * w, (s1[1] - s2[1]) * h);
      out.shY = (s1[1] + s2[1]) / 2 * h;
      out.line = out.shY + 1.25 * out.width;
      out.known = true;
    }
    const vis = f.wv || [1, 1];
    [15, 16].forEach((k, i) => { const y = p[k][1] * h; if (vis[i] > 0.5 && y < 0.9 * h) ys.push(y); }); // 看不到的手腕會被猜在畫面底邊，所以留 10%
  }
  for (const x of (f.hands || []).slice(0, 2)) { const y = x.landmarks?.[0]?.[1] * h; if (y < 0.97 * h) ys.push(y); }
  if (ys.length) out.y = Math.min(...ys);   // 最高的那隻手
  return out;
}

export class Segmenter {
  constructor(seed = SEED_SEC) {   // seed：雙手要放好多久才算準備好
    this.seed = seed; this.progress = 0;
    this.state = "CALIBRATING"; this.ready = false; this.rest = null;   // rest：休息位置的高度（像素，Infinity = 手在畫面外）
    this.window = []; this.buffer = []; this.segment = [];
    this.upSince = this.downSince = null; this.cooldownUntil = 0; this.lastKnown = -1;
  }
  // 手有沒有舉起；看不到肩膀時回傳 null（不確定）。signing：比劃中用比較寬鬆的放下標準
  raised(m, signing = false) {
    if (!m.known) return null;
    let thr = m.line;
    if (this.rest !== null && Number.isFinite(this.rest)) thr = Math.min(m.line, this.rest - (signing ? END_MARGIN : START_MARGIN) * m.width);
    return m.y < Math.min(thr, BOTTOM * m.H);
  }
  // 最近 1 秒雙手都放低、沒有在動 → 回傳休息位置，否則 null
  restSpot(m) {
    const low = m.known && (m.y === Infinity || m.y > m.shY + REST_LOW * m.width);
    if (!low) { this.window = []; this.progress = 0; return null; }
    this.window.push(m); this.window = this.window.filter(x => m.t - x.t <= this.seed + 0.05);
    this.progress = Math.min(1, (m.t - this.window[0].t) / this.seed);
    if (m.t - this.window[0].t < this.seed) return null;
    const ys = this.window.map(x => x.y), fin = ys.filter(Number.isFinite);
    if (fin.length && fin.length < ys.length / 2) return Infinity;           // 大多時間手在畫面外
    if (!fin.length) return Infinity;
    if (Math.max(...fin) - Math.min(...fin) > REST_STILL * m.width) return null;
    fin.sort((a, b) => a - b); return fin[fin.length >> 1];
  }
  // 加入一格。回傳 null，或 {type: "start"}，或 {type: "end", end, reason, valid}
  add(f) {
    const m = measure(f), t = m.t;
    if (m.known) this.lastKnown = t;
    if (!this.ready) {
      const r = this.restSpot(m);
      if (r !== null) { this.rest = r; this.ready = true; this.state = "IDLE"; this.window = []; }
      return null;
    }
    this.buffer = this.buffer.filter(x => t - x.t <= START_HOLD + 0.25); this.buffer.push({ t, f });
    if (this.state === "COOLDOWN") { if (t < this.cooldownUntil) return null; this.state = "IDLE"; }
    if (this.state === "IDLE") {
      const r = this.restSpot(m); if (r !== null) this.rest = r;             // 換了姿勢就更新休息位置
      if (!this.raised(m)) { this.upSince = null; return null; }
      this.upSince ??= t;
      if (t - this.upSince >= START_HOLD) {
        this.segment = this.buffer.filter(x => x.t >= this.upSince - PRE_ROLL);
        this.state = "SIGNING"; this.downSince = null; this.window = [];
        return { type: "start", frames: this.segment.map(x => x.f) };
      }
      return null;
    }
    this.segment.push({ t, f });
    if (t - this.segment[0].t >= MAX_SEGMENT) return this.finish(t, t, "timeout");
    if (this.raised(m, true)) { this.downSince = null; this.state = "SIGNING"; return null; }
    this.downSince ??= t; this.state = "ENDING";
    return t - this.downSince >= END_HOLD ? this.finish(this.downSince + END_BACK, t, "hands_down") : null;
  }
  finish(end, now, reason) {
    const seg = this.segment.filter(x => x.t < end);
    this.state = "COOLDOWN"; this.upSince = null; this.segment = [];
    this.cooldownUntil = now + (reason === "hands_down" ? 0.2 : COOLDOWN);
    return { type: "end", end, reason, valid: seg.length > 3 && end - seg[0].t >= 0.4 };
  }
}
