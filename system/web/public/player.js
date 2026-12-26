// 示範影片播放器：播完停一下再重播（才看得出開頭和結尾）、可暫停、拖拉、慢動作、左右翻轉
const el = (t, c, x) => { const e = document.createElement(t); if (c) e.className = c; if (x != null) e.textContent = x; return e; };
const pref = { slow: false, flip: false };            // 使用者選過的設定，換影片也保留
export class Player {
  constructor(host, { controls = true } = {}) {
    const v = this.v = document.createElement("video"); v.muted = v.playsInline = true; v.setAttribute("aria-label", "手語示範影片");
    this.box = el("div", "player"); this.box.append(v); host.replaceChildren(this.box); this.wait = 0; this.held = false;
    v.onended = () => { this.wait = setTimeout(() => { if (!this.held) this.play(); }, 800); };
    v.onclick = () => this.toggle();
    if (!controls) { this.sync(); return; }
    const bar = el("div", "ctl"); this.btn = el("button", "pp"); this.btn.type = "button"; this.btn.onclick = () => this.toggle();
    const r = this.range = document.createElement("input"); r.type = "range"; r.min = 0; r.max = 1000; r.value = 0; r.step = 10; r.setAttribute("aria-label", "拖拉看動作");
    r.oninput = () => { this.pause(); if (v.duration) v.currentTime = v.duration * r.value / 1000; };
    this.slow = el("button", "tg", "慢動作"); this.flip = el("button", "tg", "左右翻轉");
    this.slow.type = this.flip.type = "button"; this.flip.title = "像照鏡子一樣，跟著同一邊的手比";
    this.slow.onclick = () => { pref.slow = !pref.slow; this.sync(); if (!this.held) this.play(); }; this.flip.onclick = () => { pref.flip = !pref.flip; this.sync(); };
    bar.append(this.btn, r, this.slow, this.flip); this.box.append(bar);
    const tick = () => { if (!this.box.isConnected) return; if (!v.paused && v.duration) r.value = 1000 * v.currentTime / v.duration; requestAnimationFrame(tick); }; requestAnimationFrame(tick);
    this.sync();
  }
  sync() {
    this.v.defaultPlaybackRate = this.v.playbackRate = pref.slow ? 0.4 : 1; this.v.classList.toggle("flip", pref.flip);
    this.slow?.setAttribute("aria-pressed", pref.slow); this.flip?.setAttribute("aria-pressed", pref.flip);
    if (this.btn) { this.btn.dataset.on = this.held ? "" : "1"; this.btn.setAttribute("aria-label", this.held ? "播放" : "暫停"); }
  }
  set(clip) {
    const v = this.v, local = `/api/videos/${clip.key}`; clearTimeout(this.wait); this.held = false;
    v.onerror = () => { if (clip.local && !v.src.endsWith(local)) { v.src = local; this.play(); } };   // 官網播不出來就用本站備份
    v.src = clip.ccu_url || local; this.sync(); this.play(); return this;
  }
  play() { this.held = false; this.v.play().catch(() => {}); this.sync(); }
  pause() { clearTimeout(this.wait); this.held = true; this.v.pause(); this.sync(); }
  toggle() { this.held ? this.play() : this.pause(); }
  stop() { clearTimeout(this.wait); this.held = true; this.v.pause(); }
}
// 回放剛剛比的畫面（只存在這個分頁的記憶體裡）
export class Replay {
  constructor(host, shots, label) {
    const im = this.im = el("img"); im.alt = "你剛剛比的動作"; this.box = el("div", "player"); this.box.append(im); host.replaceChildren(this.box, el("p", "cap", label));
    this.shots = shots; const t0 = shots[0].t, len = shots.at(-1).t - t0; let s = performance.now(), last = null;
    const tick = now => { if (!im.isConnected) return; im.classList.toggle("flip", pref.flip); let x = (now - s) / 1000 * (pref.slow ? 0.4 : 1); if (x > len + 0.8) { s = now; x = 0; } const f = shots.findLast(q => q.t - t0 <= x) || shots[0]; if (f !== last) { im.src = f.img; last = f; } requestAnimationFrame(tick); };
    im.src = shots[0].img; requestAnimationFrame(tick);
  }
}
