// 首頁 → 查手語／學手語／字典。鏡頭一次只比一輪，結果會停住，按了才再比。
// 切段在瀏覽器做，辨識用 /api/segment。
import { Capture, loadModels } from "./capture.js";
import { Segmenter, measure, MAX_SEGMENT } from "./segmenter.js";
import { Player, Replay } from "./player.js";
import { animate, stagger } from "./anime.js";
import { Hands } from "./hands.js";

const $ = s => document.querySelector(s), body = document.body;
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const btn = (text, fn, cls = "quiet") => { const b = el("button", cls, text); b.type = "button"; b.onclick = fn; return b; };
const put = (sel, text) => { const e = $(sel); if (e.textContent !== text) e.textContent = text; };
const BATCH = 5, SHOULDER_PX = 80;
async function api(path, data) {
  const r = await fetch(path, data ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) } : {});
  const d = await r.json(); if (!r.ok || d.ok === false) throw new Error(d.message || `HTTP ${r.status}`); return d;
}

// ── 資料 ──
const TOPICS = [
  ["跟人打招呼", "謝謝 名字 朋友 沒關係 拜託 對不起"],
  ["吃點東西", "吃飯 早餐 水果 牛奶 咖啡 餐廳 麵包 菜 便當 巧克力 蘋果 香蕉"],
  ["聊聊家人", "媽媽 爸爸 家人 小孩 哥哥 弟弟 妹妹 太太 兒子 女兒 結婚"],
  ["在學校", "學校 老師 學生 上課 教 練習 同學 畢業 大學 教室"],
  ["說說心情", "快樂 生氣 緊張 無聊 喜歡 舒服 擔心 放心 感動 笑"],
  ["身體不舒服", "醫生 醫院 痛 感冒 生病 吃藥 休息 身體 健康"],
  ["約個時間", "今天 明天 昨天 早上 中午 下午 晚上 每天 馬上 以後"],
  ["出門走走", "去 哪裡 走 開車 火車 捷運 高鐵 旅行 下雨 買"]];
let words = [], byId = new Map(), desc = {}, lessons = [], groups = [], signs = {}, byKey = new Map();
// 語料庫的記號改成一般寫法：「買++」是同一個手語連比兩次，就是「買」；同一個詞的幾種寫法合成一個。規則和 optimize/make_groups.py 相同
const ALIAS = { line: "LINE", Line: "LINE", "LINE (通訊軟體)": "LINE", "李(姓)": "李" };
const clean = t => ALIAS[t] || t.replace(/\+\+$|\?$|_[A-Z](?=\()|\(指人\)/g, "");
const data = f => fetch(f).then(r => r.json()).catch(() => null);
const ready = Promise.all([api("/api/words"), data("desc.json"), data("groups.json"), data("signs.json")]).then(([ws, d, g, s]) => {
  const byText = new Map();
  for (const w of ws) {
    const t = clean(w.text), a = byText.get(t);
    if (a) { a.videos.push(...w.videos.filter(v => !a.videos.some(x => x.key === v.key))); byId.set(w.id, a); } else { w.text = t; byText.set(t, w); byId.set(w.id, w); }
  }
  words = [...byText.values()]; desc = d || {}; signs = s || {}; for (const w of words) for (const v of w.videos) byKey.has(v.key) ? byKey.get(v.key).push(w) : byKey.set(v.key, [w]);   // 手勢相同的詞共用一支示範
  groups = (g || []).map(([name, list, head]) => ({ name, head, list: list.map(t => byText.get(t)).filter(Boolean) })); const placed = new Set(groups.flatMap(x => x.list)), rest = words.filter(w => !placed.has(w));
  if (rest.length) groups.push({ name: groups.length ? "其他" : "所有的詞", list: rest });          // 新加的詞還沒有分類
  lessons = TOPICS.map(([name, list]) => ({ name, list: list.split(" ").map(t => byText.get(t)).filter(w => w && w.level !== "hard") }));
});
const lessonOf = w => { for (const l of lessons) { const i = l.list.indexOf(w); if (i >= 0) return { ...l, i }; } return null; };
const nextOf = w => { const l = lessonOf(w); return l && l.list[l.i + 1]; };
// 中正的打法說明有些用代號寫（吃飯_B+房子），改成看得懂的句子
const how = key => {
  const t = (desc[key] || "").replace(/["“”\s]/g, ""); if (!/[+＋_]/.test(t)) return t;
  const ps = t.replace(/_[A-Z]\d*|。$/g, "").split(/[+＋]/);
  return ps.length > 1 ? ps.map((x, i) => (i ? "再" : "先") + (x.length > 4 ? x : `比「${x}」`)).join("，") + "。" : t.replace(/^先打出(.+?)_[A-Z]/, "先比「$1」");
};
const clipOf = (w, key) => w.videos.find(v => v.key === key) || w.videos[0];

// ── 手部偵測檔（約 17MB，只有第一次要下載）：打開首頁就先在背景抓；進到查或學的頁面才啟動，首頁動畫才不會卡 ──
const FILES = ["wasm/vision_wasm_internal.wasm", "hand_landmarker.task", "pose_landmarker_lite.task"], TOTAL = 24750468;
let got = 0, files = null, preparing = null;
const download = () => files ??= Promise.all(FILES.map(async f => {
  const r = await fetch(`../mediapipe/${f}`); if (!r.ok) throw new Error(r.status);
  const rd = r.body.getReader(), all = [];
  for (;;) { const { done, value } = await rd.read(); if (done) return new Uint8Array(await new Blob(all).arrayBuffer()); all.push(value); got += value.length; }
})).catch(() => { files = null; return null; });
function prepare() {
  preparing ??= download().then(f => { got = TOTAL; return loadModels(f); });
  preparing.catch(() => { preparing = null; }); return preparing;
}
if (!navigator.connection?.saveData) addEventListener("load", () => setTimeout(download, 1500));

// ── 換頁：網址的 # 後面就是目前頁面，手機的上一頁也能用 ──
let dictY = 0;          // 字典捲到哪裡：看完一個詞回來，停在原來的地方
let players = [], origin = "#home", via = "#learn";          // via：從哪一頁點進單詞，看完就回哪一頁
const PLACE = { "#home": "首頁", "#look": "查手語", "#learn": "學手語", "#dict": "字典", "#me": "我的練習" };
function show(name) {
  if (body.dataset.view === "dict") dictY = scrollY;
  for (const v of document.querySelectorAll(".view")) v.hidden = v.id !== `v-${name}`;
  body.dataset.view = name; players.forEach(p => p.stop?.()); players = []; scrollTo(0, 0);
}
async function route() {
  const h = location.hash || "#home", at = h === "#cam" ? origin : h; if (h !== "#cam") closeCamera(); if (PLACE[h]) via = h;
  document.querySelectorAll("header nav a").forEach(a => a.toggleAttribute("aria-current", a.hash === at || (at.startsWith("#w-") && a.hash === (via === "#home" ? "#look" : via))));
  if (h === "#cam") { if (!round) location.replace("#home"); return; }
  if (h === "#look") { show("look"); prepare(); lookList(); return; }
  if (h === "#me") { show("me"); return mePage(); }
  if (h === "#learn" || h === "#dict" || h.startsWith("#w-")) {
    try { await ready; } catch { show("look"); put("#v-look .lead", "現在連不上字典，檢查網路後重新整理頁面。"); return; }
    if (location.hash !== h) return; prepare();
    const w = byId.get(+h.slice(3)); if (w) return wordPage(w);
    if (h === "#dict") { show("dict"); return dictPage(); }
    show("learn"); return learnPage();
  }
  show("home"); kick();
}
addEventListener("hashchange", route);
document.querySelectorAll("[data-scroll]").forEach(a => a.onclick = e => { e.preventDefault(); $("#" + a.dataset.scroll).scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" }); });

// ── 首頁 ──
let heroCovered = () => {};
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
{ // 主視覺：手在比的時候是問句，比完翻成答案
  const CUES = [["學校", 0, 1.63], ["朋友", 4.07, 5.03], ["快樂", 7.47, 9.17], ["名字", 11.6, 12.7]], LEAVE = 0.75, LEN = 15.13;   // 詞、開始、答案出現
  // 影片裡只有整隻手的光影，由 hands.js 畫到 #hero 上並加噪點；影片本身不顯示
  const cv = $("#hero"), v = el("video", "heroSrc"), wide = matchMedia("(min-aspect-ratio: 1/1)"), go = () => v.play().catch(() => {});
  v.muted = v.loop = v.playsInline = true; v.setAttribute("muted", ""); v.setAttribute("playsinline", ""); v.preload = "auto"; v.setAttribute("aria-hidden", "true"); v.tabIndex = -1; cv.before(v);
  let hands = null; try { hands = new Hands(cv, { hand: 0xe4c2c0, dark: 0x01395e, bg: 0x9db1c9 }); } catch { /* 不能畫就看 CSS 的靜態圖 */ }
  const paint = () => { const w = cv.clientWidth, h = cv.clientHeight; if (!hands || !w || v.readyState < 2) return; const d = Math.max(1, Math.min(devicePixelRatio || 1, 2)); hands.draw(v, Math.round(w * d), Math.round(h * d), Math.max(1, Math.round(d * 0.8)), wide.matches ? 1 : 0); };
  if (v.requestVideoFrameCallback) { const f = () => { paint(); v.requestVideoFrameCallback(f); }; v.requestVideoFrameCallback(f); } else { let t = -1; const f = () => { if (v.currentTime !== t) { t = v.currentTime; paint(); } requestAnimationFrame(f); }; f(); }
  cv.addEventListener("webglcontextlost", () => { hands = null; const im = el("i"); im.id = "hero"; cv.replaceWith(im); });
  const pick = () => { const n = wide.matches ? "pc" : "mo", t = v.currentTime; if (v.dataset.n === n) return; v.dataset.n = n; v.src = `hero-${n}.mp4`; v.currentTime = still ? 2.6 : t; if (!still) go(); };
  new ResizeObserver(paint).observe(cv); v.onloadeddata = paint;
  let shown = "", held = still;
  const set = text => {
    if (text === shown) return; const first = !shown; shown = text; const cs = [...text].map(c => el("i", "", c)); $("#ans").replaceChildren(...cs);
    if (!first && !still) animate(cs, { translateY: ["0.55em", "0em"], rotateX: [-80, 0], opacity: [0, 1], duration: 420, delay: stagger(70), ease: "outBack(1.4)" });
  };
  const at = t => { let k = CUES.findLastIndex(([, s]) => t >= s - LEAVE + 0.35); if (t > LEN - 0.4) k = 0; return k < 0 ? 0 : k; };
  const sync = () => { const t = v.currentTime, k = at(t), c = CUES[k]; set(t >= c[2] && t < LEN - 0.4 ? c[0] + "。" : "什麼？"); };
  const loop = () => { sync(); if (!v.paused) requestAnimationFrame(loop); };
  const hold = btn("暫停", () => { held = !v.paused; held ? v.pause() : go(); });
  $("#heroCtl").append(btn("換一個手語", () => { const k = (at(v.currentTime) + 1) % CUES.length; v.currentTime = CUES[k][1] + 0.02; held = false; go(); sync(); }), hold);
  v.onplay = () => { hold.textContent = "暫停"; loop(); }; v.onpause = () => { hold.textContent = "播放"; }; v.onseeked = () => { sync(); paint(); };
  set("什麼？"); if (still) { hold.textContent = "播放"; } pick(); wide.addEventListener("change", pick); sync();
  new IntersectionObserver(([e]) => { if (!e.isIntersecting) v.pause(); else if (!held) go(); }).observe($(".hero")); heroCovered = c => { c ? v.pause() : held || go(); };
}
// 往下捲的動畫：每一段算出 0 到 1 的進度交給 CSS 的 --p，畫面跟著手指走；往回捲就倒著播
const scrubs = [], scrub = (node, at, set = p => node.style.setProperty("--p", p.toFixed(4))) => scrubs.push({ node, at, set });
let moving = false;
function kick() {
  if (moving || still) return; moving = true;
  const tick = () => {
    if ($("#v-home").hidden) { moving = false; scrubs.forEach(s => { s.p = null; }); return; }
    let more = false; const H = innerHeight;
    for (const s of scrubs) {
      const t = Math.max(0, Math.min(1, s.at(s.node.getBoundingClientRect(), H))), was = s.p; s.p = was == null || Math.abs(t - was) < 0.001 ? t : was + (t - was) * 0.2;   // 追著捲動位置走，滾輪一格一格也不會跳
      if (s.p !== t) more = true; if (s.p !== was) s.set(s.p);
    }
    more ? requestAnimationFrame(tick) : (moving = false);
  };
  requestAnimationFrame(tick);
}
addEventListener("scroll", kick, { passive: true }); addEventListener("resize", kick);
if (!still) {
  const hero = $(".hero"); let covered = false;
  scrub($("#open"), (r, H) => -r.top / H, p => { hero.style.setProperty("--p", p.toFixed(4)); if (covered !== p > 0.96) { covered = p > 0.96; heroCovered(covered); } });
  scrub($("#flow"), (r, H) => (H - r.top) / (H + r.height));
  scrub($(".two"), (r, H) => (H * 0.98 - r.top) / (H * 0.62));
}
// 三排詞：真的字典裡的詞，點了就去看示範
const LANES = ["學校 謝謝 早餐 下雨 媽媽 開車 牛奶 今天 大學 咖啡 醫院 火車 爸爸 練習 香蕉 中午", "醫生 妹妹 麵包 朋友 明天 旅行 蘋果 哥哥 快樂 餐廳 感冒 捷運 上課 放心 家人 昨天", "老師 結婚 高鐵 休息 水果 名字 喜歡 晚上 畢業 便當 弟弟 走 健康 同學 生氣 早上"], HANDS = { 學校: "school", 朋友: "friend", 快樂: "happy", 名字: "name" };
ready.then(() => {
  put("#total", words.length.toLocaleString("en-US")); const by = new Map(words.map(w => [w.text, w]));
  document.querySelectorAll(".lane").forEach((lane, i) => lane.replaceChildren(...LANES[i].split(" ").filter(t => by.has(t)).map(t => {
    const a = el("a", "", t); a.href = `#w-${by.get(t).id}`; if (HANDS[t]) { const m = el("img"); m.src = `hand-${HANDS[t]}.webp`; m.alt = ""; m.width = 420; m.height = 240; a.append(m); } return a;
  }))); kick();
}).catch(() => { $("#flow").hidden = true; });
// 標題捲到就自己播一次。做法參考 Codrops 的 ScrollBlurTypography
if (!still) {
  const split = h => {          // 拆成一個字一個字；念給螢幕報讀器的仍是整句
    h.setAttribute("aria-label", h.textContent); const lines = [[]];
    for (const n of h.childNodes) n.nodeName === "BR" ? lines.push([]) : lines.at(-1).push(...n.textContent.trim());
    const all = []; h.replaceChildren(...lines.map(l => { const row = el("span", "line"); row.setAttribute("aria-hidden", "true"); row.append(...l.map(c => { const e = el("i", "", c); all.push(e); return e; })); return row; })); return all;
  };
  const once = (node, cs, from, to, ratio = 0.45) => { animate(cs, { ...from, duration: 0 }); new IntersectionObserver(([e], o) => { if (e.isIntersecting) { o.disconnect(); animate(cs, to); } }, { threshold: ratio }).observe(node); };
  for (const h of document.querySelectorAll(".focus")) once(h, split(h), { opacity: 0, filter: "blur(14px)", scale: 1.25 }, { opacity: 1, filter: "blur(0px)", scale: 1, duration: 600, delay: stagger(45), ease: "outCubic" });
  const seg = new Intl.Segmenter("zh-Hant", { granularity: "word" });
  for (const p of document.querySelectorAll(".lit")) { const w = [...seg.segment(p.textContent)].map(x => el("span", "", x.segment)); p.replaceChildren(...w); scrub(p, (r, H) => (H * 0.95 - r.top) / (H * 0.42), x => w.forEach((e, i) => { e.style.opacity = Math.max(0.2, Math.min(1, x * (w.length + 8) - i)).toFixed(2); })); }
}

// ── 查手語 ──
$("#lookStart").onclick = () => openCamera(null, "#look");
let bestHit = null; $("#find").onsubmit = e => { e.preventDefault(); if (bestHit) location.hash = `w-${bestHit.id}`; };       // 按 Enter 就看第一個
const TRY = "謝謝 學校 朋友 醫生 下雨 快樂 咖啡 明天";
let lookPlayer = null, hoverT = 0; const fine = matchMedia("(hover: hover)").matches;
function lookPeek(w) {
  if (!lookPlayer?.box.isConnected) lookPlayer = new Player($("#lookPeek"), { controls: false }); if (!players.includes(lookPlayer)) { players.push(lookPlayer); lookPlayer.w = null; }
  $("#lookShown").hidden = !w; if (!w) { lookPlayer.pause(); lookPlayer.w = null; return; } if (lookPlayer.w === w) return;
  lookPlayer.w = w; lookPlayer.set(w.videos[0]); put("#lookWord", w.text); put("#lookDesc", how(w.videos[0].key)); mark("#found", w); $("#lookGo").onclick = () => { location.hash = `w-${w.id}`; };
}
const mark = (box, w) => $(box).querySelectorAll("button").forEach(b => b.classList.toggle("on", fine && b.textContent === w.text));   // 標出右邊正在播的是哪個詞
// 詞的按鈕：滑過去先看示範，點下去進到完整頁面
const wordBtn = (w, look) => { const b = btn(w.text, () => { location.hash = `w-${w.id}`; }, ""); if (fine) { b.onmouseenter = () => { clearTimeout(hoverT); hoverT = setTimeout(() => look(w), 150); }; b.onmouseleave = () => clearTimeout(hoverT); } return b; };
async function lookList() {
  await ready.catch(() => {}); if ($("#v-look").hidden) return; const q = $("#findBox").value.trim(), box = $("#found");
  const tries = () => TRY.split(" ").map(t => words.find(w => w.text === t)).filter(Boolean);
  let hit = q ? words.filter(w => w.text.includes(q)).sort((a, b) => a.text.length - b.text.length).slice(0, 12) : tries(), note = "";
  if (!hit.length) {          // 沒有整個詞：先找句子裡有的詞（老師好 → 老師），再找有同一個字的，都沒有就給常用詞，不讓人卡住
    hit = words.filter(w => w.text.length > 1 && q.includes(w.text)).sort((a, b) => b.text.length - a.text.length).slice(0, 8);
    if (!hit.length) hit = words.filter(w => [...w.text].some(c => /\p{Script=Han}/u.test(c) && q.includes(c))).sort((a, b) => a.text.length - b.text.length).slice(0, 8);
    note = hit.length ? `沒有「${q}」，找到相近的：` : `沒有「${q}」，先看看這些：`; if (!hit.length) hit = tries();
  }
  bestHit = q ? hit[0] : null; box.replaceChildren(...(note ? [el("p", "note", note)] : []), ...hit.map(w => wordBtn(w, lookPeek))); lookPeek(hit[0]);
}
$("#findBox").oninput = lookList;

// ── 學手語：上面選情境，下面選詞，右邊先看一個 ──
let openName = TOPICS[0][0], peeked = null, peekPlayer = null;
function peek(w) {
  if (matchMedia("(max-width: 760px)").matches) return;
  if (!peekPlayer?.box.isConnected) { peekPlayer = new Player($("#peek"), { controls: false }); peeked = null; }
  if (!players.includes(peekPlayer)) { players.push(peekPlayer); peeked = null; }
  if (peeked === w) return; peeked = w; peekPlayer.set(w.videos[0]); put("#peekWord", w.text); put("#peekDesc", how(w.videos[0].key)); mark("#topicWords", w); put("#learnStart", `學「${w.text}」`); $("#learnStart").onclick = () => { location.hash = `w-${w.id}`; };
}
function learnPage() {
  const tabs = $("#topics"), box = $("#topicWords");
  const open = (name, move) => {
    openName = name; const l = lessons.find(x => x.name === name); [...tabs.children].forEach(b => b.setAttribute("aria-pressed", b.textContent === name));
    const bs = l.list.map(w => wordBtn(w, peek)); box.replaceChildren(...bs); peek(l.list[0]);
    if (move && !still) animate(bs, { translateY: ["0.6em", "0em"], opacity: [0, 1], duration: 300, delay: stagger(22), ease: "outCubic" });
  };
  tabs.replaceChildren(...lessons.map(l => btn(l.name, () => open(l.name, true), "topic"))); open(openName, false);
}

// ── 字典：左邊選分類，右邊一格一個詞，縮圖是示範影片裡正在比的那一刻 ──
let openKind = "";
const pic = key => { const m = el("img"); m.alt = ""; m.loading = "lazy"; m.width = 320; m.height = 240; let tries = 0; const src = `thumbs/${key}.webp`; m.onerror = () => { if (++tries > 4) { m.style.visibility = "hidden"; return; } setTimeout(() => { if (m.isConnected) m.src = `${src}?${tries}`; }, 700 * tries + 600 * Math.random()); }; m.src = src; return m; };   // 一次要太多張會被網址那一層擋下，等一下再要
const tile = (w, key) => { const a = el("a", "tile"); a.href = `#w-${w.id}`; a.append(pic(key || w.videos[0].key), el("b", "", w.text)); return a; };
function dictPage() {
  const nav = $("#kinds");
  const open = (name, move) => {
    const g = groups.find(x => x.name === name) || groups[0], list = $("#kindList"); openKind = g.name;
    nav.querySelectorAll("button").forEach(b => { const on = b.dataset.name === g.name; b.setAttribute("aria-pressed", on); if (on) nav.scrollTo({ left: b.offsetLeft - (nav.clientWidth - b.offsetWidth) / 2, behavior: move && !still ? "smooth" : "auto" }); });
    put("#kindName", g.name); if (list.dataset.name !== g.name) { list.replaceChildren(...g.list.map(w => tile(w))); list.dataset.name = g.name; }   // 單詞頁可能換過分類，要看畫面上現在是哪一類
    if (move) scrollTo(0, innerWidth <= 760 ? Math.min(scrollY, $("#kinds").offsetTop) : 0);
  };
  if (!nav.children.length) nav.replaceChildren(...groups.flatMap((g, i) => { const b = btn("", () => open(g.name, true), "topic"); b.dataset.name = g.name; b.append(el("span", "", g.name), el("small", "", g.list.length)); return g.head && g.head !== groups[i - 1]?.head ? [el("h3", "", g.head), b] : [b]; }));
  open(openKind, false); scrollTo(0, dictY);
}

// ── 一個詞 ──
let clip = null;
const kindOf = w => { for (const g of groups) { const i = g.list.indexOf(w); if (i >= 0) return { ...g, i }; } return null; };
// 右邊的補充：同一個手語的其他意思、很像容易看錯的手語（signs.json，由辨識模型算出）。沒有就不放
function wordMore(w, key) {
  const [same, near] = signs[key] || [[], []], names = [...new Set([key, ...same].flatMap(k => byKey.get(k) || []))].filter(x => x !== w), out = [];
  if (names.length) { const p = el("p", "also", "也可以表示"); p.append(...names.slice(0, 5).map(x => { const a = el("a", "", x.text); a.href = `#w-${x.id}`; return a; })); out.push(p); }
  const like = near.map(k => [byKey.get(k)?.[0], k]).filter(([x]) => x && x !== w);
  if (like.length) { const t = el("div", "tiles"); t.append(...like.map(([x, k]) => tile(x, k))); out.push(el("h2", "", "容易看錯成"), t); }
  $("#wordMore").replaceChildren(...out);
}
function wordPage(w) {
  show("word"); const dict = via === "#dict", l = via === "#learn" ? lessonOf(w) : dict ? kindOf(w) : null, p = new Player($("#wordPlayer")), pv = l && l.list[l.i - 1], nx = l && l.list[l.i + 1]; players.push(p); if (l) dict ? openKind = l.name : openName = l.name;
  put("#wordStep", l ? `${l.name}　${l.i + 1} / ${l.list.length}` : ""); put("#wordTitle", w.text);
  const use = v => { clip = v; p.set(v); put("#wordDesc", how(v.key)); wordMore(w, v.key); $("#wordKinds").querySelectorAll("button").forEach((b, k) => b.setAttribute("aria-pressed", w.videos[k] === v)); };
  $("#wordKinds").replaceChildren(...(w.videos.length > 1 ? [el("span", "", `${w.videos.length} 種比法`), ...w.videos.map((v, k) => { const b = btn(k + 1, () => use(v), ""); b.setAttribute("aria-label", `第 ${k + 1} 種比法`); return b; })] : [])); use(w.videos[0]);
  $("#wordTry").onclick = () => openCamera(w, `#w-${w.id}`, clip);
  const turn = (x, tag, cls) => { const a = el("a", cls); a.href = x ? `#w-${x.id}` : via; a.append(el("small", "", tag), el("b", "", x ? x.text : PLACE[via])); return a; };
  $("#wordTurn").replaceChildren(turn(pv, pv ? "上一個" : "回到", "prev"), ...(nx ? [turn(nx, "下一個", "next")] : []));
}

// ── 登入與練習紀錄 ──
let user = null, joining = false;
const setUser = u => { user = u; put("#meLink", u ? "我的" : "登入"); };
const who = api("/api/auth/me").then(d => setUser(d.user)).catch(() => {});
async function mePage() {
  await who; if (location.hash !== "#me") return;
  $("#sign").hidden = !!user; $("#log").hidden = true; $("#meOut").replaceChildren();
  if (!user) {
    put("#meTitle", "記住你練過的詞"); put("#meNote", "登入後，只記練了哪個詞、排第幾名，不存你的影像。不登入也能查和學。");
    put("#signTitle", joining ? "註冊" : "登入"); put("#signGo", joining ? "註冊" : "登入"); put("#signSwap", joining ? "已經有帳號，去登入" : "還沒有帳號，去註冊"); put("#signMsg", "");
    const f = $("#sign"); $("#nickRow").hidden = !joining; f.display_name.required = joining; f.password.autocomplete = joining ? "new-password" : "current-password"; return;
  }
  const mine = user; put("#meTitle", "我的練習"); put("#meNote", `${user.display_name}，你好。`);
  $("#meOut").append(btn("登出", async () => { try { await api("/api/auth/logout", {}); } catch { return put("#meNote", "登出沒有成功，請再按一次。"); } setUser(null); if (location.hash === "#me") mePage(); }));
  put("#logTitle", "練過的詞"); put("#logNote", "讀取中"); $("#logList").replaceChildren(); $("#log").hidden = false;
  try {
    const [d] = await Promise.all([api("/api/me/practice"), ready]); if (location.hash !== "#me" || user !== mine) return;
    const s = d.summary; put("#logNote", s.total ? `練了 ${s.words} 個詞，共 ${s.total} 次，其中 ${s.top1} 次一比就對。` : "還沒有紀錄。選一個詞跟著比，結果就會出現在這裡。");
    $("#logList").replaceChildren(...d.words.map(x => [byId.get(x.id), x]).filter(([w]) => w).map(([w, x]) => { const t = tile(w); t.append(el("small", "", `${x.tries} 次，${x.best ? `最好第 ${x.best} 名` : "還沒進前 10 名"}`)); return t; }));
    if (!s.total) { const a = el("a", "go", "去學手語"); a.href = "#learn"; $("#logList").append(a); }
  } catch (e) { if (user !== mine || location.hash !== "#me") return; if (e.message === "請先登入") { setUser(null); return mePage(); } put("#logNote", "現在讀不到紀錄，檢查網路後重新整理頁面。"); }
}
$("#signSwap").onclick = () => { joining = !joining; mePage(); };
$("#sign").onsubmit = async e => {
  e.preventDefault(); const f = e.target, b = $("#signGo"), v = { username: f.username.value.trim(), password: f.password.value }; if (joining) v.display_name = f.display_name.value.trim();
  if (joining && !v.display_name) return put("#signMsg", "請填暱稱。");
  b.disabled = true; put("#signMsg", "");
  try { await api(`/api/auth/${joining ? "register" : "login"}`, v); setUser((await api("/api/auth/me")).user); f.reset(); joining = false; if (location.hash === "#me") mePage(); }
  catch (err) { put("#signMsg", /[\u4e00-\u9fff]/.test(err.message) ? err.message : "連不上，檢查網路後再試一次。"); }
  finally { b.disabled = false; }
};

// ── 鏡頭：雙手放好 → 比 → 停在結果。不倒數：放好就能比，什麼時候開始由使用者決定 ──
class SoftCapture extends Capture {      // 只在指尖畫淡淡的點，讓人知道手有被看到
  draw(hands) {
    const c = this.canvas, d = devicePixelRatio || 1, w = Math.round(c.clientWidth * d), h = Math.round(c.clientHeight * d);
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    this.ctx.clearRect(0, 0, w, h); this.ctx.fillStyle = "rgba(255,255,255,.85)";
    for (const x of hands) for (const i of [4, 8, 12, 16, 20]) { const p = x.landmarks[i]; this.ctx.beginPath(); this.ctx.arc(p[0] * w, p[1] * h, w / 150, 0, 7); this.ctx.fill(); }
  }
}
const cam = $("#cam"), cap = new SoftCapture(cam, { canvas: $("#dots"), onFrame });
let round = null, stream = null, session = "", segN = 0;      // round：這一輪的狀態，結果出來後就不再收畫面
const say = (t, s = "") => { put("#say", t); put("#sub", s); };
const READY_SEC = 0.5;                                          // 雙手放好多久就能開始
const bar = x => { $("#time").toggleAttribute("data-run", x === null); $("#time i").style.transform = x === null ? "" : `scaleX(${Math.max(0, Math.min(1, x))})`; };   // null：還不知道要多久，來回跑
const phase = p => { if (body.dataset.phase !== p) body.dataset.phase = p; };

async function openCamera(target, from, clip) {
  origin = from; const me = round = { target, clip, step: "open" }; location.hash = "cam"; show("cam"); phase("place"); say("準備一下"); bar(null); $("#acts").replaceChildren();
  body.toggleAttribute("data-target", !!target);
  if (target) { const p = new Player($("#camDemo"), { controls: false }); p.set(clip || target.videos[0]); players.push(p); } else $("#camDemo").replaceChildren();
  if (!stream) {
    say("請允許\u200b使用鏡頭");
    let s; try { s = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } }, audio: false }); }
    catch (e) {
      if (round !== me) return; const no = e.name === "NotAllowedError";
      say(no ? "鏡頭沒有打開" : "找不到\u200b可以用的鏡頭", no ? "在網址列旁邊允許使用鏡頭，再試一次。" : "關掉其他正在用鏡頭的程式，再試一次。"); $("#acts").replaceChildren(btn("再試一次", () => openCamera(target, from, clip), "go")); return;
    }
    if (round !== me) { s.getTracks().forEach(t => t.stop()); return; }
    stream = s; cam.srcObject = s; session = crypto.randomUUID().replaceAll("-", ""); segN = 0; cap.fresh = true;
  }
  await Promise.race([cam.play().catch(() => {}), new Promise(r => setTimeout(r, 3000))]);
  if (cam.videoWidth) $("#stage").style.setProperty("--ar", cam.videoWidth / cam.videoHeight);
  const tick = () => { bar(got < TOTAL ? got / TOTAL : null); say("準備一下", got < TOTAL ? `第一次會久一點，${Math.min(99, Math.round(100 * got / TOTAL))}%。` : "快好了。"); };
  const timer = setInterval(() => round === me && tick(), 300);
  try { await prepare(); if (round !== me) return; await cap.start(); } catch { if (round === me) { say("還沒準備好", "檢查網路後再試一次。"); $("#acts").replaceChildren(btn("再試一次", () => openCamera(target, from, clip), "go")); } return; } finally { clearInterval(timer); }
  if (round !== me) return;
  Object.assign(me, { step: "place", seg: new Segmenter(READY_SEC), n: ++segN, queue: [], parts: [], shots: [], at: performance.now(), tip: "", tipAt: 0 });
  if (cap.fresh) { cap.fresh = false; cap.imgW = 640; cap.begin(false, true); } else cap.collect = true;
}
function rest() { cap.stop(); body.removeAttribute("data-guide"); }      // 停止收畫面，鏡頭留著待命
function closeCamera() { round = null; rest(); cap.end(); stream?.getTracks().forEach(t => t.stop()); stream = null; cam.srcObject = null; }
$("#camStop").onclick = () => { location.hash = origin; };
let hiddenT = 0; document.addEventListener("visibilitychange", () => { clearTimeout(hiddenT); if (document.hidden && stream) hiddenT = setTimeout(() => { location.hash = origin; }, 60000); });

// 位置對不對：胸前要入鏡，手才不會跑出畫面
function placeTip(m, f) {
  if (!m.known) return "none";
  if ((m.shY + m.width) / m.H > 1.05) return "close";
  return m.width / f.size[0] < 0.1 ? "far" : "";
}
const TIPS = { none: ["往後退，\u200b讓上半身入鏡", "現在看不到你的肩膀。"], close: ["再往後一點", "讓胸口也入鏡，手才不會跑出畫面。"], far: ["靠近一點", "手太小，看不清楚。"] };

function onFrame(f) {
  const r = round; if (!r?.seg) return;
  const now = performance.now(), m = measure(f);
  if (r.step === "place") {
    r.seg.add(f); const t = placeTip(m, f); if (t !== r.tip) { r.tip = t; r.tipAt = now; }
    if (m.known && m.width > 0) { const w = Math.max(256, Math.min(640, Math.round(f.size[0] * SHOULDER_PX / m.width / 32) * 32)); if (Math.abs(w - cap.imgW) >= 64) cap.imgW = w; }
    const bad = t && now - r.tipAt > 500; body.toggleAttribute("data-guide", true); phase("place");
    if (bad && (t === "none" || now - r.at < 5000)) { bar(0); return say(...TIPS[t]); }                // 太近或太遠只勸 5 秒，不擋人
    if (!r.seg.ready) { bar(r.seg.progress); return say("雙手先放下", now - r.at > 5000 ? "放在腿上，先不要動。" : "放好就能開始。"); }
    r.step = "go"; r.at = now; body.removeAttribute("data-guide");
  }
  if (r.step !== "go") return;
  const ev = r.seg.add(f), live = ["SIGNING", "ENDING"].includes(r.seg.state);
  if (ev?.type === "start") { r.start = ev.frames[0].timestamp; r.queue = ev.frames.filter(x => x.img); r.shots = r.queue.map(x => ({ t: x.timestamp, img: x.img })); }
  else if (f.img && (live || ev?.type === "end")) { r.queue.push(f); r.shots.push({ t: f.timestamp, img: f.img }); }
  if (ev?.type === "end") {
    if (ev.valid) return finish(r, ev);
    r.queue = []; r.parts = []; r.n = ++segN; r.at = now;
  } else if (live && r.queue.length >= BATCH) { r.parts.push(api("/api/segment", { session, seg: r.n, target_id: null, frames: r.queue }).catch(() => {})); r.queue = []; }
  if (live) { const left = MAX_SEGMENT - (f.timestamp - r.start); phase("sign"); bar(left / MAX_SEGMENT); say("正在看你比", left < 2 ? "快到 5 秒了，比完把手放下。" : "比完把手放下，就會出結果。"); }
  else { phase("go"); say(r.target ? `請比「${r.target.text}」` : "請開始比", now - r.at > 7000 ? "還沒看到動作，把手舉到胸前比。" : "準備好就比，不用急。比完把手放下。"); }
}
// 用手按畫面時，手會被當成在比：按下去就放棄正在收的這一段
addEventListener("pointerdown", () => { const r = round; if (r?.step === "go" && ["SIGNING", "ENDING"].includes(r.seg.state)) { r.seg.finish(0, 0, "hands_down"); r.queue = []; r.parts = []; r.n = ++segN; } }, true);

async function finish(r, ev) {
  r.step = "think"; rest(); phase("think"); bar(null); say("正在查字典");
  r.shots = r.shots.filter(s => s.t < ev.end);
  try {
    await Promise.all(r.parts);
    const d = await api("/api/segment", { session, seg: r.n, target_id: r.target?.id ?? null, target_keys: r.target?.videos.map(v => v.key) ?? [], frames: r.queue, end: true, end_t: ev.end, reason: ev.reason });
    if (round !== r) return;
    // 練習時，意思相同（also_ids）或手勢相同（共用同一支示範）的那一列就算比對了目標詞
    const same = x => r.target && (x.also_ids?.includes(r.target.id) || r.target.videos.some(v => v.key === x.videos[0]));
    r.list = d.result.top.map(x => ({ w: same(x) ? r.target : byId.get(x.word_id), key: x.videos[0] })).filter((x, i, all) => x.w && all.findIndex(y => y.w === x.w) === i);
    r.list.length ? (r.target ? practiced(r) : found(r)) : failed(r, "這次沒看清楚", "手要在畫面裡，動作可以再大一點。");
  } catch { if (round === r) failed(r, "連線斷了一下", "檢查網路後再比一次。"); }
}

// ── 結果：停在這裡，不會因為手動了就換掉 ──
const again = r => () => openCamera(r.target, origin, r.clip);
function result(r, { title, sub, nodes = [], acts }) {
  show("result"); put("#resTitle", title); put("#resSub", sub);
  r.shots.length ? new Replay($("#mine"), r.shots, "你剛剛比的") : $("#mine").replaceChildren();
  $("#resBody").replaceChildren(...nodes); $("#resActs").replaceChildren(...acts); $("#resTitle").focus({ preventScroll: true });
}
function figure(x, { pick = null, controls = false, label = x.w.text } = {}) {
  const f = el("div", "fig"), host = el("div"); f.append(host); const p = new Player(host, { controls }); p.set(clipOf(x.w, x.key)); players.push(p);
  const name = pick ? btn(label, pick, "name") : el("b", "name", label); f.append(name);
  if (pick) p.v.onclick = pick; return f;
}
const failed = (r, title, sub) => result(r, { title, sub, acts: [btn("再比一次", again(r), "go"), btn("結束，關掉鏡頭", () => { location.hash = origin; })] });
function found(r) {
  const wrap = el("div", "figs"), others = el("div", "others");
  result(r, { title: "你看到的\u200b是哪一個？", sub: "點最像的那個。", nodes: [wrap, others], acts: [btn("再比一次", again(r), "go"), btn("結束，關掉鏡頭", () => { location.hash = origin; })] });
  wrap.append(...r.list.slice(0, 3).map(x => figure(x, { pick: () => meaning(r, x) })));
  if (r.list.length > 3) others.append(btn("都不是，看其他可能的詞", () => others.replaceChildren(el("span", "", "其他可能："), ...r.list.slice(3).map(x => btn(x.w.text, () => meaning(r, x), "name")))));
}
function meaning(r, x) {
  result(r, { title: `意思是\u200b「${x.w.text}」`, sub: how(x.key), acts: [btn("再查一個手語", again(r), "go"), btn("回到剛才的結果", () => found(r)), btn("練習比這個詞", () => { location.hash = `w-${x.w.id}`; })] });
  const wrap = el("div", "figs two"); wrap.append(figure(x, { controls: true, label: "示範" })); $("#resBody").append(wrap);
}
function practiced(r) {
  const t = r.target, i = r.list.findIndex(x => x.w === t), nx = via === "#learn" && nextOf(t), top = r.list[0], right = i === 0;
  const learnt = r.clip?.key || t.videos[0].key, did = right ? top.key : learnt, nth = k => `第 ${t.videos.findIndex(v => v.key === k) + 1} 種比法`, other = did !== learnt;   // did：和你比的最像的那一種
  const next = cls => btn(nx ? `學下一個「${nx.text}」` : `回到${PLACE[via]}`, () => { location.hash = nx ? `w-${nx.id}` : via; }, cls);
  result(r, {
    title: right ? `比對了，\u200b是「${t.text}」` : i > 0 ? `很接近\u200b「${t.text}」` : `看起來\u200b比較像「${top.w.text}」`,
    sub: other ? `這個詞有 ${t.videos.length} 種比法。你比的是${nth(did)}，也是對的。` : right ? "" : "看看手的形狀、位置和方向差在哪裡。",
    acts: right ? [next("go"), btn("再比一次", again(r))] : [btn("再比一次", again(r), "go"), next("quiet")]
  });
  const wrap = el("div", "figs two"); $("#resBody").append(wrap); wrap.append(figure({ w: t, key: did }, { controls: true, label: other ? nth(did) : `「${t.text}」的示範` }));
  if (other) wrap.append(figure({ w: t, key: learnt }, { label: nth(learnt) }));
  if (!right) wrap.append(figure(top, { label: `「${top.w.text}」的示範` }));
}
route();
