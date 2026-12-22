import { Capture, analyzeFile, loadModels } from "./capture.js";

const $ = s => document.querySelector(s);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const FLUSH_MS = 400;
const LEVEL = { best: "好認", good: "大多認得到", likely: "可能好認（考題少）", hard: "較難", few: "考題太少", new: "新增的詞" };
const STATE = { CALIBRATING: "校準中：雙手放下，別動", IDLE: "待命，可以開始比", SIGNING: "比劃中", ENDING: "確認結束中…", COOLDOWN: "請稍等" };
const READY = "雙手放下停 1 秒，比一個詞，再把手放回原位，就會列出最像的 10 個詞。";

let me = null, words = [], byId = new Map(), byText = new Map();

// ── API ──
async function api(path, { method = "GET", body, form } = {}) {
  let r;
  try {
    r = await fetch(path, { method, credentials: "same-origin", headers: body ? { "Content-Type": "application/json" } : {}, body: body ? JSON.stringify(body) : form });
  } catch { throw new Error("連不上伺服器，請檢查網路"); }
  let d = {}; try { d = await r.json(); } catch { }
  if (!r.ok || d.ok === false) throw new Error(d.message || (d.detail && (Array.isArray(d.detail) ? "資料格式錯誤" : d.detail)) || `HTTP ${r.status}`);
  return d;
}

// ── 帳號 ──
async function refreshMe() {
  try { me = (await api("/api/auth/me")).user; } catch { me = null; }
  $("#whoami").hidden = !me; $("#whoami").textContent = me ? `${me.display_name}（${me.role === "admin" ? "管理員" : "使用者"}）` : "";
  $("#loginBtn").hidden = !!me; $("#logoutBtn").hidden = !me;
  document.querySelectorAll("[data-need]").forEach(a => { a.hidden = !me || (a.dataset.need === "admin" && me.role !== "admin"); });
  $("#loginHint").textContent = me ? "練習紀錄會自動保存到「我的練習」。" : "登入後會保存練習紀錄。";
}
let registering = false;
function loginMode(reg) {
  registering = reg; $("#loginTitle").textContent = reg ? "註冊" : "登入"; $("#nameField").hidden = !reg;
  $("#loginForm").display_name.required = reg; $("#loginForm").password.autocomplete = reg ? "new-password" : "current-password";
  $("#loginSubmit").textContent = reg ? "註冊並登入" : "登入"; $("#loginSwitch").textContent = reg ? "已有帳號？登入" : "沒有帳號？註冊"; $("#loginNote").textContent = "";
}
$("#loginBtn").onclick = () => { loginMode(false); $("#login").showModal(); };
$("#loginClose").onclick = () => $("#login").close();
$("#loginSwitch").onclick = () => loginMode(!registering);
$("#loginForm").onsubmit = async e => {
  e.preventDefault(); const f = e.target, body = { username: f.username.value.trim(), password: f.password.value };
  if (registering) body.display_name = f.display_name.value.trim();
  try { await api(registering ? "/api/auth/register" : "/api/auth/login", { method: "POST", body }); f.reset(); $("#login").close(); await refreshMe(); page(); }
  catch (err) { $("#loginNote").textContent = err.message; }
};
$("#logoutBtn").onclick = async () => { await api("/api/auth/logout", { method: "POST" }).catch(() => {}); await refreshMe(); if (["#me", "#admin"].includes(location.hash)) location.hash = "recognize"; };

// ── 辨識 ──
const video = $("#preview"), stage = $("#stage");
let badgeKey = "";
const cap = new Capture(video, { canvas: $("#overlay"), onDetect: (n, p) => { const k = `${n}${p}`; if (k === badgeKey) return; badgeKey = k; setBadge(`${n ? `偵測到 ${n} 隻手` : "未偵測到手"}・${p ? "雙肩 ✓" : "雙肩 —"}`); } });
let camStream = null, fileUrl = null, source = "cam", segMode = "auto", mode = null; // mode: null | auto | manual | clip
let session = "", timer = null, sending = false, busy = false, recording = false, run = 0, calibAt = 0, fpsAt = 0, target = null;

const note = (t, warn = false) => { $("#note").textContent = t; $("#note").classList.toggle("warn", warn); };
const status = (t, s = "idle") => { $("#status").textContent = t; $("#statusDot").dataset.state = s; };
const setBadge = t => { $("#badge").hidden = false; $("#badge").textContent = t; };
const press = (b, on) => b.setAttribute("aria-pressed", String(on));
// 畫面上的大字狀態：比手語時眼睛看著畫面，不必轉頭看右邊
const HUD = { CALIBRATING: ["雙手放下，停 1 秒", "wait"], IDLE: ["可以比了", "go"], SIGNING: ["比劃中", "rec"], ENDING: ["比劃中", "rec"], COOLDOWN: ["辨識中", "wait"] };
let hudTimer = null, hudHold = 0;
function hud(text, tone = "wait", word = "") {
  if (!word && performance.now() < hudHold) return;
  clearTimeout(hudTimer); $("#hud").hidden = !text; $("#hud").dataset.tone = tone;
  $("#hudState").textContent = text; $("#hudWord").textContent = word; $("#hudWord").hidden = !word;
  if (word) { hudHold = performance.now() + 2500; hudTimer = setTimeout(() => { hudHold = 0; }, 2500); }
}
const hudOff = () => { clearTimeout(hudTimer); hudHold = 0; $("#hud").hidden = true; };

function render(top) {
  const list = $("#top10"); list.innerHTML = "";
  top.forEach((x, i) => {
    const li = el("li", [i ? "" : "first", target && target.id === x.word_id ? "is-target" : ""].join(" ").trim()), b = el("button");
    b.type = "button"; b.title = `看「${x.text}」的示範`;
    b.append(el("span", "rk", i + 1), el("span", "wd", x.text), el("span", "pb", x.prob >= 0.01 ? `${Math.round(x.prob * 100)}%` : ""));
    b.onclick = () => openDemo(x.word_id, x.videos[0]); li.append(b); list.append(li);
  });
  const a = top[0]; $("#best").textContent = a.text;
  if (a.prob < 0.5) $("#best").append(el("small", "", "（不太確定，請看下面 10 個）"));
  status(a.prob < 0.5 ? "不太確定" : "辨識完成", a.prob < 0.5 ? "warn" : "done");
  if (target) { const r = top.findIndex(x => x.word_id === target.id) + 1; $("#targetRank").textContent = r ? `排第 ${r} 名` : "不在前 10 名"; $("#targetRank").dataset.hit = r ? "1" : "0"; }
  if (mode) hud(a.prob < 0.5 ? "不太確定" : "辨識結果", a.prob < 0.5 ? "warn" : "done", a.text);
}
function clearResult(t = "尚未辨識") { $("#top10").innerHTML = ""; $("#best").textContent = t; if (target) $("#targetRank").textContent = ""; }

function showVideo(on) { video.hidden = !on; $("#empty").hidden = on; }
function closeCamera() { stage.classList.remove("mirror"); camStream?.getTracks().forEach(t => t.stop()); camStream = null; video.srcObject = null; }
async function openCamera() {
  stopAll(); closeCamera(); video.removeAttribute("src"); video.controls = false;
  try { camStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } }, audio: false }); }
  catch (e) { note(e.name === "NotAllowedError" ? "瀏覽器沒有開放攝影機，請在網址列旁允許使用。" : "無法開啟攝影機，請確認沒有被其他程式佔用。", true); showVideo(false); return false; }
  video.srcObject = camStream; stage.classList.add("mirror"); showVideo(true); await video.play();
  cap.start().catch(() => note("骨架偵測載入失敗，請重新整理。", true));
  note("攝影機已開啟。上半身和雙手都要入鏡，再按「開始辨識」。"); return true;
}
function setSource(s) {
  source = s; press($("#srcCam"), s === "cam"); press($("#srcFile"), s === "file"); $("#segRow").hidden = s !== "cam";
  $("#emptyTitle").textContent = s === "cam" ? "開啟攝影機" : "選擇影片";
  $("#emptySteps").hidden = s !== "cam";
  $("#emptySub").textContent = s === "cam" ? "上半身和雙手入鏡。畫面只用來辨識，不會存檔。" : "一支影片只比一個詞，也可以把檔案拖曳到這裡。";
}
function loadFile(f) {
  stopAll(); closeCamera(); setSource("file"); if (fileUrl) URL.revokeObjectURL(fileUrl);
  fileUrl = URL.createObjectURL(f); video.src = fileUrl; video.controls = true; showVideo(true); status("等待輸入"); note(`已載入：${f.name}，按「開始辨識」。`);
}

function startAuto() {
  mode = "auto"; session = crypto.randomUUID().replaceAll("-", ""); calibAt = fpsAt = performance.now(); cap.imgCount = 0;
  cap.begin(); clearResult("等待動作"); status("校準中", "active"); $("#startBtn").textContent = "停止辨識"; note(READY);
  flush(true); timer = setInterval(flush, FLUSH_MS);
}
async function flush(reset = false) {
  if (sending || mode !== "auto") return;
  const frames = cap.take(); if (!frames.length && reset !== true) return;
  const id = run; sending = true;
  try {
    const d = await api("/api/stream", { method: "POST", body: { session, reset: reset === true, frames, target_id: target?.id ?? null } });
    if (mode !== "auto" || id !== run) return;
    const now = performance.now();
    if (now - fpsAt > 4000) { const fps = cap.imgCount * 1000 / (now - fpsAt); cap.imgCount = 0; fpsAt = now; if (fps < 8) note(`電腦太忙，每秒只抓到 ${fps.toFixed(0)} 張畫面（建議 10 張以上），結果會變差。`, true); }
    if (d.calibrated) calibAt = Infinity;
    else if (now - calibAt > 7000) { calibAt = now; note("還沒抓到起始姿勢：兩隻手都放低（或放到畫面外），停住 1 秒。也可以改用手動切段。", true); }
    status(STATE[d.state] || d.state, "active"); hud(...(HUD[d.state] || ["", "wait"]));
    for (const s of d.results) {
      if (s.top.length) { render(s.top); note(s.reason === "timeout" ? "超過 5 秒自動切斷。比完請把手放回原位，再比下一個。" : "辨識完成，可以直接比下一個。", s.reason === "timeout"); refreshPracticeLater(); }
      else note(`這次沒辨識到：${s.message}。`, true);
    }
  } catch (e) { if (id === run) { stopAll(); status("連線失敗", "warn"); note(`${e.message}。`, true); } }
  finally { sending = false; }
}
function startManual() { mode = "manual"; recording = false; clearResult(); status("待命", "active"); $("#startBtn").textContent = "停止辨識"; $("#segBtn").hidden = false; segText(); note("手動切段：按空白鍵開始，比完再按一次就會辨識。按 Esc 取消。"); }
const segText = () => { $("#segBtn").textContent = recording ? "結束這個詞（空白鍵）" : "開始這個詞（空白鍵）"; };
function toggleSeg() {
  if (mode !== "manual" || busy) return;
  if (!recording) { cap.begin(); recording = true; clearResult("錄製中"); status("錄製中", "active"); hud("錄製中", "rec"); note("錄製中：比完再按一次空白鍵。"); }
  else { recording = false; whole(cap.end(), "manual"); }
  segText();
}
async function whole(frames, m) {
  const id = run; busy = true; $("#segBtn").disabled = true; $("#best").textContent = "辨識中，請稍候…"; status("辨識中", "active"); if (mode) hud("辨識中", "wait");
  try {
    const d = await api("/api/predict", { method: "POST", body: { frames, mode: m, target_id: target?.id ?? null } }); if (id !== run) return;
    if (d.top.length) { render(d.top); note("辨識完成。"); refreshPracticeLater(); }
    else { $("#best").textContent = "未能辨識"; status("待命"); note(`${d.message}，請讓上半身完整入鏡再試一次。`, true); }
  } catch (e) { if (id === run) { $("#best").textContent = "辨識失敗"; status("失敗", "warn"); note(`${e.message}。`, true); } }
  finally { busy = false; $("#segBtn").disabled = false; }
}
async function startClip() {
  mode = "clip"; clearResult("影片分析中"); status("分析中", "active"); $("#startBtn").textContent = "取消"; note("正在以 0.5 倍速播放並分析影片。");
  const id = run;
  try { const frames = await analyzeFile(video, cap); if (id !== run) return; mode = null; $("#startBtn").textContent = "開始辨識"; await whole(frames, "clip"); }
  catch (e) { if (id === run) { stopAll(); note(e.message, true); } }
}
function stopAll() {
  run++; clearInterval(timer); cap.collect = false; video.playbackRate = 1; mode = null; recording = false; hudOff();
  $("#segBtn").hidden = true; $("#startBtn").textContent = "開始辨識";
}
async function toggle() {
  if (mode) { const clip = mode === "clip"; stopAll(); if (clip) video.pause(); status("已停止"); return; }
  if (busy) return;
  if (source === "cam" && !camStream && !(await openCamera())) return;
  if (source === "file" && !video.getAttribute("src")) { $("#fileInput").click(); return; }
  const btn = $("#startBtn"); btn.disabled = true; btn.textContent = "載入中…"; note("第一次使用要下載骨架偵測模型（約 11MB），請稍候。");
  try { await cap.start(); } catch { note("骨架偵測載入失敗，請重新整理。", true); return; }
  finally { btn.disabled = false; btn.textContent = "開始辨識"; }
  source === "cam" ? (segMode === "auto" ? startAuto() : startManual()) : startClip();
}
function setSeg(m) {
  if (segMode === m) return; segMode = m; press($("#segAuto"), m === "auto"); press($("#segManual"), m === "manual");
  if (mode === "auto" || mode === "manual") { stopAll(); m === "auto" ? startAuto() : startManual(); }
  else note(m === "auto" ? READY : "手動切段：開始辨識後，用空白鍵控制開始與結束。");
}
$("#srcCam").onclick = () => { setSource("cam"); openCamera(); };
$("#srcFile").onclick = () => { stopAll(); closeCamera(); cap.stop(); setSource("file"); showVideo(!!video.getAttribute("src")); $("#fileInput").click(); };
$("#empty").onclick = () => source === "cam" ? openCamera() : $("#fileInput").click();
$("#fileInput").onchange = e => { const f = e.target.files[0]; if (f) loadFile(f); e.target.value = ""; };
stage.addEventListener("dragover", e => { e.preventDefault(); stage.classList.add("drag"); });
stage.addEventListener("dragleave", () => stage.classList.remove("drag"));
stage.addEventListener("drop", e => { e.preventDefault(); stage.classList.remove("drag"); const f = e.dataTransfer.files[0]; f?.type.startsWith("video/") ? loadFile(f) : note("只支援影片檔案。", true); });
$("#startBtn").onclick = toggle; $("#segBtn").onclick = toggleSeg;
$("#resetBtn").onclick = () => { if (mode === "clip") video.pause(); stopAll(); clearResult(); status("等待輸入"); };
$("#segAuto").onclick = () => setSeg("auto"); $("#segManual").onclick = () => setSeg("manual");
document.addEventListener("keydown", e => {
  if ($("#recognize").hidden || document.querySelector("dialog[open]") || e.repeat || e.ctrlKey || e.metaKey || e.altKey || e.target.matches("input,textarea,select")) return;
  if (e.key === " " && segMode === "manual" && camStream) { e.preventDefault(); mode === "manual" ? toggleSeg() : toggle(); }
  else if (e.key === "Escape" && recording) { recording = false; cap.end(); segText(); $("#best").textContent = "已取消"; status("待命", "active"); }
});

// ── 練習目標 ──
function setTarget(w) {
  target = w; $("#target").hidden = !w; $("#targetWord").textContent = w ? w.text : ""; $("#targetRank").textContent = "";
  if (w && !me) note(`練習「${w.text}」：比完會顯示它排第幾名。登入後會保存紀錄。`);
}
function practice(id) { setTarget(byId.get(id)); $("#demo").close(); location.hash = "recognize"; }
$("#targetDemo").onclick = () => target && openDemo(target.id);
$("#targetClear").onclick = () => setTarget(null);

// ── 示範影片：優先播放中正辭典官網的影片，播不出來改用本站備份 ──
const dv = $("#demoVideo"); let demoId = null;
function play(v) {
  [...$("#demoTabs").children].forEach(b => press(b, b.dataset.k === v.key));
  const local = `/api/videos/${v.key}`;
  dv.onerror = () => { if (v.local && dv.src !== location.origin + local) { dv.src = local; dv.play().catch(() => {}); } };
  dv.src = v.ccu_url || local; dv.play().catch(() => {});
  $("#demoSrc").textContent = v.ccu_url ? "示範影片：蔡素娟等(2026)。中正大學手語語言學台灣研究中心。" : "示範影片：本站管理員上傳。";
}
function openDemo(id, key) {
  const w = byId.get(id); if (!w) return; demoId = id; $("#demoTitle").textContent = w.text;
  $("#demoMeta").textContent = `${LEVEL[w.level]}・` + (w.test_count ? `離線測試 ${w.test_count} 次，第 1 名 ${w.test_top1} 次，進前 10 名 ${w.test_top10} 次` : (w.source === "custom" ? "管理員新增，尚未測試" : "測試資料不足"));
  $("#demoMeta").dataset.level = w.level;
  const tabs = $("#demoTabs"); tabs.innerHTML = "";
  if (w.videos.length > 1) w.videos.forEach((v, i) => { const b = el("button", "chip", `打法 ${i + 1}：${v.label}`); b.type = "button"; b.dataset.k = v.key; b.onclick = () => play(v); tabs.append(b); });
  play(w.videos.find(v => v.key === key) || w.videos[0]);
  if (!$("#demo").open) $("#demo").showModal();
}
$("#demo").addEventListener("close", () => { dv.pause(); dv.removeAttribute("src"); dv.load(); });
$("#demoClose").onclick = () => $("#demo").close();
$("#demo").onclick = e => { if (e.target.id === "demo") $("#demo").close(); };
$("#demoTry").onclick = () => practice(demoId);

// ── 詞表 ──
let filter = "best";
async function loadWords() {
  words = await api("/api/words"); byId = new Map(words.map(w => [w.id, w])); byText = new Map(words.map(w => [w.text, w]));
  drawFilters(); drawWords();
}
function drawFilters() {
  const f = $("#filters"); f.innerHTML = "";
  const levels = Object.keys(LEVEL).filter(k => words.some(w => w.level === k));
  for (const k of [...levels, "all"]) {
    const n = k === "all" ? words.length : words.filter(w => w.level === k).length;
    const b = el("button", `chip lv-${k}`); b.type = "button"; press(b, k === filter);
    if (k !== "all") b.append(el("span", "dot", "")); b.append(`${k === "all" ? "全部" : LEVEL[k]} ${n}`);
    b.onclick = () => { filter = k; $("#search").value = ""; drawFilters(); drawWords(); }; f.append(b);
  }
}
function drawWords() {
  const q = $("#search").value.trim(), list = words.filter(w => q ? w.text.includes(q) : filter === "all" || w.level === filter), g = $("#grid");
  g.innerHTML = ""; $("#count").textContent = `${list.length} 個詞${q ? "（搜尋全部）" : ""}`;
  const frag = document.createDocumentFragment();
  for (const w of list) {
    const li = el("li"), b = el("button", `tile lv-${w.level}`); b.type = "button";
    b.append(el("span", "dot", ""), el("span", "tw", w.text)); b.title = `${w.text}：${LEVEL[w.level]}，點一下看示範`;
    b.onclick = () => openDemo(w.id); li.append(b); frag.append(li);
  }
  g.append(frag);
}
$("#search").oninput = drawWords;

// ── 我的練習 ──
let practiceTimer = null;
function refreshPracticeLater() { if (!me) return; clearTimeout(practiceTimer); practiceTimer = setTimeout(() => { if (location.hash === "#me") loadMe(); }, 500); }
function statCards(box, items) { box.innerHTML = ""; for (const [label, value] of items) { const c = el("div", "stat"); c.append(el("b", "", value), el("span", "", label)); box.append(c); } }
async function loadMe() {
  const d = await api("/api/me/practice"), s = d.summary, pct = n => s.total ? `${Math.round(100 * n / s.total)}%` : "—";
  statCards($("#meStats"), [["練習次數", s.total], ["練過的詞", s.words], ["第 1 名", pct(s.top1)], ["進前 10 名", pct(s.top10)]]);
  const tb = $("#meWords tbody"); tb.innerHTML = ""; $("#meEmpty").hidden = d.words.length > 0;
  for (const w of d.words) {
    const tr = el("tr"), b = el("button", "btn small ghost", "再練一次"); b.type = "button"; b.onclick = () => practice(w.id);
    [w.text, w.tries, w.top1, w.best ? `第 ${w.best} 名` : "未進前 10", w.last_at].forEach(v => tr.append(el("td", "", v)));
    const td = el("td"); td.append(b); tr.append(td); tb.append(tr);
  }
}

// ── 管理 ──
async function loadAdmin() {
  const d = await api("/api/admin/stats"), t = d.totals;
  statCards($("#adStats"), [["使用者", t.users], ["詞彙", t.words], ["示範影片", t.videos], ["辨識次數", t.recognitions], ["今天", t.today], ["平均運算", t.avg_ms ? `${t.avg_ms} ms` : "—"], ["練習紀錄", t.practices], ["運算裝置", d.device.toUpperCase()]]);
  const pop = $("#adPopular"); pop.innerHTML = ""; d.popular.forEach(x => pop.append(el("li", "", `${x.text}（${x.n} 次）`)));
  if (!d.popular.length) pop.append(el("li", "", "還沒有辨識紀錄"));
  const tb = $("#adCustom tbody"); tb.innerHTML = "";
  for (const w of d.custom) {
    const tr = el("tr"); [w.text, w.label, w.creator || "—", w.created_at].forEach(v => tr.append(el("td", "", v)));
    const b = el("button", "btn small ghost", "刪除"); b.type = "button";
    b.onclick = async () => { if (!confirm(`確定刪除「${w.text}」？影片與向量都會刪除。`)) return; try { await api(`/api/admin/words/${w.id}`, { method: "DELETE" }); await loadWords(); await loadAdmin(); } catch (e) { alert(e.message); } };
    const td = el("td"); td.append(b); tr.append(td); tb.append(tr);
  }
  if (!d.custom.length) { const tr = el("tr"), td = el("td", "", "還沒有新增的詞"); td.colSpan = 5; tr.append(td); tb.append(tr); }
}
const addVideo = $("#addPreview"), addCap = new Capture(addVideo);
let addUrl = null;
$("#addForm").video.onchange = e => {
  const f = e.target.files[0]; if (addUrl) URL.revokeObjectURL(addUrl);
  if (!f) { addVideo.hidden = true; return; }
  addUrl = URL.createObjectURL(f); addVideo.src = addUrl; addVideo.hidden = false; $("#addNote").textContent = "";
};
$("#addForm").onsubmit = async e => {
  e.preventDefault(); const f = e.target, file = f.video.files[0], btn = $("#addBtn"), msg = $("#addNote");
  if (!file) return; if (file.size > 30 * 1024 * 1024) { msg.textContent = "影片不能超過 30MB。"; return; }
  btn.disabled = true; msg.classList.remove("warn");
  try {
    msg.textContent = "正在分析影片（以 0.5 倍速播放一遍）…";
    const frames = await analyzeFile(addVideo, addCap); addCap.stop();
    msg.textContent = "正在計算向量並寫入資料庫…";
    const form = new FormData(); form.append("text", f.text.value.trim()); form.append("label", f.label.value.trim()); form.append("frames", JSON.stringify(frames)); form.append("video_file", file);
    const d = await api("/api/admin/words", { method: "POST", form });
    msg.textContent = `新增完成：用了 ${d.frames} 張畫面，字典現在有 ${d.dictionary_videos} 支示範影片。用這支影片自我檢查，最像的是「${d.check[0].text}」。`;
    f.reset(); addVideo.hidden = true; await loadWords(); await loadAdmin();
  } catch (err) { msg.textContent = err.message; msg.classList.add("warn"); }
  finally { btn.disabled = false; }
};

// ── 分頁 ──
const PAGES = ["recognize", "words", "me", "admin"];
async function page() {
  let id = location.hash.slice(1);
  if (!PAGES.includes(id)) id = "recognize";
  if ((id === "me" && !me) || (id === "admin" && me?.role !== "admin")) { id = "recognize"; history.replaceState(null, "", "#recognize"); if (!me) { loginMode(false); $("#login").showModal(); } }
  document.querySelectorAll(".page").forEach(s => { s.hidden = s.id !== id; });
  document.querySelectorAll(".nav a").forEach(a => a.setAttribute("aria-current", a.hash === `#${id}` ? "page" : "false"));
  if (id !== "recognize") { stopAll(); if (camStream) { closeCamera(); cap.stop(); showVideo(false); status("等待輸入"); } }
  else loadModels().catch(() => {});
  try { if (id === "me") await loadMe(); if (id === "admin") await loadAdmin(); } catch (e) { alert(e.message); }
}
addEventListener("hashchange", page);
setSource("cam");
await refreshMe();
try { await loadWords(); } catch (e) { note(`無法載入詞表：${e.message}`, true); }
page();
window.__app = { loadFile, toggle, openDemo, setTarget: t => setTarget(byText.get(t) || null) };
