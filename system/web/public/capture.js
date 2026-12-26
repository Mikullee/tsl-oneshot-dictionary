// 在瀏覽器裡抓骨架（MediaPipe）並收集畫面。
// 骨架用來切段與決定裁切位置；畫面每秒最多 24 張送到伺服器給模型看。
// 即時辨識（live）時畫面依肩寬縮小：模型只看肩膀周圍、縮成 224×224 的範圍，不需要整張 640 寬。
// 座標與畫面都是未鏡像的原始資料，鏡像只在 CSS。
import { FilesetResolver, HandLandmarker, PoseLandmarker } from "../mediapipe/vision_bundle.mjs";

const HAND = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];
const POSE = [[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24]];
const IMG_DT = 1 / 24, IMG_W = 640;

let models = null;
export function loadModels(files) {   // files：已下載好的 [wasm, 手, 身體]（Uint8Array），避免重抓
  models ??= (async () => {
    const fs = await FilesetResolver.forVisionTasks("../mediapipe/wasm");
    // MediaPipe 會自己再抓 wasm（手、身體各一次），直接把已下載的內容給它
    const net = window.fetch;
    if (files) window.fetch = (u, o) => String(u?.url ?? u).endsWith("vision_wasm_internal.wasm")
      ? Promise.resolve(new Response(files[0], { headers: { "Content-Type": "application/wasm" } })) : net.call(window, u, o);
    const src = (i, path) => files ? { modelAssetBuffer: files[i].slice() } : { modelAssetPath: path };
    const make = async d => [
      await HandLandmarker.createFromOptions(fs, { baseOptions: { ...src(1, "../mediapipe/hand_landmarker.task"), delegate: d }, runningMode: "VIDEO", numHands: 2 }),
      await PoseLandmarker.createFromOptions(fs, { baseOptions: { ...src(2, "../mediapipe/pose_landmarker_lite.task"), delegate: d }, runningMode: "VIDEO", numPoses: 1 })];
    let m; try { m = await make("GPU").catch(() => make("CPU")); } finally { window.fetch = net; }
    // 先偵測一張空白畫面：第一次偵測要編譯顯示卡程式，會卡住好幾秒，提早做掉
    const c = document.createElement("canvas"); c.width = 64; c.height = 64; c.getContext("2d").fillRect(0, 0, 64, 64);
    try { m[0].detectForVideo(c, 1); m[1].detectForVideo(c, 1); } catch { }
    return m;
  })().catch(e => { models = null; throw e; });
  return models;
}

const xyz = l => l.map(p => [+p.x.toFixed(5), +p.y.toFixed(5), +p.z.toFixed(5)]);

export class Capture {
  constructor(video, { canvas = null, onDetect = null, onFrame = null } = {}) {
    this.video = video; this.canvas = canvas; this.ctx = canvas?.getContext("2d"); this.onDetect = onDetect; this.onFrame = onFrame;
    this.live = false; this.imgW = IMG_W; this.detMs = 0; this.n = 0; this.lastPose = null;
    this.shot = document.createElement("canvas"); this.sctx = this.shot.getContext("2d");
    this.running = false; this.collect = false; this.useVideoTime = false; this.frames = [];
    this.lastVT = -1; this.lastTs = 0; this.nextImg = 0; this.t0 = 0; this.imgCount = 0;
  }
  async start() {
    [this.hand, this.pose] = await loadModels();
    if (this.canvas) this.canvas.hidden = false;
    this.lastVT = -1;
    if (!this.running) { this.running = true; requestAnimationFrame(t => this.loop(t)); }
  }
  stop() { this.running = false; this.collect = false; if (this.ctx) this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height); if (this.canvas) this.canvas.hidden = true; }
  // 開始收集畫面；useVideoTime：上傳影片時用影片時間（慢放不影響）
  begin(useVideoTime = false, live = false) { this.frames = []; this.nextImg = 0; this.t0 = performance.now(); this.useVideoTime = useVideoTime; this.live = live; this.collect = true; }
  take() { const f = this.frames; this.frames = []; return f; }
  end() { this.collect = false; this.live = false; return this.take(); }
  // 即時辨識用：畫面依肩寬縮小後壓縮（toBlob 會等瀏覽器有空才做，偵測忙時會晚 1 秒以上，所以用同步壓縮）
  grabLive() {
    const v = this.video, k = Math.min(1, this.imgW / v.videoWidth);
    this.shot.width = Math.round(v.videoWidth * k); this.shot.height = Math.round(v.videoHeight * k);
    this.sctx.drawImage(v, 0, 0, this.shot.width, this.shot.height);
    return { img: this.shot.toDataURL("image/jpeg", 0.8), size: [this.shot.width, this.shot.height] };
  }
  grab() {
    const v = this.video, k = Math.min(1, IMG_W / v.videoWidth);
    this.shot.width = Math.round(v.videoWidth * k); this.shot.height = Math.round(v.videoHeight * k);
    this.sctx.drawImage(v, 0, 0, this.shot.width, this.shot.height);
    return { img: this.shot.toDataURL("image/jpeg", 0.85), size: [this.shot.width, this.shot.height] };
  }
  loop(now) {
    if (!this.running) return;
    requestAnimationFrame(t => this.loop(t));
    const v = this.video;
    if (v.readyState < 2 || !v.videoWidth || v.paused || v.ended || v.currentTime === this.lastVT) return;
    this.lastVT = v.currentTime;
    const ts = Math.round(now); if (ts <= this.lastTs) return; this.lastTs = ts;
    const t = this.useVideoTime ? v.currentTime : (performance.now() - this.t0) / 1000;
    let img = null;
    if (this.collect && t >= this.nextImg - 0.008) { img = this.live ? this.grabLive() : this.grab(); this.imgCount++; this.nextImg = Math.max(this.nextImg + IMG_DT, t); }
    let hands, pose, wv;
    try {
      const a = performance.now();
      // 電腦或手機太慢時，身體骨架隔一格偵測一次（手每格都偵測）
      const doPose = this.detMs < 35 || this.n++ % 2 === 0 || !this.lastPose;
      const h = this.hand.detectForVideo(v, ts);
      if (doPose) { const p = this.pose.detectForVideo(v, ts), l = p.landmarks?.[0]; this.lastPose = l ? { pose: { landmarks: xyz(l) }, wv: [l[15].visibility ?? 1, l[16].visibility ?? 1] } : { pose: null, wv: null }; }
      hands = (h.landmarks || []).map((l, i) => ({ handedness: h.handednesses?.[i]?.[0]?.categoryName || "Right", landmarks: xyz(l) }));
      ({ pose, wv } = this.lastPose);
      if (doPose) { const ms = performance.now() - a; this.detMs = this.detMs ? this.detMs * 0.9 + ms * 0.1 : ms; }
    } catch { return; }
    this.draw(hands, pose); this.onDetect?.(hands.length, !!pose);
    if (!this.collect) return;
    const f = { pose, hands, wv, timestamp: +t.toFixed(4), ...(img || { size: [Math.round(v.videoWidth * Math.min(1, (this.live ? this.imgW : IMG_W) / v.videoWidth)), Math.round(v.videoHeight * Math.min(1, (this.live ? this.imgW : IMG_W) / v.videoWidth))] }) };
    if (this.live) this.onFrame?.(f); else this.frames.push(f);
  }
  draw(hands, pose) {
    if (!this.ctx) return;
    const c = this.canvas, v = this.video, d = devicePixelRatio || 1, cw = Math.round(c.clientWidth * d), ch = Math.round(c.clientHeight * d);
    if (c.width !== cw || c.height !== ch) { c.width = cw; c.height = ch; }
    this.ctx.clearRect(0, 0, cw, ch); if (!cw || !ch) return;
    const k = Math.min(cw / v.videoWidth, ch / v.videoHeight), w = v.videoWidth * k, h = v.videoHeight * k, ox = (cw - w) / 2, oy = (ch - h) / 2;
    const lines = (pts, edges, color, lw) => {
      this.ctx.strokeStyle = color; this.ctx.lineWidth = lw * d; this.ctx.beginPath();
      for (const [a, b] of edges) { this.ctx.moveTo(ox + pts[a][0] * w, oy + pts[a][1] * h); this.ctx.lineTo(ox + pts[b][0] * w, oy + pts[b][1] * h); }
      this.ctx.stroke();
    };
    const css = getComputedStyle(document.documentElement), col = (n, d) => css.getPropertyValue(n).trim() || d;
    if (pose) lines(pose.landmarks, POSE, col("--skel-pose", "rgba(255,180,84,.85)"), 3);
    for (const x of hands) lines(x.landmarks, HAND, col("--skel-hand", "rgba(79,216,232,.9)"), 2.5);
  }
}

// 上傳的影片：以 0.5 倍速播放一遍並收集畫面（管理員新增詞彙也用這個）
export async function analyzeFile(video, capture) {
  await capture.start();
  video.pause(); video.currentTime = 0; video.loop = false; video.playbackRate = 0.5; video.muted = true;
  capture.begin(true);
  await new Promise((resolve, reject) => {
    const done = () => { video.removeEventListener("ended", done); video.removeEventListener("error", fail); resolve(); };
    const fail = () => { video.removeEventListener("ended", done); video.removeEventListener("error", fail); reject(new Error("瀏覽器無法播放這支影片，請改用 MP4（H.264）")); };
    video.addEventListener("ended", done); video.addEventListener("error", fail);
    video.play().catch(fail);
  });
  video.playbackRate = 1;
  return capture.end();
}
