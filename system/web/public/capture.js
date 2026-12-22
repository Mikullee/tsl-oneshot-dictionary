// 在瀏覽器裡抓骨架（MediaPipe）並收集畫面。
// 骨架用來切段與決定裁切位置；畫面每秒 15 張、縮到寬 640，送到伺服器給模型看。
// 座標與畫面都是未鏡像的原始資料，鏡像只在 CSS。
import { FilesetResolver, HandLandmarker, PoseLandmarker } from "./mediapipe/vision_bundle.mjs";

const HAND = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];
const POSE = [[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24]];
const IMG_DT = 1 / 15, IMG_W = 640;

let models = null;
export function loadModels() {
  models ??= (async () => {
    const fs = await FilesetResolver.forVisionTasks("./mediapipe/wasm");
    const make = async d => [
      await HandLandmarker.createFromOptions(fs, { baseOptions: { modelAssetPath: "./mediapipe/hand_landmarker.task", delegate: d }, runningMode: "VIDEO", numHands: 2 }),
      await PoseLandmarker.createFromOptions(fs, { baseOptions: { modelAssetPath: "./mediapipe/pose_landmarker_lite.task", delegate: d }, runningMode: "VIDEO", numPoses: 1 })];
    try { return await make("GPU"); } catch { return await make("CPU"); }
  })().catch(e => { models = null; throw e; });
  return models;
}

const xyz = l => l.map(p => [+p.x.toFixed(5), +p.y.toFixed(5), +p.z.toFixed(5)]);

export class Capture {
  constructor(video, { canvas = null, onDetect = null } = {}) {
    this.video = video; this.canvas = canvas; this.ctx = canvas?.getContext("2d"); this.onDetect = onDetect;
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
  begin(useVideoTime = false) { this.frames = []; this.nextImg = 0; this.t0 = performance.now(); this.useVideoTime = useVideoTime; this.collect = true; }
  take() { const f = this.frames; this.frames = []; return f; }
  end() { this.collect = false; return this.take(); }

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
    if (this.collect && t >= this.nextImg - 0.008) { img = this.grab(); this.imgCount++; this.nextImg = Math.max(this.nextImg + IMG_DT, t); }
    let hands, pose, wv;
    try {
      const h = this.hand.detectForVideo(v, ts), p = this.pose.detectForVideo(v, ts);
      hands = (h.landmarks || []).map((l, i) => ({ handedness: h.handednesses?.[i]?.[0]?.categoryName || "Right", landmarks: xyz(l) }));
      const l = p.landmarks?.[0]; pose = l ? { landmarks: xyz(l) } : null; wv = l ? [l[15].visibility ?? 1, l[16].visibility ?? 1] : null;
    } catch { return; }
    this.draw(hands, pose); this.onDetect?.(hands.length, !!pose);
    if (this.collect) this.frames.push({ pose, hands, wv, timestamp: +t.toFixed(4), ...(img || { size: [this.shot.width || 640, this.shot.height || 480] }) });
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
