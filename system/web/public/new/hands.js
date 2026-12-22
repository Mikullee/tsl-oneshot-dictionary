// 首頁的手：hero-*.mp4 是整隻手一次算好的光影（上半是明暗、下半是手的範圍），這裡只負責上色和加噪點。
// 噪點在最後對整張畫面一起加，所以不會有分段或接縫；放在瀏覽器加，畫面放大也清楚。
const VS = `attribute vec2 p;void main(){gl_Position=vec4(p,0.,1.);}`;
const FS = `precision highp float;uniform sampler2D T;uniform vec2 res,fit;uniform float cell,right;uniform vec3 hand,dark,bg;
float h(vec2 p){vec3 q=fract(p.xyx*vec3(.1031,.1030,.0973));q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
void main(){vec2 u=vec2(gl_FragCoord.x/res.x,1.-gl_FragCoord.y/res.y);u=vec2(mix(.5,1.,right)+(u.x-mix(.5,1.,right))*fit.x,.5+(u.y-.5)*fit.y);
 float t=texture2D(T,vec2(u.x,clamp(u.y,.002,.998)*.5)).r,m=texture2D(T,vec2(u.x,.5+clamp(u.y,.002,.998)*.5)).r;m=smoothstep(.02,.97,m);
 vec2 g=floor(gl_FragCoord.xy/cell);float a=h(g)*2.-1.,b=h(g+71.3)*2.-1.;
 t=pow(t,1.25);t=clamp(t*.74+a*.20*sqrt(t*(1.-t)),0.,1.);
 m=clamp(m+b*.42*sqrt(m*(1.-m)),0.,1.);
 gl_FragColor=vec4(mix(bg,mix(hand,dark,t),m),1.);}`;

export class Hands {
  constructor(canvas, colors) {
    const gl = this.gl = canvas.getContext("webgl", { antialias: false, alpha: true }); if (!gl) throw new Error("webgl"); this.canvas = canvas;
    const p = gl.createProgram(); for (const [t, s] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, FS]]) { const x = gl.createShader(t); gl.shaderSource(x, s); gl.compileShader(x); if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(x)); gl.attachShader(p, x); } gl.linkProgram(p); gl.useProgram(p);
    this.u = Object.fromEntries(["res", "fit", "cell", "right", "hand", "dark", "bg"].map(n => [n, gl.getUniformLocation(p, n)])); for (const [k, c] of Object.entries(colors)) gl.uniform3f(this.u[k], (c >> 16) / 255, (c >> 8 & 255) / 255, (c & 255) / 255);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW); const l = gl.getAttribLocation(p, "p"); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, 2, gl.FLOAT, false, 0, 0);
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture()); for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
  }
  // 影片鋪滿畫面（同 object-fit: cover）；right：1 表示靠右對齊，0 表示置中
  draw(video, w, h, cell, right) {
    const gl = this.gl, A = video.videoWidth / (video.videoHeight / 2), B = w / h; if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
    gl.viewport(0, 0, w, h); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, video);
    gl.uniform2f(this.u.res, w, h); gl.uniform2f(this.u.fit, Math.min(1, B / A), Math.min(1, A / B)); gl.uniform1f(this.u.cell, cell); gl.uniform1f(this.u.right, right); gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}
