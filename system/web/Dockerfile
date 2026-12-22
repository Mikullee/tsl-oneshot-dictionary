FROM alpine:3.20 AS mediapipe
# 骨架偵測（MediaPipe Tasks Vision 0.10.35）在使用者的瀏覽器執行，檔案從官方來源下載
ARG MP=https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35
ARG MODELS=https://storage.googleapis.com/mediapipe-models
RUN apk add --no-cache curl && mkdir -p /mp/wasm && cd /mp \
 && curl -fsSLo vision_bundle.mjs $MP/vision_bundle.mjs \
 && for f in vision_wasm_internal.js vision_wasm_internal.wasm vision_wasm_nosimd_internal.js vision_wasm_nosimd_internal.wasm; do curl -fsSLo wasm/$f $MP/wasm/$f; done \
 && curl -fsSLo hand_landmarker.task $MODELS/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task \
 && curl -fsSLo pose_landmarker_lite.task $MODELS/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task \
 && sha256sum vision_bundle.mjs | grep -q ^55d7ab624fbb70dc

FROM nginx:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY public /usr/share/nginx/html
COPY --from=mediapipe /mp /usr/share/nginx/html/mediapipe
