# TSLR：台灣手語辨識（網站）

對著鏡頭比一個台灣手語，系統從 1,532 詞的字典列出最像的 10 個詞，並播放示範影片。

| 元件 | 技術 | 說明 |
|---|---|---|
| 網頁 `web/` | HTML、JavaScript、nginx | 在瀏覽器用 MediaPipe 抓骨架、自動切段，只把比劃的那幾秒送到後端 |
| 辨識 API `api/` | Python、FastAPI、PyTorch | 用微調後的 Logos 和 SignMatch 把影片轉成向量，和字典比對 |
| 資料庫 `db/` | MySQL 8.4 | 使用者、詞彙、示範影片與向量、辨識紀錄、練習紀錄 |

## 功能
| 功能 | 不登入 | 登入 |
|---|---|---|
| 對鏡頭比手語，列出前 10 名 | ✓ | ✓ |
| 詞表、示範影片、練習指定的詞 | ✓ | ✓ |
| 保存練習紀錄、看「我的練習」 | | ✓ |

沒有管理員。加詞由開發者處理：準備 1 支示範影片，用 `optimize/build_site.py` 重做字典檔，再重建資料庫，不必重新訓練模型。

## 介面
只有一種介面（`web/public/`），分成三個入口：

| 入口 | 說明 |
|---|---|
| 查手語 `#look` | 對著鏡頭比一個詞，從最像的幾個裡挑；也可以打中文找示範 |
| 學手語 `#learn` | 依情境挑生活常用的詞，看示範、跟著比 |
| 字典 `#dict` | 所有可以比的詞，分兩大區、17 類（`groups.json`，由 `optimize/make_groups.py` 從 `word_groups.txt` 產生）。縮圖由 `optimize/make_thumbs.py` 從示範影片產生，放在 `THUMB_DIR`，不進 git；容易看錯的詞在 `signs.json`（`optimize/make_signs.py`） |
| 登入 `#me` | 註冊、登入，看自己練過哪些詞、最好第幾名。不登入也能查和學 |

上傳影片辨識只有 API，沒有畫面。

## 自動切段
在瀏覽器判斷（`web/public/segmenter.js`），時間規則和訓練時相同：
1. 開始時雙手放在腿上、桌上或畫面外，停 1 秒，系統記下這個休息位置。
2. 手比休息位置高一點、維持 0.13 秒，就開始一段。
3. 手回到休息位置附近 0.35 秒就結束並辨識；最長 5 秒。

比劃時畫面每 5 張上傳一次（`POST /api/segment`），結束時再送最後一批，手放下後，電腦約 0.2～0.7 秒、手機約 0.4～1 秒就有結果。上傳的畫面依肩寬縮小（肩寬約 80 像素），因為模型只看肩膀周圍、縮成 224×224 的範圍。

## 啟動
需要 Docker 與 Docker Compose；有 NVIDIA 顯示卡時會用 GPU。

```bash
cp .env.example .env      # 填入密碼、模型與影片資料夾
docker compose up -d --build
# 網站：http://127.0.0.1:8095/（攝影機需要 HTTPS，對外請接反向代理或 Cloudflare Tunnel）
```

模型檔不在 GitHub 上（見專案根目錄的 README「檔案」一節）：
- `logos_autsl_wlasl_model.pth`：Logos 原始權重（作者公開）
- `logos_tsl_tail.pt`：用台灣手語微調後的最後 8 層
- `signmatch_tsl.pt`：用台灣手語訓練過的 SignMatch
- `dictionary_site.npz`、`words.json`：1,532 詞字典的示範影片向量與詞表（`optimize/build_site.py` 產生）

## 隱私
- 攝影機畫面只有比劃的那幾秒會送到伺服器，運算完就丟掉，不存檔。
- 資料庫只記錄辨識結果（第 1 名、機率、運算時間），練習時另記目標詞與名次。
- 示範影片出自中正大學台灣手語線上辭典：蔡素娟等(2026)。中正大學手語語言學台灣研究中心。
