# 出處與使用限制

## 資料

| 資料 | 出處 | 限制 |
|---|---|---|
| 字典影片、詞表 | 蔡素娟等(2026)。中正大學手語語言學台灣研究中心。 | 使用時須標明出處 |
| 訓練與測試短片 | 張榮興(主編)(2025)。《臺灣手語語料庫》。臺北:中華民國文化部。 | 僅限非商業研究 |

影片、切片、骨架、向量與分組檔都不在本專案內，也請不要上傳。微調後的權重使用上述語料訓練，散布條件尚未確認，因此不提供。

## 模型與程式

| 項目 | 出處 | 授權 |
|---|---|---|
| Logos 編碼器（預訓練權重，需自行下載） | Ovodov 等 (2025)，EMNLP 2025，頁 24340–24353。<https://aclanthology.org/2025.emnlp-main.1238/> | Apache-2.0 |
| `tools/mvit.py`、`tools/embed3d.py` | 改自 OpenMMLab 的 MViT 實作（Copyright (c) OpenMMLab） | Apache-2.0 |
| SignMatch 編碼器（預訓練權重，需自行下載） | Wong 等 (2026)，arXiv:2609.01886。<https://github.com/ryanwongsa/signmatch>。`system/api/app/nets/hiera.py`、`optimize/hiera.py` 是依公開架構自行改寫的精簡版 | SignMatch Non-Commercial License，僅限非商業用途 |
| SignRep、Uni-Sign（只用來比較，網站沒有用） | Wong 等 (2025)、Li 等 (2025) | CC BY-NC-SA 4.0、CC BY-NC 4.0 |
| DWPose 與 `easy_dwpose` 套件（需自行安裝） | 用於找出人的位置 | 依原專案規定 |
| 首頁的手部動畫 | 用 [WiLoR](https://github.com/rolpotamias/WiLoR)（MANO 手部模型）從中正辭典的示範影片重建，再畫成插畫 | 僅限非商業用途；只放算好的圖和影片，不含模型 |
| `system/web/public/anime.js` | [Anime.js](https://github.com/juliangarnier/anime) | MIT |
| 標題字體 | [源雲明體](https://github.com/ButTaiwan/genwan-font)（只留用到的字） | OFL 1.1 |

本專案自己的程式尚未指定授權。
