# 模型程式

在專案根目錄執行，例如 `python model/ft5.py`。完整順序見[重跑步驟](../docs/重跑步驟.md)。

| 步驟 | 程式 | 用途 |
|---|---|---|
| 字典資料 | `fetch_entries.py`、`build_list.py` | 抓詞條，列出影片清單 |
| 語料切片 | `moc_fetch.py`、`moc_slice.py`、`moc_slice_extra.py` | 把連續手語切成單詞短片 |
| 找人和裁切 | `dw_srv.py`、`crops.py`、`crops_raw.py`、`views.py` | 用 DWPose 找人，裁出上半身 |
| 分組 | `split1000.py`、`cv_split.py` | 依人分組，同一個人不會同時在訓練和考試 |
| 訓練 | `ft3.py` | 訓練 Logos（網站的第一個模型） |
| | `ft5.py`、`hiera.py`、`banks.py`、`scene.py` | 訓練 SignMatch（第二個模型） |
| 計算成績 | `embed_multi.py`、`evalib.py`、`site_score.py` | 影片轉成向量，計算 Top-1／5／10 |
| 網站檔案 | `main_list.py`、`build_site.py`、`export_sm.py` | 選詞，產生字典檔和模型檔 |
| 字典頁 | `make_groups.py`、`make_signs.py`、`make_thumbs.py` | 分類、相似手勢、縮圖 |
| 測試網站 | `site_e2e.py`、`site_http.py` | 用錄好的影片測準確率和速度 |

其他檔案是上面程式共用的：`ftlib.py`、`logos_embed.py`、`mvit.py`、`embed3d.py`、`fastattn.py`。
