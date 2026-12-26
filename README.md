# TSLR：台灣手語辨識

Taiwan Sign Language Recognition。對著鏡頭比一個台灣手語，系統會從 1,532 詞的字典裡找出最像的 10 個詞，並播放示範影片。一次辨識一個詞，不翻譯句子。

做法是把影片轉成向量，再和字典的示範影片比對，所以加新詞時，準備 1 支示範影片、重做字典檔就好，不用重新訓練。

字典用的是中正大學台灣手語線上辭典的示範影片。辨識用兩個公開的手語模型（Logos 和 SignMatch），都用文化部的台灣手語語料再訓練過。

## 目前版本的成績

20 位演繹者分成 5 組輪流當考生，考生不參加該回合的訓練。共 10,024 支影片，每題都從 1,532 詞裡找答案，只和示範影片比對，和網站的做法相同。

| | Top-1 | Top-5 | Top-10 |
|---|---|---|---|
| 一個模型（Logos），每支影片算一次 | 68.3% | 89.5% | 92.4% |
| **兩個模型，每支影片算一次** | **74.5%** | **92.0%** | **94.4%** |
| 兩個模型，每個詞算一次（測到 1,376 個詞） | 63.5% | 87.8% | 90.6% |
| 組員在家錄的影片（3 人、31 詞、270 支） | 76.3% | 92.2% | 97.0% |

- 1,532 個詞裡有 156 個沒有影片可以考。
- 兩個模型的比重是用其中一組挑的，成績可能略為偏高。
- 目前版本沒有再考「正式測試」，下面的正式測試成績屬於第一版。
- 查一次的運算時間中位數是 0.29 秒（含顯示卡運算，不含手機偵測和網路）。

最大的限制是每個詞的影片太少。收錄標準、3,798 詞完整版的成績、瓶頸，以及和國外研究的比較，見 [optimize/FINAL_VERSIONS.md](optimize/FINAL_VERSIONS.md)；參考過的方法見 [optimize/LITERATURE.md](optimize/LITERATURE.md)。

## 第一版的成績（1,000 詞，只用 Logos）

以下是第一版的實驗，也是目前版本的基礎。

### 輪流考

25 位演繹者分成 5 組，輪流當考生。每一回合都從原始 Logos 重新訓練，考生不參加該回合的訓練。總共 8,077 支影片、991 個詞，每題都從整本 1,000 詞裡找答案。

| | Top-1 | Top-5 | Top-10 |
|---|---|---|---|
| 亂猜 | 0.1% | 0.5% | 1% |
| 微調前（原始 Logos） | 43.7% | 64.3% | 70.6% |
| 微調後（練後 8 層） | 70.5% | 88.4% | 91.1% |
| 進步（百分點，95% 信賴區間） | +26.8（+24.4～+29.1） | +24.1（+21.2～+27.0） | +20.5（+17.7～+23.2） |

訓練過的 607 個詞，Top-10 從 70.6% 升到 92.3%；沒訓練過的 397 個詞，從 70.0% 升到 76.4%。25 人全都進步，5 個回合的 Top-10 落在 87%～94%。

設定是看其中 3 人的驗證成績挑的，所以這組數字可能略為偏高。完整數字在 [results/cv_result.json](results/cv_result.json)，各回合紀錄在 `results/logs_cv/`。

### 正式測試

設定鎖定後只考一次。考生是 5 位完全沒參加訓練和挑設定的人，共 1,475 支影片、461 個詞，用同一本字典。

| 考題 | 影片／詞／人 | 微調前 Top-1／5／10 | 微調後 Top-1／5／10 | Top-10 差距（95% 信賴區間） |
|---|---|---|---|---|
| 全部 | 1,475／461／5 | 39.6／58.8／65.6 | 63.6／83.1／86.6 | |
| 文化部：訓練過的詞 | 1,108／307／5 | 37.2／57.0／63.6 | 66.8／85.1／87.9 | +24.3（+20.2～+28.5） |
| 文化部：沒訓練過的詞 | 367／154／5 | 46.9／64.0／71.7 | 54.0／77.1／82.6 | +10.9（+6.0～+19.0） |
| 組員自錄日常詞 | 234／27／3 | 81.6／96.6／97.9 | 79.5／93.2／96.2 | −1.7（−5.1～+0.4） |
| 組員自錄 Knee42 | 804／9／5 | 85.4／97.1／98.9 | 76.6／96.3／98.0 | −0.9（−2.4～0.0） |
| 教育部辭典 | 118／118／1 | 50.0／63.6／66.9 | 54.2／66.1／70.3 | +3.4（−2.5～+9.3） |

沒看過的人、沒訓練過的詞都有進步，所以採用微調版。代價是組員自錄的乾淨單詞影片略為退步：日常詞的 Top-5 少了 3.4 個百分點（−7.0～−0.4），Knee42 的 Top-1 少了 8.8 個百分點（−24.8～+5.9，只有 9 個詞）。

正式測試的分數比輪流考低，主要是考題不同。這裡有 25% 是沒訓練過的詞（輪流考只有 8%），考生也只有 5 位。兩種測試的 Top-10 都進步了約 21 個百分點。完整數字在 [results/final1000.json](results/final1000.json)。

挑設定時試過的每一組都記在 [results/summary.csv](results/summary.csv)，沒有進步的也在裡面，過程寫在[完整報告](docs/完整報告.md)第 4 節。

## 運作方式（第一版）

```
手語影片 → DWPose 找人、裁成 224×224 → 32 格（15 fps）
        → Logos 編碼器（MViTv2-S 16 層，前 8 層鎖住，後 8 層微調）
        → 768 維向量 → 和字典 1,251 組向量比 cosine → 前 10 名
```

目前版本改成每秒看 24 格，同一段影片再交給 SignMatch 編碼器算一次，兩邊的相似度以 6：4 相加，字典是 1,532 詞、1,458 支示範影片。

訓練資料是文化部語料庫的 3,382 支影片（611 詞、15 人），加上字典以外的詞 3,176 支（571 詞）。訓練、驗證、測試依人分開，同一個人不會出現在兩組。

| 用途 | 資源 | 備註 |
|---|---|---|
| 字典 | [中正大學台灣手語線上辭典](https://twtsl.ccu.edu.tw/) | 選 1,000 詞、1,251 支示範影片 |
| 影片轉向量 | [Logos](https://github.com/ai-forever/Logos)（MViTv2-S） | 作者用俄羅斯、土耳其、美國手語預訓練並公開，我們只做微調 |
| 影片轉向量（第二個模型） | [SignMatch](https://github.com/ryanwongsa/signmatch)（Hiera-B） | 作者公開的權重，只限非商業使用，我們再用台灣手語訓練 |
| 裁切畫面 | [DWPose](https://github.com/IDEA-Research/DWPose) | 只用來找人，不參與比對 |

原始權重請到官方專案下載。微調後的權重沒有附上，原因寫在 [NOTICE.md](NOTICE.md)。

## 和之前的做法比較

之前的網站（Knee42）用骨架座標訓練分類器，辨識 42 類固定句型。這個專案改成用影像向量查字典。

| | Knee42 | 本專案（第一版） |
|---|---|---|
| 做法 | 從 42 類裡選一個 | 和字典影片比對，列出最像的 |
| 範圍 | 42 類句型 | 1,000 個單詞 |
| 輸入 | MediaPipe 骨架座標 | 裁切後的影像 |
| 新增一個詞 | 收集多人影片後重新訓練 | 放入 1 支示範影片 |
| 輸出 | 一個答案 | 前 10 個候選詞 |

兩邊的題目不同，準確率不能直接比。本專案目前只處理單詞，不處理整句。

我們最早也試過用骨架模型查字典。在完整中正辭典（3,478 支）上、還沒用台灣手語訓練時，MediaPipe 骨架加根特 PoseFormer 在 Knee42 的 11 個詞只有 10.9% 進前 10 名；改用 DWPose 骨架是 16～33%；改以 Logos 影像模型為主後，文化部語料庫 305 詞是 67%。三者考題不完全相同，只能看出大致差距，細節在[第一階段可行性報告](docs/第一階段可行性報告.md)。

## 網站系統

[system/](system/README.md) 是可以實際使用的網站：瀏覽器開攝影機比手語，自動切段後列出前 10 名，也能依分類瀏覽整本字典、看示範影片，登入後可以保存練習紀錄。加詞由開發者處理，網頁上沒有這個功能。前端用 nginx，辨識服務用 FastAPI 和 PyTorch，資料存在 MySQL，三者用 Docker Compose 一起啟動。

## 檔案

| 位置 | 內容 |
|---|---|
| [docs/完整報告.md](docs/完整報告.md) | 選詞、方法、所有成績、失敗分析、相關研究、限制 |
| [docs/小報告.md](docs/小報告.md) | 精簡版 |
| [docs/第一階段可行性報告.md](docs/第一階段可行性報告.md) | 微調之前的可行性測試 |
| [docs/重跑步驟.md](docs/重跑步驟.md) | 環境、要自備的資料、指令順序 |
| [data/vocab1000.json](data/vocab1000.json) | 1,000 詞詞表與示範影片編號 |
| `tools/` | 切片、分組、微調、測試、輪流考的程式 |
| `optimize/` | 目前版本的程式：擴充詞彙、訓練兩個模型、計分、打包網站字典 |
| `system/` | 網站系統 |
| [NOTICE.md](NOTICE.md) | 資料與模型的出處、授權、使用限制 |

影片、單詞切片、骨架、向量、模型權重、分組檔和組員自錄資料都沒有放上來，原因見 [NOTICE.md](NOTICE.md)。

## 參考文獻

使用的模型

1. Ovodov, I., Surovtsev, P., Kvanchiani, K., Kapitanov, A., & Nagaev, A. (2025). *Logos as a Well-Tempered Pre-train for Sign Language Recognition*. EMNLP 2025, 24340–24353. [論文](https://aclanthology.org/2025.emnlp-main.1238/)
2. Li, Y., et al. (2021). *MViTv2: Improved Multiscale Vision Transformers for Classification and Detection*. [arXiv:2112.01526](https://arxiv.org/abs/2112.01526)（Logos 的模型架構）
3. Yang, Z., Zeng, A., Yuan, C., & Li, Y. (2023). *Effective Whole-body Pose Estimation with Two-stages Distillation*. [arXiv:2307.15880](https://arxiv.org/abs/2307.15880)（DWPose）
- Wong 等 (2026)。*SignMatch*。[arXiv:2609.01886](https://arxiv.org/abs/2609.01886)（第二個模型）

One-shot 與手語字典檢索

4. Vandendriessche, T., De Coster, M., Lejon, A., & Dambre, J. (2025). *Representing Signs as Signs: One-Shot ISLR to Facilitate Functional Sign Language Technologies*. [arXiv:2502.20171](https://arxiv.org/abs/2502.20171)
5. Vandendriessche, T., et al. (2026). *Scalable Video-Based Search in the VGT Dictionary*. EAMT 2026. [論文](https://aclanthology.org/2026.eamt-2.15/)
6. Desai, A., et al. (2023). *ASL Citizen: A Community-Sourced Dataset for Advancing Isolated Sign Language Recognition*. [arXiv:2304.05934](https://arxiv.org/abs/2304.05934)
7. Sarkar, U., Rakesh, V. K., Chattopadhyay, B., & Samanta, T. (2026). *Studies on Sign Language Retrieval in Low-Resource Dictionary Settings*. [arXiv:2611.16621](https://arxiv.org/abs/2611.16621)
8. Momeni, L., et al. (2020). *Watch, read and lookup: learning to spot signs from multiple supervisors*. [arXiv:2010.04002](https://arxiv.org/abs/2010.04002)
9. Varol, G., et al. (2022). *Scaling up sign spotting through sign language dictionaries*. [arXiv:2205.04152](https://arxiv.org/abs/2205.04152)

台灣手語辨識

10. 楊鎮維（2020）。《雙流膨脹卷積網路之台灣手語單字辨識》。國立臺灣大學。[論文](https://tdr.lib.ntu.edu.tw/jspui/handle/123456789/68838)
11. 曾奇鈞（2025）。《基於時空圖卷積網路與深度影像之台灣手語辨識與機械手臂手勢控制介面》。國立臺灣大學。[論文](https://tdr.lib.ntu.edu.tw/jspui/handle/123456789/98761)

資料來源

- 字典：蔡素娟等(2026)。中正大學手語語言學台灣研究中心。
- 語料：張榮興(主編)(2025)。《臺灣手語語料庫》。臺北:中華民國文化部。（僅限非商業研究）

各篇和本專案的關係見[完整報告](docs/完整報告.md)第 9 節。
