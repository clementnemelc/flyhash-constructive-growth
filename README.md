# 果蠅蕈狀體接線的建構式生長（FlyHash）

果蠅蕈狀體用**隨機接線**把投射神經元的訊號展開到大量 Kenyon 細胞，再由 APL 抑制只留最活躍的約 5%，亮起的細胞就是輸入的「標籤」（Dasgupta et al., 2017, *Science*）。這個 repo 檢驗：**改用依資料逐步長出的接線，能不能用更少的細胞／突觸、在相同儲存成本下，達到不輸原版的相似搜尋準確度（mAP）？**

做法：先在 MNIST 照論文協定重現 FlyHash 的基準，再比較多種生長規則（隨機加入、優先接高變異像素、針對搜尋錯誤長出修正細胞），最後在等位元（96 位元）下和資料依賴的方法（ITQ、k-means）比。每組 10 個種子，判準在動手前寫定，生長用的查詢和評分用的查詢分開。

這個 repo 只放重現下表所需的程式與結果。程式主要由 AI 工具（Claude Code）撰寫與執行。

## 主要結果與重現方式

除基線外，數字都是 10 個種子的平均，評估查詢上的 mAP（%）；k = 8（每筆資料留 8 個活躍細胞），生長到 m = 3,920 個細胞。完整協定、判準與逐種子數字在 [`experiments/flyhash/flyhash_README.md`](experiments/flyhash/flyhash_README.md)（實驗紀錄）與 [`experiments/flyhash/FLYHASH_RESULTS.md`](experiments/flyhash/FLYHASH_RESULTS.md)（逐項閱讀版）。

| 結果 | 數字 | 產生的指令 | 結果檔 | 報告 |
|---|---|---|---|---|
| 基線重現（論文設定，k = 4，50 次試驗） | FlyHash 41.2%（論文區間 39.8–49.8）、LSH 16.4%（區間 11.0–21.0） | `run_baseline.py` | `results/baseline.json` | README §7.2–7.3 |
| 生長 vs 原版 FlyHash（同為只留前 8 名） | 生長組 E 72.3% 對原版 A 50.3%，+22.0，10／10 | `grow.py`（A–E） | `results/growth/<組>_s<種子>.json` | §7.4–7.5 |
| 等位元（96 位元）的公平比較 | ITQ96 87.2%、k-means 模板 79.5%、正規化隨機稠密碼 72.7%、生長 E 72.3%；E 對隨機打平（−0.4，2／10），ITQ96 − E = +14.9（10／10）→ 判定 G3，暫停 | `supplement3.py data`、`supplement3.py grown` | `results/supplement3_data.json`、`results/supplement3_grown.json` | §7.8 |
| 量級正規化的發現 | 組 C 失敗是量級問題：正規化後 R8 細胞收進 57.0%，C_norm − A_norm = +4.4；D_norm − D_FN_norm 只剩 +1.3 | `grow.py`（*_norm 組）、`supplement3.py grown` | 同上 | §7.8 N1–N2 |
| 第四輪：從 k-means 起點再生長 | H2 69.9% 對只用 k-means 的 H0 79.5%，−9.6（0／10）；局部競爭式學習的起點只差 0.4 | `supplement4.py` | `results/supplement4.json` | §7.9 |
| 合併表與曲線 | §7.4 表、三條曲線 | `report.py` | `results/growth.json`（不入 git，可重建）、`results/growth_summary.json`、`results/curves.png` | §4.6、§7.4 |

表中 `results/` 指 `experiments/flyhash/results/`。

## 重現步驟

所有指令都在 repo 根目錄執行，只需要 CPU。

```bash
python -m pip install -r requirements.txt
python get_data.py                                   # 下載 MNIST 並校驗（約 15 MB）

# 自我檢查（幾秒）
python experiments/flyhash/evaluate.py
python experiments/flyhash/grow.py --check
python experiments/flyhash/supplement3.py --check
python experiments/flyhash/supplement4.py --check

# 1. 基線
python experiments/flyhash/run_baseline.py

# 2. 生長：每組 × 種子 0–9 各一次，互相獨立，可平行
python experiments/flyhash/grow.py --group E --seed 0
#    組別：A A8 B C D E D_FN C_norm D_norm D_FN_norm E_norm

# 3. 補充實驗（讀 results/growth/W/ 裡存好的投影矩陣）
python experiments/flyhash/supplement.py
python experiments/flyhash/supplement3.py data
python experiments/flyhash/supplement3.py grown

# 4. 第四輪：先建起點，再生長，最後彙整（種子 0–9）
python experiments/flyhash/supplement4.py init --seed 0
python experiments/flyhash/supplement4.py grow --group H2 --seed 0     # H1 | H2 | H3
python experiments/flyhash/supplement4.py summary

# 5. 合併表與曲線（需要第 2 步與 supplement3 data 的結果）
python experiments/flyhash/report.py
```

重跑會覆寫 `experiments/flyhash/results/` 裡的檔案，可以用 `git diff` 和存檔版比對；生長紀錄裡的 `seconds` 欄是執行時間，本來就會不同。

**需要多久**（7 個行程平行、每個 2 條 BLAS 執行緒時，一次執行的平均）：組 A、A8 約 0.5 分鐘；B–E 與各 *_norm 組約 13–18 分鐘；H1–H3 約 15–17 分鐘。全部 110 次生長加 30 次第四輪，7 個平行約需 5 小時。只想確認主要結論，可以只跑第 1、3 步：第 3 步直接用 repo 裡存好的投影矩陣。

### 資料

| 資料 | 來源 | 放在 |
|---|---|---|
| MNIST（70,000 × 784，像素 0–255 未縮放） | OpenML `mnist_784` version 1，以 `sklearn.datasets.fetch_openml` 下載 | `data/raw/mnist_784.npz` |

`get_data.py` 校驗的是陣列內容的 SHA-256（`X`：`5b92582e…`，`y`：`671ff9d7…`），不是 `.npz` 檔本身（`np.savez` 會把時間戳記寫進 zip）。`data/` 不進 git。實驗只用前 60,000 筆：前 10,000 筆是資料庫，第 10,000–59,999 筆給 k-means／ITQ 訓練，第 60,000–69,999 筆（官方測試集）當資料庫外查詢。

### 存好的投影矩陣

`experiments/flyhash/results/growth/W/` 有 130 個 `.npz`（int8，共約 33 MB）：組 A、A8、E、D_FN、各 *_norm 組、H1–H3，以及第四輪的起點模板（H_K：k-means，H_L：競爭式學習）。第 3 步讀的就是這些；重跑第 2、4 步會重新產生同樣的檔案。

## 重現驗證紀錄

2026-12-06 在一份乾淨的 `git clone` 上重跑（Windows 11、Python 3.13.13、numpy 2.5.2、只用 CPU，三條流程平行，每個流程 2 執行緒）。比對方式：JSON 逐一比較所有數值（忽略 `seconds`、`env`），投影矩陣 `.npz` 逐陣列完全比對。

| 步驟 | 指令 | 時間 | 和庫內結果比較 |
|---|---|---|---|
| 下載資料 | `python get_data.py` | 未計時 | SHA-256 相符 |
| 自我檢查 | `evaluate.py`、`grow.py`、`supplement3.py`、`supplement4.py` 的 `check` | 各 ≤ 2 秒 | 全部通過 |
| 基準（FlyHash、LSH） | `run_baseline.py` | 19.5 分鐘 | 平均值最大差 8×10⁻⁶（0.0008 個百分點），報告的數字都不變；差異來自浮點加總順序造成的排名平手 |
| 生長 A 組，種子 0–9 | `grow.py --group A` | 每個種子約 22 秒 | JSON 與投影矩陣完全相同 |
| 生長 E 組，種子 0 | `grow.py --group E --seed 0` | 11.6 分鐘 | 數值與投影矩陣完全相同；新版多記錄兩個計數為 0 的欄位（`init`、`R11_FN`） |
| k-means 與競爭式學習起點，種子 0 | `supplement4.py init --seed 0` | 26 秒 | `H_K_s0`、`H_L_s0` 投影矩陣完全相同 |
| 從 k-means 起點生長（H2），種子 0 | `supplement4.py grow --group H2 --seed 0` | 12.9 分鐘 | JSON 與投影矩陣完全相同 |
| ITQ、k-means 等資料驅動基準 | `supplement3.py data` | 37 分鐘 | 完全相同 |
| 生長接線在 96 位元下的比較 | `supplement3.py grown` | 7.1 分鐘 | 完全相同 |
| 讀出方式補充實驗 | `supplement.py` | 3.8 分鐘 | 完全相同 |

這次沒有重跑：生長 B、C、D、D_FN 與各 `*_norm` 組；E 組種子 1–9；H1、H3 與 H2 種子 1–9；`supplement4.py summary`；`report.py`。這些步驟用的程式碼路徑與上表相同，只換組別或種子。

## 範圍與限制

- 單一資料集（MNIST）、單一任務（相似搜尋）。結論不外推到嗅覺資料或其他任務。
- 「等位元」以標籤需要的位元數計（只留前 8 名的標籤 = 8 × ⌈log₂ m⌉ 位元；稠密碼與 ITQ 用 96 位元），不是硬體量測。
- mAP 用「只對取回的真鄰居取平均」的定義（README §7.3 的除錯紀錄說明為什麼改）；論文原式下數字會不同。
- 生長只比到 m = 3,920；判準 G3（暫停）只對這個設定成立。
- `docs/` 的兩份筆記（蕈狀體背景、生長規則）是原專案的背景文件，提到的其他筆記與資料夾這個 repo 沒有收錄。

## 目錄

```
get_data.py                  下載 MNIST 並校驗
experiments/flyhash/
  flyhash.py, evaluate.py    FlyHash／LSH 與 Dasgupta 2017 的評估協定
  run_baseline.py            第 1 天：基線網格
  grow.py                    第 2–3 天：建構式生長（組 A–E、D_FN、*_norm）
  supplement*.py             補充實驗（第二至第四輪）
  report.py                  合併表與曲線
  flyhash_README.md          實驗紀錄（協定、判準、逐輪結果）
  FLYHASH_RESULTS.md         逐項閱讀版
  results/                   所有結果檔與存好的投影矩陣
docs/                        背景筆記：D1_MUSHROOM_BODY、V3_GROWTH_RULES
```

## 參考文獻

- Dasgupta, S., Stevens, C. F., & Navlakha, S. (2017). A neural algorithm for a fundamental computing problem. *Science*, 358(6364), 793–796. https://doi.org/10.1126/science.aam9868
- Gong, Y., & Lazebnik, S. (2011). Iterative quantization: A procrustean approach to learning binary codes. *CVPR 2011*, 817–824. https://doi.org/10.1109/CVPR.2011.5995432
