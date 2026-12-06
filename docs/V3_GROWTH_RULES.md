---
type: 結果報告
purpose: 把「13 條可以變成生長規則的想法」整理成可執行的工作順序：每條的依據、要長出什麼、限制、成本，以及最後用什麼量測它有沒有用。
summary: |
  13 條規則依「精確 → 結構 → 啟發式 → 殘差 → 訊號」分成五組，全部都要能掛在同一支生長器的「候選提案 → 打分 → 選一個 → 凍結」介面上，才能單獨開關做消融。
  起手順序不變但補了驗收標準：先用 4 位元以內的函數做出尺（第 1 條），再做最便宜的三條（第 3、8、11 條），最後用窗口替換（第 2 條）當後處理量「還能縮多少」。
  每條規則都要回報「規模差距」與「成本差距」兩個數字，並註明對照的是已證明最優、已知最佳、還是下界；否則「離最優多遠」這句話沒有意義。
status: active
date: 2026-11-23
cites: ["[[V3_WHY_CONSTRUCTIVE]]", "[[V3_NEIGHBORS]]", "[[V3_NOTFOUND_HARDNESS]]"]
---

# 13 條生長規則：實作順序、依據與量測

> 來源：2026-11-23 的設計整理，內容出自使用者提供的 13 條規則草稿（修訂版：第 2 條的窗口替換補上 Soeken 等人 2018 的 SAT 精確合成）。
> 標記沿用本專案慣例：**[文獻]** 文獻明確支持｜**[推論]** 由文獻推得｜**[未見]** 本次檢索範圍內未見。
> 這是一份**工作單**：程式碼目前只有 `src/bi3/construct/` 的套件骨架（`docs/CODEMAP.md` 顯示 0 個符號），所以下面寫的是介面與驗收標準，不是對現有函式的修改。
> scite 這次不可用（方案未開通），引用只到摘要／全文的層級，沒有引用語句統計。

## 0. 一句話

這 13 條不是 13 個獨立功能，而是**一支生長器的 13 個候選提案來源**。要能比較它們，就得先有共同的介面、共同的尺、共同的量測；否則做完只會得到 13 個無法互相對照的結果。

## 1. 共同介面（先寫這個，再寫任何一條規則）

**[推論]** 建議的最小介面：

```
propose(state, task) -> list[Candidate]
Candidate = { kind, 接哪些輸入, 輸出函數, 權重初值, 估計成本, 來源規則 }
score(candidate, state) -> float
```

- `state` 要能回答三件事：目前網路的真值表或近似輸出、每個節點的扇出、剩下的殘差函數。
- 每個 `Candidate` 必須標**來源規則編號**，消融實驗才知道關掉的是哪一條。
- `score` 至少要能算兩種：**降低多少誤差**（準確度面）與**增加多少成本**（LUT／突觸／fan-in 面）。兩者要能分開回報，不能先合成一個純量再比較，否則看不出取捨。
- 凍結策略（長完就凍結、或允許微調）要是 `state` 的參數，不能寫死在規則裡。

## 2. A 組：精確型

### 規則 1：SAT 精確合成（當作「尺」）

- **依據** [文獻]：把「是否存在 s 個閘的電路能計算 f」寫成 SAT 或 QBF 公式，從 s = 1 逐步加大，第一個可滿足的 s 就是最小規模。草稿把起源歸給 Kojevnikov 等人；這個歸屬本文**沒有核對到具體篇名**，但這條線可核對的代表如下：
  - Haaswijk、Soeken、Mishchenko、De Micheli（2020）〈SAT-Based Exact Synthesis: Encodings, Topology Families, and Parallelism〉——系統比較 SAT 編碼與拓撲族；該文把最早的 SAT 精確合成追溯到 Eén 的「Practical SAT」教學（FMCAD）。
  - Soeken、Haaswijk、Testa、Mishchenko、Amarù、Brayton、De Micheli（DATE 2018）〈Practical Exact Synthesis〉——把精確合成做成可用的引擎，並討論多種應用（含 majority 形式）。
  - Reichl、Slivovsky、Szeider（AAAI 2023）〈Circuit Minimization with QBF-Based Exact Synthesis〉——處理多輸出子電路的「不在乎」項，是窗口替換（第 2 條）的直接依據。
- **生長規則**：不在生長時用，而是**離線**對 ≤ 4 個變數的目標函數求出真正最小網路（閾值神經元版），存成 `experiments/<study>/optimal.json`。
- **限制** [文獻]：Kulikov、Pechenev、Slezkin（2021）的摘要寫得很直白：找大小 7 的電路「in a blink of an eye」，找大小 13 「may take more than a week」。所以「8 個變數」不是硬界，**真正的界是「幾分鐘內跑得完」**；4 個變數的完全枚舉是安全的起點，8 個變數要視函數結構而定。
- **驗收**：`optimal.json` 裡每個函數都有 `status: proven_optimal | best_known | lower_bound` 三種標記之一，且大小、突觸數、fan-in 分開記。

### 規則 2：窗口替換（peephole）

- **依據** [文獻]
  - Soeken、Haaswijk、Testa、Mishchenko、Amarù、Brayton、De Micheli（DATE 2018）〈Practical Exact Synthesis〉：把精確合成當成「換掉小區塊」的引擎，是窗口替換在精確合成端的依據。
  - Kulikov、Pechenev、Slezkin（2021）〈SAT-based Circuit Local Improvement〉：走訪所有中等大小的子電路，用 SAT 檢查能不能換成更小的實作；他們用這個方法證明了對稱函數的新上界，也重現了數十年前手推的界。
  - Reichl、Slivovsky、Szeider（2023）的 QBF 版進一步處理「子電路的輸出有多個下游、只在乎某些輸入組合」的情況。
- **生長規則**：網路長到一定規模後，掃描所有 3–4 個神經元、輸入 ≤ 6 的窗口，用 SAT 換成最小結構，再繼續長；可重複到不動點。
- **限制** [推論]：這是**局部**最小化，不保證全域最優；窗口越大越貴，且換掉之後扇出可能改變，要重算成本。
- **驗收**：在固定預算的網路上，回報「替換前 / 替換後的規模」與「替換花費的秒數」；這個差值就是「生長規則離局部最優多遠」的直接指標。

### 規則 3：閾值函數判定（LP／ILP）

- **依據** [文獻]
  - 一個布林函數是否能用單一線性閾值函數實現，等價於一組線性不等式是否有解，可以用 LP 判定；古典處理見 Muroga（1971）《Threshold Logic and Its Applications》。
  - TELS 一系的「用 ILP 判定閾值函數、再合併節點」在 v3 的 `V3_INIT_GROWTH_LITREVIEW` 已列；本篇核對到的是 Zhang、Gupta、Zhong、Jha 的 DATE 2004 版（Springer 2008 書章版，〈Synthesis and Optimization of Threshold Logic Networks with Application to Nanotechnologies〉），其參考文獻明確用 LP solver。
- **生長規則**：每次要加新單元前，先檢查「剩下要學的殘差函數」是不是閾值函數。是的話一個神經元解決；不是才分解。
- **跟抑制的關係** [推論]：閾值函數是單調的（每個變數只以一種方向影響輸出，最多差一個正負號），所以「同一個變數在殘差裡有時要正、有時要負」就代表**必須拆成多個單元**，而且其中一部分要用抑制性突觸。這給了一條可直接實作的規則：檢查殘差對每個變數的偏相關符號，符號不一致的變數就是「必須分解」的訊號，也決定新突觸的正負號。
- **限制** [推論]：LP 判定只回答「是不是」，不回答「最小的網路長什麼樣」；殘差若不是完全指定（BCI 的情形），要先定義「不在乎」怎麼進 LP。
- **驗收**：對每個測試函數，回報「殘差是否閾值」的判定與 LP 耗時；並統計「因符號不一致而被迫分解」的次數。

## 3. B 組：結構型

### 規則 4：函數分解（Ashenhurst／Curtis）

- **依據** [文獻]：若 f(x) = g(h(x_A), x_B)，則 x_A 可以先壓縮成少數幾個中間值；判斷方法是固定 x_B 後，數 x_A 上子函數的種類數（分解表的欄重數）。古典出處是 Ashenhurst（1957）與 Curtis（1962）的分解理論。
- **生長規則**：對變數分組計算欄重數；重數為 k，就為 x_A 長出約 ⌈log₂k⌉ 個壓縮單元。
- **限制** [推論]：要嘗試的分組方式是指數多，必須搭配啟發式；建議用第 8 條（限制敏感度）高的變數先分組。
- **驗收**：在 4–6 變數的函數上，回報「找到的分解」與「精確最優」的規模差距；若差距大，代表啟發式分組沒找到好的 partition。

### 規則 5：香農展開與子函數共享（BDD 思路）

- **依據** [文獻]：f = x̄·f₀ + x·f₁；BDD 能縮小規模的關鍵是合併相同的子函數（Bryant 1986〈Graph-Based Algorithms for Boolean Function Manipulation〉）。
- **生長規則**：沿變數展開，遇到相同（或 NPN 等價）的子函數就共用同一個子網路。
- **價值** [推論]：這是讓電路比公式小的主要機制（扇出重用）；梯度方法很少自己發現這一點。
- **限制** [推論]：共用會讓「每個節點只有一個輸出」的假設失效，成本模型要能算扇出；子函數等價的判定在 n 大時很貴，要先做 NPN 正規化（第 9 條）。
- **驗收**：回報「共用前 / 共用後」的節點數與扇出分佈。

### 規則 6：已驗證模組庫的歸約組合

- **依據** [文獻＋專案]：歸約——把大問題拆成已解好的小問題。乘法 → 部分積 → 多數相加 → 全加器是標準的硬體分解；v3 的 RCG 與 8 位元漣波進位探測已經是這個方向的雛形（見 `V3_WHY_CONSTRUCTIVE` 的版本 A）。
- **生長規則**：維護一個已驗證的模組庫（全加器、比較器、多數決……），生長時先嘗試把子問題對應到庫裡的模組，直接放入並凍結。
- **限制** [推論]：組合結果正確，但不一定最優；而且「對應到哪個模組」本身是子圖同構問題，要用啟發式（先比真值表签名，再比 fan-in 數）。
- **驗收**：對 4×4 乘法器，回報「用模組庫長出來的規模」與「精確最優」的差距；再用第 2 條看看能不能縮。

### 規則 7：對稱函數偵測

- **依據** [文獻]：只跟「有幾個輸入為 1」有關的函數（多數決、計數、奇偶性）在閾值邏輯裡特別便宜——多數決只要一個神經元。
- **生長規則**：先檢查殘差對某組變數是否對稱（置換不變）；是的話，用一層「計數神經元」（閾值 1、2、3……）加一層組合，而不是一般分解。
- **限制** [推論]：奇偶性雖然對稱，但不是單一閾值函數，仍需要多個單元；「對稱」只保證可以用計數網路，不保證最小。
- **驗收**：對多數決、計數、奇偶性三類，回報「偵測到的對稱群」與「用計數網路 vs 一般分解」的規模差。

## 4. C 組：啟發式

### 規則 8：限制敏感度（借自閘消去）

- **依據** [文獻]：閘消去的核心是「固定一個變數後，電路簡化了多少」；這條線的極限見 Golovnev、Hirsch、Knop、Kulikov（2016／JCSS 2018）〈On the limits of gate elimination〉。
- **生長規則**：對每個變數 xᵢ，比較 f|xᵢ=0 與 f|xᵢ=1 跟 f 的差異（完全指定時精確算，BCI 時用資料估計），敏感度高的優先分配生長預算。
- **優點** [推論]：計算便宜、可從資料估計，適合不完全指定的 BCI 任務。
- **限制** [推論]：敏感度是**啟發式**，不是最優性保證；對稱函數（如 parity）每個變數的敏感度都一樣，這條規則在那裡退化成隨機。
- **驗收**：回報「依敏感度排序生長」與「隨機排序生長」在同預算下的規模與準確度差。

### 規則 9：NPN 正規化與閘型分類

- **依據** [文獻]：NPN 等價（輸入取反、輸入置換、輸出取反）的函數有相同的最小電路大小；這一類等價類在精確合成與分類裡被廣泛使用（例如 Haaswijk 等人的 NPN 分類工作）。
- **生長規則**：候選單元先轉成 NPN 正規形再去重；並區分「AND 型」（容易連鎖消去）與「XOR 型」（瓶頸來源）。
- **限制** [未見]：「二元閘只剩 AND 型與 XOR 型兩類」這個具體分類**本文沒有核對到原始出處**；NPN 正規化本身是標準技術，但「AND 型 vs XOR 型」的二分要當成工作假設，不要寫成定理。
- **驗收**：回報「去重前 / 去重後」的候選數，以及快取命中率。

### 規則 10：扇出重用分數

- **依據** [推論]：電路比公式小，是因為中間結果被多個下游共用（與第 5 條同源，但這裡是打分而不是展開）。
- **生長規則**：候選單元的分數 = 它能同時降低多少個輸出的誤差；優先保留扇出大的單元。
- **限制** [推論]：這是對 cascade-correlation「只看與殘差的相關性」的改進，但扇出大的單元通常也比較貴，成本項要一起算。
- **驗收**：比較「只按誤差降幅排序」與「誤差降幅 × 扇出」兩種分數的最終規模。

## 5. D 組：殘差驅動

### 規則 11：Upstart 式的錯誤分流（含抑制）

- **依據** [文獻]：Upstart（Frean 1990）把錯誤分成「不該發火卻發火」與「該發火卻沒發火」兩類，各長一個子單元去修正；`V3_INIT_GROWTH_LITREVIEW` 已指出這與 residual-firing growth 概念相近。
- **生長規則**：修正「錯誤發火」的子單元接**抑制性**突觸，修正「錯誤沉默」的接**興奮性**突觸。這讓生長規則明確使用抑制，而不是偏向單調結構。
- **限制** [推論]：兩類錯誤可能同時存在於同一個樣本，需要定義優先順序或允許同時長兩個單元。
- **驗收**：回報「有抑制 / 只有興奮」兩種版本在需要非單調解的函數（如 XOR、parity）上的成功率。

### 規則 12：子集搜尋（高階交互作用）

- **依據** [文獻]：稀疏 parity 這類問題，梯度幾乎得不到訊號（Shalev-Shwartz 等 2017 的隨機 parity 實驗；見 `V3_NOTFOUND_HARDNESS`），但組合搜尋可以直接找到相關的變數子集。
- **生長規則**：當殘差與任何單一變數都不相關、但仍然很大時，改為搜尋 2–3 個變數的子集（XOR 或乘積），找到就長一個專門的單元。
- **限制** [推論]：子集數是 C(n,3)，n 大時要抽樣或限制在敏感度高的變數上。
- **驗收**：在 parity 與其變體上，回報「單變數規則失敗、子集規則成功」的比例。

## 6. E 組：訓練新單元的訊號

### 規則 13：局部目標（Forward-Forward 與局部損失前向梯度）

- **依據** [文獻]：Forward-Forward 用兩次前向傳遞、逐層好度函數；局部損失前向梯度的經驗是**目標要切得很細，每個局部損失只管少量參數**，並把擾動加在激活而非權重上（Ren、Kornblith、Liao & Hinton，ICLR 2023）。
- **用法** [推論]：用來訓練剛長出來的單元，不需要反向傳播，符合片上學習的限制；「只訓練最新長出的單元」正好對應「每個局部損失只管少量參數」。
- **限制** [推論]：FF 在論文的小問題上比反向傳播慢、泛化略差；局部損失前向梯度是在 MNIST／CIFAR-10 上匹配反向傳播，不是全面勝過。
- **驗收**：回報「凍結舊單元、只用局部目標訓練新單元」與「全部用反向傳播重訓」在重新校準成本與準確度上的差。

## 7. 總表

| # | 規則 | 依據 | 適用規模 | 適用任務 | 起手難度 | 主要風險 |
|---|---|---|---|---|---|---|
| 1 | SAT 精確合成 | Soeken 2018；Haaswijk 2020；Reichl 2023 | ≤ 4 變數（安全）；8 要看結構 | 完全指定 | 中 | 當成尺，不是生長規則 |
| 2 | 窗口替換 | Soeken 2018；Kulikov 2021；Reichl 2023 | 任意（局部） | 完全指定 | 中 | 只到局部最優 |
| 3 | 閾值函數判定 | Muroga；TELS 系 | 中 | 兩者 | **低** | 「不在乎」怎麼進 LP |
| 4 | 函數分解 | Ashenhurst／Curtis | 中 | 完全指定為主 | 中 | 分組是指數多 |
| 5 | 香農展開＋共享 | Bryant 1986 | 中 | 完全指定 | 中 | 扇出成本、等價判定 |
| 6 | 模組庫歸約 | 歸約；RCG | 大 | 算術類 | **低** | 組合正確但不最優 |
| 7 | 對稱函數偵測 | 閾值邏輯 | 中 | 兩者 | 低 | 對稱 ≠ 最小 |
| 8 | 限制敏感度 | 閘消去 | 大 | 兩者（含 BCI） | **低** | 對稱函數上退化 |
| 9 | NPN 正規化 | 取反等價 | 小到中 | 完全指定 | 低 | 二分法未經核對 |
| 10 | 扇出重用分數 | 電路 vs 公式 | 大 | 兩者 | 低 | 扇出大也貴 |
| 11 | Upstart 分流（含抑制） | Frean 1990 | 大 | 兩者 | **低** | 兩類錯誤同時出現 |
| 12 | 子集搜尋 | 稀疏 parity | 中 | 兩者 | 中 | 子集數爆炸 |
| 13 | 局部目標 | Hinton 2022；Ren 2023 | 大 | 兩者 | 中 | 只在特定規模驗證過 |

## 8. 建議的起手順序（含驗收）

**第 0 步：先做介面與記錄格式。**
沒有 `Candidate`、`score`、`optimal.json` 這三個東西，後面 13 條做完也無法互相對照。

**第 1 步：做尺（第 1 條）。**
對 4 位元以內的函數（含 AND、XOR、多數決、全加器）求出真正的最小網路，存成 `optimal.json`，每個函數標明 `proven_optimal`。驗收：每條規則的結果都能自動算出「規模差距」與「成本差距」。

**第 2 步：最便宜的三條（第 3、8、11 條）。**
它們都只需要真值表與殘差，不需要 SAT，實作成本最低，而且同時適用布林驗證任務與 BCI。
- 第 3 條：殘差是否閾值 → 決定「一個單元解決」還是「必須分解」。
- 第 8 條：敏感度排序 → 決定先長哪個變數。
- 第 11 條：錯誤分流 → 決定突觸正負號。
驗收：三者各自開關的消融表，附規模差距與 BCI 上的重新校準成本。

**第 3 步：窗口替換當後處理（第 2 條）。**
在「第 2 步長出來的網路」上跑窗口替換，量「還能縮多少」。這個數字本身，就是「生長規則離局部最優多遠」的直接指標。

**第 4 步：其餘按「成本/效益」排。**
第 7、10 條是打分函式，不改結構，可以最早接上；第 4、5、6、9、12 條會改結構，彼此可能衝突，要一條一條加、每次加完重跑消融。

## 9. 這份工作單沒有解決的問題

- **BCI 的「不在乎」怎麼定義**：第 3、4、8 條在完全指定的布林函數上有明確版本，但在不完全指定的資料上，要先定義「哪些輸入組合不需要正確」。這是 v3 B2 的實驗設計問題，不是這 13 條能回答的。
- **成本模型還沒接上**：所有「規模」目前指神經元數與突觸數；FPGA 的 LUT、延遲、功率要等 `src/bi3/cost/` 有實作才能算。在那之前，`optimal.json` 只能存結構成本。
- **「AND 型 vs XOR 型」的二分**：這是工作假設，引用前要補原始出處（見 §4 規則 9）。

## 參考文獻

- Ashenhurst, R. L. (1957). The decomposition of switching functions. *Proceedings of the International Symposium on the Theory of Switching*, 74–116.
- Bryant, R. E. (1986). Graph-based algorithms for Boolean function manipulation. *IEEE Transactions on Computers*, C-35(8), 677–691. https://doi.org/10.1109/TC.1986.1676819
- Curtis, H. A. (1962). *A New Approach to the Design of Switching Circuits*. Van Nostrand.
- Frean, M. (1990). The upstart algorithm: A method for constructing and training feedforward neural networks. *Neural Computation*, 2(2), 198–209. https://doi.org/10.1162/neco.1990.2.2.198
- Golovnev, A., Hirsch, E. A., Knop, A., & Kulikov, A. S. (2018). On the limits of gate elimination. *Journal of Computer and System Sciences*, 96, 107–119. https://doi.org/10.1016/j.jcss.2018.04.005
- Haaswijk, W., Soeken, M., Mishchenko, A., & De Micheli, G. (2020). SAT-based exact synthesis: Encodings, topology families, and parallelism. *IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems*, 39(4), 871–884. https://doi.org/10.1109/TCAD.2019.2897703
- Kulikov, A. S., Pechenev, D., & Slezkin, N. (2021). SAT-based circuit local improvement. arXiv:2102.12579; MFCS 2022, LIPIcs 241, 67:1–67:15. https://arxiv.org/abs/2102.12579
- Muroga, S. (1971). *Threshold Logic and Its Applications*. Wiley.
- Reichl, F.-X., Slivovsky, F., & Szeider, S. (2023). Circuit minimization with QBF-based exact synthesis. *AAAI 2023*, 37(4), 4087–4094. https://doi.org/10.1609/aaai.v37i4.25524
- Soeken, M., Haaswijk, W., Testa, E., Mishchenko, A., Amarù, L. G., Brayton, R. K., & De Micheli, G. (2018). Practical exact synthesis. *DATE 2018*, 309–314. https://doi.org/10.23919/DATE.2018.8342027
- Shalev-Shwartz, S., Shamir, O., & Shammah, S. (2017). Failures of gradient-based deep learning. *ICML 2017*, PMLR 70, 3067–3075.
- Zhang, R., Gupta, P., Zhong, L., & Jha, N. K. (2008). Synthesis and optimization of threshold logic networks with application to nanotechnologies. In *Design, Automation, and Test in Europe* (pp. 325–343). https://doi.org/10.1007/978-1-4020-6488-3_24
- Hinton, G. (2022). The forward-forward algorithm: Some preliminary investigations. arXiv:2212.13345.
- Ren, M., Kornblith, S., Liao, R., & Hinton, G. (2023). Scaling forward gradient with local losses. *ICLR 2023*. arXiv:2210.03310.
- Edelman, B. L., Edelman, E., Goel, S., Malach, E., & Srebro, N. (2023). The complexity of sparse parity: Solvable and sparse parity: Unsolvable problems. arXiv:2304.02770. **（書目待核對）**
