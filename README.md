# 醫囑轉譯與無障礙照護決策平台（FHIR GenCare）

> **給老師／助教的 30 秒導讀**  
> 本專案針對高齡與跨語言照護情境，將原始醫囑轉譯為易讀照護卡與 FHIR R4 結構化稽核結果，並在**後端完成個資遮罩、高風險縮寫護欄、混合式 RAG 檢索（版本 `2026.1`、距離門檻 `1.1`）與結構驗證**後，再由前端連動顯示稽核徽章並鎖定高風險匯出。  
> - **Demo 影片（≤ 3 分鐘）**：`[補上 YouTube 連結]`  
> - **交付版本選擇**：正式交付為**需串接 API 的 `fhir-gencare-app.html`**（非直接雙擊 `file://` 的靜態離線版），以確保前端看到的稽核狀態與匯出鎖定皆來自真實後端輸出。

---

## 一、系統架構與安全資料流

```text
原始醫囑輸入（含繁中／縮寫／可能個資）
   │
   ▼
[1. redact_phi] ── 個資去識別化與旗標紀錄（phi_flags）
   │
   ▼
[2. deterministic_guard] ── 高風險／未收錄縮寫攔截（如 SJS → 強制人工複核）
   │
   ▼
[3. hybrid_rag_retrieve] ── 精準詞典 + 向量檢索（tw_clinical_rag_knowledge_base.json, v2026.1, 門檻 1.1）
   │
   ▼
[4. LLM 轉譯 & fhir_audit] ── 產出照護卡 + FHIR R4 結構稽核 + 合併去重 review_reason
   │
   ▼
[5. 前端 renderAuditSection] ── 顯示紅綠燈徽章、回譯核對提醒、鎖定/解鎖匯出按鈕