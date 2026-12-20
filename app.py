import json
import os
import re
import traceback
from typing import Any, Dict, List

import faiss
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# 1. 設定 Google Gemini API Key（嚴禁寫死預設金鑰）
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("Missing GEMINI_API_KEY environment variable")

client = genai.Client(api_key=GEMINI_API_KEY)

EMBED_MODEL = "gemini-embedding-001"
LLM_MODEL = "gemini-3.5-flash-lite"

app = FastAPI(title="FHIR-GenCare Hybrid RAG API (Gemini Edition)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. 載入知識庫 JSON
with open("tw_clinical_rag_knowledge_base.json", "r", encoding="utf-8") as f:
    kb = json.load(f)

docs = []
for item in kb.get("clinical_lexicon", []):
    sources = item.get("sources") or ([item["source"]] if item.get("source") else [])
    version = item.get("version", "2026.1")
    effective_date = item.get("effective_date", "2026-01-01")
    text = (
        f"術語: {item['term']} | 意義: {item['tw_meaning']} | "
        f"印尼文: {item['id_meaning']} | 來源: {'; '.join(sources)} | "
        f"版本: {version} ({effective_date})"
    )
    docs.append({
        "content": text,
        "metadata": {
            "id": item.get("id"),
            "type": "lexicon",
            "term": item.get("term"),
            "version": version,
            "effective_date": effective_date,
        },
    })

for rule in kb.get("conflict_rules", []):
    sources = rule.get("sources") or ([rule["source"]] if rule.get("source") else [])
    rule_id = rule.get("rule_id") or rule.get("id") or "RULE_UNKNOWN"
    conflict_name = rule.get("conflict_name") or rule.get("rule") or ""
    severity = rule.get("severity") or ""
    guidance_zh = rule.get("clinical_guidance_zh") or rule.get("guidance_zh") or ""
    guidance_id = rule.get("clinical_guidance_id") or rule.get("guidance_id") or ""
    version = rule.get("version", "2026.1")
    effective_date = rule.get("effective_date", "2026-01-01")

    text = (
        f"衝突規則: {conflict_name} | 等級: {severity} | "
        f"指引: {guidance_zh} | 印尼文: {guidance_id} | "
        f"來源: {'; '.join(sources)} | 版本: {version} ({effective_date})"
    )
    docs.append({
        "content": text,
        "metadata": {
            "id": rule_id,
            "type": "conflict_rule",
            "version": version,
            "effective_date": effective_date,
        },
    })


# 3. 使用 Gemini Embedding 建立 FAISS 向量資料庫
def embed_texts(texts: List[str]) -> np.ndarray:
    res = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
    )
    vectors = [e.values for e in res.embeddings]
    return np.array(vectors, dtype="float32")


doc_vectors = embed_texts([d["content"] for d in docs])
index = faiss.IndexFlatL2(doc_vectors.shape[1])
index.add(doc_vectors)


# 4. 定義輸入與輸出 Schema（Pydantic 強型別驗證）
class OrderRequest(BaseModel):
    patient_name: str = "王奶奶"
    dept: str = "跨科整合門診"
    raw_order: str


class MedCardItem(BaseModel):
    icon: str = Field(description="代表圖示，限用: ☀️ / 🍚🌙 / 🚨 / 📅 / 💊")
    time_zh: str = Field(description="繁中時間標籤，如 早上 07:00")
    time_id: str = Field(description="印尼文時間標籤，如 Pagi 07:00")
    title_zh: str
    desc_zh: str
    title_id: str
    desc_id: str
    back_zh: str = Field(description="desc_id 回譯繁體中文")


class CareCardOutput(BaseModel):
    has_conflict: bool = Field(description="是否偵測到跨科用藥或檢查禁忌衝突")
    severity: str = Field(description="風險等級: NONE / MEDIUM / HIGH / CRITICAL")
    conflict_zh: str = Field(description="若 has_conflict 為 true，填寫繁中警示")
    conflict_id: str = Field(description="若 has_conflict 為 true，填寫印尼文警示")
    conflict_back_zh: str = Field(description="conflict_id 回譯繁中")
    med_cards: List[MedCardItem] = Field(description="拆解後的各筆照護卡片項目")
    fhir_bundle_json: str = Field(description="標準 HL7 FHIR R4 Bundle JSON 字串（含 MedicationRequest / ServiceRequest / DetectedIssue）")
    requires_human_review: bool = Field(description="若含未知冷門縮寫或 RAG 未收錄之高風險指令，設為 true")
    flagged_terms: List[str] = Field(description="觸發人工複核的未知縮寫清單")
    review_reason: str = Field(description="需要人工確認的原因，無則留空")


VECTOR_DISTANCE_THRESHOLD = 1.1
ALLOWED_FHIR_TYPES = {"MedicationRequest", "ServiceRequest", "DetectedIssue"}
HIGH_RISK_KEYWORDS = ["NPO", "禁食", "WARFARIN", "INSULIN", "胰島素", "降血糖"]
UNKNOWN_ABBR_WATCHLIST = ["SJS", "QOD", "M.B.D."]


def _strip_code_fences(raw_text: str) -> str:
    text = raw_text.strip()
    text = re.sub(r"^\s*```(?:json)?\s*\r?\n?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\r?\n?\s*```\s*$", "", text)
    return text.strip()


def _extract_json_slice(text: str) -> str:
    obj_start, obj_end = text.find("{"), text.rfind("}")
    if obj_start != -1 and obj_end != -1 and obj_end > obj_start:
        return text[obj_start : obj_end + 1]

    arr_start, arr_end = text.find("["), text.rfind("]")
    if arr_start != -1 and arr_end != -1 and arr_end > arr_start:
        return text[arr_start : arr_end + 1]

    return text


def _remove_trailing_commas_outside_strings(text: str) -> str:
    out: list[str] = []
    in_string = False
    escaped = False
    n = len(text)

    for i, ch in enumerate(text):
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            continue

        if ch == ",":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and text[j] in "}]":
                continue

        out.append(ch)

    return "".join(out)


def _escape_control_chars_in_strings(text: str) -> str:
    out: list[str] = []
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                out.append(ch)
                escaped = False
            elif ch == "\\":
                out.append(ch)
                escaped = True
            elif ch == '"':
                out.append(ch)
                in_string = False
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            else:
                out.append(ch)
        else:
            if ch == '"':
                in_string = True
            out.append(ch)
    return "".join(out)


def parse_fhir_json_tolerant(raw_payload: Any) -> dict[str, Any]:
    if isinstance(raw_payload, (dict, list)):
        return {
            "ok": True,
            "data": raw_payload,
            "repaired": False,
            "error": None,
            "snippet": None,
        }

    if not isinstance(raw_payload, str) or not raw_payload.strip():
        return {
            "ok": False,
            "data": None,
            "repaired": False,
            "error": "empty_or_non_string_payload",
            "snippet": None,
        }

    cleaned = _extract_json_slice(_strip_code_fences(raw_payload))

    try:
        data = json.loads(cleaned)
        return {
            "ok": True,
            "data": data,
            "repaired": False,
            "error": None,
            "snippet": None,
        }
    except json.JSONDecodeError as first_err:
        repaired_text = _remove_trailing_commas_outside_strings(cleaned)
        repaired_text = _escape_control_chars_in_strings(repaired_text)
        repaired_text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", repaired_text)
        repaired_text = re.sub(r"([{,]\s*)'([^']+?)'(\s*:)", r'\1"\2"\3', repaired_text)

        try:
            data = json.loads(repaired_text)
            return {
                "ok": True,
                "data": data,
                "repaired": True,
                "error": f"repaired_after: {first_err}",
                "snippet": None,
            }
        except json.JSONDecodeError as second_err:
            pos = max(0, second_err.pos - 40)
            snippet = repaired_text[pos : second_err.pos + 40]
            return {
                "ok": False,
                "data": None,
                "repaired": False,
                "error": f"{second_err.msg}: line {second_err.lineno} column {second_err.colno} (char {second_err.pos})",
                "snippet": snippet,
            }


def build_fallback_fhir_bundle(req: OrderRequest, result: CareCardOutput) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []

    for idx, item in enumerate(result.med_cards or [], start=1):
        entries.append({
            "fullUrl": f"urn:uuid:med-{idx}",
            "resource": {
                "resourceType": "MedicationRequest",
                "status": "active",
                "intent": "order",
                "subject": {"display": req.patient_name},
                "medicationCodeableConcept": {"text": item.title_zh},
                "dosageInstruction": [{
                    "text": f"{item.time_zh}｜{item.desc_zh}（ID: {item.desc_id}）",
                    "timing": {
                        "repeat": {
                            "timeOfDay": [item.time_zh]
                        }
                    },
                }],
            },
        })

    if result.has_conflict:
        entries.append({
            "fullUrl": "urn:uuid:issue-conflict",
            "resource": {
                "resourceType": "DetectedIssue",
                "status": "preliminary",
                "severity": "moderate" if result.severity in {"MEDIUM", "NONE"} else "high",
                "detail": result.conflict_zh or result.review_reason or "跨科醫囑需人工確認",
            },
        })

    if not entries:
        entries.append({
            "fullUrl": "urn:uuid:service-order",
            "resource": {
                "resourceType": "ServiceRequest",
                "status": "active",
                "intent": "order",
                "subject": {"display": req.patient_name},
                "code": {"text": req.raw_order},
            },
        })

    return {
        "resourceType": "Bundle",
        "type": "collection",
        "entry": entries,
    }


def redact_phi(text: str) -> tuple[str, list[str]]:
    flags = []
    masked = text

    if re.search(r"\b[A-Z][12]\d{8}\b", masked):
        masked = re.sub(r"\b[A-Z][12]\d{8}\b", "[ID_MASKED]", masked)
        flags.append("疑似身分證/居留證號")

    if re.search(r"\b09\d{8}\b|\b0\d{1,2}-?\d{6,8}\b", masked):
        masked = re.sub(r"\b09\d{8}\b|\b0\d{1,2}-?\d{6,8}\b", "[PHONE_MASKED]", masked)
        flags.append("疑似聯絡電話")

    if re.search(r"(病歷號|MRN|Chart)[:：]?\s*[A-Za-z0-9\-]{4,}", masked, re.IGNORECASE):
        masked = re.sub(
            r"(病歷號|MRN|Chart)[:：]?\s*[A-Za-z0-9\-]{4,}",
            r"\1:[MRN_MASKED]",
            masked,
            flags=re.IGNORECASE,
        )
        flags.append("疑似病歷號")

    return masked, flags


def deterministic_guard(raw_order: str, exact_hits: list[dict]) -> dict:
    upper = raw_order.upper()
    hit_terms = {str(h.get("term", "")).upper() for h in exact_hits}
    flagged = [abbr for abbr in UNKNOWN_ABBR_WATCHLIST if abbr in upper and abbr not in hit_terms]
    has_high_risk = any(k.upper() in upper for k in HIGH_RISK_KEYWORDS)
    return {
        "has_high_risk_keyword": has_high_risk,
        "flagged_terms": flagged,
        "force_review": bool(flagged),
    }


def validate_fhir_bundle(bundle_str: Any) -> tuple[bool, str, dict[str, Any]]:
    parsed = parse_fhir_json_tolerant(bundle_str)
    if not parsed["ok"]:
        detail = f"FHIR JSON 解析失敗（疑似多餘逗號或語法錯誤）: {parsed['error']}"
        return False, detail, {
            "repaired": False,
            "error": parsed["error"],
            "snippet": parsed["snippet"],
        }

    data = parsed["data"]
    repaired = parsed["repaired"]

    if not isinstance(data, dict) or data.get("resourceType") != "Bundle":
        return False, "缺少頂層 Bundle resourceType", {"repaired": repaired}

    entries = data.get("entry")
    if not isinstance(entries, list) or len(entries) == 0:
        return False, "Bundle.entry 為空或格式錯誤", {"repaired": repaired}

    found_types = set()
    for entry in entries:
        res = entry.get("resource") if isinstance(entry, dict) else None
        if isinstance(res, dict) and res.get("resourceType"):
            found_types.add(res["resourceType"])

    if not (found_types & ALLOWED_FHIR_TYPES):
        return False, f"缺少核心臨床資源（目前僅見: {sorted(found_types)}）", {"repaired": repaired}

    suffix = "（已自動修復 JSON 尾端逗號，建議人工核對）" if repaired else ""
    return True, f"FHIR R4 檢核通過（包含: {sorted(found_types)}）{suffix}", {"repaired": repaired}


def hybrid_rag_retrieve(query: str) -> Dict:
    exact_hits = []
    for item in kb.get("clinical_lexicon", []):
        term = item.get("term", "")
        if not term:
            continue
        pattern = r"\b" + re.escape(term) + r"\b"
        if re.search(pattern, query, flags=re.IGNORECASE):
            exact_hits.append({
                "id": item.get("id"),
                "term": term,
                "tw_meaning": item.get("tw_meaning"),
                "id_meaning": item.get("id_meaning"),
                "source": item.get("source"),
                "source_type": item.get("source_type", "官方衛教手冊"),
                "version": item.get("version", "2026.1"),
                "effective_date": item.get("effective_date", "2026-01-01"),
            })

    q_vec = embed_texts([query])
    distances, indices = index.search(q_vec, k=3)

    vector_hits = []
    best_distance = 999.0
    for dist, idx in zip(distances[0], indices[0]):
        if idx < 0:
            continue
        score = float(dist)
        best_distance = min(best_distance, score)
        vector_hits.append({
            "content": docs[idx]["content"],
            "metadata": docs[idx]["metadata"],
            "l2_distance": round(score, 4),
        })

    is_low_confidence = (len(exact_hits) == 0 and best_distance > VECTOR_DISTANCE_THRESHOLD)
    return {
        "exact_hits": exact_hits,
        "vector_hits": vector_hits,
        "best_distance": round(best_distance, 4),
        "threshold": VECTOR_DISTANCE_THRESHOLD,
        "is_low_confidence": is_low_confidence,
    }


@app.post("/api/analyze")
def analyze_order(req: OrderRequest):
    try:
        # 1. 個資去識別化遮罩 + Hybrid RAG 檢索 + 確定性臨床護欄
        safe_order, phi_flags = redact_phi(req.raw_order)
        rag_context = hybrid_rag_retrieve(safe_order)
        guard = deterministic_guard(safe_order, rag_context["exact_hits"])

        system_prompt = """
        你是台灣醫療資訊與跨語言照護轉譯專家。請嚴格依據提供的【RAG 檢索結果】解析醫囑。
        規則：
1. 若出現 RAG 字典沒有定義的冷門或高風險縮寫（如 SJS、QOD、M.B.D. 等），嚴禁猜測，必須將 requires_human_review 設為 true 並填入 flagged_terms。
2. 印尼文翻譯後，必須提供準確的 back_zh / conflict_back_zh（回譯繁中）供家屬核對。
3. 遇 NPO 衝突時，提醒家屬「報到時主動詢問醫護人員」，不可直接命令病患永久停藥。
4. 若【RAG 向量檢索規則】包含 MEDIUM 以上衝突（如 CONF-003 飯後藥遇禁食/未進食），必須在對應的 med_cards 說明中納入提醒。
5. fhir_bundle_json 必須是嚴格合法、可被 json.loads 解析的 HL7 FHIR R4 Bundle JSON 字串（嚴禁多餘逗號），且日期不得沿用 2023 等過期範例年份；timing 時間點請放在 timing.repeat.timeOfDay。
        """

        user_prompt = f"""
        【病患】：{req.patient_name}（{req.dept}）
        【原始醫囑（已去識別化）】：{safe_order}

        【Hybrid RAG 精準縮寫命中】：
        {json.dumps(rag_context['exact_hits'], ensure_ascii=False)}

        【Hybrid RAG 向量檢索規則】：
        {json.dumps(rag_context['vector_hits'], ensure_ascii=False)}
        """

        # 2. 呼叫 Gemini 結構化輸出
        response = client.models.generate_content(
            model=LLM_MODEL,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_schema=CareCardOutput,
                temperature=0.0,
            ),
        )

        result = CareCardOutput.model_validate_json(response.text)

        # 3. 後端 FHIR R4 結構驗算（含容錯清理、尾端逗號修復與合法 Bundle 保底）
        fhir_ok, fhir_msg, fhir_meta = validate_fhir_bundle(result.fhir_bundle_json)
        fallback_used = False

        if not fhir_ok:
            print("[FHIR_AUDIT_FAIL]", fhir_msg, "SNIPPET=", fhir_meta.get("snippet"))
            fallback_bundle = build_fallback_fhir_bundle(req, result)
            result.fhir_bundle_json = json.dumps(fallback_bundle, ensure_ascii=False)
            fhir_ok, fhir_msg, fhir_meta = validate_fhir_bundle(result.fhir_bundle_json)
            fallback_used = True
            fhir_msg = f"{fhir_msg}（原 LLM JSON 異常已由後端保底重建，建議人工複核）"

        # 4. 合併確定性護欄、低相似度防呆、個資遮罩與 FHIR 稽核結果
        merged_flags = list(
            dict.fromkeys((result.flagged_terms or []) + guard["flagged_terms"])
        )
        result.flagged_terms = merged_flags

        raw_reasons = [result.review_reason]
        if phi_flags:
            raw_reasons.append(
                f"偵測到個資欄位（{', '.join(phi_flags)}），已遮罩並需人工確認"
            )
        if guard["force_review"]:
            raw_reasons.append(
                f"命中高風險/未收錄縮寫（{', '.join(guard['flagged_terms'])}），強制人工複核"
            )
        if rag_context.get("is_low_confidence"):
            raw_reasons.append(
                f"向量檢索距離 {rag_context.get('best_distance')} 超過門檻 {rag_context.get('threshold', VECTOR_DISTANCE_THRESHOLD)}，自動觸發人工複核"
            )
        if fallback_used:
            raw_reasons.append("原 FHIR JSON 解析失敗，已由後端重建合法 Bundle 並強制人工複核")
        elif not fhir_ok:
            raw_reasons.append(fhir_msg)
        elif fhir_meta.get("repaired"):
            raw_reasons.append("FHIR JSON 曾自動修復尾端逗號，建議人工核對欄位")

        cleaned_reasons = []
        seen = set()
        for r in raw_reasons:
            if not r:
                continue
            item = r.strip().rstrip("。.;；")
            if item and item not in seen:
                seen.add(item)
                cleaned_reasons.append(item)

        result.review_reason = "；".join(cleaned_reasons)
        if cleaned_reasons:
            result.requires_human_review = True

        # 5. 回傳完整稽核軌跡供前端或 Swagger 驗證
        return {
            "card": result.model_dump(),
            "rag_trace": rag_context,
            "privacy_audit": {
                "phi_flags": phi_flags,
                "masked_order": safe_order,
            },
            "fhir_audit": {
                "valid": fhir_ok,
                "detail": fhir_msg,
                "repaired": fhir_meta.get("repaired", False),
                "fallback_used": fallback_used,
                "snippet": fhir_meta.get("snippet"),
            },
        }
    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}