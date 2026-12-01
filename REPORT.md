# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Trần Thái Hưng · **MSSV:** 2A202603557 · **Provider / model:** `LLM_PROVIDER=openai`, `MODEL_STRONG=gpt-4o`, `MODEL_FAST=gpt-4o-mini`

## 0. Đọc repo (mục 0.1)

1. **Benchmark công bằng & cộng token đa luồng:** Mọi hệ thống đều gọi cùng hàm `generate()` / `llm.chat()` với cùng `MODEL_STRONG` và `max_tokens` (chỉ khác phần `context` đầu vào) trong [flat_rag.py](kb/flat_rag.py) và [llm.py](kb/llm.py). Token của các thread song song được tích luỹ qua `threading.local()` (`usage()`) rồi gộp lại về thread cha bằng `_merge()` dưới `_lock` trong `llm.imap()`.
2. **Metadata mỗi trang trong `data/raw/`:** Gồm `url`, `title`, `section`, `prev`, `next`, `links`, `symbols`. Trong đó `prev`/`next` và `links` dùng cho tool `follow_links` (Part 3) và cạnh `NEXT`/`LINKS_TO` (Part 5); `symbols` dùng tạo node `Symbol`/`Object` và cạnh `MENTIONS`/`MEMBER_OF` (Part 5).
3. **Các loại câu hỏi trong `data/questions.json` (25 câu):** `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2), `conflict` (1). Dự đoán ban đầu: `flat` RAG sẽ yếu ở `multi_hop`, `cross_component` và `conflict` vì top-k chunk dễ bỏ sót trang thứ hai hoặc chỉ lấy một phía của mâu thuẫn.

## 1. Khám phá corpus

| Section | Số trang |
|---|---|
| `timeline-js` | 24 |
| `timeline-react` | 21 |
| `examples` | 13 |
| `features` | 12 |
| `installing` | 10 |
| `basics` | 8 |
| `best-practices` | 7 |
| `integrations` | 6 |
| `about` | 5 |
| `graph-nexus` | 3 |
| `site` | 1 |

Trang dài nhất: `graph-nexus-timeline-js-api` (41.246 ký tự) · Ngắn nhất: `examples-teammessages` (105 ký tự) · Số cặp gần trùng: **16 cặp** (chủ yếu `timeline-react-*` trùng với `timeline-js-*`) · Top symbol: `Chart.load` (12), `Chart.layout` (10), `Chart.foreground` (8), `Chart.expand` (6), `Chart.merge` (6), `Chart.options` (6), `Chart.setProperties` (6), `Graph.neighbours` (6).

**Nhận xét:** Corpus có nhiều cặp trang gần trùng giữa `timeline-js` và `timeline-react` dễ chiếm hết slot top-k của chunk retrieval. Ngoài ra, một số chủ đề (như `selfLinks` + `pageRank`, hoặc yêu cầu thư viện của PDF export) nằm rải rác ở nhiều trang và thậm chí có mâu thuẫn giữa trang tổng quan với trang tích hợp.

## 2. Chunking, BM25, flat RAG

So sánh `fixed_chunks` vs `heading_chunks` (top-6 BM25, không embedding) trên 10 câu đầu có gold page:

| Câu hỏi | Loại | Gold page | `fixed` top-6 có gold? | `heading` top-6 có gold? |
|---|---|---|---|---|
| `q01`–`q08` (8 câu) | `single_hop`/`multi_hop`/`aggregation` | đủ gold | Có (8/8) | Có (8/8) |
| `q09` | `cross_component` | `map-mode`, `combos` | Không (`combos` thiếu) | Không (`combos` thiếu) |
| `q10` | `cross_component` | `3d-view`, `map-mode` | Không (`map-mode` thiếu) | Không (`map-mode` thiếu) |

**Vai trò breadcrumb và tokenizer:** Breadcrumb (`Title > H2 > H3`) giữ ngữ cảnh cấp trang và mục cho mọi chunk con, giúp các đoạn ngắn (ví dụ mục cấu hình hoặc hạn chế) vẫn khớp từ khoá tiêu đề khi tính BM25. Tokenizer tách `camelCase` và `dotted.names` (như `GraphNexus.webGLSupport` → `graph`, `nexus`, `web`, `gl`, `support`) giúp truy vấn ngôn ngữ tự nhiên ("WebGL support") khớp trực tiếp với tên hàm API.

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| `q01` (dừng bước 1) | 1 | `answer("")` | Judge xác định `sufficient=True` ngay sau `tool_search` ban đầu |
| `q10` (một bước, chưa đủ) | 1 | `search("3D view map mode")` (`added=0`) | Bị kẹt (`added=0`, không có chunk mới) |
| `q24` (`unanswerable`) | 3 | `search("commercial Nexus license cost per developer seat")` (+1) → `search("commercial Nexus license cost")` (+3) → lặp lại (+0) | Bị kẹt ở bước 3 (`added=0`), `sufficient=False`, generator từ chối trả lời |

**Chi phí so với flat:** Trên toàn bộ 25 câu, `agentic` gọi trung bình **2.3 LLM calls/câu** (so với **1.0** của `flat`), độ trễ trung bình **3.23s** vs **1.44s**, `tokens in/out` **1930 / 102** vs **1005 / 58**. Nhờ `judge` dùng `MODEL_FAST` (`gpt-4o-mini`) rẻ hơn nhiều so với `MODEL_STRONG`, chi phí/câu của `agentic` là **$0.0027** (tương đương/thấp hơn nhẹ so với **$0.0031** của `flat`, dù số call gấp 2.3×).

## 4. Compiled wiki

- **Dòng `CONFLICT:` tìm được** (9 dòng trong `data/wiki/_lint.md`, tiêu biểu cho `q11` trong `export.md`):
  > `CONFLICT: PDF export needs no dependency [graph-nexus] vs PDF export uses PDFKit [graph-nexus-integrations-third-party-libraries].`
  Kiểm tra trang gốc: [graph-nexus.md](data/raw/graph-nexus.md) nêu SDK không cần thư viện bên thứ ba cho tính năng cốt lõi/export, trong khi [graph-nexus-integrations-third-party-libraries.md](data/raw/graph-nexus-integrations-third-party-libraries.md) liệt kê `PDFKit` (và `SVG-to-PDFKit`) cho PDF export — mâu thuẫn hoàn toàn có thật.
- **Chi phí index wiki (`out/index_costs.json`):** **122** lời gọi, **194.419** token vào / **31.879** token ra, tổng thời gian LLM **510.4s**, chi phí **$0.3228** (phát hiện 16 near-duplicates, biên dịch 22 chủ đề).

## 5. Knowledge graph

Tổng cộng **1.169 nodes** và **4.732 edges** (chi phí build lớp LLM: **100** calls, **111.664 / 63.259** tokens, **$0.9118**):

| Lớp | Loại node / quan hệ chính | Số lượng |
|---|---|---|
| Deterministic (1.401 cạnh) | `Page` (110), `Symbol` (266), `Section` (11), `Object` (11) | `MENTIONS` (434), `MEMBER_OF` (415), `LINKS_TO` (347), `IN_SECTION` (110), `NEXT` (95) |
| LLM (1.042 cạnh) | `Feature` (198), `Option` (183), `Value` (109), `Method` (96), `Component` (85), `Library` (56), `Event` (27), `Mode` (17) | `PART_OF` (350), `CONFIGURED_BY` (319), `REQUIRES` (135), `DEFAULT_IS` (115), `INCOMPATIBLE_WITH` (43), `ALTERNATIVE_TO` (40), `IGNORES` (23), `REPLACED_BY` (17) |
| Derived (2.289 cạnh) | Nối từ lớp LLM & deterministic | `MENTIONED_IN` (1.345), `RELATED` (944) |

- **3 triple hữu ích:**
  1. `Chart.layout -[REQUIRES]-> layout name` (`graph-nexus-basics-layout-basics`)
  2. `Chart.layout -[CONFIGURED_BY]-> time option` (`graph-nexus-about-accessibility`)
  3. `Chart.layout -[PART_OF]-> chart` (`graph-nexus-api`)
- **Hạn chế bộ lọc:** `evidence_ok()` chỉ kiểm tra tỉ lệ từ xuất hiện $\ge 0.7$ trên trang nên vẫn có thể lọt các triple có tên thực thể tách rời nhau (ví dụ `Chart.layout -[CONFIGURED_BY]-> .then` từ đoạn code mẫu `async` không phải là option cấu hình thực sự).

## 6. GraphRAG

- **Câu `q11` (mâu thuẫn PDF):**
  - `flat` top-6: `graph-nexus-integrations-third-party-libraries`, `graph-nexus-about-security`, `graph-nexus-basics-architecture`, `graph-nexus`, `graph-nexus-features-chart-export`, `graph-nexus-features-pdf-export`.
  - `graph` top-6 (subgraph **274 nodes / 626 edges**): `graph-nexus`, `graph-nexus-features-pdf-export`, `graph-nexus-about-security`, `graph-nexus-features-chart-export`, `graph-nexus-features-graph-engine`, `graph-nexus-integrations-third-party-libraries` (recall đạt **100%** cả 3 trang gold, nhưng generator vẫn thiên về một phía nên đạt 0.5).
- **Nếu bỏ hub cut-off (`HUB_DEGREE = 40`):** Subgraph của `q11` phình từ **274 nodes / 626 edges** lên **620 nodes / 2.106 edges** (gấp >2.2× số node và >3.3× số cạnh), kéo thêm các trang ít liên quan qua các hub phổ biến như `Chart.load` hay `graph-nexus-api`, làm tăng nhiễu và tốn token mà không cải thiện thứ hạng trang đích.

## 7. Benchmark

Bảng chính từ `out/benchmark.md` (25 câu · `gpt-4o` · giá strong `2.5 / 10`, fast `0.15 / 0.6` USD/1M tokens):

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 22% | 0% | 1.80 | 1.0 | 52 / 77 | 0.0009 | 0 |
| flat | 94% | 93% | 1.44 | 1.0 | 1005 / 58 | 0.0031 | 0 |
| agentic | 98% | 92% | 3.23 | 2.3 | 1930 / 102 | 0.0027 | 0 |
| wiki | 58% | 78% | 1.26 | 1.0 | 971 / 37 | 0.0028 | 0 |
| graph | 82% | 88% | 1.93 | 1.0 | 2513 / 53 | 0.0068 | 0 |
| hybrid | 94% | 98% | 1.63 | 1.0 | 2623 / 64 | 0.0072 | 0 |

1. **Hệ thống thắng theo loại câu:** `agentic` đạt **100%** ở `single_hop`, `multi_hop`, `cross_component`, `aggregation`, `unanswerable` (tổng **98%**); `hybrid` đạt recall cao nhất (**98%**) và **94%** accuracy; riêng `wiki` thắng tuyệt đối ở `conflict` (**100%** trên `q11`, trong khi các hệ thống khác chỉ 50%) nhờ bước biên dịch trước đã gom sẵn dòng `CONFLICT:`. `wiki` yếu ở `single_hop` (42%, ví dụ `q03`, `q04`, `q12`) do tóm tắt làm rơi chi tiết API cụ thể.
2. **Recall vs Accuracy:** Recall cao không đảm bảo accuracy. Ví dụ: ở `q07` (`aggregation`), `flat` và `hybrid` đạt recall **100%** nhưng chỉ ghi **0.5** và **0.0** vì thiếu không gian/ngữ cảnh đầy đủ để tổng hợp mọi phương thức; ở `q11` (`conflict`), `flat`, `graph`, `hybrid` đều có recall **100%** nhưng chỉ đạt **0.5** vì chọn một phía thay vì nêu mâu thuẫn; ở `q06`, `graph` bị mất `selfLinks` khỏi subgraph (recall 50%, score 0.0) nhưng `hybrid` bù lại đạt 1.0.
3. **Điểm hoà vốn:** `wiki` tốn **$0.3228** index và rẻ hơn `flat` **$0.0003/câu** (`$0.0028` vs `$0.0031`), cần ~**1.076 câu hỏi** mới hoà vốn token (nhưng accuracy thấp hơn nhiều: 58% vs 94%). `graph` (**$0.9118** index, **$0.0068/câu**) và `hybrid` (**$0.0072/câu**) đều đắt hơn `flat` (**$0.0031/câu**) trên mỗi truy vấn vì context ~2.5× dài hơn, nên **không bao giờ hoà vốn** về chi phí token.
4. **Kiểm tra tay 5 câu của judge & Bootstrap 95% CI:**
   - Kiểm tra 5 cặp (`flat/q02`=0.5, `flat/q11`=0.5, `agentic/q11`=0.5, `wiki/q03`=0.0, `graph/q06`=0.0): đồng ý **5/5** với judge. Khi judge dùng cùng model `gpt-4o` với generator, có thể tồn tại thiên lệch ưu tiên câu trả lời dài hoặc văn phong quen thuộc của chính model đó.
   - Bootstrap 95% CI (1000 lần lấy mẫu lại 25 câu): `agentic - flat` là **[0.0%, +10.0%]**, `hybrid - flat` là **[-6.0%, +6.0%]** (chứa 0 → chưa đủ bằng chứng thống kê `agentic` hay `hybrid` vượt hẳn `flat` trên 25 câu); `agentic - graph` là **[+4.0%, +30.0%]** (khác biệt có ý nghĩa nghiêng về `agentic`).
   - **Giới hạn:** Cỡ mẫu nhỏ (25 câu), chỉ 1 lần chạy, và `conflict` chỉ có 1 câu (`q11`).

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty (~100–200 trang), tôi sẽ chọn **Flat RAG với `heading_chunks` + BM25 (hoặc nâng cấp lên Agentic retrieval cho các câu hỏi phức tạp)** vì trên thực nghiệm `flat` đạt **94% accuracy** với độ trễ chỉ **1.44s** và chi phí **$0.0031/câu** mà **không tốn chi phí index LLM** (`$0.32`–`$0.91`). Khi cần đẩy độ chính xác lên mức tối đa (**98%**) cho các câu tổng hợp/đa bước, `agentic` chỉ tốn **$0.0027/câu** nhờ dùng model nhanh để kiểm soát vòng lặp. Chỉ nên dùng thêm `wiki` để chạy định kỳ phát hiện mâu thuẫn tài liệu (`_lint.md`), không dùng `graph` đơn lẻ cho hỏi đáp thường ngày vì chi phí cao hơn gấp đôi mà độ chính xác thấp hơn (`82%`)."*
