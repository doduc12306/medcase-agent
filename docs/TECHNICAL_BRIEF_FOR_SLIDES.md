# Tài liệu tóm tắt kỹ thuật cho nhóm làm slide & video (Scenario 9)

> **Mục đích:** Đây là tài liệu chuẩn duy nhất giúp các bạn làm **Proposal tiếng Anh (`.pptx`)** và **Video demo 3–5 phút** hiểu rõ hệ thống thực sự làm được gì, dùng dữ liệu & model nào, và viết đúng kỹ thuật — không bị ghi thiếu điểm mạnh hoặc viết nhầm tính năng chưa làm.
> **Lưu ý:** Các cụm từ trong dấu ngoặc kép tiếng Anh *(ví dụ: `On-demand selective retrieval`)* là thuật ngữ chuẩn để đưa thẳng vào slide tiếng Anh.

---

## 1. Hiểu nhanh trong 30 giây: Sản phẩm mình làm gì?

- **Đề bài thi:** Healthcare & Wellness Track — **Scenario 9: Case-level diagnosis of multi-modal and multi-view medical imaging** *(Chẩn đoán tổng hợp cấp ca bệnh trên dữ liệu hình ảnh y khoa đa góc chụp và đa phương thức)*.
- **Tên sản phẩm:** `[Điền tên chính thức sau khi nhóm chốt — bên code chỉ cần sửa đúng 1 biến APP_NAME]`.
- **Nỗi đau thực tế của bác sĩ:** Một ca bệnh phổi thường có rất nhiều dữ liệu nằm rải rác: X-quang thẳng (PA), X-quang nghiêng (Lateral), phim cũ 6 tháng trước, chụp CT nhiều lát cắt, kết quả sinh thiết mô bệnh học (H&E), xét nghiệm máu… Các công cụ AI thông thường chỉ đọc từng tấm ảnh rời rạc nên:
  1. Dễ bỏ sót tổn thương bị che khuất trên 1 góc chụp, hoặc chẩn đoán nhầm do giả ảnh chồng hình.
  2. Nếu nạp bừa tất cả hồ sơ cũ (kể cả điện tâm đồ, siêu âm bụng, X-quang chân không liên quan) vào AI sẽ cực kỳ tốn tài nguyên và dễ làm AI nhiễu thông tin.
  3. Thiếu cơ chế cảnh báo khi các xét nghiệm mâu thuẫn nhau và thiếu bước bác sĩ kiểm duyệt trước khi gửi kết quả cho bệnh nhân.
- **Giải pháp của nhóm (1 câu tiếng Anh chuẩn để dán lên slide mở đầu):**
  > *An on-premise, evidence-grounded thoracic diagnostic AI agent that selectively retrieves only clinically necessary views and modalities, verifies cross-modal consistency with a 2-tier engine, and enforces physician sign-off before releasing English / Hong Kong Cantonese patient summaries.*

---

## 2. Hệ thống chạy theo luồng nào? (5 bước đơn giản)

```text
[1] Đọc tóm tắt hồ sơ (0 pixel ảnh)
        │
        ▼
[2] Tự mở ảnh quan trọng nhất trước (X-quang thẳng PA)
        │
        ▼
[3] Tự kiểm tra xem đủ bằng chứng chưa?
    ├─ Nếu thiếu hoặc nghi ngờ ──► Tự mở thêm đúng phim cần thiết
    │                              (X-quang nghiêng / Phim cũ / CT ngực / Sinh thiết / Xét nghiệm máu)
    │                              và BỎ QUA hoàn toàn hồ sơ nhiễu (ECG, siêu âm bụng, X-quang chân…)
    └─ Nếu các nguồn mâu thuẫn ──► Bật CẢNH BÁO XUNG ĐỘT ĐỎ (Cross-modal conflict alert)
        │
        ▼
[4] Tạo bản nháp báo cáo gắn mã dẫn chứng [E1], [E2], [E3] (bấm vào là mở đúng phim & khung khoanh vùng)
        │
        ▼
[5] Bác sĩ xem lại, hỏi thêm trợ lý AI (nếu cần), tự sửa bản nháp & KÝ DUYỆT
        │
        ▼
    Mở khóa xuất file PDF tóm tắt cho bệnh nhân (Tiếng Anh / 廣東話 Hồng Kông / Song ngữ) kèm mã QR
```

---

## 3. Hệ thống dùng 5 model AI mã nguồn mở nào? (Giải thích dễ hiểu)

Thay vì dùng 1 model khổng lồ phải gửi ảnh bệnh nhân lên cloud (vi phạm bảo mật dữ liệu y tế), hệ thống kết hợp **5 model chuyên dụng chạy hoàn toàn nội bộ**, giống như một **ekip 5 chuyên gia**:

| Vai trò dễ hiểu | Tên model (dùng trên slide) | Làm nhiệm vụ gì trong ca bệnh? |
| :--- | :--- | :--- |
| **1. Bác sĩ điều phối & viết báo cáo** | **Qwen3-8B** *(chạy qua Ollama nội bộ)* | Đọc bệnh sử, quyết định nên mở thêm phim nào tiếp theo, tổng hợp báo cáo lâm sàng và trả lời câu hỏi ngắn của bác sĩ dựa trên `[E1]–[E3]`. |
| **2. Bác sĩ chuyên khoa đọc ảnh y tế** | **Google MedGemma-1.5-4B-it** *(bản nén 4-bit)* | Đọc trực tiếp ảnh X-quang (thẳng, nghiêng, phim cũ), từng lát CT ngực và ảnh mô bệnh học sinh thiết H&E để mô tả tổn thương và khoanh vị trí nghi ngờ. |
| **3. Máy sàng lọc X-quang & bản đồ nhiệt** | **TorchXRayVision (DenseNet-121) + Grad-CAM** | Chấm điểm xác suất các bệnh lý phổ biến trên X-quang ngực và vẽ lớp bản đồ nhiệt (`Heatmap`) cho thấy AI đang nhìn vào vùng nào. |
| **4. Công cụ khoanh viền tổn thương** | **MedSAM (ViT-B)** | Từ khung vị trí nghi ngờ, vẽ chính xác đường viền tổn thương (`ROI & contour`) lên đúng lát phim X-quang hoặc lát CT chứa nốt phổi. |
| **5. Trọng tài đối chiếu chéo** | **Microsoft BiomedCLIP** | So sánh độ khớp giữa **ảnh** và **giả thuyết bệnh** so với phổi bình thường (chạy trên CPU, tốn 0 GB VRAM) để phát hiện nguồn nào ủng hộ và nguồn nào bác bỏ chẩn đoán. |

### Mô hình triển khai & phần cứng (giải thích cho slide Kiến trúc / Triển khai)
- **Kiến trúc kỹ thuật:** `LangGraph` (điều khiển vòng lặp chọn lọc thông minh) + **3 FastMCP servers** (`retrieval`, `vision`, `verification` — tách biệt từng nhóm công cụ theo chuẩn MCP hiện đại).
- **Cách đặt máy tại bệnh viện (Hospital LAN Server):** Đặt **1 máy chủ GPU nội bộ ngay trong bệnh viện** (chỉ cần 1 card GPU tầm trung như RTX 4080/5080 16 GB — toàn bộ 5 model tiêu thụ tối đa **~10–12 GB VRAM**). Máy tính bình thường ở phòng khám của bác sĩ chỉ cần mở trình duyệt web qua mạng nội bộ bệnh viện → **máy bác sĩ không cần cấu hình mạnh, và 100% ảnh bệnh nhân không bao giờ đi ra ngoài Internet** (tuân thủ luật bảo mật **PDPO Cap. 486** của Hồng Kông).

---

## 4. Các bộ dữ liệu thật & nguồn y khoa đang dùng

Tất cả hình ảnh chẩn đoán đều lấy từ **các bộ dữ liệu y khoa công khai, đã xóa sạch thông tin danh tính bệnh nhân (de-identified)**:

| Loại dữ liệu | Tên dataset chuẩn (ghi lên slide) | Nguồn gốc | Dùng ở đâu trong hệ thống? |
| :--- | :--- | :--- | :--- |
| **Ảnh X-quang ngực (ghép cặp PA + Lateral + báo cáo gốc)** | **NIH Open-i** *(Indiana University Chest X-ray Collection)* | Thư viện Y khoa Quốc gia Mỹ (NLM) / mirror `ykumards/open-i` | Dùng làm ảnh X-quang thật cho cả 3 ca demo (`CASE-001`–`CASE-003`) và **30 ca benchmark phân tầng (`seed=42`)**. |
| **Ảnh CT ngực 3D (chỉ số Hounsfield Unit gốc)** | **TCIA LIDC-IDRI** *(Lung Image Database Consortium)* | The Cancer Imaging Archive / mirror `MedOtter/LIDC-IDRI` | Dùng lát CT phổi thật kèm mask đồng thuận của nhiều bác sĩ: ca có nốt phổi thật (`CASE-002`) và ca phổi sạch không nốt (`CASE-003` + nhóm test xung đột). Hỗ trợ chỉnh thật 3 cửa sổ CT: *Lung / Mediastinal / Bone*. |
| **Ảnh sinh thiết mô bệnh học (H&E)** | **LC25000** *(Lung & Colon Cancer Histopathological Dataset)* | Borkowski et al., arXiv:1912.12142 *(lớp `lung_aca`)* | Lát cắt giải phẫu bệnh ung thư biểu mô tuyến phổi H&E thật cho `CASE-002`. |
| **Kho hướng dẫn điều trị (RAG — 5 tài liệu chuẩn)** | **Thoracic clinical guidelines** | Fleischner Society 2017; ACR Appropriateness Criteria (Viêm phổi cấp & Ho ra máu); RSNA Thoracic Best Practice; HK PDPO Cap. 486 | Agent tự tra cứu và trích dẫn hướng dẫn lâm sàng phù hợp khi gặp ca nguy cơ cao hoặc có xung đột. |

> **Ghi chú trung thực bắt buộc (nên đặt 1 dòng chú thích nhỏ ở slide Evaluation):**
> Toàn bộ ảnh chẩn đoán X-quang, CT và sinh thiết H&E đều từ 3 bộ dữ liệu y khoa thật ở trên. Riêng chỉ số xét nghiệm máu (`WBC`, `CRP`, `Procalcitonin` ở `CASE-003`) và các hồ sơ nhiễu không liên quan (ECG cũ, siêu âm bụng/tuyến giáp/thận, X-quang cổ chân/gối) là **dữ liệu mô phỏng có kiểm soát** dùng để đo khả năng bỏ qua hồ sơ thừa và phát hiện mâu thuẫn chéo.

---

## 5. Khớp trực tiếp với 6 tiêu chí chấm điểm của Scenario 9

*(Mỗi tiêu chí dưới đây nên thể hiện rõ trên slide hoặc trong lời thuyết minh video)*

| # | Tiêu chí chấm của BTC (tiếng Anh) | Hệ thống mình giải quyết bằng cách nào? |
| :-: | :--- | :--- |
| 1 | **Diagnostic accuracy** *(Độ chính xác chẩn đoán)* | Không đoán mò từ 1 tấm X-quang duy nhất mà tổng hợp nhiều góc chụp (PA + Lateral), phim cũ và CT/sinh thiết; được kiểm chứng định lượng trên 30 ca thật so với 2 bản đối chứng. |
| 2 | **Report quality** *(Chất lượng báo cáo)* | Xuất báo cáo có cấu trúc rõ ràng (triệu chứng, bằng chứng, kết luận, chẩn đoán phân biệt, hướng dẫn lâm sàng), cho bác sĩ sửa trực tiếp trước khi ký (vẫn lưu bản nháp AI gốc trong log) và tự tạo bản tóm tắt dễ hiểu cho bệnh nhân (Anh / Quảng Đông HK / Song ngữ + QR). |
| 3 | **Accuracy & completeness of evidence retrieval** *(Độ chính xác & đầy đủ khi truy xuất bằng chứng)* | Đọc danh mục metadata trước (`0 pixel ảnh`), sau đó chỉ mở đúng những phim có giá trị chẩn đoán và tự động bỏ qua các xét nghiệm không liên quan (ECG, siêu âm bụng, X-quang chân…). |
| 4 | **Cross-modal consistency** *(Tính nhất quán đa phương thức)* | **Cơ chế kiểm chứng 2 tầng (2-Tier Verifier):** Tầng 1 đo độ khớp ảnh–chữ bằng `BiomedCLIP`; Tầng 2 cân trọng số theo **thứ bậc uy tín y khoa** (`Sinh thiết > CT > X-quang nghiêng > Xét nghiệm máu > X-quang thẳng PA`). Phân biệt rõ phim cũ bình thường (chứng minh bệnh mới phát, *không phải xung đột*) với kết quả cùng thời điểm trái ngược nhau (*xung đột thật*). |
| 5 | **Evidence support capability** *(Khả năng chứng minh bằng chứng)* | Mọi nhận định đều gắn thẻ `[E1]`, `[E2]`, `[E3]` bấm vào nhảy thẳng tới phim gốc, có khung khoanh vùng tổn thương (`MedSAM`), bản đồ nhiệt (`Grad-CAM`), xem song song phim cũ–mới (`Compare prior`), và hộp hỏi đáp AI chỉ trả lời dựa trên bằng chứng đã truy xuất. |
| 6 | **Tool invocation efficiency** *(Hiệu quả gọi công cụ)* | Ghi nhận trực tiếp số phim đã mở / bỏ qua, số lần gọi tool, thời gian xử lý, đỉnh VRAM và mức tiết kiệm token hình ảnh (`~45–70%` so với nạp hết toàn bộ hồ sơ). |

---

## 6. Kịch bản 3 ca mẫu cho Video Demo (3–5 phút)

| Mã ca | Tình huống lâm sàng | Hệ thống làm gì & điểm ăn tiền cần quay trong video |
| :--- | :--- | :--- |
| **`CASE-001`** | **Viêm phổi thùy dưới phải cấp tính** *(Đa góc chụp + Theo dõi dọc theo thời gian)* | Mở **3/6** hồ sơ (PA + Lateral + Phim cũ 6 tháng trước), bỏ qua 3 hồ sơ nhiễu. Bấm **`Compare prior`** cho thấy phim cũ sạch → khẳng định bệnh mới phát cấp tính, trạng thái **`SUPPORTED`** (chứng minh hệ thống thông minh, không báo xung đột giả với phim cũ). |
| **`CASE-002`** | **Nốt phổi thùy trên phải / Ung thư biểu mô tuyến** *(Đa phương thức: X-quang + CT + Sinh thiết)* | Mở **3/6** hồ sơ (X-quang PA → **CT ngực LIDC-IDRI thật** → **Sinh thiết H&E LC25000 thật**), bỏ qua 3 hồ sơ nhiễu. Kéo thanh trượt lát cắt CT và đổi 3 cửa sổ **Lung / Mediastinal / Bone** ngay trên web; khung ROI chỉ hiện đúng mặt phẳng có nốt phổi; tự tra cứu hướng dẫn **Fleischner 2017**. |
| **`CASE-003`** | **Nghi viêm phổi do giả ảnh chồng hình** *(Ca an toàn — Xung đột đa phương thức)* | X-quang thẳng PA nhìn như có bóng mờ, nhưng hệ thống tự mở thêm X-quang nghiêng + CT ngực sạch + xét nghiệm WBC/CRP bình thường (mở **4/6**, bỏ qua 2 nhiễu). Hệ thống bật **Cảnh báo xung đột đỏ (`CONFLICTING`)**, **khóa cứng nút tải PDF (`HTTP 403`)**, bắt buộc bác sĩ ghi **lý do giải quyết xung đột** mới mở khóa ký duyệt và tải PDF **tiếng Quảng Đông + QR**. |

---

## 7. Cách giải thích phần Benchmark 30 ca thật trên slide Evaluation

- **Cách chọn 30 ca (khoa học, minh bạch, tái lập được):** Dùng lấy mẫu phân tầng có cố định `seed=42` từ ảnh thật **NIH Open-i** (bắt buộc đủ cả 2 góc PA + Lateral, tuyệt đối không đưa văn bản kết luận gốc vào bệnh sử để tránh lộ đáp án):
  - **20 ca Open-i thật nguyên bản:** 10 ca bệnh lý (chia đều 4 nhóm: mờ phổi/viêm phổi, nốt/khối, tràn dịch/xẹp phổi, tim to) + 10 ca bình thường.
  - **10 ca stress-test xung đột có kiểm soát:** Ghép X-quang PA dương tính thật với X-quang nghiêng bình thường thật + CT ngực bình thường HU thật + WBC/CRP bình thường để đo khả năng phát hiện mâu thuẫn.
- **So sánh 3 phương pháp (Ablation Study):**
  1. `Single-view PA` *(Chỉ xem 1 ảnh X-quang thẳng)*: Rẻ nhưng dễ sai ca phức tạp và không phát hiện được xung đột.
  2. `All-at-once VLM` *(Nạp tất cả hồ sơ 1 lượt, không kiểm chứng 2 tầng)*: Tốn 100% token (0% tiết kiệm), mở cả hồ sơ nhiễu và không có cơ chế bắt mâu thuẫn theo thứ bậc lâm sàng.
  3. **`On-demand agent (+ 2-tier verifier)` *(Hệ thống của nhóm)***: Mở đúng phim cần thiết, phát hiện xung đột và tiết kiệm đáng kể token.

*(Điền số liệu thực tế vào bảng dưới ngay sau khi chạy xong **Cell 7 trên Colab**, lấy từ file `summary.json` + chèn 3 biểu đồ PNG: `accuracy_and_retrieval.png`, `conflict_detection.png`, `efficiency_savings.png`, và tóm tắt các ca sai trung thực từ `failure_analysis.json`.)*

| Cấu hình so sánh | Độ chính xác chẩn đoán (%) | Độ đầy đủ truy xuất (%) | Tỷ lệ bắt đúng xung đột (%) | Số phim mở TB | Tiết kiệm token (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Single-view PA baseline | `[TBD]` | `[TBD]` | `[TBD]` | `1.00` | `[TBD]` |
| All-at-once VLM baseline | `[TBD]` | `100.0` | `[TBD]` | `[TBD]` | `0.0` |
| **On-demand agent (+ 2-tier verifier)** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** |

---

## 8. Ranh giới bắt buộc: Đã làm ở v1 vs. Phase 2 (KHÔNG VIẾT LỘN!)

### Đã hoàn thiện & chạy thật ở v1 (thoải mái đưa vào Demo & Proposal)
- Truy xuất chọn lọc theo nhu cầu (`list_patient_studies` metadata trước → mở đúng phim cần thiết).
- Xem phim chuẩn lâm sàng: đổi cửa sổ CT thật (Lung / Mediastinal / Bone), kéo lát cắt CT, bật/tắt khung khoanh vùng `MedSAM`, bản đồ nhiệt `Grad-CAM`, so sánh song song phim cũ (`Compare prior`), đo kích thước ước lượng.
- Bộ kiểm chứng chéo 2 tầng (`BiomedCLIP` + thứ bậc uy tín y khoa) & cảnh báo xung đột.
- Hỏi đáp nhanh theo từng ca bệnh (`Assistant`) chỉ trả lời bám theo bằng chứng `[E1]–[E3]`.
- Quy trình an toàn **Human-in-the-loop**: bác sĩ tự chỉnh sửa bản nháp trước khi ký (vẫn lưu bản nháp AI gốc trong `audit.jsonl`), khóa xuất PDF cho đến khi ký duyệt, ca xung đột bắt buộc nhập ghi chú xử lý, xuất PDF chọn ngôn ngữ **Anh / Quảng Đông (Hồng Kông) / Song ngữ + QR**.
- Bộ quét tự động kiểm tra ẩn danh theo **PDPO Hồng Kông** (phát hiện HKID, số điện thoại, email, ngày sinh).

### Chỉ ghi ở mục Lộ trình phát triển (**Phase 2 / Roadmap — KHÔNG nói là v1 đã có!**)
- **Nhập liệu giọng nói tiếng Quảng Đông / tiếng Anh chạy nội bộ (`SenseVoiceSmall`, ~254 MB):** Đặt trên cùng máy chủ AI nội bộ bệnh viện (cần chứng chỉ HTTPS nội bộ của bệnh viện; cố ý tách sang Phase 2 để v1 tập trung 100% vào Scenario 9 và không dùng Web Speech đẩy âm thanh lên cloud).
- **Tích hợp trực tiếp với hệ thống bệnh viện (Hospital Authority PACS / DICOMweb / FHIR EHR)** và mở rộng sang các cơ quan khác (CT não, bụng, cơ xương khớp).
- **Nghiên cứu đánh giá lâm sàng thực tế với hội đồng bác sĩ X-quang tại Hồng Kông.**

---

## 9. 4 câu cần TRÁNH viết sai trên slide

1. **KHÔNG viết:** *"AI tự chẩn đoán và gửi kết quả trực tiếp cho bệnh nhân"* → **PHẢI viết:** *"Clinical Decision Support (CDS) — physician review and sign-off are mandatory before clinical action or patient handover."*
2. **KHÔNG viết:** *"Gửi ảnh lên GPT / Gemini API để phân tích"* → **PHẢI viết:** *"100% on-premise open-weight models on a local hospital GPU server (zero external cloud transfer, aligned with Hong Kong PDPO Cap. 486)."*
3. **KHÔNG dùng** bất kỳ tên nháp cũ nào (`RadVerify`, `RadTrace`) trên slide hay ảnh chụp màn hình.
4. **KHÔNG tự điền số đẹp / làm tròn lên 100%** nếu benchmark 30 ca thật có ca sai — hãy giữ đúng số thật từ `summary.json` và phân tích nguyên nhân ca sai từ `failure_analysis.json` (BGK kỹ thuật đánh giá rất cao sự trung thực khoa học).
