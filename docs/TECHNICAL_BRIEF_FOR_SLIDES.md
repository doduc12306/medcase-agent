# Tóm tắt kỹ thuật hệ thống (Scenario 9)

Tài liệu này tổng hợp các thông tin kỹ thuật thực tế đang chạy trong hệ thống để nhóm dùng khi soạn slide Proposal (tiếng Anh) và kịch bản video demo. Các cụm từ trong ngoặc đơn tiếng Anh có thể dùng trực tiếp trên slide.

---

## 1. Tổng quan hệ thống

- **Hạng mục thi:** Healthcare & Wellness Track — Scenario 9 (*Case-level diagnosis of multi-modal and multi-view medical imaging*).
- **Tên sản phẩm:** `[Điền sau khi nhóm chốt — chỉ cần đổi biến APP_NAME trong cấu hình]`.
- **Vấn đề xử lý:** Một ca bệnh phổi thường gồm nhiều loại dữ liệu khác nhau: X-quang thẳng (PA), X-quang nghiêng (Lateral), phim chụp cũ, ảnh CT ngực nhiều lát cắt, kết quả mô bệnh học sinh thiết (H&E) và xét nghiệm máu. Công cụ AI đọc từng ảnh riêng lẻ dễ bỏ sót tổn thương ở góc chụp khác, khó phát hiện khi kết quả giữa các phương thức mâu thuẫn nhau, còn nếu nạp toàn bộ hồ sơ cũ (kể cả những xét nghiệm không liên quan) thì tốn tài nguyên và dễ gây nhiễu.
- **Mô tả ngắn bằng tiếng Anh cho slide:**
  > An on-premise, evidence-grounded thoracic diagnostic AI agent that selectively retrieves clinically relevant views and modalities, verifies cross-modal consistency across imaging and pathology/labs, and requires physician sign-off before generating English or Hong Kong Cantonese patient summaries.

---

## 2. Luồng xử lý một ca bệnh

![Sơ đồ luồng xử lý chẩn đoán cấp ca bệnh trên máy chủ GPU nội bộ](images/architecture_flow.png)

*Hình 1: Kiến trúc 4 bước từ quét metadata (0 pixel) đến truy xuất chọn lọc, kiểm chứng chéo 2 tầng và cổng bác sĩ ký duyệt.*

1. **Đọc danh mục hồ sơ (metadata):** Hệ thống xem trước thông tin bệnh sử đã ẩn danh và danh sách các cận lâm sàng hiện có (chưa tải pixel ảnh).
2. **Truy xuất ảnh theo nhu cầu:** Bắt đầu từ ảnh X-quang thẳng (PA). Nếu phát hiện dấu hiệu bất thường hoặc cần đối chiếu thêm, agent mới gọi công cụ mở tiếp đúng phim cần thiết (X-quang nghiêng, phim cũ, lát cắt CT ngực, mô bệnh học hoặc xét nghiệm máu) và bỏ qua các hồ sơ không liên quan (điện tâm đồ cũ, siêu âm bụng/tuyến giáp/thận, X-quang chi).
3. **Kiểm tra chéo 2 tầng:** Đánh giá độ thống nhất giữa các nguồn bằng chứng đã mở. Nếu các xét nghiệm có độ tin cậy cao hơn (như CT, sinh thiết, X-quang nghiêng, xét nghiệm máu) bác bỏ nghi ngờ ban đầu trên phim X-quang thẳng, hệ thống bật cảnh báo xung đột (`CONFLICTING`).
4. **Tạo bản nháp báo cáo có trích dẫn:** Mỗi nhận định gắn mã bằng chứng `[E1]`, `[E2]`, `[E3]`. Bấm vào mã sẽ mở đúng phim kèm vùng khoanh tổn thương.
5. **Bác sĩ kiểm duyệt và ký xác nhận:** Bác sĩ xem lại phim, có thể đặt câu hỏi ngắn cho trợ lý trong phạm vi bằng chứng của ca, tự sửa nội dung kết luận hoặc lời dặn rồi ký duyệt. Sau khi ký, hệ thống mới mở khóa xuất PDF cho bệnh nhân (tiếng Anh, tiếng Quảng Đông Hồng Kông hoặc song ngữ) kèm mã QR.

---

## 3. Các model AI và hạ tầng triển khai

Hệ thống dùng 5 model mã nguồn mở chạy cục bộ, kết nối qua **LangGraph** (điều khiển vòng lặp chọn lọc) và **3 FastMCP servers** (`retrieval`, `vision`, `verification`):

| Thành phần | Model | Chức năng cụ thể |
| :--- | :--- | :--- |
| Điều phối & tổng hợp báo cáo | **Qwen3-8B** (chạy qua Ollama) | Lập kế hoạch mở thêm phim, viết tóm tắt báo cáo lâm sàng và trả lời câu hỏi ngắn của bác sĩ dựa trên `[E1]–[E3]`. |
| Đọc ảnh y khoa đa phương thức | **Google MedGemma-1.5-4B-it** (`bfloat16` trên L4 24 GB / `4-bit NF4` trên GPU 16 GB) | Phân tích X-quang ngực (thẳng, nghiêng, phim cũ), lát cắt CT đã chỉnh cửa sổ và ảnh mô bệnh học H&E; đề xuất vị trí vùng tổn thương. |
| Sàng lọc X-quang & bản đồ nhiệt | **TorchXRayVision (DenseNet-121) + Grad-CAM** | Tính xác suất các bất thường trên X-quang ngực thẳng PA (không chạy trên góc nghiêng Lateral để tránh sai lệch miền ảnh) và xuất bản đồ nhiệt (`Heatmap`). |
| Khoanh viền tổn thương | **MedSAM (ViT-B)** | Tinh chỉnh vùng nghi ngờ thành đường viền tổn thương (`ROI & contour`) trên phim X-quang và đúng lát cắt CT có nốt phổi. |
| Chấm điểm đối chiếu ảnh–chữ | **Microsoft BiomedCLIP** | Đo độ tương đồng giữa hình ảnh và giả thuyết bệnh so với mô phổi bình thường (chạy trên CPU, không tốn VRAM). |

### Triển khai thực tế tại bệnh viện
- Đặt **1 máy chủ GPU nội bộ** trong mạng LAN của bệnh viện (chạy ổn trên 1 GPU 16 GB VRAM như RTX 4080/5080; mức VRAM thực tế của 5 model khoảng 10–12 GB).
- Máy tính tại phòng khám của bác sĩ chỉ cần mở trình duyệt web để kết nối vào máy chủ nội bộ, không yêu cầu cấu hình cao.
- Dữ liệu ảnh và hồ sơ không gửi ra dịch vụ cloud bên ngoài, phù hợp với yêu cầu bảo mật theo luật **PDPO (Cap. 486)** của Hồng Kông.

---

## 4. Dữ liệu và tài liệu y khoa sử dụng

Toàn bộ ảnh chẩn đoán lấy từ các bộ dữ liệu y khoa công khai đã ẩn danh:

| Loại dữ liệu | Bộ dữ liệu | Nguồn | Vai trò trong hệ thống |
| :--- | :--- | :--- | :--- |
| X-quang ngực (ghép cặp PA + Lateral + báo cáo) | **NIH Open-i** *(Indiana University Chest X-ray Collection)* | National Library of Medicine (NLM) / `ykumards/open-i` | Cung cấp ảnh X-quang thật cho 3 ca demo và tập đánh giá 30 ca (`seed=42`). |
| CT ngực 3D (chỉ số Hounsfield Unit gốc) | **TCIA LIDC-IDRI** *(Lung Image Database Consortium)* | The Cancer Imaging Archive / `MedOtter/LIDC-IDRI` | Cung cấp lát cắt CT thật kèm mask đồng thuận bác sĩ: nốt phổi thật (`CASE-002`) và lát phổi bình thường (`CASE-003` và nhóm test xung đột). Hỗ trợ chuyển 3 cửa sổ CT thật (*Lung / Mediastinal / Bone*). |
| Mô bệnh học sinh thiết (H&E) | **LC25000** *(Lung & Colon Cancer Histopathological Dataset)* | Borkowski et al., arXiv:1912.12142 (lớp `lung_aca`) | Ảnh lát cắt ung thư biểu mô tuyến phổi H&E thật cho `CASE-002`. |
| Tài liệu hướng dẫn lâm sàng (RAG) | **5 hướng dẫn chuẩn về hô hấp & quản trị AI** | Fleischner Society 2017; ACR Appropriateness Criteria (viêm phổi cấp & ho ra máu); RSNA Thoracic Imaging; HK PDPO Cap. 486 | Được hệ thống truy xuất khi ca bệnh cần đối chiếu phác đồ theo dõi nốt phổi, ho ra máu hoặc xử lý giả ảnh. |

*Lưu ý về nguồn dữ liệu cần ghi rõ trong slide đánh giá:* Toàn bộ hình ảnh X-quang, CT và H&E đều từ 3 bộ dữ liệu thật kể trên. Riêng bảng chỉ số xét nghiệm máu (`WBC`, `CRP`, `Procalcitonin` ở `CASE-003`) và các hồ sơ nhiễu không liên quan (ECG cũ, siêu âm bụng/tuyến giáp/thận, X-quang chi) là dữ liệu mẫu được tạo có kiểm soát để đo khả năng lọc hồ sơ thừa và bắt xung đột.

---

## 5. Đối chiếu với 6 tiêu chí của Scenario 9

| # | Tiêu chí chấm điểm | Cách hệ thống đáp ứng |
| :-: | :--- | :--- |
| 1 | **Diagnostic accuracy** | Tổng hợp đa góc chụp, phim cũ và đa phương thức (CT + sinh thiết) thay vì kết luận trên 1 ảnh X-quang đơn lẻ; đánh giá trên 30 ca so với 2 bản đối chứng. |
| 2 | **Report quality** | Báo cáo chia mục rõ ràng (bệnh sử, bằng chứng, kết luận, chẩn đoán phân biệt, hướng dẫn lâm sàng), cho bác sĩ chỉnh sửa trước khi ký duyệt (vẫn lưu bản nháp AI gốc trong log kiểm toán) và xuất PDF cho bệnh nhân bằng tiếng Anh / tiếng Quảng Đông Hồng Kông / song ngữ kèm mã QR. |
| 3 | **Accuracy & completeness of evidence retrieval** | Đọc metadata trước (`0 pixel`), chỉ mở các cận lâm sàng cần cho chẩn đoán và bỏ qua các xét nghiệm ngoài lồng ngực. |
| 4 | **Cross-modal consistency** | Bộ kiểm chứng 2 tầng kết hợp điểm `BiomedCLIP` và thứ bậc độ tin cậy lâm sàng (`Pathology > CT > Lateral CXR > Lab > PA CXR`). Phân biệt được phim cũ bình thường (xác nhận tổn thương mới xuất hiện, không báo xung đột) với kết quả cùng thời điểm mâu thuẫn nhau. |
| 5 | **Evidence support capability** | Dẫn chứng trực tiếp `[E1]–[E3]` liên kết tới phim gốc, hiển thị đường viền `MedSAM` (chỉ hiện trên đúng lát CT có tổn thương), bản đồ nhiệt `Grad-CAM`, chế độ so sánh phim cũ–mới (`Compare prior`) và hỏi đáp bám sát bằng chứng đã truy xuất. |
| 6 | **Tool invocation efficiency** | Theo dõi trực tiếp số phim mở / bỏ qua, số lần gọi công cụ, độ trễ, mức VRAM và tỷ lệ tiết kiệm token hình ảnh so với cách nạp toàn bộ hồ sơ. |

---

## 6. Giao diện thực tế và 3 ca demo cho video (3–5 phút)

### Màn hình danh sách ca (Worklist chuẩn PACS)

![Màn hình danh sách ca bệnh cho bác sĩ](images/ui_worklist.png)

*Hình 2: Giao diện chọn ca ẩn danh cho bác sĩ (`Dr. Adrian Chan`, mã đăng ký `MCHK-88412`). Các ca đang chờ đọc chỉ hiển thị mã ca, tuổi/giới, số cận lâm sàng và lý do khám để tránh lộ chẩn đoán trước khi bác sĩ xem phim.*

### Kịch bản 3 ca demo

1. **`CASE-001` — Viêm phổi thùy dưới phải cấp tính (`SUPPORTED`):**
   - Mở **3/6** hồ sơ (X-quang PA, X-quang nghiêng, phim PA cũ 6 tháng trước), bỏ qua 3 hồ sơ nhiễu (ECG, X-quang bàn chân, siêu âm bụng).
   - Bật chế độ **`Compare prior`** để so sánh song song với phim cũ bình thường, xác nhận tổn thương mới khởi phát cấp tính mà không báo nhầm xung đột.

![Giao diện đọc phim CASE-001 với vùng khoanh ROI và trích dẫn bằng chứng](images/ui_case1_imaging.png)

*Hình 3: Màn hình đọc phim `CASE-001` hiển thị ảnh X-quang NIH Open-i thật, vùng khoanh tổn thương mờ trong suốt (ROI) và bảng kết quả đối chiếu từng nguồn bằng chứng `[E1]`–`[E3]`.*

2. **`CASE-002` — Nốt phổi thùy trên phải / Ung thư biểu mô tuyến (`SUPPORTED`):**
   - Mở **3/6** hồ sơ (X-quang PA → CT ngực LIDC-IDRI thật → sinh thiết H&E LC25000 thật), bỏ qua 3 hồ sơ nhiễu.
   - Kéo thanh trượt lát cắt CT, đổi 3 cửa sổ **Lung / Mediastinal / Bone**, xem vùng khoanh nốt phổi trên đúng mặt phẳng lát cắt và hướng dẫn **Fleischner 2017** được trích dẫn.

3. **`CASE-003` — Nghi viêm phổi do giả ảnh chồng hình (`CONFLICTING`):**
   - X-quang thẳng ban đầu có bóng mờ nghi viêm phổi, nhưng X-quang nghiêng + CT ngực sạch + chỉ số WBC/CRP bình thường đều phủ nhận (mở **4/6**, bỏ qua 2 hồ sơ nhiễu).
   - Hệ thống bật cảnh báo xung đột, khóa nút tải PDF (`HTTP 403`) và yêu cầu bác sĩ điền ghi chú xử lý xung đột mới cho phép ký duyệt và xuất PDF song ngữ kèm mã QR.

![Giao diện cảnh báo xung đột đa phương thức và cổng ký duyệt trên CASE-003](images/ui_case3_conflict.png)

*Hình 4: Màn hình bệnh án & kiểm duyệt `CASE-003` khi phát hiện xung đột giữa phim X-quang thẳng (`E1`) với phim nghiêng (`E2`), CT phổi sạch (`E3`) và xét nghiệm máu bình thường (`E4`). Nút `Download PDF + QR` bị khóa cho đến khi bác sĩ ký xác nhận.*

---

## 7. Thiết kế đánh giá 30 ca (benchmark)

- **Cách chọn mẫu:** Lấy mẫu phân tầng cố định (`seed=42`) từ các ca NIH Open-i có đủ cả 2 góc PA + Lateral và nhãn MeSH rõ ràng (chỉ đưa thông tin chỉ định chụp `indication`, không đưa kết luận gốc của bác sĩ vào dữ liệu đầu vào):
  - **20 ca NIH Open-i thật nguyên bản:** 10 ca bệnh lý (chia đều 4 nhóm: mờ phổi/viêm phổi, nốt/khối, tràn dịch/xẹp phổi, tim to) và 10 ca bình thường.
  - **10 ca kiểm thử xung đột có kiểm soát:** Ghép phim PA dương tính thật với phim Lateral bình thường thật, CT ngực bình thường thật và chỉ số WBC/CRP bình thường.
- **Ba cấu hình so sánh:**
  1. `Single-view baseline`: Chỉ dùng 1 phim X-quang thẳng PA.
  2. `Full-context baseline`: Nạp toàn bộ hồ sơ ngay từ đầu (0% tiết kiệm token), không dùng bộ kiểm chứng chéo 2 tầng.
  3. `Selective agent (ours)`: Hệ thống truy xuất chọn lọc kết hợp kiểm chứng chéo 2 tầng.

### Kết quả đo thật trên Colab Pro GPU L4 (`seed=42`, full `bfloat16`, đỉnh VRAM `11.5 GB`)

| Cấu hình | Độ chính xác 30 ca (%) | Độ chính xác 20 ca Open-i thật (%) | Độ đầy đủ truy xuất (%) | Phát hiện xung đột (toàn bộ / PA dương tính) | Số phim mở trung bình | Token TB / ca | Tiết kiệm token (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Single-view baseline | 46.7% | 70.0% | 41.7% | 0.0% / 0.0% | 1.00 | 1,304 | 78.4% |
| Full-context baseline | 50.0% | 75.0% | 100.0% | 0.0% / 0.0% | 5.33 | 6,279 | 0.0% |
| **Selective agent (ours)** | **66.7%** | **75.0%** | **91.7%** | **50.0% / 100.0%** | **2.33** | **2,888** | **53.1%** |

- **Các điểm nổi bật có thể trích thẳng lên slide Evaluation:**
  - Vượt **+20.0 điểm phần trăm** độ chính xác so với đọc đơn góc PA (`66.7%` vs `46.7%`) và **+16.7 điểm phần trăm** so với nạp toàn bộ hồ sơ (`66.7%` vs `50.0%`).
  - Giảm hơn một nửa lượng token hình ảnh (**tiết kiệm 53.1%**, mở trung bình `2.33` phim thay vì `5.33` phim — bỏ qua toàn bộ hồ sơ nhiễu ngoài lồng ngực) trong khi chạy nhanh hơn bản nạp toàn bộ (`44.6s` vs `55.8s`).
  - Trên 20 ca NIH Open-i thật nguyên bản: đạt **75.0% độ chính xác** (**90.0% độ đặc hiệu** trên 10 ca bình thường — chỉ 1 dương tính giả; bắt đúng 100% ca mờ phổi `opacity` và 100% ca tim to `cardiomegaly`; bắt được thêm ca tràn dịch `BENCH-REAL-002` nhờ mở phim nghiêng mà bản đơn góc PA bỏ sót).
  - \*Trên 10 ca stress-test xung đột: đạt **5/5 (100%)** tỷ lệ bắt đúng `CONFLICTING` trong tất cả các ca mà phim PA ban đầu có tín hiệu dương tính (`BENCH-CONF-003, 004, 005, 006, 008` — tự leo thang mở đủ 4/6 phim gồm CT phổi LIDC-IDRI và xét nghiệm máu). Ở 5 ca còn lại (`001, 002, 007, 009, 010`), phim PA vốn rất kín đáo nên model phân loại thẳng là âm tính — tổng cộng **10/10 ca đều tránh được chẩn đoán nhầm viêm phổi**.
  - **Đỉnh VRAM GPU:** `11.5 GB` (`11,784 MB`) ngay cả khi chạy **MedGemma-1.5 full `bfloat16`** + `Qwen3-8B` + `BiomedCLIP` + `MedSAM` + `TorchXRayVision` — vừa khít 1 GPU 16 GB nội bộ bệnh viện.
- **Phân tích lỗi trung thực (`failure_analysis.json`, 10/30 ca):**
  - *4 ca âm tính giả trên Open-i thật:* 2 ca nốt phổi nhỏ (`uid=15, 51`) và 2 ca tràn dịch kín đáo (`uid=64, 18`) khó quan sát trên X-quang ngực đơn thuần — củng cố lý do lâm sàng cần leo thang sang CT ngực trong Scenario 9.
  - *1 ca dương tính giả trên ca bình thường:* `uid=36` (1/10 ca thường).
  - *5 ca xung đột không kích cờ `CONFLICTING`:* do tổn thương trên phim PA gốc mờ nhẹ nên chưa kích tín hiệu dương tính ban đầu (nhưng vẫn kết luận cuối an toàn là âm tính).
- **Biểu đồ kết quả đánh giá (file ảnh gốc lưu tại `docs/benchmark_results/` để chèn thẳng vào slide):**

![Độ chính xác chẩn đoán và độ đầy đủ truy xuất trên 30 ca](benchmark_results/accuracy_and_retrieval.png)

*Hình 5: So sánh độ chính xác cấp ca bệnh (30 ca và 20 ca NIH Open-i thật) cùng độ đầy đủ truy xuất bằng chứng giữa 3 cấu hình.*

![Tỷ lệ phát hiện xung đột đa phương thức](benchmark_results/conflict_detection.png)

*Hình 6: Khả năng phát hiện xung đột trên 10 ca kiểm thử có kiểm soát (đạt 100% trên các ca có tín hiệu dương tính ở phim PA ban đầu).*

![Hiệu quả truy xuất và tiết kiệm token hình ảnh](benchmark_results/efficiency_savings.png)

*Hình 7: Số cận lâm sàng trung bình cần mở và lượng token hình ảnh sử dụng mỗi ca (tiết kiệm 53.1% so với nạp toàn bộ hồ sơ).*

---

## 8. Phạm vi bản hiện tại (v1) và giai đoạn sau (Phase 2)

### Bản hiện tại (v1 — đã hoàn thiện)
- Truy xuất cận lâm sàng theo nhu cầu từ danh mục metadata.
- Xem phim đa phương thức: xoay cửa sổ CT thật (Lung / Mediastinal / Bone), cuộn lát cắt CT, bật/tắt khung ROI `MedSAM` đúng lát tổn thương, bản đồ nhiệt `Grad-CAM`, so sánh phim cũ–mới, công cụ đo ước lượng.
- Kiểm chứng chéo 2 tầng (`BiomedCLIP` + thứ bậc lâm sàng) và cảnh báo xung đột.
- Hỏi đáp ngắn theo từng ca bệnh bám trên bằng chứng `[E1]–[E3]`.
- Quy trình hỗ trợ quyết định lâm sàng (*Clinical Decision Support*) có bác sĩ kiểm duyệt: cho phép sửa bản nháp trước khi ký (giữ lại bản nháp AI gốc trong `audit.jsonl`), khóa xuất PDF trước khi ký, bắt buộc ghi chú khi có xung đột, xuất PDF tiếng Anh / tiếng Quảng Đông Hồng Kông / song ngữ kèm mã QR.
- Kiểm tra tự động ẩn danh thông tin cá nhân theo **PDPO Hồng Kông** (HKID, số điện thoại, email, ngày sinh).

### Giai đoạn sau (Phase 2 — đưa vào phần Roadmap trên slide)
- Nhập liệu giọng nói tiếng Quảng Đông / tiếng Anh chạy cục bộ bằng **SenseVoiceSmall** (~254 MB) đặt chung trên máy chủ nội bộ bệnh viện (cần cấu hình chứng chỉ HTTPS nội bộ).
- Tích hợp trực tiếp với hệ thống PACS / DICOMweb, **Hospital Authority CMS / eHealth (醫健通)** và chuẩn hồ sơ bệnh án điện tử (FHIR EHR), mở rộng sang các vùng giải phẫu khác (não, bụng, cơ xương khớp).
- Đánh giá lâm sàng thực tế cùng đội ngũ bác sĩ chẩn đoán hình ảnh tại Hồng Kông và đối chiếu khung quản lý phần mềm thiết bị y tế (**MDACS** — Sở Y tế Hồng Kông).
