# On-premise selective multi-modal diagnostic agent for case-level thoracic imaging

| Thông tin | Nội dung |
| :--- | :--- |
| **Hạng mục** | Hong Kong AI Agents Challenge — Healthcare & Wellness Track, Scenario 9 |
| **Tên sản phẩm** | `[Điền sau khi nhóm chốt — thay biến APP_NAME trong cấu hình]` |
| **Phiên bản** | v1.0 (hệ thống hoàn chỉnh + benchmark 30 ca trên GPU NVIDIA L4) |
| **Mục đích** | Tài liệu kỹ thuật dùng cho slide Proposal tiếng Anh và kịch bản video demo |

---

## Abstract

Chẩn đoán bệnh lý lồng ngực đòi hỏi tổng hợp nhiều nguồn dữ liệu trong cùng một hồ sơ: X-quang thẳng (PA), X-quang nghiêng (Lateral), phim cũ, CT ngực nhiều lát cắt, mô bệnh học sinh thiết (H&E) và xét nghiệm máu. Mô hình AI đọc đơn ảnh dễ bỏ sót tổn thương ở góc chụp khác hoặc nhầm giả ảnh chồng hình thành viêm phổi. Ngược lại, nạp toàn bộ hồ sơ bệnh nhân ngay từ đầu làm tăng chi phí token hình ảnh và đưa thêm dữ liệu ngoài chuyên khoa vào ngữ cảnh.

Báo cáo này mô tả kiến trúc và kết quả đánh giá của một diagnostic AI agent chạy on-premise cho hình ảnh lồng ngực. Hệ thống đọc metadata trước, chỉ truy xuất các cận lâm sàng cần thiết theo nhu cầu, kiểm chứng nhất quán chéo 2 tầng và yêu cầu bác sĩ ký duyệt trước khi xuất PDF song ngữ (English / Hong Kong Cantonese). Trên bộ đánh giá phân tầng 30 ca (`seed=42`, gồm 20 ca NIH Open-i thật và 10 ca conflict stress test chạy trên GPU L4 với đỉnh bộ nhớ `11.5 GB VRAM`), hệ thống đạt độ chính xác **66.7%** (+20.0 điểm phần trăm so với single-view PA và +16.7 điểm phần trăm so với full-context), tiết kiệm **53.1%** token hình ảnh và phát hiện **100% (5/5)** xung đột trên các ca có tín hiệu PA dương tính.

**Câu mô tả ngắn bằng tiếng Anh dùng trực tiếp cho slide:**
> *An on-premise, evidence-grounded thoracic diagnostic AI agent that selectively retrieves clinically relevant views and modalities, verifies cross-modal consistency across imaging, pathology, and labs, and enforces physician sign-off before generating English or Hong Kong Cantonese patient summaries.*

---

## 1. Bối cảnh và yêu cầu Scenario 9

Một hồ sơ bệnh nhân hô hấp thường chứa 5–10 cận lâm sàng, gồm cả ảnh liên quan trực tiếp (PA/Lateral CXR, prior CXR, chest CT, H&E pathology, WBC/CRP) lẫn hồ sơ ngoài chuyên khoa (ECG cũ, siêu âm bụng/thận/tuyến giáp, X-quang chi). Ba vấn đề kỹ thuật cần giải quyết gồm:

1. **Giới hạn của đọc đơn ảnh:** thiếu góc nghiêng và phim cũ nên khó phân biệt tổn thương mới khởi phát với sẹo cũ, hoặc nhầm chồng hình xương sườn thành viêm phổi.
2. **Chi phí của full-context:** nạp toàn bộ ảnh trong hồ sơ làm tăng gấp đôi lượng token và thời gian suy luận do phải xử lý cả các xét nghiệm không liên quan.
3. **Bảo mật và an toàn lâm sàng:** dữ liệu y tế tại Hồng Kông chịu quản lý của **PDPO (Cap. 486)** nên cần xử lý nội bộ thay vì gửi ảnh lên cloud API; kết luận của AI phải gắn bằng chứng cụ thể và qua bác sĩ xác nhận trước khi bàn giao cho bệnh nhân.

**Bảng 1.** Đối chiếu thiết kế hệ thống với 6 tiêu chí của Scenario 9.

| STT | Tiêu chí Scenario 9 | Cách hệ thống đáp ứng |
| :-: | :--- | :--- |
| 1 | **Diagnostic accuracy** | Tổng hợp đa góc chụp, phim cũ, CT, pathology và labs thay vì kết luận trên 1 ảnh PA; so sánh định lượng với 2 baseline trên 30 ca. |
| 2 | **Report quality** | Báo cáo chia rõ bệnh sử, bằng chứng, kết luận và hướng dẫn theo dõi; cho bác sĩ sửa trước khi ký (vẫn lưu bản nháp AI gốc trong `audit.jsonl`) và xuất PDF song ngữ kèm mã QR. |
| 3 | **Accuracy & completeness of evidence retrieval** | Đọc metadata trước (`0 pixel`), chỉ mở các cận lâm sàng phục vụ chẩn đoán lồng ngực và bỏ qua hồ sơ ngoài chuyên khoa. |
| 4 | **Cross-modal consistency** | Verifier 2 tầng kết hợp điểm BiomedCLIP và thứ bậc độ tin cậy lâm sàng (`Pathology > CT > Lateral CXR ≈ PA CXR > Labs`); phân biệt phim cũ bình thường với mâu thuẫn cùng thời điểm. |
| 5 | **Evidence support capability** | Mỗi nhận định gắn mã `[E1]`–`[E4]` liên kết thẳng tới phim gốc, hiển thị ROI highlight của MedSAM, Grad-CAM heatmap, Compare prior và hỏi đáp ngắn bám sát bằng chứng. |
| 6 | **Tool invocation efficiency** | Đo trực tiếp số cận lâm sàng mở/bỏ qua, độ trễ, VRAM và tỷ lệ tiết kiệm token hình ảnh so với full-context baseline. |

---

## 2. Kiến trúc hệ thống và phương pháp

Quy trình xử lý gồm 4 bước chạy trên 1 máy chủ GPU đặt trong mạng LAN nội bộ của bệnh viện (Hình 1).

![](images/architecture_flow.png)

*Hình 1. Quy trình 4 bước từ quét metadata đến truy xuất chọn lọc, kiểm chứng chéo 2 tầng và cổng ký duyệt bác sĩ.*

### 2.1 Selective retrieval

Luồng điều khiển viết bằng **LangGraph** gọi qua **3 FastMCP servers** (`retrieval`, `vision`, `verification`):

1. **Metadata scan:** chạy kiểm tra ẩn danh theo **PDPO Cap. 486** (HKID, số điện thoại, email, ngày sinh), sau đó chỉ đọc bệnh sử và danh sách cận lâm sàng hiện có mà chưa nạp pixel ảnh.
2. **Selective retrieval:** bắt đầu từ PA CXR. Khi có dấu hiệu bất thường hoặc cần đủ 2 góc theo chuẩn ACR, planner (**Qwen3-8B**) mới mở tiếp Lateral CXR, prior CXR, lát cắt CT ngực (theo cửa sổ Lung / Mediastinal / Bone), H&E pathology hoặc labs, đồng thời bỏ qua các hồ sơ không liên quan (ECG, siêu âm bụng/thận/tuyến giáp, X-quang chi).

### 2.2 Two-tier cross-modal verifier

Bộ kiểm chứng gồm 2 tầng:

- **Tầng 1 (BiomedCLIP):** đo độ tương đồng giữa từng ảnh đã mở với giả thuyết bệnh so với mô phổi bình thường.
- **Tầng 2 (Modality hierarchy & temporal rule):** áp dụng thứ bậc **`Pathology > CT > Lateral CXR ≈ PA CXR > Labs`**.
  - Phim cũ bình thường kết hợp phim hiện tại dương tính được hiểu là tổn thương mới khởi phát (*acute interval onset*), không báo xung đột.
  - Khi các cận lâm sàng cùng thời điểm có độ tin cậy cao hơn (CT phổi sạch, Lateral bình thường, WBC/CRP bình thường) bác bỏ nghi ngờ trên phim PA, hệ thống bật cờ `CONFLICTING`, khóa tải PDF (`HTTP 403`) và yêu cầu bác sĩ điền ghi chú xử lý xung đột trước khi ký duyệt.

### 2.3 Tổ hợp 5 model mã nguồn mở và phần cứng triển khai

**Bảng 2.** Danh sách 5 model chạy cục bộ trong hệ thống.

| Thành phần | Model | Chức năng | Ghi chú tài nguyên |
| :--- | :--- | :--- | :--- |
| Planner & synthesis | **Qwen3-8B** (Ollama) | Lập kế hoạch mở thêm cận lâm sàng, viết tóm tắt báo cáo và trả lời câu hỏi ngắn của bác sĩ dựa trên `[E1]`–`[E4]`. | API chuẩn OpenAI trên localhost. |
| Multi-modal VLM | **Google MedGemma-1.5-4B-it** | Đọc PA/Lateral/Prior CXR, lát cắt CT ngực và ảnh H&E pathology; đề xuất vùng ROI nghi ngờ. | Chạy `bfloat16` trên GPU 24 GB (L4) hoặc `4-bit NF4` trên GPU 16 GB. |
| Frontal CXR screening | **TorchXRayVision (DenseNet-121) + Grad-CAM** | Tính xác suất bệnh lý trên PA CXR và tạo heatmap. Không chạy trên Lateral CXR để tránh sai lệch domain. | Nhẹ, hỗ trợ trực quan hóa vùng mô hình chú ý. |
| ROI segmentation | **MedSAM (ViT-B)** | Tinh chỉnh vùng nghi ngờ thành highlight mịn trên X-quang và đúng lát cắt CT có nốt phổi. | Trọng số 375 MB. |
| Cross-modal scoring | **Microsoft BiomedCLIP** | Chấm điểm tương đồng ảnh–chữ cho từng bằng chứng đã truy xuất. | Chạy trên CPU, không tốn VRAM. |

**Hạ tầng triển khai:** cả 5 model khi chạy `bfloat16` có mức đỉnh **`11.5 GB VRAM`** (`11,784 MB`), phù hợp với 1 máy chủ GPU 16 GB VRAM đặt trong mạng nội bộ bệnh viện. Máy trạm của bác sĩ chỉ cần mở trình duyệt web qua LAN, không cần GPU và không gửi dữ liệu bệnh nhân ra ngoài.

---

## 3. Datasets và clinical guidelines

**Bảng 3.** Nguồn dữ liệu hình ảnh và tài liệu lâm sàng dùng trong hệ thống.

| Loại dữ liệu | Dataset / Nguồn | Tham chiếu | Vai trò |
| :--- | :--- | :--- | :--- |
| Paired PA + Lateral CXR | **NIH Open-i** | NLM / `ykumards/open-i` | Ảnh X-quang thật cho 3 ca demo và tập đánh giá 30 ca (`seed=42`). |
| 3D Chest CT (raw HU) | **TCIA LIDC-IDRI** | TCIA / `MedOtter/LIDC-IDRI` | Lát cắt CT thật kèm consensus mask: nốt phổi thật (`CASE-002`) và phổi bình thường (`CASE-003` và nhóm conflict test). Hỗ trợ đổi 3 cửa sổ CT thật (Lung / Mediastinal / Bone). |
| Histopathology (H&E) | **LC25000** (`lung_aca`) | Borkowski et al., 2019 | Ảnh mô bệnh học ung thư biểu mô tuyến phổi thật cho `CASE-002`. |
| Clinical guidelines (RAG) | **5 tài liệu chuẩn** | Fleischner Society 2017; ACR Appropriateness Criteria (acute respiratory & hemoptysis); RSNA Thoracic Imaging; HK PDPO Cap. 486 | Truy xuất khi ca bệnh có nốt phổi, ho ra máu hoặc xung đột giả ảnh. |

*Lưu ý minh bạch nguồn dữ liệu:* toàn bộ ảnh X-quang, CT và H&E đều từ 3 dataset thật nêu trên. Bảng chỉ số xét nghiệm máu (`WBC`, `CRP`, `Procalcitonin` trong `CASE-003`) và các hồ sơ nhiễu ngoài lồng ngực (ECG, siêu âm bụng/thận/tuyến giáp, X-quang chi) được tạo có kiểm soát để đo khả năng lọc hồ sơ thừa và phát hiện xung đột.

---

## 4. Giao diện lâm sàng và 3 ca demo

Giao diện gồm danh sách ca bên trái, khung đọc phim/bệnh án ở giữa và bảng Findings / Case info / Assistant bên phải. Trên màn hình Worklist (Hình 2), các ca ở trạng thái `Pending` chỉ hiện mã ca, tuổi/giới, số lượng studies và lý do khám, không hiện tên bệnh trước khi phân tích để tránh anchoring bias.

![Worklist cho bác sĩ](images/ui_worklist.png)

*Hình 2. Màn hình Worklist (`Dr. Adrian Chan`, `MCHK-88412`) với thanh tìm kiếm theo mã ca, triệu chứng hoặc modality.*

### Ba ca demo cho video (3–5 phút)

1. **`CASE-001` — Viêm phổi thùy dưới phải cấp tính (`Supported`):** mở **3/6** studies (PA CXR, Lateral CXR, Prior CXR 6 tháng trước), bỏ qua 3 hồ sơ nhiễu (ECG, X-quang bàn chân, siêu âm bụng). Dùng chế độ **Compare prior** để đối chiếu trực tiếp với phim cũ bình thường mà không báo nhầm xung đột (Hình 3).

![Màn hình đọc phim CASE-001](images/ui_case1_imaging.png)

*Hình 3. Màn hình đọc phim `CASE-001` với ảnh PA CXR thật từ NIH Open-i, ROI highlight của MedSAM và các nhận định gắn mã `[E1]`–`[E3]`.*

2. **`CASE-002` — Nốt phổi thùy trên phải / Adenocarcinoma (`Supported`):** mở **3/6** studies theo trình tự PA CXR → Chest CT (LIDC-IDRI) → H&E Pathology (LC25000), bỏ qua 3 hồ sơ nhiễu. Minh họa cuộn lát cắt CT, chuyển 3 cửa sổ Lung / Mediastinal / Bone, ROI đúng mặt phẳng nốt phổi và trích dẫn **Fleischner 2017**.

3. **`CASE-003` — Giả ảnh chồng hình nghi viêm phổi (`Conflict`):** PA CXR ban đầu có bóng mờ nghi viêm phổi, nhưng Lateral CXR, CT phổi sạch và WBC/CRP bình thường đều phủ nhận (mở **4/6**, bỏ qua 2 hồ sơ nhiễu). Hệ thống bật cảnh báo **Cross-modal conflict**, gắn dấu **Draft** và khóa nút **Download PDF + QR** cho đến khi bác sĩ nhập ghi chú giải quyết xung đột và ký xác nhận (Hình 4). Sau khi ký, hệ thống xuất PDF bệnh nhân bằng English, Hong Kong Cantonese (`廣東話 · 香港繁體`) hoặc song ngữ kèm mã QR.

![Màn hình cảnh báo xung đột và báo cáo CASE-003](images/ui_case3_conflict.png)

*Hình 4. Màn hình Report trên `CASE-003`: cảnh báo xung đột giữa `E1` với `E2`, `E3`, `E4` và trạng thái khóa nút xuất PDF trước khi bác sĩ ký.*

---

## 5. Thiết kế thực nghiệm và kết quả benchmark 30 ca

### 5.1 Bộ mẫu đánh giá

Tập kiểm thử gồm **30 ca** rút mẫu phân tầng cố định (`seed=42`) từ NIH Open-i (có đủ PA + Lateral và nhãn MeSH rõ ràng; chỉ nạp `indication`, không nạp kết luận gốc của bác sĩ):

- **20 ca NIH Open-i thật nguyên bản:** 10 ca bệnh lý (chia đều 4 nhóm: opacity/pneumonia, nodule/mass, effusion/atelectasis, cardiomegaly) và 10 ca bình thường.
- **10 ca conflict stress test:** ghép PA dương tính thật với Lateral bình thường thật, CT LIDC-IDRI bình thường thật và WBC/CRP bình thường.

Ba cấu hình được so sánh trên cùng bộ mẫu: **Single-view baseline** (chỉ đọc PA CXR), **Full-context baseline** (nạp toàn bộ hồ sơ, không dùng verifier 2 tầng) và **Selective agent (ours)**.

### 5.2 Kết quả định lượng trên GPU NVIDIA L4

Toàn bộ 30 ca được chạy trên Colab Pro L4 với MedGemma-1.5 ở chế độ `bfloat16` (đỉnh VRAM `11.5 GB`).

**Bảng 4.** So sánh định lượng giữa 3 cấu hình trên 30 ca (`seed=42`).

| Cấu hình | Accuracy 30 ca | Accuracy 20 ca thật | Retrieval completeness | Conflict recall (All / PA-positive) | Studies opened | Avg tokens / case | Token savings | Avg latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Single-view baseline | 46.7% | 70.0% | 41.7% | 0.0% / 0.0% | 1.00 | 1,304 | 78.4% | 15.6s |
| Full-context baseline | 50.0% | 75.0% | 100.0% | 0.0% / 0.0% | 5.33 | 6,279 | 0.0% | 55.8s |
| **Selective agent (ours)** | **66.7%** | **75.0%** | **91.7%** | **50.0% / 100.0%** | **2.33** | **2,888** | **53.1%** | **44.6s** |

![Accuracy và retrieval completeness trên 30 ca](benchmark_results/accuracy_and_retrieval.png)

*Hình 5. Case accuracy (30 ca và 20 ca NIH Open-i thật) và retrieval completeness giữa 3 cấu hình.*

![Conflict detection recall](benchmark_results/conflict_detection.png)

*Hình 6. Tỷ lệ phát hiện xung đột trên 10 ca stress test (50.0% tổng thể; 100.0% trên 5 ca có PA dương tính ban đầu).*

![Retrieval efficiency và token savings](benchmark_results/efficiency_savings.png)

*Hình 7. Số studies mở trung bình và lượng token hình ảnh mỗi ca (tiết kiệm 53.1% so với full-context).*

**Các kết quả chính:**
- **Độ chính xác:** đạt **66.7%** trên 30 ca (+20.0 điểm phần trăm so với single-view và +16.7 điểm phần trăm so với full-context).
- **Trên 20 ca Open-i thật:** đạt **75.0%**, độ đặc hiệu nhóm bình thường **90.0% (9/10)**; nhận diện đúng 100% ca opacity và 100% ca cardiomegaly; phát hiện thêm ca tràn dịch `BENCH-REAL-002` nhờ mở Lateral CXR mà bản single-view bỏ sót.
- **Trên 10 ca conflict stress test:** ở 5/5 ca mà PA ban đầu có tín hiệu dương tính (`BENCH-CONF-003, 004, 005, 006, 008`), agent đều leo thang mở đủ 4/6 studies (gồm CT và labs) và báo đúng `CONFLICTING` (**100%**). 5 ca còn lại có tổn thương PA gốc kín đáo nên được phân loại âm tính ngay từ đầu — tổng cộng **10/10 ca tránh được chẩn đoán nhầm viêm phổi**.
- **Hiệu quả tài nguyên:** mở trung bình `2.33` studies thay vì `5.33`, tiết kiệm **53.1%** token hình ảnh, giảm độ trễ từ `55.8s` xuống `44.6s` và giữ đỉnh bộ nhớ ở **`11.5 GB VRAM`**.

---

## 6. Phân tích lỗi và phạm vi mở rộng

### 6.1 Phân tích 10/30 ca sai số (`failure_analysis.json`)

- **4 ca false negative trên Open-i thật:** 2 ca nốt phổi nhỏ (`uid=15, 51`) và 2 ca tràn dịch ít (`uid=64, 18`) vốn khó thấy trên X-quang ngực thường quy nếu không có CT.
- **1 ca false positive trên ca bình thường:** `uid=36` (1/10 ca bình thường).
- **5 ca conflict không kích cờ `CONFLICTING`:** do tổn thương trên PA gốc mờ nhẹ nên chưa vượt ngưỡng dương tính ở bước đầu, nhưng kết luận cuối vẫn là âm tính an toàn.

### 6.2 Phạm vi bản v1 và Roadmap Phase 2

- **Đã hoàn thiện trong v1:** selective retrieval từ metadata; PACS viewer với 3 cửa sổ CT thật (Lung / Mediastinal / Bone), cuộn lát cắt, MedSAM ROI, Grad-CAM heatmap, Compare prior và công cụ đo ước lượng; verifier 2 tầng; hỏi đáp ngắn theo ca gắn trích dẫn `[E1]`–`[E4]`; bác sĩ sửa–ký duyệt–lưu `audit.jsonl`, khóa PDF trước khi ký, xuất PDF English / Hong Kong Cantonese / bilingual kèm QR; kiểm tra ẩn danh PDPO.
- **Roadmap Phase 2:**
  - Nhập liệu giọng nói Cantonese / English nội bộ bằng **SenseVoiceSmall** (~254 MB) trên cùng server LAN (cần cấu hình HTTPS nội bộ).
  - Kết nối chuẩn **DICOMweb / PACS**, **FHIR EHR** và khả năng tích hợp với **Hospital Authority CMS / eHealth (醫健通)**; mở rộng sang các vùng giải phẫu khác (não, bụng, cơ xương khớp).
  - Đánh giá lâm sàng với bác sĩ chẩn đoán hình ảnh tại Hồng Kông và đối chiếu khung quản lý **MDACS** (Department of Health, Hong Kong).

---

## 7. References

1. Demner-Fushman, D., et al. (2016). *Preparing a collection of radiology examinations for distribution and retrieval* (NIH Open-i). JAMIA, 23(2), 304–310.
2. Armato, S. G., et al. (2011). *The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI)*. Medical Physics, 38(2), 915–931.
3. Borkowski, A. A., et al. (2019). *Lung and Colon Cancer Histopathological Image Dataset (LC25000)*. arXiv:1912.12142.
4. MacMahon, H., et al. (2017). *Guidelines for Management of Incidental Pulmonary Nodules Detected on CT Images: Fleischner Society 2017*. Radiology, 284(1), 228–243.
5. American College of Radiology (ACR). *ACR Appropriateness Criteria: Acute Respiratory Illness in Immunocompetent Patients & Hemoptysis*.
6. Office of the Privacy Commissioner for Personal Data (PCPD), Hong Kong. *Personal Data (Privacy) Ordinance (PDPO), Cap. 486*.
7. Google Health AI (2025). *MedGemma 1.5*; Zhang, S., et al. (2023). *BiomedCLIP*; Ma, J., et al. (2024). *MedSAM*; Cohen, J. P., et al. (2022). *TorchXRayVision*.
