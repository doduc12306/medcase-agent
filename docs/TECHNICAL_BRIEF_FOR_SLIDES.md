# Hệ thống AI hỗ trợ chẩn đoán đa phương thức cấp ca bệnh cho hình ảnh lồng ngực

**On-Premise Selective Multi-Modal Diagnostic Agent for Case-Level Thoracic Imaging**

| Thông tin tài liệu | Chi tiết |
| :--- | :--- |
| **Hạng mục dự thi** | Hong Kong AI Agents Challenge — Healthcare & Wellness Track, Scenario 9 (*Case-level diagnosis of multi-modal and multi-view medical imaging*) |
| **Tên sản phẩm** | `[Điền sau khi nhóm chốt — thay 1 biến cấu hình APP_NAME]` |
| **Phiên bản** | v1.0 (hoàn thiện hệ thống, giao diện lâm sàng và đánh giá thực nghiệm 30 ca trên GPU L4) |
| **Mục đích tài liệu** | Báo cáo kỹ thuật bàn giao cho nhóm nội dung soạn Proposal (`.pptx` tiếng Anh) và kịch bản video demo |

---

## Tóm tắt (Abstract)

Trong chẩn đoán bệnh lý lồng ngực, bác sĩ hiếm khi kết luận chỉ từ một ảnh X-quang đơn lẻ mà phải đối chiếu nhiều góc chụp (thẳng PA, nghiêng Lateral), phim chụp cũ, ảnh cắt lớp vi tính (CT ngực), kết quả mô bệnh học sinh thiết (H&E) và xét nghiệm máu. Các hệ thống AI y tế hiện nay thường rơi vào một trong hai cực đoan: chỉ đọc một ảnh duy nhất nên dễ bỏ sót tổn thương hoặc mắc bẫy giả ảnh chồng hình, hoặc nạp toàn bộ hồ sơ bệnh nhân cùng lúc khiến tốn tài nguyên tính toán và bị nhiễu bởi các xét nghiệm ngoài chuyên khoa.

Tài liệu này trình bày thiết kế và kết quả đánh giá của một hệ thống tác tử AI chẩn đoán cấp ca bệnh chạy hoàn toàn nội bộ (*on-premise*). Hệ thống sử dụng cơ chế truy xuất chọn lọc theo nhu cầu từ danh mục hồ sơ (*metadata*) kết hợp bộ kiểm chứng nhất quán đa phương thức 2 tầng và cổng bác sĩ kiểm duyệt trước khi xuất phiếu tóm tắt song ngữ (tiếng Anh / tiếng Quảng Đông Hồng Kông) cho bệnh nhân. Trên tập đánh giá phân tầng 30 ca (`seed=42`, gồm 20 ca NIH Open-i thật và 10 ca kiểm thử xung đột có kiểm soát chạy trên GPU NVIDIA L4, mức đỉnh bộ nhớ `11.5 GB VRAM`), hệ thống đạt độ chính xác **66.7%** — vượt **+20.0 điểm phần trăm** so với đọc đơn góc PA (`46.7%`) và **+16.7 điểm phần trăm** so với nạp toàn bộ hồ sơ (`50.0%`), đồng thời tiết kiệm **53.1%** lượng token hình ảnh và đạt tỷ lệ phát hiện xung đột **100% (5/5)** trên các ca có tín hiệu dương tính ở phim PA ban đầu.

**Câu tóm tắt tiếng Anh dùng trực tiếp cho slide mở đầu:**
> *An on-premise, evidence-grounded thoracic diagnostic AI agent that selectively retrieves clinically relevant views and modalities, verifies cross-modal consistency across imaging, pathology, and labs, and enforces physician sign-off before generating English or Hong Kong Cantonese patient summaries.*

---

## 1. Giới thiệu và bài toán (Introduction & Problem Statement)

### 1.1 Bối cảnh lâm sàng

Một hồ sơ bệnh nhân hô hấp thực tế tại bệnh viện thường chứa từ 5 đến 10 cận lâm sàng khác nhau, bao gồm cả các xét nghiệm liên quan trực tiếp (X-quang ngực thẳng/nghiêng, phim cũ theo dõi tiến triển, CT ngực nhiều lát cắt, mô bệnh học sinh thiết, xét nghiệm viêm `WBC/CRP`) lẫn những hồ sơ cũ không liên quan (điện tâm đồ thường quy, siêu âm bụng/thận/tuyến giáp, X-quang chi). Cách tiếp cận bằng mô hình AI thông thường gặp 3 hạn chế lớn:

1. **Thiếu góc nhìn cấp ca bệnh:** Mô hình đọc từng ảnh riêng lẻ không đối chiếu được góc nghiêng hoặc phim cũ 6 tháng trước, nên khó phân biệt tổn thương mới xuất hiện với sẹo cũ, hoặc dễ nhầm bóng mờ do chồng hình xương sườn thành viêm phổi.
2. **Lãng phí tài nguyên và nhiễu thông tin:** Nếu gửi toàn bộ ảnh trong hồ sơ vào mô hình thị giác ngay từ đầu, chi phí xử lý (token hình ảnh và thời gian chờ) tăng gấp đôi trong khi các ảnh ngoài lồng ngực không giúp ích cho chẩn đoán.
3. **Rủi ro an toàn lâm sàng và bảo mật:** Dữ liệu y tế tại Hồng Kông chịu sự điều chỉnh nghiêm ngặt của Đạo luật Bảo vệ Dữ liệu Cá nhân (**PDPO, Cap. 486**), không thể tùy tiện đẩy ảnh bệnh nhân lên API đám mây bên ngoài; đồng thời mọi kết luận AI đều cần bằng chứng truy vết rõ ràng và phải qua bác sĩ có chứng chỉ hành nghề kiểm duyệt.

### 1.2 Mục tiêu thiết kế theo 6 tiêu chí Scenario 9

Hệ thống được xây dựng để đáp ứng trực tiếp cả 6 tiêu chí đánh giá chính thức của Scenario 9 (Bảng 1).

**Bảng 1.** Đối chiếu thiết kế hệ thống với 6 tiêu chí chấm điểm của Scenario 9.

| STT | Tiêu chí Scenario 9 | Giải pháp kỹ thuật trong hệ thống |
| :-: | :--- | :--- |
| 1 | **Diagnostic accuracy** *(Độ chính xác chẩn đoán)* | Tổng hợp đa góc chụp, phim cũ và đa phương thức (CT + mô bệnh học + xét nghiệm) thay vì dựa vào 1 ảnh X-quang PA; kiểm chứng định lượng trên 30 ca so với 2 bản đối chứng. |
| 2 | **Report quality** *(Chất lượng báo cáo)* | Tạo bản nháp báo cáo có cấu trúc lâm sàng rõ ràng (bệnh sử, bằng chứng, kết luận, hướng dẫn theo dõi), cho phép bác sĩ chỉnh sửa trước khi ký (vẫn lưu bản nháp AI gốc trong log kiểm toán) và xuất PDF song ngữ Anh – Quảng Đông kèm mã QR. |
| 3 | **Accuracy & completeness of evidence retrieval** *(Độ chính xác và đầy đủ truy xuất)* | Đọc danh mục metadata trước (`0 pixel`), chỉ mở đúng cận lâm sàng phục vụ chẩn đoán lồng ngực và bỏ qua toàn bộ hồ sơ nhiễu ngoài chuyên khoa. |
| 4 | **Cross-modal consistency** *(Tính nhất quán đa phương thức)* | Bộ kiểm chứng 2 tầng kết hợp điểm đối chiếu ảnh–chữ (`BiomedCLIP`) và thứ bậc độ tin cậy lâm sàng (`Pathology > CT > Lateral CXR > Lab > PA CXR`); phân biệt được phim cũ bình thường (bệnh mới khởi phát) với mâu thuẫn cùng thời điểm. |
| 5 | **Evidence support capability** *(Khả năng dẫn chứng)* | Mỗi câu nhận định gắn mã bằng chứng `[E1]`–`[E4]` bấm mở trực tiếp phim gốc, kèm vùng khoanh tổn thương (`MedSAM`), bản đồ nhiệt (`Grad-CAM`), chế độ đối chiếu phim cũ–mới (`Compare prior`) và hỏi đáp ngắn bám sát bằng chứng. |
| 6 | **Tool invocation efficiency** *(Hiệu quả gọi công cụ)* | Đo trực tiếp số cận lâm sàng mở/bỏ qua, độ trễ xử lý, mức tiêu thụ VRAM và tỷ lệ tiết kiệm token hình ảnh so với cách nạp toàn bộ hồ sơ. |

---

## 2. Kiến trúc hệ thống và phương pháp (Architecture & Methodology)

Hệ thống được tổ chức thành một quy trình 4 bước khép kín chạy trên một máy chủ GPU nội bộ đặt trong mạng LAN của bệnh viện (Hình 1).

![Sơ đồ kiến trúc 4 bước của hệ thống chẩn đoán cấp ca bệnh trên máy chủ GPU nội bộ](images/architecture_flow.png)

*Hình 1. Kiến trúc xử lý cấp ca bệnh gồm 4 giai đoạn: quét danh mục hồ sơ (0 pixel), truy xuất chọn lọc qua FastMCP, kiểm chứng đa phương thức 2 tầng và cổng bác sĩ ký duyệt.*

### 2.1 Cơ chế truy xuất chọn lọc theo nhu cầu (Selective Retrieval)

Thay vì tải tất cả ảnh ngay từ đầu, luồng điều khiển (xây dựng bằng **LangGraph** kết nối **3 máy chủ công cụ FastMCP** gồm `retrieval`, `vision` và `verification`) hoạt động tương tự quy trình làm việc của bác sĩ chẩn đoán hình ảnh:

1. **Quét danh mục hồ sơ (`Metadata scan`):** Kiểm tra tự động việc ẩn danh thông tin cá nhân theo **PDPO Cap. 486** (số căn cước HKID, điện thoại, email, ngày sinh), sau đó chỉ đọc bệnh sử tóm tắt và danh sách cận lâm sàng hiện có mà chưa nạp bất kỳ pixel ảnh nào.
2. **Đọc ảnh ban đầu và mở rộng có chọn lọc (`Selective retrieval`):** Bắt đầu từ phim X-quang thẳng (PA). Khi có tín hiệu bất thường hoặc theo chuẩn chụp 2 tư thế của Hiệp hội Chẩn đoán Hình ảnh Hoa Kỳ (ACR), bộ lập kế hoạch (`Qwen3-8B`) mới gọi công cụ mở tiếp phim nghiêng (Lateral), phim cũ, lát cắt CT ngực (theo đúng cửa sổ phổi/trung thất/xương), mô bệnh học sinh thiết (H&E) hoặc xét nghiệm máu, đồng thời bỏ qua các cận lâm sàng không liên quan (ECG thường quy, siêu âm bụng/thận/tuyến giáp, X-quang chi).

### 2.2 Kiểm chứng nhất quán đa phương thức 2 tầng (Two-Tier Cross-Modal Verification)

Để tránh kết luận sai khi các kết quả cận lâm sàng mâu thuẫn nhau, hệ thống áp dụng bộ kiểm chứng gồm 2 tầng độc lập:

- **Tầng 1 — Đối chiếu ngữ nghĩa ảnh–chữ (`BiomedCLIP`):** Với mỗi ảnh đã mở, mô hình `BiomedCLIP` đo độ tương đồng giữa hình ảnh với giả thuyết bệnh lý so với mô phổi bình thường, trả về tín hiệu ủng hộ hay bác bỏ giả thuyết.
- **Tầng 2 — Thứ bậc độ tin cậy lâm sàng và phân biệt thời gian:** Các phương thức có giá trị chẩn đoán khác nhau được sắp theo thứ bậc **`Mô bệnh học (Pathology) > CT ngực > X-quang nghiêng (Lateral) ≈ X-quang thẳng (PA) > Xét nghiệm máu (Lab)`**.
  - Nếu **phim cũ** (chụp nhiều tháng trước) là bình thường trong khi phim hiện tại có tổn thương: hệ thống hiểu đây là **bệnh mới khởi phát cấp tính** (`acute interval onset`), không báo nhầm xung đột.
  - Nếu các xét nghiệm **cùng thời điểm** có độ tin cậy cao hơn (ví dụ: CT phổi sạch, X-quang nghiêng bình thường, chỉ số viêm WBC/CRP bình thường) bác bỏ bóng mờ nghi ngờ trên phim PA ban đầu: hệ thống kích hoạt trạng thái xung đột (`CONFLICTING`), khóa cổng xuất PDF bệnh nhân (`HTTP 403`) và yêu cầu bác sĩ tự xác minh, nhập ghi chú xử lý xung đột trước khi ký duyệt.

### 2.3 Tổ hợp 5 mô hình mã nguồn mở và hạ tầng bệnh viện

Toàn bộ suy luận sử dụng 5 mô hình mã nguồn mở chạy nội bộ (Bảng 2), không phụ thuộc vào dịch vụ đám mây bên ngoài.

**Bảng 2.** Danh mục 5 mô hình mã nguồn mở và phân bổ vai trò trong hệ thống.

| Thành phần | Mô hình sử dụng | Vai trò trong chẩn đoán | Ghi chú tài nguyên |
| :--- | :--- | :--- | :--- |
| Bộ điều phối & viết báo cáo | **Qwen3-8B** *(chạy qua Ollama)* | Lập kế hoạch mở thêm cận lâm sàng, tổng hợp báo cáo và trả lời câu hỏi ngắn của bác sĩ dựa trên `[E1]`–`[E4]`. | Chạy cục bộ qua API chuẩn OpenAI trên localhost. |
| Đọc ảnh y khoa đa phương thức | **Google MedGemma-1.5-4B-it** | Đọc X-quang thẳng/nghiêng/phim cũ, lát cắt CT ngực và ảnh mô bệnh học H&E; đề xuất tọa độ vùng nghi ngờ. | Chạy `bfloat16` trên GPU 24 GB (Colab L4) hoặc lượng tử `4-bit NF4` trên GPU 16 GB. |
| Sàng lọc X-quang thẳng & bản đồ nhiệt | **TorchXRayVision (DenseNet-121) + Grad-CAM** | Tính xác suất bệnh lý trên X-quang thẳng PA và tạo bản đồ nhiệt vùng tập trung. *(Không chạy trên góc nghiêng Lateral để tránh sai lệch miền ảnh).* | Nhẹ, hỗ trợ trực quan hóa vùng chú ý của mô hình. |
| Khoanh vùng tổn thương | **MedSAM (ViT-B)** | Tinh chỉnh vùng nghi ngờ thành vùng highlight mịn trên X-quang và đúng mặt phẳng lát cắt CT có nốt phổi. | Trọng số 375 MB, hiển thị bán trong suốt không che mất nhu mô phổi. |
| Đối chiếu ảnh–chữ | **Microsoft BiomedCLIP** | Chấm điểm nhất quán giữa từng ảnh đã mở với giả thuyết chẩn đoán của ca. | Chạy trên CPU, không chiếm bộ nhớ VRAM của GPU. |

**Mô hình triển khai thực tế tại bệnh viện:** Toàn bộ 5 mô hình khi chạy đầy đủ ở độ chính xác cao (`bfloat16`) tiêu thụ mức đỉnh **`11.5 GB VRAM`** (`11,784 MB`), nằm gọn trong **1 máy chủ GPU nội bộ 16 GB VRAM** (như RTX 4080/5080 hoặc L4). Máy tính tại bàn làm việc của bác sĩ chỉ cần mở trình duyệt web kết nối qua mạng LAN nội bộ, không đòi hỏi phần cứng mạnh và đảm bảo 100% ảnh y khoa không rời khỏi phạm vi bệnh viện.

---

## 3. Bộ dữ liệu và tri thức y khoa (Datasets & Clinical Knowledge)

Toàn bộ ảnh y khoa dùng trong 3 ca demo và tập đánh giá 30 ca đều được trích xuất từ các bộ dữ liệu học thuật công khai đã ẩn danh (Bảng 3).

**Bảng 3.** Các bộ dữ liệu hình ảnh và nguồn hướng dẫn lâm sàng tích hợp trong hệ thống.

| Loại dữ liệu | Bộ dữ liệu | Nguồn công bố | Cách sử dụng trong hệ thống |
| :--- | :--- | :--- | :--- |
| X-quang ngực ghép cặp (PA + Lateral) | **NIH Open-i** *(Indiana University Chest X-ray Collection)* | Thư viện Y khoa Quốc gia Hoa Kỳ (NLM) / `ykumards/open-i` | Cung cấp ảnh X-quang thật cho 3 ca demo và toàn bộ 30 ca đánh giá (`seed=42`). |
| CT ngực 3D *(chỉ số Hounsfield Unit gốc)* | **TCIA LIDC-IDRI** *(Lung Image Database Consortium)* | The Cancer Imaging Archive / `MedOtter/LIDC-IDRI` | Cung cấp lát cắt CT thật kèm vùng đồng thuận bác sĩ: nốt phổi thật (`CASE-002`) và lát phổi bình thường (`CASE-003` & nhóm test xung đột), hỗ trợ đổi 3 cửa sổ CT thật (*Lung / Mediastinal / Bone*). |
| Mô bệnh học sinh thiết (H&E) | **LC25000** *(Lung & Colon Cancer Histopathological Dataset)* | Borkowski et al. (2019), lớp `lung_aca` | Ảnh vi thể ung thư biểu mô tuyến phổi H&E thật cho `CASE-002`. |
| Hướng dẫn lâm sàng *(RAG)* | **5 tài liệu chuẩn hô hấp & quản trị AI** | Fleischner Society 2017; ACR Appropriateness Criteria (viêm phổi cấp & ho ra máu); RSNA Thoracic Imaging; HK PDPO Cap. 486 | Hệ thống tự động truy xuất và trích dẫn khi ca bệnh có nốt phổi, ho ra máu hoặc xung đột giả ảnh. |

*Minh bạch về nguồn dữ liệu (cần nêu rõ khi thuyết trình):* Toàn bộ hình ảnh X-quang, CT và mô bệnh học đều lấy từ 3 bộ dữ liệu thật kể trên. Riêng bảng chỉ số xét nghiệm máu (`WBC`, `CRP`, `Procalcitonin` trong `CASE-003`) và các hồ sơ nhiễu ngoài chuyên khoa (ECG cũ, siêu âm bụng/tuyến giáp/thận, X-quang chi) được thiết kế có kiểm soát nhằm kiểm định năng lực lọc hồ sơ thừa và phát hiện xung đột.

---

## 4. Giao diện lâm sàng và kịch bản trình diễn (Clinical Workstation & Demo Cases)

Giao diện làm việc được thiết kế theo hướng tối giản chuẩn phòng đọc phim PACS, tách bạch cột danh sách ca bên trái, khung hiển thị phim/bệnh án ở giữa và bảng kết quả kiểm chứng bên phải. Ở màn hình chọn ca chờ đọc (*Worklist*, Hình 2), các ca chưa phân tích chỉ hiển thị mã ca ẩn danh, tuổi/giới, số lượng cận lâm sàng và lý do khám — **không để lộ tên bệnh lý trước khi bác sĩ đọc phim** để tránh sai lệch định kiến (*anchoring bias*).

![Màn hình danh sách ca chờ đọc chuẩn PACS của bác sĩ](images/ui_worklist.png)

*Hình 2. Màn hình Worklist cho bác sĩ (`Dr. Adrian Chan`, mã đăng ký `MCHK-88412`). Bác sĩ tìm kiếm theo mã ca, triệu chứng hoặc phương thức chụp, sau đó chọn ca để bắt đầu đọc.*

### 4.1 Ba ca trình diễn chính cho video demo (3–5 phút)

1. **`CASE-001` — Viêm phổi thùy dưới phải cấp tính (`Supported`):**
   - Hệ thống mở đúng **3/6** hồ sơ (X-quang PA, X-quang nghiêng, phim PA cũ 6 tháng trước) và bỏ qua 3 hồ sơ ngoài lồng ngực (ECG, X-quang bàn chân, siêu âm bụng).
   - Chế độ **`Compare prior`** cho phép đặt song song phim mới với phim cũ bình thường để xác nhận tổn thương mới xuất hiện cấp tính mà không báo nhầm xung đột (Hình 3).

![Giao diện đọc phim CASE-001 kèm vùng khoanh tổn thương và trích dẫn bằng chứng](images/ui_case1_imaging.png)

*Hình 3. Màn hình đọc phim `CASE-001` trên ảnh X-quang NIH Open-i thật, hiển thị vùng khoanh tổn thương bán trong suốt (`E1: RLL Consolidation`) và bảng đối chiếu từng nguồn bằng chứng `[E1]`–`[E3]` bên phải.*

2. **`CASE-002` — Nốt phổi thùy trên phải / Ung thư biểu mô tuyến (`Supported`):**
   - Hệ thống mở **3/6** hồ sơ theo trình tự lâm sàng: X-quang PA → CT ngực LIDC-IDRI thật → ảnh mô bệnh học H&E LC25000 thật, bỏ qua 3 hồ sơ nhiễu.
   - Bác sĩ có thể kéo thanh trượt lát cắt CT, đổi 3 cửa sổ **Lung / Mediastinal / Bone**, xem vùng khoanh nốt phổi chỉ hiện đúng mặt phẳng lát cắt tổn thương và đối chiếu hướng dẫn **Fleischner Society 2017**.

3. **`CASE-003` — Nghi viêm phổi do giả ảnh chồng hình (`Conflict`):**
   - Phim X-quang thẳng ban đầu có bóng mờ nghi viêm phổi, nhưng phim nghiêng, CT ngực phổi sạch và xét nghiệm máu `WBC/CRP` bình thường đều bác bỏ (mở **4/6**, bỏ qua 2 hồ sơ nhiễu).
   - Hệ thống lập tức bật cảnh báo đỏ **`Cross-modal conflict`**, đóng dấu **`Draft`** và khóa nút **`Download PDF + QR`** cho đến khi bác sĩ nhập ghi chú giải quyết xung đột và ký xác nhận (Hình 4). Sau khi ký, hệ thống xuất phiếu tóm tắt bệnh nhân bằng tiếng Anh, tiếng Quảng Đông Hồng Kông (`廣東話 · 香港繁體`) hoặc song ngữ kèm mã QR kiểm chứng.

![Giao diện cảnh báo xung đột và cổng khóa ký duyệt bác sĩ trên CASE-003](images/ui_case3_conflict.png)

*Hình 4. Màn hình bệnh án & cổng ký duyệt trên `CASE-003`: cảnh báo xung đột giữa phim PA (`E1`) với phim nghiêng (`E2`), CT phổi sạch (`E3`) và xét nghiệm bình thường (`E4`). Nút xuất PDF bị khóa trước khi bác sĩ ký duyệt.*

---

## 5. Thiết kế thực nghiệm và kết quả đánh giá (Experimental Setup & Results)

### 5.1 Giao thức đánh giá 30 ca

Để đánh giá khách quan không thiên vị, tập kiểm thử gồm **30 ca** được rút mẫu phân tầng cố định (`seed=42`) từ các ca NIH Open-i có đủ cả 2 góc PA + Lateral và nhãn MeSH xác thực. Hệ thống chỉ được cung cấp thông tin chỉ định chụp (*indication*) — tuyệt đối không đưa kết luận gốc của bác sĩ vào đầu vào:

- **20 ca NIH Open-i thật nguyên bản:** gồm 10 ca bệnh lý (chia đều 4 nhóm: mờ phổi/viêm phổi, nốt/khối, tràn dịch/xẹp phổi, tim to) và 10 ca bình thường.
- **10 ca kiểm thử xung đột có kiểm soát (*conflict stress test*):** ghép phim PA dương tính thật với phim Lateral bình thường thật, lát cắt CT LIDC-IDRI bình thường thật và chỉ số WBC/CRP bình thường để kiểm tra khả năng bác bỏ giả ảnh.

Chúng tôi so sánh hệ thống đề xuất (**`Selective agent (ours)`**) với 2 cấu hình đối chứng:
1. **`Single-view baseline`:** chỉ đọc 1 ảnh X-quang thẳng PA duy nhất.
2. **`Full-context baseline`:** nạp toàn bộ hồ sơ của bệnh nhân ngay từ đầu (không lọc hồ sơ thừa, không có bộ kiểm chứng chéo 2 tầng).

### 5.2 Kết quả định lượng

Toàn bộ 30 ca được chạy thực tế trên GPU **NVIDIA L4 (Colab Pro)** ở độ chính xác đầy đủ `bfloat16` cho MedGemma-1.5 (Bảng 4 và Hình 5–7).

**Bảng 4.** Kết quả so sánh định lượng giữa 3 cấu hình trên tập đánh giá 30 ca (`seed=42`, đỉnh VRAM `11.5 GB`).

| Cấu hình | Chính xác 30 ca (%) | Chính xác 20 ca thật (%) | Đầy đủ truy xuất (%) | Bắt xung đột (Tổng / PA dương tính) | Số phim mở TB | Token hình ảnh TB / ca | Tiết kiệm token (%) | Độ trễ TB / ca |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Single-view baseline | 46.7% | 70.0% | 41.7% | 0.0% / 0.0% | 1.00 | 1,304 | 78.4% | 15.6s |
| Full-context baseline | 50.0% | 75.0% | 100.0% | 0.0% / 0.0% | 5.33 | 6,279 | 0.0% | 55.8s |
| **Selective agent (ours)** | **66.7%** | **75.0%** | **91.7%** | **50.0% / 100.0%** | **2.33** | **2,888** | **53.1%** | **44.6s** |

![So sánh độ chính xác chẩn đoán và độ đầy đủ truy xuất trên 30 ca](benchmark_results/accuracy_and_retrieval.png)

*Hình 5. Độ chính xác cấp ca bệnh (trên 30 ca và 20 ca NIH Open-i thật) cùng độ đầy đủ truy xuất bằng chứng của 3 cấu hình.*

![So sánh tỷ lệ phát hiện xung đột đa phương thức](benchmark_results/conflict_detection.png)

*Hình 6. Khả năng phát hiện xung đột đa phương thức trên 10 ca kiểm thử: đạt 50.0% tính trên toàn bộ 10 ca và 100.0% (5/5) trên tất cả các ca có tín hiệu dương tính ở phim PA ban đầu.*

![So sánh số phim mở trung bình và tiết kiệm token hình ảnh](benchmark_results/efficiency_savings.png)

*Hình 7. Hiệu quả sử dụng công cụ: hệ thống mở trung bình 2.33/5.33 hồ sơ, giúp tiết kiệm 53.1% lượng token hình ảnh và giảm độ trễ từ 55.8s xuống 44.6s so với nạp toàn bộ hồ sơ.*

**Tóm tắt 4 kết luận chính cho slide đánh giá:**
- **Cải thiện rõ rệt độ chính xác tổng thể:** đạt **66.7%**, cao hơn **+20.0 điểm phần trăm** so với đọc đơn ảnh PA và **+16.7 điểm phần trăm** so với nạp toàn bộ hồ sơ.
- **Độ đặc hiệu cao trên ca thật:** trên 20 ca NIH Open-i nguyên bản đạt **75.0%**, trong đó độ đặc hiệu trên 10 ca bình thường đạt **90.0% (9/10)**; nhận diện đúng 100% nhóm mờ phổi (`opacity`) và 100% nhóm tim to (`cardiomegaly`), đồng thời phát hiện thêm ca tràn dịch (`BENCH-REAL-002`) nhờ mở phim nghiêng mà bản đơn góc PA bỏ sót.
- **Khả năng bảo vệ an toàn khi có xung đột:** ở 5/5 ca xung đột mà phim PA ban đầu kích tín hiệu dương tính (`BENCH-CONF-003, 004, 005, 006, 008`), hệ thống đều tự động mở đủ 4/6 cận lâm sàng (kèm CT phổi LIDC-IDRI và xét nghiệm máu) và bắt đúng cờ `CONFLICTING` (**100%**). Ở 5 ca còn lại, tổn thương PA gốc rất mờ nên mô hình phân loại thẳng là âm tính — kết quả là **10/10 ca đều tránh được chẩn đoán nhầm viêm phổi**.
- **Hiệu quả tính toán và triển khai:** giảm hơn một nửa chi phí token hình ảnh (**tiết kiệm 53.1%**), chạy nhanh hơn bản nạp toàn bộ (`44.6s` vs `55.8s`) và chỉ cần đỉnh **`11.5 GB VRAM`**.

---

## 6. Phân tích lỗi, giới hạn và lộ trình phát triển (Error Analysis & Roadmap)

### 6.1 Phân tích trung thực 10/30 ca sai số

Kiểm tra chi tiết tệp phân tích lỗi (`failure_analysis.json`) cho thấy 10 ca chưa khớp nhãn rơi vào 3 nhóm rõ ràng:

1. **4 ca âm tính giả trên NIH Open-i thật:** gồm 2 ca nốt phổi kích thước nhỏ (`uid=15, 51`) và 2 ca tràn dịch màng phổi kín đáo (`uid=64, 18`) vốn rất khó nhìn rõ trên X-quang ngực thường quy — đây chính là giới hạn vật lý của X-quang và củng cố lý do lâm sàng cần leo thang sang CT ngực khi có triệu chứng nghi ngờ.
2. **1 ca dương tính giả trên nhóm bình thường:** `uid=36` (1/10 ca bình thường).
3. **5 ca xung đột không kích cờ `CONFLICTING`:** do tổn thương trên phim PA gốc mờ nhẹ nên chưa vượt ngưỡng dương tính ở bước đầu; tuy nhiên hệ thống vẫn kết luận an toàn là âm tính, không gây báo nhầm viêm phổi.

### 6.2 Phạm vi phiên bản v1 và lộ trình Giai đoạn 2

- **Phạm vi đã hoàn thiện trong bản v1:** truy xuất chọn lọc từ metadata; trình xem phim PACS hỗ trợ 3 cửa sổ CT thật (Lung / Mediastinal / Bone), cuộn lát cắt, vùng highlight `MedSAM` đúng mặt phẳng tổn thương, `Grad-CAM`, so sánh phim cũ–mới và công cụ đo ước lượng; kiểm chứng chéo 2 tầng; hỏi đáp ngắn bám sát bằng chứng `[E1]`–`[E4]`; quy trình bác sĩ chỉnh sửa–ký duyệt–lưu vết kiểm toán `audit.jsonl` và xuất PDF Anh/Quảng Đông/song ngữ kèm mã QR; kiểm tra ẩn danh PDPO.
- **Lộ trình Giai đoạn 2 (đưa vào mục Roadmap trên slide):**
  1. *Nhập liệu giọng nói nội bộ:* tích hợp mô hình nhận diện giọng nói tiếng Quảng Đông/Anh siêu nhẹ **SenseVoiceSmall** (~254 MB) chạy chung trên máy chủ LAN bệnh viện (yêu cầu cấu hình chứng chỉ HTTPS nội bộ).
  2. *Kết nối hạ tầng bệnh viện Hồng Kông:* tích hợp chuẩn **DICOMweb / PACS**, **FHIR EHR** và khả năng liên thông với **Hospital Authority CMS / eHealth (醫健通)**, mở rộng sang các vùng giải phẫu khác (não, bụng, cơ xương khớp).
  3. *Kiểm định lâm sàng & pháp lý:* thử nghiệm thực tế cùng bác sĩ chẩn đoán hình ảnh tại Hồng Kông và đối chiếu khung quản lý thiết bị y tế phần mềm (**MDACS** — Sở Y tế Hồng Kông).

---

## 7. Tài liệu tham khảo (References)

1. Demner-Fushman, D., et al. (2016). *Preparing a collection of radiology examinations for distribution and retrieval* (NIH Open-i / Indiana University Chest X-ray Collection). Journal of the American Medical Informatics Association (JAMIA), 23(2), 304–310.
2. Armato, S. G., et al. (2011). *The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): A completed reference database of lung nodules on CT scans*. Medical Physics, 38(2), 915–931.
3. Borkowski, A. A., et al. (2019). *Lung and Colon Cancer Histopathological Image Dataset (LC25000)*. arXiv:1912.12142.
4. MacMahon, H., et al. (2017). *Guidelines for Management of Incidental Pulmonary Nodules Detected on CT Images: From the Fleischner Society 2017*. Radiology, 284(1), 228–243.
5. American College of Radiology (ACR). *ACR Appropriateness Criteria: Acute Respiratory Illness in Immunocompetent Patients & Hemoptysis*.
6. Office of the Privacy Commissioner for Personal Data (PCPD), Hong Kong. *Personal Data (Privacy) Ordinance (PDPO), Cap. 486*.
7. Google Health AI (2025). *MedGemma 1.5 Technical Documentation*; Zhang, S., et al. (2023). *BiomedCLIP: A Multimodal Biomedical Foundation Model*; Ma, J., et al. (2024). *Segment Anything in Medical Images (MedSAM)*; Cohen, J. P., et al. (2022). *TorchXRayVision: A library of chest X-ray datasets and models*.
