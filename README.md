<div align="center">

# Vai trò của Character-level Representation trong Named Entity Recognition trên văn bản nhiễu

**Character representation có giúp mô hình NER xử lý thực thể *chưa thấy* (unseen) và *hiếm* (rare) tốt hơn không?**

Nghiên cứu thực nghiệm trên benchmark **WNUT-17 Emerging Entities**, mọi mô hình huấn luyện từ đầu (không tiền huấn luyện)

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Colab](https://img.shields.io/badge/Google%20Colab-GPU%20T4-F9AB00?logo=googlecolab&logoColor=white)
![Task](https://img.shields.io/badge/Task-Named%20Entity%20Recognition-4B8BBE)
![Dataset](https://img.shields.io/badge/Dataset-WNUT--17-6A5ACD)

Bài tập lớn học phần **Học sâu (Deep Learning)** · **Nhóm 13 – DHKL17A1HN**<br>
Khoa Khoa học Ứng dụng · Trường Đại học Kinh tế - Kỹ thuật Công nghiệp<br>
Giảng viên hướng dẫn: ThS. Trần Quốc Hưng

[Báo cáo (PDF)](BaoCao_BTL_NER_WNUT17_NHOM_13.pdf) · [Notebook](BTL_NER_WNUT17_FINAL.ipynb) · [Kết quả thực nghiệm](btl_ner_backup/outputs_standard/results) · [Biểu đồ](btl_ner_backup/outputs_standard/figures)

</div>

---

> **Tóm tắt kết quả.** Thêm nhánh ký tự (char-CNN) vào BiLSTM-CRF chỉ dùng từ (**M1 so với B3**) tăng F1 mức thực thể **+10,06 điểm trên Dev** và **+8,95 điểm trên Test**. Mức tăng tập trung ở thực thể có mọi token nằm ngoài từ vựng Train (**+21,98 điểm** trên Dev). Lợi ích này không do mô hình lớn hơn: đối chứng khớp số tham số B3pm cho chênh lệch gần như cũ. **Với thực thể hiếm, bằng chứng chưa đủ để kết luận.** So với đặc trưng chính tả thủ công (B4), lợi thế của nhánh ký tự nhỏ và không lặp lại trên Test (+3,10 trên Dev, +1,13 không có ý nghĩa trên Test).

## Mục lục

1. [Tổng quan](#overview)
2. [Mục tiêu và giả thuyết](#objectives)
3. [Dữ liệu](#dataset)
4. [Phương pháp](#methodology)
5. [Thiết kế thực nghiệm](#design)
6. [Kết quả thực nghiệm](#results)
7. [Phân tích lỗi](#errors)
8. [Kết luận và hạn chế](#conclusion)
9. [Cấu trúc repository](#structure)
10. [Cài đặt và sử dụng](#usage)
11. [Công nghệ sử dụng](#tech)
12. [Nhóm thực hiện](#team)
13. [Tài liệu tham khảo](#references)

---

<a id="overview"></a>
## 1. Tổng quan

**Named Entity Recognition (NER)** xác định các đoạn trong câu chỉ một thực thể có tên và gán loại cho đoạn đó. WNUT-17 có sáu loại: `person`, `location`, `corporation`, `group`, `creative-work`, `product`.

**Văn bản mạng xã hội khó hơn văn bản chuẩn vì nhiều lý do:**
- Chữ hoa và chữ thường dùng tùy tiện, nhiều lỗi chính tả, từ viết tắt, ký tự kéo dài, emoji.
- Phần lớn thực thể là tên mới nổi, chưa từng xuất hiện trong dữ liệu huấn luyện.

**Giới hạn của biểu diễn mức từ.** Mô hình chỉ dùng embedding từ ánh xạ mọi từ ngoài từ vựng về cùng một vector `<UNK>`. Vì vậy mô hình gần như không phân biệt được các thực thể chưa thấy với nhau. Trên tập Dev của dự án, **96,29% lượt thực thể có surface form chưa thấy trong Train** và **56,00% token thuộc thực thể là OOV**.

**Biểu diễn mức ký tự** xây vector cho từng từ từ chuỗi ký tự của nó, như tiền tố, hậu tố, kiểu chữ hoa và các mẫu chữ. Nhờ vậy mô hình vẫn có thông tin về một từ chưa từng gặp. Dự án kiểm chứng lợi ích này bằng một thiết kế đối chứng có kiểm soát, thay vì chỉ so sánh một con số F1.

<a id="objectives"></a>
## 2. Mục tiêu và giả thuyết

**Câu hỏi nghiên cứu (Q1):** *Character representation có giúp mô hình xử lý unseen và rare entity tốt hơn không?*

**Mục tiêu**
1. Xây dựng ít nhất hai baseline và các đối chứng có kiểm soát để so sánh công bằng với mô hình có nhánh ký tự.
2. Trả lời Q1 bằng bằng chứng thực nghiệm, kể cả khi kết quả không ủng hộ giả thuyết.
3. Thực hiện ablation study để xác định đóng góp của từng thành phần.
4. Phân tích lỗi trên mẫu dự đoán sai, gán nguyên nhân và rút ra kết luận.

**Năm giả thuyết đặt trước khi xem kết quả** (kết luận ở [mục 8](#conclusion)):

| Mã | Giả thuyết |
|---|---|
| H1 | Nhánh ký tự giúp nhiều nhất ở thực thể có từ OOV |
| H2 | Nhánh ký tự giúp loại có tín hiệu chính tả (`person`, `location`) nhiều hơn loại cần ngữ cảnh |
| H3 | Nhánh ký tự giúp nhiều hơn khi dữ liệu huấn luyện ít |
| H4 | Nhánh ký tự giúp mô hình bền hơn khi có nhiễu ký tự hoặc đổi chữ hoa – thường |
| H5 | Nhánh ký tự hơn (hay chỉ ngang) đặc trưng chính tả thủ công |

**Phạm vi và ràng buộc**
- Chỉ dùng tiếng Anh trên WNUT-17, với các mô hình dựa trên BiLSTM, CRF và bộ mã hóa ký tự.
- **Không dùng tiền huấn luyện:** không GloVe, fastText, BERT hay char-LM. Mọi embedding khởi tạo ngẫu nhiên và học cùng mô hình.
- Vai trò các tập dữ liệu:
  - **Train** chỉ dùng để học.
  - **Dev** dùng để chọn mô hình và cho mọi phân tích.
  - **Test** chỉ được đọc **một lần** sau khi đóng băng mô hình, có khóa tệp chống chạy lại.

<a id="dataset"></a>
## 3. Dữ liệu

**WNUT-17 Emerging Entities** [2] là bộ dữ liệu của shared task W-NUT 2017 về nhận dạng thực thể mới nổi trên văn bản do người dùng tạo. Dữ liệu được lưu dạng CSV trong `data/wnut17_csv/`, mỗi tập có hai tệp: theo token (`*_tokens.csv`: `sentence_id, token_id, token, tag, tag_id`) và theo câu (`*_sentences.csv`). Nhãn theo lược đồ IOB2.

| Chỉ số | Train | Dev | Test |
|---|---:|---:|---:|
| Số câu | 3.394 | 1.009 | 1.287 |
| Số token | 62.730 | 15.733 | 23.394 |
| Số thực thể | 1.975 | 836 | 1.079 |
| Nguồn văn bản | Twitter | YouTube | Twitter, Reddit, StackExchange, YouTube |
| Thực thể có surface form chưa thấy trong Train | – | 96,29% | 97,8% (1.055) |
| Tỉ lệ token thực thể viết thường | 11,58% | 28,40% | – |

<sub>Số liệu lấy từ Bảng 3 và mục 5.5.2 của báo cáo, khớp với các tệp CSV trong `data/`. Dấu "–" nghĩa là báo cáo không tính chỉ số này cho tập đó.</sub>

**Những đặc điểm làm bài toán khó**
- **Thực thể chưa thấy chiếm áp đảo.** Dev chỉ có 31 thực thể "đã thấy" trong Train, nên không đủ để đo nhóm *rare* trực tiếp trên Dev.
- **Train và Dev khác miền.**
  - Train (Twitter) có nhiều `@mention`, URL, hashtag nguyên vẹn; Dev (YouTube) gần như không có.
  - Tỉ lệ token thực thể viết thường ở Dev (28,40%) cao gấp khoảng 2,5 lần ở Train (11,58%).
- **Lớp thưa:** `corporation`, `group`, `creative-work`, `product` có ít mẫu; Dev lại thiên về `person` (470/836).

<p align="center">
  <img src="btl_ner_backup/outputs_standard/figures/eda_overview.png" width="88%" alt="Số thực thể ở Dev theo loại và trạng thái OOV">
  <br><em>Số thực thể ở Dev theo loại và theo trạng thái OOV (all-OOV / partial-OOV / in-vocab).</em>
</p>

> Các tệp CSV là bản chuyển đổi của WNUT-17 mà nhóm dùng trong notebook. Báo cáo và notebook chưa ghi lại nơi tải bản CSV này cũng như giấy phép đi kèm *(thông tin cần bổ sung)*.

<a id="methodology"></a>
## 4. Phương pháp

```mermaid
flowchart LR
    A["WNUT-17 CSV<br/>Train / Dev / Test"] --> B["EDA và<br/>34 kiểm tra toàn vẹn"]
    B --> C["Tiền xử lý<br/>vocab chỉ từ Train"]
    C --> D["Huấn luyện 10 mô hình<br/>5 seed, HPO chung"]
    D --> E["Phân tích trên Dev<br/>ablation, E2–E7"]
    E --> F["Phân tích lỗi<br/>và vòng sửa lỗi"]
    F --> G["Đóng băng mô hình<br/>SHA-256"]
    G --> H["Đánh giá Test<br/>đúng một lần"]
```

**Tiền xử lý** (luật cố định, không dùng dữ liệu ngoài)
- **Chuẩn hóa từ:** URL → `<URL>`, `@user` → `<USER>`, emoji → `<EMOJI>`, chữ số → `0`, viết thường.
- **Từ vựng:** từ, ký tự và shape **chỉ dựng từ Train**. Token lạ thành `<UNK>`, ký tự lạ thành `<UNK_CHAR>`. Mỗi token đưa vào nhánh ký tự tối đa 20 ký tự.
- **Đặc trưng thủ công** (chỉ dùng cho B4, Mstar): casing (8 lớp) và word shape rút gọn.

**Kiến trúc chung `NERModel`.** Một lớp duy nhất có công tắc bật/tắt từng thành phần, nên mọi đối chứng và ablation chạy trên cùng mã nguồn:

```mermaid
flowchart LR
    T["Token"] --> W["Embedding từ<br/>(khởi tạo ngẫu nhiên)"]
    T --> CH["Nhánh ký tự<br/>char-CNN kernel 2,3,4 + highway<br/>hoặc char-BiLSTM"]
    T --> S["Casing + shape<br/>(thủ công)"]
    W --> CAT["Ghép nối ⊕ + dropout"]
    CH --> CAT
    S --> CAT
    CAT --> L["BiLSTM"] --> O["Linear"] --> CRF["CRF tự cài<br/>(hoặc softmax)"]
```

- **CRF** cài đặt trong notebook: thuật toán forward, giải mã Viterbi theo batch, ràng buộc chuyển nhãn hợp lệ cho IOB2/BIOES.
- **Word dropout** thay từ bằng `<UNK>` khi huấn luyện, để mô hình học cách xử lý từ lạ.
- **Char dropout** thay ký tự bằng `<UNK_CHAR>`.

**Huấn luyện từ đầu**
- Tối ưu bằng AdamW (lr 2·10⁻³, weight decay 10⁻⁶), learning rate giảm theo cosine, gradient clipping 5.
- Tối đa 25 epoch, dừng sớm theo F1 trên Dev.
- Mỗi mô hình neural chạy **5 seed** và báo cáo trung bình ± độ lệch chuẩn.
- Tăng cường dữ liệu chỉ áp dụng trên Train: hoán đổi thực thể cùng loại, hạ chữ thường cả câu, nhiễu ký tự.

**Đánh giá**
- **Độ đo chính:** F1 mức thực thể (micro-average, đúng cả biên lẫn loại, kiểu conlleval). Độ đo phụ: surface-form F1 và macro-F1.
- **So sánh hai mô hình:** paired bootstrap theo câu (2.000 lần lấy mẫu) cho khoảng tin cậy 95% và p-value, hiệu chỉnh đa so sánh **Holm–Bonferroni**. Kiểm định Welch ở mức seed dùng để đối chiếu.
- **Phân tầng** theo trạng thái OOV, loại thực thể, kiểu viết hoa, độ dài và đã thấy/chưa thấy.

<a id="design"></a>
## 5. Thiết kế thực nghiệm

**Danh mục mô hình.** Cặp so sánh chính là **B3 → M1**: cùng kiến trúc, chỉ khác nhánh ký tự. Các mô hình còn lại dùng để loại trừ những cách giải thích khác.

| Mô hình | Cấu tạo | Vai trò trong lập luận | Số tham số |
|---|---|---|---:|
| **B1** | CRF (sklearn-crfsuite), đặc trưng thủ công gồm tiền/hậu tố 1–4 ký tự, shape, cửa sổ ±2 | Baseline không neural | – |
| **B2** | Embedding từ + BiLSTM + softmax | Baseline neural đơn giản nhất | 1.711.553 |
| **B3** | Embedding từ + BiLSTM + CRF | **Đối chứng chính**: không có nhánh ký tự | 1.711.748 |
| **B3pm** | B3 với kích thước ẩn 296 | Khớp số tham số với M1, loại trừ yếu tố "mô hình to hơn" | 1.922.068 |
| **B4** | B3 + casing/shape thủ công | So nhánh ký tự với đặc trưng chính tả thủ công | 1.767.604 |
| **M0** | Chỉ char-CNN, không embedding từ | Nhánh ký tự đứng một mình | 745.163 |
| **M1** | B3 + char-CNN (highway) | **Mô hình ký tự chính** của Q1 (chốt trước) | 1.921.663 |
| **M2** | B3 + char-BiLSTM | Biến thể bộ mã hóa ký tự | 1.949.723 |
| **Mstar** | M1 + casing/shape + tăng cường dữ liệu | Mô hình đầy đủ, dùng cho ablation | 1.977.519 |
| **Mstar_fix** | Mstar sửa theo phân tích lỗi và ablation | Mô hình cuối; **không** dùng làm bằng chứng cho Q1 | 1.984.155 |

**So sánh công bằng.** Bốn họ B3, B4, M1, Mstar được tối ưu siêu tham số trên **cùng không gian tìm kiếm**, **cùng ngân sách** (6 trial, chạy lại 2 cấu hình tốt nhất với 5 seed) và **cùng các bộ siêu tham số được rút ngẫu nhiên** (common random numbers). B2, M0, M2 kế thừa siêu tham số của họ gần nhất.

**Các thí nghiệm** (toàn bộ trên Dev, trừ bước đánh giá cuối):

| Mã | Câu hỏi | Cách làm |
|---|---|---|
| E1 | Kết quả tổng thể | 10 mô hình, 5 seed |
| Ablation | Thành phần nào thực sự đóng góp? | Bỏ từng thành phần khỏi Mstar và **huấn luyện lại** (3 seed) |
| E2 | Nhánh ký tự giúp ở đâu? | Phân tầng theo OOV, loại thực thể, kiểu viết hoa |
| E3 | Có bền với nhiễu không? | Thay thực thể bằng thực thể chưa thấy, đổi hoa/thường, nhiễu ký tự |
| E4 | Có phụ thuộc lượng dữ liệu không? | Learning curve 25–100% Train, hai thiết kế |
| E4b | Unseen, rare, seen | Kiểm định chéo theo nhóm trong Train (3 fold × 2 seed) |
| E5 | Cơ chế | Tắt nhánh ký tự lúc suy luận, n-gram của bộ lọc CNN, PCA/t-SNE |
| E6 | Có phải chỉ do "dám dự đoán nhiều hơn"? | So sánh ở cùng điểm vận hành (cross-fit) |
| E7 | Có phụ thuộc tăng cường dữ liệu không? | Huấn luyện lại B3, B4, M1 không tăng cường |

**Đo thực thể unseen và rare**
- **Unseen:** (i) theo trạng thái OOV của token: `all-OOV`, `partial-OOV`, `in-vocab`; (ii) theo surface form chưa xuất hiện trong Train.
- **Rare:** surface form xuất hiện đúng một lần. Dev quá ít thực thể loại này nên nhóm đo bằng **kiểm định chéo theo nhóm trong Train**: cùng surface form luôn nằm cùng một fold.

<a id="results"></a>
## 6. Kết quả thực nghiệm

### 6.1 Kết quả tổng thể (E1 và Test)

F1 mức thực thể (%), trung bình ± độ lệch chuẩn qua 5 seed. B1 tất định nên chỉ có một lần chạy.

| Mô hình | Precision (Dev) | Recall (Dev) | **F1 Dev** | **F1 Test** |
|---|---:|---:|---:|---:|
| B1 | 62,43 | 14,11 | 23,02 | 14,19 |
| B2 | 46,15 ± 0,96 | 10,62 ± 0,52 | 17,26 ± 0,66 | 9,45 ± 0,85 |
| B3 | 53,09 ± 1,23 | 10,81 ± 0,58 | 17,96 ± 0,87 | 9,73 ± 0,84 |
| B3pm | 54,74 ± 2,37 | 11,15 ± 0,42 | 18,52 ± 0,67 | 10,00 ± 0,44 |
| B4 | 53,60 ± 2,43 | 16,24 ± 1,23 | 24,92 ± 1,67 | 17,56 ± 1,14 |
| M0 | 46,92 ± 1,19 | 12,34 ± 0,50 | 19,54 ± 0,54 | 13,23 ± 0,42 |
| M1 | 52,28 ± 3,67 | 19,16 ± 0,29 | 28,02 ± 0,59 | 18,68 ± 0,56 |
| M2 | 52,62 ± 2,15 | 19,86 ± 1,10 | 28,81 ± 1,13 | 20,00 ± 0,54 |
| Mstar | 53,79 ± 1,85 | 21,32 ± 0,83 | 30,51 ± 0,72 | 20,77 ± 0,39 |
| **Mstar_fix** | 54,35 ± 2,35 | 22,73 ± 1,63 | **32,01 ± 1,61** | **22,00 ± 0,97** |

<sub>Nguồn: `results/E1_dev_main.csv`; Bảng 34 và Bảng 35 của báo cáo (số Test lấy từ output notebook mục 5.8).</sub>

- **Nhánh ký tự cải thiện recall, không cải thiện precision.** Các mô hình có embedding từ và CRF đều có precision khoảng 52–55%. Recall tăng từ khoảng 11% (B3) lên 19–21% (M1, M2, Mstar).
- **Từ Dev sang Test, F1 giảm 6,3–10,0 điểm ở mọi mô hình**, do Test khác miền và điểm Dev lạc quan. Thứ hạng giữa các mô hình vẫn giữ nguyên.
- **F1 tuyệt đối thấp** vì toàn bộ mô hình được huấn luyện từ đầu, không dùng tiền huấn luyện. Dự án không so trực tiếp với các hệ thống có dùng tiền huấn luyện.

<p align="center">
  <img src="btl_ner_backup/outputs_standard/figures/E1_main.png" width="92%" alt="F1, precision và recall của các mô hình trên Dev">
  <br><em>Hình: (a) F1 mức thực thể trên Dev và (b) precision/recall, trung bình ± độ lệch chuẩn qua 5 seed.</em>
</p>

### 6.2 Bằng chứng chính cho Q1

Chênh lệch F1 (điểm), paired bootstrap theo câu, CI95 trong ngoặc vuông. p_Holm của bốn phép kiểm định chính bằng 0,004 ở cả hai tập, trừ M1 − B4 trên Test (0,083).

| So sánh | Dev | Test | Đọc kết quả |
|---|---|---|---|
| **M1 − B3** (thêm nhánh ký tự) | **+10,06** [+7,32; +12,90] | **+8,95** [+6,96; +10,98] | Lặp lại trên Test |
| M1 − B3pm (khớp số tham số) | +9,50 [+6,70; +12,41] | +8,68 [+6,70; +10,78] | Không do mô hình to hơn |
| **M1 − B3, thực thể all-OOV** | **+21,98** [+17,72; +26,35] | **+14,00** [+11,31; +16,57] | Lợi ích tập trung ở OOV |
| M1 − B4 (so với đặc trưng thủ công) | +3,10 [+1,15; +5,08] | +1,13 [−0,16; +2,43] | **Không lặp lại** trên Test |
| M1 − B4, thực thể all-OOV | +8,14 [+5,02; +11,26] | +4,17 [+2,31; +5,98] | Lặp lại, nhỏ hơn |
| M1 − B1 (CRF thủ công) | +5,00 [+1,88; +8,16] | +4,50 [+1,84; +7,00] | Lặp lại |
| M1 − B3 khi không tăng cường dữ liệu (E7) | +9,23 [+6,16; +12,58] | – | Không do tăng cường |
| M1 − B3 ở cùng điểm vận hành (E6) | +13,42 [+10,54; +16,41] | – | Không do "dám dự đoán nhiều hơn" |

### 6.3 Unseen và rare entity

**Theo trạng thái OOV (Dev, F1 %, 5 seed).** B3 gần như không nhận ra thực thể all-OOV vì mọi từ lạ đều thành `<UNK>`.

| Mô hình | all-OOV (n = 468) | partial-OOV (n = 147) | in-vocab (n = 221) |
|---|---:|---:|---:|
| B3 | 0,1 ± 0,2 | 13,0 ± 1,3 | 42,4 ± 1,9 |
| B4 | 13,9 ± 2,2 | 19,5 ± 1,3 | 43,2 ± 1,8 |
| M0 | 22,2 ± 0,6 | 19,0 ± 1,7 | 13,9 ± 1,3 |
| M1 | 22,1 ± 1,2 | 22,1 ± 3,4 | 40,5 ± 1,5 |
| Mstar | **25,7 ± 2,7** | 23,2 ± 1,8 | 42,2 ± 1,9 |

<p align="center">
  <img src="btl_ner_backup/outputs_standard/figures/E2_oov.png" width="80%" alt="F1 và recall theo trạng thái OOV">
  <br><em>Hình: F1 (a) và recall (b) theo trạng thái OOV của thực thể trên Dev.</em>
</p>

**Chưa thấy, hiếm, đã thấy** (kiểm định chéo theo nhóm trong Train, 3 fold × 2 seed, F1 %). Bảng này chỉ có độ lệch chuẩn, không có khoảng tin cậy.

| Nhóm (số thực thể) | B3 | B4 | M1 | M1 − B3 | M1 − B4 |
|---|---:|---:|---:|---:|---:|
| Chưa thấy (1.720) | 12,9 ± 0,7 | 21,8 ± 1,1 | 24,6 ± 0,7 | **+11,7** | +2,8 |
| Hiếm, 1 lần (126) | 51,0 ± 3,6 | 58,3 ± 2,6 | 55,3 ± 2,2 | +4,3 | **−3,0** |
| Đã thấy, ≥ 2 lần (129) | 71,4 ± 4,2 | 73,5 ± 1,1 | 74,0 ± 0,5 | +2,6 | +0,5 |

### 6.4 Ablation study

Bỏ từng thành phần khỏi Mstar và **huấn luyện lại** (Dev, 3 seed). ΔF1 so với Mstar đầy đủ (30,67 ± 0,76), p hiệu chỉnh Holm.

| Cấu hình | F1 | ΔF1 | CI95 | p_Holm |
|---|---:|---:|---|---:|
| **−char** (bỏ nhánh ký tự) | 24,54 ± 2,19 | **−6,13** | [−8,49; −3,83] | 0,009 |
| −CRF (dùng softmax) | 26,45 ± 0,98 | −4,22 | [−5,95; −2,46] | 0,009 |
| −shape và casing | 28,34 ± 0,18 | −2,33 | [−3,82; −0,80] | 0,035 |
| −word dropout | 28,65 ± 2,52 | −2,02 | [−3,83; −0,13] | 0,140 |
| −char dropout | 30,65 ± 1,93 | −0,02 | [−1,43; +1,36] | 1,000 |
| char-BiLSTM thay CNN | 31,08 ± 0,87 | +0,41 | [−1,18; +1,96] | 1,000 |
| −chuẩn hóa văn bản | 31,66 ± 0,62 | +0,98 | [−0,30; +2,30] | 0,387 |
| BIOES thay IOB2 | 32,90 ± 0,56 | +2,23 | [+0,85; +3,57] | 0,024 |
| −tăng cường dữ liệu | 33,26 ± 0,44 | +2,59 | [+1,15; +4,21] | 0,014 |

Đọc bảng ablation:
- **Nhánh ký tự là thành phần quan trọng nhất:** bỏ đi làm F1 giảm 6,13 điểm.
- **Mức giảm nhỏ hơn chênh lệch B3 → M1 (khoảng 10 điểm),** vì casing/shape thủ công trong Mstar thay thế được một phần thông tin chính tả.
- **Bỏ tăng cường dữ liệu và dùng BIOES lại cho kết quả *tốt hơn*,** tức cấu hình Mstar chưa tối ưu. Nhóm báo cáo nguyên trạng và dùng E7 để kiểm tra rằng điều này không làm lệch kết luận Q1.
- **Bỏ chuẩn hóa văn bản không đo được tác dụng,** vì Dev gần như không chứa `@mention` hay URL nguyên vẹn.

### 6.5 Các thí nghiệm bổ trợ

Chi tiết trong Chương 4 của báo cáo.

- **E3 – độ bền.** Với nhiễu ký tự trong thực thể, B3 mất 8,1 điểm F1, còn M1 và B4 cùng mất 6,2 điểm: nhánh ký tự bền hơn B3 nhưng không bền hơn B4. Khi hạ chữ thường thực thể, M1 mất 12,1 điểm, nhiều hơn B4 (10,0 điểm).
- **E4 – learning curve.** Hai thiết kế cho xu hướng ngược nhau về chênh lệch M1 − B3:
  - Cùng số bước cập nhật: +13,1 ở 25% dữ liệu giảm còn +9,5 ở 100%.
  - Cùng số epoch: +4,0 tăng lên +9,5.

  Vì vậy chưa kết luận được H3.
- **E5 – cơ chế.** Tắt nhánh ký tự lúc suy luận làm recall all-OOV của M1 giảm từ 13,8% về 0,0%. Các n-gram mà bộ lọc CNN kích hoạt mạnh nhất chủ yếu là mẫu chữ hoa.

<a id="errors"></a>
## 7. Phân tích lỗi

**Bỏ sót là lỗi chính, không phải đoán sai.** Bảng dưới phân loại 836 thực thể chuẩn của Dev, trung bình mỗi seed; dự đoán thừa được đếm riêng.

| Kết quả | B3 | M1 | Mstar |
|---|---:|---:|---:|
| Đúng | 90,4 | 160,2 | 178,2 |
| Bỏ sót | 690,8 | 565,2 | 541,8 |
| Sai biên | 43,6 | 57,2 | 57,4 |
| Sai loại | 11,2 | 53,4 | 58,6 |
| Dự đoán thừa | 25,8 | 39,4 | 38,4 |

- Khoảng 78% lỗi của Mstar là bỏ sót. Nhánh ký tự biến một phần "bỏ sót" thành "đúng", nhưng cũng biến một phần thành "sai biên/sai loại".
- **Nguyên nhân của 100 mẫu lỗi** (Mstar, Dev; một mẫu có thể có nhiều nguyên nhân):

| Nguyên nhân | Số mẫu | Ví dụ |
|---|---:|---|
| Thực thể OOV hoàn toàn | 61 | Ryzen, Isaiah, RANBIR (person); BSB (group) |
| Cần ngữ cảnh / tri thức thế giới | 32 | Resonance of Fate (creative-work); Ps 4 (product) |
| Viết thường | 26 | jazz (group), martin (person) |
| Tên trùng từ thông dụng | 23 | Officer, Tex, jazz |
| Nhãn nhiễu hoặc quy ước mơ hồ | 13 | cùng một từ lúc là thực thể, lúc không |
| OOV một phần | 11 | thực thể nhiều token, một phần đã gặp |
| Sai biên, thực thể dài | 9 | Resonance of Fate ( End of Eternity ) |
| Khác miền Twitter / YouTube | 5 | cách viết đặc trưng của bình luận YouTube |
| Emoji hoặc ký tự lạ | 1 | – |

<sub>Nhãn nguyên nhân do công cụ AI đề xuất, kèm mức tin cậy (32 cao, 58 trung bình, 10 thấp), rồi được nhóm rà soát từng mẫu. Toàn bộ mẫu có trong `results/error_samples_dev_filled.csv` và Phụ lục D của báo cáo.</sub>

**Ví dụ nhánh ký tự giúp và gây hại** (M1 so với B3, Dev):

| Ngữ cảnh (rút gọn) | Thực thể chuẩn | M1 | B3 |
|---|---|---|---|
| … Childish Gambino was on the track … | person: Childish Gambino | đúng | bỏ sót |
| Lena Dunham directed this right ! ? … | person: Lena Dunham | đúng | bỏ sót |
| You are not bad with Takoyaki . Great video ! | không có | thừa *person: Takoyaki* | đúng |
| when are you coming back to korea ? | location: korea | bỏ sót | đúng |

**Nhận xét rút ra**
1. Nút thắt là **recall của thực thể chưa thấy**: 61/100 mẫu là thực thể OOV hoàn toàn.
2. **Hình thức ký tự không đủ khi cần tri thức thế giới:** tựa tác phẩm, tên sản phẩm, tên nhóm nhạc.
3. Khi **mất tín hiệu chữ hoa** (thực thể viết thường, tên trùng từ thông dụng), nhánh ký tự không cứu được.
4. **Nhãn mơ hồ đặt trần cho mọi mô hình,** nên không nên đuổi theo chênh lệch F1 rất nhỏ.

<p align="center">
  <img src="btl_ner_backup/outputs_standard/figures/error_confusion.png" width="85%" alt="Ma trận nhầm loại của B3 và Mstar">
  <br><em>Hình: ma trận nhầm loại của B3 và Mstar trên Dev. Cột cuối là thực thể bị bỏ sót.</em>
</p>

<a id="conclusion"></a>
## 8. Kết luận và hạn chế

**Trả lời Q1**

| Khía cạnh | Kết luận | Bằng chứng |
|---|---|---|
| **Unseen entity** | **Có**: nhánh ký tự giúp rõ rệt | M1 − B3: +10,06 (Dev), +8,95 (Test); all-OOV +21,98 (Dev), +14,00 (Test); lặp lại khi khớp số tham số, ở cùng điểm vận hành và khi không tăng cường dữ liệu |
| **Rare entity** | **Chưa kết luận được** | Hơn B3 (+4,3) nhưng kém B4 (−3,0); chỉ 126 thực thể, 2 seed, không có khoảng tin cậy |
| **So với đặc trưng thủ công** | **Nhỏ và không ổn định** | M1 − B4: +3,10 (Dev, có ý nghĩa) và +1,13 (Test, không có ý nghĩa) |

**Kết luận cho năm giả thuyết (Dev)**

| Giả thuyết | Kết luận |
|---|---|
| H1. Ký tự giúp nhiều nhất ở thực thể OOV | Được ủng hộ |
| H2. Ký tự giúp loại có tín hiệu chính tả | Ủng hộ một phần: chỉ `person` có ý nghĩa sau hiệu chỉnh Holm |
| H3. Ký tự giúp nhiều hơn khi ít dữ liệu | Không kết luận được: hai thiết kế learning curve cho chiều ngược nhau |
| H4. Ký tự bền hơn với nhiễu | Ủng hộ một phần: bền hơn B3, không bền hơn B4 |
| H5. Ký tự hơn đặc trưng thủ công | Hơn trên Dev, nhỏ và sát ngưỡng; không lặp lại trên Test |

**Hạn chế chính**
- **Dev nhỏ và khác miền,** lại vừa dùng để chọn mô hình vừa để báo cáo. Vì vậy số tuyệt đối trên Dev lạc quan khoảng 1,4 điểm; so sánh tương đối đáng tin hơn số tuyệt đối.
- **Bootstrap theo câu coi seed là cố định.** Nhiễu do khởi tạo chỉ được bù bằng 5 seed và kiểm định Welch.
- **Nhóm "rare" được đo gián tiếp với mẫu nhỏ.** Các loại hiếm (`corporation`, `group`, `creative-work`, `product`) có F1 dưới 9 trên Dev ở mọi mô hình.
- **Không dùng tiền huấn luyện theo yêu cầu của đề,** nên không so trực tiếp với kết quả của shared task.

<a id="structure"></a>
## 9. Cấu trúc repository

```text
.
├── README.md
├── BTL_NER_WNUT17_FINAL.ipynb            # Notebook chính: mã nguồn + output của lần chạy nộp bài
├── BaoCao_BTL_NER_WNUT17_NHOM_13.pdf     # Báo cáo bài tập lớn (PDF)
├── BaoCao_BTL_NER_WNUT17_NHOM_13.docx    # Báo cáo (bản Word)
├── data/
│   └── wnut17_csv/                       # WNUT-17: train / validation / test, dạng token và dạng câu
├── btl_ner_backup/
│   └── outputs_standard/                 # Sao lưu đầu ra của lần chạy profile "standard"
│       ├── ckpt/                         # 121 checkpoint .pt (+ .json) và B1_crf.pkl — lưu bằng Git LFS
│       ├── figures/                      # 13 biểu đồ, mỗi hình có bản PNG (200 dpi) và PDF
│       └── results/                      # Bảng kết quả: E1–E7, ablation, HPO, phân tích lỗi, kiểm tra toàn vẹn
├── .gitattributes                        # Khai báo Git LFS cho *.pt, *.pkl
└── .gitignore
```

| Tệp kết quả tiêu biểu | Nội dung |
|---|---|
| `results/E1_dev_main.csv` | Kết quả chính trên Dev của 9 mô hình |
| `results/ablation_dev.csv` | Ablation study |
| `results/E2_delta_*.csv`, `results/E2_strata_*.csv` | Phân tầng theo OOV, loại thực thể, kiểu viết hoa, độ dài |
| `results/E4b_cv_table.csv` | Chưa thấy / hiếm / đã thấy (kiểm định chéo theo nhóm) |
| `results/error_samples_dev_filled.csv` | 100 mẫu lỗi kèm nhãn nguyên nhân |
| `results/frozen_registry.json` | Cấu hình và SHA-256 của các checkpoint đã đóng băng |
| `results/audit_pipeline.csv` | Kết quả 34 kiểm tra toàn vẹn dữ liệu và pipeline |

Bảng ánh xạ đầy đủ giữa từng mục của báo cáo, mục của notebook và tệp kết quả nằm ở **Phụ lục C của báo cáo**.

> **Lưu ý.** `results/` hiện chứa kết quả của giai đoạn Dev. Các tệp sinh ra ở bước đánh giá Test (như `test_preds.pkl`, `TEST_LOCK`, `E1b_pairwise_deltaF1.csv`) chưa có trong repository. Số liệu Test nêu ở trên lấy từ output đã lưu của notebook (mục 5.8, 5.8b) và Bảng 35–39 của báo cáo.

<a id="usage"></a>
## 10. Cài đặt và sử dụng

**Môi trường đã dùng cho kết quả nộp:** Google Colab, GPU T4, PyTorch 2.14.1. Notebook không kèm `requirements.txt`; các thư viện cần có được liệt kê ở [mục 11](#tech). Ô cấu hình tự cài `sklearn-crfsuite` nếu thiếu.

**1. Lấy mã nguồn và checkpoint**

```bash
git lfs install
git clone <địa-chỉ-repository-này>
cd <tên-thư-mục-repository>
git lfs pull        # tải các checkpoint .pt và tệp .pkl lưu bằng Git LFS
```

**2. Dữ liệu.** Notebook tự tìm các tệp `*wnut17_<split>_tokens.csv` trong thư mục làm việc, `data/`, `data/wnut17_csv/`, `/content` và một số đường dẫn Google Drive của nhóm. Nếu chạy trên Colab mà không thấy tệp, notebook sẽ mở hộp thoại để tải tệp CSV lên.

**3. Chạy notebook** `BTL_NER_WNUT17_FINAL.ipynb` tuần tự từ trên xuống.

| Biến (ô cấu hình, mục 1.4) | Giá trị | Ý nghĩa |
|---|---|---|
| `PROFILE_DEFAULT` hoặc biến môi trường `NB_PROFILE` | `standard` (mặc định) | 5 seed, cấu hình dùng cho kết quả nộp; khoảng 2,5–3 giờ trên T4 |
| | `fast` | 3 seed, số liệu nháp; khoảng 1 giờ |
| Biến môi trường `NB_MODE` | `smoke` | Chạy thu nhỏ toàn pipeline trong vài phút để kiểm tra lỗi |
| `RESUME` | `True` | Nạp lại checkpoint đã có thay vì huấn luyện lại |
| `RUN_TEST` (ô Test, mục 5.8) | **đặt `False` khi chạy lại** | Test đã được đọc một lần; để `True` sẽ đọc lại tập Test |

**Dùng lại kết quả đã lưu mà không huấn luyện lại.** Đầu ra được ghi vào `outputs_<profile>/`, và ô cấu hình khôi phục thư mục này từ `btl_ner_backup/` trên Google Drive (biến `DRIVE_BACKUP`). Muốn dùng bản sao lưu trong repository, chép `btl_ner_backup/outputs_standard/` thành `outputs_standard/` trong thư mục làm việc, hoặc sửa `DRIVE_BACKUP` trỏ tới `btl_ner_backup/`. Với `RESUME = True`, các lần chạy có checkpoint trùng cấu hình sẽ được nạp lại. Cách dùng này được mô tả theo mã nguồn của notebook, nhóm chưa thử chạy độc lập trên một máy mới.

**Cấu trúc notebook:**
- Chương 1: giao thức và cấu hình.
- Chương 2: dữ liệu, EDA, tiền xử lý, mô hình.
- Chương 3: thiết lập, HPO, E1.
- Chương 4: ablation và E2–E7.
- Chương 5: phân tích lỗi, kết luận, đánh giá Test, hạn chế.
- Ô cuối gom các bảng thành `SUMMARY.md`.

<a id="tech"></a>
## 11. Công nghệ sử dụng

| Nhóm | Công cụ |
|---|---|
| Ngôn ngữ, môi trường | Python 3, Jupyter Notebook, Google Colab (GPU T4) |
| Học sâu | PyTorch: BiLSTM, char-CNN, highway, CRF tự cài đặt |
| Baseline không neural | sklearn-crfsuite (CRFsuite [8]) |
| Xử lý dữ liệu, thống kê | NumPy, pandas, SciPy (`scipy.stats`) |
| Trực quan hóa, giảm chiều | Matplotlib, scikit-learn (t-SNE) |
| Lưu trữ | Git LFS cho checkpoint và tệp `.pkl` |

<a id="team"></a>
## 12. Nhóm thực hiện

**Nhóm 13 – DHKL17A1HN** · Giảng viên hướng dẫn: **ThS. Trần Quốc Hưng**

| Thành viên | Phần phụ trách trong báo cáo |
|---|---|
| Đoàn Viết Duy | Chương 1; Chương 2 (mục 2.1–2.4): dữ liệu, EDA, tiền xử lý |
| Nguyễn Tiến Đạt | Chương 2 (mục 2.5–2.8): cơ sở lý thuyết, kiến trúc, baseline B1; Chương 3 |
| Hoàng Tùng Linh | Chương 4: ablation, E2–E7, kiểm định giả thuyết |
| Nguyễn Văn Nam | Chương 5: phân tích lỗi, đánh giá Test, kết luận; phần chung và định dạng |

<a id="references"></a>
## 13. Tài liệu tham khảo

Trích từ danh mục tài liệu tham khảo của báo cáo (giữ nguyên số thứ tự).

1. Ma, X., Hovy, E. (2016). *End-to-end Sequence Labeling via Bi-directional LSTM-CNNs-CRF.* Proceedings of ACL, 1064–1074.
2. Derczynski, L., Nichols, E., van Erp, M., Limsopatham, N. (2017). *Results of the WNUT2017 Shared Task on Novel and Emerging Entity Recognition.* Proceedings of the 3rd Workshop on Noisy User-generated Text (W-NUT), 140–147.
3. dos Santos, C. N., Zadrozny, B. (2014). *Learning Character-level Representations for Part-of-Speech Tagging.* Proceedings of the 31st International Conference on Machine Learning (ICML), 1818–1826.
4. Lample, G., Ballesteros, M., Subramanian, S., Kawakami, K., Dyer, C. (2016). *Neural Architectures for Named Entity Recognition.* Proceedings of NAACL-HLT, 260–270.
5. Chiu, J. P. C., Nichols, E. (2016). *Named Entity Recognition with Bidirectional LSTM-CNNs.* Transactions of the ACL, 4, 357–370.
6. Tjong Kim Sang, E. F., De Meulder, F. (2003). *Introduction to the CoNLL-2003 Shared Task: Language-Independent Named Entity Recognition.* Proceedings of CoNLL-2003, 142–147.
7. Lafferty, J., McCallum, A., Pereira, F. (2001). *Conditional Random Fields: Probabilistic Models for Segmenting and Labeling Sequence Data.* Proceedings of ICML, 282–289.
8. Okazaki, N. (2007). *CRFsuite: a fast implementation of Conditional Random Fields (CRFs).* http://www.chokkan.org/software/crfsuite/ (dùng qua sklearn-crfsuite).
9. Huang, Z., Xu, W., Yu, K. (2015). *Bidirectional LSTM-CRF Models for Sequence Tagging.* arXiv:1508.01991.
10. Hochreiter, S., Schmidhuber, J. (1997). *Long Short-Term Memory.* Neural Computation, 9(8), 1735–1780.
11. Kim, Y., Jernite, Y., Sontag, D., Rush, A. M. (2016). *Character-Aware Neural Language Models.* Proceedings of AAAI, 2741–2749.
12. Srivastava, R. K., Greff, K., Schmidhuber, J. (2015). *Highway Networks.* arXiv:1505.00387.
13. Aguilar, G., Maharjan, S., López-Monroy, A. P., Solorio, T. (2017). *A Multi-task Approach for Named Entity Recognition in Social Media Data.* Proceedings of W-NUT 2017, 148–153.
14. Augenstein, I., Derczynski, L., Bontcheva, K. (2017). *Generalisation in named entity recognition: A quantitative analysis.* Computer Speech & Language, 44, 61–83.
15. Berg-Kirkpatrick, T., Burkett, D., Klein, D. (2012). *An Empirical Investigation of Statistical Significance in NLP.* Proceedings of EMNLP-CoNLL, 995–1005.
16. Efron, B., Tibshirani, R. J. (1993). *An Introduction to the Bootstrap.* Chapman & Hall.
17. Holm, S. (1979). *A simple sequentially rejective multiple test procedure.* Scandinavian Journal of Statistics, 6(2), 65–70.
18. Bergstra, J., Bengio, Y. (2012). *Random Search for Hyper-Parameter Optimization.* Journal of Machine Learning Research, 13, 281–305.

---

<div align="center"><sub>Bài tập lớn học phần Học sâu · Nhóm 13 – DHKL17A1HN · Trường Đại học Kinh tế - Kỹ thuật Công nghiệp · 2026</sub></div>
