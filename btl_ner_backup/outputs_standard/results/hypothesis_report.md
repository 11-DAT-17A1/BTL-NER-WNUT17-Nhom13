**H1 — char giúp nhiều nhất ở entity OOV: ĐƯỢC ỦNG HỘ.** ΔF1(M1−B3): all-OOV +22.0 [+17.90, +26.47]; partial-OOV +8.9 [+3.54, +14.32]; in-vocab -1.9 [-4.82, +0.86]. Tham chiếu: F1 của B3 ở tầng all-OOV = 0.1, của M1 = 22.1. Cơ chế: B3 ánh xạ từ OOV về <UNK> nên chỉ còn ngữ cảnh để nhận ra entity, trong khi bộ mã hóa ký tự nhìn được hình thức từ.

**H2 — char giúp loại có tín hiệu chính tả (person, location) hơn loại cần ngữ cảnh/tri thức: ĐƯỢC ỦNG HỘ.** ΔF1 trung bình: person/location +12.6 so với creative-work/product/group/corporation +1.0; loại có CI95 dưới > 0: location, person. Số entity Dev: corporation n=34, creative-work n=105, group n=39, location n=74, person n=470, product n=114. Các loại creative-work/product/group/corporation có ít mẫu hơn và tên của chúng thường là từ thông dụng/tựa đề nên hình thức ký tự ít phân biệt.

**H3 — char giúp nhiều hơn khi dữ liệu train ít: BỊ BÁC BỎ (lợi ích TĂNG theo lượng dữ liệu).** ΔF1(M1−B3) theo tỉ lệ Train: 0.25: +4.0, 0.5: +6.9, 0.75: +10.0, 1: +9.5. Giải thích khả dĩ: bộ lọc CNN cần đủ mẫu để học n-gram hữu ích; với dữ liệu quá ít cả hai mô hình đều yếu. (LC dùng 2 seed — xem std trong bảng E4.)

**H4 — char bền hơn với nhiễu ký tự / đổi hoa-thường:** nhiễu ký tự trong entity: M1 -6.2 (F1 còn 21.8) vs B3 -8.1 (còn 9.8) ⇒ char bền hơn; hạ chữ thường entity: M1 -12.1 (còn 15.9) vs B4 -10.0 (còn 14.9) ⇒ char KHÔNG bền hơn đặc trưng thủ công khi mất chữ hoa. (B3 bất biến hoa/thường một cách tầm thường vì nó chuẩn hóa về chữ thường nên không dùng để kết luận về hoa/thường.)

**H5 — char so với đặc trưng chính tả thủ công B4 (casing + shape):** toàn Dev M1−B4 = +3.1 (CI95 [+1.1,+5.1]) ⇒ char HƠN; Mstar−B4 = +5.6 (CI95 [+3.5,+7.7]). Tầng all-OOV: +8.1 [+5.02, +11.34]; in-vocab: -2.7 [-4.99, -0.49]. Phần lớn lợi thế của char đến từ entity OOV; ở entity đã biết, đặc trưng thủ công + embedding từ đã đủ.

**E4b — rare/unseen/seen (CV nhóm trong Train, số epoch cố định):** ΔF1(M1−B3) = unseen: +11.7, rare (1x): +4.3, seen (>=2x): +2.6 (F1 M1: unseen 24.6, rare (1x) 55.3, seen (>=2x) 74.0). Mẫu nhỏ ⇒ chỉ là xu hướng.

**E6 — so sánh ở cùng điểm vận hành:** sau khi hiệu chỉnh ngưỡng (cross-fit) ΔF1(M1−B3) = +13.4 [+10.56, +16.54] (trước hiệu chỉnh +10.1) ⇒ lợi thế của char KHÔNG chỉ do mô hình dự đoán nhiều entity hơn.

**Ablation (bỏ từng thành phần khỏi Mstar):** thành phần QUAN TRỌNG (bỏ đi F1 giảm có ý nghĩa): −char (không char) (-6.1); −CRF (softmax) (-4.2); −shape/casing (-2.4). Không phân biệt được với Mstar (p_Holm ≥ 0.05): char-LSTM thay CNN, −word dropout, −char dropout, −chuẩn hóa văn bản. Bỏ đi lại TỐT HƠN (cấu hình HPO chưa tối ưu): −augmentation (+2.6); BIOES thay IOB2 (+2.2).

**Phân tích lỗi (Mstar):** trong 696 lỗi/seed, bỏ sót chiếm 78%, sai biên 8%, sai loại 8%, dự đoán thừa 6%; precision 57% ≫ recall 21% ⇒ nút thắt là RECALL của entity chưa thấy. Nhóm nguyên nhân phổ biến nhất: entity OOV hoàn toàn (58% lỗi).