# VI.4. Chọn tham số λ, δ bằng dữ liệu giả lập

Tài liệu này là phần **TV4**. Nó gồm ba phần:

- **Phần A** là nội dung Mục VI.4 để dán vào notebook.
- **Phần B** là bàn giao cho TV3 và TV5.
- **Phần C** là các giới hạn cần ghi trong báo cáo.

Ký hiệu dùng chung với [README](../README.md) (Mục VI.1–2) và [VI.3](VI3_thuat_toan_toi_uu.md). Code nằm ở `simulation/simulate.py`, kết quả ở `simulation/out/`. Mọi con số dưới đây là của bộ đề `20260084` (MSSV đại diện 2670383, n = 32).

Kết quả chọn:

```
λ = 0,4217        δ = 0,75·σ̂ = 0,8592
```

---

## Phần A — Nội dung Mục VI.4

### 1. Vì sao phải giả lập

Đề chấm bằng RMSE so với x_true ẩn, nên không thể chọn λ, δ trực tiếp trên y thật. Nhóm tự sinh các cặp (x, y) trên đúng đồ thị của bộ đề, chọn tham số cho RMSE giả lập nhỏ nhất, rồi báo cáo RMSE trên một bộ dữ liệu khác với bộ đã dùng để chọn.

### 2. Ước lượng mức nhiễu

Với mỗi cạnh (i,j), hiệu yᵢ − yⱼ gồm hiệu tín hiệu và hiệu hai nhiễu độc lập. Nhóm dùng

```
σ̂ = 1,4826 · MAD{ yᵢ − yⱼ : (i,j) ∈ E } / √2 = 1,1456
```

σ̂ **lệch cao** so với σ thật vì x_true không phẳng trên các cạnh. Nó chỉ được dùng làm đơn vị đo cho δ và làm tâm của khoảng rút σ ở mục 4.

### 3. Sinh tín hiệu

Ba kiểu tín hiệu, mỗi kiểu được chuẩn hóa rồi đặt lại tâm và biên độ:

| Kiểu | Cách sinh | Mục đích |
| --- | --- | --- |
| `heat` | Nhiễu trắng lọc thông thấp qua heat kernel của L | Tín hiệu trơn theo đồ thị |
| `spatial` | Mặt phẳng nghiêng cộng một gợn sóng theo tọa độ 2D của đỉnh | Tín hiệu trơn theo vị trí, không dựa vào L |
| `piecewise` | 2–3 vùng mức khác nhau, cắt theo vector Fiedler | Có bước nhảy, là trường hợp khó cho làm mượt |

Quan sát là y = x + ε với εᵢ ~ N(0, σ²), cộng thêm k outlier có độ lớn sσ và dấu ngẫu nhiên.

### 4. Chỉ giữ case giống y thật

Một bank sinh tùy ý dễ nhiễu hơn hẳn y thật và làm lệch tham số. Nhóm rút ngẫu nhiên rồi **chỉ giữ** case mà cả bốn thống kê của y giả lập đều cách y thật không quá |log(tỉ số)| ≤ 0,2:

- độ lệch chuẩn,
- MAD,
- σ̂ trên cạnh,
- độ gồ ghề yᵀLy/n.

Khoảng rút:

| Đại lượng | Khoảng |
| --- | --- |
| σ | U(0,4; 1,3)·σ̂ |
| Biên độ tín hiệu | U(0,5; 1,3)·MAD(y) |
| Số outlier k | đều trên {0, 1, 2, 3} |
| Độ lớn outlier s | U(2,5; 10) |

Chỉ 1,9% số lần rút được giữ. Các case được giữ có:

| | Tứ phân vị 25% | Trung vị | 75% |
| --- | --- | --- | --- |
| σ | 0,746 | 0,876 | 1,041 |
| Biên độ tín hiệu | 1,230 | 1,429 | 1,594 |

Tỉ lệ theo số outlier là 66% (không có), 23% (một), 8% (hai), 2% (ba). Như vậy dữ liệu khớp y thật chủ yếu là nhiễu thường với σ ≈ 0,88, ít outlier.

### 5. Ba bank, ba seed

| Bank | Seed | Số case | Dùng để |
| --- | --- | --- | --- |
| Chọn tham số | 2026 | 288 | Tính RMSE trên lưới λ × δ |
| Báo cáo | 2027 | 144 | Báo cáo RMSE, không tham gia chọn tham số |
| Thử độ bền | 2028 | 144 | Phân xử giữa các cặp ngang nhau, và đo khi có outlier lớn |

Bank thử độ bền là lưới cố định: kiểu tín hiệu × mức nhiễu (0,7; 1,0; 1,3) lần σ trung vị × số outlier 0–3 với độ lớn 4–10σ, mỗi tổ hợp 4 case. Nó không yêu cầu khớp y thật.

### 6. Lưới và quy tắc chọn

- λ: 41 điểm cách đều theo log từ 10⁻³ đến 10².
- δ/σ̂ ∈ {0,25; 0,5; 0,75; 1; 1,25; 1,5; 2; 2,5; 3}.

Quy tắc: lấy các cặp có RMSE trung bình trên bank chọn tham số **trong vòng 1%** của mức tốt nhất, rồi chọn cặp có RMSE nhỏ nhất trên bank thử độ bền. Chênh lệch dưới 1% nhỏ hơn sai số do lấy mẫu, nên dùng độ bền với outlier lớn để phân xử.

### 7. Bảng tuning

RMSE trung bình của Huber-IRLS trên bank chọn tham số (trích; bảng đầy đủ ở `simulation/out/tuning_table.csv`):

| δ/σ̂ ↓ , λ → | 0,1 | 0,178 | 0,316 | 0,422 | 0,562 | 1 | 3,16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0,25 | 0,6095 | 0,5903 | 0,6477 | 0,6959 | 0,7523 | 0,8842 | 1,1631 |
| 0,5 | 0,6834 | 0,5968 | 0,5759 | 0,5948 | 0,6295 | 0,7305 | 1,0025 |
| 0,75 | 0,7091 | 0,6215 | 0,5692 | **0,5688** | 0,5853 | 0,6616 | 0,9094 |
| 1,0 | 0,7132 | 0,6349 | 0,5749 | 0,5642 | 0,5704 | 0,6272 | 0,8538 |
| 1,5 | 0,7136 | 0,6402 | 0,5843 | 0,5699 | 0,5684 | 0,6050 | 0,7997 |
| 2,0 | 0,7136 | 0,6403 | 0,5858 | 0,5725 | 0,5708 | 0,6032 | 0,7821 |
| 3,0 | 0,7136 | 0,6403 | 0,5858 | 0,5727 | 0,5713 | 0,6037 | 0,7775 |

Sáu cặp nằm trong 1% của mức tốt nhất:

| δ/σ̂ | λ | RMSE bank chọn tham số | RMSE bank thử độ bền |
| --- | --- | --- | --- |
| 0,75 | 0,316 | 0,5692 | 0,6121 |
| **0,75** | **0,422** | **0,5688** | **0,6080** |
| 1,0 | 0,422 | 0,5642 | 0,6104 |
| 1,25 | 0,422 | 0,5670 | 0,6237 |
| 1,25 | 0,562 | 0,5674 | 0,6154 |
| 1,5 | 0,562 | 0,5684 | 0,6252 |

Cặp tốt nhất tuyệt đối là (λ, δ) = (0,422; 1,0σ̂) với RMSE 0,5642. Cặp được chọn kém 0,005 trên bank chọn tham số nhưng tốt hơn trên bank thử độ bền.

Tách theo kiểu tín hiệu, λ tốt nhất là 0,422 (`heat`), 0,316 (`spatial`), 0,422 (`piecewise`), nên lựa chọn không phụ thuộc mạnh vào giả định về dạng tín hiệu. Nghiệm tốt nhất không nằm trên biên của lưới.

### 8. Kết quả trên bank báo cáo

| Phương pháp | RMSE bank báo cáo | `heat` | `spatial` | `piecewise` | RMSE bank thử độ bền | — không outlier | — có outlier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| y thô | 0,9371 ± 0,1515 | 0,9379 | 0,9545 | 0,9187 | 1,5505 | 0,8534 | 1,7828 |
| Trung bình láng giềng | **0,5292** ± 0,1410 | 0,4906 | 0,5324 | 0,5645 | 0,7640 | 0,4874 | 0,8562 |
| Trung vị láng giềng | 0,5689 ± 0,1362 | 0,5151 | 0,5858 | 0,6059 | 0,6554 | 0,5676 | 0,6846 |
| L2 (λ=0,562) | 0,5536 ± 0,1251 | 0,5567 | 0,5506 | 0,5535 | 0,7868 | 0,5012 | 0,8820 |
| Huber-IRLS (λ=0,422, δ=0,75σ̂) | 0,5455 ± 0,1260 | 0,5373 | 0,5434 | 0,5557 | **0,6080** | 0,5187 | **0,6378** |

Số sau dấu ± là độ lệch chuẩn giữa các case.

- Huber-IRLS giảm RMSE 42% so với y thô.
- So với L2, Huber-IRLS nhỉnh hơn 1,5% trên bank báo cáo và tốt hơn 23% trên bank thử độ bền.
- **Trung bình láng giềng tốt hơn Huber-IRLS 3% trên bank báo cáo.** Huber-IRLS chỉ thắng rõ khi có outlier lớn.

![RMSE theo λ](../simulation/out/rmse_vs_lambda.png)

### 9. Kiểm tra bộ giải với tham số đã chọn

Theo yêu cầu ở VI.3, mỗi lần giải đều ghi `converged` và số đỉnh có |rᵢ| < δ (cần ít nhất 1 để nghiệm duy nhất).

| | Hội tụ | Số vòng tối đa | Số đỉnh trong ngưỡng δ, ít nhất |
| --- | --- | --- | --- |
| y thật | có | 27 | 26 |
| Bank báo cáo | tất cả | 48 | 22 |
| Bank thử độ bền | tất cả | 53 | 18 |

Trên y thật có 6 đỉnh với |rᵢ| > δ là 1, 4, 10, 15, 23, 31. Không đỉnh nào vượt 3σ̂, nên **không đủ cơ sở để kết luận đó là outlier**.

---

## Phần B — Bàn giao

| File | Nội dung | Dùng bởi |
| --- | --- | --- |
| `simulation/out/chosen_params.json` | λ, δ, σ̂, seed, kết quả kiểm tra bộ giải | TV3, TV5 |
| `simulation/out/tuning_table.csv` | RMSE trên toàn bộ lưới; cột `near_best` và `chosen` đánh dấu các cặp ở mục 7 | báo cáo |
| `simulation/out/rmse_table.csv` | Bảng ở mục 8 | TV5 |
| `simulation/out/rmse_vs_lambda.png` | Đồ thị RMSE theo λ | báo cáo |
| `simulation/out/test_bank_20260084.npz` | Bank báo cáo (seed 2027) | TV5 |
| `simulation/out/stress_bank_20260084.npz` | Bank thử độ bền (seed 2028) | TV5 |

Mỗi file `.npz` có `X` (tín hiệu thật), `Y` (quan sát), `O` (mặt nạ outlier), `sigma`, `scale`, `kind`, `k_out`, `L`, `sigma_hat`, `center`, `seed`.

Chạy lại:

```
python simulation/simulate.py --cases ../public_cases.json --mssv 2670383
```

Script cần `numpy`, `networkx`, `matplotlib`, và dùng bộ giải ở `optimization/huber_laplacian_irls.py`. Kết quả tái lập được vì seed cố định.

---

## Phần C — Giới hạn

- RMSE ở đây là trên dữ liệu giả lập của nhóm, **không phải điểm trên đề thật**. Kết quả phụ thuộc vào ba kiểu tín hiệu và các khoảng rút ở mục 4.
- Khớp bốn thống kê tóm tắt không bảo đảm case giả lập giống y thật ở mọi mặt.
- Mô hình hiện tại không thắng mọi phương pháp so sánh: trung bình láng giềng tốt hơn khoảng 3% khi không có outlier lớn.
- Outlier nhỏ (dưới 3σ̂) không phát hiện được một cách tin cậy bằng phần dư.
- Hướng mở rộng chưa áp dụng: thay phạt xᵀLx bằng xᵀL²x. Một lần thử nhanh ngoài script cho RMSE 0,531 so với 0,569 trên bank chọn tham số; kết quả này dựa vào giả định tín hiệu trơn và chưa được đo trên bank báo cáo hay bank thử độ bền.
