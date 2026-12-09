# Road Traffic Fines — gán nhãn độc lập và chạy thực nghiệm

**Bộ chạy vài trăm hồ sơ là `traffic_appeals`**. Từ log của cảnh sát địa phương Ý, chọn mọi hồ sơ có tất cả sự kiện trong 2007–2008 theo `Europe/Rome` và có ít nhất một bước `Insert Date Appeal to Prefecture`. Giữ toàn bộ sự kiện của mỗi hồ sơ theo thứ tự nguồn. Kết quả gồm **322 hồ sơ, 2.062 sự kiện, 10 activity**. Trong đó, 319 hồ sơ có bước chuyển hồ sơ đến tỉnh trưởng và 45 hồ sơ có bước ghi nhận kết quả từ tỉnh trưởng. Tiêu chí chọn bao gồm cả những hồ sơ chưa quan sát được bước chuyển hoặc nhận kết quả.

Tỷ lệ có bước ghi ngày kháng nghị bằng 100% theo thiết kế. Khi phân tích, các tần suất và tỷ lệ vi phạm tính trên nhóm hồ sơ này. Cấu hình `traffic` vẫn dành cho toàn bộ 13.125 hồ sơ nằm trong cùng khoảng thời gian.

Các lệnh PowerShell trong tài liệu chạy từ gốc repo. Trên máy đang dùng, có thể kích hoạt môi trường Python của dự án một lần trong cửa sổ PowerShell.

```powershell
Set-Location -LiteralPath 'C:\Users\hmc\OneDrive - Hoc vien Ky thuat mat ma\RAG\codeANam\ch-m'
& "$env:USERPROFILE\.venvs\nsai-compliance\Scripts\Activate.ps1"
```

## Phạm vi

Corpus gồm toàn bộ khoản trong 10 bản HTML Normattiva tại `data/raw/traffic/sources`. Ngày chụp phiên bản pháp luật là 01/01/2009. File README cạnh thư mục nguồn có URL của từng điều. Mỗi khoản trong `traffic_chunks.json` mang tên file, SHA-256, thời gian hiệu lực hiển thị và nguyên văn tiếng Ý. Parser giải mã thực thể HTML và chuẩn hóa khoảng trắng. Với Luật 689, `p1`, `p2`… là vị trí đoạn hiển thị, dùng để truy vết. Các dấu sửa đổi trong phần nội dung được giữ nguyên. Chú thích cập nhật và thanh điều hướng nằm ngoài nội dung điều.

Log ghi một hồ sơ phạt của cảnh sát địa phương Ý cho mỗi trace. Chỉ lấy trace mà **mọi** sự kiện quan sát được nằm trong 2007–2008 theo `Europe/Rome`. Cùng ngày giữ thứ tự trong XES. Việc quan sát dừng lại chưa xác nhận hồ sơ đã kết thúc. Gamma chỉ ghi tên activity và thuộc tính có trong tập đã lọc. Khi gán nhãn, phân biệt ngày gửi, ngày nhận, ngày ra quyết định và ngày nhập hệ thống. Đối chiếu chủ thể, quyền lựa chọn, điều kiện và ngoại lệ trước khi gán một nghĩa vụ.

Hai cohort dùng chung 8 điều của *Codice della strada* (195, 196, 200–204, 206) và 2 điều của *Legge 689/1981* (17, 27). Đồ thị dựng từ HTML có 53 khoản và 71 cạnh `REFERS_TO`, gồm 35 cạnh có đích trong corpus và 36 cạnh ra ngoài. Ví dụ, Điều 203(2) dẫn đến 203(1) và 203(1-bis). Điều 206(1) dẫn sang Điều 27 Luật 689/1981 có trong corpus và Điều 22 của cùng luật nằm ngoài corpus. Trong cấu hình Y, chỉ đích có văn bản trong corpus mới cung cấp được ngữ cảnh đọc thêm.

Đánh giá thời hạn ngày, tuần, tháng theo lịch Rome, đến hết ngày cuối. Đây là quy ước thực nghiệm. Engine Traffic không tự dời hạn cuối tuần hay ngày lễ của Ý. Đối với đơn vị ngày làm việc, engine dùng tuần thứ Hai–thứ Sáu. Nếu xử lý ngày nghỉ quyết định nhãn, ghi rõ giới hạn trong lý do. Log này không có thuộc tính năm hồ sơ.

## Phiếu và prompt

Dùng [quy ước ghi nhãn](#quy-ước-ghi-nhãn) và giữ nguyên mẫu trả lời trong mỗi phiếu. Với 322 hồ sơ, gửi [từ vựng của nhóm kháng nghị](TRAFFIC_APPEALS_VOCABULARY.md) và lần lượt bốn phiếu [đợt 1](traffic_batches/dot_01.md), [đợt 2](traffic_batches/dot_02.md), [đợt 3](traffic_batches/dot_03.md), [đợt 4](traffic_batches/dot_04.md). Phiếu dùng chung nguyên văn tiếng Ý. Từ vựng cho từng cohort có miền giá trị quan sát riêng.

Chọn ít nhất hai AI thuộc hai công ty khác nhau, ngoài họ mô hình dùng để sinh luật. Mỗi AI, mỗi đợt dùng một cuộc trò chuyện mới, gửi cùng ba file gồm hướng dẫn này, từ vựng Traffic và một phiếu. Ghi lại model, phiên bản, ngày và file trả lời. Giữ người gán nhãn độc lập với ontology nháp và kết quả hệ thống.

```text
Gán nhãn tất cả các khoản theo thứ tự của phiếu. Mỗi khoản trả đúng một dòng mẫu trong một khối code. Giữ nguyên mã, tên trường và dấu phân cách. Dùng Có / Không / Không chắc cho “Quan sát được”, Có / Một phần / Không / — cho “Cần điều tham chiếu”, Cao / TB / Thấp cho độ chắc chắn. Ghi — ở ràng buộc khi không chọn Có.
Chỉ dùng activity, thuộc tính và miền giá trị từ TRAFFIC_APPEALS_VOCABULARY.md. Toàn bộ 322 hồ sơ được chọn vì có bước ghi ngày kháng nghị lên tỉnh trưởng. Giữ nguyên số, đơn vị và điều kiện áp dụng trong luật. Giải thích ngắn bằng căn cứ tiếng Ý, chỉ rõ khoản dẫn chiếu, proxy hoặc dữ kiện thiếu. Phân biệt quyền với nghĩa vụ, ngày phát sinh với ngày nhập, gửi với nhận. Không suy nghĩa vụ từ tần suất trên log hoặc tiêu chí chọn hồ sơ.
```

Gom các đợt thành một file UTF-8 cho mỗi AI. Ví dụ khi đang ở gốc repo và môi trường Python đã kích hoạt:

```powershell
python scripts/compare_cap_labels.py --labels Traffic_appeals_labels/traffic_ai1.txt Traffic_appeals_labels/traffic_ai2.txt --candidates data/review/traffic_item_candidates.json --gamma data/processed/gamma_traffic_appeals.json --out-dir data/review/traffic_appeals_ai_compare
```

Người duyệt kiểm mọi bất đồng trong `DOI_CHIEU.md` và mẫu ngẫu nhiên các khoản đồng thuận, ghi số nhãn đã sửa. Lưu phiếu đã kiểm thành `Traffic_appeals_labels/final.txt`. Dựng bản để đọc, sửa các khoản invalid, rồi chính người duyệt chạy lệnh có tên mình.

```powershell
python scripts/build_cap_gold.py --dataset traffic_appeals --labels Traffic_appeals_labels/final.txt
# Đọc docs/TRAFFIC_APPEALS_GOLD_REVIEW.md trước bước duyệt
python scripts/build_cap_gold.py --dataset traffic_appeals --labels Traffic_appeals_labels/final.txt --approve "<tên người duyệt>"
```

## Dựng lại và kiểm tra

```powershell
$xes = '.\Road_Traffic_Fine_Management_Process.xes\Road_Traffic_Fine_Management_Process.xes'
python scripts/build_traffic_process.py --dataset traffic_appeals --xes $xes
python scripts/build_traffic_legal.py
python scripts/check_kg_metamodel.py --dataset traffic_appeals
python scripts/build_gamma_from_kg.py --dataset traffic_appeals --check
python -m pytest tests/test_traffic.py -q
```

Người duyệt đọc từng `meaning`, `basis`, `confidence` và `legal_terms_it` trong [ontology của 322 hồ sơ](../data/review/traffic_appeals_ontology.json), sửa theo căn cứ. Key là nguyên tên activity. Hoàn tất thì ghi `status = approved`, `approved_by` và ngày `approved_at`. Dựng lại cầu nối mỗi lần sửa ontology.

## Chạy sau khi đã chốt ontology và gold

Ví dụ dưới chọn cùng nhà cung cấp Cerebras và mặc định gpt-oss-120b cho cả sáu cấu hình. Cần cấu hình key tương ứng. Lưu riêng kết quả Traffic.

```powershell
python scripts/build_mapping_graph.py --dataset traffic_appeals
if ($LASTEXITCODE -ne 0) { throw 'Kiểm tra trạng thái và người duyệt ontology' }
python scripts/build_mapping_graph.py --dataset traffic_appeals --check
if ($LASTEXITCODE -ne 0) { throw 'Cầu nối chưa khớp' }
foreach ($cfg in 'X','Y','Y-noVac','R','Z','N') {
    python scripts/run_cap_generation.py --dataset traffic_appeals --provider cerebras --config $cfg
    if ($LASTEXITCODE -ne 0) { throw "Cấu hình $cfg bị gián đoạn" }
}
python scripts/score_cap.py --dataset traffic_appeals
python scripts/run_cap_conformance.py --dataset traffic_appeals --configs X Y Y-noVac R Z N
```

`score_cap.py` đọc `data/review/traffic_appeals_gold_approved.json` và chấm theo **khoản luật**. `run_cap_conformance.py` so phán quyết trên **322 hồ sơ** cho từng ràng buộc thuộc khoản positive của gold. Dự đoán, cache và kết quả ghi vào `results/traffic_appeals/`.

Để tái lập bộ đầy đủ, dùng `--dataset traffic`, từ vựng `TRAFFIC_VOCABULARY.md`, ontology `traffic_ontology.json`, nhãn riêng, `gamma_traffic.json` và thư mục kết quả `results/traffic/`.

## Quy ước ghi nhãn

Ghi Có nếu có nghĩa vụ áp dụng cho từng hồ sơ và log cung cấp các sự kiện, điều kiện cần thiết để kiểm. Ghi Không khi khoản chỉ nêu quyền hoặc log thiếu dữ kiện quyết định. Ghi Không chắc khi còn cách hiểu cần đối chiếu. Giải thích mọi sự kiện dùng thay mốc pháp lý. Với nhiều ràng buộc, ngăn cách bằng dấu chấm phẩy.

| Mẫu | Đọc là | Ví dụ đời thường |
|---|---|---|
| `Existence(A)` | Mỗi hồ sơ phải có A | Hồ sơ nào cũng phải có bước "nhận đơn" |
| `Absence(A)` | Không hồ sơ nào được có A | — |
| `Existence(A) với X op v` | **MỌI** hồ sơ phải có một lần A mà X thoả điều kiện — hồ sơ nào không có A như vậy đều vi phạm | — |
| `Response(A → B)` | Nếu có A thì **sau đó** phải có B | Đã nhận đơn thì sau đó phải trả lời |
| `Response(A → B) ≤ n ngày` | Như trên, và B phải xảy ra trong vòng n ngày sau A | Trả lời trong 14 ngày |
| `Precedence(A → B)` | Nếu có B thì **trước đó** phải có A | Muốn chi tiền thì trước đó phải kiểm tra |
| `Chain Response(A → B)` / `Chain Precedence(A → B)` | B phải xảy ra **ngay sau** A / A phải **ngay trước** B | — |
| `Responded Existence(A → B)` | Nếu có A thì hồ sơ cũng phải có B (trước hay sau đều được) | — |
| `Not Response(A → B)` | Sau A không được có B | — |
| `Not Co-Existence(A → B)` | A và B không được cùng xuất hiện trong một hồ sơ | Hồ sơ bị từ chối thì không được chi tiền |

Muốn viết **đúng** ràng buộc ở (2), có cần đọc khoản được dẫn chiếu không?

| Trả lời | Nghĩa |
|---|---|
| **Có** | Chỉ đọc khoản này thì **không thể** viết đúng: thiếu mốc bắt đầu, điều kiện, đối tượng, hoặc con số / ngày nằm ở khoản kia |
| **Một phần** | Viết được phần chính, nhưng một chi tiết (ngoại lệ, điều kiện phụ, con số) chỉ có ở khoản kia |
| **Không** | Khoản được dẫn chiếu không làm thay đổi ràng buộc |
| **—** | Khoản không có dẫn chiếu, hoặc (1) không phải "Có" |
