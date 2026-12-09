# Đối chiếu nhãn Traffic giữa 2 AI: CAP_ITEM_CANDIDATES_ai1, CAP_ITEM_CANDIDATES_ai2

- Số khoản: **53** · đồng thuận hoàn toàn: **51** (96.2%) · bất đồng (người quyết): **2**
- Đồng thuận riêng câu (1) Quan sát được: 96.2% · Cohen's kappa: CAP_ITEM_CANDIDATES_ai1 vs CAP_ITEM_CANDIDATES_ai2 = 0.3205
- Kiểm ngẫu nhiên trong nhóm đồng thuận: **20** khoản (seed 2018) — tỉ lệ sai trong mẫu này phải báo cáo (hướng dẫn mục 10.6).

## Khoản bất đồng

### CDS:Art203(2)

> 2. Il responsabile dell'ufficio o del comando cui appartiene l'organo accertatore, è tenuto a trasmettere gli atti al prefetto nel termine di sessanta giorni dal deposito o dal ricevimento del ricorso nei casi di cui al comma 1 e dal ricevimento degli atti da parte del prefetto nei casi di cui al comma 1-bis. Gli atti, corredati dalla prova della avvenuta contestazione o notificazione, devono essere altresì corredati dalle deduzioni tecniche dell'organo accertatore utili a confutare o confermare le risultanze del ricorso.

- **CAP_ITEM_CANDIDATES_ai1**: Có · Response(Insert Date Appeal to Prefecture → Send Appeal to Prefecture) trong ≤ 60 ngày · tham chiếu: Có · TB · *Nghĩa vụ bắt buộc của cơ quan lập biên bản chuyển hồ sơ lên tỉnh trưởng trong 60 ngày từ khi nộp/nhận đơn khiếu nại theo `CDS:Art203(1)` hoặc nhận lại từ tỉnh trưởng theo `CDS:Art203(1-bis)` ("è tenuto a trasmettere gli atti al prefetto nel termine di sessanta giorni"); dùng proxy `Insert Date Appeal to Prefecture` cho mốc tiếp nhận và `Send Appeal to Prefecture` cho hành vi gửi (chưa kiểm được yêu cầu kèm `deduzioni tecniche` và hồ sơ cuối 2008 có thể chưa kết thúc).*
- **CAP_ITEM_CANDIDATES_ai2**: Không chắc · — · tham chiếu: — · TB · *`Send Appeal to Prefecture` phù hợp với bước “trasmettere gli atti al prefetto”. Hạn 60 ngày tính từ khi đơn được nộp hoặc đơn vị nhận đơn ở nhánh CDS:Art203(1), hoặc từ khi đơn vị nhận hồ sơ do tỉnh trưởng chuyển ở nhánh CDS:Art203(1-bis). Từ vựng chưa xác nhận `time:timestamp` của `Insert Date Appeal to Prefecture` đại diện đúng mốc nào.*

### CDS:Art204(1)

> 1. Il prefetto, esaminati il verbale e gli atti prodotti dall'ufficio o comando accertatore, nonché il ricorso e i documenti allegati, sentiti gli interessati che ne abbiano fatta richiesta, se ritiene fondato l'accertamento ((adotta, entro centoventi giorni decorrenti dalla data di ricezione degli atti da parte dell'ufficio accertatore, secondo quanto stabilito al comma 2 dell'articolo 203)), ordinanza motivata con la quale ingiunge il pagamento di una somma determinata, nel limite non inferiore al doppio del minimo edittale per ogni singola violazione, secondo i criteri dell'articolo 195, co…

- **CAP_ITEM_CANDIDATES_ai1**: Không chắc · — · tham chiếu: Có · TB · *Buộc tỉnh trưởng ra quyết định xử phạt (ít nhất gấp đôi mức tối thiểu, dẫn chiếu `CDS:Art195(2)`) hoặc lưu trữ trong 120 ngày kể từ ngày tỉnh trưởng nhận hồ sơ theo `CDS:Art203(2)` ("adotta, entro centoventi giorni decorrenti dalla data di ricezione degli atti... emette ordinanza motivata"); log chỉ có proxy lệch mốc thời gian là ngày gửi (`Send Appeal to Prefecture` ≠ ngày tỉnh trưởng nhận) và ngày cảnh sát nhận kết quả (`Receive Result Appeal from Prefecture` ≠ ngày tỉnh trưởng ký ban hành), đồng thời không phân biệt rõ loại quyết định hay mức gấp đôi tối thiểu.*
- **CAP_ITEM_CANDIDATES_ai2**: Không · — · tham chiếu: — · Cao · *“Adotta, entro centoventi giorni” đặt hạn 120 ngày từ khi tỉnh trưởng nhận hồ sơ do đơn vị chuyển theo CDS:Art203(2) đến khi ban hành quyết định. `Send Appeal to Prefecture` ghi lúc gửi, còn `Receive Result Appeal from Prefecture` ghi lúc đơn vị nhận kết quả. Log thiếu hai mốc pháp lý và mức phạt tối thiểu để kiểm ngưỡng ít nhất gấp đôi cho từng vi phạm nếu ra lệnh nộp tiền theo tiêu chí CDS:Art195(2).*

## Kiểm ngẫu nhiên (đồng thuận)

CDS:Art195(2), CDS:Art195(3), CDS:Art196(1), CDS:Art196(4), CDS:Art200(1), CDS:Art201(2), CDS:Art201(5), CDS:Art203(1), CDS:Art203(3), CDS:Art204(1-ter), CDS:Art206(1), CDS:Art206(3), L689:Art17(p1), L689:Art17(p2), L689:Art17(p4), L689:Art17(p5), L689:Art17(p6), L689:Art17(p7), L689:Art17(p8), L689:Art27(p8)
