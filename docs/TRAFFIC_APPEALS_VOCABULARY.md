# Từ vựng Road Traffic Fines

Nguồn: gamma_traffic_appeals.json, chiếu từ KG của các trace nằm trọn trong 2007–2008 theo Europe/Rome. Chỉ lấy hồ sơ có bước `Insert Date Appeal to Prefecture` (322 hồ sơ, 2062 sự kiện).

## Activity

- `Add penalty`
- `Appeal to Judge`
- `Create Fine`
- `Insert Date Appeal to Prefecture`
- `Insert Fine Notification`
- `Notify Result Appeal to Offender`
- `Payment`
- `Receive Result Appeal from Prefecture`
- `Send Appeal to Prefecture`
- `Send Fine`

## Thuộc tính hồ sơ

Γ không có thuộc tính nghiệp vụ mức hồ sơ.

## Thuộc tính sự kiện

- `time:timestamp` (Timestamp)
- `amount` (Float), miền quan sát `{"min": 0.0, "max": 1485.0}`
- `dismissal` (String), miền quan sát `{"values": ["#", "G", "NIL"]}`
- `vehicleClass` (String), miền quan sát `{"values": ["A", "C", "M"]}`
- `totalPaymentAmount` (Float), miền quan sát `{"min": 0.0, "max": 98.0}`
- `article` (Float), miền quan sát `{"min": 7.0, "max": 191.0}`
- `points` (Float), miền quan sát `{"min": 0.0, "max": 6.0}`
- `expense` (Float), miền quan sát `{"min": 0.0, "max": 26.0}`
- `notificationType` (String), miền quan sát `{"values": ["C", "P"]}`
- `lastSent` (String), miền quan sát `{"values": ["C", "P"]}`
- `paymentAmount` (Float), miền quan sát `{"min": 11.0, "max": 98.0}`
- `matricola` (Float), miền quan sát `{"min": 0.0, "max": 0.0}`
