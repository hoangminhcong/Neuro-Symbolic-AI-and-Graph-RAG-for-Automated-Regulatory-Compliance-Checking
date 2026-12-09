# Từ vựng Road Traffic Fines

Nguồn: gamma_traffic.json, chiếu từ KG của các trace nằm trọn trong 2007–2008 theo Europe/Rome.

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
- `dismissal` (String), miền quan sát `{"values": ["#", "3", "5", "G", "K", "N", "NIL"]}`
- `vehicleClass` (String), miền quan sát `{"values": ["A", "C", "M"]}`
- `totalPaymentAmount` (Float), miền quan sát `{"min": 0.0, "max": 755.5}`
- `article` (Float), miền quan sát `{"min": 7.0, "max": 193.0}`
- `points` (Float), miền quan sát `{"min": 0.0, "max": 10.0}`
- `expense` (Float), miền quan sát `{"min": 0.0, "max": 26.0}`
- `notificationType` (String), miền quan sát `{"values": ["C", "P"]}`
- `lastSent` (String), miền quan sát `{"values": ["C", "P"]}`
- `paymentAmount` (Float), miền quan sát `{"min": 4.0, "max": 755.5}`
- `matricola` (Float), miền quan sát `{"min": 0.0, "max": 0.0}`
