# แผนการทดสอบ (Test Plan)

## ขอบเขต

| ส่วน | วิธีทดสอบ |
|---|---|
| Pipeline ML (Python) | Unit test อัตโนมัติด้วย pytest (รันใน GitHub Actions ทุก push) |
| ความตรงกันของฟีเจอร์และโมเดล Python ↔ MQL5 | สคริปต์ `MLParityTest.mq5` ใน MT5 + fixture กลาง |
| EA ใน MT5 | Manual test บนกราฟ / บัญชี Demo และ Strategy Tester |

## 1. Unit test อัตโนมัติ (`ml/tests`)

| ID | ไฟล์ | สิ่งที่ตรวจ |
|---|---|---|
| UT-01 | test_features.py | EMA/RMA/True Range/RSI ให้ค่าถูกต้องในกรณีที่รู้คำตอบ (ค่าคงที่, ขึ้นล้วน, ลงล้วน, ราบ) |
| UT-02 | test_features.py | เวกเตอร์ฟีเจอร์มี 11 ค่า, เป็นตัวเลขจำกัด และอยู่ในช่วง [−10, 10] |
| UT-03 | test_features.py | สลับทิศ Buy/Sell แล้วเฉพาะฟีเจอร์ที่มีทิศทางกลับเครื่องหมาย |
| UT-04 | test_features.py | ปฏิเสธขนาดหน้าต่างผิด, ทิศทางผิด, และข้ามข้อมูลราบ (ATR = 0) |
| UT-05 | test_features.py | เวอร์ชัน vectorized ให้ผลตรงกับเวอร์ชันอ้างอิง |
| UT-06 | test_features.py | ไม่มี look-ahead: แก้แท่งในอนาคตแล้วฟีเจอร์ไม่เปลี่ยน |
| UT-07 | test_labeling.py | Triple barrier: ถึงเป้าก่อน, ถึงจุดตัดขาดทุนก่อน, ถึงทั้งคู่ในแท่งเดียว, หมดเวลา, ฝั่ง Sell |
| UT-08 | test_dataset.py | ขนาดชุดข้อมูล, ลำดับเวลา, ไม่มี NaN |
| UT-09 | test_dataset.py | การแบ่ง train/holdout และ walk-forward มีช่องว่าง purge และไม่เทรนด้วยข้อมูลอนาคต |
| UT-10 | test_dataset.py | ตรวจข้อมูลนำเข้า: ปฏิเสธเวลาไม่เรียง, เวลาซ้ำ, ราคาติดลบ, high/low ผิด |
| UT-11 | test_model_export.py | ผลของ ONNX ตรงกับ sklearn (ต่างไม่เกิน 1e-4) ทั้ง logistic regression และ gradient boosting |
| UT-12 | test_model_export.py | ONNX มี input เดียว 11 ฟีเจอร์ และ output เดียวเป็น float `probabilities` |
| UT-13 | test_fixture.py | ไฟล์ fixture ในรีโปตรงกับโค้ดปัจจุบัน |

## 2. Parity test ใน MT5 (`MQL5/Scripts/MLParityTest.mq5`)

| ID | สิ่งที่ตรวจ | เกณฑ์ผ่าน | สถานะ |
|---|---|---|---|
| PT-01 | ฟีเจอร์ที่ MQL5 คำนวณ เทียบกับค่าที่ Python คำนวณจาก fixture เดียวกัน | ต่างไม่เกิน 1e-9 (สัมพัทธ์) | ยังไม่ได้รัน |
| PT-02 | ความน่าจะเป็นจาก ONNX ใน MQL5 เทียบกับ Python | ต่างไม่เกิน 1e-4 | ยังไม่ได้รัน (มีโมเดลแล้ว; ฝั่ง Python ONNX เทียบ sklearn ต่างสูงสุด 7.13e-08) |

## 3. Manual test ของ EA

| ID | ขั้นตอน | ผลที่คาดหวัง | สถานะ |
|---|---|---|---|
| MT-01 | Compile `SmartRecoveryEA.mq5` ใน MetaEditor | 0 errors | ผ่าน (เวอร์ชัน 1.00) — ต้องทดสอบซ้ำกับเวอร์ชัน 1.10 |
| MT-02 | ติด EA บนกราฟ, เปิด Algo Trading | ไอคอนหมวกสีฟ้า + แผงสถานะขึ้น | ผ่าน (เวอร์ชัน 1.00) |
| MT-03 | `InpUseMLFilter = true` แต่ไม่มีไฟล์โมเดล | EA ไม่เริ่มทำงาน, Journal แจ้ง "โหลดโมเดลไม่ได้" | ยังไม่ได้รัน |
| MT-04 | `InpUseMLFilter = true` และมีโมเดล | Journal แจ้ง "โหลดโมเดลแล้ว", แผงสถานะแสดงค่า p | ยังไม่ได้รัน |
| MT-05 | บัญชี Netting | Journal แจ้งคำเตือนบัญชีไม่ใช่ Hedging | ยังไม่ได้รัน |
| MT-06 | ช่วงก่อนข่าวสำคัญ (หรือใส่ `InpManualNews`) | แผงสถานะแสดง "หลบข่าว" และไม่เปิดไม้ใหม่ | ยังไม่ได้รัน |
| MT-07 | Strategy Tester ML ปิด / เปิด ตาม `docs/backtest-guide.md` | ได้รายงานทั้ง 2 รอบ | ยังไม่ได้รัน |
