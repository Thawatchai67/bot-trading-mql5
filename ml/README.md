# ตัวกรองสัญญาณด้วย Machine Learning (ทดลอง)

ตัวกรองนี้ทำงานหลังจาก EA เจอสัญญาณเข้าตามกฎปกติแล้ว (ผ่าน N จาก M เงื่อนไข) โมเดลจะประเมินว่าสัญญาณนั้นมีโอกาสเท่าไรที่ราคาจะแตะเป้าก่อนจุดตัดขาดทุน ถ้าความน่าจะเป็นต่ำกว่าเกณฑ์ที่ตั้งไว้ EA จะข้ามสัญญาณนั้น

ตัวกรองนี้**ปิดไว้เป็นค่าเริ่มต้น** (`InpUseMLFilter = false`) EA ทำงานได้ตามปกติโดยไม่ต้องมีโมเดล

## ภาพรวม

```
MT5: Scripts/ExportHistory.mq5  →  history_<symbol>_M15.csv
Python: ml/train.py             →  xau_m15_filter.onnx + model_parity.csv + training_report.md
MT5: Scripts/MLParityTest.mq5   →  ยืนยันว่า MQL5 คำนวณได้ตรงกับ Python
MT5: SmartRecoveryEA (InpUseMLFilter = true)  →  โหลด ONNX แล้วกรองสัญญาณ
```

## ฟีเจอร์และป้ายกำกับ

- **ฟีเจอร์ 11 ตัว** คำนวณจากหน้าต่าง 300 แท่งที่ปิดแล้ว ทุกตัวไม่ขึ้นกับหน่วยราคา (หารด้วย ATR หรือมีขอบเขต) ได้แก่ EMA เร็ว/ช้า, ราคาเทียบ EMA ยาว, RSI, MACD histogram, ระดับความผันผวน, ผลตอบแทนย้อนหลัง 1/4/16 แท่ง, ตำแหน่งในกรอบราคา 20 แท่ง และชั่วโมงของวัน รายละเอียดอยู่ใน `srea_ml/features.py`
- **ทิศทาง:** ฟีเจอร์ที่มีทิศทางคูณด้วย +1 (Buy) หรือ −1 (Sell) โมเดลเดียวจึงใช้ได้ทั้งสองฝั่ง
- **ป้ายกำกับ (triple barrier):** นับเป็น 1 ถ้าราคาแตะ `entry ± k×ATR` ฝั่งกำไรก่อนฝั่งขาดทุนภายใน `horizon` แท่ง ถ้าแตะทั้งสองฝั่งในแท่งเดียวกันนับเป็น 0
- **โค้ดคำนวณฟีเจอร์มี 2 ชุดที่ต้องตรงกัน:** `srea_ml/features.py` (Python) และ `MQL5/Include/SREA/MLFeatures.mqh` (MQL5) มีไฟล์ fixture กลางใช้ตรวจทั้งสองฝั่ง

## การป้องกันข้อมูลรั่ว (data leakage)

- แบ่งข้อมูลตามเวลา ช่วง holdout คือ 20% ท้ายสุด และเว้นช่องว่าง (purge) เท่ากับ `horizon` แท่งระหว่างช่วงเทรนกับ holdout
- เลือกโมเดลด้วย walk-forward validation เฉพาะในช่วงเทรน
- ฟีเจอร์ใช้เฉพาะแท่งที่ปิดแล้ว มีเทสต์ยืนยันว่าแก้ข้อมูลในอนาคตแล้วฟีเจอร์ไม่เปลี่ยน

## ขั้นตอนใช้งาน

### 1. ส่งออกข้อมูลราคาจาก MT5
1. คัดลอก `MQL5/Scripts/ExportHistory.mq5` ไปไว้ใน `<Data Folder>/MQL5/Scripts/` แล้ว Compile
2. เปิดกราฟ XAUUSD (หรือ `XAUUSDc` ตามโบรกเกอร์) กรอบเวลา M15 แล้วลากสคริปต์ไปวางบนกราฟ
3. ไฟล์จะถูกสร้างที่ `<Data Folder>/MQL5/Files/SREA/history_<symbol>_M15.csv`

ไฟล์ราคาไม่ถูกเก็บในรีโป (อยู่ใน `.gitignore`)

### 2. เทรนโมเดล
```bash
cd ml
pip install -r requirements.txt
python train.py --csv path/to/history_XAUUSDc_M15.csv --symbol XAUUSDc --timeframe M15
```
ผลลัพธ์:
- `ml/models/xau_m15_filter.onnx`
- `ml/models/model_parity.csv`
- `ml/reports/training_report.md` และ `training_report.json`: ช่วงข้อมูล ช่วงเทรน ช่วง holdout และค่าวัดผลทั้งหมด

### 3. ตรวจความตรงกันระหว่าง Python กับ MQL5
1. คัดลอก `ml/tests/fixtures/*.csv` และ `ml/models/model_parity.csv` ไปที่ `<Data Folder>/MQL5/Files/SREA/`
2. คัดลอก `xau_m15_filter.onnx` ไปที่ `<Data Folder>/MQL5/Files/`
3. รันสคริปต์ `MLParityTest` บนกราฟใดก็ได้ แท็บ Experts ต้องขึ้น `[features] PASS` และ `[model] PASS`

### 4. ใช้ใน EA
ตั้ง `InpUseMLFilter = true` และ `InpMLThreshold` (เกณฑ์ความน่าจะเป็น) ในแท็บ Inputs

## รันชุดทดสอบ
```bash
cd ml
python -m pytest -q
```
ถ้าแก้ `features.py` ต้องรัน `python make_fixture.py` ใหม่ และแก้ `MLFeatures.mqh` ให้ตรงกัน ไม่อย่างนั้น `test_fixture.py` จะไม่ผ่าน

## ข้อจำกัด

- ป้ายกำกับไม่รวม spread, ค่าคอมมิชชัน และ slippage
- ฟีเจอร์ "ชั่วโมง" ใช้เวลาเซิร์ฟเวอร์ของโบรกเกอร์ โมเดลจึงควรใช้กับโบรกเกอร์เดียวกับที่ใช้ส่งออกข้อมูล
- AUC หรืออัตราชนะในรายงานการเทรน ไม่ใช่ผลการเทรดของ EA ต้องยืนยันด้วย Strategy Tester ตาม [docs/backtest-guide.md](../docs/backtest-guide.md)
