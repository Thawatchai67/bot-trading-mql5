//+------------------------------------------------------------------+
//|                                               ExportHistory.mq5  |
//|  Export closed bars to CSV for ml/train.py                        |
//|  Output: <Data Folder>/MQL5/Files/SREA/history_<symbol>_<tf>.csv  |
//+------------------------------------------------------------------+
#property copyright "SmartRecoveryEA"
#property version   "1.00"
#property script_show_inputs

input string          InpSymbol = "";          // สัญลักษณ์ (เว้นว่าง = สัญลักษณ์ของกราฟ)
input ENUM_TIMEFRAMES InpTF     = PERIOD_M15;  // กรอบเวลา
input int             InpBars   = 100000;      // จำนวนแท่งที่ต้องการ

void OnStart()
  {
   string sym = (InpSymbol == "") ? _Symbol : InpSymbol;
   if(!SymbolSelect(sym, true))
     {
      Print("ไม่พบสัญลักษณ์ ", sym);
      return;
     }
   MqlRates r[];
   ArraySetAsSeries(r, false);
   int got = CopyRates(sym, InpTF, 1, InpBars, r);   // start at 1 = closed bars only
   if(got <= 0)
     {
      Print("CopyRates ไม่ได้ข้อมูล error=", GetLastError(), " — เลื่อนกราฟย้อนหลังเพื่อโหลดประวัติแล้วลองใหม่");
      return;
     }

   string tf   = StringSubstr(EnumToString(InpTF), 7);   // PERIOD_M15 -> M15
   string name = "SREA\\history_" + sym + "_" + tf + ".csv";
   int fh = FileOpen(name, FILE_WRITE | FILE_CSV | FILE_ANSI, ',');
   if(fh == INVALID_HANDLE)
     {
      Print("เปิดไฟล์ไม่ได้ error=", GetLastError());
      return;
     }
   int digits = (int)SymbolInfoInteger(sym, SYMBOL_DIGITS);
   FileWrite(fh, "time", "open", "high", "low", "close", "tick_volume", "spread");
   for(int i = 0; i < got; i++)
      FileWrite(fh, (long)r[i].time,
                DoubleToString(r[i].open, digits), DoubleToString(r[i].high, digits),
                DoubleToString(r[i].low, digits),  DoubleToString(r[i].close, digits),
                (long)r[i].tick_volume, r[i].spread);
   FileClose(fh);

   PrintFormat("ส่งออก %d แท่ง (%s ถึง %s) ไปที่ MQL5\\Files\\%s", got,
               TimeToString(r[0].time), TimeToString(r[got - 1].time), name);
   if(got < InpBars)
      Print("ได้น้อยกว่าที่ขอ: เพิ่ม Tools > Options > Charts > Max bars in chart หรือเลื่อนกราฟย้อนหลังให้โหลดประวัติเพิ่ม");
  }
//+------------------------------------------------------------------+
