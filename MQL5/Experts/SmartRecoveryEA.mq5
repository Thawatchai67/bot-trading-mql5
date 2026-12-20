//+------------------------------------------------------------------+
//|                                              SmartRecoveryEA.mq5 |
//|  Multi-condition entry (N of M) + Recovery grid + Basket trailing |
//|  + News / spread / volatility protection                          |
//+------------------------------------------------------------------+
#property copyright "SmartRecoveryEA"
#property version   "1.10"
#property description "เข้าเมื่อเงื่อนไขผ่าน N ข้อ, แก้ไม้หลายขั้น, Trailing Stop ทั้งตะกร้า, หลบข่าวแรง"

#include <Trade\Trade.mqh>
#include <SREA\MLFeatures.mqh>

// ให้ Strategy Tester คัดลอกไฟล์โมเดลจาก MQL5\Files ไปให้ agent
#property tester_file "xau_m15_filter.onnx"

enum ENUM_LOT_MODE
  {
   LOT_FIXED = 0,   // Lot คงที่
   LOT_AUTO  = 1    // Lot อัตโนมัติตามทุน
  };

//==================== INPUTS ====================
input group "=== ทั่วไป ==="
input long            InpMagic          = 20261106;        // Magic Number
input string          InpComment        = "SREA";          // Order comment
input ENUM_TIMEFRAMES InpSignalTF       = PERIOD_M15;      // Timeframe สัญญาณ
input int             InpSlippage       = 30;              // Slippage (points)
input bool            InpShowPanel      = true;            // แสดงแผงสถานะบนกราฟ

input group "=== เงื่อนไขเข้า (ต้องผ่านอย่างน้อย N ข้อจากที่เปิดใช้) ==="
input int             InpMinConditions  = 2;               // จำนวนเงื่อนไขขั้นต่ำ (N)
input bool            InpUseEmaCross    = true;            // [C1] EMA เร็ว เทียบ EMA ช้า
input int             InpFastEMA        = 20;              //      EMA เร็ว
input int             InpSlowEMA        = 50;              //      EMA ช้า
input bool            InpUseRSI         = true;            // [C2] RSI อยู่ในโซนโมเมนตัม
input int             InpRSIPeriod      = 14;              //      RSI Period
input double          InpRSIBuyMin      = 50;              //      Buy: RSI ต่ำสุด
input double          InpRSIBuyMax      = 70;              //      Buy: RSI สูงสุด (กันซื้อตอน Overbought)
input double          InpRSISellMin     = 30;              //      Sell: RSI ต่ำสุด (กันขายตอน Oversold)
input double          InpRSISellMax     = 50;              //      Sell: RSI สูงสุด
input bool            InpUseTrendEMA    = true;            // [C3] ราคาเทียบ EMA เทรนด์ใหญ่
input int             InpTrendEMA       = 200;             //      EMA เทรนด์
input bool            InpUseMACD        = false;           // [C4] MACD Main เทียบ Signal
input int             InpMACDFast       = 12;              //      MACD Fast
input int             InpMACDSlow       = 26;              //      MACD Slow
input int             InpMACDSignal     = 9;               //      MACD Signal
input bool            InpUseHTF         = false;           // [C5] เทรนด์ TF ใหญ่ (ราคาเทียบ EMA)
input ENUM_TIMEFRAMES InpHTF            = PERIOD_H4;       //      TF ใหญ่
input int             InpHTFEMA         = 50;              //      EMA ของ TF ใหญ่
input int             InpCooldownBars   = 2;               // พักกี่แท่งหลังปิดตะกร้า

input group "=== ขนาด Lot ==="
input ENUM_LOT_MODE   InpLotMode        = LOT_FIXED;       // โหมด Lot
input double          InpFixedLot       = 0.01;            // Lot คงที่ (ไม้แรก)
input double          InpBalancePer001  = 2000;            // Auto: ทุนเท่าไรต่อ 0.01 lot
input double          InpMaxLot         = 1.0;             // Lot สูงสุดต่อไม้ (0 = ไม่จำกัด)

input group "=== แก้ไม้ (Recovery Grid) ==="
input bool            InpUseRecovery    = true;            // เปิดใช้การแก้ไม้
input int             InpMaxLevels      = 5;               // จำนวนไม้สูงสุดในตะกร้า (รวมไม้แรก)
input bool            InpStepByATR      = true;            // ระยะห่างไม้ตาม ATR (ปรับตามความผันผวน)
input int             InpATRPeriod      = 14;              // ATR Period
input double          InpStepATRMult    = 1.5;             // ระยะ = ATR x ค่านี้
input int             InpStepPoints     = 300;             // ระยะคงที่ / ระยะขั้นต่ำเมื่อใช้ ATR (points)
input double          InpStepMultiplier = 1.3;             // ระยะไม้ถัดไปกว้างขึ้น x เท่า
input double          InpLotMultiplier  = 1.5;             // Lot ไม้ถัดไป = ไม้แรก x ค่านี้^ขั้น
input bool            InpRecoveryNeedSignal = false;       // แก้ไม้เมื่อสัญญาณยังเห็นด้วยเท่านั้น
input bool            InpUseFinalSL     = true;            // ไม้สุดท้ายครบแล้ว ตั้ง SL จริงที่เซิร์ฟเวอร์

input group "=== ปิดกำไร / Trailing Stop ==="
input bool            InpUseTP          = true;            // ตั้ง TP ของตะกร้า
input int             InpTPPoints       = 400;             // TP เมื่อมีไม้เดียว (points จากราคาเฉลี่ย)
input int             InpRecoveryTPPoints = 200;           // TP เมื่อแก้ไม้แล้ว (points จากราคาเฉลี่ย)
input int             InpSLPoints       = 500;             // SL ไม้เดียว (ใช้เมื่อปิดการแก้ไม้)
input bool            InpUseTrailing    = true;            // เปิด Trailing Stop (ทั้งตะกร้า)
input int             InpTrailStart     = 250;             // เริ่มเลื่อนเมื่อกำไร (points จากราคาเฉลี่ย)
input int             InpTrailDistance  = 150;             // ระยะ SL ตามหลังราคา (points)
input int             InpTrailLock      = 50;              // ล็อกกำไรขั้นต่ำเหนือราคาเฉลี่ย (points)
input int             InpTrailStep      = 20;              // เลื่อนทีละอย่างน้อย (points)

input group "=== ป้องกันพอร์ต ==="
input double          InpMaxBasketLossPct = 25;            // ตัดตะกร้าเมื่อขาดทุนเกิน % ของ Balance (0=ปิด)
input double          InpDailyLossPct   = 0;               // ขาดทุนรายวันเกิน % → ปิดหมดและหยุดวันนั้น (0=ปิด)
input int             InpMaxSpreadPoints = 0;              // Spread สูงสุด (points, 0=ไม่ใช้)
input double          InpSpreadAvgMult  = 2.5;             // Spread เกินค่าเฉลี่ย x เท่า = ไม่เปิดไม้ (0=ปิด)
input double          InpSpikeATRMult   = 2.0;             // แท่งปัจจุบันกว้างเกิน ATR x เท่า = กราฟกระชาก (0=ปิด)

input group "=== กรองข่าว (ปฏิทินเศรษฐกิจ MT5) ==="
input bool            InpUseNewsFilter  = true;            // เปิดกรองข่าว
input int             InpNewsBefore     = 60;              // หยุดก่อนข่าว (นาที)
input int             InpNewsAfter      = 60;              // หยุดหลังข่าว (นาที)
input bool            InpNewsMedium     = false;           // รวมข่าวผลกระทบกลางด้วย
input string          InpNewsExtraCcy   = "USD";           // สกุลเงินเพิ่มเติมที่เฝ้าดู (คั่นด้วย ,)
input bool            InpNewsBlockRecovery = true;         // ห้ามแก้ไม้ช่วงข่าว
input bool            InpNewsCloseProfit = true;           // ก่อนข่าว: ถ้าตะกร้ากำไรให้ปิดเลย
input bool            InpNewsCloseAll   = false;           // ก่อนข่าว: ปิดทุกไม้ไม่ว่ากำไร/ขาดทุน
input string          InpManualNews     = "";              // เวลาข่าวเอง (เวลาเซิร์ฟเวอร์) เช่น 2026.11.07 15:30;2026.11.12 15:30

input group "=== ตัวกรอง Machine Learning (ทดลอง) ==="
input bool            InpUseMLFilter    = false;           // เปิดตัวกรอง ML (ต้องมีไฟล์โมเดลใน MQL5\Files)
input string          InpMLModelFile    = "xau_m15_filter.onnx"; // ไฟล์โมเดล ONNX (ใน MQL5\Files)
input double          InpMLThreshold    = 0.55;            // เข้าเมื่อความน่าจะเป็น >= ค่านี้
input ENUM_TIMEFRAMES InpMLTF           = PERIOD_M15;      // กรอบเวลาที่โมเดลเทรนมา

input group "=== เวลาเทรด (เวลาเซิร์ฟเวอร์) ==="
input int             InpStartHour      = 1;               // เริ่มเปิดไม้ใหม่ (ชั่วโมง)
input int             InpEndHour        = 23;              // หยุดเปิดไม้ใหม่ (ชั่วโมง)
input int             InpMondayStartHour = 3;              // วันจันทร์เริ่มหลังชั่วโมงนี้ (หลบ Gap)
input int             InpFridayStopHour = 20;              // วันศุกร์หยุดเปิดไม้ใหม่หลังชั่วโมงนี้

//==================== GLOBALS ====================
struct BasketInfo
  {
   int      count;
   int      dir;          // 1 = buy, -1 = sell, 0 = none
   double   volume;
   double   avgPrice;
   double   profit;
   double   worstPrice;   // buy: ราคาเปิดต่ำสุด / sell: สูงสุด
   double   firstLot;
   double   weakestSL;    // SL ที่อ่อนที่สุด (0 = มีไม้ที่ยังไม่มี SL)
  };

CTrade   g_trade;
int      hFast = INVALID_HANDLE, hSlow = INVALID_HANDLE, hTrend = INVALID_HANDLE;
int      hRSI = INVALID_HANDLE, hMACD = INVALID_HANDLE, hHTF = INVALID_HANDLE, hATR = INVALID_HANDLE;

datetime g_lastBarTime = 0, g_lastRecoveryBar = 0, g_lastCloseTime = 0, g_lastNewsLoad = 0;
datetime g_newsTimes[];
string   g_newsNames[];
int      g_prevCount = 0;
double   g_avgSpread = 0;
int      g_dayOfYear = -1;
double   g_dayStartEquity = 0;
bool     g_dayBlocked = false;
int      g_lastBuyScore = 0, g_lastSellScore = 0, g_lastEnabled = 0;
bool     g_calendarWarned = false;
long     g_onnx = INVALID_HANDLE;
double   g_lastMLProb = -1.0;
int      g_mlSkipped = 0;

//+------------------------------------------------------------------+
int OnInit()
  {
   g_trade.SetExpertMagicNumber(InpMagic);
   g_trade.SetDeviationInPoints(InpSlippage);
   g_trade.SetTypeFillingBySymbol(_Symbol);

   hFast  = iMA(_Symbol, InpSignalTF, InpFastEMA, 0, MODE_EMA, PRICE_CLOSE);
   hSlow  = iMA(_Symbol, InpSignalTF, InpSlowEMA, 0, MODE_EMA, PRICE_CLOSE);
   hTrend = iMA(_Symbol, InpSignalTF, InpTrendEMA, 0, MODE_EMA, PRICE_CLOSE);
   hRSI   = iRSI(_Symbol, InpSignalTF, InpRSIPeriod, PRICE_CLOSE);
   hATR   = iATR(_Symbol, InpSignalTF, InpATRPeriod);
   if(InpUseMACD) hMACD = iMACD(_Symbol, InpSignalTF, InpMACDFast, InpMACDSlow, InpMACDSignal, PRICE_CLOSE);
   if(InpUseHTF)  hHTF  = iMA(_Symbol, InpHTF, InpHTFEMA, 0, MODE_EMA, PRICE_CLOSE);

   if(hFast == INVALID_HANDLE || hSlow == INVALID_HANDLE || hTrend == INVALID_HANDLE ||
      hRSI == INVALID_HANDLE || hATR == INVALID_HANDLE ||
      (InpUseMACD && hMACD == INVALID_HANDLE) || (InpUseHTF && hHTF == INVALID_HANDLE))
     {
      Print("สร้างอินดิเคเตอร์ไม่สำเร็จ error=", GetLastError());
      return INIT_FAILED;
     }
   if(InpMinConditions < 1 || InpMaxLevels < 1)
     {
      Print("ค่า InpMinConditions / InpMaxLevels ต้อง >= 1");
      return INIT_PARAMETERS_INCORRECT;
     }
   if(AccountInfoInteger(ACCOUNT_MARGIN_MODE) != ACCOUNT_MARGIN_MODE_RETAIL_HEDGING)
      Print("คำเตือน: บัญชีไม่ใช่ Hedging — ไม้แก้จะถูกรวมเป็นโพซิชันเดียว (ยังทำงานได้ แต่แนะนำบัญชี Hedging)");

   if(InpUseMLFilter && !InitMLModel())
      return INIT_FAILED;

   g_avgSpread = (double)SymbolInfoInteger(_Symbol, SYMBOL_SPREAD);
   EventSetTimer(60);
   LoadNews();
   return INIT_SUCCEEDED;
  }

//+------------------------------------------------------------------+
void OnDeinit(const int reason)
  {
   EventKillTimer();
   IndicatorRelease(hFast);  IndicatorRelease(hSlow); IndicatorRelease(hTrend);
   IndicatorRelease(hRSI);   IndicatorRelease(hATR);
   if(hMACD != INVALID_HANDLE) IndicatorRelease(hMACD);
   if(hHTF  != INVALID_HANDLE) IndicatorRelease(hHTF);
   if(g_onnx != INVALID_HANDLE) OnnxRelease(g_onnx);
   Comment("");
  }

//+------------------------------------------------------------------+
void OnTimer()
  {
   if(TimeTradeServer() - g_lastNewsLoad >= 600) // โหลดข่าวใหม่ทุก 10 นาที
      LoadNews();
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   UpdateSpreadAvg();
   DailyCheck();
   if(MQLInfoInteger(MQL_TESTER) && TimeTradeServer() - g_lastNewsLoad >= 3600)
      LoadNews(); // ใน Tester ไม่มี OnTimer ที่เชื่อถือได้ → โหลดรายการข่าว manual ตรงนี้

   BasketInfo b;
   GetBasket(b);
   if(g_prevCount > 0 && b.count == 0)
      g_lastCloseTime = TimeCurrent();

   string newsInfo = "";
   int  newsState = NewsState(newsInfo);
   bool spreadOK  = IsSpreadOK();
   bool spike     = IsVolatilitySpike();
   bool timeOK    = IsTradingTime();

   //--- ขาดทุนรายวัน
   if(InpDailyLossPct > 0 && !g_dayBlocked &&
      AccountInfoDouble(ACCOUNT_EQUITY) <= g_dayStartEquity * (1.0 - InpDailyLossPct / 100.0))
     {
      g_dayBlocked = true;
      CloseBasket("Daily loss limit");
      GetBasket(b);
     }

   if(b.count > 0)
     {
      ManageBasket(b, newsState);
      GetBasket(b);
      if(b.count > 0)
        {
         bool recBlock = (newsState > 0 && InpNewsBlockRecovery) || !spreadOK || spike || g_dayBlocked;
         CheckRecovery(b, recBlock);
        }
     }
   else
     {
      bool entryBlock = (newsState > 0) || !spreadOK || spike || !timeOK || g_dayBlocked;
      CheckEntry(entryBlock);
     }
   g_prevCount = b.count;

   if(InpShowPanel)
      DrawPanel(b, newsState, newsInfo, spreadOK, spike, timeOK);
  }

//==================== SIGNAL ====================
double GetBuf(const int handle, const int buffer, const int shift)
  {
   if(handle == INVALID_HANDLE) return EMPTY_VALUE;
   double v[];
   if(CopyBuffer(handle, buffer, shift, 1, v) != 1) return EMPTY_VALUE;
   return v[0];
  }

// คืนค่า 1 = Buy, -1 = Sell, 0 = ไม่มีสัญญาณ (ใช้แท่งที่ปิดแล้ว shift=1)
int GetSignal(int &buyScore, int &sellScore, int &enabled)
  {
   buyScore = 0; sellScore = 0; enabled = 0;

   if(InpUseEmaCross)
     {
      double f = GetBuf(hFast, 0, 1), s = GetBuf(hSlow, 0, 1);
      if(f == EMPTY_VALUE || s == EMPTY_VALUE) return 0;
      enabled++;
      if(f > s) buyScore++; else if(f < s) sellScore++;
     }
   if(InpUseRSI)
     {
      double r = GetBuf(hRSI, 0, 1);
      if(r == EMPTY_VALUE) return 0;
      enabled++;
      if(r >= InpRSIBuyMin  && r <= InpRSIBuyMax)  buyScore++;
      if(r >= InpRSISellMin && r <= InpRSISellMax) sellScore++;
     }
   if(InpUseTrendEMA)
     {
      double t = GetBuf(hTrend, 0, 1);
      double c = iClose(_Symbol, InpSignalTF, 1);
      if(t == EMPTY_VALUE || c == 0) return 0;
      enabled++;
      if(c > t) buyScore++; else if(c < t) sellScore++;
     }
   if(InpUseMACD)
     {
      double m = GetBuf(hMACD, 0, 1), sg = GetBuf(hMACD, 1, 1);
      if(m == EMPTY_VALUE || sg == EMPTY_VALUE) return 0;
      enabled++;
      if(m > sg) buyScore++; else if(m < sg) sellScore++;
     }
   if(InpUseHTF)
     {
      double e = GetBuf(hHTF, 0, 1);
      double c = iClose(_Symbol, InpHTF, 1);
      if(e == EMPTY_VALUE || c == 0) return 0;
      enabled++;
      if(c > e) buyScore++; else if(c < e) sellScore++;
     }

   g_lastBuyScore = buyScore; g_lastSellScore = sellScore; g_lastEnabled = enabled;
   if(enabled == 0) return 0;

   int need = MathMin(InpMinConditions, enabled);
   if(buyScore  >= need && buyScore  > sellScore) return 1;
   if(sellScore >= need && sellScore > buyScore)  return -1;
   return 0;
  }

//==================== FILTERS ====================
void UpdateSpreadAvg()
  {
   double sp = (double)SymbolInfoInteger(_Symbol, SYMBOL_SPREAD);
   if(g_avgSpread <= 0) { g_avgSpread = sp; return; }
   // ไม่เอา spread ที่ถ่างผิดปกติ (ช่วงข่าว) มาเฉลี่ย
   if(sp <= g_avgSpread * 3.0)
      g_avgSpread = g_avgSpread * 0.995 + sp * 0.005;
  }

bool IsSpreadOK()
  {
   double sp = (double)SymbolInfoInteger(_Symbol, SYMBOL_SPREAD);
   if(InpMaxSpreadPoints > 0 && sp > InpMaxSpreadPoints) return false;
   if(InpSpreadAvgMult > 0 && g_avgSpread > 0 && sp > g_avgSpread * InpSpreadAvgMult) return false;
   return true;
  }

bool IsVolatilitySpike()
  {
   if(InpSpikeATRMult <= 0) return false;
   double atr = GetBuf(hATR, 0, 1);
   if(atr == EMPTY_VALUE || atr <= 0) return false;
   double hi = iHigh(_Symbol, InpSignalTF, 0), lo = iLow(_Symbol, InpSignalTF, 0);
   return (hi - lo) > atr * InpSpikeATRMult;
  }

bool IsTradingTime()
  {
   MqlDateTime dt;
   TimeToStruct(TimeTradeServer(), dt);
   if(dt.day_of_week == 0 || dt.day_of_week == 6) return false;
   if(dt.day_of_week == 5 && dt.hour >= InpFridayStopHour) return false;
   if(dt.day_of_week == 1 && dt.hour <  InpMondayStartHour) return false;
   if(InpStartHour < InpEndHour) return (dt.hour >= InpStartHour && dt.hour < InpEndHour);
   if(InpStartHour > InpEndHour) return (dt.hour >= InpStartHour || dt.hour < InpEndHour);
   return true;
  }

void DailyCheck()
  {
   MqlDateTime dt;
   TimeToStruct(TimeTradeServer(), dt);
   if(dt.day_of_year != g_dayOfYear)
     {
      g_dayOfYear      = dt.day_of_year;
      g_dayStartEquity = AccountInfoDouble(ACCOUNT_EQUITY);
      g_dayBlocked     = false;
     }
  }

//==================== NEWS ====================
void AddNews(const datetime t, const string name)
  {
   int n = ArraySize(g_newsTimes);
   for(int i = 0; i < n; i++)
      if(g_newsTimes[i] == t) return;
   ArrayResize(g_newsTimes, n + 1);
   ArrayResize(g_newsNames, n + 1);
   g_newsTimes[n] = t;
   g_newsNames[n] = name;
  }

void AddCurrency(string &list[], string c)
  {
   StringTrimLeft(c); StringTrimRight(c); StringToUpper(c);
   if(c == "") return;
   for(int i = 0; i < ArraySize(list); i++)
      if(list[i] == c) return;
   int n = ArraySize(list);
   ArrayResize(list, n + 1);
   list[n] = c;
  }

void LoadNews()
  {
   ArrayResize(g_newsTimes, 0);
   ArrayResize(g_newsNames, 0);
   g_lastNewsLoad = TimeTradeServer();
   if(!InpUseNewsFilter) return;

   //--- ข่าวที่ใส่เอง (ใช้ได้ทั้งใน Tester และบัญชีจริง)
   if(StringLen(InpManualNews) > 0)
     {
      string parts[];
      int k = StringSplit(InpManualNews, ';', parts);
      for(int i = 0; i < k; i++)
        {
         string s = parts[i];
         StringTrimLeft(s); StringTrimRight(s);
         if(s == "") continue;
         datetime t = StringToTime(s);
         if(t > 0) AddNews(t, "Manual news");
        }
     }

   //--- ปฏิทินเศรษฐกิจ MT5 (ไม่ทำงานใน Strategy Tester)
   if(MQLInfoInteger(MQL_TESTER)) return;

   string ccy[];
   AddCurrency(ccy, SymbolInfoString(_Symbol, SYMBOL_CURRENCY_BASE));
   AddCurrency(ccy, SymbolInfoString(_Symbol, SYMBOL_CURRENCY_PROFIT));
   string extra[];
   int ne = StringSplit(InpNewsExtraCcy, ',', extra);
   for(int i = 0; i < ne; i++) AddCurrency(ccy, extra[i]);

   datetime from = g_lastNewsLoad - 86400;
   datetime to   = g_lastNewsLoad + 3 * 86400;

   for(int c = 0; c < ArraySize(ccy); c++)
     {
      MqlCalendarValue vals[];
      ResetLastError();
      if(!CalendarValueHistory(vals, from, to, NULL, ccy[c]))
        {
         int err = GetLastError();
         if(err != 0 && !g_calendarWarned)
           {
            Print("โหลดปฏิทินข่าวไม่ได้ (", ccy[c], ") error=", err, " — ใช้ InpManualNews แทนได้");
            g_calendarWarned = true;
           }
         continue;
        }
      for(int v = 0; v < ArraySize(vals); v++)
        {
         MqlCalendarEvent ev;
         if(!CalendarEventById(vals[v].event_id, ev)) continue;
         bool hi  = (ev.importance == CALENDAR_IMPORTANCE_HIGH);
         bool med = (InpNewsMedium && ev.importance == CALENDAR_IMPORTANCE_MODERATE);
         if(hi || med) AddNews(vals[v].time, ccy[c] + " " + ev.name);
        }
     }
  }

// 0 = ปกติ, 1 = ก่อนข่าว, 2 = หลังข่าว
int NewsState(string &info)
  {
   info = "";
   if(!InpUseNewsFilter) return 0;
   datetime now = TimeTradeServer();
   int state = 0;
   for(int i = 0; i < ArraySize(g_newsTimes); i++)
     {
      datetime t = g_newsTimes[i];
      if(now >= t - InpNewsBefore * 60 && now < t)
        {
         info = g_newsNames[i] + " @ " + TimeToString(t, TIME_DATE | TIME_MINUTES);
         return 1;
        }
      if(state == 0 && now >= t && now <= t + InpNewsAfter * 60)
        {
         info  = g_newsNames[i] + " @ " + TimeToString(t, TIME_DATE | TIME_MINUTES);
         state = 2;
        }
     }
   return state;
  }

string NextNewsText()
  {
   datetime now = TimeTradeServer(), best = 0;
   string name = "";
   for(int i = 0; i < ArraySize(g_newsTimes); i++)
      if(g_newsTimes[i] > now && (best == 0 || g_newsTimes[i] < best))
        { best = g_newsTimes[i]; name = g_newsNames[i]; }
   if(best == 0) return "-";
   return name + " @ " + TimeToString(best, TIME_DATE | TIME_MINUTES);
  }

//==================== LOT / ORDER ====================
double NormalizeLot(double lot)
  {
   double step = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   double mn   = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double mx   = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   if(InpMaxLot > 0) mx = MathMin(mx, InpMaxLot);
   if(step <= 0) step = 0.01;
   lot = MathFloor(lot / step + 1e-9) * step;
   lot = MathMax(mn, MathMin(mx, lot));
   int digits = 0;
   double s = step;
   while(s < 1.0 - 1e-9 && digits < 8) { s *= 10; digits++; }
   return NormalizeDouble(lot, digits);
  }

double BaseLot()
  {
   if(InpLotMode == LOT_FIXED || InpBalancePer001 <= 0) return NormalizeLot(InpFixedLot);
   return NormalizeLot(AccountInfoDouble(ACCOUNT_BALANCE) / InpBalancePer001 * 0.01);
  }

bool HasMargin(const ENUM_ORDER_TYPE type, const double lot, const double price)
  {
   double margin = 0;
   if(!OrderCalcMargin(type, _Symbol, lot, price, margin)) return false;
   return AccountInfoDouble(ACCOUNT_MARGIN_FREE) > margin * 1.2;
  }

bool OpenOrder(const int dir, const double lot, const string tag, const double sl = 0)
  {
   double price = (dir == 1) ? SymbolInfoDouble(_Symbol, SYMBOL_ASK) : SymbolInfoDouble(_Symbol, SYMBOL_BID);
   ENUM_ORDER_TYPE type = (dir == 1) ? ORDER_TYPE_BUY : ORDER_TYPE_SELL;
   if(!HasMargin(type, lot, price))
     {
      Print("Margin ไม่พอสำหรับ ", DoubleToString(lot, 2), " lot — ข้าม");
      return false;
     }
   string cm = InpComment + " " + tag;
   double s  = (sl > 0) ? NormalizeDouble(sl, _Digits) : 0;
   bool ok = (dir == 1) ? g_trade.Buy(lot, _Symbol, 0, s, 0, cm)
                        : g_trade.Sell(lot, _Symbol, 0, s, 0, cm);
   uint rc = g_trade.ResultRetcode();
   if(!ok || (rc != TRADE_RETCODE_DONE && rc != TRADE_RETCODE_PLACED))
     {
      Print("เปิดออเดอร์ไม่สำเร็จ retcode=", rc, " ", g_trade.ResultRetcodeDescription());
      return false;
     }
   Print("เปิด ", (dir == 1 ? "BUY " : "SELL "), DoubleToString(lot, 2), " [", tag, "]");
   return true;
  }

bool IsMine()
  {
   return PositionGetString(POSITION_SYMBOL) == _Symbol && PositionGetInteger(POSITION_MAGIC) == InpMagic;
  }

void GetBasket(BasketInfo &b)
  {
   b.count = 0; b.dir = 0; b.volume = 0; b.avgPrice = 0; b.profit = 0;
   b.worstPrice = 0; b.firstLot = 0; b.weakestSL = 0;
   double   sumPV = 0;
   datetime firstTime = 0;
   bool     anyNoSL = false;

   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong tk = PositionGetTicket(i);
      if(tk == 0 || !IsMine()) continue;

      int      d   = (PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY) ? 1 : -1;
      double   vol = PositionGetDouble(POSITION_VOLUME);
      double   op  = PositionGetDouble(POSITION_PRICE_OPEN);
      double   sl  = PositionGetDouble(POSITION_SL);
      datetime tm  = (datetime)PositionGetInteger(POSITION_TIME);

      b.count++;
      b.dir     = d;
      b.volume += vol;
      sumPV    += vol * op;
      b.profit += PositionGetDouble(POSITION_PROFIT) + PositionGetDouble(POSITION_SWAP);

      if(b.count == 1) b.worstPrice = op;
      else b.worstPrice = (d == 1) ? MathMin(b.worstPrice, op) : MathMax(b.worstPrice, op);

      if(firstTime == 0 || tm < firstTime) { firstTime = tm; b.firstLot = vol; }

      if(sl == 0) anyNoSL = true;
      else if(b.weakestSL == 0) b.weakestSL = sl;
      else b.weakestSL = (d == 1) ? MathMin(b.weakestSL, sl) : MathMax(b.weakestSL, sl);
     }
   if(b.volume > 0) b.avgPrice = sumPV / b.volume;
   if(anyNoSL) b.weakestSL = 0;
  }

void CloseBasket(const string reason)
  {
   Print("ปิดตะกร้า: ", reason);
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong tk = PositionGetTicket(i);
      if(tk == 0 || !IsMine()) continue;
      if(!g_trade.PositionClose(tk))
         Print("ปิดไม่สำเร็จ #", tk, " retcode=", g_trade.ResultRetcode());
     }
  }

// เลือก SL ที่ดีกว่า (ปกป้องมากกว่า) ระหว่าง a กับ b
double BetterSL(const int dir, const double a, const double b)
  {
   if(a == 0) return b;
   if(b == 0) return a;
   return (dir == 1) ? MathMax(a, b) : MathMin(a, b);
  }

// ตั้ง SL/TP ให้ทุกไม้ในตะกร้า — SL เลื่อนไปทางดีเท่านั้น
void ApplySLTP(const BasketInfo &b, const double sl, const double tp)
  {
   double bid     = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double ask     = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double minDist = (SymbolInfoInteger(_Symbol, SYMBOL_TRADE_STOPS_LEVEL) + 1) * _Point;

   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong tk = PositionGetTicket(i);
      if(tk == 0 || !IsMine()) continue;

      double curSL = PositionGetDouble(POSITION_SL);
      double curTP = PositionGetDouble(POSITION_TP);
      double newSL = curSL, newTP = curTP;

      if(sl > 0)
        {
         double cand = NormalizeDouble(sl, _Digits);
         bool better = (curSL == 0) || (b.dir == 1 ? cand > curSL + _Point / 2 : cand < curSL - _Point / 2);
         bool valid  = (b.dir == 1) ? (cand < bid - minDist) : (cand > ask + minDist);
         if(better && valid) newSL = cand;
        }
      if(tp > 0)
        {
         double cand  = NormalizeDouble(tp, _Digits);
         bool   valid = (b.dir == 1) ? (cand > bid + minDist) : (cand < ask - minDist);
         if(valid) newTP = cand;
        }
      if(MathAbs(newSL - curSL) > _Point / 2 || MathAbs(newTP - curTP) > _Point / 2)
        {
         if(!g_trade.PositionModify(tk, newSL, newTP))
            Print("แก้ SL/TP ไม่สำเร็จ #", tk, " retcode=", g_trade.ResultRetcode());
        }
     }
  }

//==================== CORE LOGIC ====================
double StepDistance(const int level)
  {
   double base = InpStepPoints * _Point;
   if(InpStepByATR)
     {
      double atr = GetBuf(hATR, 0, 1);
      if(atr != EMPTY_VALUE && atr > 0) base = MathMax(atr * InpStepATRMult, base);
     }
   return base * MathPow(InpStepMultiplier, MathMax(level - 1, 0));
  }

void CheckEntry(const bool blocked)
  {
   datetime bar = iTime(_Symbol, InpSignalTF, 0);
   if(bar == g_lastBarTime) return;      // ประเมินครั้งเดียวต่อแท่ง
   g_lastBarTime = bar;

   int bs, ss, en;
   int sig = GetSignal(bs, ss, en);       // เรียกเสมอเพื่ออัปเดตแผงสถานะ
   if(blocked || sig == 0) return;

   if(g_lastCloseTime > 0 &&
      TimeCurrent() - g_lastCloseTime < InpCooldownBars * PeriodSeconds(InpSignalTF))
      return;

   //--- ตัวกรอง ML: ให้โมเดลประเมินสัญญาณก่อนเปิดไม้แรก
   if(InpUseMLFilter)
     {
      double p = MLProbability(sig);
      g_lastMLProb = p;
      if(p < 0.0)
        {
         Print("ML: คำนวณความน่าจะเป็นไม่ได้ — ข้ามสัญญาณนี้");
         return;
        }
      if(p < InpMLThreshold)
        {
         g_mlSkipped++;
         PrintFormat("ML: ข้ามสัญญาณ %s (p=%.3f < %.2f)", sig == 1 ? "BUY" : "SELL", p, InpMLThreshold);
         return;
        }
      PrintFormat("ML: ผ่าน %s (p=%.3f)", sig == 1 ? "BUY" : "SELL", p);
     }

   double sl = 0;
   if(!InpUseRecovery && InpSLPoints > 0)
     {
      double price = (sig == 1) ? SymbolInfoDouble(_Symbol, SYMBOL_ASK) : SymbolInfoDouble(_Symbol, SYMBOL_BID);
      sl = price - sig * InpSLPoints * _Point;
     }
   if(OpenOrder(sig, BaseLot(), "L1 " + IntegerToString(sig == 1 ? bs : ss) + "/" + IntegerToString(en), sl))
      g_lastRecoveryBar = bar;
  }

void CheckRecovery(const BasketInfo &b, const bool blocked)
  {
   if(!InpUseRecovery || blocked || b.count >= InpMaxLevels) return;

   datetime bar = iTime(_Symbol, InpSignalTF, 0);
   if(bar == g_lastRecoveryBar) return;  // แก้ได้ไม่เกิน 1 ไม้ต่อแท่ง

   double step = StepDistance(b.count);
   double bid  = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double ask  = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   bool trigger = (b.dir == 1) ? (ask <= b.worstPrice - step) : (bid >= b.worstPrice + step);
   if(!trigger) return;

   if(InpRecoveryNeedSignal)
     {
      int bs, ss, en;
      if(GetSignal(bs, ss, en) != b.dir) return;
     }

   double lot = NormalizeLot(b.firstLot * MathPow(InpLotMultiplier, b.count));
   if(OpenOrder(b.dir, lot, "L" + IntegerToString(b.count + 1)))
      g_lastRecoveryBar = bar;
  }

void ManageBasket(const BasketInfo &b, const int newsState)
  {
   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double bal = AccountInfoDouble(ACCOUNT_BALANCE);

   //--- 1) ตัดขาดทุนทั้งตะกร้า
   if(InpMaxBasketLossPct > 0 && b.profit <= -bal * InpMaxBasketLossPct / 100.0)
     {
      CloseBasket("ขาดทุนเกิน " + DoubleToString(InpMaxBasketLossPct, 1) + "% ของ Balance");
      return;
     }

   //--- 2) ก่อนข่าวแรง
   if(newsState == 1)
     {
      if(InpNewsCloseAll)                     { CloseBasket("ก่อนข่าว: ปิดทั้งหมด"); return; }
      if(InpNewsCloseProfit && b.profit > 0)  { CloseBasket("ก่อนข่าว: เก็บกำไร");   return; }
     }

   //--- 3) TP ของตะกร้า (จากราคาเฉลี่ย)
   double tp = 0;
   if(InpUseTP)
     {
      int pts = (b.count == 1) ? InpTPPoints : InpRecoveryTPPoints;
      tp = b.avgPrice + b.dir * pts * _Point;
      if((b.dir == 1 && bid >= tp) || (b.dir == -1 && ask <= tp))
        {
         CloseBasket("ถึง TP ตะกร้า");
         return;
        }
     }

   //--- 4) SL ป้องกัน (ไม่แก้ไม้ หรือแก้ไม้ครบแล้ว)
   double sl = 0;
   if(!InpUseRecovery && InpSLPoints > 0)
      sl = b.avgPrice - b.dir * InpSLPoints * _Point;
   else if(InpUseRecovery && InpUseFinalSL && b.count >= InpMaxLevels)
      sl = b.worstPrice - b.dir * StepDistance(b.count);

   //--- 5) Trailing Stop ทั้งตะกร้า
   if(InpUseTrailing)
     {
      double profitPts = (b.dir == 1) ? (bid - b.avgPrice) / _Point : (b.avgPrice - ask) / _Point;
      if(profitPts >= InpTrailStart)
        {
         double tsl  = (b.dir == 1) ? bid - InpTrailDistance * _Point : ask + InpTrailDistance * _Point;
         double lock = b.avgPrice + b.dir * InpTrailLock * _Point;
         tsl = (b.dir == 1) ? MathMax(tsl, lock) : MathMin(tsl, lock);
         bool stepOK = (b.weakestSL == 0) ||
                       (b.dir == 1  && tsl >= b.weakestSL + InpTrailStep * _Point) ||
                       (b.dir == -1 && tsl <= b.weakestSL - InpTrailStep * _Point);
         if(stepOK) sl = BetterSL(b.dir, sl, tsl);
        }
     }

   ApplySLTP(b, sl, tp);
  }

//==================== ML FILTER ====================
bool InitMLModel()
  {
   g_onnx = OnnxCreate(InpMLModelFile, ONNX_DEFAULT);
   if(g_onnx == INVALID_HANDLE)
     {
      Print("ML: โหลดโมเดลไม่ได้ (MQL5\\Files\\", InpMLModelFile, ") error=", GetLastError());
      return false;
     }
   const ulong in_shape[]  = {1, SREA_ML_FEATURES};
   const ulong out_shape[] = {1, 2};
   if(!OnnxSetInputShape(g_onnx, 0, in_shape) || !OnnxSetOutputShape(g_onnx, 0, out_shape))
     {
      Print("ML: ตั้ง shape ของโมเดลไม่ได้ error=", GetLastError());
      OnnxRelease(g_onnx);
      g_onnx = INVALID_HANDLE;
      return false;
     }
   if(InpMLTF != InpSignalTF)
      Print("ML: คำเตือน — InpMLTF ไม่ตรงกับ InpSignalTF (โมเดลใช้แท่งของ InpMLTF)");
   Print("ML: โหลดโมเดลแล้ว ", InpMLModelFile, " threshold=", DoubleToString(InpMLThreshold, 2));
   return true;
  }

// ความน่าจะเป็นที่สัญญาณทิศ dir จะแตะเป้าก่อนจุดตัดขาดทุน (-1 = คำนวณไม่ได้)
double MLProbability(const int dir)
  {
   if(g_onnx == INVALID_HANDLE) return -1.0;
   MqlRates r[];
   ArraySetAsSeries(r, false);
   if(CopyRates(_Symbol, InpMLTF, 1, SREA_ML_WINDOW, r) != SREA_ML_WINDOW) return -1.0;

   double o[], h[], l[], c[], f[];
   ArrayResize(o, SREA_ML_WINDOW); ArrayResize(h, SREA_ML_WINDOW);
   ArrayResize(l, SREA_ML_WINDOW); ArrayResize(c, SREA_ML_WINDOW);
   for(int i = 0; i < SREA_ML_WINDOW; i++)
     { o[i] = r[i].open; h[i] = r[i].high; l[i] = r[i].low; c[i] = r[i].close; }
   if(!SreaComputeFeatures(o, h, l, c, SREA_ML_WINDOW, (long)r[SREA_ML_WINDOW - 1].time, dir, f))
      return -1.0;

   matrixf x(1, SREA_ML_FEATURES);
   for(int k = 0; k < SREA_ML_FEATURES; k++) x[0][k] = (float)f[k];
   matrixf y(1, 2);
   if(!OnnxRun(g_onnx, ONNX_NO_CONVERSION, x, y))
     {
      Print("ML: OnnxRun error=", GetLastError());
      return -1.0;
     }
   return (double)y[0][1];
  }

//==================== PANEL ====================
void DrawPanel(const BasketInfo &b, const int newsState, const string newsInfo,
               const bool spreadOK, const bool spike, const bool timeOK)
  {
   string st = "ปกติ";
   if(g_dayBlocked)        st = "หยุด: ขาดทุนรายวันถึงลิมิต";
   else if(newsState == 1) st = "หลบข่าว (ก่อนข่าว)";
   else if(newsState == 2) st = "หลบข่าว (หลังข่าว)";
   else if(!spreadOK)      st = "Spread กว้างผิดปกติ";
   else if(spike)          st = "กราฟกระชากแรง";
   else if(!timeOK)        st = "นอกเวลาเทรด";

   string s = "=== SmartRecoveryEA ===\n";
   s += "สถานะ: " + st + "\n";
   s += "สัญญาณ  Buy " + IntegerToString(g_lastBuyScore) + " / Sell " + IntegerToString(g_lastSellScore) +
        "  (ต้องการ " + IntegerToString(MathMin(InpMinConditions, MathMax(g_lastEnabled, 1))) +
        " จาก " + IntegerToString(g_lastEnabled) + ")\n";
   if(b.count > 0)
     {
      s += "ตะกร้า: " + (b.dir == 1 ? "BUY" : "SELL") + "  ไม้ " + IntegerToString(b.count) + "/" + IntegerToString(InpMaxLevels) +
           "  Lot รวม " + DoubleToString(b.volume, 2) + "\n";
      s += "ราคาเฉลี่ย " + DoubleToString(b.avgPrice, _Digits) + "   P/L " + DoubleToString(b.profit, 2) + "\n";
      if(InpUseRecovery && b.count < InpMaxLevels)
         s += "ไม้ถัดไปที่ " + DoubleToString(b.worstPrice - b.dir * StepDistance(b.count), _Digits) + "\n";
     }
   else s += "ตะกร้า: ว่าง\n";
   s += "Spread " + IntegerToString((int)SymbolInfoInteger(_Symbol, SYMBOL_SPREAD)) +
        " (เฉลี่ย " + DoubleToString(g_avgSpread, 1) + ")\n";
   if(newsInfo != "") s += "ข่าว: " + newsInfo + "\n";
   s += "ข่าวถัดไป: " + NextNewsText() + "\n";
   if(InpUseMLFilter)
      s += "ML: p ล่าสุด " + (g_lastMLProb < 0 ? "-" : DoubleToString(g_lastMLProb, 3)) +
           "  (เกณฑ์ " + DoubleToString(InpMLThreshold, 2) + ", ข้ามแล้ว " + IntegerToString(g_mlSkipped) + ")\n";
   Comment(s);
  }
//+------------------------------------------------------------------+
