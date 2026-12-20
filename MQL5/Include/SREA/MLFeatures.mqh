//+------------------------------------------------------------------+
//|                                                  MLFeatures.mqh  |
//|  Feature calculation for the ML signal filter.                    |
//|  MUST stay identical to ml/srea_ml/features.py (Python).          |
//|  Checked by Scripts/MLParityTest.mq5 against a shared fixture.    |
//+------------------------------------------------------------------+
#ifndef SREA_MLFEATURES_MQH
#define SREA_MLFEATURES_MQH

#define SREA_ML_WINDOW   300   // closed bars per window, oldest first
#define SREA_ML_FEATURES 11
#define SREA_ML_CLIP     10.0

void SreaEma(const double &x[], const int n, const int period, double &out[])
  {
   ArrayResize(out, n);
   double a = 2.0 / (period + 1.0);
   out[0] = x[0];
   for(int i = 1; i < n; i++)
      out[i] = a * x[i] + (1.0 - a) * out[i - 1];
  }

double SreaRmaLast(const double &x[], const int n, const int period)
  {
   double a = 1.0 / period;
   double acc = x[0];
   for(int i = 1; i < n; i++)
      acc = a * x[i] + (1.0 - a) * acc;
   return acc;
  }

double SreaClip(const double v)
  {
   if(v > SREA_ML_CLIP)  return SREA_ML_CLIP;
   if(v < -SREA_ML_CLIP) return -SREA_ML_CLIP;
   return v;
  }

// o,h,l,c: exactly SREA_ML_WINDOW bars, oldest first (index n-1 = newest closed bar)
// lastTime: open time of the newest bar (seconds). dir: 1 buy, -1 sell.
// Returns false when ATR is not positive (flat data) or input is invalid.
bool SreaComputeFeatures(const double &o[], const double &h[], const double &l[], const double &c[],
                         const int n, const long lastTime, const int dir, double &f[])
  {
   if(n != SREA_ML_WINDOW || (dir != 1 && dir != -1)) return false;
   if(ArraySize(h) < n || ArraySize(l) < n || ArraySize(c) < n) return false;

   double close = c[n - 1];

   //--- true range & ATR (Wilder RMA seeded with the first value)
   double tr[];
   ArrayResize(tr, n);
   tr[0] = h[0] - l[0];
   for(int i = 1; i < n; i++)
     {
      double a = h[i] - l[i];
      double b = MathAbs(h[i] - c[i - 1]);
      double d = MathAbs(l[i] - c[i - 1]);
      tr[i] = MathMax(a, MathMax(b, d));
     }
   double atr14  = SreaRmaLast(tr, n, 14);
   double atr100 = SreaRmaLast(tr, n, 100);
   if(!(atr14 > 0.0 && atr100 > 0.0)) return false;

   //--- EMAs
   double e[];
   SreaEma(c, n, 20, e);  double e20  = e[n - 1];
   SreaEma(c, n, 50, e);  double e50  = e[n - 1];
   SreaEma(c, n, 200, e); double e200 = e[n - 1];

   //--- RSI 14
   double gain[], loss[];
   ArrayResize(gain, n - 1);
   ArrayResize(loss, n - 1);
   for(int i = 1; i < n; i++)
     {
      double diff = c[i] - c[i - 1];
      gain[i - 1] = (diff > 0.0) ? diff : 0.0;
      loss[i - 1] = (diff < 0.0) ? -diff : 0.0;
     }
   double ag = SreaRmaLast(gain, n - 1, 14);
   double al = SreaRmaLast(loss, n - 1, 14);
   double rsi;
   if(al == 0.0) rsi = (ag == 0.0) ? 50.0 : 100.0;
   else          rsi = 100.0 - 100.0 / (1.0 + ag / al);

   //--- MACD (12,26,9) histogram
   double e12[], e26[], macd[], sig[];
   SreaEma(c, n, 12, e12);
   SreaEma(c, n, 26, e26);
   ArrayResize(macd, n);
   for(int i = 0; i < n; i++) macd[i] = e12[i] - e26[i];
   SreaEma(macd, n, 9, sig);
   double hist = macd[n - 1] - sig[n - 1];

   //--- position in 20-bar range
   double hh = h[n - 20], ll = l[n - 20];
   for(int i = n - 19; i < n; i++)
     {
      if(h[i] > hh) hh = h[i];
      if(l[i] < ll) ll = l[i];
     }
   double pos = (hh > ll) ? (close - ll) / (hh - ll) : 0.5;

   //--- hour of the newest bar
   long   hour = (lastTime / 3600) % 24;
   double ang  = 2.0 * M_PI * (double)hour / 24.0;

   ArrayResize(f, SREA_ML_FEATURES);
   f[0]  = SreaClip(dir * ((e20 - e50) / atr14));
   f[1]  = SreaClip(dir * ((close - e200) / atr14));
   f[2]  = SreaClip(dir * ((rsi - 50.0) / 50.0));
   f[3]  = SreaClip(dir * (hist / atr14));
   f[4]  = SreaClip(atr14 / atr100);
   f[5]  = SreaClip(dir * ((close - c[n - 2]) / atr14));
   f[6]  = SreaClip(dir * ((close - c[n - 5]) / atr14));
   f[7]  = SreaClip(dir * ((close - c[n - 17]) / atr14));
   f[8]  = SreaClip(dir * (pos - 0.5));
   f[9]  = SreaClip(MathSin(ang));
   f[10] = SreaClip(MathCos(ang));
   return true;
  }

#endif
//+------------------------------------------------------------------+
