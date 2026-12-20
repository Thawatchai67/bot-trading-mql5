//+------------------------------------------------------------------+
//|                                                MLParityTest.mq5  |
//|  Checks that MQL5 gives the same results as the Python pipeline.  |
//|                                                                  |
//|  Test 1 (features): needs in MQL5/Files/SREA/                     |
//|     feature_fixture_bars.csv, feature_fixture_expected.csv        |
//|     (from ml/tests/fixtures)                                     |
//|  Test 2 (model, optional): needs MQL5/Files/xau_m15_filter.onnx   |
//|     and MQL5/Files/SREA/model_parity.csv (from ml/train.py)       |
//|  Result is printed in the Experts tab: PASS / FAIL per test.      |
//+------------------------------------------------------------------+
#property copyright "SmartRecoveryEA"
#property version   "1.00"

#include <SREA\MLFeatures.mqh>

input double InpFeatureTol = 1e-9;   // ค่าคลาดเคลื่อนที่ยอมรับ (ฟีเจอร์)
input double InpProbTol    = 1e-4;   // ค่าคลาดเคลื่อนที่ยอมรับ (ความน่าจะเป็น)

void SkipLine(const int fh)
  {
   while(!FileIsLineEnding(fh) && !FileIsEnding(fh))
      FileReadString(fh);
  }

bool FeatureTest()
  {
   int fb = FileOpen("SREA\\feature_fixture_bars.csv", FILE_READ | FILE_CSV | FILE_ANSI, ',');
   int fe = FileOpen("SREA\\feature_fixture_expected.csv", FILE_READ | FILE_CSV | FILE_ANSI, ',');
   if(fb == INVALID_HANDLE || fe == INVALID_HANDLE)
     {
      Print("[features] SKIP: ไม่พบไฟล์ fixture ใน MQL5\\Files\\SREA");
      if(fb != INVALID_HANDLE) FileClose(fb);
      if(fe != INVALID_HANDLE) FileClose(fe);
      return false;
     }
   long   t[];
   double o[], h[], l[], c[];
   int n = 0;
   SkipLine(fb);
   while(!FileIsEnding(fb))
     {
      long tv = (long)FileReadNumber(fb);
      if(tv <= 0) break;   // empty trailing line
      ArrayResize(t, n + 1); ArrayResize(o, n + 1); ArrayResize(h, n + 1);
      ArrayResize(l, n + 1); ArrayResize(c, n + 1);
      t[n] = tv;
      o[n] = FileReadNumber(fb);
      h[n] = FileReadNumber(fb);
      l[n] = FileReadNumber(fb);
      c[n] = FileReadNumber(fb);
      n++;
     }
   FileClose(fb);

   int cases = 0, fails = 0;
   double worst = 0.0;
   SkipLine(fe);
   while(!FileIsEnding(fe))
     {
      int end = (int)FileReadNumber(fe);
      if(end <= 0) break;  // empty trailing line
      int dir = (int)FileReadNumber(fe);
      double expected[SREA_ML_FEATURES];
      for(int k = 0; k < SREA_ML_FEATURES; k++) expected[k] = FileReadNumber(fe);

      int s = end - SREA_ML_WINDOW + 1;
      double wo[], wh[], wl[], wc[], f[];
      ArrayResize(wo, SREA_ML_WINDOW); ArrayResize(wh, SREA_ML_WINDOW);
      ArrayResize(wl, SREA_ML_WINDOW); ArrayResize(wc, SREA_ML_WINDOW);
      for(int i = 0; i < SREA_ML_WINDOW; i++)
        { wo[i] = o[s + i]; wh[i] = h[s + i]; wl[i] = l[s + i]; wc[i] = c[s + i]; }
      cases++;
      if(!SreaComputeFeatures(wo, wh, wl, wc, SREA_ML_WINDOW, t[end], dir, f))
        {
         fails++;
         PrintFormat("[features] FAIL end=%d dir=%d: คำนวณไม่ได้", end, dir);
         continue;
        }
      for(int k = 0; k < SREA_ML_FEATURES; k++)
        {
         double diff = MathAbs(f[k] - expected[k]);
         double tol  = InpFeatureTol * MathMax(1.0, MathAbs(expected[k]));
         if(diff > worst) worst = diff;
         if(diff > tol)
           {
            fails++;
            PrintFormat("[features] FAIL end=%d dir=%d f%d: mql5=%.17g python=%.17g", end, dir, k, f[k], expected[k]);
           }
        }
     }
   FileClose(fe);
   bool ok = (cases > 0 && fails == 0);
   PrintFormat("[features] %s: %d กรณี, ต่างสูงสุด %.3g", ok ? "PASS" : "FAIL", cases, worst);
   return ok;
  }

bool ModelTest()
  {
   long hm = OnnxCreate("xau_m15_filter.onnx", ONNX_DEFAULT);
   int  fp = FileOpen("SREA\\model_parity.csv", FILE_READ | FILE_CSV | FILE_ANSI, ',');
   if(hm == INVALID_HANDLE || fp == INVALID_HANDLE)
     {
      Print("[model] SKIP: ไม่พบ MQL5\\Files\\xau_m15_filter.onnx หรือ MQL5\\Files\\SREA\\model_parity.csv");
      if(hm != INVALID_HANDLE) OnnxRelease(hm);
      if(fp != INVALID_HANDLE) FileClose(fp);
      return false;
     }
   const ulong in_shape[]  = {1, SREA_ML_FEATURES};
   const ulong out_shape[] = {1, 2};
   if(!OnnxSetInputShape(hm, 0, in_shape) || !OnnxSetOutputShape(hm, 0, out_shape))
     {
      Print("[model] FAIL: ตั้ง shape ไม่ได้ error=", GetLastError());
      OnnxRelease(hm); FileClose(fp);
      return false;
     }
   int cases = 0, fails = 0;
   double worst = 0.0;
   SkipLine(fp);
   while(!FileIsEnding(fp))
     {
      matrixf x(1, SREA_ML_FEATURES);
      for(int k = 0; k < SREA_ML_FEATURES; k++) x[0][k] = (float)FileReadNumber(fp);
      double expected = FileReadNumber(fp);
      if(FileIsEnding(fp) && expected == 0.0 && x[0][4] == 0.0f) break;  // empty trailing line (atr ratio is never 0)
      matrixf y(1, 2);
      cases++;
      if(!OnnxRun(hm, ONNX_NO_CONVERSION, x, y))
        {
         fails++;
         Print("[model] FAIL: OnnxRun error=", GetLastError());
         continue;
        }
      double diff = MathAbs((double)y[0][1] - expected);
      if(diff > worst) worst = diff;
      if(diff > InpProbTol)
        {
         fails++;
         PrintFormat("[model] FAIL row %d: mql5=%.9g python=%.9g", cases, (double)y[0][1], expected);
        }
     }
   OnnxRelease(hm);
   FileClose(fp);
   bool ok = (cases > 0 && fails == 0);
   PrintFormat("[model] %s: %d กรณี, ต่างสูงสุด %.3g", ok ? "PASS" : "FAIL", cases, worst);
   return ok;
  }

void OnStart()
  {
   Print("=== MLParityTest ===");
   FeatureTest();
   ModelTest();
  }
//+------------------------------------------------------------------+
