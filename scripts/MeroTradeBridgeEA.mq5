//+------------------------------------------------------------------+
//|                                            MeroTradeBridgeEA.mq5 |
//|     Mero Trade Zero-Credential File & Execution Bridge for MT5   |
//+------------------------------------------------------------------+
#property copyright "Mero Trade Quantitative Platform"
#property version   "2.00"
#property strict

#include <Trade\Trade.mqh>

input int    InpTimerSeconds     = 3;          // Poll & account sync interval (seconds)
input int    InpCandleRefreshSec = 60;         // Periodic H1 candle re-export interval (seconds)
input int    InpExportBars       = 4000;       // Historical H1/H4 bars to export
input long   InpMagicNumber      = 20261123;   // Mero Trade Magic Number
input bool   InpDemoOnly         = true;       // Block execution on Real accounts

CTrade ExtTrade;
string ExtBridgeFolder      = "mero_trade";
string ExtInboxDir          = "mero_trade\\inbox";
string ExtAckDir            = "mero_trade\\ack";
string ExtLegacyInbox       = "mero_trade\\orders_inbox.csv";
string ExtLegacyAck         = "mero_trade\\orders_ack.csv";
string ExtAccountStateFile  = "mero_trade\\account_state.csv";
string ExtOpenPositionsFile = "mero_trade\\open_positions.csv";

string SymbolsToExport[] = {
   "Volatility 75 Index",
   "Volatility 75 (1s) Index",
   "Volatility 100 Index",
   "Crash 500 Index",
   "Boom 500 Index",
   "Step Index",
   "XAUUSD",
   "EURUSD",
   "US100"
};

string CanonicalNames[] = {
   "R_75",
   "1HZ75V",
   "R_100",
   "CRASH500",
   "BOOM500",
   "stpRNG",
   "XAUUSD",
   "EURUSD",
   "US100"
};

string ExtProcessedIds[64];
int    ExtProcessedIdx = 0;

//+------------------------------------------------------------------+
//| Check/record processed order IDs to prevent duplicate execution  |
//+------------------------------------------------------------------+
bool IsOrderProcessed(string id)
{
   for(int i = 0; i < 64; i++)
   {
      if(ExtProcessedIds[i] == id)
         return true;
   }
   return false;
}

void MarkOrderProcessed(string id)
{
   ExtProcessedIds[ExtProcessedIdx] = id;
   ExtProcessedIdx = (ExtProcessedIdx + 1) % 64;
}

//+------------------------------------------------------------------+
//| Resolve canonical symbol name to broker symbol name              |
//+------------------------------------------------------------------+
string ResolveBrokerSymbol(string canonical)
{
   for(int i = 0; i < ArraySize(CanonicalNames); i++)
   {
      if(CanonicalNames[i] == canonical)
      {
         if(SymbolSelect(SymbolsToExport[i], true))
            return SymbolsToExport[i];
      }
   }
   if(canonical == "US100")
   {
      string nasAliases[] = {"USTEC", "US Tech 100", "NAS100", "NDX"};
      for(int j = 0; j < ArraySize(nasAliases); j++)
      {
         if(SymbolSelect(nasAliases[j], true))
            return nasAliases[j];
      }
   }
   if(SymbolSelect(canonical, true))
      return canonical;
   return "";
}

//+------------------------------------------------------------------+
//| Resolve broker symbol name back to canonical Mero Trade symbol   |
//+------------------------------------------------------------------+
string ResolveCanonicalSymbol(string brokerSym)
{
   for(int i = 0; i < ArraySize(SymbolsToExport); i++)
   {
      if(SymbolsToExport[i] == brokerSym)
         return CanonicalNames[i];
   }
   if(brokerSym == "USTEC" || brokerSym == "US Tech 100" || brokerSym == "NAS100" || brokerSym == "NDX")
      return "US100";
   return brokerSym;
}

//+------------------------------------------------------------------+
//| Export H1 and H4 OHLC bars to Common/Files/mero_trade/           |
//+------------------------------------------------------------------+
void ExportHistory(string brokerSym, string canonicalSym, ENUM_TIMEFRAMES tf, string tfLabel)
{
   if(!SymbolSelect(brokerSym, true))
      return;

   MqlRates rates[];
   ArraySetAsSeries(rates, false);
   int copied = CopyRates(brokerSym, tf, 0, InpExportBars, rates);
   if(copied <= 0)
      return;

   string filename = ExtBridgeFolder + "\\" + canonicalSym + "_" + tfLabel + "_candles.csv";
   int handle = FileOpen(filename, FILE_WRITE|FILE_CSV|FILE_ANSI|FILE_COMMON, ',');
   if(handle == INVALID_HANDLE)
      return;

   FileWrite(handle, "epoch", "open", "high", "low", "close", "tick_volume");
   int digits = (int)SymbolInfoInteger(brokerSym, SYMBOL_DIGITS);
   for(int i = 0; i < copied; i++)
   {
      FileWrite(
         handle,
         (long)rates[i].time,
         DoubleToString(rates[i].open, digits),
         DoubleToString(rates[i].high, digits),
         DoubleToString(rates[i].low, digits),
         DoubleToString(rates[i].close, digits),
         (long)rates[i].tick_volume
      );
   }
   FileClose(handle);
}

//+------------------------------------------------------------------+
//| Export live MT5 account metrics and open Mero Trade positions    |
//+------------------------------------------------------------------+
void ExportAccountAndPositions()
{
   int totalPos = PositionsTotal();
   int openMeroCount = 0;

   int hPos = FileOpen(ExtOpenPositionsFile, FILE_WRITE|FILE_CSV|FILE_ANSI|FILE_COMMON, ',');
   if(hPos != INVALID_HANDLE)
   {
      FileWrite(hPos, "ticket", "canonical_symbol", "broker_symbol", "type", "volume", "price_open", "sl", "tp", "profit", "magic", "comment");
      for(int i = 0; i < totalPos; i++)
      {
         ulong ticket = PositionGetTicket(i);
         if(ticket > 0 && PositionGetInteger(POSITION_MAGIC) == InpMagicNumber)
         {
            openMeroCount++;
            string brokerSym = PositionGetString(POSITION_SYMBOL);
            string canonSym  = ResolveCanonicalSymbol(brokerSym);
            long   posType   = PositionGetInteger(POSITION_TYPE);
            string typeStr   = (posType == POSITION_TYPE_BUY) ? "BUY" : "SELL";
            int    digits    = (int)SymbolInfoInteger(brokerSym, SYMBOL_DIGITS);
            double vol       = PositionGetDouble(POSITION_VOLUME);
            double pOpen     = PositionGetDouble(POSITION_PRICE_OPEN);
            double sl        = PositionGetDouble(POSITION_SL);
            double tp        = PositionGetDouble(POSITION_TP);
            double profit    = PositionGetDouble(POSITION_PROFIT);
            string comment   = PositionGetString(POSITION_COMMENT);

            FileWrite(
               hPos,
               (long)ticket,
               canonSym,
               brokerSym,
               typeStr,
               DoubleToString(vol, 4),
               DoubleToString(pOpen, digits),
               DoubleToString(sl, digits),
               DoubleToString(tp, digits),
               DoubleToString(profit, 2),
               (long)InpMagicNumber,
               comment
            );
         }
      }
      FileClose(hPos);
   }

   int hAcc = FileOpen(ExtAccountStateFile, FILE_WRITE|FILE_CSV|FILE_ANSI|FILE_COMMON, ',');
   if(hAcc != INVALID_HANDLE)
   {
      FileWrite(hAcc, "epoch", "balance", "equity", "margin_free", "trade_mode", "open_mero_count", "total_account_positions");
      FileWrite(
         hAcc,
         (long)TimeCurrent(),
         DoubleToString(AccountInfoDouble(ACCOUNT_BALANCE), 2),
         DoubleToString(AccountInfoDouble(ACCOUNT_EQUITY), 2),
         DoubleToString(AccountInfoDouble(ACCOUNT_MARGIN_FREE), 2),
         (long)AccountInfoInteger(ACCOUNT_TRADE_MODE),
         openMeroCount,
         totalPos
      );
      FileClose(hAcc);
   }
}

//+------------------------------------------------------------------+
//| Close all open positions managed by Mero Trade (Kill Switch)     |
//+------------------------------------------------------------------+
int CloseAllMeroPositions()
{
   int closed = 0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong ticket = PositionGetTicket(i);
      if(ticket > 0 && PositionGetInteger(POSITION_MAGIC) == InpMagicNumber)
      {
         if(ExtTrade.PositionClose(ticket))
            closed++;
      }
   }
   return closed;
}

//+------------------------------------------------------------------+
//| Write per-order ack file and update legacy orders_ack.csv        |
//+------------------------------------------------------------------+
void WriteOrderAck(string orderId, string cmd, string sym, string status)
{
   long ts = (long)TimeCurrent();
   string perOrderAck = ExtAckDir + "\\" + orderId + ".csv";
   int hAck = FileOpen(perOrderAck, FILE_WRITE|FILE_CSV|FILE_ANSI|FILE_COMMON, ',');
   if(hAck != INVALID_HANDLE)
   {
      FileWrite(hAck, orderId, cmd, sym, status, ts);
      FileClose(hAck);
   }

   int hOut = FileOpen(ExtLegacyAck, FILE_WRITE|FILE_CSV|FILE_ANSI|FILE_COMMON, ',');
   if(hOut != INVALID_HANDLE)
   {
      FileWrite(hOut, orderId, cmd, sym, status, ts);
      FileClose(hOut);
   }
}

//+------------------------------------------------------------------+
//| Process a single queued order CSV file                           |
//+------------------------------------------------------------------+
void ProcessSingleOrderFile(string relPath)
{
   if(!FileIsExist(relPath, FILE_COMMON))
      return;

   if(InpDemoOnly && AccountInfoInteger(ACCOUNT_TRADE_MODE) != ACCOUNT_TRADE_MODE_DEMO)
   {
      Print("SECURITY BLOCK: InpDemoOnly=true and current account is NOT a Demo account.");
      FileDelete(relPath, FILE_COMMON);
      WriteOrderAck("UNKNOWN", "BLOCKED", "ALL", "BLOCKED_NOT_DEMO");
      return;
   }

   int hIn = FileOpen(relPath, FILE_READ|FILE_CSV|FILE_ANSI|FILE_COMMON, ',');
   if(hIn == INVALID_HANDLE)
      return;

   string orderId = FileReadString(hIn);
   string cmd     = FileReadString(hIn);
   string sym     = FileReadString(hIn);
   double lots    = StringToDouble(FileReadString(hIn));
   double sl      = StringToDouble(FileReadString(hIn));
   double tp      = StringToDouble(FileReadString(hIn));
   double slDist  = 0.0;
   double tpDist  = 0.0;
   if(!FileIsEnding(hIn))
      slDist = StringToDouble(FileReadString(hIn));
   if(!FileIsEnding(hIn))
      tpDist = StringToDouble(FileReadString(hIn));

   FileClose(hIn);
   FileDelete(relPath, FILE_COMMON);

   if(orderId == "" || IsOrderProcessed(orderId))
      return;
   MarkOrderProcessed(orderId);

   string status = "ERROR";
   if(cmd == "KILL_SWITCH")
   {
      int closed = CloseAllMeroPositions();
      status = "KILL_SWITCH_OK_CLOSED_" + IntegerToString(closed);
   }
   else
   {
      string brokerSym = ResolveBrokerSymbol(sym);
      if(brokerSym != "")
      {
         double minVol   = SymbolInfoDouble(brokerSym, SYMBOL_VOLUME_MIN);
         double maxVol   = SymbolInfoDouble(brokerSym, SYMBOL_VOLUME_MAX);
         double stepVol  = SymbolInfoDouble(brokerSym, SYMBOL_VOLUME_STEP);
         double normLots = MathMin(maxVol, MathMax(minVol, MathFloor((lots / stepVol) + 1e-9) * stepVol));
         normLots = NormalizeDouble(normLots, 4);

         double ask     = SymbolInfoDouble(brokerSym, SYMBOL_ASK);
         double bid     = SymbolInfoDouble(brokerSym, SYMBOL_BID);
         int    digits  = (int)SymbolInfoInteger(brokerSym, SYMBOL_DIGITS);
         double point   = SymbolInfoDouble(brokerSym, SYMBOL_POINT);
         double minStop = (double)(SymbolInfoInteger(brokerSym, SYMBOL_TRADE_STOPS_LEVEL) + 2) * point;

         double finalSl = sl;
         double finalTp = tp;
         if(slDist > 0.0 && tpDist > 0.0)
         {
            if(cmd == "BUY")
            {
               finalSl = NormalizeDouble(ask - MathMax(slDist, minStop), digits);
               finalTp = NormalizeDouble(ask + MathMax(tpDist, minStop), digits);
            }
            else if(cmd == "SELL")
            {
               finalSl = NormalizeDouble(bid + MathMax(slDist, minStop), digits);
               finalTp = NormalizeDouble(bid - MathMax(tpDist, minStop), digits);
            }
         }
         else
         {
            finalSl = (sl > 0.0) ? NormalizeDouble(sl, digits) : 0.0;
            finalTp = (tp > 0.0) ? NormalizeDouble(tp, digits) : 0.0;
         }

         bool ok = false;
         if(cmd == "BUY")
            ok = ExtTrade.Buy(normLots, brokerSym, 0.0, finalSl, finalTp, "MeroTrade:" + orderId);
         else if(cmd == "SELL")
            ok = ExtTrade.Sell(normLots, brokerSym, 0.0, finalSl, finalTp, "MeroTrade:" + orderId);
         status = ok ? "EXECUTED_OK" : ("FAILED_" + IntegerToString(ExtTrade.ResultRetcode()));
      }
      else
      {
         status = "FAILED_UNKNOWN_SYMBOL";
      }
   }

   WriteOrderAck(orderId, cmd, sym, status);
}

//+------------------------------------------------------------------+
//| Poll per-order inbox directory and legacy single inbox file      |
//+------------------------------------------------------------------+
void ProcessOrderInbox()
{
   string pendingFiles[];
   int count = 0;
   string fname = "";
   long searchHandle = FileFindFirst(ExtInboxDir + "\\*.csv", fname, FILE_COMMON);
   if(searchHandle != INVALID_HANDLE)
   {
      do
      {
         ArrayResize(pendingFiles, count + 1);
         pendingFiles[count] = fname;
         count++;
      }
      while(FileFindNext(searchHandle, fname));
      FileFindClose(searchHandle);
   }

   for(int i = 0; i < count; i++)
      ProcessSingleOrderFile(ExtInboxDir + "\\" + pendingFiles[i]);

   if(FileIsExist(ExtLegacyInbox, FILE_COMMON))
      ProcessSingleOrderFile(ExtLegacyInbox);
}

//+------------------------------------------------------------------+
//| Expert initialization function                                   |
//+------------------------------------------------------------------+
int OnInit()
{
   FolderCreate(ExtBridgeFolder, FILE_COMMON);
   FolderCreate(ExtInboxDir, FILE_COMMON);
   FolderCreate(ExtAckDir, FILE_COMMON);

   for(int i = 0; i < 64; i++)
      ExtProcessedIds[i] = "";

   ExtTrade.SetExpertMagicNumber(InpMagicNumber);
   for(int i = 0; i < ArraySize(SymbolsToExport); i++)
   {
      ExportHistory(SymbolsToExport[i], CanonicalNames[i], PERIOD_H1, "H1");
      ExportHistory(SymbolsToExport[i], CanonicalNames[i], PERIOD_H4, "H4");
   }
   ExportAccountAndPositions();
   EventSetTimer(InpTimerSeconds);
   Print("MeroTradeBridgeEA v2.00 initialized. Per-order queue, live position sync, and H1/H4 refresh active.");
   return(INIT_SUCCEEDED);
}

void OnDeinit(const int reason)
{
   EventKillTimer();
}

void OnTimer()
{
   static datetime lastH1Export = 0;
   static datetime lastH4Export = 0;

   ProcessOrderInbox();
   ExportAccountAndPositions();

   datetime now = TimeCurrent();
   if(lastH1Export == 0 || (now - lastH1Export) >= InpCandleRefreshSec)
   {
      for(int i = 0; i < ArraySize(SymbolsToExport); i++)
         ExportHistory(SymbolsToExport[i], CanonicalNames[i], PERIOD_H1, "H1");
      lastH1Export = now;
   }
   if(lastH4Export == 0 || (now - lastH4Export) >= 300)
   {
      for(int i = 0; i < ArraySize(SymbolsToExport); i++)
         ExportHistory(SymbolsToExport[i], CanonicalNames[i], PERIOD_H4, "H4");
      lastH4Export = now;
   }
}
//+------------------------------------------------------------------+
