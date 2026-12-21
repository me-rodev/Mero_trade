//+------------------------------------------------------------------+
//|                                            MeroTradeBridgeEA.mq5 |
//| Mero Trade v3.14 Bridge, Trade Mgmt, Economic Calendar & Feedback|
//+------------------------------------------------------------------+
#property copyright "Mero Trade Quantitative Platform"
#property version   "3.14"
#property strict

#include <Trade\Trade.mqh>

input int    InpTimerSeconds     = 3;          // Poll, BE/Trail & account sync interval (seconds)
input int    InpCandleRefreshSec = 60;         // Bar-change H1/H4 check interval (seconds)
input int    InpExportBars       = 2500;       // Historical H1/H4 bars to export
input long   InpMagicNumber      = 20261123;   // Mero Trade Magic Number
input bool   InpDemoOnly         = true;       // Block execution on Real accounts
input string InpBridgeFolder     = "mero_trade"; // Common\Files subfolder (use mero_trade_micro50 for $50 profile)
input bool   InpEnableBreakeven  = true;       // Move SL to Breakeven at +InpBreakevenR
input double InpBreakevenR       = 1.0;        // Profit R-multiple trigger for Breakeven
input bool   InpEnableTrailing   = true;       // Engage proportional ATR trailing stop
input double InpTrailStartR      = 1.3;        // Profit R-multiple trigger to start trailing
input double InpTrailDistanceR   = 0.8;        // Trailing distance as multiple of initial SL distance
input int    InpMaxHoldHours     = 36;         // Close stalled trades after N real open H1 bars (0=disabled)
input bool   InpCloseFinancialBeforeWeekend = false; // Prop-firm mode: close FX/Gold/US100 Friday 21:30 UTC

CTrade ExtTrade;
string ExtBridgeFolder         = "mero_trade";
string ExtInboxDir             = "mero_trade\\inbox";
string ExtAckDir               = "mero_trade\\ack";
string ExtLegacyInbox          = "mero_trade\\orders_inbox.csv";
string ExtLegacyAck            = "mero_trade\\orders_ack.csv";
string ExtAccountStateFile     = "mero_trade\\account_state.csv";
string ExtOpenPositionsFile    = "mero_trade\\open_positions.csv";
string ExtSymbolSpecsFile      = "mero_trade\\symbol_specs.csv";
string ExtClosedTradesFile     = "mero_trade\\closed_trades.csv";
string ExtEconomicCalendarFile = "mero_trade\\economic_calendar.csv";

string SymbolsToExport[] = {
   "XAUUSD",
   "EURUSD",
   "US100",
   "USDJPY",
   "GBPUSD",
   "EURJPY",
   "GBPJPY",
   "Volatility 10 Index",
   "Volatility 10 (1s) Index",
   "Volatility 25 Index",
   "Volatility 25 (1s) Index",
   "Volatility 50 Index",
   "Volatility 50 (1s) Index",
   "Volatility 75 Index",
   "Volatility 75 (1s) Index",
   "Volatility 100 Index",
   "Volatility 100 (1s) Index",
   "Boom 300 Index",
   "Crash 300 Index",
   "Boom 500 Index",
   "Crash 500 Index",
   "Boom 1000 Index",
   "Crash 1000 Index",
   "Step Index",
   "Jump 10 Index",
   "Jump 25 Index",
   "Jump 50 Index",
   "Jump 75 Index",
   "Jump 100 Index"
};

string CanonicalNames[] = {
   "XAUUSD",
   "EURUSD",
   "US100",
   "USDJPY",
   "GBPUSD",
   "EURJPY",
   "GBPJPY",
   "R_10",
   "1HZ10V",
   "R_25",
   "1HZ25V",
   "R_50",
   "1HZ50V",
   "R_75",
   "1HZ75V",
   "R_100",
   "1HZ100V",
   "BOOM300N",
   "CRASH300N",
   "BOOM500",
   "CRASH500",
   "BOOM1000",
   "CRASH1000",
   "stpRNG",
   "JD10",
   "JD25",
   "JD50",
   "JD75",
   "JD100"
};

datetime ExtLastH1BarTime[];
datetime ExtLastH4BarTime[];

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
      string nasAliases[] = {"US Tech 100", "USTEC", "NAS100", "NDX"};
      for(int j = 0; j < ArraySize(nasAliases); j++)
      {
         if(SymbolSelect(nasAliases[j], true))
            return nasAliases[j];
      }
   }
   else if(canonical == "BOOM300N")
   {
      string b300Aliases[] = {"Boom 300 Index", "Boom 300", "BOOM300"};
      for(int j = 0; j < ArraySize(b300Aliases); j++)
      {
         if(SymbolSelect(b300Aliases[j], true))
            return b300Aliases[j];
      }
   }
   else if(canonical == "CRASH300N")
   {
      string c300Aliases[] = {"Crash 300 Index", "Crash 300", "CRASH300"};
      for(int j = 0; j < ArraySize(c300Aliases); j++)
      {
         if(SymbolSelect(c300Aliases[j], true))
            return c300Aliases[j];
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
   if(brokerSym == "Boom 300" || brokerSym == "BOOM300")
      return "BOOM300N";
   if(brokerSym == "Crash 300" || brokerSym == "CRASH300")
      return "CRASH300N";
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
//| Export live symbol spreads, tick values, and lot constraints     |
//+------------------------------------------------------------------+
void ExportSymbolSpecs()
{
   int hSpec = FileOpen(ExtSymbolSpecsFile, FILE_WRITE|FILE_CSV|FILE_ANSI|FILE_COMMON, ',');
   if(hSpec == INVALID_HANDLE)
      return;

   FileWrite(hSpec, "canonical_symbol", "broker_symbol", "bid", "ask", "spread_points", "point", "digits", "tick_value", "tick_size", "contract_size", "min_lot", "lot_step", "max_lot");
   for(int i = 0; i < ArraySize(CanonicalNames); i++)
   {
      string canonSym = CanonicalNames[i];
      string brokerSym = ResolveBrokerSymbol(canonSym);
      if(brokerSym == "")
         continue;

      double bid          = SymbolInfoDouble(brokerSym, SYMBOL_BID);
      double ask          = SymbolInfoDouble(brokerSym, SYMBOL_ASK);
      double point        = SymbolInfoDouble(brokerSym, SYMBOL_POINT);
      int    digits       = (int)SymbolInfoInteger(brokerSym, SYMBOL_DIGITS);
      double spreadPts    = MathMax(0.0, ask - bid);
      double tickValue    = SymbolInfoDouble(brokerSym, SYMBOL_TRADE_TICK_VALUE);
      double tickSize     = SymbolInfoDouble(brokerSym, SYMBOL_TRADE_TICK_SIZE);
      double contractSize = SymbolInfoDouble(brokerSym, SYMBOL_TRADE_CONTRACT_SIZE);
      double minVol       = SymbolInfoDouble(brokerSym, SYMBOL_VOLUME_MIN);
      double stepVol      = SymbolInfoDouble(brokerSym, SYMBOL_VOLUME_STEP);
      double maxVol       = SymbolInfoDouble(brokerSym, SYMBOL_VOLUME_MAX);

      FileWrite(
         hSpec,
         canonSym,
         brokerSym,
         DoubleToString(bid, digits),
         DoubleToString(ask, digits),
         DoubleToString(spreadPts, digits),
         DoubleToString(point, 8),
         digits,
         DoubleToString(tickValue, 5),
         DoubleToString(tickSize, 8),
         DoubleToString(contractSize, 4),
         DoubleToString(minVol, 4),
         DoubleToString(stepVol, 4),
         DoubleToString(maxVol, 4)
      );
   }
   FileClose(hSpec);
}

//+------------------------------------------------------------------+
//| Export upcoming High/Medium Economic Calendar events in UTC       |
//+------------------------------------------------------------------+
void ExportEconomicCalendar()
{
   int hCal = FileOpen(ExtEconomicCalendarFile, FILE_WRITE|FILE_CSV|FILE_ANSI|FILE_COMMON, ',');
   if(hCal == INVALID_HANDLE)
      return;

   FileWrite(hCal, "event_id", "epoch", "currency", "impact", "title", "forecast", "previous", "actual");

   datetime serverNow = TimeTradeServer();
   if(serverNow <= 0)
      serverNow = TimeCurrent();
   datetime gmtNow = TimeGMT();
   long offsetSec = (gmtNow > 0 && serverNow > 0) ? (long)(serverNow - gmtNow) : 0;

   MqlCalendarValue values[];
   int count = CalendarValueHistory(values, serverNow - 7200, serverNow + (72 * 3600));
   for(int i = 0; i < count; i++)
   {
      MqlCalendarEvent ev;
      if(!CalendarEventById(values[i].event_id, ev))
         continue;
      MqlCalendarCountry country;
      if(!CalendarCountryById(ev.country_id, country))
         continue;

      string cur = country.currency;
      if(cur != "USD" && cur != "EUR" && cur != "GBP" && cur != "JPY")
         continue;

      string impStr = "";
      if(ev.importance == CALENDAR_IMPORTANCE_HIGH)
         impStr = "HIGH";
      else if(ev.importance == CALENDAR_IMPORTANCE_MODERATE)
         impStr = "MEDIUM";
      else
         continue;

      string title = ev.name;
      StringReplace(title, ",", " ");
      long utcEpoch = (long)values[i].time - offsetSec;

      string fStr = (values[i].forecast_value != LONG_MIN) ? DoubleToString((double)values[i].forecast_value / 1000000.0, 2) : "";
      string pStr = (values[i].prev_value != LONG_MIN) ? DoubleToString((double)values[i].prev_value / 1000000.0, 2) : "";
      string aStr = (values[i].actual_value != LONG_MIN) ? DoubleToString((double)values[i].actual_value / 1000000.0, 2) : "";

      FileWrite(hCal, (long)values[i].id, utcEpoch, cur, impStr, title, fStr, pStr, aStr);
   }
   FileClose(hCal);
}

//+------------------------------------------------------------------+
//| Export closed Mero Trade deals (last 60 days) for live feedback  |
//+------------------------------------------------------------------+
void ExportClosedTrades()
{
   datetime toTime   = TimeCurrent() + 3600;
   datetime fromTime = TimeCurrent() - (60 * 86400);
   if(!HistorySelect(fromTime, toTime))
      return;

   int totalDeals = HistoryDealsTotal();
   ulong  posIds[];
   string posOrders[];
   int    posCount = 0;

   // Pass 1: Map POSITION_ID -> original entry order comment ("MeroTrade:MERO-...")
   for(int i = 0; i < totalDeals; i++)
   {
      ulong dTicket = HistoryDealGetTicket(i);
      if(dTicket == 0 || HistoryDealGetInteger(dTicket, DEAL_MAGIC) != InpMagicNumber)
         continue;
      if(HistoryDealGetInteger(dTicket, DEAL_ENTRY) != DEAL_ENTRY_IN)
         continue;

      ulong  pId  = (ulong)HistoryDealGetInteger(dTicket, DEAL_POSITION_ID);
      string cmt  = HistoryDealGetString(dTicket, DEAL_COMMENT);
      StringReplace(cmt, "MeroTrade:", "");
      StringReplace(cmt, ",", " ");
      if(pId > 0)
      {
         if(cmt == "")
            cmt = "MT5POS-" + IntegerToString((long)pId);
         ArrayResize(posIds, posCount + 1);
         ArrayResize(posOrders, posCount + 1);
         posIds[posCount] = pId;
         posOrders[posCount] = cmt;
         posCount++;
      }
   }

   int hClosed = FileOpen(ExtClosedTradesFile, FILE_WRITE|FILE_CSV|FILE_ANSI|FILE_COMMON, ',');
   if(hClosed == INVALID_HANDLE)
      return;

   FileWrite(hClosed, "deal_ticket", "epoch", "order_id", "canonical_symbol", "side", "volume", "price_close", "profit", "swap", "commission", "close_reason");

   // Pass 2: Export exit deals attributed back to their original Mero Trade order ID
   for(int i = 0; i < totalDeals; i++)
   {
      ulong dTicket = HistoryDealGetTicket(i);
      if(dTicket == 0)
         continue;
      long entryType = HistoryDealGetInteger(dTicket, DEAL_ENTRY);
      if(entryType != DEAL_ENTRY_OUT && entryType != DEAL_ENTRY_OUT_BY)
         continue;

      long   dMagic   = HistoryDealGetInteger(dTicket, DEAL_MAGIC);
      ulong  pId      = (ulong)HistoryDealGetInteger(dTicket, DEAL_POSITION_ID);
      string orderId  = "";
      bool   matched  = (dMagic == InpMagicNumber);
      for(int k = 0; k < posCount; k++)
      {
         if(posIds[k] == pId)
         {
            orderId = posOrders[k];
            matched = true;
            break;
         }
      }
      if(!matched)
         continue;
      if(orderId == "")
      {
         orderId = HistoryDealGetString(dTicket, DEAL_COMMENT);
         StringReplace(orderId, "MeroTrade:", "");
         StringReplace(orderId, ",", " ");
      }
      if(orderId == "")
         orderId = "MT5POS-" + IntegerToString((long)pId);

      string brokerSym = HistoryDealGetString(dTicket, DEAL_SYMBOL);
      string canonSym  = ResolveCanonicalSymbol(brokerSym);
      int    digits    = (int)SymbolInfoInteger(brokerSym, SYMBOL_DIGITS);
      long   dType     = HistoryDealGetInteger(dTicket, DEAL_TYPE);
      string sideStr   = (dType == DEAL_TYPE_SELL) ? "BUY_CLOSED" : "SELL_CLOSED";
      double vol       = HistoryDealGetDouble(dTicket, DEAL_VOLUME);
      double pClose    = HistoryDealGetDouble(dTicket, DEAL_PRICE);
      double profit    = HistoryDealGetDouble(dTicket, DEAL_PROFIT);
      double swap      = HistoryDealGetDouble(dTicket, DEAL_SWAP);
      double comm      = HistoryDealGetDouble(dTicket, DEAL_COMMISSION);
      long   reason    = HistoryDealGetInteger(dTicket, DEAL_REASON);

      string reasonStr = "MANUAL_OR_EA";
      if(reason == DEAL_REASON_SL)
         reasonStr = "SL";
      else if(reason == DEAL_REASON_TP)
         reasonStr = "TP";
      else if(reason == DEAL_REASON_SO)
         reasonStr = "STOP_OUT";

      FileWrite(
         hClosed,
         (long)dTicket,
         (long)HistoryDealGetInteger(dTicket, DEAL_TIME),
         orderId,
         canonSym,
         sideStr,
         DoubleToString(vol, 4),
         DoubleToString(pClose, digits),
         DoubleToString(profit, 2),
         DoubleToString(swap, 2),
         DoubleToString(comm, 2),
         reasonStr
      );
   }
   FileClose(hClosed);
}

//+------------------------------------------------------------------+
//| Active Trade Management: Breakeven, ATR Trail & 24h Time-Stop    |
//+------------------------------------------------------------------+
void ManageOpenPositions()
{
   datetime now = TimeCurrent();
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0 || PositionGetInteger(POSITION_MAGIC) != InpMagicNumber)
         continue;

      string sym      = PositionGetString(POSITION_SYMBOL);
      if(SymbolInfoInteger(sym, SYMBOL_TRADE_MODE) != SYMBOL_TRADE_MODE_FULL)
         continue;
      MqlTick lastTick;
      if(!SymbolInfoTick(sym, lastTick) || (TimeCurrent() - lastTick.time) > 300)
         continue;
      long   posType  = PositionGetInteger(POSITION_TYPE);
      double pOpen    = PositionGetDouble(POSITION_PRICE_OPEN);
      double sl       = PositionGetDouble(POSITION_SL);
      double tp       = PositionGetDouble(POSITION_TP);
      datetime openTs = (datetime)PositionGetInteger(POSITION_TIME);

      if(tp <= 0.0)
         continue;

      double initialR = MathAbs(tp - pOpen) / 2.0;
      double point    = SymbolInfoDouble(sym, SYMBOL_POINT);
      if(point <= 0.0 || initialR <= point)
         continue;

      int    digits    = (int)SymbolInfoInteger(sym, SYMBOL_DIGITS);
      double ask       = SymbolInfoDouble(sym, SYMBOL_ASK);
      double bid       = SymbolInfoDouble(sym, SYMBOL_BID);
      double spreadPts = MathMax(0.0, ask - bid);
      double curPrice  = (posType == POSITION_TYPE_BUY) ? bid : ask;
      double curMove   = (posType == POSITION_TYPE_BUY) ? (curPrice - pOpen) : (pOpen - curPrice);
      double currentR  = curMove / initialR;

      if(InpCloseFinancialBeforeWeekend)
      {
         string canonSym = ResolveCanonicalSymbol(sym);
         if(canonSym == "EURUSD" || canonSym == "XAUUSD" || canonSym == "US100" || canonSym == "USDJPY" || canonSym == "GBPUSD" || canonSym == "EURJPY" || canonSym == "GBPJPY")
         {
            MqlDateTime gmtDt;
            TimeToStruct(TimeGMT(), gmtDt);
            if(gmtDt.day_of_week == 5 && (gmtDt.hour > 21 || (gmtDt.hour == 21 && gmtDt.min >= 30)))
            {
               ExtTrade.PositionClose(ticket);
               continue;
            }
         }
      }

      if(InpMaxHoldHours > 0 && openTs > 0 && currentR < 0.5 && spreadPts <= (0.20 * initialR))
      {
         int openBarsHeld = Bars(sym, PERIOD_H1, openTs, now) - 1;
         if(openBarsHeld >= InpMaxHoldHours)
         {
            ExtTrade.PositionClose(ticket);
            continue;
         }
      }

      int    stopsLvl   = (int)SymbolInfoInteger(sym, SYMBOL_TRADE_STOPS_LEVEL);
      int    freezeLvl  = (int)SymbolInfoInteger(sym, SYMBOL_TRADE_FREEZE_LEVEL);
      double minDist    = (double)(MathMax(stopsLvl, freezeLvl) + 3) * point;
      double newSl      = sl;

      if(posType == POSITION_TYPE_BUY)
      {
         if(InpEnableBreakeven && currentR >= InpBreakevenR)
         {
            double beSl = NormalizeDouble(pOpen + MathMin(spreadPts, 0.1 * initialR), digits);
            if(beSl > newSl && beSl < (bid - minDist))
               newSl = beSl;
         }
         if(InpEnableTrailing && currentR >= InpTrailStartR)
         {
            double trailCand = NormalizeDouble(bid - (InpTrailDistanceR * initialR), digits);
            if(trailCand > newSl && trailCand < (bid - minDist))
               newSl = trailCand;
         }
         if(newSl > (sl + 2.0 * point))
            ExtTrade.PositionModify(ticket, newSl, tp);
      }
      else if(posType == POSITION_TYPE_SELL)
      {
         if(InpEnableBreakeven && currentR >= InpBreakevenR)
         {
            double beSl = NormalizeDouble(pOpen - MathMin(spreadPts, 0.1 * initialR), digits);
            if((newSl == 0.0 || beSl < newSl) && beSl > (ask + minDist))
               newSl = beSl;
         }
         if(InpEnableTrailing && currentR >= InpTrailStartR)
         {
            double trailCand = NormalizeDouble(ask + (InpTrailDistanceR * initialR), digits);
            if((newSl == 0.0 || trailCand < newSl) && trailCand > (ask + minDist))
               newSl = trailCand;
         }
         if(newSl > 0.0 && (sl == 0.0 || newSl < (sl - 2.0 * point)))
            ExtTrade.PositionModify(ticket, newSl, tp);
      }
   }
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
   long   createdEpoch = 0;
   if(!FileIsEnding(hIn))
      slDist = StringToDouble(FileReadString(hIn));
   if(!FileIsEnding(hIn))
      tpDist = StringToDouble(FileReadString(hIn));
   if(!FileIsEnding(hIn))
      createdEpoch = (long)StringToInteger(FileReadString(hIn));

   FileClose(hIn);
   FileDelete(relPath, FILE_COMMON);

   if(orderId == "" || IsOrderProcessed(orderId))
      return;
   MarkOrderProcessed(orderId);

   if(cmd != "KILL_SWITCH" && createdEpoch > 0 && (TimeGMT() - createdEpoch) > 180)
   {
      WriteOrderAck(orderId, cmd, sym, "EXPIRED_STALE_INBOX");
      return;
   }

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
   string bridgeSub = InpBridgeFolder;
   StringTrimLeft(bridgeSub);
   StringTrimRight(bridgeSub);
   if(bridgeSub == "")
      bridgeSub = "mero_trade";
   ExtBridgeFolder         = bridgeSub;
   ExtInboxDir             = bridgeSub + "\\inbox";
   ExtAckDir               = bridgeSub + "\\ack";
   ExtLegacyInbox          = bridgeSub + "\\orders_inbox.csv";
   ExtLegacyAck            = bridgeSub + "\\orders_ack.csv";
   ExtAccountStateFile     = bridgeSub + "\\account_state.csv";
   ExtOpenPositionsFile    = bridgeSub + "\\open_positions.csv";
   ExtSymbolSpecsFile      = bridgeSub + "\\symbol_specs.csv";
   ExtClosedTradesFile     = bridgeSub + "\\closed_trades.csv";
   ExtEconomicCalendarFile = bridgeSub + "\\economic_calendar.csv";

   FolderCreate(ExtBridgeFolder, FILE_COMMON);
   FolderCreate(ExtInboxDir, FILE_COMMON);
   FolderCreate(ExtAckDir, FILE_COMMON);

   for(int i = 0; i < 64; i++)
      ExtProcessedIds[i] = "";

   int symCount = ArraySize(SymbolsToExport);
   ArrayResize(ExtLastH1BarTime, symCount);
   ArrayResize(ExtLastH4BarTime, symCount);
   ArrayInitialize(ExtLastH1BarTime, 0);
   ArrayInitialize(ExtLastH4BarTime, 0);

   ExtTrade.SetExpertMagicNumber(InpMagicNumber);
   for(int i = 0; i < symCount; i++)
   {
      string brokerSym = ResolveBrokerSymbol(CanonicalNames[i]);
      if(brokerSym != "")
      {
         ExportHistory(brokerSym, CanonicalNames[i], PERIOD_H1, "H1");
         ExportHistory(brokerSym, CanonicalNames[i], PERIOD_H4, "H4");
         ExtLastH1BarTime[i] = iTime(brokerSym, PERIOD_H1, 0);
         ExtLastH4BarTime[i] = iTime(brokerSym, PERIOD_H4, 0);
      }
   }
   ExportSymbolSpecs();
   ExportAccountAndPositions();
   ExportClosedTrades();
   ExportEconomicCalendar();
   EventSetTimer(InpTimerSeconds);
   Print("MeroTradeBridgeEA v3.14 initialized (", ExtBridgeFolder, "). 29 symbols, BE/Trailing/36h-BarStop, live specs, Calendar & feedback active.");
   return(INIT_SUCCEEDED);
}

void OnDeinit(const int reason)
{
   EventKillTimer();
}

void OnTimer()
{
   static datetime lastH1Check      = 0;
   static datetime lastH1Heartbeat  = 0;
   static datetime lastH4Check      = 0;
   static datetime lastH4Heartbeat  = 0;
   static datetime lastSpecExport   = 0;
   static datetime lastClosedExport = 0;
   static datetime lastCalExport    = 0;

   ProcessOrderInbox();
   ManageOpenPositions();
   ExportAccountAndPositions();

   datetime now = TimeCurrent();
   if(lastSpecExport == 0 || (now - lastSpecExport) >= 15)
   {
      ExportSymbolSpecs();
      lastSpecExport = now;
   }
   if(lastClosedExport == 0 || (now - lastClosedExport) >= 30)
   {
      ExportClosedTrades();
      lastClosedExport = now;
   }
   if(lastCalExport == 0 || (now - lastCalExport) >= 900)
   {
      ExportEconomicCalendar();
      lastCalExport = now;
   }
   if(lastH1Check == 0 || (now - lastH1Check) >= InpCandleRefreshSec)
   {
      bool doHeartbeatH1 = (lastH1Heartbeat == 0 || (now - lastH1Heartbeat) >= 300);
      for(int i = 0; i < ArraySize(SymbolsToExport); i++)
      {
         string brokerSym = ResolveBrokerSymbol(CanonicalNames[i]);
         if(brokerSym == "")
            continue;
         datetime curBarH1 = iTime(brokerSym, PERIOD_H1, 0);
         if(doHeartbeatH1 || (curBarH1 > 0 && curBarH1 != ExtLastH1BarTime[i]))
         {
            ExportHistory(brokerSym, CanonicalNames[i], PERIOD_H1, "H1");
            ExtLastH1BarTime[i] = curBarH1;
         }
      }
      if(doHeartbeatH1)
         lastH1Heartbeat = now;
      lastH1Check = now;
   }
   if(lastH4Check == 0 || (now - lastH4Check) >= InpCandleRefreshSec)
   {
      bool doHeartbeatH4 = (lastH4Heartbeat == 0 || (now - lastH4Heartbeat) >= 900);
      for(int i = 0; i < ArraySize(SymbolsToExport); i++)
      {
         string brokerSym = ResolveBrokerSymbol(CanonicalNames[i]);
         if(brokerSym == "")
            continue;
         datetime curBarH4 = iTime(brokerSym, PERIOD_H4, 0);
         if(doHeartbeatH4 || (curBarH4 > 0 && curBarH4 != ExtLastH4BarTime[i]))
         {
            ExportHistory(brokerSym, CanonicalNames[i], PERIOD_H4, "H4");
            ExtLastH4BarTime[i] = curBarH4;
         }
      }
      if(doHeartbeatH4)
         lastH4Heartbeat = now;
      lastH4Check = now;
   }
}
//+------------------------------------------------------------------+
