// Adaptive VWAP presentation only. No indicator-side estimators or broker queries.
#property indicator_chart_window
#property indicator_plots 0

input string FrameFile="adaptive_overlay.frame";
input bool AllowArchivePreview=false;
input bool SyntheticNotebook=false;
input bool AllowProvisionalShadow=false;
input string PreviewChartSymbol="VWAP_P7_PREVIEW";
input int ArchivePreviewTTLSeconds=900;
input int ArchiveHistoryMinutes=15;
input bool FullSessionHistory=true;
input int ShadowPacketTTLSeconds=5;
input int GhostPastMinutes=10;
input int GhostFutureMinutes=10;
input int GhostLineWidth=1;
input bool ShowGhostLegend=true;
input bool ShowMarketContext=true;
input bool ShowRegime=true;
input bool ShowRegimeProbabilities=true;
input bool ShowVolatilityOutlook=true;
input bool ShowSetupEligibility=true;
input bool ShowActivity=true;
input bool ShowGhostLabels=true;
input int GhostLegendYOffset=112;
input int ContextBottomInset=20;  // Increase to raise the lower-left panel
input int TableXOffset=205;
input int TableYOffset=22;
input int TableRowGap=16;
input int TableFontSize=10;
input color TableTextColor=clrWhite;
input color ColorVWAP=clrDodgerBlue;
input color ColorBand1=clrLimeGreen;
input color ColorBand2=clrOrange;
input color ColorBand3=clrRed;
input color ColorGhostGreen=C'157,236,213';
input color ColorGhostOrange=C'255,208,163';
input color ColorGhostRed=C'255,159,176';
input color ColorSessionLabel=clrMediumPurple;
input color ColorMoveUp=clrLimeGreen;
input color ColorMoveDown=clrTomato;
input color ColorMoveFlat=clrSilver;

string prefix="P7_ADAPT_";
string last_session="",last_mode="",last_candidate="";
long last_sequence=-1,last_watermark=-1,last_generated=-1;

bool Numeric(string s,bool integer=false)
{
   int n=StringLen(s),i=0,digits=0,dots=0;
   if(n<1 || n>26) return false;
   if(StringGetCharacter(s,0)==45) i++;
   for(;i<n;i++)
   {
      ushort c=StringGetCharacter(s,i);
      if(c==46 && !integer && dots==0) { dots++; continue; }
      if(c<48 || c>57) return false;
      digits++;
   }
   return digits>0;
}

bool Positive(string s)
{
   if(!Numeric(s)) return false;
   double v=StringToDouble(s);
   return MathIsValidNumber(v) && v>0;
}

bool HexId(string s)
{
   if(StringLen(s)!=64) return false;
   for(int i=0;i<64;i++)
   {
      ushort c=StringGetCharacter(s,i);
      if(!((c>=48 && c<=57)||(c>=97 && c<=102))) return false;
   }
   return true;
}

string history_stamp="";

void Hide(string why)
{
   history_stamp="";
   ObjectsDeleteAll(0,prefix);
   Comment("Adaptive VWAP: "+why);
   ChartRedraw();
}

string Pretty(string s)
{
   StringReplace(s,"UP ","▲ ");
   StringReplace(s," DN "," ▼ ");
   StringReplace(s,"FLAT ","• ");
   StringReplace(s,"+3s","+3σ");
   StringReplace(s,"+2s","+2σ");
   StringReplace(s,"+1s","+1σ");
   StringReplace(s,"-3s","-3σ");
   StringReplace(s,"-2s","-2σ");
   StringReplace(s,"-1s","-1σ");
   StringReplace(s,"S5 VWAP","Σ5 VWAP");
   if(StringLen(s)>=2 && StringSubstr(s,StringLen(s)-2)=="UP") s=StringSubstr(s,0,StringLen(s)-2)+"▲";
   if(StringLen(s)>=2 && StringSubstr(s,StringLen(s)-2)=="DN") s=StringSubstr(s,0,StringLen(s)-2)+"▼";
   if(StringLen(s)>=4 && StringSubstr(s,StringLen(s)-4)=="FLAT") s=StringSubstr(s,0,StringLen(s)-4)+"•";
   return s;
}

color MoveColor(string text,color fallback)
{
   if(StringFind(text,"UP")>=0) return ColorMoveUp;
   if(StringFind(text,"DN")>=0) return ColorMoveDown;
   if(StringFind(text,"FLAT")>=0) return ColorMoveFlat;
   return fallback;
}

color FadeGhost(color clr)
{
   uint a=(uint)clr,b=(uint)ChartGetInteger(0,CHART_COLOR_BACKGROUND,0);
   uint r=(uint)MathRound(.95*(a&255)+.05*(b&255));
   uint g=(uint)MathRound(.95*((a>>8)&255)+.05*((b>>8)&255));
   uint bl=(uint)MathRound(.95*((a>>16)&255)+.05*((b>>16)&255));
   return (color)(r|(g<<8)|(bl<<16));
}

void Label(string key,string s,int x,int y,color clr,int size,bool left=false)
{
   string name=prefix+key;
   if(ObjectFind(0,name)<0 && !ObjectCreate(0,name,OBJ_LABEL,0,0,0)) return;
   ObjectSetInteger(0,name,OBJPROP_CORNER,left?CORNER_LEFT_UPPER:CORNER_RIGHT_UPPER);
   ObjectSetInteger(0,name,OBJPROP_ANCHOR,ANCHOR_LEFT_UPPER);
   ObjectSetInteger(0,name,OBJPROP_XDISTANCE,x);
   ObjectSetInteger(0,name,OBJPROP_YDISTANCE,y);
   ObjectSetInteger(0,name,OBJPROP_COLOR,clr);
   ObjectSetInteger(0,name,OBJPROP_FONTSIZE,size);
   ObjectSetString(0,name,OBJPROP_FONT,"Consolas");
   // Headings like SETUP ELIGIBILITY must bypass movement substitutions.
   ObjectSetString(0,name,OBJPROP_TEXT,left?s:Pretty(s));
   ObjectSetInteger(0,name,OBJPROP_SELECTABLE,false);
   ObjectSetInteger(0,name,OBJPROP_HIDDEN,true);
}

// Current rays and completed horizontal segments use the same drawing routine.
bool ArchiveLevel(string key,double price,datetime start,color clr,ENUM_LINE_STYLE style,int width=1)
{
   string name=prefix+"SOLID_SLOT_"+key;
   bool ray=StringFind(key,"H_")!=0;
   datetime stop=start+60;
   // Completed slots have unique times. The seven current rays keep their IDs.
   if(!ray || ObjectFind(0,name)<0)
   {
      if(!ObjectCreate(0,name,OBJ_TREND,0,start,price,stop,price)) return false;
   }
   else if(!ObjectMove(0,name,0,start,price) || !ObjectMove(0,name,1,stop,price))
      return false;
   if(!ObjectSetInteger(0,name,OBJPROP_RAY_LEFT,false) ||
      !ObjectSetInteger(0,name,OBJPROP_RAY_RIGHT,ray)) return false;
   return ObjectSetInteger(0,name,OBJPROP_COLOR,clr) &&
          ObjectSetInteger(0,name,OBJPROP_WIDTH,width) &&
          ObjectSetInteger(0,name,OBJPROP_STYLE,style) &&
          ObjectSetInteger(0,name,OBJPROP_BACK,true) &&
          ObjectSetInteger(0,name,OBJPROP_SELECTABLE,false) &&
          ObjectSetInteger(0,name,OBJPROP_HIDDEN,true);
}

bool GhostLine(string key,double p,datetime at,color clr,ENUM_LINE_STYLE style)
{
   string name=prefix+"GHOST_"+key;
   datetime from=at-GhostPastMinutes*60,to=at+GhostFutureMinutes*60;
   if(ObjectFind(0,name)<0 && !ObjectCreate(0,name,OBJ_TREND,0,from,p,to,p)) return false;
   return ObjectMove(0,name,0,from,p) && ObjectMove(0,name,1,to,p) &&
          ObjectSetInteger(0,name,OBJPROP_WIDTH,GhostLineWidth) &&
          ObjectSetInteger(0,name,OBJPROP_STYLE,GhostLineWidth==1?style:STYLE_SOLID) &&
          ObjectSetInteger(0,name,OBJPROP_COLOR,FadeGhost(clr)) &&
          ObjectSetInteger(0,name,OBJPROP_RAY_LEFT,false) &&
          ObjectSetInteger(0,name,OBJPROP_RAY_RIGHT,false) &&
          ObjectSetInteger(0,name,OBJPROP_BACK,true) &&
          ObjectSetInteger(0,name,OBJPROP_SELECTABLE,false) &&
          ObjectSetInteger(0,name,OBJPROP_HIDDEN,true);
}

int legendBottom=0,legendRight=0,deskTop=0,deskRight=0;

int Pixels(int value)
{
   return (int)MathCeil(value*MathMax(96.0,(double)TerminalInfoInteger(TERMINAL_SCREEN_DPI))/96.0);
}

int LeftClearance()
{
   // Reserve the controls and the status comment without changing any chart settings.
   return Pixels(ChartGetInteger(0,CHART_SHOW_ONE_CLICK)!=0?148:112);
}

// Labels are anchored to the exact boundary price at the finite segment end.
// Prefer the inner pair when screen-space labels would collide; all six
// quantiles remain available in the independent upper-left legend.
void GhostLabels(string &f[],datetime at,color &ghosts[],string &quantiles[])
{
   datetime to=at+GhostFutureMinutes*60;
   int order[6]={2,3,1,4,0,5};
   int used_y[6],n=0;
   int spacing=Pixels(16),labelWidth=Pixels(52);
   int tableBottom=TableYOffset+13*TableRowGap+Pixels(30);
   int tableWidth=TableXOffset+Pixels(12);
   int w=(int)ChartGetInteger(0,CHART_WIDTH_IN_PIXELS,0);
   int h=(int)ChartGetInteger(0,CHART_HEIGHT_IN_PIXELS,0);
   for(int k=0;k<6;k++)
   {
      int i=order[k];
      string name=prefix+"GHOST_"+IntegerToString(i)+"_LABEL";
      double p=StringToDouble(f[23+i]);
      int px=0,py=0;
      bool visible=ShowGhostLabels && ChartTimePriceToXY(0,0,to,p,px,py)
                   && px>=0 && px+labelWidth<w && py>=spacing && py<h-spacing;
      if(visible && ((px<legendRight && py-spacing<legendBottom) ||
                     (deskRight>0 && px<deskRight && py+spacing>deskTop) ||
                     (px+labelWidth>w-tableWidth && py-spacing<tableBottom))) visible=false;
      if(visible)
      {
         for(int j=0;j<n;j++)
            if(MathAbs(py-used_y[j])<spacing) { visible=false; break; }
      }
      if(!visible) { ObjectDelete(0,name); continue; }
      if(ObjectFind(0,name)<0 && !ObjectCreate(0,name,OBJ_TEXT,0,to,p)) continue;
      ObjectMove(0,name,0,to,p);
      ObjectSetString(0,name,OBJPROP_TEXT,quantiles[i]);
      ObjectSetString(0,name,OBJPROP_FONT,"Consolas");
      ObjectSetInteger(0,name,OBJPROP_FONTSIZE,9);
      ObjectSetInteger(0,name,OBJPROP_COLOR,ghosts[i]);
      ObjectSetInteger(0,name,OBJPROP_ANCHOR,ANCHOR_LEFT);
      ObjectSetInteger(0,name,OBJPROP_BACK,false);
      ObjectSetInteger(0,name,OBJPROP_SELECTABLE,false);
      ObjectSetInteger(0,name,OBJPROP_HIDDEN,true);
      used_y[n++]=py;
   }
}

bool ValidSteps(string &f[],int size)
{
   if(f[12]!="1" || size>(f[0]=="P7OV3"?7006:286) || (size-46)%8!=0)
      return false;
   if(StringLen(f[14])!=13 || !Numeric(f[14],true)) return false;
   long active=StringToInteger(f[14]);
   if(active<=0 || active%60000!=0) return false;
   long prior=active-(f[0]=="P7OV3"?871:31)*60000;
   for(int k=45;k<size-1;k+=8)
   {
      if(StringLen(f[k])!=13 || !Numeric(f[k],true)) return false;
      long at=StringToInteger(f[k]);
      if(at<=prior || at>=active || at%60000!=0) return false;
      prior=at;
      for(int i=1;i<=7;i++) if(!Positive(f[k+i])) return false;
      for(int i=3;i<=7;i++)
         if(StringToDouble(f[k+i])<=StringToDouble(f[k+i-1])) return false;
      double centre=StringToDouble(f[k+1]);
      if(centre<=StringToDouble(f[k+4]) || centre>=StringToDouble(f[k+5]))
         return false;
   }
   return true;
}

bool RenderHistory(string &f[],color &bands[],ENUM_LINE_STYLE &styles[])
{
   static int previousSlots=0;
   string stamp="";
   int firstSlot=45;
   long lower=StringToInteger(f[14])-ArchiveHistoryMinutes*60000;
   int size=ArraySize(f);
   if(FullSessionHistory) lower=0;
   if((f[0]=="P7OV2" || f[0]=="P7OV3") && (FullSessionHistory || ArchiveHistoryMinutes>0))
   {
      // Encode the active row exactly like a completed slot, with a final delimiter.
      // The next publication must contain this entire prefix to reuse any objects.
      stamp=f[0]+"|"+f[1]+"|"+f[2]+"|"+f[3]+"|"+f[7]+"|"+f[11]+"|";
      for(int i=45;i<size-1;i++) stamp+=f[i]+"|";
      stamp+=f[14]+"|";
      for(int j=16;j<=22;j++) stamp+=f[j]+"|";
   }
   if(stamp==history_stamp) return true;
   int slots=(size-46)/8;
   bool appendOnly=(FullSessionHistory && history_stamp!="" &&
                    slots>previousSlots && StringFind(stamp,history_stamp)==0);
   if(appendOnly)
      firstSlot+=8*previousSlots;
   else if(ObjectsDeleteAll(0,prefix+"SOLID_SLOT_H_")<0)
      return false;
   history_stamp="";
   previousSlots=0;
   if(stamp=="") return true;
   for(int k=firstSlot;k<size-1;k+=8)
   {
      long at=StringToInteger(f[k]);
      if(at<lower) continue;
      datetime start=(datetime)(at/1000+StringToInteger(f[7])*60);
      string key="H_"+f[k]+"_";
      if(!ArchiveLevel(key+"VW",StringToDouble(f[k+1]),start,ColorVWAP,STYLE_SOLID,2))
         return false;
      for(int i=0;i<6;i++)
         if(!ArchiveLevel(key+IntegerToString(i),StringToDouble(f[k+2+i]),
                          start,bands[i],styles[i])) return false;
      // Join only consecutive effective publications, including the last to the active ray.
      bool finalSlot=(k+8==size-1);
      int nextTime=finalSlot?14:k+8;
      int nextValue=finalSlot?16:k+9;
      if(StringToInteger(f[nextTime])!=at+60000) continue;
      datetime boundary=start+60;
      for(int j=0;j<7;j++)
      {
         double oldPrice=StringToDouble(f[k+1+j]);
         double newPrice=StringToDouble(f[nextValue+j]);
         if(oldPrice==newPrice) continue;
         string id=prefix+"SOLID_SLOT_"+key+"J"+IntegerToString(j);
         color ink=ColorVWAP;
         if(j>0) ink=bands[j-1];
         if(!ObjectCreate(0,id,OBJ_TREND,0,boundary,oldPrice,boundary,newPrice) ||
            !ObjectSetInteger(0,id,OBJPROP_RAY_LEFT,false) ||
            !ObjectSetInteger(0,id,OBJPROP_RAY_RIGHT,false) ||
            !ObjectSetInteger(0,id,OBJPROP_BACK,true) ||
            !ObjectSetInteger(0,id,OBJPROP_SELECTABLE,false) ||
            !ObjectSetInteger(0,id,OBJPROP_COLOR,ink) ||
            !ObjectSetInteger(0,id,OBJPROP_HIDDEN,true) ||
            !ObjectSetInteger(0,id,OBJPROP_WIDTH,j==0?2:1)) return false;
      }
   }
   previousSlots=slots;
   history_stamp=stamp;
   return true;
}

string synKey="",synBars="",synDigest="",acceptedDigest="";
string outlook[];
string frameProblem="";
string shadowDigest="",lastShadowDigest="";
long shadowOpen=0,shadowFreshness=0;

bool ValidOutlook(string text,long cut,long opening=0)
{
   if(StringSplit(text,44,outlook)!=8) return false;
   for(int i=0;i<7;i++)
   {
      if(i==3 || outlook[i]=="NA") continue;
      string v=outlook[i];
      if(i>3 && StringSubstr(v,0,1)=="+") v=StringSubstr(v,1);
      if(!Numeric(v) || StringLen(v)>12) return false;
      double n=StringToDouble(v);
      if(!MathIsValidNumber(n) || (i<3 && n<0) || (i>3 && n< -100)) return false;
   }
   if((outlook[2]=="NA")!=(outlook[3]=="NA")) return false;
   if(outlook[2]=="NA" && outlook[6]!="NA") return false;
   if(outlook[1]=="NA" && (outlook[4]!="NA" || outlook[5]!="NA")) return false;
   // The worker supplies the NY opening instant. Validate the label only.
   if(opening>0 && outlook[3]!="NA")
   {
      if(cut<opening || cut>=opening+270*60000) return false;
      int minutes=570+15*(int)((cut-opening)/900000);
      if(outlook[3]!=StringFormat("%02d:%02d",minutes/60,minutes%60)) return false;
   }
   else if(outlook[3]!="NA")
   {
      if(cut<(long)D'2025.07.09 13:45:00'*1000) return false;
      string expected="09:45";
      if(cut>=(long)D'2025.07.09 14:00:00'*1000) expected="10:00";
      if(cut>=(long)D'2025.07.09 14:15:00'*1000) expected="10:15";
      if(outlook[3]!=expected) return false;
   }
   string note=outlook[7];
   if(note=="ABOVE" || note=="BELOW")
      return outlook[4]!="NA" && (note=="ABOVE"?StringToDouble(outlook[4])>0:StringToDouble(outlook[4])<0);
   return note=="NA" || note=="WIDER" || note=="NARROWER";
}

bool SyntheticChart()
{
   return !TerminalInfoInteger(TERMINAL_CONNECTED) && AllowArchivePreview && !AllowProvisionalShadow &&
          PreviewChartSymbol=="VWAP_P7_PREVIEW" && _Symbol==PreviewChartSymbol &&
          _Period==PERIOD_M1 && _Digits==2 && SymbolInfoInteger(_Symbol,SYMBOL_CUSTOM)!=0;
}

bool ReadSynthetic(string &text)
{
   if(!SyntheticChart()) return false;
   string parts[];
   if(StringSplit(text,35,parts)!=8 || parts[0]!="SYN2" || !HexId(parts[1])) return false;
   string core[];
   if(StringSplit(parts[5],124,core)<46 || core[0]!="P7OV3" || core[1]!="A" ||
      core[2]!="US100.cash" || core[3]!="2025-07-09" || core[11]!="archive" ||
      core[4]!=parts[2] || core[5]!=parts[3] || core[6]!=parts[4]) return false;
   if(!ValidOutlook(parts[7],StringToInteger(core[5]))) return false;
   synKey="SYN2#"+parts[1]+"#"+parts[2]+"#"+parts[3]+"#"+parts[4];
   synDigest=parts[1];
   synBars=parts[6];
   text=parts[5];
   return true;
}

bool SyncSynthetic(string &f[])
{
   if(!SyntheticChart() || synKey=="") return false;
   long batch=StringToInteger(f[4]),cut=StringToInteger(f[5]);
   long t0=(long)D'2025.07.09 11:30:00';
   long first=(t0+120*60)*1000;
   long last=(t0+166*60)*1000+5000;
   if(cut<first || cut>last || cut%5000!=0 ||
      (long)TimeGMT()*1000-StringToInteger(f[6])>15000) return false;
   // Batch counts vary with the launch and recovery history.
   int n=(int)((cut-t0*1000)/60000);
   if(batch<n+1 || batch>121+(cut-first)/5000 || f[12]!="1" ||
      StringToInteger(f[14])!=(t0+n*60)*1000) return false;
   if(f[13]=="1" && (StringToInteger(f[15])!=cut || f[44]!="GAUSS")) return false;
   if(last_sequence>=0 && ((batch==last_sequence && synDigest!=acceptedDigest) ||
      (batch>last_sequence && (cut<=last_watermark || synDigest==acceptedDigest)))) return false;
   string lines[];
   if(ArraySize(f)!=46+(n-120)*8) return false;
   for(int j=120;j<n;j++)
      if(StringToInteger(f[45+(j-120)*8])!=(t0+j*60)*1000) return false;
   if(StringSplit(synBars,59,lines)!=n) return false;
   MqlRates rates[];
   if(ArrayResize(rates,n)!=n) return false;
   for(int i=0;i<n;i++)
   {
      string a[];
      if(StringSplit(lines[i],44,a)!=6 || a[0]!=IntegerToString(t0+i*60) || a[5]!="60")
         return false;
      for(int k=1;k<=4;k++)
         if(!Positive(a[k]) || DoubleToString(StringToDouble(a[k]),2)!=a[k]) return false;
      rates[i].time=(datetime)(t0+i*60);
      rates[i].open=StringToDouble(a[1]);
      rates[i].high=StringToDouble(a[2]);
      rates[i].low=StringToDouble(a[3]);
      rates[i].close=StringToDouble(a[4]);
      rates[i].tick_volume=60;
      rates[i].real_volume=0;
      rates[i].spread=0;
      if(rates[i].low>MathMin(rates[i].open,rates[i].close) ||
         rates[i].high<MathMax(rates[i].open,rates[i].close)) return false;
   }
   if(!SeriesInfoInteger(_Symbol,PERIOD_M1,SERIES_SYNCHRONIZED)) return false;
   int count=Bars(_Symbol,PERIOD_M1);
   if(count<1 || count>n) return false;
   if(count>0)
   {
      MqlRates current[];
      if(CopyRates(_Symbol,PERIOD_M1,0,count,current)!=count) return false;
      for(int j=0;j<count;j++)
         if(current[j].time!=rates[j].time || current[j].tick_volume!=60 ||
            current[j].spread!=0 || current[j].real_volume!=0 ||
            MathAbs(current[j].open-rates[j].open)>0.000001 ||
            MathAbs(current[j].high-rates[j].high)>0.000001 ||
            MathAbs(current[j].low-rates[j].low)>0.000001 ||
            MathAbs(current[j].close-rates[j].close)>0.000001) return false;
   }
   if(count<n)
   {
      MqlRates extra[];
      if(ArrayCopy(extra,rates,0,count,n-count)!=n-count) return false;
      ResetLastError();
      int added=CustomRatesUpdate(_Symbol,extra);
      if(added!=n-count) Print("Synthetic M1 update failed: ",GetLastError());
      return false; // Wait for a separate timer pass to read back the bars.
   }
   return true;
}

void AckSynthetic()
{
   if(!SyntheticChart() || synKey=="") return;
   int h=FileOpen("VWAP_SYN2.ack",FILE_WRITE|FILE_TXT|FILE_ANSI|FILE_SHARE_READ);
   if(h==INVALID_HANDLE) return;
   FileWriteString(h,synKey+"#"+IntegerToString((long)TimeGMT()));
   FileClose(h);
}

// A response to a specific accepted cut. No settings or account data leave MT5.
void AckShadow(string &f[])
{
   if(SyntheticNotebook || !AllowProvisionalShadow || f[1]!="S" ||
      !TerminalInfoInteger(TERMINAL_CONNECTED) || _Symbol!=f[2] ||
      _Period!=PERIOD_M1 || !HexId(shadowDigest))
   {
      Hide("chart or connection changed during redraw");
      return;
   }
   long stamp=(long)TimeGMT();
   long now=stamp*1000;
   if(now>=shadowOpen+270*60000 ||
      now-StringToInteger(f[6])>ShadowPacketTTLSeconds*1000 ||
      now-StringToInteger(f[5])>StringToInteger(f[9])+shadowFreshness)
   {
      Hide("publication expired during redraw | levels hidden");
      return;
   }
   string msg="P9ACK1#"+f[3]+"#"+f[11]+"#"+shadowDigest+"#"+f[4]+"#"+
              f[5]+"#"+f[6]+"#"+IntegerToString(stamp);
   int h=FileOpen("VWAP_P9S1.ack",FILE_WRITE|FILE_TXT|FILE_ANSI|FILE_SHARE_READ);
   if(h==INVALID_HANDLE)
   {
      Comment("Adaptive VWAP | provisional chart | cannot write acknowledgement");
      return;
   }
   uint written=FileWriteString(h,msg);
   FileClose(h);
   if(written!=(uint)StringLen(msg))
      Comment("Adaptive VWAP | provisional chart | incomplete acknowledgement");
}

bool ReadFrame(string &f[])
{
   frameProblem="frame rejected | check notebook status and indicator settings";
   if(SyntheticNotebook && !SyntheticChart()) return false;
   string sourceFile=SyntheticNotebook?"VWAP_SYN2.frame":FrameFile;
   int h=FileOpen(sourceFile,FILE_READ|FILE_TXT|FILE_ANSI|FILE_SHARE_READ|FILE_SHARE_WRITE);
   if(h==INVALID_HANDLE)
   {
      frameProblem="waiting for a readable frame | check notebook and terminal folder";
      return false;
   }
   if(FileSize(h)>(SyntheticNotebook?262144:(AllowProvisionalShadow?196608:10000))) { FileClose(h); return false; }
   string text=FileReadString(h);
   bool ended=FileIsEnding(h);
   FileClose(h);
   if(!ended) return false;
   if(text=="P7OV1|INVALID|END")
   {
      frameProblem="no active publication | check Start or Stop status in notebook";
      return false;
   }
   if(SyntheticNotebook && !ReadSynthetic(text)) return false;
   shadowOpen=0;
   shadowDigest="";
   if(!SyntheticNotebook) ArrayResize(outlook,0);
   bool shadow=(!SyntheticNotebook && AllowProvisionalShadow && StringFind(text,"P9S1#")==0);
   string panel="";
   long freshness=0;
   if(shadow)
   {
      string parts[];
      if(StringSplit(text,35,parts)!=6 || !HexId(parts[1]) ||
         StringLen(parts[2])!=13 || !Numeric(parts[2],true)) return false;
      shadowDigest=parts[1];
      shadowOpen=StringToInteger(parts[2]);
      if(!Numeric(parts[3],true) || StringLen(parts[3])!=4) return false;
      freshness=StringToInteger(parts[3]);
      panel=parts[4];
      text=parts[5];
   }
   if(StringLen(text)>((SyntheticNotebook || shadow)?196608:10000)) return false;
   int size=StringSplit(text,124,f);
   if(size<46 || f[size-1]!="END" || (shadow!=(f[1]=="S"))) return false;
   if(shadow && f[0]!=(f[12]=="1"?"P7OV3":"P7OV1")) return false;
   if(f[0]=="P7OV1")
   {
      if(size!=46) return false;
   }
   else if(f[0]=="P7OV2" || ((SyntheticNotebook || shadow) && f[0]=="P7OV3"))
   {
      if(!ValidSteps(f,size)) return false;
   }
   else return false;
   if(f[2]!="US100.cash" || StringLen(f[3])!=10) return false;
   for(int i=4;i<=10;i++) if(!Numeric(f[i],true)) return false;
   if(!Numeric(f[14],true)||!Numeric(f[15],true)) return false;
   if((f[12]!="0"&&f[12]!="1")||(f[13]!="0"&&f[13]!="1")) return false;
   long seq=StringToInteger(f[4]),w=StringToInteger(f[5]),g=StringToInteger(f[6]);
   long offset=StringToInteger(f[7]),latency=StringToInteger(f[8]),delay=StringToInteger(f[9]);
   long support=StringToInteger(f[10]);
   long now=(long)TimeGMT()*1000;
   if(seq<1 || w<=0 || g<=0 || MathAbs(offset)>840 || offset%15!=0 ||
      (support!=2000 && support!=5000) || g>now+2000) return false;
   if(f[1]=="A")
   {
      if(!AllowArchivePreview || _Symbol!=PreviewChartSymbol || f[11]!="archive" ||
         StringSubstr(f[3],0,4)!="2025" || offset!=0 || delay!=0 || latency!=0 ||
         now-g>ArchivePreviewTTLSeconds*1000) return false;
   }
   else if(f[1]=="S")
   {
      // The indicator is not an activation authority. It also enforces
      // operator consent, exact symbol, freshness and explicit shadow mode.
      string day=TimeToString((datetime)(shadowOpen/1000),TIME_DATE);
      StringReplace(day,".","-");
      long utcMinute=(shadowOpen/60000)%1440;
      if(shadow && delay>=1000 && delay<=60000 && freshness>=1000 && freshness<=5000 &&
         (now-g>ShadowPacketTTLSeconds*1000 || now-w>delay+freshness))
      {
         frameProblem="stale publication | levels hidden until a fresh frame arrives";
         return false;
      }
      if(!shadow || !TerminalInfoInteger(TERMINAL_CONNECTED) || _Period!=PERIOD_M1 ||
         freshness<1000 || freshness>5000 || now-w>delay+freshness ||
         now>=shadowOpen+270*60000 || shadowOpen%60000!=0 || (utcMinute!=810 && utcMinute!=870) ||
         day!=f[3] || w<shadowOpen || w>=shadowOpen+270*60000 ||
         (f[12]=="1" && StringToInteger(f[14])<shadowOpen) ||
         (size>46 && StringToInteger(f[45])<shadowOpen) ||
         latency!=g-w || latency<delay || !ValidOutlook(panel,w,shadowOpen)) return false;
      if(last_session==f[3] && ((seq==last_sequence && shadowDigest!=lastShadowDigest) ||
         (seq>last_sequence && (w<=last_watermark || shadowDigest==lastShadowDigest)))) return false;
      if(!AllowProvisionalShadow || _Symbol!=f[2] || !HexId(f[11]) ||
         StringToInteger(StringSubstr(f[3],0,4))<2027 ||
         delay<1000 || delay>60000 || latency<0 || latency>delay+5000 ||
         now-g>ShadowPacketTTLSeconds*1000 ||
         w>g || now-w>delay+5000+ShadowPacketTTLSeconds*1000) return false;
   }
   else return false;
   if(last_session!="")
   {
      if(StringCompare(f[3],last_session)<0) return false;
      if(f[1]!=last_mode || f[11]!=last_candidate) return false;
      if(f[3]==last_session && (seq<last_sequence || w<last_watermark || g<last_generated)) return false;
      if(f[3]==last_session && seq==last_sequence && w!=last_watermark) return false;
   }
   if(f[12]=="1")
   {
      long t=StringToInteger(f[14]);
      if(t<=0 || w-t<0 || w-t>=60000) return false;
      for(int i=16;i<=22;i++) if(!Positive(f[i])) return false;
      for(int i=18;i<=22;i++) if(StringToDouble(f[i])<=StringToDouble(f[i-1])) return false;
      if(!(StringToDouble(f[19])<StringToDouble(f[16])&&StringToDouble(f[16])<StringToDouble(f[20]))) return false;
   }
   else for(int i=16;i<=22;i++) if(f[i]!="NA") return false;
   if(f[13]=="1")
   {
      long t=StringToInteger(f[15]);
      if(t<=0 || w-t<0 || w-t>=5000 || (f[44]!="EMP"&&f[44]!="GAUSS")) return false;
      for(int i=23;i<=28;i++) if(!Positive(f[i])) return false;
      for(int i=24;i<=28;i++) if(StringToDouble(f[i])<=StringToDouble(f[i-1])) return false;
   }
   else for(int i=23;i<=28;i++) if(f[i]!="NA") return false;
   if(SyntheticNotebook)
   {
      if(!SyncSynthetic(f)) return false;
      acceptedDigest=synDigest;
   }
   if(shadow)
   {
      lastShadowDigest=shadowDigest;
      shadowFreshness=freshness;
   }
   last_session=f[3]; last_mode=f[1]; last_candidate=f[11];
   last_sequence=seq; last_watermark=w; last_generated=g;
   return true;
}

string DeskValue(int i,string suffix)
{
   if(ArraySize(outlook)!=8 || outlook[i]=="NA") return "N/A";
   return outlook[i]+suffix;
}

void DeskTitle(string id,string title,int y,int x2)
{
   Label("DESK_T"+id,title,24,y,C'140,210,241',10,true);
   string name=prefix+"DESK_RULE"+id;
   if(ObjectFind(0,name)<0 && !ObjectCreate(0,name,OBJ_RECTANGLE_LABEL,0,0,0)) return;
   ObjectSetInteger(0,name,OBJPROP_CORNER,CORNER_LEFT_UPPER);
   ObjectSetInteger(0,name,OBJPROP_XDISTANCE,x2-54);
   ObjectSetInteger(0,name,OBJPROP_YDISTANCE,y+8);
   ObjectSetInteger(0,name,OBJPROP_XSIZE,54);
   ObjectSetInteger(0,name,OBJPROP_YSIZE,1);
   ObjectSetInteger(0,name,OBJPROP_BGCOLOR,C'57,83,103');
   ObjectSetInteger(0,name,OBJPROP_BORDER_TYPE,BORDER_FLAT);
   ObjectSetInteger(0,name,OBJPROP_COLOR,C'57,83,103');
   ObjectSetInteger(0,name,OBJPROP_SELECTABLE,false);
   ObjectSetInteger(0,name,OBJPROP_HIDDEN,true);
}

void DeskEntry(int y,int right,string caption,string value="N/A")
{
   string id=IntegerToString(y);
   Label("DESK_K"+id,caption,24,y,C'184,198,213',9,true);
   color ink=value=="N/A"?C'120,133,148':C'231,241,248';
   Label("DESK_V"+id,value,right,y,ink,9,true);
   ObjectSetInteger(0,prefix+"DESK_V"+id,OBJPROP_ANCHOR,ANCHOR_RIGHT_UPPER);
}

string DeskSentence()
{
   if(ArraySize(outlook)!=8) return "N/A";
   if(outlook[7]=="ABOVE") return "M5 activity forecast above recent.";
   if(outlook[7]=="BELOW") return "M5 activity forecast below recent.";
   if(outlook[7]=="WIDER") return "Bands widened on the latest close.";
   if(outlook[7]=="NARROWER") return "Bands narrowed on the latest close.";
   return "N/A";
}

bool MarketContext(string &f[])
{
   static string layout="";
   int dpi=(int)MathMax(96,TerminalInfoInteger(TERMINAL_SCREEN_DPI));
   int gap=(int)MathCeil(18.0*dpi/96.0);
   int width=(int)MathCeil(332.0*dpi/96.0);
   int h=(int)ChartGetInteger(0,CHART_HEIGHT_IN_PIXELS,0);
   deskTop=0;
   deskRight=0;
   int limit=legendBottom+Pixels(8);
   int available=(h-limit-20-ContextBottomInset)/gap;
   bool regime=ShowRegime, probs=ShowRegimeProbabilities, setup=ShowSetupEligibility;
   bool vol=ShowVolatilityOutlook, note=ShowActivity;
   int rows=(regime?6:0)+(probs?4:0)+(vol?9:0)+(setup?6:0)+(note?2:0);
   // Remove entire inactive groups before allowing an overlap.
   if(rows>available && setup) { setup=false; rows-=6; }
   if(rows>available && probs) { probs=false; rows-=4; }
   if(rows>available && regime) { regime=false; rows-=6; }
   if(!ShowMarketContext || rows==0 || rows>available ||
      ChartGetInteger(0,CHART_WIDTH_IN_PIXELS,0)<width+TableXOffset+42)
   {
      if(layout!="") ObjectsDeleteAll(0,prefix+"DESK_");
      layout="";
      return false;
   }
   int height=rows*gap+20,top=h-height-ContextBottomInset;
   deskTop=top;
   deskRight=width+Pixels(16);
   string current=IntegerToString(top)+"/"+IntegerToString(rows)+"/"+IntegerToString(gap);
   if(current!=layout) ObjectsDeleteAll(0,prefix+"DESK_");
   layout=current;
   string bg=prefix+"DESK_BG";
   if(ObjectFind(0,bg)<0 && !ObjectCreate(0,bg,OBJ_RECTANGLE_LABEL,0,0,0)) return false;
   ObjectSetInteger(0,bg,OBJPROP_CORNER,CORNER_LEFT_UPPER);
   ObjectSetInteger(0,bg,OBJPROP_XDISTANCE,12);
   ObjectSetInteger(0,bg,OBJPROP_YDISTANCE,top);
   ObjectSetInteger(0,bg,OBJPROP_XSIZE,width);
   ObjectSetInteger(0,bg,OBJPROP_YSIZE,height);
   ObjectSetInteger(0,bg,OBJPROP_BGCOLOR,C'16,22,31');
   ObjectSetInteger(0,bg,OBJPROP_BORDER_TYPE,BORDER_FLAT);
   ObjectSetInteger(0,bg,OBJPROP_COLOR,C'52,67,86');
   ObjectSetInteger(0,bg,OBJPROP_SELECTABLE,false);
   ObjectSetInteger(0,bg,OBJPROP_HIDDEN,true);
   int y=top+10;
   if(regime)
   {
      DeskTitle("R","MARKET REGIME",y,width); y+=gap;
      DeskEntry(y,width,"Structure"); y+=gap;
      DeskEntry(y,width,"Persistence"); y+=gap;
      DeskEntry(y,width,"Volatility"); y+=gap;
      DeskEntry(y,width,"Trend maturity"); y+=gap;
      DeskEntry(y,width,"Local state"); y+=gap;
   }
   if(probs)
   {
      DeskTitle("P","REGIME PROBABILITIES",y,width); y+=gap;
      DeskEntry(y,width,"Continuation"); y+=gap;
      DeskEntry(y,width,"Mean reversion"); y+=gap;
      DeskEntry(y,width,"Transition"); y+=gap;
   }
   if(vol)
   {
      DeskTitle("V","VOLATILITY OUTLOOK",y,width); y+=gap;
      DeskEntry(y,width,"M1 activity (mid)",DeskValue(0," pts")); y+=gap;
      DeskEntry(y,width,"M5 activity (mid)",DeskValue(1," pts")); y+=gap;
      DeskEntry(y,width,"M15 activity (bid)",DeskValue(2," pts")); y+=gap;
      DeskEntry(y,width,"M15 issued",DeskValue(3," NY")); y+=gap;
      DeskEntry(y,width,"M5 vs recent",DeskValue(4,"%")); y+=gap;
      DeskEntry(y,width,"M5 vs seasonal",DeskValue(5,"%")); y+=gap;
      DeskEntry(y,width,"M15 vs recent",DeskValue(6,"%")); y+=gap;
      DeskEntry(y,width,"State"); y+=gap;
   }
   if(setup)
   {
      DeskTitle("S","SETUP ELIGIBILITY",y,width); y+=gap;
      DeskEntry(y,width,"S continuation"); y+=gap;
      DeskEntry(y,width,"A reclaim"); y+=gap;
      DeskEntry(y,width,"Reverse S"); y+=gap;
      DeskEntry(y,width,"Ghost recovery"); y+=gap;
      DeskEntry(y,width,"VWAP bounce"); y+=gap;
   }
   if(note)
   {
      DeskTitle("A","MARKET ACTIVITY",y,width); y+=gap;
      string msg=DeskSentence();
      Label("DESK_NOTE",msg,24,y,msg=="N/A"?C'120,133,148':C'218,231,241',9,true);
   }
   return true;
}

void Render()
{
   if(AllowProvisionalShadow && (AllowArchivePreview || SyntheticNotebook))
   {
      Hide("conflicting display modes | check indicator settings");
      return;
   }
   if(!AllowProvisionalShadow && !AllowArchivePreview && !SyntheticNotebook)
   {
      Hide("display off | separate approval required for a connected demo");
      return;
   }
   if(AllowProvisionalShadow)
   {
      if(_Symbol!="US100.cash" || _Period!=PERIOD_M1)
      {
         Hide("wrong chart | requires US100.cash M1");
         return;
      }
      if(!TerminalInfoInteger(TERMINAL_CONNECTED))
      {
         Hide("terminal disconnected | levels hidden");
         return;
      }
   }
   string f[];
   if(!ReadFrame(f))
   {
      // A missing render cannot renew the acknowledgement.
      Hide(SyntheticNotebook?"SYNTHETIC | waiting, stale or mismatched bars/frame":
                              frameProblem);
      return;
   }
   color bands[6];
   bands[0]=ColorBand3; bands[1]=ColorBand2; bands[2]=ColorBand1;
   bands[3]=ColorBand1; bands[4]=ColorBand2; bands[5]=ColorBand3;
   ENUM_LINE_STYLE styles[6]={STYLE_SOLID,STYLE_SOLID,STYLE_SOLID,STYLE_SOLID,STYLE_SOLID,STYLE_SOLID};
   color ghosts[6];
   ghosts[0]=ColorGhostRed; ghosts[1]=ColorGhostOrange; ghosts[2]=ColorGhostGreen;
   ghosts[3]=ColorGhostGreen; ghosts[4]=ColorGhostOrange; ghosts[5]=ColorGhostRed;
   string quantiles[6]={"0.5%","5%","15%","85%","95%","99.5%"};
   if(f[12]=="1")
   {
      long published=StringToInteger(f[14]);
      if(published%60000!=0)
      {
         Hide("invalid M1 publication time");
         return;
      }
      // Convert once at the chart boundary. Archive offset is zero.
      datetime start=(datetime)(published/1000+StringToInteger(f[7])*60);
      bool drawn=ArchiveLevel("VW",StringToDouble(f[16]),start,ColorVWAP,STYLE_SOLID,2);
      for(int i=0;i<6 && drawn;i++)
         drawn=ArchiveLevel(IntegerToString(i),StringToDouble(f[17+i]),start,bands[i],styles[i]);
      if(!drawn || !RenderHistory(f,bands,styles))
      {
         Hide("cannot draw stepped M1 levels");
         return;
      }
   }
   else
   {
      history_stamp="";
      ObjectsDeleteAll(0,prefix+"SOLID_");
   }
   if(f[13]=="1")
   {
      datetime at=(datetime)(StringToInteger(f[15])/1000+StringToInteger(f[7])*60);
      for(int i=0;i<6;i++)
         if(!GhostLine(IntegerToString(i),StringToDouble(f[23+i]),at,ghosts[i],STYLE_DOT))
         {
            Hide("cannot draw finite ghost snapshot");
            return;
         }
   }
   else ObjectsDeleteAll(0,prefix+"GHOST_");
   int x=TableXOffset,y=TableYOffset;
   Label("COUNT",f[39],x,y,MoveColor(f[39],TableTextColor),TableFontSize);
   y+=TableRowGap+6;
   Label("TITLE","Bands",x,y,TableTextColor,TableFontSize+1);
   y+=TableRowGap+4;
   color rowcolors[7];
   rowcolors[0]=ColorBand3;rowcolors[1]=ColorBand2;rowcolors[2]=ColorBand1;
   rowcolors[3]=ColorVWAP;rowcolors[4]=ColorBand1;rowcolors[5]=ColorBand2;rowcolors[6]=ColorBand3;
   for(int i=0;i<7;i++,y+=TableRowGap)
      Label("ROW"+IntegerToString(i),f[29+i],x,y,rowcolors[i],TableFontSize);
   y+=8;
   Label("S5",f[36],x,y,MoveColor(f[36],TableTextColor),TableFontSize); y+=TableRowGap;
   Label("LDN",f[37],x,y,ColorSessionLabel,TableFontSize); y+=TableRowGap;
   Label("NY",f[38],x,y,ColorSessionLabel,TableFontSize);
   int gy=(int)MathMax(LeftClearance(),GhostLegendYOffset);
   int lineGap=(int)MathMax(TableRowGap,Pixels((int)MathCeil(1.6*TableFontSize)));
   int legendEnd=gy+7*lineGap+Pixels(8);
   int legendWidth=Pixels((int)MathMax(240,24*TableFontSize));
   legendBottom=LeftClearance();
   legendRight=legendWidth;
   if(f[13]=="1" && ShowGhostLegend &&
      ChartGetInteger(0,CHART_HEIGHT_IN_PIXELS,0)>legendEnd &&
      ChartGetInteger(0,CHART_WIDTH_IN_PIXELS,0)>legendWidth+TableXOffset+24)
   {
      legendBottom=legendEnd;
      Label("GLEG_TITLE","Ghost "+f[44]+" | occupancy",12,gy,TableTextColor,TableFontSize,true);
      gy+=lineGap+4;
      for(int i=5;i>=0;i--,gy+=lineGap)
      {
         string row=quantiles[i]+"  "+DoubleToString(StringToDouble(f[23+i]),_Digits);
         Label("GLEG_"+IntegerToString(i),row,12,gy,ghosts[i],TableFontSize,true);
      }
   }
   else ObjectsDeleteAll(0,prefix+"GLEG_");
   bool desk=MarketContext(f);
   if(f[13]=="1")
   {
      datetime ghostAt=(datetime)(StringToInteger(f[15])/1000+StringToInteger(f[7])*60);
      GhostLabels(f,ghostAt,ghosts,quantiles);
   }
   string header=f[1]=="A"?"ARCHIVE REPLAY — NOT LIVE":"PROVISIONAL SHADOW — NOT VALIDATED";
   if(SyntheticNotebook)
      header="SYNTHETIC | batch "+f[4]+" | "+StringSubstr(synKey,5,10)+" | UTC M1";
   if(f[1]=="A")
   {
      header+=" | "+f[2];
      if(f[12]=="1")
         header+=" | active M1 from "+TimeToString((datetime)(StringToInteger(f[14])/1000),TIME_SECONDS)+" UTC";
      else header+=" | M1 unavailable";
   }
   if(f[1]=="S") header+=" | batch "+f[4]+" | "+StringSubstr(shadowDigest,0,10);
   Comment(header+"\n"+f[3]+" | as of UTC "+
      TimeToString((datetime)(StringToInteger(f[5])/1000),TIME_DATE|TIME_SECONDS)+
      (f[1]=="S"?" | publication lag "+f[8]+" ms | candidate "+StringSubstr(f[11],0,12):"")+
      (desk?"":"\n"+f[40]+"\n"+f[41]+"\n"+f[42])+"\n"+f[43]);
   ChartRedraw();
   if(SyntheticNotebook) AckSynthetic();
   else if(f[1]=="S") AckShadow(f);
}

int OnInit()
{
   if(SyntheticNotebook && !SyntheticChart()) return INIT_PARAMETERS_INCORRECT;
   history_stamp="";
   if(ContextBottomInset<0 || ContextBottomInset>4096 ||
      GhostLegendYOffset<0 || GhostLegendYOffset>4096) return INIT_PARAMETERS_INCORRECT;
   if(ArchiveHistoryMinutes<0 || ArchiveHistoryMinutes>30 ||
      ArchivePreviewTTLSeconds<1 || ArchivePreviewTTLSeconds>3600 ||
      ShadowPacketTTLSeconds<1 || ShadowPacketTTLSeconds>10 ||
      GhostPastMinutes<1 || GhostFutureMinutes<1 ||
      GhostPastMinutes>10 || GhostFutureMinutes>10 ||
      GhostLineWidth<1 || GhostLineWidth>3) return INIT_PARAMETERS_INCORRECT;
   if(!EventSetTimer(1)) return INIT_FAILED;
   return INIT_SUCCEEDED;
}
void OnTimer(){ Render(); }
void OnChartEvent(const int id,const long &lparam,const double &dparam,const string &sparam)
{
   if(id==CHARTEVENT_CHART_CHANGE) Render();
}
void OnDeinit(const int reason){ EventKillTimer(); ObjectsDeleteAll(0,prefix); Comment(""); }
int OnCalculate(const int rates_total,const int prev_calculated,const datetime &time[],
   const double &open[],const double &high[],const double &low[],const double &close[],
   const long &tick_volume[],const long &volume[],const int &spread[])
{
   // The synthetic preview checks stored custom bars separately. No estimation here.
   return rates_total;
}
