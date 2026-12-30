"""Langkah 2: EDA pola musiman (harian, mingguan, tahunan) dari data train saja."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import acf
from statsmodels.tsa.seasonal import MSTL
from common import load_processed, TRAIN_END, OUT
df=load_processed(); y=df['pm']
tr=df.loc[:TRAIN_END,'pm_filled']  # EDA hanya dari data train
print('train n',len(tr))
hod=tr.groupby(tr.index.hour).mean(); dow=tr.groupby(tr.index.dayofweek).mean(); mon=tr.groupby(tr.index.month).mean()
print('hod',hod.round(1).to_dict()); print('max',hod.idxmax(),round(hod.max(),1),'min',hod.idxmin(),round(hod.min(),1))
print('dow',dow.round(1).to_dict()); print('mon',mon.round(1).to_dict())
a=acf(tr,nlags=400,fft=True)
for L in [1,2,6,12,24,48,72,168,336]: print('acf',L,round(a[L],3))
x=tr.values-tr.values.mean(); f=np.fft.rfftfreq(len(x)); p=np.abs(np.fft.rfft(x))**2; per=1/f[1:]; pp=p[1:]
print('top periods',[round(per[i],1) for i in np.argsort(pp)[::-1][:10]])
for t in [24,168,8760]:
    i=np.argmin(abs(per-t)); print('period',round(per[i],1),'rank',int((pp>pp[i]).sum())+1)
m=MSTL(tr,periods=[24,168]).fit()
for c in m.seasonal.columns: print('MSTL amp',c,round(m.seasonal[c].std(),2), 'range', round(m.seasonal[c].groupby(m.seasonal.index.hour if c.endswith('24') else m.seasonal.index.dayofweek*24+m.seasonal.index.hour).mean().pipe(lambda s:s.max()-s.min()),2))
print('trend std (incl. annual)',round(m.trend.std(),2),'resid std',round(m.resid.std(),2))
# baselines on 2015 (input data up to origin; ffill only)
yi=df['pm_filled']
scale=(tr-tr.shift(24)).abs().mean(); print('MASE scale (train SN24 MAE)',round(scale,2))
res=[]
for h in [1,2,6,12,24,48,72,168]:
    act=yi.shift(-h); msk=act.index.year==2015
    sn24=yi.shift(24*int(np.ceil(h/24))-h); sn168=yi.shift(168*int(np.ceil(h/168))-h)
    e=[(act-b)[msk].abs().mean() for b in (yi,sn24,sn168)]
    res.append([h]+[round(v,1) for v in e])
r=pd.DataFrame(res,columns=['h','pers','sn24','sn168']); r['best']=r[['pers','sn24','sn168']].min(axis=1); print(r)
r.to_csv(OUT/'metrics'/'baseline_eda.csv',index=False)
# charts
ol,lt='#4A5A1E','#9AA56B'
def fin(ax,title,src):
    ax.set_title(title,loc='left',fontsize=20,fontweight='bold',color='#222')
    for s in ['top','right']: ax.spines[s].set_visible(False)
    ax.spines['left'].set_color('#888'); ax.spines['bottom'].set_color('#888')
    ax.tick_params(colors='#555',labelsize=15); ax.grid(axis='y',color='#ddd'); ax.set_axisbelow(True)
    ax.figure.text(0.01,0.015,src,fontsize=11,color='#666')
S='Sumber: UCI PM2.5 Data of Five Chinese Cities (diolah), Shanghai, data train 2013–2014, rata-rata 3 titik pantau'
fig,ax=plt.subplots(figsize=(18,9.2),dpi=100); ax.plot(hod.index,hod.values,'-o',color=ol,lw=4,ms=9)
ax.set_xticks(range(0,24,2)); ax.set_xlabel('Jam',fontsize=17); ax.set_ylabel('PM2.5 rata-rata (µg/m³)',fontsize=17)
lo=np.floor(hod.min()/2)*2-4; ax.set_ylim(lo,np.ceil(hod.max()/2)*2+3)
pk=hod[:13].idxmax(); pk2=hod[13:].idxmax(); mn=hod[10:18].idxmin()
for hh,lab,dy in [(pk,'Puncak pagi 08–09.00',2),(pk2,f'Puncak malam {pk2:02d}.00',2),(mn,f'Terendah {mn:02d}.00',-2.5)]:
    ax.annotate(lab,(hh,hod[hh]),(hh+0.6,hod[hh]+dy),fontsize=15,arrowprops=dict(arrowstyle='-',color='#666'))
fin(ax,'Pola harian: rata-rata PM2.5 per jam dalam sehari',S); fig.subplots_adjust(bottom=0.15,left=0.08,right=0.98); fig.savefig(str(OUT/'figures')+'/pola_harian.png'); plt.close()
nm=['Sen','Sel','Rab','Kam','Jum','Sab','Min']
fig,ax=plt.subplots(figsize=(18,9.2),dpi=100); b=ax.bar(nm,dow.values,color=lt,width=0.65)
for i,v in enumerate(dow.values): ax.text(i,v+1,f'{v:.1f}'.replace('.',','),ha='center',fontsize=14)
ax.set_ylabel('PM2.5 rata-rata (µg/m³)',fontsize=17); ax.set_ylim(0,dow.max()*1.2)
fin(ax,'Pola mingguan: rata-rata PM2.5 per hari dalam seminggu',S); fig.subplots_adjust(bottom=0.12,left=0.08,right=0.98); fig.savefig(str(OUT/'figures')+'/pola_mingguan.png'); plt.close()
bl=['Jan','Feb','Mar','Apr','Mei','Jun','Jul','Agu','Sep','Okt','Nov','Des']
fig,ax=plt.subplots(figsize=(18,9.2),dpi=100)
cols=[ol if v>=mon.quantile(0.75) else lt for v in mon.values]; ax.bar(bl,mon.values,color=cols,width=0.65)
for i,v in enumerate(mon.values): ax.text(i,v+1.5,f'{v:.0f}',ha='center',fontsize=14)
ax.set_ylabel('PM2.5 rata-rata (µg/m³)',fontsize=17); ax.set_ylim(0,mon.max()*1.15)
fin(ax,'Pola tahunan: rata-rata PM2.5 per bulan',S); fig.subplots_adjust(bottom=0.12,left=0.08,right=0.98); fig.savefig(str(OUT/'figures')+'/pola_tahunan.png'); plt.close()
fig,ax=plt.subplots(figsize=(20,9.2),dpi=100); ax.bar(range(1,401),a[1:401],color=lt,width=1.0)
for L,lab in [(24,'24 jam\n(1 hari)'),(168,'168 jam\n(1 minggu)'),(336,'336 jam\n(2 minggu)')]:
    ax.bar(L,a[L],color=ol,width=2.5); ax.text(L,a[L]+0.05,lab,ha='center',fontsize=13,color=ol,fontweight='bold')
ax.set_xlabel('Lag (jam)',fontsize=17); ax.set_ylabel('Autokorelasi',fontsize=17); ax.set_ylim(0,1.05); ax.set_xlim(0,405)
fin(ax,'ACF data per jam: korelasi PM2.5 dengan nilai k jam sebelumnya',S); fig.subplots_adjust(bottom=0.15,left=0.07,right=0.98); fig.savefig(str(OUT/'figures')+'/acf_per_jam.png'); plt.close()
lab=['1 jam','2 jam','6 jam','12 jam','1 hari','2 hari','3 hari','7 hari']
fig,ax=plt.subplots(figsize=(18,9.2),dpi=100); X=range(8)
for c,st,cl,nmz in [('pers','-o',ol,'Persistence (nilai jam terakhir)'),('sn24','--s','#8A8F7A','Seasonal Naive s=24 (jam yang sama, hari sebelumnya)'),('sn168',':^','#B5523B','Seasonal Naive s=168 (jam yang sama, minggu sebelumnya)')]:
    ax.plot(X,r[c],st,color=cl,lw=3,ms=9,label=nmz)
for i,v in enumerate(r['pers']): ax.text(i,v-3 if i<5 else v+1.5,f'{v:.1f}'.replace('.',','),ha='center',fontsize=13,color=ol)
ax.set_xticks(list(X)); ax.set_xticklabels(lab); ax.set_xlabel('Horizon prediksi',fontsize=17); ax.set_ylabel('MAE (µg/m³)',fontsize=17)
ax.set_ylim(0,r[['pers','sn24','sn168']].values.max()*1.15); ax.legend(fontsize=14,frameon=False,loc='lower right')
fin(ax,'Cek awal: error baseline naik seiring horizon (data uji 2015)','Sumber: UCI PM2.5 Data of Five Chinese Cities (diolah), Shanghai; diuji pada 2015, rata-rata PM2.5 2015 = 52,9 µg/m³')
fig.subplots_adjust(bottom=0.15,left=0.08,right=0.98); fig.savefig(str(OUT/'figures')+'/baseline_horizon.png'); plt.close()
