from load import load
import collections,statistics as st,math,json
d=load()
hp=d['sensor.tot_consumption_33824'];t=d['sensor.current_outdoor_temperature_bt1_30002'];p=d['sensor.nord_pool_se3_current_price']
imp=d['sensor.tibber_cb8158ec4600_1_0_1_8_0'];exp=d['sensor.tibber_cb8158ec4600_1_0_2_8_0']
NQ=5
def qrank(prices):
    n=len(prices);out=[]
    for x in prices:
        lo=sum(1 for q in prices if q<x);eq=sum(1 for q in prices if q==x)
        out.append((lo+(eq-1)/2)/max(1,n-1) if n>1 else .5)
    return out
def qbin(r): return min(NQ-1,int(r*NQ))
days=collections.defaultdict(dict)
for k in hp:
    if k in t: days[k[:10]][int(k[11:13])]=(hp[k],t[k],p.get(k),k)
full={dd:v for dd,v in days.items() if len(v)==24}
rows=[(dd,sum(x[0] for x in v.values()),sum(x[1] for x in v.values())/24) for dd,v in sorted(full.items())]
def solve(A,b):
    n=len(A[0]);M=[[sum(r[i]*r[j] for r in A) for j in range(n)]+[sum(r[i]*y for r,y in zip(A,b))] for i in range(n)]
    for i in range(n):
        pv=max(range(i,n),key=lambda r:abs(M[r][i]));M[i],M[pv]=M[pv],M[i]
        for r in range(n):
            if r!=i:
                f=M[r][i]/M[i][i];M[r]=[a-f*c for a,c in zip(M[r],M[i])]
    return [M[i][n]/M[i][i] for i in range(n)]
def fit(tb,use2=True):
    A=[[1,max(0,tb-T)]+([max(0,-T)] if use2 else []) for _,_,T in rows];b=[E for _,E,_ in rows]
    c=solve(A,b);sse=sum((sum(x*y for x,y in zip(r,c))-e)**2 for r,e in zip(A,b));return c,sse
best=min(((fit(tb)[1],tb) for tb in [x/2 for x in range(16,40)]))
tb=best[1];c,sse=fit(tb);c1,sse1=fit(tb,False)
n_neg=sum(1 for r in rows if r[2]<0)
print('Tbal',tb,'coef',c,'rmse_day2',math.sqrt(sse/len(rows)),'rmse_day1',math.sqrt(sse1/len(rows)),'days<0',n_neg)
S,a,b2=c
if n_neg<10 or b2<-0.5: b2=0.0  # not supported
print('slope2 extra',b2)
daily_max=max(e for _,e,_ in rows)
def daily(T):
    return min(daily_max*1.1,max(0.0,S+a*max(0,tb-T)+b2*max(0,-T)))
# weights
acc=collections.defaultdict(list);maxkw=max(hp.values())
for dd,v in full.items():
    if any(x[2] is None for x in v.values()): continue
    E=sum(x[0] for x in v.values())
    if E<S+4: continue
    rk=qrank([v[h][2] for h in range(24)])
    for h in range(24): acc[qbin(rk[h])].append(v[h][0]/(E/24))
W=[st.mean(acc[i]) for i in range(NQ)]
m=sum(W)/NQ;W=[w/m for w in W]
cnt=[len(acc[i]) for i in range(NQ)]
print('W',W,cnt)
# base load
res=collections.defaultdict(list)
import datetime
for k in imp:
    if k in hp and k in exp and ('2026-10-15'<=k[:10]):
        wd=datetime.date.fromisoformat(k[:10]).weekday()>=5
        res[(int(k[11:13]),wd)].append((imp[k]-exp[k])/1000-hp[k])
base={k:round(st.median(v),3) for k,v in res.items()}
bn={k:len(v) for k,v in res.items()}
json.dump(dict(tb=tb,S=S,a=a,b2=b2,cap=daily_max*1.1,maxkw=maxkw,W=W,base=[[base[(h,w)] for h in range(24)] for w in (False,True)],counts=dict(days=len(rows),heatdays=cnt,base=sum(bn.values()),hours=len(hp)),rmse_day=math.sqrt(sse/len(rows))),open('params.json','w'))
