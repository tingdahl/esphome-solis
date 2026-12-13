from load import load
import collections,math,hp_model as m,json
d=load()
hp=d['sensor.tot_consumption_33824'];t=d['sensor.current_outdoor_temperature_bt1_30002'];p=d['sensor.nord_pool_se3_current_price']
days=collections.defaultdict(list)
for k in sorted(hp):
    if k in t and k in p: days[k[:10]].append((k,hp[k],t[k],p[k]))
se=sf=n=0;se_flat=0;cut=0
for dd,v in days.items():
    if len(v)!=24: continue
    slots=[dict(temp_c=x[2],price=x[3],day_key=dd) for x in v]
    pr=m.estimate_heating_profile_kw(slots,60)
    mt=sum(x[2] for x in v)/24;flat=m.daily_hp_kwh(mt)/24
    for x,y in zip(v,pr): se+=(x[1]-y)**2;se_flat+=(x[1]-flat)**2;n+=1
print('hourly rmse model',math.sqrt(se/n),'flat-in-day',math.sqrt(se_flat/n),'n',n)
# 15 min demo
sl=[dict(temp_c=-3,price=0.5+0.5*((i//4)%24>=17),day_key='x') for i in range(96)]
r=m.estimate_heating_profile_kw(sl);print(sum(r)/4,m.daily_hp_kwh(-3),max(r))
print(m.estimate_base_load_kw(8,False))
