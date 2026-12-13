import json,glob,os,csv,io,collections
D='/home/kristofer/.gemini/antigravity/brain/c3471885-c53c-4a36-bc52-aabde08476cb/.system_generated/steps/'
def load():
    data=collections.defaultdict(dict)
    for f in glob.glob(D+'*/output.txt'):
        try: j=json.load(open(f))
        except Exception: continue
        r=j.get('result') if isinstance(j,dict) else None
        if not isinstance(r,dict) or r.get('period')!='hour': continue
        for e,v in r['entities'].items():
            for row in csv.DictReader(io.StringIO(v['csv'])):
                x=row.get('mean') or row.get('change')
                if x in (None,''): continue
                data[e][row['start']]=float(x)
    return data
if __name__=='__main__':
    d=load()
    for e,v in d.items():
        k=sorted(v);print(e,len(k),k[0],k[-1])
