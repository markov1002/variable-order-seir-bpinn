from pathlib import Path
import tarfile,sys
b=Path(sys.argv[1]); source=Path(sys.argv[2]).resolve()
n=0
with tarfile.open(source,'r|*') as t:
 for x in t:
  p=Path(x.name)
  if x.isfile() and p.name=='forecast.npz' and len(p.parts)>4 and p.parts[-5]=='formal':
   country,model,origin=p.parts[-4:-1]
   if country not in ('Italy','Malaysia') or model not in ('M0','M1','M2') or origin not in ('O1','O2','O3','O4','O5'):
    continue
   d=b/source.stem/country/model/origin
   d.mkdir(parents=True,exist_ok=True)
   (d/p.name).write_bytes(t.extractfile(x).read())
   n+=1
   print('saved',source.name,x.name,flush=True)
  if n==30: break
print('done',source,n,flush=True)

