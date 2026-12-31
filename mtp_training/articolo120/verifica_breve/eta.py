"""Use only completed epoch times measured before the amendment."""
import csv,statistics
from pathlib import Path
src=Path('/mnt/d/ExMekh-MTP5M/archivio120/articolo-20261215')/'registro'/'epoche.csv'
with src.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
def seconds(run):
    times=[float(x['seconds']) for x in rows if x['run']==run]
    return statistics.mean(times)
anchor=seconds("search/seq2seq-L/trial-00")
ratio=anchor/seconds("screen/seq2seq-L")
total=0
for name,count in (('seq2seq-L',4),('ssd-L',5),('ssd_attn-L',5)):
    estimate=seconds("screen/"+name)*ratio
    total+=count*20*estimate
    print(name,count,"runs",seconds("screen/"+name),"measured seconds/epoch phase 1",round(estimate,2),"estimated seconds/epoch phase 2",round(count*20*estimate/3600,2),"hours")
print("Estimated training hours",total/3600,"if 25% slower",total/3600*1.25)

