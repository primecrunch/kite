import sqlite3,sys,collections,statistics as st
d=sqlite3.connect(sys.argv[1]); names=dict(d.execute('select id,value from StringIds'))
rows=[(a,b,names[s],names.get(m,''),x*y*z//(1 if True else 1),gx) for a,b,s,m,x,y,z,gx in d.execute('select start,end,shortName,demangledName,gridX,gridY,gridZ,blockX from CUPTI_ACTIVITY_KIND_KERNEL order by start')]
rows=rows[len(rows)//10:len(rows)*9//10]
g=collections.defaultdict(list)
for a,b,s,m,grid,blk in rows: g[(m or s)[:110],grid,blk].append((b-a)/1000)
sq=max(len(v) for v in g.values()); wall=(rows[-1][1]-rows[0][0])/1000; busy=0; e=0
for a,b,*_ in rows:
    busy+=max(0,b-max(a,e)); e=max(e,b)
print(f'squarings about {sq}, wall {wall/sq:.2f} us, kernel busy {busy/1000/sq:.2f} us, idle {(wall-busy/1000)/sq:.2f} us')
for (m,grid,blk),v in sorted(g.items(),key=lambda x:-sum(x[1])):
    if sum(v)/1000/ (wall/1000)>0.005: print(f'  {sum(v)/sq:7.2f} us/sq  median {st.median(v):6.2f}  x{len(v)/sq:.2f}  grid {grid} block {blk}  {m}')
