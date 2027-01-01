import json,sys
for fn in sys.argv[1:]:
  e=json.load(open(fn)); print('=====',fn)
  for t,f in e['folds'].items():
    print('fold',t,'sel J',f['sel']['J']['pi'],f['sel']['J']['t1'],'k',f['sel']['J']['k'],'| err',round(f['mf_dev_err'],4),'sig',[round(x,3) for x in f['mf_dev_sigma']])
    for n,v in f['test']['J'].items(): print('  ',n,{k:round(x,1) for k,x in v.items() if k in('cost','sd','peak','starts')})
  for k,v in e['pooled'].items():
    if '|mean|' not in k and k.split('|')[2] in('cost','sd','peak','starts') and 'T1FLS-PI' not in k:
      print(k,round(v['mean_diff'],2),[round(c,2) for c in v['ci']],'rel %.4f'%v['rel'],'p=%.3g'%(v['p'] if v['p'] is not None else -1),'dz %.2f'%v['dz'],'folds',[round(x,1) for x in v['per_fold_diff']])
