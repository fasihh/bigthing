import re, copy
from lxml import etree
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
PR='http://schemas.openxmlformats.org/package/2006/relationships'
q=lambda t:'{%s}%s'%(W,t)
URLS={1:'https://aclanthology.org/P18-1208/',2:'https://openreview.net/forum?id=BZ5a1r-kVsf',3:'https://arxiv.org/abs/2301.08243',
4:'https://arxiv.org/abs/2601.14354',5:'https://doi.org/10.1162/089976602760128018',6:'https://arxiv.org/abs/1802.05335',
7:'https://arxiv.org/abs/2006.07733',8:'https://arxiv.org/abs/2105.04906',9:'https://arxiv.org/abs/1807.03748',
10:'https://arxiv.org/abs/1911.03393',11:'https://arxiv.org/abs/2107.07511',12:'https://arxiv.org/abs/2608.07183',
13:'https://aclanthology.org/2022.acl-demo.20/',14:'https://arxiv.org/abs/1810.04805',15:'https://doi.org/10.1109/ICASSP.2014.6853739',
16:'https://arxiv.org/abs/1405.0312',17:'https://arxiv.org/abs/1504.00325',18:'https://www.kaggle.com/datasets/awsaf49/coco-2017-dataset',
19:'https://arxiv.org/abs/2304.07193',20:'https://arxiv.org/abs/1908.10084',21:'https://doi.org/10.1198/016214506000001437',
22:'https://github.com/fasihh/bigthing',23:'https://arxiv.org/abs/2111.08456',24:'https://arxiv.org/abs/2611.09302',25:'https://arxiv.org/abs/1808.04355'}
doc=etree.parse('u/word/document.xml'); root=doc.getroot()
rels=etree.parse('u/word/_rels/document.xml.rels'); rroot=rels.getroot()
used={r.get('Id') for r in rroot}
def add_rel(url):
    i=1
    while f'rIdRef{i}' in used: i+=1
    rid=f'rIdRef{i}'; used.add(rid)
    e=etree.SubElement(rroot,'{%s}Relationship'%PR); e.set('Id',rid)
    e.set('Type','http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink'); e.set('Target',url); e.set('TargetMode','External')
    return rid
def styled_run(base_rpr, text, color, underline):
    r=etree.Element(q('r')); rpr=copy.deepcopy(base_rpr) if base_rpr is not None else etree.Element(q('rPr'))
    for tag in ('color','u'):
        for x in rpr.findall(q(tag)): rpr.remove(x)
    c=etree.SubElement(rpr,q('color')); c.set(q('val'),color)
    if underline: u=etree.SubElement(rpr,q('u')); u.set(q('val'),'single')
    r.append(rpr); t=etree.SubElement(r,q('t')); t.text=text; t.set('{http://www.w3.org/XML/1998/namespace}space','preserve'); return r
def plain_run(base_rpr,text):
    r=etree.Element(q('r'))
    if base_rpr is not None: r.append(copy.deepcopy(base_rpr))
    t=etree.SubElement(r,q('t')); t.text=text; t.set('{http://www.w3.org/XML/1998/namespace}space','preserve'); return r
body=root.find(q('body')); paras=list(body)
# locate References heading (last paragraph whose text is exactly 'References' with Heading1 style)
idx=None
for i,p in enumerate(paras):
    if p.tag==q('p'):
        st=p.find('.//'+q('pStyle')); txt=''.join(p.itertext()).strip()
        if txt=='References' and st is not None and st.get(q('val'))=='Heading1': idx=i
assert idx is not None
# 1) reference entries: bookmark + external link
done=0
for p in paras[idx+1:]:
    if p.tag!=q('p'): continue
    runs=p.findall(q('r'))
    if not runs: continue
    r=runs[0]; ts=r.findall(q('t'))
    m=re.match(r'\[(\d+)\]$', ts[0].text or '') if ts else None
    if not m or len(ts)!=2: continue
    n=int(m.group(1)); rpr=r.find(q('rPr')); entry=ts[1].text
    r.remove(ts[1])  # keep "[n]" + tab in the original run
    rid=add_rel(URLS[n])
    h=etree.Element(q('hyperlink')); h.set('{%s}id'%R,rid); h.set(q('history'),'1')
    h.append(styled_run(rpr, entry, '0563C1', True))
    r.addnext(h)
    bs=etree.Element(q('bookmarkStart')); bs.set(q('id'),str(9000+n)); bs.set(q('name'),f'ref_{n}')
    be=etree.Element(q('bookmarkEnd')); be.set(q('id'),str(9000+n))
    r.addprevious(bs); h.addnext(be); done+=1
print('reference entries linked:',done)
# 2) in-text citations -> internal links
pat=re.compile(r'\[(\d+(?:, \d+)*)\]')
cites=0
for p in paras[:idx]:
    for r in list(p.iter(q('r'))):
        ts=r.findall(q('t'))
        if len(ts)!=1 or not pat.search(ts[0].text or ''): continue
        if r.getparent().tag==q('hyperlink'): continue
        rpr=r.find(q('rPr')); text=ts[0].text; pos=0; new=[]
        for m in pat.finditer(text):
            new.append(plain_run(rpr,text[pos:m.start()]+'['))
            nums=m.group(1).split(', ')
            for k,num in enumerate(nums):
                h=etree.Element(q('hyperlink')); h.set(q('anchor'),f'ref_{num}'); h.set(q('history'),'1')
                h.append(styled_run(rpr,num,'1F4E79',False)); new.append(h); cites+=1
                if k<len(nums)-1: new.append(plain_run(rpr,', '))
            pos=m.end()-1  # keep closing bracket
        new.append(plain_run(rpr,text[pos:]))
        for e in new: r.addprevious(e)
        r.getparent().remove(r)
print('in-text citation numbers linked:',cites)
doc.write('u/word/document.xml',xml_declaration=True,encoding='UTF-8',standalone=True)
rels.write('u/word/_rels/document.xml.rels',xml_declaration=True,encoding='UTF-8',standalone=True)
