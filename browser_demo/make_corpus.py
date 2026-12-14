"""Clean data/shakespeare.txt for the browser demo: drop the per-play edition headers and rare symbols."""
import re
from collections import Counter

t = open('data/shakespeare.txt').read()
bad = ('===', 'Folger', 'http', 'Edited by', 'by William Shakespeare', 'with Michael Poston', 'Created on', 'Rebecca Niles')
t = '\n'.join(l for l in t.split('\n') if not any(b in l for b in bad))
t = re.sub(r'\n{3,}', '\n\n', t)
c = Counter(t)
keep = {k for k, v in c.items() if v >= 700}
t = ''.join(ch for ch in t if ch in keep)
open('browser_demo/works.txt', 'w').write(t)
print(len(t), 'characters,', len(keep), 'symbols')
