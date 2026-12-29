"""Preserve the literal class IDs in a sample from the movie, with the viewer palette."""
import json
from pathlib import Path
from PIL import Image
def image(c,i):
    palette=['#121518','#fa5017','#00a3ae','#f9ae18','#296de0','#e4383a','#1ca666','#8e50dc','#fb6612']
    colors=[tuple(bytes.fromhex(x[1:])) for x in palette]
    pixels=[colors[v%10] for v in c['images'][i] for _ in range(v//10)]
    assert len(pixels)==112*84
    im=Image.new('RGB',(112,84))
    im.putdata(pixels)
    return im
if __name__=='__main__':
    c=json.loads(Path('cases.json').read_text())[0]
    samples=Image.new('RGB',(4*112,3*84))
    for j,tick in enumerate([0,1,7,10,13,19,25,28,32,34,51,55]):
        samples.paste(image(c,tick),((j%4)*112,(j//4)*84))
    samples.resize((896,504),Image.Resampling.NEAREST).save('frames.jpg',quality=97)
    # Illustrate an actual observation, before the forced outage.
    candidates=list(range(0,c['start']))
    def rank(i):
        masks=c['images'][i]
        labels={v%10 for v in masks if v%10}
        # Favor two or more separately identified rings, then image coverage.
        return min(3,len(labels)),sum(v//10 for v in masks if v%10)
    idx=max(candidates,key=rank)
    assert rank(idx)[0]>0
    image(c,idx).save('mask.png')
    print('Example sensor mask at',round(idx/10,1),'s',rank(idx))
