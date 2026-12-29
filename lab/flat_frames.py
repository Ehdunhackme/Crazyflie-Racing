import base64,json,io
from pathlib import Path
from PIL import Image
names=["at-0.webp","at-1.webp","at-2.webp","at-3.webp","at-4.webp","at-5.webp","at-6.webp","at-7.webp","at-8.webp","at-9.webp","at-10.webp","at-11.webp","at-12.webp","at-13.webp","at-14.webp","at-15.webp","at-16.webp","at-17.webp","at-18.webp","at-19.webp","at-20.webp","at-21.webp","at-22.webp","at-23.webp","at-24.webp","at-25.webp","at-26.webp","at-27.webp","at-28.webp","at-29.webp","at-30.webp","at-31.webp","at-32.webp","at-33.webp","at-34.webp","at-35.webp","at-36.webp","at-37.webp","at-38.webp","at-39.webp","at-40.webp","at-41.webp","at-42.webp","at-43.webp","at-44.webp","at-45.webp","at-46.webp","at-47.webp","at-48.webp","at-49.webp","at-50.webp","at-51.webp","at-52.webp","at-53.webp","at-54.webp","at-55.webp","at-56.webp","at-57.webp","at-58.webp","at-59.webp","at-60.webp","at-61.webp","at-62.webp","at-63.webp","at-64.webp","at-65.webp","at-66.webp","at-67.webp","at-68.webp","at-69.webp","at-70.webp"]
frames=json.loads(Path('decision-frames.json').read_text())
assert len(names)==len(frames) and all(not Path(name).exists() for name in names)
for name,src in zip(names,frames):
    data=base64.b64decode(src.removeprefix("data:image/webp;base64,"),validate=True)
    im=Image.open(io.BytesIO(data))
    assert im.size==(1920,1080) and im.format=='WEBP'
    with Path(name).open('xb') as f:f.write(data)
print(len(names),sum(Path(name).stat().st_size for name in names))
