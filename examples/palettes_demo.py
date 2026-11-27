"""Writes palettes_demo.png (the built-in palettes on a synthetic line) and colour_scale_preview.png."""
import sys, os, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))  # run from the unpacked toolkit folder
os.environ["SIDESCAN_CONFIG_DIR"] = tempfile.mkdtemp()  # do not touch your real settings
import tempfile
import numpy as np, synth
from PIL import Image, ImageDraw
from sidescan import viewer as V, palettes as PAL
d = tempfile.mkdtemp(); p = os.path.join(d, "demo.jsf")
synth.write_jsf(p, synth.make_scene(seed=1), synth.make_scene(n_pings=240, n_samples=1000, range_max=40.0, seed=2))
ln = V.process_line(p, V.Settings(overview_px=0.5))
names = ["Grey", "Sepia", "Amber", "Ocean", "Ember", "Spectrum", "Terrain", "Twilight"]
w, h = 330, 330
view = V.View(); view.fit([ln], w, h)
sheet = Image.new("RGB", (w * 4, (h + 18) * 2), (20, 20, 20)); dr = ImageDraw.Draw(sheet)
for i, n in enumerate(names):
    sc = PAL.ColorScale(palette=n)
    im = V.render_overview([ln], view, w, h, tracks=False, labels=False, scale=sc, lut=PAL.builtin_lut(sc))
    x, y = (i % 4) * w, (i // 4) * (h + 18)
    sheet.paste(im, (x, y + 18)); dr.text((x + 6, y + 3), n, fill=(230, 230, 230))
sheet.save("palettes_demo.png")
st = PAL.PaletteStore(); m = PAL.ScaleModel(PAL.ColorScale(palette="Ocean", gamma=1.3), st, [ln])
m.preview().save("colour_scale_preview.png")
print("ok")
