"""Build a portable GitHub Pages artifact; never include local experiment paths."""
from pathlib import Path
import shutil
root=Path(__file__).resolve().parents[1];dest=root/'dist'
if dest.exists():shutil.rmtree(dest)
dest.mkdir()
for name in ['index.html','styles.css','app.js','site-data.js','.nojekyll']:
 shutil.copy2(root/name,dest/name)
shutil.copytree(root/'assets',dest/'assets')
print(f'Built {dest}')
