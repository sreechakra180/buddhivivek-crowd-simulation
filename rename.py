import os
import re

root_dir = ""
extensions = (".py", ".yaml", ".yml", ".md", ".txt", ".jsx", ".js", ".html", ".env", "package.json")

for dirpath, dirnames, filenames in os.walk(root_dir):
    # skip ignore folders
    if any(ignore in dirpath for ignore in [".git", "node_modules", "venv", ".gemini", "dist", "checkpoints"]):
        continue
        
    for fname in filenames:
        if fname.endswith(extensions) or "Dockerfile" in fname:
            path = os.path.join(dirpath, fname)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()
                
                new_content = re.sub(r'Buddhi', 'Buddhi', content)
                new_content = re.sub(r'buddhi', 'buddhi', new_content)
                new_content = re.sub(r'BUDDHI', 'BUDDHI', new_content)
                
                if new_content != content:
                    with open(path, "w", encoding="utf-8") as f:
                        f.write(new_content)
                    print(f"Updated {path}")
            except Exception as e:
                print(f"Failed to read/write {path}: {e}")
