import os

root_path = r"/media/hadi/New Volume1/xAI/Related Papers"
exclude = {'.venv', 'Export'}
output_lines = []

def print_tree(path, prefix=""):
    entries = [e for e in os.listdir(path) if e not in exclude]
    entries.sort()
    for i, name in enumerate(entries):
        full_path = os.path.join(path, name)
        connector = "└── " if i == len(entries) - 1 else "├── "
        line = prefix + connector + name
        print(line)
        output_lines.append(line)
        if os.path.isdir(full_path):
            extension = "    " if i == len(entries) - 1 else "│   "
            print_tree(full_path, prefix + extension)

root_line = os.path.basename(root_path)
print(root_line)
output_lines.append(root_line)
print_tree(root_path)

output_file = os.path.join(root_path, "root.txt")
with open(output_file, "w", encoding="utf-8") as f:
    f.write("\n".join(output_lines))

print(f"\n✅ Saved to: {output_file}")